//! Methods that `Generator` and `RandomState` have in common, above all those
//! that sample from a population. They differ in details and in the wording of
//! some errors, which `legacy` selects.

use super::draw::{Bits, Param, all, draw, given, to_arrays};
use super::integers::to_integer;
use super::legacy::as_long;
use super::state::{Cached, Paired, Plain, locked, session, state};
use super::{
    OrRaiseRandom, any_of, c_integer, dtype_of, elements, is_empty_size, np, size_product,
};
use crate::array::ctors::{Wanted, as_array_of, ensure_array, from_any};
use crate::array::flags::is_writeable;
use crate::prelude::*;
use crate::support::convert::{bool_arg, normalize_axis, python_int_arg, shape_arg};
use crate::support::{type_name_of, warn_with};
use pyo3::exceptions::{
    PyIndexError, PyNotImplementedError, PyOverflowError, PyTypeError, PyUserWarning, PyValueError,
};
use pyo3::types::{PyFloat, PyInt, PySlice};
use rustynumpy_core::overlap::{Overlap, solve_may_have_internal_overlap};
use rustynumpy_core::random_kernels::bounded::{random_bytes, random_interval};
use rustynumpy_core::random_kernels::constraints::{Constraint, check_triangular, kahan_sum};
use rustynumpy_core::random_kernels::distributions::{
    random_binomial, random_triangular, random_uniform,
};
use rustynumpy_core::random_kernels::legacy::{
    legacy_random_binomial, legacy_random_hypergeometric,
};
use rustynumpy_core::random_kernels::sampling::{
    self, P_TOLERANCE_F16, P_TOLERANCE_F32, P_TOLERANCE_F64, check_nonzero_count, shuffle_raw,
    shuffle_with,
};
use rustynumpy_core::random_kernels::{
    ChoiceOptions, legacy_dirichlet, random_dirichlet, random_hypergeometric,
};
use rustynumpy_core::raw::{StridedLoop, contiguity};
use std::ptr::null_mut;

/// `isinstance(x, (int, np.integer))`
pub fn is_integer(x: &Obj<'_>) -> PyResult<bool> {
    Ok(x.is_instance_of::<PyInt>() || x.is_instance(&np(x.py())?.getattr("integer")?)?)
}

/// The shape of a result with `last` numbers per draw:
///
/// ```python
/// try:
///     shape = (operator.index(size), last)
/// except:
///     shape = tuple(size) + (last,)
/// ```
pub fn shape_with(size: Option<&Obj<'_>>, last: isize) -> PyResult<Dims> {
    let Some(size) = given(size) else {
        return Ok(Dims::from_slice(&[last]));
    };
    let py = size.py();
    // SAFETY: a plain C API call on a live object.
    let index = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(size.as_ptr())) };
    let shape = match index {
        Ok(index) => PyTuple::new(py, [index])?.into_any(),
        Err(_) => py.get_type::<PyTuple>().call1((size,))?,
    };
    joined_shape(&shape, last)
}

/// `shape + (last,)`
pub fn joined_shape(shape: &Obj<'_>, last: isize) -> PyResult<Dims> {
    let last = PyTuple::new(shape.py(), [last])?;
    shape_arg(&shape.add(last)?)
}

/// `bytes(length)`
pub fn bytes<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([length], []) = args.parse_cython("bytes", ["length"], [])?;
    let length: isize = c_integer(length, "Py_ssize_t")?;
    let fill = |out: &mut [u8]| session(py, &Plain(state(slf)), true, |rng| random_bytes(rng, out));
    if length >= 0 {
        let bytes = PyBytes::new_with(py, length as usize, |out| fill(out));
        return bytes.map(Bound::into_any).map_err(|error| {
            // NumPy makes an array of 32-bit numbers first. So that is what does not fit.
            let numbers = [(length - 1) / 4 + 1];
            let array = Allocated::uninit(&numbers, DType::of::<u32>(), Order::C);
            array.or_raise().err().unwrap_or(error)
        });
    }
    // The length counts from the end of whole 32-bit numbers. C rounds the
    // quotient towards zero.
    let len = 4 * ((length - 1) / 4 + 1);
    if len < 0 {
        return Err(PyValueError::new_err("negative dimensions are not allowed"));
    }
    let mut all = vec![0; len as usize];
    if !all.is_empty() {
        fill(&mut all)?;
    }
    all.truncate((len + length).max(0) as usize);
    Ok(PyBytes::new(py, &all).into_any())
}

/// `uniform(low=0.0, high=1.0, size=None)`
pub fn uniform<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>, legacy: bool) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([], [low, high, size]) = args.parse_cython("uniform", [], ["low", "high", "size"])?;
    let sample = |params: [Param<'_, 'py>; 2]| {
        let source = Plain(state(slf));
        draw(py, &source, size, None, params, |rng, [low, range]| {
            random_uniform(rng, low.f(), range.f())
        })
    };
    let any = Constraint::None;
    let range_constraint = if legacy { any } else { Constraint::NonNegative };
    let bounds = [
        Param::with_default(low, 0.0, "", any),
        Param::with_default(high, 1.0, "", any),
    ];
    let Some([low, high]) = to_arrays(py, &bounds)? else {
        let [low, high] = &bounds;
        let (low, high) = (low.double()?, high.double()?);
        let range = high - low;
        if !range.is_finite() {
            return Err(PyOverflowError::new_err(if legacy {
                "Range exceeds valid bounds"
            } else {
                "high - low range exceeds valid bounds"
            }));
        }
        return sample([
            Param::known(low, "", any),
            Param::known(range, "high - low", range_constraint),
        ]);
    };
    let range = ensure_array(&np(py)?.call_method1("subtract", (high.array, &low.array))?)?;
    let range = as_array_of(&range, &dtype_of::<f64>(), ArrayFlags::ALIGNED)?;
    if !all(&range.raw(), |range| range.f().is_finite()) {
        return Err(PyOverflowError::new_err("Range exceeds valid bounds"));
    }
    sample([
        Param::new(&low.array, "", any),
        Param::new(&range, "high - low", range_constraint),
    ])
}

/// `triangular(left, mode, right, size=None)`
pub fn triangular<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([left, mode, right], [size]) =
        args.parse_cython("triangular", ["left", "mode", "right"], ["size"])?;
    let sample = |params: [Param<'_, 'py>; 3]| {
        let source = Plain(state(slf));
        draw(py, &source, size, None, params, |rng, params| {
            let [left, mode, right] = params.map(Bits::f);
            random_triangular(rng, left, mode, right)
        })
    };
    let any = Constraint::None;
    let params = [left, mode, right].map(|param| Param::new(param, "", any));
    let Some([left, mode, right]) = to_arrays(py, &params)? else {
        let [left, mode, right] = &params;
        let (left, right, mode) = (left.double()?, right.double()?, mode.double()?);
        check_triangular([(left, mode, right)]).or_raise()?;
        return sample([left, mode, right].map(|param| Param::known(param, "", any)));
    };
    for (ufunc, a, b, problem) in [
        ("greater", &left.array, &mode.array, "left > mode"),
        ("greater", &mode.array, &right.array, "mode > right"),
        ("equal", &left.array, &right.array, "left == right"),
    ] {
        if any_of(ufunc, a, b)? {
            return Err(PyValueError::new_err(problem));
        }
    }
    sample([&left, &mode, &right].map(|param| Param::new(&param.array, "", any)))
}

/// `binomial(n, p, size=None)`
pub fn binomial<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>, legacy: bool) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([n, p], [size]) = args.parse_cython("binomial", ["n", "p"], ["size"])?;
    let for_n = if legacy {
        Constraint::LegacyNonNegativeInboundsLong
    } else {
        Constraint::NonNegative
    };
    let params = |[p, n]: [_; 2]| {
        [
            Param::new(p, "p", Constraint::Bounded01),
            Param::int64(n, "n", for_n),
        ]
    };
    // Both numbers are converted before one of them is checked.
    let given = params([p, n]);
    let [p, n] = if let Some(arrays) = to_arrays(py, &given)? {
        arrays.map(|converted| converted.array.into_any())
    } else {
        let [p, n] = &given;
        let (p, n) = (p.double()?, n.integer()?);
        [PyFloat::new(py, p).into_any(), PyInt::new(py, n).into_any()]
    };
    let random = if legacy {
        legacy_random_binomial
    } else {
        random_binomial
    };
    let source = Cached(state(slf));
    draw(
        py,
        &source,
        size,
        None,
        params([&p, &n]),
        |(rng, cache), [p, n]| random(rng, p.f(), n.i(), cache),
    )
}

/// `hypergeometric(ngood, nbad, nsample, size=None)`
pub fn hypergeometric<'py>(
    slf: &Obj<'py>,
    args: &Args<'_, 'py>,
    legacy: bool,
) -> PyResult<Obj<'py>> {
    const MAX: i64 = 1000000000;
    let py = slf.py();
    let (given, [size]) =
        args.parse_cython("hypergeometric", ["ngood", "nbad", "nsample"], ["size"])?;
    let (for_good, for_sample) = if legacy {
        (Constraint::LegacyNonNegativeInboundsLong, Constraint::Gte1)
    } else {
        (Constraint::NonNegative, Constraint::NonNegative)
    };
    let params = |[good, bad, sample]: [_; 3]| {
        [
            Param::int64(good, "ngood", for_good),
            Param::int64(bad, "nbad", Constraint::NonNegative),
            Param::int64(sample, "nsample", for_sample),
        ]
    };
    let too_many = || PyValueError::new_err(format!("both ngood and nbad must be less than {MAX}"));
    let too_few = || PyValueError::new_err("ngood + nbad < nsample");

    // They are converted only once, because that can give a warning.
    let given = params(given);
    let [good, bad, sample] = if let Some(arrays) = to_arrays(py, &given)? {
        let [good, bad, sample] = arrays.map(|converted| converted.array);
        let max = PyInt::new(py, MAX).into_any();
        let is_large = |array: &Arr<'py>| any_of("greater_equal", array, &max);
        if !legacy && (is_large(&good)? || is_large(&bad)?) {
            return Err(too_many());
        }
        let total = np(py)?.call_method1("add", (&good, &bad))?;
        if any_of("less", &total, &sample)? {
            return Err(too_few());
        }
        [good, bad, sample].map(Bound::into_any)
    } else {
        let [good, bad, sample] = &given;
        let (good, bad, sample) = (good.integer()?, bad.integer()?, sample.integer()?);
        if !legacy && (good >= MAX || bad >= MAX) {
            return Err(too_many());
        }
        if good.wrapping_add(bad) < sample {
            return Err(too_few());
        }
        [good, bad, sample].map(|n| PyInt::new(py, n).into_any())
    };
    let random = if legacy {
        legacy_random_hypergeometric
    } else {
        random_hypergeometric
    };
    let params = params([&good, &bad, &sample]);
    let source = Plain(state(slf));
    draw(
        py,
        &source,
        size,
        None,
        params,
        |rng, [good, bad, sample]| random(rng, good.i(), bad.i(), sample.i()),
    )
}

/// `dirichlet(alpha, size=None)`
pub fn dirichlet<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>, legacy: bool) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([alpha], [size]) = args.parse_cython("dirichlet", ["alpha"], ["size"])?;
    let k = alpha.len()?;
    let wanted = Wanted::from(&dtype_of::<f64>());
    let flags = ArrayFlags::ALIGNED | ArrayFlags::C_CONTIGUOUS;
    let (alpha, _) = from_any(alpha, &wanted, 1, 1, flags.into())?;
    // SAFETY: a contiguous and aligned array of `double`.
    let alpha = unsafe { elements::<f64>(&alpha) };
    if alpha
        .iter()
        .any(|&alpha| alpha < 0.0 || (legacy && alpha == 0.0))
    {
        let problem = if legacy { "alpha <= 0" } else { "alpha < 0" };
        return Err(PyValueError::new_err(problem));
    }
    let result = PyArray::zeros(
        py,
        &shape_with(size, k as isize)?,
        &dtype_of::<f64>(),
        Order::C,
    )?;
    if result.size() == 0 {
        return Ok(result.into_any());
    }
    // SAFETY: as above, and nobody else has the new array.
    let values =
        unsafe { std::slice::from_raw_parts_mut(result.data().cast::<f64>(), result.size()) };
    if legacy {
        let source = Paired(state(slf));
        session(py, &source, true, |rng| {
            legacy_dirichlet(rng, alpha, values)
        })?
        .or_raise()?;
    } else {
        let source = Plain(state(slf));
        session(py, &source, true, |rng| {
            random_dirichlet(rng, alpha, values)
        })?
        .or_raise()?;
    }
    Ok(result.into_any())
}

/// `shuffle(x, axis=0)`
pub fn shuffle<'py>(
    slf: &Obj<'py>,
    x: &Obj<'py>,
    axis: Option<&Obj<'py>>,
    legacy: bool,
) -> PyResult<()> {
    let py = slf.py();
    let n = x.len()?;
    if let Ok(array) = x.cast::<PyArray>() {
        if !is_writeable(array)? {
            return Err(PyValueError::new_err("array is read-only"));
        }
        let axis = match axis {
            Some(axis) => normalize_axis(python_int_arg(axis)? as isize, array.ndim())?,
            None => 0,
        };
        if array.size() == 0 {
            return Ok(());
        }
        // Whole subarrays have to change places if their elements overlap.
        let overlaps =
            array.ndim() > 1 && solve_may_have_internal_overlap(&array.raw(), 1) != Overlap::No;
        return if array.is_base_class() && !overlaps {
            shuffle_array(slf, array, axis)
        } else {
            shuffle_by_indexing(slf, array, axis, legacy)
        };
    }

    let list = x.cast_exact::<PyList>().ok();
    if list.is_none() && !x.is_instance(imported_from!(py, "collections.abc", "Sequence")?)? {
        user_warning(
            py,
            &format!(
                "you are shuffling a '{}' object which is not a subclass of 'Sequence'; \
                 `shuffle` is not guaranteed to behave correctly. E.g., non-numpy array/tensor \
                 objects with view semantics may contain duplicates after shuffling.",
                x.get_type().name()?
            ),
        )?;
    }
    if let Some(axis) = axis
        && axis.ne(0)?
    {
        return Err(PyNotImplementedError::new_err(
            "Axis argument is only supported on ndarray objects",
        ));
    }
    if let Some(list) = list {
        return session(py, &Plain(state(slf)), false, |rng| {
            // SAFETY: a list, and no Python code can change it meanwhile.
            unsafe {
                let list = list.as_ptr().cast::<ffi::PyListObject>();
                let n = n.min(ffi::Py_SIZE(list.cast()) as usize);
                let items = (*list).ob_item;
                shuffle_with(rng, n, |i, j| std::ptr::swap(items.add(i), items.add(j)));
            }
        });
    }
    locked(py, state(slf), |rng| {
        for i in (1..n).rev() {
            let j = random_interval(rng, i as u64) as usize;
            let (first, second) = (x.get_item(j)?, x.get_item(i)?);
            x.set_item(i, first)?;
            x.set_item(j, second)?;
        }
        Ok(())
    })
}

fn user_warning(py: Python<'_>, message: &str) -> PyResult<()> {
    warn_with(&py.get_type::<PyUserWarning>(), message, 1)
}

/// Shuffles the subarrays of a plain array along an axis.
fn shuffle_array(slf: &Obj<'_>, array: &Arr<'_>, axis: usize) -> PyResult<()> {
    let raw = array.raw().detached();
    if raw.dtype.has_refs() && solve_may_have_internal_overlap(&raw, 1) != Overlap::No {
        // Then moving the bytes of the elements could lose some of the references. NumPy always
        // assigns objects one by one.
        return shuffle_by_indexing(slf, array, axis, false);
    }
    let (mut shape, mut strides) = (raw.shape.clone(), raw.strides.clone());
    let (n, step) = (shape.remove(axis) as usize, strides.remove(axis));
    let itemsize = raw.dtype.itemsize();
    let detach = !raw.dtype.has_refs();
    let (c_order, f_order) = contiguity(&shape, &strides, itemsize as isize);
    let block = shape.iter().product::<isize>() as usize * itemsize;
    session(slf.py(), &Plain(state(slf)), detach, |rng| {
        if c_order || f_order {
            // SAFETY: `n` blocks of memory in a writable array.
            unsafe { shuffle_raw(rng, n, block, step, raw.data) };
            return;
        }
        let mut buffer = vec![std::mem::MaybeUninit::<u8>::uninit(); itemsize];
        let buffer = buffer.as_mut_ptr().cast::<u8>();
        shuffle_with(rng, n, |i, j| {
            if i == j {
                return;
            }
            let [first, second] = [i, j].map(|i| raw.data.wrapping_offset(i as isize * step));
            let both = [(first, &strides[..]), (second, &strides[..])];
            let done = StridedLoop::new(&shape, both).for_each(|[mut a, mut b], strides, n| {
                for _ in 0..n {
                    // SAFETY: elements of the writable array, and a buffer for
                    // one of them. The elements can overlap with each other.
                    unsafe {
                        buffer.copy_from_nonoverlapping(b, itemsize);
                        b.copy_from(a, itemsize);
                        a.copy_from_nonoverlapping(buffer, itemsize);
                    }
                    a = a.wrapping_offset(strides[0]);
                    b = b.wrapping_offset(strides[1]);
                }
                Ok(())
            });
            done.expect("the loop does not fail");
        });
    })
}

/// Shuffles an array with the same operations as NumPy. An instance of a subclass can have an
/// opinion about indexing.
fn shuffle_by_indexing<'py>(
    slf: &Obj<'py>,
    array: &Arr<'py>,
    axis: usize,
    legacy: bool,
) -> PyResult<()> {
    let py = slf.py();
    if legacy && array.ndim() == 1 && array.dtype().num().is_object() {
        user_warning(
            py,
            "Shuffling a one dimensional array subclass containing objects gives incorrect results \
             for most array subclasses.  Please use the new random number API instead: \
             https://numpy.org/doc/stable/reference/random/index.html\nThe new API fixes this issue. \
             This version will not be fixed due to stability guarantees of the API.",
        )?;
    }
    let np = np(py)?;
    let ellipsis = py.Ellipsis();
    let x = if legacy {
        array.as_any().clone()
    } else {
        np.call_method1("swapaxes", (array, 0, axis))?
    };
    let buffer = np.call_method1("empty_like", (x.get_item((0, &ellipsis))?,))?;
    let key = |i: usize| -> PyResult<Obj<'py>> {
        let i = PyInt::new(py, i).into_any();
        Ok(if legacy {
            i
        } else {
            PyTuple::new(py, [i, ellipsis.bind(py).clone()])?.into_any()
        })
    };
    let n = x.len()?;
    locked(py, state(slf), |rng| {
        for i in (1..n).rev() {
            let j = random_interval(rng, i as u64) as usize;
            if i == j {
                continue;
            }
            let (i, j) = (key(i)?, key(j)?);
            buffer.set_item(&ellipsis, x.get_item(&j)?)?;
            x.set_item(&j, x.get_item(&i)?)?;
            x.set_item(&i, &buffer)?;
        }
        Ok(())
    })
}

/// `permutation(x, axis=0)`
pub fn permutation<'py>(
    slf: &Obj<'py>,
    x: &Obj<'py>,
    axis: Option<&Obj<'py>>,
    legacy: bool,
) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let np = np(py)?;
    let shuffle = |array: Obj<'py>| -> PyResult<Obj<'py>> {
        slf.call_method1(intern!(py, "shuffle"), (&array,))?;
        Ok(array)
    };
    if is_integer(x)? {
        let kwargs = PyDict::new(py);
        if legacy {
            let long = np.getattr("long")?;
            kwargs.set_item("dtype", np.call_method1("result_type", (x, long))?)?;
        }
        return shuffle(np.call_method("arange", (x,), Some(&kwargs))?);
    }
    let array = np.call_method1("asarray", (x,))?.cast_into::<PyArray>()?;
    let ndim = array.ndim();
    let axis = if legacy {
        if ndim < 1 {
            return Err(PyIndexError::new_err(
                "x must be an integer or at least 1-dimensional",
            ));
        }
        0
    } else {
        axis.map_or(Ok(0), python_int_arg)
            .and_then(|axis| normalize_axis(axis as isize, ndim))?
    };
    if ndim == 1 {
        let is_shared = np
            .call_method1("may_share_memory", (&array, x))?
            .is_truthy()?;
        return shuffle(if is_shared {
            np.call_method1("array", (array,))?
        } else {
            array.into_any()
        });
    }
    // Shuffles the indices, which are easier to move.
    let indices = shuffle(np.call_method1("arange", (array.dims()[axis],))?)?;
    let mut key = vec![PySlice::full(py).into_any(); axis];
    key.push(indices);
    array.get_item(PyTuple::new(py, key)?)
}

/// The arguments of `choice`.
pub struct Choice<'a, 'py> {
    pub a: &'a Obj<'py>,
    pub size: Option<&'a Obj<'py>>,
    pub replace: Option<&'a Obj<'py>>,
    pub p: Option<&'a Obj<'py>>,
    pub axis: Option<&'a Obj<'py>>,
    pub shuffle: Option<&'a Obj<'py>>,
}

/// `choice(a, size=None, replace=True, p=None, axis=0, shuffle=True)`
pub fn choice<'py>(slf: &Obj<'py>, args: Choice<'_, 'py>, legacy: bool) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let np = np(py)?;
    let shuffle = bool_arg(args.shuffle, true)?;
    let error = |old: &'static str, new: &'static str| {
        PyValueError::new_err(if legacy { old } else { new })
    };
    let size = given(args.size);
    let wants_samples = || size.map_or(Ok(true), |size| Ok::<_, PyErr>(!is_empty_size(size)?));

    let a = np
        .call_method1("asarray", (args.a,))?
        .cast_into::<PyArray>()?;
    let population = if a.ndim() == 0 {
        let item = a.call_method0("item")?;
        // SAFETY: a plain C API call on a live object.
        let index = unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Index(item.as_ptr())) };
        let len = match index {
            Ok(len) => len,
            Err(cause) if cause.is_instance_of::<PyTypeError>(py) => {
                let err = if legacy {
                    PyValueError::new_err("a must be 1-dimensional or an integer")
                } else {
                    PyValueError::new_err(format!(
                        "a must be a sequence or an integer, not {}",
                        args.a.get_type().str()?
                    ))
                };
                if legacy {
                    err.set_context(py, Some(cause));
                } else {
                    err.set_cause(py, Some(cause));
                }
                return Err(err);
            }
            Err(err) => return Err(err),
        };
        if len.le(0)? && wants_samples()? {
            return Err(error(
                "a must be greater than 0 unless no samples are taken",
                "a must be a positive integer unless no samples are taken",
            ));
        }
        to_integer(&len)?
    } else {
        if legacy && a.ndim() != 1 {
            return Err(PyValueError::new_err("a must be 1-dimensional"));
        }
        let len = match args.axis {
            Some(axis) => PyTuple::new(py, a.dims())?
                .as_any()
                .get_item(axis)?
                .extract()?,
            None => a.dims()[0],
        };
        if len == 0 && wants_samples()? {
            return Err(error(
                "'a' cannot be empty unless no samples are taken",
                "a cannot be empty unless no samples are taken",
            ));
        }
        len as i128
    };

    let p = match given(args.p) {
        Some(p) => Some(probabilities(p, population, &error)?),
        None => None,
    };
    let total = match size {
        None => 1,
        Some(size) => match size_product(size) {
            Some(product) => product,
            // What is wrong with the size is found when the array is made.
            None => {
                let kwargs = PyDict::new(py);
                kwargs.set_item("dtype", np.getattr("intp")?)?;
                np.call_method("prod", (size,), Some(&kwargs))?.extract()?
            }
        },
    };
    let options = ChoiceOptions {
        replace: bool_arg(args.replace, true)?,
        // SAFETY: a contiguous and aligned array of `double`.
        p: p.as_ref().map(|(p, _)| unsafe { elements::<f64>(p) }),
        shuffle,
        p_tolerance: p
            .as_ref()
            .map_or(P_TOLERANCE_F64, |&(_, tolerance)| tolerance),
    };
    if options.replace {
        // The checks of `integers`, which computes another product.
        if p.is_none() && wants_samples()? && population > 1 << 63 {
            return Err(PyValueError::new_err("high is out of bounds for int64"));
        }
    } else {
        if total as i128 > population {
            return Err(error(
                "Cannot take a larger sample than population when 'replace=False'",
                "Cannot take a larger sample than population when replace is False",
            ));
        }
        if total < 0 {
            return Err(error(
                "Negative dimensions are not allowed",
                "negative dimensions are not allowed",
            ));
        }
        if let Some(p) = options.p {
            check_nonzero_count(p, total as usize).or_raise()?;
        } else if population > i64::MAX as i128 && !legacy {
            return Err(PyOverflowError::new_err(
                "Python int too large to convert to C long",
            ));
        }
    }

    // Without probabilities, a choice without replacement is a reshaped array.
    let is_view = !options.replace && p.is_none();
    let empty = PyTuple::empty(py).into_any();
    let shape = size.unwrap_or(&empty);
    let mut indices = if is_view && legacy {
        let population = slf.call_method1("permutation", (population,))?;
        first_items(&population, total as isize)?
    } else {
        let shape = if is_view {
            Dims::from_slice(&[total])
        } else {
            shape_arg(shape)?
        };
        let indices = PyArray::empty(py, &shape, &dtype_of::<i64>(), Order::C)?;
        if indices.size() != 0 {
            // SAFETY: a new contiguous array of this type, which nobody else has.
            let values = unsafe {
                std::slice::from_raw_parts_mut(indices.data().cast::<i64>(), indices.size())
            };
            let choose = if legacy {
                sampling::legacy_choice
            } else {
                sampling::choice
            };
            session(py, &Plain(state(slf)), true, |rng| {
                choose(rng, population as usize, &options, values)
            })?
            .or_raise()?;
        }
        if legacy {
            as_long(indices.into_any())?
        } else {
            indices.into_any()
        }
    };
    if is_view {
        indices = indices.call_method1("reshape", (shape,))?;
    }

    if size.is_none() {
        indices = indices.call_method1("item", (0,))?;
    }
    if a.ndim() == 0 {
        return Ok(indices);
    }
    if size.is_some() && a.ndim() == 1 && indices.cast::<PyArray>()?.ndim() == 0 {
        let result = PyArray::empty(py, &[], a.dtype(), Order::C)?;
        result.set_item(PyTuple::empty(py), a.get_item(indices)?)?;
        return Ok(result.into_any());
    }
    if legacy {
        return a.get_item(indices);
    }
    let kwargs = PyDict::new(py);
    match args.axis {
        Some(axis) => kwargs.set_item("axis", axis)?,
        None => kwargs.set_item("axis", 0)?,
    }
    let indices = ensure_array(&indices)?;
    a.call_method("take", (indices,), Some(&kwargs))
}

/// `obj[:count]`. `PySlice::new` of PyO3 0.30 never releases the integers that it makes.
fn first_items<'py>(obj: &Obj<'py>, count: isize) -> PyResult<Obj<'py>> {
    let py = obj.py();
    let count = count.into_pyobject(py)?;
    // SAFETY: returns a new reference or fails; null stands for `None`.
    let slice = unsafe {
        let slice = ffi::PySlice_New(null_mut(), count.as_ptr(), null_mut());
        Bound::from_owned_ptr_or_err(py, slice)?
    };
    obj.get_item(slice)
}

/// Checks the argument `p` of `choice`. Also returns how far the sum may be off.
fn probabilities<'py>(
    p: &Obj<'py>,
    population: i128,
    error: &dyn Fn(&'static str, &'static str) -> PyErr,
) -> PyResult<(Arr<'py>, f64)> {
    let len = p.len()?;
    let tolerance = match p.cast::<PyArray>().map(|p| p.dtype().num()) {
        Ok(TypeNum::Half) => P_TOLERANCE_F16,
        Ok(TypeNum::Float) => P_TOLERANCE_F32,
        _ => P_TOLERANCE_F64,
    };
    let flags = ArrayFlags::ALIGNED | ArrayFlags::C_CONTIGUOUS;
    let p = as_array_of(p, &dtype_of::<f64>(), flags)?;
    if p.ndim() != 1 {
        return Err(error(
            "'p' must be 1-dimensional",
            "p must be 1-dimensional",
        ));
    }
    debug_assert_eq!(len, p.size());
    if p.size() as i128 != population {
        return Err(error(
            "'a' and 'p' must have same size",
            "a and p must have same size",
        ));
    }
    // SAFETY: a contiguous and aligned array of `double`.
    let values = unsafe { elements::<f64>(&p) };
    let sum = kahan_sum(values);
    if sum.is_nan() {
        return Err(error(
            "probabilities contain NaN",
            "Probabilities contain NaN",
        ));
    }
    if values.iter().any(|&p| p < 0.0) {
        return Err(error(
            "probabilities are not non-negative",
            "Probabilities are not non-negative",
        ));
    }
    if (sum - 1.0).abs() > tolerance {
        return Err(error(
            "probabilities do not sum to 1",
            "Probabilities do not sum to 1. See Notes section of docstring for more information.",
        ));
    }
    Ok((p, tolerance))
}

/// What `multivariate_normal` starts with: the converted `mean` and `cov`, the
/// shape of the result and independent normal variates in rows.
pub struct Multivariate<'py> {
    pub mean: Obj<'py>,
    pub cov: Obj<'py>,
    pub shape: Obj<'py>,
    pub x: Obj<'py>,
}

pub fn prepare_multivariate_normal<'py>(
    slf: &Obj<'py>,
    mean: Obj<'py>,
    cov: Obj<'py>,
    size: Option<&Obj<'py>>,
) -> PyResult<Multivariate<'py>> {
    let py = slf.py();
    let mean = mean.cast_into::<PyArray>()?;
    let cov = cov.cast_into::<PyArray>()?;
    let shape = match given(size) {
        None => PyList::empty(py).into_any(),
        Some(size) if is_integer(size)? => PyList::new(py, [size])?.into_any(),
        Some(size) => size.clone(),
    };
    let problem = match (mean.dims(), cov.dims()) {
        (&[d], &[rows, columns]) if rows == columns => {
            (d != rows).then_some("mean and cov must have same length")
        }
        (&[_], _) => Some("cov must be 2 dimensional and square"),
        _ => Some("mean must be 1 dimensional"),
    };
    if let Some(problem) = problem {
        return Err(PyValueError::new_err(problem));
    }
    let d = mean.dims()[0];
    let copy = shape.get_item(PySlice::full(py)).map_err(|err| {
        if err.is_instance_of::<PyTypeError>(py) {
            let name = type_name_of(&shape);
            PyTypeError::new_err(format!("'{name}' object is unsliceable"))
        } else {
            err
        }
    })?;
    let shape = py.get_type::<PyList>().call1((copy,))?;
    shape.call_method1("append", (d,))?;
    let x = slf.call_method1("standard_normal", (&shape,))?;
    let x = x.call_method1("reshape", (-1, d))?;
    let cov = cov.call_method1("astype", (np(py)?.getattr("double")?,))?;
    Ok(Multivariate {
        mean: mean.into_any(),
        cov,
        shape: py.get_type::<PyTuple>().call1((shape,))?,
        x,
    })
}

/// Reacts to a covariance matrix that is none, as `check_valid` demands.
/// `is_valid` tells whether it is one.
pub fn check_covariance<'py>(
    py: Python<'py>,
    check_valid: Option<&Obj<'py>>,
    is_valid: impl FnOnce() -> PyResult<bool>,
) -> PyResult<()> {
    let is = |text: &str| check_valid.map_or(Ok(text == "warn"), |value| value.eq(text));
    if is("ignore")? {
        return Ok(());
    }
    let warn = is("warn")?;
    if !warn && !is("raise")? {
        return Err(PyValueError::new_err(
            "check_valid must equal 'warn', 'raise', or 'ignore'",
        ));
    }
    let problem = "covariance is not symmetric positive-semidefinite.";
    match is_valid()? {
        true => Ok(()),
        false if warn => crate::support::runtime_warning(py, problem),
        false => Err(PyValueError::new_err(problem)),
    }
}

/// `np.allclose(np.dot(vh.T * s, vh), cov, rtol=tol, atol=tol)`
pub fn is_decomposition_of<'py>(
    cov: &Obj<'py>,
    s: &Obj<'py>,
    vh: &Obj<'py>,
    tol: Option<&Obj<'py>>,
) -> PyResult<bool> {
    let py = cov.py();
    let np = np(py)?;
    let product = np.call_method1("dot", (vh.getattr("T")?.mul(s)?, vh))?;
    let kwargs = PyDict::new(py);
    for name in ["rtol", "atol"] {
        match tol {
            Some(tol) => kwargs.set_item(name, tol)?,
            None => kwargs.set_item(name, 1e-8)?,
        }
    }
    np.call_method("allclose", (product, cov), Some(&kwargs))?
        .is_truthy()
}
