//! Shuffling, permutations and drawing from a population: what `Generator` and `RandomState` have in
//! common.

use pyo3::exceptions::{PyIndexError, PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyEllipsis, PyInt, PyList, PyTuple};
use rustynumpy_core::args::{Casting, Order, normalize_axis_index};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::cast::cast_error;
use rustynumpy_core::dtype::{DType, TypeNum, can_cast_dtypes};
use rustynumpy_core::warnings::Category;
use rustynumpy_random::common::{
    self as shared, ChoiceMessages, check_probabilities, permute_lines, shuffle_array,
    shuffle_with, space,
};

use super::arrays::{index, is_integer, numpy};
use super::common::{Draws, size_arg};
use super::convert;
use super::source::Source;
use crate::runtime::imports::Import;
use crate::runtime::{Object, OrCore, OrRaise, args, warnings};
use crate::{array, coerce};

/// `normalize_axis_index(axis, ndim)`
pub fn normalize_axis(axis: Option<&Object<'_>>, ndim: usize) -> PyResult<usize> {
    let axis = axis.map_or(Ok(0), |axis| args::int(axis).map(|axis| axis as isize))?;
    normalize_axis_index(axis, ndim, None).or_raise()
}

// ---------------------------------------------------------------------------------------------
// shuffle

static SEQUENCE: Import = Import::new("collections.abc", "Sequence");

/// How the two classes differ.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Generator,
    RandomState,
}

/// `shuffle(x, axis)`
pub fn shuffle<'py>(
    source: &Source,
    kind: Kind,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
) -> PyResult<()> {
    let py = x.py();
    let n = x.len()?;
    let Some(array) = array::extract(x) else { return shuffle_items(source, x, n, axis) };
    if !array.flags().contains(ArrayFlags::WRITEABLE) {
        return Err(PyValueError::new_err("array is read-only"));
    }
    let axis = match kind {
        Kind::Generator => normalize_axis(axis, array.ndim())?,
        Kind::RandomState => 0,
    };
    if array.size() == 0 {
        return Ok(());
    }
    let draws = Draws { source, py };
    if array::is_exact(x) {
        return shuffle_array(&draws, &array, axis).or_raise();
    }
    if kind == Kind::RandomState && array.ndim() == 1 && array.dtype().num() == TypeNum::Object {
        warnings::warn(
            py,
            Category::User,
            "Shuffling a one dimensional array subclass containing objects gives incorrect results \
             for most array subclasses.  Please use the new random number API instead: \
             https://numpy.org/doc/stable/reference/random/index.html\nThe new API fixes this issue. \
             This version will not be fixed due to stability guarantees of the API.",
        )?;
    }
    // Subclasses can have more to swap than their memory.
    let x = match kind {
        Kind::Generator => x.call_method1(intern!(py, "swapaxes"), (0, axis))?,
        Kind::RandomState => x.clone(),
    };
    let ellipsis = PyEllipsis::get(py);
    let row = |i: usize| -> PyResult<Object<'py>> {
        match kind {
            Kind::Generator => Ok((i, ellipsis).into_pyobject(py)?.into_any()),
            Kind::RandomState => Ok(i.into_pyobject(py)?.into_any()),
        }
    };
    // An array of the same class.
    let buffer = x.get_item((0, ellipsis))?.call_method0(intern!(py, "copy"))?;
    let n = x.len()?;
    let swap = |j: usize, i: usize| -> PyResult<()> {
        buffer.set_item(ellipsis, x.get_item(row(j)?)?)?;
        x.set_item(row(j)?, x.get_item(row(i)?)?)?;
        x.set_item(row(i)?, &buffer)
    };
    let swap = |j, i| if i == j { Ok(()) } else { swap(j, i).or_core() };
    shuffle_with(&draws, n, swap).or_raise()
}

/// Shuffle any object with items.
fn shuffle_items<'py>(
    source: &Source,
    x: &Object<'py>,
    n: usize,
    axis: Option<&Object<'py>>,
) -> PyResult<()> {
    let py = x.py();
    if !x.is_instance_of::<PyList>() && !x.is_instance(SEQUENCE.get(py)?)? {
        let message = format!(
            "you are shuffling a '{}' object which is not a subclass of 'Sequence'; `shuffle` is \
             not guaranteed to behave correctly. E.g., non-numpy array/tensor objects with view \
             semantics may contain duplicates after shuffling.",
            x.get_type().name()?.to_string_lossy()
        );
        warnings::warn(py, Category::User, &message)?;
    }
    if axis.map_or(Ok(false), |axis| axis.ne(0))? {
        let message = "Axis argument is only supported on ndarray objects";
        return Err(PyNotImplementedError::new_err(message));
    }
    let swap = |j: usize, i: usize| -> PyResult<()> {
        if let Ok(list) = x.cast_exact::<PyList>() {
            let (a, b) = (list.get_item(j)?, list.get_item(i)?);
            list.set_item(i, a)?;
            return list.set_item(j, b);
        }
        let (a, b) = (x.get_item(j)?, x.get_item(i)?);
        x.set_item(i, a)?;
        x.set_item(j, b)
    };
    shuffle_with(&Draws { source, py }, n, |j, i| swap(j, i).or_core()).or_raise()
}

// ---------------------------------------------------------------------------------------------
// permutation, permuted

/// `permutation(x, axis)`
pub fn permutation<'py>(
    slf: &Object<'py>,
    kind: Kind,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    // Classes derived from the generators can have an own way to shuffle.
    let shuffle = intern!(py, "shuffle");
    if is_integer(x)? {
        // The common type of `uint64` and `int64` is `float64`.
        let is_u64 = !x.is_instance_of::<PyInt>()
            && coerce::to_array(x, None)?.dtype().is_equivalent(&DType::U64);
        let numbers = match index(x)?.extract::<i64>() {
            Ok(n) if !is_u64 => array::new(py, arange(n.max(0) as usize)?)?,
            _ => numpy(py, "arange")?.call1((x,))?,
        };
        slf.call_method1(shuffle, (&numbers,))?;
        return Ok(numbers);
    }
    let array = coerce::to_array(x, None)?;
    if kind == Kind::RandomState && array.ndim() == 0 {
        return Err(PyIndexError::new_err("x must be an integer or at least 1-dimensional"));
    }
    let axis = match kind {
        Kind::Generator => normalize_axis(axis, array.ndim())?,
        Kind::RandomState => 0,
    };
    if array.ndim() == 1 {
        // The elements of a list are in a new array already.
        let owned = x.is_exact_instance_of::<PyList>() || x.is_exact_instance_of::<PyTuple>();
        let copy = if owned { array } else { array.copy_order(Order::K).or_raise()? };
        let copy = array::new(py, copy)?;
        slf.call_method1(shuffle, (&copy,))?;
        return Ok(copy);
    }
    let order = array::new(py, arange(array.shape()[axis])?)?;
    slf.call_method1(shuffle, (&order,))?;
    let mut places: Vec<Object<'py>> =
        (0..axis).map(|_| pyo3::types::PySlice::full(py).into_any()).collect();
    places.push(order);
    // The axes after it need no place of their own.
    array::new(py, array)?.get_item(PyTuple::new(py, places)?)
}

/// `np.arange(n, dtype=np.int64)`
fn arange(n: usize) -> PyResult<NdArray> {
    let mut made = space(n).or_raise()?;
    made.extend(0..n as i64);
    Ok(NdArray::from_vec(made))
}

/// `Generator.permuted(x, axis=axis, out=out)`
pub fn permuted<'py>(
    slf: &Object<'py>,
    source: &Source,
    x: &Object<'py>,
    axis: Option<&Object<'py>>,
    out: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = x.py();
    let x = coerce::to_array(x, None)?;
    let out = match out {
        None => array::new(py, x.copy_order(Order::K).or_raise()?)?,
        Some(out) => {
            if !array::is_exact(out) {
                return Err(PyTypeError::new_err("out must be a numpy array"));
            }
            array::require_writeable(out, "out")?;
            let to = array::this(out).handle();
            if to.shape() != x.shape() {
                return Err(PyValueError::new_err("out must have the same shape as x"));
            }
            if !x.dtype().is_same(to.dtype())
                && !can_cast_dtypes(x.dtype(), to.dtype(), Casting::Safe)
            {
                let error = cast_error(x.dtype(), to.dtype(), Casting::Safe, x.ndim() == 0);
                return Err(error).or_raise();
            }
            to.assign(&x).or_raise()?;
            out.clone()
        }
    };
    let to = array::this(&out).handle();
    let Some(axis) = axis else {
        // Classes derived from `Generator` can have an own way to shuffle.
        let shuffle = |array: Object<'py>| slf.call_method1(intern!(py, "shuffle"), (array,));
        if to.ndim() <= 1 {
            shuffle(out.clone())?;
        } else if to.is_c_contiguous() || to.is_f_contiguous() {
            shuffle(array::new(py, to.ravel_order(Order::A).or_raise()?)?)?;
        } else {
            let copy = to.copy_order(Order::C).or_raise()?;
            shuffle(array::new(py, copy.ravel().or_raise()?)?)?;
            to.assign(&copy).or_raise()?;
        }
        return Ok(out);
    };
    let axis = normalize_axis(Some(axis), to.ndim())?;
    permute_lines(&Draws { source, py }, &to, axis).or_raise()?;
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// choice

/// Read and check the argument `p` of `choice` for a population of `n`.
pub fn probabilities(p: &Object<'_>, n: i128, messages: &ChoiceMessages) -> PyResult<Vec<f64>> {
    p.len()?;
    let given = array::extract(p);
    let array = convert::to_array(p, &DType::F64, Casting::Safe)?;
    let given = given.as_ref().map(NdArray::dtype);
    check_probabilities(&array, given, n, messages).or_raise()
}

/// The index that belongs to each uniform number.
pub fn indices(p: &[f64], uniform: &Object<'_>) -> PyResult<NdArray> {
    let uniform = convert::to_array(uniform, &DType::F64, Casting::Safe)?;
    shared::indices(p, &uniform).or_raise()
}

/// An array of `count` different indices with the dimensions `size`. `uniform(n)` draws `n`
/// numbers.
pub fn different_indices<'py>(
    p: Vec<f64>,
    count: usize,
    size: Option<&Object<'py>>,
    uniform: impl Fn(usize) -> PyResult<Object<'py>>,
) -> PyResult<NdArray> {
    let uniform = |n| convert::to_array(&uniform(n)?, &DType::F64, Casting::Safe);
    let uniform = |n| uniform(n).or_core();
    shared::different_indices(p, count, size_arg(size), uniform).or_raise()
}

/// The array for the argument `a` of `choice`, and `operator.index(a.item())` if it has no
/// dimensions.
pub fn population<'py>(a: &Object<'py>) -> PyResult<(NdArray, Option<Object<'py>>)> {
    let array = coerce::to_array(a, None)?;
    if array.ndim() != 0 {
        return Ok((array, None));
    }
    if a.is_exact_instance_of::<PyInt>() {
        return Ok((array, Some(a.clone())));
    }
    let item = array::new(a.py(), array.clone())?.call_method0(intern!(a.py(), "item"))?;
    Ok((array, Some(index(&item)?)))
}

/// `a[index]` as an array without dimensions, for `size=()`.
pub fn single<'py>(py: Python<'py>, a: NdArray, index: &Object<'py>) -> PyResult<Object<'py>> {
    let result = NdArray::zeros((), a.dtype()).or_raise()?;
    let item = array::new(py, a)?.get_item(index)?;
    coerce::copy_object(&result, &item)?;
    array::new(py, result)
}
