//! Functions that show what iterators find (`test_neighborhood_iterator` and its relatives in
//! `_core/src/multiarray/_multiarray_tests.c.src`).

use pyo3::exceptions::{PySystemError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyInt, PyList, PySequence, PyTuple};
use rustynumpy_core::NdArray;
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::{DType, TypeNum, promote_types};
use rustynumpy_core::iter::{
    FlatIter, IterFlags, NdIter, NdIterOpts, NeighborhoodIter, OpFlags, Padding,
};

use crate::parse_tuple;
use crate::runtime::args::{number, required};
use crate::runtime::{Method, Object, OrRaise};
use crate::{array, coerce};

type Bounds = Vec<(isize, isize)>;

/// `PyArray_FromObject(object, dtype, min_depth, max_depth)`
fn from_object(object: &Object<'_>, dtype: &DType, depths: (usize, usize)) -> PyResult<NdArray> {
    let array = coerce::to_array(object, Some(dtype))?;
    if array.ndim() < depths.0 {
        return Err(PyValueError::new_err("object of too small depth for desired array"));
    }
    if array.ndim() > depths.1 {
        return Err(PyValueError::new_err("object too deep for desired array"));
    }
    Ok(array)
}

/// `PySequence_Check`, whose failure the C code returns without an exception.
fn sequence<'a, 'py>(bounds: &'a Object<'py>) -> PyResult<&'a Bound<'py, PySequence>> {
    if bounds.hasattr("__getitem__")? && !bounds.is_instance_of::<pyo3::types::PyDict>() {
        // SAFETY: the class only stands for the methods of `PySequence_*`, which check the object.
        return Ok(unsafe { bounds.cast_unchecked() });
    }
    Err(PySystemError::new_err("bounds are not a sequence"))
}

/// First and last neighbour along each axis.
fn pairs(bounds: &Bound<'_, PySequence>, ndim: usize) -> PyResult<Bounds> {
    let bound = |i: usize| -> PyResult<isize> {
        let item = bounds.get_item(i)?;
        let value = item.cast::<PyInt>().ok().and_then(|int| int.extract::<isize>().ok());
        value.ok_or_else(|| PyValueError::new_err("bound is invalid"))
    };
    (0..ndim).map(|axis| Ok((bound(2 * axis)?, bound(2 * axis + 1)?))).collect()
}

/// `PyArray_IterNew`. Elements that only the conversion to another dtype would give cannot be
/// found: the C code takes the bytes for elements of that dtype.
fn iterator(object: &Object<'_>, dtype: &DType) -> PyResult<FlatIter> {
    let Some(array) = array::extract(object) else {
        return Err(PySystemError::new_err("bad argument to internal function"));
    };
    if !array.dtype().is_equivalent(dtype) {
        return Err(PyValueError::new_err("the array needs the dtype it has together with fill"));
    }
    array.flat().or_raise()
}

/// `NPY_NEIGHBORHOOD_ITER_*`
fn padding(mode: i32, fill: Option<NdArray>) -> PyResult<Padding> {
    Ok(match (mode, fill) {
        (0, _) => Padding::Zero,
        (1, _) => Padding::One,
        (2, Some(fill)) => Padding::Constant(fill),
        (3, _) => Padding::Circular,
        (4, _) => Padding::Mirror,
        _ => return Err(PyValueError::new_err("Unsupported padding mode")),
    })
}

/// A list of the neighbourhoods of all positions that `advance` goes to.
fn neighborhoods<'py>(
    py: Python<'py>,
    around: &NeighborhoodIter,
    count: usize,
    mut advance: impl FnMut(),
) -> PyResult<Object<'py>> {
    let out = PyList::empty(py);
    for _ in 0..count {
        out.append(array::new(py, around.to_array().or_raise()?)?)?;
        advance();
    }
    Ok(out.into_any())
}

fn unsupported() -> PyErr {
    PyValueError::new_err("Type not supported")
}

/// `test_neighborhood_iterator(x, bounds, fill, mode, start=0)`: the neighbours of each element.
pub const NEIGHBORS: Method = Method::varargs(c"test_neighborhood_iterator", |slf, args| {
    parse_tuple!(args, c"OOOi|n", x: required(), bounds: required(), fill: required(),
        mode: number(0i32), start: number(0isize));
    let bounds = sequence(&bounds)?;
    let dtype = coerce::to_array(&x, None)?.dtype().to_native();
    let dtype = promote_types(&dtype, coerce::to_array(&fill, None)?.dtype()).or_raise()?;
    let converted = from_object(&x, &dtype, (1, 10))?;
    if bounds.len()? != 2 * converted.ndim() {
        let text = "bounds sequence size not compatible with x input";
        return Err(PyValueError::new_err(text));
    }
    let it = iterator(&x, &dtype)?;
    let bounds = pairs(bounds, converted.ndim())?;
    let fill = match mode {
        2 => Some(from_object(&fill, &dtype, (0, usize::MAX))?),
        _ => None,
    };
    let start = usize::try_from(start).ok().filter(|&start| start < it.len());
    let Some(start) = start else {
        return Err(PyValueError::new_err("start index not compatible with x input"));
    };
    // Several elements are an error, but not if they are objects, of which the first one counts.
    let fill = match fill {
        Some(fill) if dtype.num() == TypeNum::Object => match fill.flat().or_raise()? {
            it if it.is_empty() => return Err(PyValueError::new_err("the constant is empty")),
            it => Some(it.get(0isize).and_then(|first| first.reshape(())).or_raise()?),
        },
        fill => fill,
    };
    if let Some(fill) = fill.as_ref().filter(|fill| fill.ndim() > 0) {
        // What `setitem` of a number says to an array.
        let cause = array::new(slf.py(), fill.clone())?.call_method0("__float__").err();
        let error = PyValueError::new_err("setting an array element with a sequence.");
        error.set_cause(slf.py(), cause);
        return Err(error);
    }
    let around = NeighborhoodIter::new(&it, &bounds, &padding(mode, fill)?).or_raise()?;
    let advance = || drop(it.next_value());
    // The macro that goes to an element forgets the coordinates if there is only one axis, so that
    // the first neighbourhood is that of element 0 then.
    if converted.ndim() > 1 {
        (0..start).for_each(|_| advance());
    }
    if !matches!(dtype.num(), TypeNum::Object | TypeNum::Int | TypeNum::Double) {
        return Err(unsupported());
    }
    neighborhoods(slf.py(), &around, it.len() - start, advance)
});

/// `test_neighborhood_iterator_oob(x, bounds1, mode1, bounds2, mode2)`: neighbours of neighbours.
pub const NEIGHBORS_OF_NEIGHBORS: Method =
    Method::varargs(c"test_neighborhood_iterator_oob", |slf, args| {
        parse_tuple!(args, c"OOiOi", x: required(), bounds1: required(), mode1: number(0i32),
            bounds2: required(), mode2: number(0i32));
        let (bounds1, bounds2) = (sequence(&bounds1)?, sequence(&bounds2)?);
        let dtype = coerce::to_array(&x, None)?.dtype().to_native();
        let ndim = from_object(&x, &dtype, (1, 10))?.ndim();
        for (i, bounds) in [bounds1, bounds2].iter().enumerate() {
            if bounds.len()? != 2 * ndim {
                return Err(PyValueError::new_err(format!(
                    "bounds sequence {} size not compatible with x input",
                    i + 1
                )));
            }
        }
        let it = iterator(&x, &dtype)?;
        let no_constant = |mode| match mode {
            // The C code reads the constant from a null pointer.
            2 => Err(PyValueError::new_err("a constant is needed")),
            _ => padding(mode, None),
        };
        let inner = NeighborhoodIter::new(&it, &pairs(bounds1, ndim)?, &no_constant(mode1)?);
        let inner = inner.or_raise()?;
        let outer = NeighborhoodIter::stacked(&inner, &pairs(bounds2, ndim)?, &no_constant(mode2)?);
        let outer = outer.or_raise()?;
        if dtype.num() != TypeNum::Double {
            return Err(unsupported());
        }
        inner.reset();
        neighborhoods(slf.py(), &outer, inner.size(), || inner.advance())
    });

/// `test_nditer_too_large(arrays, axis, mode)`: uses an iterator with more elements than a number
/// can count, from which an axis may be removed first.
pub const TOO_LARGE: Method = Method::varargs(c"test_nditer_too_large", |slf, args| {
    parse_tuple!(args, c"Oii", arrays: required(), axis: number(0i32), mode: number(0i32));
    let Ok(arrays) = arrays.cast_exact::<PyTuple>() else {
        return Err(PyValueError::new_err("tuple required as first argument"));
    };
    if arrays.len() > 64 {
        return Err(PyValueError::new_err("tuple must be smaller then maxargs"));
    }
    let operands = arrays
        .iter()
        .map(|array| match array::is_exact(&array) {
            true => Ok(array::this(&array).handle()),
            false => Err(PyValueError::new_err("require base class ndarray")),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let opts = NdIterOpts {
        flags: IterFlags::MULTI_INDEX | IterFlags::RANGED,
        op_flags: vec![OpFlags::READONLY; operands.len()],
        casting: Casting::No,
        ..Default::default()
    };
    let it = NdIter::unchecked(operands, &opts).or_raise()?;
    if axis >= 0
        && let Err(error) = it.remove_axis(axis as isize)
        && error.message() != "iterator is too large"
    {
        // Whether it is still too large is up to the mode.
        return Err(error).or_raise();
    }
    match mode {
        0 | 1 => it.check_iternext(),
        2 => it.remove_multi_index(),
        3 => it.ndim().and_then(|n| it.set_multi_index(&vec![0; n])),
        4 | 5 => it.set_iterrange(0, 1),
        _ => Ok(()),
    }
    .or_raise()?;
    Ok(slf.py().None().into_bound(slf.py()))
});
