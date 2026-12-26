//! `shares_memory`, `may_share_memory` and `normalize_axis_index`
//! (`_core/src/multiarray/multiarraymodule.c`).

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyInt;
use rustynumpy_core::NdArray;
use rustynumpy_core::array::overlap;

use crate::coerce;
use crate::runtime::args::{any, int, optional, required};
use crate::runtime::{Args, Object, OrRaise, imports};
use crate::{parse_args, parse_tuple};

/// `np.shares_memory(a, b, max_work=-1)`
pub fn shares_memory<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    common_memory(slf, args, kwargs, overlap::shares_memory)
}

/// `np.may_share_memory(a, b, max_work=0)`
pub fn may_share_memory<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    common_memory(slf, args, kwargs, overlap::may_share_memory)
}

/// `array_shares_memory_impl`
fn common_memory<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
    solve: fn(&NdArray, &NdArray, Option<isize>) -> rustynumpy_core::Result<bool>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OO|O:shares_memory_impl", [c"self", c"other", c"max_work"],
        a: required(), b: required(), max_work: optional());
    let (a, b) = (coerce::to_array(&a, None)?, coerce::to_array(&b, None)?);
    let max_work = match max_work.filter(|work| !work.is_none()) {
        None => None,
        Some(work) if work.is_instance_of::<PyInt>() => {
            Some(work.extract::<isize>().map_err(|_| {
                PyOverflowError::new_err("Python int too large to convert to C ssize_t")
            })?)
        }
        Some(_) => return Err(PyValueError::new_err("max_work must be an integer")),
    };
    let shared = solve(&a, &b, max_work).or_raise()?;
    Ok(shared.into_pyobject(slf.py())?.to_owned().into_any())
}

/// `normalize_axis_index(axis, ndim, msg_prefix=None)`
pub fn normalize_axis_index<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "normalize_axis_index",
        axis: "axis" => int,
        ndim: "ndim" => int,
        prefix: "|msg_prefix" ? any,
    );
    let py = slf.py();
    let (axis, ndim) = (axis as isize, ndim as isize);
    if (-ndim..ndim).contains(&axis) {
        let axis = if axis < 0 { axis + ndim } else { axis };
        return Ok(axis.into_pyobject(py)?.into_any());
    }
    // The class formats whatever object is given as the prefix.
    let error = imports::AXIS_ERROR.get(py)?;
    let prefix = prefix.cloned().unwrap_or_else(|| py.None().into_bound(py));
    Err(PyErr::from_value(error.call1((axis, ndim, prefix))?))
}
