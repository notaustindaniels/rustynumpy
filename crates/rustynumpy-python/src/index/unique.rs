//! Hash-based `unique` (`unique.cpp`).

use crate::array::ctors::as_any_array;
use crate::prelude::*;
use crate::support::convert::bool_arg;
use crate::support::detach_unless;
use rustynumpy_core::select;

pub fn unique_hash<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([array], [equal_nan]) = args.parse_required("_unique_hash", ["arr"], ["|equal_nan"])?;
    let array = as_any_array(array)?;
    let equal_nan = bool_arg(equal_nan, true)?;
    let raw = array.raw();
    let result = detach_unless(py, raw.dtype.needs_api(), raw.size(), || {
        // SAFETY: the array is valid.
        unsafe { select::unique_hash(&raw, equal_nan) }
    });
    match result.or_raise()? {
        Some(values) => Ok(PyArray::from_allocated(py, values)?.into_any()),
        None => Ok(py.NotImplemented().into_bound(py)),
    }
}
