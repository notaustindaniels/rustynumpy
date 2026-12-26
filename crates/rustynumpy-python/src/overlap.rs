//! `shares_memory` and `may_share_memory` (`mem_overlap.c`).

use crate::array::ctors::as_any_array;
use crate::prelude::*;
use crate::support::convert::parsed_index;
use crate::support::detach_if;
use pyo3::exceptions::PyValueError;
use pyo3::types::PyInt;
use rustynumpy_core::overlap::{self, MAY_SHARE_BOUNDS, MAY_SHARE_EXACT};

type Test = fn(&RawArray, &RawArray, isize) -> rustynumpy_core::Result<bool>;

fn run<'py>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
    max_work: isize,
    test: Test,
) -> PyResult<Obj<'py>> {
    let ([a, b], [limit]) = args.parse_c("shares_memory_impl", ["self", "other"], ["max_work"])?;
    let (a, b) = (as_any_array(a)?, as_any_array(b)?);
    let max_work = match limit {
        Some(limit) if limit.is_instance_of::<PyInt>() => parsed_index(limit)?,
        Some(limit) if !limit.is_none() => {
            return Err(PyValueError::new_err("max_work must be an integer"));
        }
        _ => max_work,
    };
    let (a, b) = (a.raw(), b.raw());
    let shared = detach_if(py, max_work != 0, || test(&a, &b, max_work)).or_raise()?;
    Ok(PyBool::new(py, shared).to_owned().into_any())
}

pub fn shares_memory<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    run(py, args, MAY_SHARE_EXACT, overlap::shares_memory)
}

pub fn may_share_memory<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    run(py, args, MAY_SHARE_BOUNDS, overlap::may_share_memory)
}
