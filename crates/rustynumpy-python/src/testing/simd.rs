//! `numpy._core._simd` (`_simd.c`), through which NumPy tests its layer of vector
//! intrinsics, NPYV.
//!
//! This library has no such layer. Its vector code is part of the kernels, where the tests
//! of the ufuncs and of the sorting functions reach it. So there are no targets whose
//! intrinsics could be called, and what is left are the functions for the flags of floating
//! point operations.

use crate::prelude::*;
use rustynumpy_core::math::fpstatus;

pub fn simd(py: Python<'_>) -> PyResult<Bound<'_, PyModule>> {
    let m = PyModule::new(py, full_name!("._core._simd"))?;
    functions!(&m => {
        "get_floatstatus" => get_floatstatus,
        "clear_floatstatus" => clear_floatstatus,
    })?;
    // One entry per instruction set that NPYV was compiled for, `None` if this CPU lacks it.
    m.setattr("targets", PyDict::new(py))?;
    Ok(m)
}

/// `get_floatstatus()`: the flags of this thread as `np.seterrcall` functions get them.
fn get_floatstatus<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._simd.get_floatstatus"))?;
    Ok(fpstatus::get().0.into_pyobject(py)?.into_any())
}

/// `clear_floatstatus()`
fn clear_floatstatus<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.none(full_name!("._core._simd.clear_floatstatus"))?;
    fpstatus::clear();
    Ok(py.None().into_bound(py))
}
