//! `numpy._core._simd`: the targets of NumPy's universal intrinsics, and the floating point flags
//! (`_core/src/_simd/_simd.c`, `_simd.dispatch.c.src`).
//!
//! NumPy has a module of intrinsics for each target the machine supports. Rust code has no such layer:
//! the modules here say `simd = 0`, like those of NumPy for processors without vectors, which makes
//! its tests skip them.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyModule};
use rustynumpy_math::fpe;

use crate::module::cpu;
use crate::runtime::{Method, Object};

pub const GET_FLOATSTATUS: Method = Method::no_args(c"get_floatstatus", |slf| {
    Ok(fpe::get().bits().into_pyobject(slf.py())?.into_any())
});

pub const CLEAR_FLOATSTATUS: Method = Method::no_args(c"clear_floatstatus", |slf| {
    fpe::clear();
    Ok(slf.py().None().into_bound(slf.py()))
});

/// `simd_create_module`
fn intrinsics<'py>(py: Python<'py>, target: &str) -> PyResult<Object<'py>> {
    let module = PyModule::new(py, &format!("numpy._core._simd.{target}"))?;
    for constant in ["simd", "simd_f64", "simd_f32", "simd_fma3", "simd_width"] {
        module.setattr(constant, 0)?;
    }
    module.setattr("simd_bigendian", i32::from(cfg!(target_endian = "big")))?;
    Ok(module.into_any())
}

/// Add `targets`, a dictionary with the module of each target or `None`, and the same modules as
/// attributes.
pub fn attach(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let targets = PyDict::new(py);
    module.setattr("targets", &targets)?;
    let dispatched: &[&str] =
        if cfg!(target_arch = "x86_64") { &["X86_V3", "X86_V4"] } else { &[] };
    for target in dispatched {
        let made = match cpu::target_enabled(target) {
            true => intrinsics(py, target)?,
            false => py.None().into_bound(py),
        };
        targets.set_item(target, &made)?;
        module.setattr(*target, made)?;
    }
    let baseline = intrinsics(py, "baseline")?;
    targets.set_item("baseline", &baseline)?;
    module.setattr("baseline", baseline)
}
