//! CPython extension module.
//!
//! The module mirrors NumPy's compiled modules so that NumPy's Python code runs
//! on top of the `rustynumpy` crate without changes. All of them are in one
//! shared library: `_rust.<name>` is the module that NumPy calls `numpy._core.<name>`,
//! `numpy.linalg.<name>`, `numpy.fft.<name>` or `numpy.random.<name>`.

#![allow(clippy::missing_safety_doc)]

mod support;
#[macro_use]
mod prelude;

mod array;
mod busday;
mod capi;
mod casting;
mod castingimpl;
mod cpu_features;
mod datetime;
mod descr;
mod docs;
mod einsum;
mod fft;
mod finfo;
mod format;
mod function_override;
mod index;
mod iter;
mod linalg;
mod module;
mod object_ops;
mod overlap;
mod products;
mod random;
#[cfg(feature = "replay")]
mod replay;
mod scalar;
mod strings;
mod testing;
mod textreading;
mod ufunc;

use prelude::*;

#[pymodule(gil_used = true)]
fn _rust(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // PyO3 creates this type when it first looks at an exception. If that
    // happened at the recursion limit, creating it would fail, and handling this
    // error would wait forever for the type.
    let _ = <pyo3::panic::PanicException as pyo3::PyTypeInfo>::type_object_raw(m.py());
    m.setattr("__build_info__", build_info(m.py())?)?;
    functions!(m => { "__getattr__" => native_module })
}

/// How the library was built, for `np.show_config()`.
fn build_info(py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
    let info = PyDict::new(py);
    info.set_item("rustc", env!("BUILD_RUSTC"))?;
    info.set_item("profile", env!("BUILD_PROFILE"))?;
    info.set_item("target", env!("BUILD_TARGET"))?;
    info.set_item("host", env!("BUILD_HOST"))?;
    Ok(info)
}

/// Creates the compiled modules when they are first asked for.
fn native_module<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let name = args.one("__getattr__")?;
    let text = name.cast::<PyString>()?.to_str()?;
    let module = match text {
        "_multiarray_umath" => Some(module::create(py)?),
        "_umath_linalg" => Some(linalg::umath_linalg(py)?),
        "lapack_lite" => Some(linalg::lapack_lite(py)?),
        "_pocketfft_umath" => Some(fft::pocketfft_umath(py)?),
        "_multiarray_tests" => Some(testing::multiarray_tests(py)?),
        "_umath_tests" => Some(testing::umath_tests(py)?),
        "_rational_tests" => Some(testing::rational_tests(py)?),
        "_struct_ufunc_tests" => Some(testing::struct_ufunc_tests(py)?),
        "_operand_flag_tests" => Some(testing::operand_flag_tests(py)?),
        #[cfg(feature = "replay")]
        "_replay" => Some(replay::create(py)?),
        "_simd" => Some(testing::simd(py)?),
        _ => random::create(py, text)?,
    };
    let Some(module) = module else {
        return Err(pyo3::exceptions::PyAttributeError::new_err(format!(
            "module '{}._rust' has no attribute '{text}'",
            package!()
        )));
    };
    let this = py.import(concat!(package!(), "._rust"))?;
    this.setattr(name.cast::<PyString>()?, &module)?;
    Ok(module.into_any())
}
