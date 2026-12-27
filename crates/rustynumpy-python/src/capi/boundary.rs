use super::*;

/// Trampoline for entry points whose signatures are not Python type slots.
/// The caller holds the interpreter lock. Preserve a Python exception and
/// never let a panic unwind through an extension's C stack.
pub(crate) fn boundary<T>(failure: T, f: impl FnOnce(Python<'_>) -> PyResult<T>) -> T {
    Python::attach(|py| {
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _call = crate::support::CALLS.begin();
            f(py)
        }));
        match result {
            Ok(Ok(value)) => value,
            Ok(Err(err)) => {
                err.restore(py);
                failure
            }
            Err(_) => {
                pyo3::exceptions::PyRuntimeError::new_err("panic in NumPy C API").restore(py);
                failure
            }
        }
    })
}

pub(crate) fn casting(value: i32) -> PyResult<Casting> {
    Ok(match value {
        0 => Casting::No,
        1 => Casting::Equiv,
        2 => Casting::Safe,
        3 => Casting::SameKind,
        4 => Casting::Unsafe,
        68 => Casting::SameValue,
        _ => {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "invalid casting rule",
            ));
        }
    })
}
