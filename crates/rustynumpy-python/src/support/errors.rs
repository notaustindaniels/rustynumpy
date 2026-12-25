//! Translation between engine errors and Python exceptions.

use crate::prelude::*;
use pyo3::exceptions::*;
use rustynumpy::error::UFuncError;
use rustynumpy::warn::WarningKind;

/// Turns engine results into `PyResult`, so that `?` works in extension code:
/// `reshape(&raw, &shape).or_raise()?`.
pub trait OrRaise<T> {
    fn or_raise(self) -> PyResult<T>;
}

impl<T> OrRaise<T> for rustynumpy::Result<T> {
    #[inline]
    fn or_raise(self) -> PyResult<T> {
        self.map_err(to_pyerr)
    }
}

/// Wraps a Python exception for a trip through the engine; [`to_pyerr`] gets it
/// back unchanged.
#[cold]
pub fn foreign(err: PyErr) -> Error {
    Error::foreign(err)
}

/// The Python exception for an engine error.
#[cold]
pub fn to_pyerr(err: Error) -> PyErr {
    let err = match err.into_foreign::<PyErr>() {
        Ok(original) => return original,
        Err(err) => err,
    };
    let message = || err.message().to_string();
    match err.kind() {
        ErrorKind::Value => PyValueError::new_err(message()),
        ErrorKind::Type => PyTypeError::new_err(message()),
        ErrorKind::Index => PyIndexError::new_err(message()),
        ErrorKind::Attribute => PyAttributeError::new_err(message()),
        ErrorKind::Key => PyKeyError::new_err(message()),
        ErrorKind::Overflow => PyOverflowError::new_err(message()),
        ErrorKind::ZeroDivision => PyZeroDivisionError::new_err(message()),
        ErrorKind::FloatingPoint => PyFloatingPointError::new_err(message()),
        ErrorKind::Memory => PyMemoryError::new_err(message()),
        ErrorKind::NotImplemented => PyNotImplementedError::new_err(message()),
        ErrorKind::Recursion => PyRecursionError::new_err(message()),
        ErrorKind::Os => PyOSError::new_err(message()),
        ErrorKind::Eof => PyEOFError::new_err(message()),
        ErrorKind::Buffer => PyBufferError::new_err(message()),
        ErrorKind::System => PySystemError::new_err(message()),
        // The codec exceptions take five arguments; ValueError is their base.
        ErrorKind::UnicodeEncode | ErrorKind::UnicodeDecode => PyValueError::new_err(message()),
        ErrorKind::Axis => axis_error(&err),
        ErrorKind::DTypePromotion => named(".exceptions", "DTypePromotionError", message()),
        ErrorKind::TooHard => named(".exceptions", "TooHardError", message()),
        ErrorKind::LinAlg => named(".linalg", "LinAlgError", message()),
        ErrorKind::UFunc => ufunc_error(&err),
        _ => PyRuntimeError::new_err(message()),
    }
}

/// An exception class defined in the package's Python code.
fn named(module: &str, class: &str, message: String) -> PyErr {
    // SAFETY: errors are only translated on threads attached to the interpreter.
    let py = unsafe { Python::assume_attached() };
    let build = || -> PyResult<PyErr> {
        let class = py.import(format!("{}{module}", package!()))?.getattr(class)?;
        Ok(PyErr::from_value(class.call1((message,))?))
    };
    build().unwrap_or_else(|e| e)
}

fn axis_error(err: &Error) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let Some((axis, ndim, prefix)) = err.axis_details() else {
        return PyValueError::new_err(err.message().to_string());
    };
    let build = || {
        let class = imported!(py, ".exceptions", "AxisError")?;
        Ok(PyErr::from_value(class.call1((axis, ndim, prefix))?))
    };
    build().unwrap_or_else(|e: PyErr| e)
}

fn ufunc_error(err: &Error) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let Some(details) = err.ufunc_details() else {
        return PyTypeError::new_err(err.message().to_string());
    };
    let build = || -> PyResult<PyErr> {
        let find = |name: &str| crate::ufunc::lookup(py, name);
        let exception = match details {
            UFuncError::NoLoop { ufunc, dtypes } => {
                let dtypes = crate::descr::to_tuple(py, dtypes)?;
                imported!(py, "._core._exceptions", "_UFuncNoLoopError")?.call1((find(ufunc)?, dtypes))
            }
            UFuncError::BinaryResolution { ufunc, dtypes } => {
                let dtypes = crate::descr::to_tuple(py, dtypes)?;
                imported!(py, "._core._exceptions", "_UFuncBinaryResolutionError")?
                    .call1((find(ufunc)?, dtypes))
            }
            UFuncError::InputCasting { ufunc, casting, from, to, index, .. } => {
                imported!(py, "._core._exceptions", "_UFuncInputCastingError")?.call1((
                    find(ufunc)?,
                    casting.to_string(),
                    PyDescr::from_dtype(py, from),
                    PyDescr::from_dtype(py, to),
                    *index,
                ))
            }
            UFuncError::OutputCasting { ufunc, casting, from, to, index, .. } => {
                imported!(py, "._core._exceptions", "_UFuncOutputCastingError")?.call1((
                    find(ufunc)?,
                    casting.to_string(),
                    PyDescr::from_dtype(py, from),
                    PyDescr::from_dtype(py, to),
                    *index,
                ))
            }
        }?;
        Ok(PyErr::from_value(exception))
    };
    build().unwrap_or_else(|e| e)
}

/// For functions of the module that are not written yet.
#[cold]
pub fn todo(what: &str) -> PyErr {
    PyNotImplementedError::new_err(format!("{what} is not implemented yet"))
}

/// Issues a warning of any category.
pub fn warn_with(category: &Obj<'_>, message: &str, stacklevel: i32) -> PyResult<()> {
    let text = std::ffi::CString::new(message)?;
    PyErr::warn(category.py(), category, &text, stacklevel)
}

/// `DEPRECATE(message)`.
pub fn deprecated(py: Python<'_>, message: &str) -> PyResult<()> {
    warn_with(py.get_type::<PyDeprecationWarning>().as_any(), message, 1)
}

pub fn runtime_warning(py: Python<'_>, message: &str) -> PyResult<()> {
    warn_with(py.get_type::<PyRuntimeWarning>().as_any(), message, 1)
}

/// Delivers warnings raised inside the engine, which may be running without the
/// interpreter lock.
pub fn warn_hook(kind: WarningKind, message: &str) -> rustynumpy::Result<()> {
    Python::attach(|py| {
        let category = match kind {
            WarningKind::Runtime => py.get_type::<PyRuntimeWarning>().into_any(),
            WarningKind::Deprecation => py.get_type::<PyDeprecationWarning>().into_any(),
            WarningKind::Future => py.get_type::<PyFutureWarning>().into_any(),
            WarningKind::User => py.get_type::<PyUserWarning>().into_any(),
            WarningKind::VisibleDeprecation => {
                imported!(py, ".exceptions", "VisibleDeprecationWarning")?.clone()
            }
            WarningKind::Complex => imported!(py, ".exceptions", "ComplexWarning")?.clone(),
            _ => py.get_type::<PyUserWarning>().into_any(),
        };
        warn_with(&category, message, 1)
    })
    .map_err(foreign)
}
