//! Translation between engine errors and Python exceptions.

use crate::casting::{invalid_cast_error, no_instance_error};
use crate::descr::class_object;
use crate::prelude::*;
use crate::support::convert::string_from_ucs4;
use crate::ufunc::{PyUfunc, UfuncMethods};
use pyo3::exceptions::*;
use rustynumpy_core::error::{CastError, LoopOperand, UFuncError};
use rustynumpy_core::warn::WarningKind;

/// Turns engine results into `PyResult`, so that `?` works in extension code:
/// `reshape(&raw, &shape).or_raise()?`.
pub trait OrRaise<T> {
    fn or_raise(self) -> PyResult<T>;

    /// For the results of calls of a ufunc. Exceptions about missing loops and casts have
    /// an attribute with the ufunc, which the engine only knows by name.
    fn or_raise_for(self, ufunc: &Bound<'_, PyUfunc>) -> PyResult<T>;
}

impl<T> OrRaise<T> for rustynumpy_core::Result<T> {
    #[inline]
    fn or_raise(self) -> PyResult<T> {
        self.map_err(to_pyerr)
    }

    #[inline]
    fn or_raise_for(self, ufunc: &Bound<'_, PyUfunc>) -> PyResult<T> {
        self.map_err(|err| translate(err, Some(ufunc)))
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
    translate(err, None)
}

/// The Python exception for an engine error in a call of `ufunc`.
#[cold]
fn translate(mut err: Error, ufunc: Option<&Bound<'_, PyUfunc>>) -> PyErr {
    let cause = err.take_cause().map(|cause| translate(cause, ufunc));
    let exception = without_cause(err, ufunc);
    if cause.is_some() {
        // SAFETY: as in `named`.
        exception.set_cause(unsafe { Python::assume_attached() }, cause);
    }
    exception
}

fn without_cause(err: Error, ufunc: Option<&Bound<'_, PyUfunc>>) -> PyErr {
    let err = match err.into_foreign::<PyErr>() {
        Ok(original) => return original,
        Err(err) => err,
    };
    let message = || err.message().to_string();
    match err.kind() {
        ErrorKind::Value => PyValueError::new_err(message()),
        ErrorKind::Type => match err.cast_details() {
            Some(CastError::Forbidden {
                from,
                to,
                casting,
                scalar,
            }) => invalid_cast_error(from, to, *casting, *scalar),
            Some(CastError::NoInstance { from, class }) => {
                // SAFETY: as in `named`.
                let py = unsafe { Python::assume_attached() };
                no_instance_error(from, &class_object(py, *class))
            }
            None => PyTypeError::new_err(message()),
        },
        ErrorKind::Index => PyIndexError::new_err(message()),
        ErrorKind::Attribute => PyAttributeError::new_err(message()),
        ErrorKind::Key => PyKeyError::new_err(message()),
        ErrorKind::Overflow => PyOverflowError::new_err(message()),
        ErrorKind::ZeroDivision => PyZeroDivisionError::new_err(message()),
        ErrorKind::FloatingPoint => PyFloatingPointError::new_err(message()),
        ErrorKind::Memory => memory_error(&err),
        ErrorKind::NotImplemented => PyNotImplementedError::new_err(message()),
        ErrorKind::Recursion => PyRecursionError::new_err(message()),
        ErrorKind::Os => PyOSError::new_err(message()),
        ErrorKind::Eof => PyEOFError::new_err(message()),
        ErrorKind::Buffer => PyBufferError::new_err(message()),
        ErrorKind::System => PySystemError::new_err(message()),
        ErrorKind::UnicodeEncode | ErrorKind::UnicodeDecode => codec_error(&err),
        ErrorKind::Axis => axis_error(&err),
        ErrorKind::DTypePromotion => named(".exceptions", "DTypePromotionError", message()),
        ErrorKind::TooHard => named(".exceptions", "TooHardError", message()),
        ErrorKind::LinAlg => named(".linalg", "LinAlgError", message()),
        ErrorKind::Mask => named(".ma", "MaskError", message()),
        ErrorKind::UFunc => ufunc_error(&err, ufunc),
        _ => PyRuntimeError::new_err(message()),
    }
}

/// An exception class defined in the package's Python code.
fn named(module: &str, class: &str, message: String) -> PyErr {
    // SAFETY: errors are only translated on threads attached to the interpreter.
    let py = unsafe { Python::assume_attached() };
    let build = || -> PyResult<PyErr> {
        let class = py
            .import(format!("{}{module}", package!()))?
            .getattr(class)?;
        Ok(PyErr::from_value(class.call1((message,))?))
    };
    build().unwrap_or_else(|e| e)
}

fn axis_error(err: &Error) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let Some((axis, ndim, prefix)) = err.axis_details() else {
        return named(".exceptions", "AxisError", err.message().to_string());
    };
    let build = || {
        let class = imported!(py, ".exceptions", "AxisError")?;
        Ok(PyErr::from_value(class.call1((axis, ndim, prefix))?))
    };
    build().unwrap_or_else(|e: PyErr| e)
}

fn memory_error(err: &Error) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let Some((shape, dtype)) = err.memory_details() else {
        return match err.message() {
            "" => PyMemoryError::new_err(()),
            message => PyMemoryError::new_err(message.to_owned()),
        };
    };
    let build = || {
        let class = imported!(py, "._core._exceptions", "_ArrayMemoryError")?;
        Ok(PyErr::from_value(class.call1((
            PyTuple::new(py, shape)?,
            PyDescr::from_dtype(py, dtype),
        ))?))
    };
    build().unwrap_or_else(|e: PyErr| e)
}

/// `UnicodeEncodeError` or `UnicodeDecodeError`, which take five arguments.
fn codec_error(err: &Error) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let exception = if let Some(details) = err.unicode_encode_details() {
        let class = py.get_type::<PyUnicodeEncodeError>();
        let range = &details.range;
        string_from_ucs4(py, &details.object).and_then(|text| {
            class.call1((
                details.encoding,
                text,
                range.start,
                range.end,
                details.reason,
            ))
        })
    } else if let Some(details) = err.unicode_decode_details() {
        let class = py.get_type::<PyUnicodeDecodeError>();
        let (bytes, range) = (PyBytes::new(py, &details.object), &details.range);
        class.call1((
            details.encoding,
            bytes,
            range.start,
            range.end,
            details.reason,
        ))
    } else {
        return PyValueError::new_err(err.message().to_owned());
    };
    exception.map_or_else(|err| err, PyErr::from_value)
}

fn ufunc_error(err: &Error, caller: Option<&Bound<'_, PyUfunc>>) -> PyErr {
    // SAFETY: as in `named`.
    let py = unsafe { Python::assume_attached() };
    let Some(details) = err.ufunc_details() else {
        return PyTypeError::new_err(err.message().to_string());
    };
    let build = || -> PyResult<PyErr> {
        // Loops can call other ufuncs, but only built-in ones.
        let find = |name: &str| match caller {
            Some(ufunc) if ufunc.ufunc().name == name => Ok(ufunc.clone()),
            _ => crate::ufunc::lookup(py, name),
        };
        let exception = match details {
            UFuncError::NoLoop {
                ufunc, operands, ..
            } => {
                let dtypes = operands.iter().map(|operand| match operand {
                    LoopOperand::Class(class) => crate::descr::class_object(py, *class).into_any(),
                    LoopOperand::DType(dtype) => PyDescr::from_dtype(py, dtype).into_any(),
                    LoopOperand::Open => py.None().into_bound(py),
                });
                let dtypes = PyTuple::new(py, dtypes.collect::<Vec<_>>())?;
                imported!(py, "._core._exceptions", "_UFuncNoLoopError")?
                    .call1((find(ufunc)?, dtypes))
            }
            UFuncError::BinaryResolution { ufunc, dtypes } => {
                let dtypes = crate::descr::to_tuple(py, dtypes)?;
                imported!(py, "._core._exceptions", "_UFuncBinaryResolutionError")?
                    .call1((find(ufunc)?, dtypes))
            }
            UFuncError::InputCasting {
                ufunc,
                casting,
                from,
                to,
                index,
                ..
            } => imported!(py, "._core._exceptions", "_UFuncInputCastingError")?.call1((
                find(ufunc)?,
                casting.to_string(),
                PyDescr::from_dtype(py, from),
                PyDescr::from_dtype(py, to),
                *index,
            )),
            UFuncError::OutputCasting {
                ufunc,
                casting,
                from,
                to,
                index,
                ..
            } => imported!(py, "._core._exceptions", "_UFuncOutputCastingError")?.call1((
                find(ufunc)?,
                casting.to_string(),
                PyDescr::from_dtype(py, from),
                PyDescr::from_dtype(py, to),
                *index,
            )),
        }?;
        Ok(PyErr::from_value(exception))
    };
    build().unwrap_or_else(|e| e)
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
pub fn warn_hook(kind: WarningKind, message: &str) -> rustynumpy_core::Result<()> {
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
