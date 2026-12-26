//! Errors in both directions between the core crates and Python.
//!
//! * `result.or_raise()?` turns a core error into the exception NumPy raises, made by its Python
//!   class with the arguments the class wants.
//! * `result.or_core()?` packs a Python exception into a core error; `or_raise` unpacks the same
//!   object.

use pyo3::exceptions as exc;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple, PyType};
use rustynumpy_core::error::{Detail, Error, ErrorKind};

use super::call::Object;
use super::hooks;
use super::imports::{self, Import};

/// Conversion of results of the core crates.
pub trait OrRaise<T> {
    /// Raise a core error as a Python exception.
    fn or_raise(self) -> PyResult<T>;
}

impl<T> OrRaise<T> for Result<T, Error> {
    #[inline]
    fn or_raise(self) -> PyResult<T> {
        self.map_err(|error| Python::attach(|py| to_python(py, error)))
    }
}

/// Conversion of results of Python calls.
pub trait OrCore<T> {
    /// Carry a Python exception through a core function.
    fn or_core(self) -> Result<T, Error>;
}

impl<T> OrCore<T> for PyResult<T> {
    #[inline]
    fn or_core(self) -> Result<T, Error> {
        self.map_err(Error::foreign)
    }
}

/// The exception for a core error, with its causes as `__cause__`.
#[cold]
pub fn to_python(py: Python<'_>, error: Error) -> PyErr {
    let (kind, message, detail, cause) = error.into_parts();
    let raised = match detail {
        Detail::Foreign(foreign) => match foreign.downcast::<PyErr>() {
            Ok(original) => *original,
            Err(other) => exc::PyRuntimeError::new_err(other.to_string()),
        },
        detail => exception(py, kind, message, &detail).unwrap_or_else(|failure| failure),
    };
    if let Some(cause) = cause {
        raised.set_cause(py, Some(to_python(py, cause)));
    }
    raised
}

/// The class of a kind of error.
pub fn exception_class(py: Python<'_>, kind: ErrorKind) -> PyResult<Bound<'_, PyType>> {
    use ErrorKind as K;
    let imported: &'static Import = match kind {
        K::Value => return Ok(py.get_type::<exc::PyValueError>()),
        K::Type => return Ok(py.get_type::<exc::PyTypeError>()),
        K::Index => return Ok(py.get_type::<exc::PyIndexError>()),
        K::Key => return Ok(py.get_type::<exc::PyKeyError>()),
        K::Attribute => return Ok(py.get_type::<exc::PyAttributeError>()),
        K::Name => return Ok(py.get_type::<exc::PyNameError>()),
        K::ZeroDivision => return Ok(py.get_type::<exc::PyZeroDivisionError>()),
        K::Overflow => return Ok(py.get_type::<exc::PyOverflowError>()),
        K::FloatingPoint => return Ok(py.get_type::<exc::PyFloatingPointError>()),
        K::Memory => return Ok(py.get_type::<exc::PyMemoryError>()),
        K::NotImplemented => return Ok(py.get_type::<exc::PyNotImplementedError>()),
        K::Runtime => return Ok(py.get_type::<exc::PyRuntimeError>()),
        K::Recursion => return Ok(py.get_type::<exc::PyRecursionError>()),
        K::Buffer => return Ok(py.get_type::<exc::PyBufferError>()),
        K::Os => return Ok(py.get_type::<exc::PyOSError>()),
        K::FileNotFound => return Ok(py.get_type::<exc::PyFileNotFoundError>()),
        K::Eof => return Ok(py.get_type::<exc::PyEOFError>()),
        K::Lookup => return Ok(py.get_type::<exc::PyLookupError>()),
        K::Syntax => return Ok(py.get_type::<exc::PySyntaxError>()),
        K::System => return Ok(py.get_type::<exc::PySystemError>()),
        K::StopIteration => return Ok(py.get_type::<exc::PyStopIteration>()),
        K::Unicode => return Ok(py.get_type::<exc::PyUnicodeError>()),
        K::UnicodeEncode => return Ok(py.get_type::<exc::PyUnicodeEncodeError>()),
        K::UnicodeDecode => return Ok(py.get_type::<exc::PyUnicodeDecodeError>()),
        K::Assertion => return Ok(py.get_type::<exc::PyAssertionError>()),
        K::Warning => return Ok(py.get_type::<exc::PyWarning>()),
        K::Foreign => return Ok(py.get_type::<exc::PyException>()),
        K::Axis => &imports::AXIS_ERROR,
        K::BadZipFile => &imports::BAD_ZIP_FILE,
        K::Zlib => &imports::ZLIB_ERROR,
        K::Unpickling => &imports::UNPICKLING_ERROR,
        K::Token => &imports::TOKEN_ERROR,
        K::LinAlg => &imports::LIN_ALG_ERROR,
        K::Mask => &imports::MASK_ERROR,
        K::MaskedArray => &imports::MA_ERROR,
        K::PolyDomain => &imports::POLY_DOMAIN_ERROR,
        K::Converter => &imports::CONVERTER_ERROR,
        K::ConverterLock => &imports::CONVERTER_LOCK_ERROR,
        K::TooHard => &imports::TOO_HARD_ERROR,
        K::DTypePromotion => &imports::DTYPE_PROMOTION_ERROR,
        K::UFuncNoLoop => &imports::UFUNC_NO_LOOP_ERROR,
        K::UFuncBinaryResolution => &imports::UFUNC_BINARY_RESOLUTION_ERROR,
        K::UFuncInputCasting => &imports::UFUNC_INPUT_CASTING_ERROR,
        K::UFuncOutputCasting => &imports::UFUNC_OUTPUT_CASTING_ERROR,
        other => {
            return Err(exc::PySystemError::new_err(format!(
                "no Python class for the error {}",
                other.python_name()
            )));
        }
    };
    Ok(imported.get(py)?.cast::<PyType>()?.clone())
}

fn exception(py: Python<'_>, kind: ErrorKind, message: String, detail: &Detail) -> PyResult<PyErr> {
    let class = |arguments: Bound<'_, PyTuple>| -> PyResult<PyErr> {
        let class = match kind {
            // The shape makes the difference between the two.
            ErrorKind::Memory => imports::ARRAY_MEMORY_ERROR.get(py)?.cast::<PyType>()?.clone(),
            kind => exception_class(py, kind)?,
        };
        Ok(PyErr::from_value(class.call1(arguments)?))
    };
    match detail {
        Detail::Axis { axis, ndim, prefix } => {
            class((*axis, *ndim, prefix.as_deref()).into_pyobject(py)?)
        }
        Detail::Memory { shape, dtype } => {
            let Some(dtype_object) = hooks::DTYPE_OBJECT.get() else {
                return Ok(exc::PyMemoryError::new_err(message));
            };
            class((PyTuple::new(py, shape)?, dtype_object(py, dtype)?).into_pyobject(py)?)
        }
        Detail::Encode { encoding, text, start, end, reason } => {
            let text = super::text::from_code_points(py, text)?;
            class((*encoding, text, *start, *end, *reason).into_pyobject(py)?)
        }
        Detail::Decode { encoding, bytes, start, end, reason } => {
            let bytes = PyBytes::new(py, bytes);
            class((*encoding, bytes, *start, *end, *reason).into_pyobject(py)?)
        }
        Detail::UFuncTypes { ufunc, dtypes } => {
            let Some(object) = hooks::TYPE_ARG_OBJECT.get() else {
                return Ok(exc::PyTypeError::new_err(message));
            };
            let dtypes = dtypes
                .iter()
                .map(|d| match d {
                    Some(d) => object(py, d),
                    None => Ok(py.None().into_bound(py)),
                })
                .collect::<PyResult<Vec<_>>>()?;
            class((ufunc_object(py, ufunc)?, PyTuple::new(py, dtypes)?).into_pyobject(py)?)
        }
        Detail::UFuncCast { ufunc, casting, from, to, index } => {
            let Some(object) = hooks::DTYPE_OBJECT.get() else {
                return Ok(exc::PyTypeError::new_err(message));
            };
            let (from, to) = (object(py, from)?, object(py, to)?);
            class((ufunc_object(py, ufunc)?, casting.as_str(), from, to, *index).into_pyobject(py)?)
        }
        _ => {
            // Classes with more than a message for argument, raised without the details.
            let plain = match kind {
                ErrorKind::UnicodeEncode | ErrorKind::UnicodeDecode => ErrorKind::Value,
                ErrorKind::UFuncNoLoop
                | ErrorKind::UFuncBinaryResolution
                | ErrorKind::UFuncInputCasting
                | ErrorKind::UFuncOutputCasting => ErrorKind::Type,
                kind => kind,
            };
            // `except MemoryError as e: str(e)` is empty for the errors Python raises itself.
            let class = exception_class(py, plain)?;
            Ok(if message.is_empty() {
                PyErr::from_type(class, ())
            } else {
                PyErr::from_type(class, (message,))
            })
        }
    }
}

fn ufunc_object<'py>(py: Python<'py>, name: &str) -> PyResult<Object<'py>> {
    match hooks::UFUNC_OBJECT.get() {
        Some(find) => find(py, name),
        None => py.import("numpy._core._multiarray_umath")?.getattr(name),
    }
}

/// Raise `new` with the exception `cause` as its cause (`npy_PyErr_ChainExceptionsCause`).
pub fn caused_by(py: Python<'_>, new: PyErr, cause: PyErr) -> PyErr {
    new.set_cause(py, Some(cause));
    new
}
