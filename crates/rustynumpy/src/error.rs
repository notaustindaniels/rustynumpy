//! Errors, each tagged with the Python exception class NumPy raises for it.

use crate::dtype::DType;
use crate::flags::Casting;
use std::any::Any;
use std::borrow::Cow;
use std::fmt;

pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Which exception class an [`Error`] corresponds to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum ErrorKind {
    Value,
    Type,
    Index,
    Attribute,
    Key,
    Overflow,
    ZeroDivision,
    FloatingPoint,
    Memory,
    Runtime,
    NotImplemented,
    Recursion,
    Os,
    Eof,
    Buffer,
    System,
    UnicodeEncode,
    UnicodeDecode,
    /// `numpy.exceptions.AxisError`.
    Axis,
    /// `numpy.exceptions.DTypePromotionError`.
    DTypePromotion,
    /// `numpy.exceptions.TooHardError`.
    TooHard,
    /// `numpy.linalg.LinAlgError`.
    LinAlg,
    /// One of the `numpy._core._exceptions._UFunc*Error` classes; see [`UFuncError`].
    UFunc,
    /// An exception raised by the host language, carried through unchanged.
    Foreign,
}

/// Structured details for failures that NumPy reports with dedicated classes.
#[derive(Clone, Debug)]
pub enum UFuncError {
    /// No loop matches the operand types (`_UFuncNoLoopError`).
    NoLoop { ufunc: String, dtypes: Vec<DType> },
    /// `+` and friends found no loop for a pair (`_UFuncBinaryResolutionError`).
    BinaryResolution { ufunc: String, dtypes: [DType; 2] },
    /// An input cannot be cast under the casting rule (`_UFuncInputCastingError`).
    InputCasting { ufunc: String, casting: Casting, from: DType, to: DType, index: usize, nin: usize },
    /// An output cannot be cast under the casting rule (`_UFuncOutputCastingError`).
    OutputCasting { ufunc: String, casting: Casting, from: DType, to: DType, index: usize, nout: usize },
}

#[derive(Debug)]
enum Payload {
    None,
    Axis { axis: isize, ndim: usize, prefix: Option<Cow<'static, str>> },
    UFunc(UFuncError),
    Memory { shape: Box<[isize]>, dtype: DType },
    Foreign(Box<dyn Any + Send + Sync>),
}

struct Repr {
    kind: ErrorKind,
    message: Cow<'static, str>,
    payload: Payload,
}

/// An error from the array engine. One pointer wide, so `Result<()>` stays cheap
/// to return from inner loops.
pub struct Error(Box<Repr>);

macro_rules! constructors {
    ($($(#[$doc:meta])* $name:ident => $kind:ident;)*) => {$(
        $(#[$doc])*
        #[cold]
        pub fn $name(message: impl Into<Cow<'static, str>>) -> Error {
            Error::new(ErrorKind::$kind, message)
        }
    )*};
}

impl Error {
    #[cold]
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Error {
        Error(Box::new(Repr { kind, message: message.into(), payload: Payload::None }))
    }

    constructors! {
        /// `ValueError`
        value => Value;
        /// `TypeError`
        type_ => Type;
        /// `IndexError`
        index => Index;
        /// `AttributeError`
        attribute => Attribute;
        /// `KeyError`
        key => Key;
        /// `OverflowError`
        overflow => Overflow;
        /// `ZeroDivisionError`
        zero_division => ZeroDivision;
        /// `FloatingPointError`
        floating_point => FloatingPoint;
        /// `RuntimeError`
        runtime => Runtime;
        /// `NotImplementedError`
        not_implemented => NotImplemented;
        /// `OSError`
        os => Os;
        /// `BufferError`
        buffer => Buffer;
        /// `numpy.exceptions.DTypePromotionError`
        promotion => DTypePromotion;
        /// `numpy.exceptions.TooHardError`
        too_hard => TooHard;
        /// `numpy.linalg.LinAlgError`
        linalg => LinAlg;
    }

    /// `MemoryError`, worded like NumPy's `_ArrayMemoryError` when a shape is known.
    #[cold]
    pub fn memory(message: impl Into<Cow<'static, str>>) -> Error {
        Error::new(ErrorKind::Memory, message)
    }

    /// `_ArrayMemoryError`, which knows the shape and dtype that did not fit.
    #[cold]
    pub fn array_memory(nbytes: usize, shape: &[isize], dtype: &DType) -> Error {
        let message = format!(
            "Unable to allocate {} for an array with shape {} and data type {dtype}",
            crate::alloc::human_size(nbytes),
            crate::dims::shape_string(shape),
        );
        let payload = Payload::Memory { shape: shape.into(), dtype: dtype.clone() };
        Error(Box::new(Repr { kind: ErrorKind::Memory, message: message.into(), payload }))
    }

    /// Shape and dtype of the array that could not be allocated.
    pub fn memory_details(&self) -> Option<(&[isize], &DType)> {
        match &self.0.payload {
            Payload::Memory { shape, dtype } => Some((shape, dtype)),
            _ => None,
        }
    }

    /// `AxisError: axis 3 is out of bounds for array of dimension 2`.
    #[cold]
    pub fn axis(axis: isize, ndim: usize) -> Error {
        Error::axis_with_prefix(axis, ndim, None)
    }

    #[cold]
    pub fn axis_with_prefix(axis: isize, ndim: usize, prefix: Option<Cow<'static, str>>) -> Error {
        let mut message = format!("axis {axis} is out of bounds for array of dimension {ndim}");
        if let Some(prefix) = &prefix {
            message = format!("{prefix}: {message}");
        }
        Error(Box::new(Repr {
            kind: ErrorKind::Axis,
            message: message.into(),
            payload: Payload::Axis { axis, ndim, prefix },
        }))
    }

    #[cold]
    pub fn ufunc(details: UFuncError) -> Error {
        let message = match &details {
            UFuncError::NoLoop { ufunc, dtypes } => {
                let types: Vec<String> = dtypes.iter().map(|d| d.to_string()).collect();
                format!(
                    "ufunc '{ufunc}' did not contain a loop with signature matching types ({})",
                    types.join(", ")
                )
            }
            UFuncError::BinaryResolution { ufunc, dtypes: [a, b] } => {
                format!("ufunc '{ufunc}' cannot use operands with types {a} and {b}")
            }
            UFuncError::InputCasting { ufunc, casting, from, to, .. } => format!(
                "Cannot cast ufunc '{ufunc}' input from {from} to {to} with casting rule '{casting}'"
            ),
            UFuncError::OutputCasting { ufunc, casting, from, to, .. } => format!(
                "Cannot cast ufunc '{ufunc}' output from {from} to {to} with casting rule '{casting}'"
            ),
        };
        Error(Box::new(Repr {
            kind: ErrorKind::UFunc,
            message: message.into(),
            payload: Payload::UFunc(details),
        }))
    }

    /// Wraps an exception that belongs to the host language (a `PyErr`, say).
    #[cold]
    pub fn foreign(exception: impl Any + Send + Sync) -> Error {
        Error(Box::new(Repr {
            kind: ErrorKind::Foreign,
            message: "an exception was raised by the host language".into(),
            payload: Payload::Foreign(Box::new(exception)),
        }))
    }

    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }

    pub fn message(&self) -> &str {
        &self.0.message
    }

    /// `(axis, ndim, prefix)` for [`ErrorKind::Axis`].
    pub fn axis_details(&self) -> Option<(isize, usize, Option<&str>)> {
        match &self.0.payload {
            Payload::Axis { axis, ndim, prefix } => Some((*axis, *ndim, prefix.as_deref())),
            _ => None,
        }
    }

    pub fn ufunc_details(&self) -> Option<&UFuncError> {
        match &self.0.payload {
            Payload::UFunc(details) => Some(details),
            _ => None,
        }
    }

    /// Recovers the value given to [`Error::foreign`].
    pub fn into_foreign<T: Any>(self) -> std::result::Result<T, Error> {
        let Repr { kind, message, payload } = *self.0;
        match payload {
            Payload::Foreign(value) => match value.downcast::<T>() {
                Ok(value) => Ok(*value),
                Err(value) => Err(Error(Box::new(Repr {
                    kind,
                    message,
                    payload: Payload::Foreign(value),
                }))),
            },
            payload => Err(Error(Box::new(Repr { kind, message, payload }))),
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0.message)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}Error({:?})", self.0.kind, self.0.message)
    }
}

impl std::error::Error for Error {}
