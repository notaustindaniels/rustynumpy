//! Errors, each tagged with the Python exception class NumPy raises for it.

mod kernels;

use crate::dtype::{DType, DTypeClass};
use crate::flags::Casting;
use std::any::Any;
use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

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
    /// `numpy.ma.MaskError`.
    Mask,
    /// One of the `numpy._core._exceptions._UFunc*Error` classes; see [`UFuncError`].
    UFunc,
    /// An exception raised by the host language, carried through unchanged.
    Foreign,
}

/// What [`UFuncError::NoLoop`] says about one operand.
#[derive(Clone, PartialEq, Debug)]
pub enum LoopOperand {
    /// The class the search was made for.
    Class(DTypeClass),
    /// The operand's dtype, where the search did not get as far as classes.
    DType(DType),
    /// An output that was left open (`None`).
    Open,
}

impl fmt::Display for LoopOperand {
    /// `repr()` of what NumPy puts into the exception's `dtypes`.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LoopOperand::Class(class) => write!(f, "{}", class.repr()),
            LoopOperand::DType(dtype) => write!(f, "{dtype:?}"),
            LoopOperand::Open => f.write_str("None"),
        }
    }
}

/// Structured details for failures that NumPy reports with dedicated classes.
#[derive(Clone, Debug)]
pub enum UFuncError {
    /// No loop matches the operand types (`_UFuncNoLoopError`). The first `nin`
    /// operands are inputs; outputs may be missing.
    NoLoop {
        ufunc: String,
        nin: usize,
        operands: Vec<LoopOperand>,
    },
    /// `+` and friends found no loop for a pair (`_UFuncBinaryResolutionError`).
    BinaryResolution { ufunc: String, dtypes: [DType; 2] },
    /// An input cannot be cast under the casting rule (`_UFuncInputCastingError`).
    InputCasting {
        ufunc: String,
        casting: Casting,
        from: DType,
        to: DType,
        index: usize,
        nin: usize,
    },
    /// An output cannot be cast under the casting rule (`_UFuncOutputCastingError`).
    OutputCasting {
        ufunc: String,
        casting: Casting,
        from: DType,
        to: DType,
        index: usize,
        nout: usize,
    },
}

/// A cast that is not possible.
#[derive(Clone, Debug)]
pub enum CastError {
    /// The casting rule does not allow it (`npy_set_invalid_cast_error`).
    Forbidden {
        from: DType,
        to: DType,
        casting: Casting,
        /// Whether it is about a single element.
        scalar: bool,
    },
    /// No dtype of this class is made for such elements (`PyArray_CastDescrToDType`).
    NoInstance { from: DType, class: DTypeClass },
}

impl fmt::Display for CastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CastError::Forbidden {
                from,
                to,
                casting,
                scalar,
            } => {
                let what = if *scalar { "scalar" } else { "array data" };
                write!(
                    f,
                    "Cannot cast {what} from {from:?} to {to:?} according to the rule '{casting}'"
                )
            }
            CastError::NoInstance { from, class } => {
                write!(f, "cannot cast dtype {from} to {}.", class.repr())
            }
        }
    }
}

/// The arguments of a `UnicodeEncodeError`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnicodeEncodeError {
    pub encoding: &'static str,
    /// The code points of the string, which may include surrogates.
    pub object: Box<[u32]>,
    /// Which characters are at fault.
    pub range: Range<usize>,
    pub reason: &'static str,
}

impl fmt::Display for UnicodeEncodeError {
    /// `str()` of the exception.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let UnicodeEncodeError {
            encoding,
            object,
            range,
            reason,
        } = self;
        write!(f, "'{encoding}' codec can't encode ")?;
        match object.get(range.clone()) {
            Some(&[c @ 0..=0xff]) => write!(f, "character '\\x{c:02x}'")?,
            Some(&[c @ 0..=0xffff]) => write!(f, "character '\\u{c:04x}'")?,
            Some(&[c]) => write!(f, "character '\\U{c:08x}'")?,
            _ => {
                return write!(
                    f,
                    "characters in position {}-{}: {reason}",
                    range.start,
                    range.end as isize - 1
                );
            }
        }
        write!(f, " in position {}: {reason}", range.start)
    }
}

/// The arguments of a `UnicodeDecodeError`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct UnicodeDecodeError {
    pub encoding: &'static str,
    pub object: Box<[u8]>,
    /// Which bytes are at fault.
    pub range: Range<usize>,
    pub reason: &'static str,
}

impl fmt::Display for UnicodeDecodeError {
    /// `str()` of the exception.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let UnicodeDecodeError {
            encoding,
            object,
            range,
            reason,
        } = self;
        write!(f, "'{encoding}' codec can't decode ")?;
        match object.get(range.clone()) {
            Some(&[byte]) => write!(f, "byte 0x{byte:02x} in position {}: {reason}", range.start),
            _ => write!(
                f,
                "bytes in position {}-{}: {reason}",
                range.start,
                range.end as isize - 1
            ),
        }
    }
}

#[derive(Debug)]
enum Payload {
    None,
    Axis {
        axis: isize,
        ndim: usize,
        prefix: Option<Cow<'static, str>>,
    },
    UFunc(UFuncError),
    Cast(CastError),
    UnicodeEncode(UnicodeEncodeError),
    UnicodeDecode(UnicodeDecodeError),
    Memory {
        shape: Box<[isize]>,
        dtype: DType,
    },
    Foreign(Box<dyn Any + Send + Sync>),
}

struct Repr {
    kind: ErrorKind,
    message: Cow<'static, str>,
    payload: Payload,
    cause: Option<Error>,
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
        Error::with_payload(kind, message.into(), Payload::None)
    }

    fn with_payload(kind: ErrorKind, message: Cow<'static, str>, payload: Payload) -> Error {
        Error(Box::new(Repr {
            kind,
            message,
            payload,
            cause: None,
        }))
    }

    /// Records the error that led to this one, which Python shows as
    /// `__cause__` (`raise ... from cause`).
    #[cold]
    pub fn caused_by(mut self, cause: Error) -> Error {
        self.0.cause = Some(cause);
        self
    }

    pub fn cause(&self) -> Option<&Error> {
        self.0.cause.as_ref()
    }

    /// Moves the cause out, for conversion into another error type.
    pub fn take_cause(&mut self) -> Option<Error> {
        self.0.cause.take()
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
            crate::dims::python_tuple(shape),
        );
        let payload = Payload::Memory {
            shape: shape.into(),
            dtype: dtype.clone(),
        };
        Error::with_payload(ErrorKind::Memory, message.into(), payload)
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
        Error::with_payload(
            ErrorKind::Axis,
            message.into(),
            Payload::Axis { axis, ndim, prefix },
        )
    }

    /// One of the exceptions of `numpy/_core/_exceptions.py`, worded like there.
    #[cold]
    pub fn ufunc(details: UFuncError) -> Error {
        // Operands are numbered if there are several.
        let number = |index: usize, count: usize| match count {
            1 => String::new(),
            _ => format!("{index} "),
        };
        let message = match &details {
            UFuncError::NoLoop {
                ufunc,
                nin,
                operands,
            } => {
                let tuple = |operands: &[LoopOperand]| match operands {
                    [operand] => operand.to_string(),
                    _ => {
                        let texts: Vec<String> =
                            operands.iter().map(LoopOperand::to_string).collect();
                        format!("({})", texts.join(", "))
                    }
                };
                let (inputs, outputs) = operands.split_at((*nin).min(operands.len()));
                format!(
                    "ufunc '{ufunc}' did not contain a loop with signature matching types {} -> {}",
                    tuple(inputs),
                    tuple(outputs)
                )
            }
            UFuncError::BinaryResolution {
                ufunc,
                dtypes: [a, b],
            } => {
                format!("ufunc '{ufunc}' cannot use operands with types {a:?} and {b:?}")
            }
            UFuncError::InputCasting {
                ufunc,
                casting,
                from,
                to,
                index,
                nin,
            } => format!(
                "Cannot cast ufunc '{ufunc}' input {}from {from:?} to {to:?} with casting rule '{casting}'",
                number(*index, *nin)
            ),
            UFuncError::OutputCasting {
                ufunc,
                casting,
                from,
                to,
                index,
                nout,
            } => format!(
                "Cannot cast ufunc '{ufunc}' output {}from {from:?} to {to:?} with casting rule '{casting}'",
                number(*index, *nout)
            ),
        };
        Error::with_payload(ErrorKind::UFunc, message.into(), Payload::UFunc(details))
    }

    /// `TypeError` about a cast. Hosts may have more to say about the dtypes than the message.
    #[cold]
    pub fn cast(details: CastError) -> Error {
        let message = details.to_string().into();
        Error::with_payload(ErrorKind::Type, message, Payload::Cast(details))
    }

    /// The details of an error about a cast.
    pub fn cast_details(&self) -> Option<&CastError> {
        match &self.0.payload {
            Payload::Cast(details) => Some(details),
            _ => None,
        }
    }

    /// `UnicodeEncodeError`
    #[cold]
    pub fn unicode_encode(details: UnicodeEncodeError) -> Error {
        let message = details.to_string().into();
        Error::with_payload(
            ErrorKind::UnicodeEncode,
            message,
            Payload::UnicodeEncode(details),
        )
    }

    /// `UnicodeDecodeError`
    #[cold]
    pub fn unicode_decode(details: UnicodeDecodeError) -> Error {
        let message = details.to_string().into();
        Error::with_payload(
            ErrorKind::UnicodeDecode,
            message,
            Payload::UnicodeDecode(details),
        )
    }

    /// Wraps an exception that belongs to the host language (a `PyErr`, say).
    #[cold]
    pub fn foreign(exception: impl Any + Send + Sync) -> Error {
        Error::with_payload(
            ErrorKind::Foreign,
            "an exception was raised by the host language".into(),
            Payload::Foreign(Box::new(exception)),
        )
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

    /// The exception's arguments for [`ErrorKind::UnicodeEncode`], if they are known.
    pub fn unicode_encode_details(&self) -> Option<&UnicodeEncodeError> {
        match &self.0.payload {
            Payload::UnicodeEncode(details) => Some(details),
            _ => None,
        }
    }

    /// The exception's arguments for [`ErrorKind::UnicodeDecode`], if they are known.
    pub fn unicode_decode_details(&self) -> Option<&UnicodeDecodeError> {
        match &self.0.payload {
            Payload::UnicodeDecode(details) => Some(details),
            _ => None,
        }
    }

    /// Recovers the value given to [`Error::foreign`].
    pub fn into_foreign<T: Any>(self) -> std::result::Result<T, Error> {
        let Repr {
            kind,
            message,
            payload,
            cause,
        } = *self.0;
        let payload = match payload {
            Payload::Foreign(value) => match value.downcast::<T>() {
                Ok(value) => return Ok(*value),
                Err(value) => Payload::Foreign(value),
            },
            payload => payload,
        };
        Err(Error(Box::new(Repr {
            kind,
            message,
            payload,
            cause,
        })))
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

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause().map(|cause| cause as _)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::TypeNum;

    #[test]
    fn ufunc_errors_read_like_numpys() {
        let message = |details| Error::ufunc(details).message().to_owned();
        let class = |num| LoopOperand::Class(DTypeClass::Num(num));
        let f8 = DType::of::<f64>();
        // np.less(np.array(['a']), 1)
        assert_eq!(
            message(UFuncError::NoLoop {
                ufunc: "less".into(),
                nin: 2,
                operands: vec![
                    class(TypeNum::Unicode),
                    LoopOperand::Class(DTypeClass::PyInt),
                    LoopOperand::Open
                ],
            }),
            "ufunc 'less' did not contain a loop with signature matching types \
             (<class 'numpy.dtypes.StrDType'>, <class 'numpy.dtypes._PyLongDType'>) -> None"
        );
        assert_eq!(
            message(UFuncError::NoLoop {
                ufunc: "modf".into(),
                nin: 1,
                operands: vec![
                    LoopOperand::DType(f8.clone()),
                    LoopOperand::Open,
                    LoopOperand::Open
                ],
            }),
            "ufunc 'modf' did not contain a loop with signature matching types dtype('float64') -> (None, None)"
        );
        assert_eq!(
            message(UFuncError::InputCasting {
                ufunc: "add".into(),
                casting: Casting::SameKind,
                from: f8.clone(),
                to: DType::of::<i32>(),
                index: 1,
                nin: 2,
            }),
            "Cannot cast ufunc 'add' input 1 from dtype('float64') to dtype('int32') with casting rule 'same_kind'"
        );
        assert_eq!(
            message(UFuncError::OutputCasting {
                ufunc: "sin".into(),
                casting: Casting::SameKind,
                from: f8,
                to: DType::of::<i32>(),
                index: 1,
                nout: 1,
            }),
            "Cannot cast ufunc 'sin' output from dtype('float64') to dtype('int32') with casting rule 'same_kind'"
        );
    }

    #[test]
    fn causes_are_kept() {
        let mut error = Error::type_("outer").caused_by(Error::value("inner"));
        assert_eq!(error.cause().map(Error::message), Some("inner"));
        assert_eq!(error.take_cause().map(|e| e.kind()), Some(ErrorKind::Value));
        assert!(error.cause().is_none());
    }
}
