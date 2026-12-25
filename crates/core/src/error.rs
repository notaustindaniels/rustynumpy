//! The error type used by every fallible operation.
//!
//! [`Error`] is one pointer wide so that `Result<(), Error>` is cheap to return
//! from inner loops. Each [`ErrorKind`] names the Python exception NumPy raises
//! in the same situation, and messages follow NumPy's wording.

use std::fmt;

use crate::args::Casting;
use crate::dtype::DType;

/// Result alias used throughout the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Which exception NumPy raises for this failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// `ValueError`
    Value,
    /// `TypeError`
    Type,
    /// `IndexError`
    Index,
    /// `KeyError`
    Key,
    /// `AttributeError`
    Attribute,
    /// `numpy.exceptions.AxisError` (both a `ValueError` and an `IndexError`)
    Axis,
    /// `ZeroDivisionError`
    ZeroDivision,
    /// `OverflowError`
    Overflow,
    /// `FloatingPointError`
    FloatingPoint,
    /// `numpy._core._exceptions._ArrayMemoryError` / `MemoryError`
    Memory,
    /// `NotImplementedError`
    NotImplemented,
    /// `RuntimeError`
    Runtime,
    /// `RecursionError`
    Recursion,
    /// `BufferError`
    Buffer,
    /// `OSError`
    Os,
    /// `EOFError`
    Eof,
    /// `UnicodeEncodeError`
    UnicodeEncode,
    /// `UnicodeDecodeError`
    UnicodeDecode,
    /// `AssertionError`
    Assertion,
    /// `numpy.linalg.LinAlgError`
    LinAlg,
    /// `numpy.exceptions.TooHardError`
    TooHard,
    /// `numpy.exceptions.DTypePromotionError`
    DTypePromotion,
    /// `numpy._core._exceptions._UFuncNoLoopError`
    UFuncNoLoop,
    /// `numpy._core._exceptions._UFuncBinaryResolutionError`
    UFuncBinaryResolution,
    /// `numpy._core._exceptions._UFuncInputCastingError`
    UFuncInputCasting,
    /// `numpy._core._exceptions._UFuncOutputCastingError`
    UFuncOutputCasting,
    /// A warning that the active filter turned into an error.
    Warning,
    /// An error raised by foreign code (for example a Python exception coming
    /// out of an object loop). See [`Detail::Foreign`].
    Foreign,
}

impl ErrorKind {
    /// Name of the corresponding Python exception.
    pub fn python_name(self) -> &'static str {
        use ErrorKind::*;
        match self {
            Value => "ValueError",
            Type => "TypeError",
            Index => "IndexError",
            Key => "KeyError",
            Attribute => "AttributeError",
            Axis => "AxisError",
            ZeroDivision => "ZeroDivisionError",
            Overflow => "OverflowError",
            FloatingPoint => "FloatingPointError",
            Memory => "MemoryError",
            NotImplemented => "NotImplementedError",
            Runtime => "RuntimeError",
            Recursion => "RecursionError",
            Buffer => "BufferError",
            Os => "OSError",
            Eof => "EOFError",
            UnicodeEncode => "UnicodeEncodeError",
            UnicodeDecode => "UnicodeDecodeError",
            Assertion => "AssertionError",
            LinAlg => "LinAlgError",
            TooHard => "TooHardError",
            DTypePromotion => "DTypePromotionError",
            UFuncNoLoop => "_UFuncNoLoopError",
            UFuncBinaryResolution => "_UFuncBinaryResolutionError",
            UFuncInputCasting => "_UFuncInputCastingError",
            UFuncOutputCasting => "_UFuncOutputCastingError",
            Warning => "Warning",
            Foreign => "Exception",
        }
    }
}

/// Structured data attached to some errors, so that bindings can rebuild the
/// exact exception object.
#[derive(Debug)]
#[non_exhaustive]
pub enum Detail {
    None,
    Axis { axis: isize, ndim: usize, prefix: Option<String> },
    UFuncTypes { ufunc: String, dtypes: Vec<Option<DType>> },
    UFuncCast { ufunc: String, casting: Casting, from: DType, to: DType, index: usize },
    Memory { shape: Vec<usize>, dtype: DType },
    Foreign(Box<dyn std::error::Error + Send + Sync + 'static>),
}

#[derive(Debug)]
struct Inner {
    kind: ErrorKind,
    message: String,
    detail: Detail,
}

/// Error returned by rustynumpy operations.
pub struct Error(Box<Inner>);

impl Error {
    #[cold]
    pub fn new(kind: ErrorKind, message: impl Into<String>) -> Self {
        Self::with_detail(kind, message, Detail::None)
    }

    #[cold]
    pub fn with_detail(kind: ErrorKind, message: impl Into<String>, detail: Detail) -> Self {
        Error(Box::new(Inner { kind, message: message.into(), detail }))
    }

    pub fn value(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Value, message)
    }
    pub fn type_(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Type, message)
    }
    pub fn index(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Index, message)
    }
    pub fn overflow(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Overflow, message)
    }
    pub fn runtime(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::Runtime, message)
    }
    pub fn not_implemented(message: impl Into<String>) -> Self {
        Self::new(ErrorKind::NotImplemented, message)
    }

    /// `AxisError(axis, ndim, msg_prefix)`.
    pub fn axis(axis: isize, ndim: usize, prefix: Option<&str>) -> Self {
        let mut message = format!("axis {axis} is out of bounds for array of dimension {ndim}");
        if let Some(p) = prefix {
            message = format!("{p}: {message}");
        }
        Self::with_detail(
            ErrorKind::Axis,
            message,
            Detail::Axis { axis, ndim, prefix: prefix.map(str::to_owned) },
        )
    }

    /// Wrap an error coming from foreign code unchanged.
    pub fn foreign(err: impl std::error::Error + Send + Sync + 'static) -> Self {
        let message = err.to_string();
        Self::with_detail(ErrorKind::Foreign, message, Detail::Foreign(Box::new(err)))
    }

    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }
    pub fn message(&self) -> &str {
        &self.0.message
    }
    pub fn detail(&self) -> &Detail {
        &self.0.detail
    }
    /// Split into parts, giving ownership of a foreign payload.
    pub fn into_parts(self) -> (ErrorKind, String, Detail) {
        let inner = *self.0;
        (inner.kind, inner.message, inner.detail)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind().python_name(), self.message())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

impl std::error::Error for Error {}

/// `bail!(Value, "x = {}", x)` returns early with an [`Error`] of that kind.
#[macro_export]
macro_rules! bail {
    ($kind:ident, $($arg:tt)+) => {
        return ::core::result::Result::Err($crate::error::Error::new(
            $crate::error::ErrorKind::$kind,
            ::std::format!($($arg)+),
        ))
    };
}

/// `err!(Value, "x = {}", x)` builds an [`Error`] of that kind.
#[macro_export]
macro_rules! err {
    ($kind:ident, $($arg:tt)+) => {
        $crate::error::Error::new($crate::error::ErrorKind::$kind, ::std::format!($($arg)+))
    };
}
