//! The error type used by every fallible operation.
//!
//! [`Error`] is one pointer wide so that `Result<(), Error>` is cheap to return
//! from inner loops. Each [`ErrorKind`] names the Python exception NumPy raises
//! in the same situation, and messages follow NumPy's wording.

use std::borrow::Cow;
use std::fmt;

use crate::args::Casting;
use crate::dtype::{DType, TypeArg};

/// Result alias used throughout the crate.
pub type Result<T, E = Error> = std::result::Result<T, E>;

macro_rules! kinds {
    ($($(#[$doc:meta])* $kind:ident => $python:literal,)*) => {
        /// Which exception NumPy raises for this failure.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[non_exhaustive]
        pub enum ErrorKind {
            $(
                #[doc = concat!("`", $python, "`")]
                $(#[$doc])*
                $kind,
            )*
        }

        impl ErrorKind {
            /// Name of the corresponding Python exception.
            pub fn python_name(self) -> &'static str {
                match self {
                    $(ErrorKind::$kind => $python,)*
                }
            }
        }
    };
}

kinds! {
    Value => "ValueError",
    Type => "TypeError",
    Index => "IndexError",
    Key => "KeyError",
    Attribute => "AttributeError",
    Name => "NameError",
    /// from `numpy.exceptions`: both a `ValueError` and an `IndexError`
    Axis => "AxisError",
    ZeroDivision => "ZeroDivisionError",
    Overflow => "OverflowError",
    FloatingPoint => "FloatingPointError",
    /// (`numpy._core._exceptions._ArrayMemoryError` when a shape is attached)
    Memory => "MemoryError",
    NotImplemented => "NotImplementedError",
    Runtime => "RuntimeError",
    Recursion => "RecursionError",
    Buffer => "BufferError",
    Os => "OSError",
    FileNotFound => "FileNotFoundError",
    Eof => "EOFError",
    Lookup => "LookupError",
    Syntax => "SyntaxError",
    System => "SystemError",
    StopIteration => "StopIteration",
    /// (the base class of the next two)
    Unicode => "UnicodeError",
    UnicodeEncode => "UnicodeEncodeError",
    UnicodeDecode => "UnicodeDecodeError",
    Assertion => "AssertionError",
    BadZipFile => "BadZipFile",
    /// from `zlib`
    Zlib => "error",
    /// from `pickle`
    Unpickling => "UnpicklingError",
    /// from `tokenize`
    Token => "TokenError",
    /// from `numpy.linalg`: a `ValueError`
    LinAlg => "LinAlgError",
    /// from `numpy.ma`
    Mask => "MaskError",
    /// from `numpy.ma`
    MaskedArray => "MAError",
    /// from `numpy.polynomial.polyutils`
    PolyDomain => "PolyDomainError",
    /// from `numpy.exceptions`: a `RuntimeError`
    TooHard => "TooHardError",
    /// from `numpy.exceptions`: a `TypeError`
    DTypePromotion => "DTypePromotionError",
    /// from `numpy._core._exceptions`: a `TypeError`
    UFuncNoLoop => "_UFuncNoLoopError",
    /// from `numpy._core._exceptions`: a `_UFuncNoLoopError`
    UFuncBinaryResolution => "_UFuncBinaryResolutionError",
    /// from `numpy._core._exceptions`: a `TypeError`
    UFuncInputCasting => "_UFuncInputCastingError",
    /// from `numpy._core._exceptions`: a `TypeError`
    UFuncOutputCasting => "_UFuncOutputCastingError",
    /// (a warning that the active filter turned into an error)
    Warning => "Warning",
    /// (raised by foreign code, for example by a Python object in an object
    /// loop; see [`Detail::Foreign`])
    Foreign => "Exception",
}

/// Structured data attached to some errors, so that bindings can rebuild the
/// exact exception object.
#[derive(Debug)]
#[non_exhaustive]
pub enum Detail {
    None,
    Axis {
        axis: isize,
        ndim: usize,
        prefix: Option<String>,
    },
    /// Operand types of a ufunc call without a loop; `None` for outputs.
    UFuncTypes {
        ufunc: String,
        dtypes: Vec<Option<TypeArg>>,
    },
    UFuncCast {
        ufunc: String,
        casting: Casting,
        from: DType,
        to: DType,
        index: usize,
    },
    Memory {
        shape: Vec<usize>,
        dtype: DType,
    },
    /// The arguments of a `UnicodeEncodeError`.
    Encode {
        encoding: &'static str,
        text: Vec<u32>,
        start: usize,
        end: usize,
        reason: &'static str,
    },
    /// The arguments of a `UnicodeDecodeError`.
    Decode {
        encoding: &'static str,
        bytes: Vec<u8>,
        start: usize,
        end: usize,
        reason: &'static str,
    },
    Foreign(Box<dyn std::error::Error + Send + Sync + 'static>),
}

struct Inner {
    kind: ErrorKind,
    /// Empty for foreign errors, which are formatted on demand.
    message: String,
    detail: Detail,
    cause: Option<Error>,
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
        Error(Box::new(Inner { kind, message: message.into(), detail, cause: None }))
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

    /// `UnicodeEncodeError(encoding, text, start, end, reason)`: the characters `start..end` cannot
    /// be encoded. Like Python's class it accepts any positions.
    pub fn unicode_encode(
        encoding: &'static str,
        text: &[u32],
        start: usize,
        end: usize,
        reason: &'static str,
    ) -> Self {
        let single = text.get(start).filter(|_| end == start + 1);
        let message = if let Some(&c) = single {
            let escaped = match c {
                c @ 0..=0xff => format!("\\x{c:02x}"),
                c @ 0..=0xffff => format!("\\u{c:04x}"),
                c => format!("\\U{c:08x}"),
            };
            format!(
                "'{encoding}' codec can't encode character '{escaped}' in position {start}: {reason}"
            )
        } else {
            format!(
                "'{encoding}' codec can't encode characters in position {start}-{}: {reason}",
                end as i128 - 1
            )
        };
        Self::with_detail(
            ErrorKind::UnicodeEncode,
            message,
            Detail::Encode { encoding, text: text.to_vec(), start, end, reason },
        )
    }

    /// `UnicodeDecodeError(encoding, bytes, start, end, reason)`: `bytes[start..end]` is no text.
    pub fn unicode_decode(
        encoding: &'static str,
        bytes: &[u8],
        start: usize,
        end: usize,
        reason: &'static str,
    ) -> Self {
        let single = bytes.get(start).filter(|_| end == start + 1);
        let message = match single {
            Some(&byte) => format!(
                "'{encoding}' codec can't decode byte 0x{byte:02x} in position {start}: {reason}"
            ),
            None => format!(
                "'{encoding}' codec can't decode bytes in position {start}-{}: {reason}",
                end as i128 - 1
            ),
        };
        Self::with_detail(
            ErrorKind::UnicodeDecode,
            message,
            Detail::Decode { encoding, bytes: bytes.to_vec(), start, end, reason },
        )
    }

    /// Wrap an error coming from foreign code unchanged. It is not formatted
    /// here: that could run arbitrary code or be wasted work.
    pub fn foreign(err: impl std::error::Error + Send + Sync + 'static) -> Self {
        Self::with_detail(ErrorKind::Foreign, String::new(), Detail::Foreign(Box::new(err)))
    }

    /// `raise self from cause`.
    pub fn with_cause(mut self, cause: Error) -> Self {
        self.0.cause = Some(cause);
        self
    }

    pub fn kind(&self) -> ErrorKind {
        self.0.kind
    }
    /// `str(exception)`.
    pub fn message(&self) -> Cow<'_, str> {
        match &self.0.detail {
            Detail::Foreign(e) => Cow::Owned(e.to_string()),
            _ => Cow::Borrowed(&self.0.message),
        }
    }
    pub fn detail(&self) -> &Detail {
        &self.0.detail
    }
    /// The error given to [`Error::with_cause`].
    pub fn cause(&self) -> Option<&Error> {
        self.0.cause.as_ref()
    }
    /// Is this a `TypeError` or one of its subclasses (`except TypeError`)?
    pub fn is_type_error(&self) -> bool {
        use ErrorKind::*;
        matches!(
            self.kind(),
            Type | DTypePromotion
                | UFuncNoLoop
                | UFuncBinaryResolution
                | UFuncInputCasting
                | UFuncOutputCasting
        )
    }
    /// Is this a `ValueError` or one of its subclasses (`except ValueError`)?
    pub fn is_value_error(&self) -> bool {
        use ErrorKind::*;
        matches!(self.kind(), Value | Axis | Unicode | UnicodeEncode | UnicodeDecode | LinAlg)
    }
    /// Split into kind, message, detail and cause, giving ownership of a foreign
    /// payload. The message of a foreign error is empty.
    pub fn into_parts(self) -> (ErrorKind, String, Detail, Option<Error>) {
        let inner = *self.0;
        (inner.kind, inner.message, inner.detail, inner.cause)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind().python_name(), self.message())?;
        if let Some(c) = self.cause() {
            write!(f, " (caused by {c:?})")?;
        }
        Ok(())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match (&self.0.detail, &self.0.cause) {
            (Detail::Foreign(e), _) => Some(&**e),
            (_, Some(c)) => Some(c),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(e: std::io::Error) -> Error {
        let kind = match e.kind() {
            std::io::ErrorKind::NotFound => ErrorKind::FileNotFound,
            std::io::ErrorKind::UnexpectedEof => ErrorKind::Eof,
            _ => ErrorKind::Os,
        };
        Error::new(kind, e.to_string())
    }
}

/// `bail!(Value, "x = {}", x)` returns early with an [`Error`] of that kind.
#[doc(hidden)]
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
#[doc(hidden)]
#[macro_export]
macro_rules! err {
    ($kind:ident, $($arg:tt)+) => {
        $crate::error::Error::new($crate::error::ErrorKind::$kind, ::std::format!($($arg)+))
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn foreign_errors_are_formatted_on_demand() {
        let e = Error::foreign(std::io::Error::other("boom"));
        assert_eq!((e.kind(), &*e.message()), (ErrorKind::Foreign, "boom"));
        assert!(e.into_parts().1.is_empty());
    }

    /// Expected texts are those of `"a\ud800b".encode()` and so on in Python 3.13.
    #[test]
    fn encoding_errors_read_like_pythons() {
        let e = Error::unicode_encode("utf-8", &[97, 0xd800, 98], 1, 2, "surrogates not allowed");
        assert_eq!(
            e.message(),
            "'utf-8' codec can't encode character '\\ud800' in position 1: surrogates not allowed"
        );
        let e = Error::unicode_encode("ascii", &[0xe9, 0x1f600], 0, 2, "ordinal not in range(128)");
        assert_eq!(
            e.message(),
            "'ascii' codec can't encode characters in position 0-1: ordinal not in range(128)"
        );
        assert!(matches!(e.detail(), Detail::Encode { start: 0, end: 2, .. }));
        let e = Error::unicode_decode("utf-8", b"a\xff", 1, 2, "invalid start byte");
        assert_eq!(
            e.message(),
            "'utf-8' codec can't decode byte 0xff in position 1: invalid start byte"
        );
        assert!(matches!(e.detail(), Detail::Decode { start: 1, end: 2, .. }));
        let e = Error::unicode_decode("utf-8", b"\xe2\x82", 0, 2, "unexpected end of data");
        assert_eq!(
            e.message(),
            "'utf-8' codec can't decode bytes in position 0-1: unexpected end of data"
        );
        // `UnicodeEncodeError` takes positions outside of the text as well.
        for (start, end, positions) in [(1, 2, "1-1"), (0, 0, "0--1"), (3, 1, "3-0")] {
            let e = Error::unicode_encode("ascii", &[97], start, end, "why");
            let text =
                format!("'ascii' codec can't encode characters in position {positions}: why");
            assert_eq!(e.message(), text);
        }
    }

    #[test]
    fn causes_are_chained() {
        let e = err!(UFuncNoLoop, "no loop").with_cause(err!(DTypePromotion, "no common dtype"));
        assert!(e.is_type_error() && e.cause().unwrap().is_type_error());
        assert_eq!(
            format!("{e:?}"),
            "_UFuncNoLoopError: no loop (caused by DTypePromotionError: no common dtype)"
        );
    }
}
