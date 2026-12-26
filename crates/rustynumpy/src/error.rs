//! Errors: the exception that NumPy raises, its message, and the line of the program.
//!
//! Functions inside of the crate return the engine's `Result`. Public functions are marked
//! with `#[track_caller]` and convert the error with `?`, which adds where they were called.

use rustynumpy_core as engine;
use std::borrow::Cow;
use std::fmt;
use std::panic::Location;

/// What almost every function of this crate returns.
pub type Result<T, E = Error> = std::result::Result<T, E>;

/// Why a function failed: the exception that NumPy raises, with its message.
///
/// A program that returns such an error from `main` prints the class of the exception, the
/// message, and where it called the function that failed:
///
/// ```text
/// Error: ValueError: operands could not be broadcast together with shapes (3,4) (3,)
///    at src/main.rs:5:15
/// ```
///
/// The texts are those of NumPy 2.5 and may change in later versions, like NumPy's. To find out
/// what went wrong, use [`is`](Error::is).
pub struct Error {
    inner: engine::Error,
    location: Option<&'static Location<'static>>,
}

macro_rules! kinds {
    ($($(#[$doc:meta])* $kind:ident = $name:literal,)*) => {
        /// The class of an exception.
        ///
        /// The classes of Python and NumPy form a hierarchy, for which there is
        /// [`is`](ErrorKind::is): an `AxisError` is a `ValueError` and an `IndexError`.
        #[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
        #[non_exhaustive]
        pub enum ErrorKind {
            $(#[doc = concat!("`", $name, "`")] $(#[$doc])* $kind,)*
        }

        impl ErrorKind {
            /// The name of the class in Python.
            pub const fn name(self) -> &'static str {
                match self {
                    $(ErrorKind::$kind => $name,)*
                }
            }

            fn to_engine(self) -> engine::ErrorKind {
                match self {
                    $(ErrorKind::$kind => engine::ErrorKind::$kind,)*
                }
            }

            fn from_engine(kind: engine::ErrorKind) -> ErrorKind {
                match kind {
                    $(engine::ErrorKind::$kind => ErrorKind::$kind,)*
                    // Exceptions of a host, of which there is none here.
                    _ => ErrorKind::Runtime,
                }
            }
        }
    };
}

kinds! {
    Value = "ValueError",
    Type = "TypeError",
    Index = "IndexError",
    Attribute = "AttributeError",
    Key = "KeyError",
    Overflow = "OverflowError",
    ZeroDivision = "ZeroDivisionError",
    FloatingPoint = "FloatingPointError",
    Memory = "MemoryError",
    Runtime = "RuntimeError",
    NotImplemented = "NotImplementedError",
    Recursion = "RecursionError",
    Os = "OSError",
    Eof = "EOFError",
    Buffer = "BufferError",
    System = "SystemError",
    UnicodeEncode = "UnicodeEncodeError",
    UnicodeDecode = "UnicodeDecodeError",
    /// in `numpy.exceptions`
    Axis = "AxisError",
    /// in `numpy.exceptions`
    DTypePromotion = "DTypePromotionError",
    /// in `numpy.exceptions`
    TooHard = "TooHardError",
    /// in `numpy.linalg`
    LinAlg = "LinAlgError",
    /// in `numpy.ma`
    Mask = "MaskError",
    /// A ufunc has no loop for these dtypes, or must not cast to them.
    UFunc = "UFuncTypeError",
}

impl ErrorKind {
    /// `issubclass(self, other)`
    pub const fn is(self, other: ErrorKind) -> bool {
        use ErrorKind::*;
        self as u8 == other as u8
            || matches!(
                (self, other),
                (Axis, Value | Index)
                    | (LinAlg | UnicodeEncode | UnicodeDecode, Value)
                    | (UFunc | DTypePromotion, Type)
                    | (NotImplemented | Recursion | TooHard, Runtime)
            )
    }
}

impl Error {
    /// An error for functions of your own that return [`np::Result`](Result).
    #[track_caller]
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Error {
        engine::Error::new(kind.to_engine(), message).into()
    }

    /// The class of the exception. Later versions may return a more specific one where NumPy
    /// does so, therefore better ask with [`is`](Error::is).
    pub fn kind(&self) -> ErrorKind {
        ErrorKind::from_engine(self.inner.kind())
    }

    /// Whether `except kind:` catches it.
    pub fn is(&self, kind: ErrorKind) -> bool {
        self.kind().is(kind)
    }

    /// `str(exception)`
    pub fn message(&self) -> &str {
        self.inner.message()
    }

    /// Where the program called the function that failed.
    pub fn location(&self) -> Option<&'static Location<'static>> {
        self.location
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.inner, f)
    }
}

impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind().name(), self.message().trim_end())?;
        if let Some(location) = self.location {
            write!(f, "\n   at {location}")?;
        }
        Ok(())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        std::error::Error::source(&self.inner)
    }
}

#[doc(hidden)]
impl From<engine::Error> for Error {
    #[track_caller]
    fn from(inner: engine::Error) -> Error {
        Error {
            inner,
            location: Some(Location::caller()),
        }
    }
}

/// For functions inside of the crate that call public ones.
#[doc(hidden)]
impl From<Error> for engine::Error {
    fn from(error: Error) -> engine::Error {
        error.inner
    }
}

impl From<std::io::Error> for Error {
    #[track_caller]
    fn from(error: std::io::Error) -> Error {
        let kind = match error.kind() {
            std::io::ErrorKind::UnexpectedEof => ErrorKind::Eof,
            _ => ErrorKind::Os,
        };
        Error::new(kind, error.to_string())
    }
}

/// What operators do with an error.
#[cold]
#[inline(never)]
#[track_caller]
pub(crate) fn fail(error: Error) -> ! {
    panic!("{}: {}", error.kind().name(), error.message().trim_end())
}

/// For operators, which cannot return an error.
///
/// Not `unwrap_or_else`: the location of the caller gets lost in a closure.
#[inline]
#[track_caller]
pub(crate) fn unwrap<T>(result: engine::Result<T>) -> T {
    match result {
        Ok(value) => value,
        Err(error) => fail(error.into()),
    }
}
