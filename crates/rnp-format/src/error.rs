//! The error type shared by the formatting and parsing functions.

use std::borrow::Cow;
use std::fmt;
use std::ops::Range;

/// The Python exception that NumPy raises for an [`Error`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    ValueError,
    TypeError,
    OverflowError,
    RuntimeError,
    UnicodeDecodeError,
}

/// An error with the exception type and the wording that NumPy uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: Cow<'static, str>,
    undecodable: Option<Box<Undecodable>>,
}

/// The arguments of a `UnicodeDecodeError` of the codec "utf-8".
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Undecodable {
    pub object: Box<[u8]>,
    /// Which bytes are at fault.
    pub range: Range<usize>,
    pub reason: &'static str,
}

impl Error {
    pub(crate) fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Error {
        Error {
            kind,
            message: message.into(),
            undecodable: None,
        }
    }

    pub(crate) fn undecodable(details: Undecodable) -> Error {
        let Range { start, end } = details.range;
        let what = match details.object[start..end] {
            [byte] => format!("byte 0x{byte:02x} in position {start}"),
            _ => format!("bytes in position {start}-{}", end - 1),
        };
        Error {
            kind: ErrorKind::UnicodeDecodeError,
            message: format!("'utf-8' codec can't decode {what}: {}", details.reason).into(),
            undecodable: Some(Box::new(details)),
        }
    }

    pub(crate) fn value(message: impl Into<Cow<'static, str>>) -> Error {
        Error::new(ErrorKind::ValueError, message)
    }

    pub(crate) fn overflow(message: impl Into<Cow<'static, str>>) -> Error {
        Error::new(ErrorKind::OverflowError, message)
    }

    /// The Python exception to raise.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message of the Python exception.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The arguments of a [`UnicodeDecodeError`](ErrorKind::UnicodeDecodeError).
    pub fn undecodable_details(&self) -> Option<&Undecodable> {
        self.undecodable.as_deref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for Error {}
