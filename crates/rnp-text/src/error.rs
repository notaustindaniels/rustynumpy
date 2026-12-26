//! The error type shared by the whole crate.
//!
//! NumPy reports problems by setting a Python exception.  An [`Error`] carries
//! what is needed to raise the same one: the exception class, the exact
//! message and, where NumPy chains exceptions, the cause.

use std::borrow::Cow;
use std::fmt;

/// Python exception class to raise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ErrorKind {
    /// `ValueError`
    Value,
    /// `TypeError`
    Type,
    /// `OverflowError`
    Overflow,
    /// `MemoryError`
    Memory,
    /// `OSError`
    Os,
}

impl ErrorKind {
    /// Name of the Python exception class.
    pub fn python_name(self) -> &'static str {
        match self {
            ErrorKind::Value => "ValueError",
            ErrorKind::Type => "TypeError",
            ErrorKind::Overflow => "OverflowError",
            ErrorKind::Memory => "MemoryError",
            ErrorKind::Os => "OSError",
        }
    }
}

/// An error with the wording of NumPy's exception.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Error {
    kind: ErrorKind,
    message: Cow<'static, str>,
    cause: Option<Box<Error>>,
}

/// `Result` with this crate's [`Error`] as the default error type.
pub type Result<T, E = Error> = std::result::Result<T, E>;

impl Error {
    /// Creates an error of the given kind.
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> Self {
        Error {
            kind,
            message: message.into(),
            cause: None,
        }
    }

    pub(crate) fn value(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(ErrorKind::Value, message)
    }

    pub(crate) fn type_error(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(ErrorKind::Type, message)
    }

    pub(crate) fn overflow(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(ErrorKind::Overflow, message)
    }

    pub(crate) fn memory(message: impl Into<Cow<'static, str>>) -> Self {
        Self::new(ErrorKind::Memory, message)
    }

    /// Attaches the exception this one was raised from (`__cause__`).
    #[must_use]
    pub fn with_cause(mut self, cause: Option<Error>) -> Self {
        self.cause = cause.map(Box::new);
        self
    }

    /// The exception class to raise.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The exception message.  Empty for a bare `MemoryError`.
    pub fn message(&self) -> &str {
        &self.message
    }

    /// The exception to set as `__cause__`, if NumPy chains one.
    pub fn cause(&self) -> Option<&Error> {
        self.cause.as_deref()
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.python_name(), self.message)
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        self.cause
            .as_deref()
            .map(|e| e as &(dyn std::error::Error + 'static))
    }
}
