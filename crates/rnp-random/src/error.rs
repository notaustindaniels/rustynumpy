//! The error type shared by the whole crate.
//!
//! NumPy's Cython layer raises Python exceptions; [`RandomError`] carries the
//! same exception class and the same message, so that a Python binding can
//! re-raise it unchanged.

use std::borrow::Cow;
use std::fmt;

/// The Python exception class NumPy uses for an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ErrorKind {
    /// `ValueError`
    Value,
    /// `TypeError`
    Type,
    /// `OverflowError`
    Overflow,
    /// `MemoryError`
    Memory,
}

/// An invalid argument, described with NumPy's own wording.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct RandomError {
    kind: ErrorKind,
    message: Cow<'static, str>,
}

/// Result alias used throughout the crate.
pub type Result<T> = std::result::Result<T, RandomError>;

impl RandomError {
    /// Creates an error of the given kind.
    pub fn new(kind: ErrorKind, message: impl Into<Cow<'static, str>>) -> RandomError {
        RandomError {
            kind,
            message: message.into(),
        }
    }

    /// A `ValueError`.
    pub fn value(message: impl Into<Cow<'static, str>>) -> RandomError {
        RandomError::new(ErrorKind::Value, message)
    }

    /// A `TypeError`.
    pub fn type_error(message: impl Into<Cow<'static, str>>) -> RandomError {
        RandomError::new(ErrorKind::Type, message)
    }

    /// An `OverflowError`.
    pub fn overflow(message: impl Into<Cow<'static, str>>) -> RandomError {
        RandomError::new(ErrorKind::Overflow, message)
    }

    /// A `MemoryError`.
    pub fn memory(message: impl Into<Cow<'static, str>>) -> RandomError {
        RandomError::new(ErrorKind::Memory, message)
    }

    /// The matching Python exception class.
    pub fn kind(&self) -> ErrorKind {
        self.kind
    }

    /// The message, worded exactly as in NumPy.
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for RandomError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for RandomError {}
