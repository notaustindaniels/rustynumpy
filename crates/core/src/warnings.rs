//! Warnings, routed through a replaceable handler.
//!
//! NumPy reports recoverable numerical problems and deprecated usage through
//! Python's `warnings` module. Here [`warn`] calls the installed handler, which
//! may turn the warning into an error. Without a handler warnings are dropped,
//! so library users never get surprise output.

use std::io::Write;
use std::sync::RwLock;

use crate::error::Result;

/// Warning categories used by NumPy.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum Category {
    Runtime,
    Deprecation,
    PendingDeprecation,
    Future,
    User,
    /// `SyntaxWarning`, about literals in file headers
    Syntax,
    /// `ImportWarning`
    Import,
    /// `numpy.exceptions.ComplexWarning`
    Complex,
    /// `numpy.exceptions.VisibleDeprecationWarning`
    VisibleDeprecation,
    /// `numpy.exceptions.RankWarning`
    Rank,
    /// `ConversionWarning` from `genfromtxt`
    Conversion,
    /// `numpy.ma.core.MaskedArrayFutureWarning`, a kind of `FutureWarning`
    MaskedArrayFuture,
}

impl Category {
    pub fn python_name(self) -> &'static str {
        match self {
            Category::Runtime => "RuntimeWarning",
            Category::Deprecation => "DeprecationWarning",
            Category::PendingDeprecation => "PendingDeprecationWarning",
            Category::Future => "FutureWarning",
            Category::User => "UserWarning",
            Category::Syntax => "SyntaxWarning",
            Category::Import => "ImportWarning",
            Category::Complex => "ComplexWarning",
            Category::VisibleDeprecation => "VisibleDeprecationWarning",
            Category::Rank => "RankWarning",
            Category::Conversion => "ConversionWarning",
            Category::MaskedArrayFuture => "MaskedArrayFutureWarning",
        }
    }
}

/// Receives every warning. Returning `Err` aborts the operation.
pub type Handler = fn(Category, &str) -> Result<()>;

static HANDLER: RwLock<Option<Handler>> = RwLock::new(None);

/// Install (or with `None` remove) the process-wide handler, returning the
/// previous one.
pub fn set_handler(handler: Option<Handler>) -> Option<Handler> {
    let mut slot = HANDLER.write().unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *slot, handler)
}

/// A handler that prints `RuntimeWarning: ...` to standard error.
pub fn print_to_stderr(category: Category, message: &str) -> Result<()> {
    // A closed or full standard error is no reason to fail.
    let _ = writeln!(std::io::stderr(), "{}: {}", category.python_name(), message);
    Ok(())
}

/// Issue a warning.
#[cold]
pub fn warn(category: Category, message: &str) -> Result<()> {
    let handler = *HANDLER.read().unwrap_or_else(|e| e.into_inner());
    match handler {
        Some(h) => h(category, message),
        None => Ok(()),
    }
}
