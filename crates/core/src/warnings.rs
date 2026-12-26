//! Warnings, routed through a replaceable handler.
//!
//! NumPy reports recoverable numerical problems and deprecated usage through
//! Python's `warnings` module. Here [`warn`] calls the installed handler, which
//! may turn the warning into an error. Without a handler warnings are dropped,
//! so library users never get surprise output. [`record`] collects those of one
//! computation instead.

use std::cell::RefCell;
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
        }
    }

    /// `issubclass(self, other)`
    ///
    /// ```
    /// use rustynumpy_core::warnings::Category;
    /// assert!(Category::Complex.is_a(Category::Runtime));
    /// assert!(!Category::Runtime.is_a(Category::Complex));
    /// ```
    pub fn is_a(self, other: Category) -> bool {
        let base = match self {
            Category::Complex | Category::Rank => Category::Runtime,
            Category::VisibleDeprecation | Category::Conversion => Category::User,
            category => category,
        };
        self == other || base == other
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

/// A warning that [`record`] has caught.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Warning {
    pub category: Category,
    pub message: String,
}

/// What one call of [`record`] waits for, and what it has got so far.
struct Recorder {
    category: Option<Category>,
    warnings: Vec<Warning>,
}

thread_local! {
    /// The active calls of [`record`] on this thread, the innermost last.
    static RECORDERS: RefCell<Vec<Recorder>> = const { RefCell::new(Vec::new()) };
}

/// Call `f` and collect the warnings of this category that it issues on this
/// thread, or all with `None`. They reach neither the installed handler nor
/// surrounding calls of this function; other warnings do.
///
/// ```
/// use rustynumpy_core::{umath, warnings::{Category, record}};
/// let (result, caught) = record(Some(Category::Runtime), || umath::log(0.0));
/// assert_eq!(result?.item::<f64>()?, f64::NEG_INFINITY);
/// assert_eq!(caught[0].message, "divide by zero encountered in log");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn record<R>(category: Option<Category>, f: impl FnOnce() -> R) -> (R, Vec<Warning>) {
    /// Removes the recorder even if `f` panics.
    struct Guard;
    impl Drop for Guard {
        fn drop(&mut self) {
            RECORDERS.with_borrow_mut(|all| all.pop());
        }
    }
    RECORDERS.with_borrow_mut(|all| all.push(Recorder { category, warnings: Vec::new() }));
    let guard = Guard;
    let result = f();
    let own = |all: &mut Vec<Recorder>| all.last_mut().map(|r| std::mem::take(&mut r.warnings));
    let warnings = RECORDERS.with_borrow_mut(own).unwrap_or_default();
    drop(guard);
    (result, warnings)
}

/// Give the warning to the innermost [`record`] that waits for it, if there is one.
fn is_recorded(category: Category, message: &str) -> bool {
    RECORDERS.with_borrow_mut(|all| {
        let waits = |r: &&mut Recorder| r.category.is_none_or(|c| category.is_a(c));
        let Some(recorder) = all.iter_mut().rev().find(waits) else { return false };
        recorder.warnings.push(Warning { category, message: message.to_owned() });
        true
    })
}

/// Issue a warning.
#[cold]
pub fn warn(category: Category, message: &str) -> Result<()> {
    if is_recorded(category, message) {
        return Ok(());
    }
    let handler = *HANDLER.read().unwrap_or_else(|e| e.into_inner());
    match handler {
        Some(h) => h(category, message),
        None => Ok(()),
    }
}
