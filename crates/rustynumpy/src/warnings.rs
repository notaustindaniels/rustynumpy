//! Warnings: what NumPy tells about results that are probably not what was meant.
//!
//! They are off unless the program asks for them, since a library must not print anything on
//! its own. [`set_handler`] is for programs, [`catch`] for a part of one:
//!
//! ```
//! # use rustynumpy as np;
//! let (mean, warnings) = np::warnings::catch(|| np::mean(np::array([0.0; 0]), ()));
//! assert!(np::isnan(mean?)?.item::<bool>()?);
//! assert_eq!(warnings[0].to_string(), "RuntimeWarning: Mean of empty slice");
//! # Ok::<(), np::Error>(())
//! ```

use rustynumpy_core::warn as engine;
use std::cell::RefCell;
use std::fmt;
use std::sync::{Arc, Once, RwLock};

/// The class of a warning.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[non_exhaustive]
pub enum WarningKind {
    /// `RuntimeWarning`: a calculation divided by zero, overflowed, or had no data.
    Runtime,
    /// `DeprecationWarning`
    Deprecation,
    /// `FutureWarning`
    Future,
    /// `UserWarning`
    User,
    /// `numpy.exceptions.VisibleDeprecationWarning`
    VisibleDeprecation,
    /// `numpy.exceptions.ComplexWarning`: an imaginary part was discarded.
    Complex,
    /// `numpy.exceptions.RankWarning`: a polynomial could not be fitted well.
    Rank,
}

impl WarningKind {
    /// The name of the class in Python.
    pub const fn name(self) -> &'static str {
        match self {
            WarningKind::Runtime => "RuntimeWarning",
            WarningKind::Deprecation => "DeprecationWarning",
            WarningKind::Future => "FutureWarning",
            WarningKind::User => "UserWarning",
            WarningKind::VisibleDeprecation => "VisibleDeprecationWarning",
            WarningKind::Complex => "ComplexWarning",
            WarningKind::Rank => "RankWarning",
        }
    }
}

/// A warning. Shows itself as `RuntimeWarning: Mean of empty slice`.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub struct Warning {
    /// Its class in Python.
    pub kind: WarningKind,
    /// What it says.
    pub message: String,
}

impl fmt::Display for Warning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}: {}", self.kind.name(), self.message)
    }
}

type Handler = Arc<dyn Fn(&Warning) + Send + Sync>;

static HANDLER: RwLock<Option<Handler>> = RwLock::new(None);

thread_local! {
    /// What [`catch`] has collected so far, one list for each call that is running.
    static CAUGHT: RefCell<Vec<Vec<Warning>>> = const { RefCell::new(Vec::new()) };
}

/// Calls a function for each warning, on the thread that caused it:
///
/// ```
/// # use rustynumpy as np;
/// np::warnings::set_handler(|warning| eprintln!("{warning}"));
/// ```
///
/// This applies to the whole process. It is up to the program and not to the libraries it uses,
/// like [`std::panic::set_hook`]. The handler may cause warnings and may install another one.
///
/// Python has nothing to do with it: a module for Python that is written with this crate has a
/// handler and settings of its own, and the filters of Python's module `warnings` only apply if
/// the handler calls that.
pub fn set_handler(handler: impl Fn(&Warning) + Send + Sync + 'static) {
    static INSTALL: Once = Once::new();
    INSTALL.call_once(|| {
        engine::set_hook(forward);
        crate::errstate::report_always();
    });
    let handler: Handler = Arc::new(handler);
    let mut place = HANDLER.write().unwrap_or_else(|error| error.into_inner());
    let previous = place.replace(handler);
    drop(place);
    // Only now, since what it owns may do anything when it is dropped.
    drop(previous);
}

/// Runs a function and returns the warnings that it caused on this thread, besides its result.
/// The handler does not get them.
pub fn catch<R>(f: impl FnOnce() -> R) -> (R, Vec<Warning>) {
    /// Ends the collection, also after a panic.
    struct Collection;
    impl Drop for Collection {
        fn drop(&mut self) {
            CAUGHT.with_borrow_mut(|lists| lists.pop());
        }
    }

    CAUGHT.with_borrow_mut(|lists| lists.push(Vec::new()));
    let collection = Collection;
    let result = crate::errstate::reported(|| engine::with_hook(forward, f));
    let warnings = CAUGHT.with_borrow_mut(|lists| lists.last_mut().map(std::mem::take));
    drop(collection);
    (result, warnings.unwrap_or_default())
}

/// Warns the program.
#[cold]
pub(crate) fn warn(kind: WarningKind, message: impl Into<String>) {
    let warning = Warning {
        kind,
        message: message.into(),
    };
    let warning = CAUGHT.with_borrow_mut(|lists| match lists.last_mut() {
        Some(list) => {
            list.push(warning);
            None
        }
        None => Some(warning),
    });
    if let Some(warning) = warning {
        // The lock is not held while the handler runs, which may do whatever it likes.
        let handler = HANDLER
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .clone();
        if let Some(handler) = handler {
            handler(&warning);
        }
    }
}

/// What the engine calls for its warnings.
fn forward(kind: engine::WarningKind, message: &str) -> rustynumpy_core::Result<()> {
    let kind = match kind {
        engine::WarningKind::Runtime => WarningKind::Runtime,
        engine::WarningKind::Deprecation => WarningKind::Deprecation,
        engine::WarningKind::Future => WarningKind::Future,
        engine::WarningKind::VisibleDeprecation => WarningKind::VisibleDeprecation,
        engine::WarningKind::Complex => WarningKind::Complex,
        _ => WarningKind::User,
    };
    warn(kind, message);
    Ok(())
}
