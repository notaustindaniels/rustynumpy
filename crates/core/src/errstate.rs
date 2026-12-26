//! What happens when a computation raises floating point errors
//! (`_core/src/umath/extobj.c`, `_core/_ufunc_config.py`).
//!
//! Kernels never look for errors: they leave the hardware status flags alone.
//! Whoever runs a kernel, or a cast outside of a ufunc, wraps it in [`checked`]
//! (or calls [`report`] with the flags), and the active [`ErrState`] decides.

use std::cell::RefCell;
use std::fmt;
use std::io::{self, Write};
use std::str::FromStr;
use std::sync::{Arc, RwLock};

use rustynumpy_math::fpe;
/// Kinds of floating point errors, for [`report`], [`ignoring`] and [`ErrState::with_mode`].
pub use rustynumpy_math::fpe::FpFlags;

use crate::error::{Error, Result};
use crate::warnings::{self, Category};

/// Default number of elements a ufunc buffers when it has to cast.
pub const DEFAULT_BUFSIZE: usize = 8192;

/// Treatment of one kind of floating point error.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ErrMode {
    Ignore,
    /// Issue a `RuntimeWarning`.
    Warn,
    /// Return a `FloatingPointError`.
    Raise,
    /// Call [`ErrCall::call`].
    Call,
    /// Print to standard error.
    Print,
    /// Call [`ErrCall::write`].
    Log,
}

impl ErrMode {
    pub fn as_str(self) -> &'static str {
        match self {
            ErrMode::Ignore => "ignore",
            ErrMode::Warn => "warn",
            ErrMode::Raise => "raise",
            ErrMode::Call => "call",
            ErrMode::Print => "print",
            ErrMode::Log => "log",
        }
    }
}

impl FromStr for ErrMode {
    type Err = Error;
    fn from_str(s: &str) -> Result<ErrMode> {
        use ErrMode::*;
        [Ignore, Warn, Raise, Call, Print, Log]
            .into_iter()
            .find(|m| m.as_str() == s)
            .ok_or_else(|| Error::value(format!("invalid error mode '{s}'")))
    }
}

/// Receiver of errors in the modes [`ErrMode::Call`] and [`ErrMode::Log`].
pub trait ErrCall: Send + Sync {
    /// `func(error, flags)`; `error` is for example "divide by zero".
    fn call(&self, error: &str, flags: FpFlags) -> Result<()>;
    /// `log.write(message)`
    fn write(&self, message: &str) -> Result<()>;
}

/// The settings `np.seterr`, `np.setbufsize` and `np.seterrcall` change.
#[derive(Clone)]
pub struct ErrState {
    pub divide: ErrMode,
    pub over: ErrMode,
    pub under: ErrMode,
    pub invalid: ErrMode,
    /// Elements per buffer in casting ufunc calls.
    pub bufsize: usize,
    pub call: Option<Arc<dyn ErrCall>>,
}

impl Default for ErrState {
    fn default() -> Self {
        ErrState {
            divide: ErrMode::Warn,
            over: ErrMode::Warn,
            under: ErrMode::Ignore,
            invalid: ErrMode::Warn,
            bufsize: DEFAULT_BUFSIZE,
            call: None,
        }
    }
}

impl fmt::Debug for ErrState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{{'divide': '{}', 'over': '{}', 'under': '{}', 'invalid': '{}'}}",
            self.divide.as_str(),
            self.over.as_str(),
            self.under.as_str(),
            self.invalid.as_str()
        )
    }
}

impl ErrState {
    /// Same state with one mode for the given kinds of errors.
    pub fn with_mode(mut self, kinds: FpFlags, mode: ErrMode) -> ErrState {
        for (flag, slot) in [
            (FpFlags::DIVIDE, &mut self.divide),
            (FpFlags::OVERFLOW, &mut self.over),
            (FpFlags::UNDERFLOW, &mut self.under),
            (FpFlags::INVALID, &mut self.invalid),
        ] {
            if kinds.contains(flag) {
                *slot = mode;
            }
        }
        self
    }
}

/// Every kind of error, for [`ignoring`] and [`ErrState::with_mode`].
pub const ALL: FpFlags = FpFlags::ALL;

/// Supplies the state when no [`with`] block is active. The Python extension
/// reads its context variable here.
pub type Provider = fn() -> Result<ErrState>;

static PROVIDER: RwLock<Option<Provider>> = RwLock::new(None);

thread_local! {
    /// The thread's own settings and the active `with` blocks.
    static STATE: RefCell<(ErrState, Vec<ErrState>)> =
        RefCell::new((ErrState::default(), Vec::new()));
}

/// Install (or with `None` remove) the process-wide provider, returning the
/// previous one.
pub fn set_provider(provider: Option<Provider>) -> Option<Provider> {
    let mut slot = PROVIDER.write().unwrap_or_else(|e| e.into_inner());
    std::mem::replace(&mut *slot, provider)
}

/// The active state: the innermost [`with`] block, else the provider, else the
/// thread's settings.
pub fn current() -> Result<ErrState> {
    if let Some(s) = STATE.with_borrow(|s| s.1.last().cloned()) {
        return Ok(s);
    }
    let provider = *PROVIDER.read().unwrap_or_else(|e| e.into_inner());
    match provider {
        Some(p) => p(),
        None => Ok(STATE.with_borrow(|s| s.0.clone())),
    }
}

/// Change this thread's settings, returning the old ones (`np.seterr`,
/// `np.setbufsize`, `np.seterrcall`).
pub fn set(state: ErrState) -> Result<ErrState> {
    if state.bufsize > 10_000_000 {
        return Err(Error::value(format!("Buffer size, {}, is too big", state.bufsize)));
    }
    if state.bufsize < 5 {
        return Err(Error::value(format!("Buffer size, {}, is too small", state.bufsize)));
    }
    if !state.bufsize.is_multiple_of(16) {
        return Err(Error::value(format!(
            "Buffer size, {}, is not a multiple of 16",
            state.bufsize
        )));
    }
    Ok(STATE.with_borrow_mut(|s| std::mem::replace(&mut s.0, state)))
}

/// Run `f` with another state: `with np.errstate(...):`.
pub fn with<R>(state: ErrState, f: impl FnOnce() -> R) -> R {
    struct Pop;
    impl Drop for Pop {
        fn drop(&mut self) {
            // The popped state is dropped outside of the borrow.
            drop(STATE.with_borrow_mut(|s| s.1.pop()));
        }
    }
    STATE.with_borrow_mut(|s| s.1.push(state));
    let _pop = Pop;
    f()
}

/// Run `f` ignoring the given kinds of errors, e.g.
/// `with np.errstate(divide='ignore', invalid='ignore')`.
pub fn ignoring<R>(kinds: FpFlags, f: impl FnOnce() -> Result<R>) -> Result<R> {
    let state = current()?.with_mode(kinds, ErrMode::Ignore);
    with(state, f)
}

/// Apply the active state to errors raised while running `name`, e.g. "divide
/// by zero encountered in {name}".
#[inline]
pub fn report(name: &str, flags: FpFlags) -> Result<()> {
    if flags.is_empty() { Ok(()) } else { report_flags(name, flags) }
}

#[cold]
fn report_flags(name: &str, flags: FpFlags) -> Result<()> {
    let state = current()?;
    for (flag, mode, error) in [
        (FpFlags::DIVIDE, state.divide, "divide by zero"),
        (FpFlags::OVERFLOW, state.over, "overflow"),
        (FpFlags::UNDERFLOW, state.under, "underflow"),
        (FpFlags::INVALID, state.invalid, "invalid value"),
    ] {
        if !flags.contains(flag) {
            continue;
        }
        match mode {
            ErrMode::Ignore => {}
            ErrMode::Warn => {
                let message = format!("{error} encountered in {name}");
                warnings::warn(Category::Runtime, in_buffer(&message))?;
            }
            ErrMode::Raise => crate::bail!(FloatingPoint, "{error} encountered in {name}"),
            ErrMode::Print => {
                // A closed or full standard error is no reason to fail.
                let _ = writeln!(io::stderr(), "Warning: {error} encountered in {name}");
            }
            ErrMode::Call => match &state.call {
                Some(c) => c.call(error, flags)?,
                None => crate::bail!(
                    Name,
                    "python callback specified for {error} (in  {name}) but no function found."
                ),
            },
            ErrMode::Log => match &state.call {
                Some(c) => {
                    let message = format!("Warning: {error} encountered in {name}\n");
                    c.write(in_buffer(&message))?;
                }
                None => crate::bail!(
                    Name,
                    "log specified for {error} (in {name}) but no object with write method found."
                ),
            },
        }
    }
    Ok(())
}

/// What is left of a message in NumPy's `char msg[100]`, which holds those of warnings and logs.
fn in_buffer(message: &str) -> &str {
    let mut end = message.len().min(99);
    while !message.is_char_boundary(end) {
        end -= 1;
    }
    &message[..end]
}

/// Clear the status flags, run `f` and report what it raised under `name`.
///
/// Use this for every conversion or kernel that runs outside of the ufunc
/// engine. The name is NumPy's: `cast`, `dot`, `reduce`, `scalar add`, ...
#[inline]
pub fn checked<R>(name: &str, f: impl FnOnce() -> Result<R>) -> Result<R> {
    fpe::clear();
    let r = f()?;
    report(name, fpe::take())?;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::error::ErrorKind;

    #[derive(Default)]
    struct Log(Mutex<Vec<String>>);
    impl ErrCall for Log {
        fn call(&self, error: &str, flags: FpFlags) -> Result<()> {
            self.0.lock().unwrap().push(format!("{error} {}", flags.bits()));
            Ok(())
        }
        fn write(&self, message: &str) -> Result<()> {
            self.0.lock().unwrap().push(message.to_owned());
            Ok(())
        }
    }

    fn divide() -> Result<f64> {
        checked("divide", || Ok(std::hint::black_box(1.0) / std::hint::black_box(0.0)))
    }

    #[test]
    #[cfg_attr(miri, ignore)] // Miri does not track floating point flags
    fn modes() {
        let raise = ErrState::default().with_mode(ALL, ErrMode::Raise);
        let e = with(raise.clone(), divide).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::FloatingPoint);
        assert_eq!(e.message(), "divide by zero encountered in divide");
        assert_eq!(with(raise, || ignoring(FpFlags::DIVIDE, divide)).unwrap(), f64::INFINITY);

        let log = Arc::new(Log::default());
        let mut s = ErrState::default().with_mode(ALL, ErrMode::Call);
        assert_eq!(with(s.clone(), divide).unwrap_err().kind(), ErrorKind::Name);
        s.call = Some(log.clone());
        with(s.clone(), divide).unwrap();
        with(s.with_mode(ALL, ErrMode::Log), divide).unwrap();
        assert_eq!(
            *log.0.lock().unwrap(),
            ["divide by zero 1", "Warning: divide by zero encountered in divide\n"]
        );
    }

    #[test]
    fn long_names_are_cut() {
        let log = Arc::new(Log::default());
        let state = ErrState { call: Some(log.clone()), ..ErrState::default() };
        let name = "n".repeat(200);
        let report_as = |mode, name: &str| {
            with(state.clone().with_mode(ALL, mode), || report(name, FpFlags::OVERFLOW))
        };
        report_as(ErrMode::Log, &name).unwrap();
        // Only whole characters are kept.
        report_as(ErrMode::Log, &"\u{20ac}".repeat(50)).unwrap();
        // The text of an error has no limit.
        let e = report_as(ErrMode::Raise, &name).unwrap_err();
        assert_eq!(e.message(), format!("overflow encountered in {name}"));
        let start = "Warning: overflow encountered in ";
        assert_eq!(
            *log.0.lock().unwrap(),
            [format!("{start}{}", "n".repeat(66)), format!("{start}{}", "\u{20ac}".repeat(22))]
        );
    }

    #[test]
    fn settings_are_per_thread() {
        let mut s = current().unwrap();
        s.bufsize = 32;
        assert_eq!(set(s).unwrap().bufsize, DEFAULT_BUFSIZE);
        assert_eq!(current().unwrap().bufsize, 32);
        std::thread::spawn(|| assert_eq!(current().unwrap().bufsize, DEFAULT_BUFSIZE))
            .join()
            .unwrap();
        let bad = |n| set(ErrState { bufsize: n, ..ErrState::default() }).unwrap_err();
        assert_eq!(bad(33).message(), "Buffer size, 33, is not a multiple of 16");
        assert_eq!(bad(4).message(), "Buffer size, 4, is too small");
        assert_eq!("foo".parse::<ErrMode>().unwrap_err().message(), "invalid error mode 'foo'");
        set(ErrState::default()).unwrap();
    }
}
