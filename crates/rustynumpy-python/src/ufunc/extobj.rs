//! The settings behind `np.errstate` and `np.setbufsize` (`extobj.c`).
//!
//! They live in a capsule in a context variable, so that every thread and every
//! asynchronous task has its own.

use crate::prelude::*;
use crate::support::attr::call_method;
use crate::support::convert::int_arg;
use crate::support::runtime_warning;
use pyo3::exceptions::*;
use pyo3::sync::PyOnceLock;
use rustynumpy_core::math::fpstatus::FpFlags;
use std::ffi::{CStr, c_void};
use std::io::Write;
use std::ptr::null_mut;

/// What to do about one kind of floating point error.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Ignore,
    Warn,
    Raise,
    Call,
    Print,
    Log,
}

impl Mode {
    const NAMES: [(&str, Mode); 6] = [
        ("ignore", Mode::Ignore),
        ("warn", Mode::Warn),
        ("raise", Mode::Raise),
        ("call", Mode::Call),
        ("print", Mode::Print),
        ("log", Mode::Log),
    ];

    fn name(self) -> &'static str {
        Mode::NAMES[self as usize].0
    }

    /// `None` leaves a setting as it is.
    fn parse(obj: Option<&Obj<'_>>) -> PyResult<Option<Mode>> {
        let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
            return Ok(None);
        };
        for (name, mode) in Mode::NAMES {
            if obj.eq(name)? {
                return Ok(Some(mode));
            }
        }
        let repr = obj
            .repr()?
            .to_string_lossy()
            .chars()
            .take(100)
            .collect::<String>();
        Err(PyValueError::new_err(format!("invalid error mode {repr}")))
    }
}

/// The four kinds of errors: the flag, the name of the setting and the text of
/// the message.
const KINDS: [(FpFlags, &str, &str); 4] = [
    (FpFlags::DIVIDE_BY_ZERO, "divide", "divide by zero"),
    (FpFlags::OVERFLOW, "over", "overflow"),
    (FpFlags::UNDERFLOW, "under", "underflow"),
    (FpFlags::INVALID, "invalid", "invalid value"),
];

struct ExtObj {
    bufsize: isize,
    /// In the order of [`KINDS`].
    modes: [Mode; 4],
    /// A callable for `call`, or an object with a `write` method for `log`.
    callback: Py<PyAny>,
}

const NAME: &CStr = c"numpy.ufunc.extobj";

unsafe extern "C" fn destroy(capsule: *mut ffi::PyObject) {
    // SAFETY: created by `into_capsule`, and destroyed once.
    unsafe {
        let ptr = ffi::PyCapsule_GetPointer(capsule, NAME.as_ptr()).cast::<ExtObj>();
        if !ptr.is_null() {
            let object = Box::from_raw(ptr);
            // This thread has the lock of the interpreter. PyO3 does not know that, and would
            // keep the callback until later.
            ffi::Py_DECREF(object.callback.into_ptr());
        }
    }
}

impl ExtObj {
    fn into_capsule(self, py: Python<'_>) -> PyResult<Obj<'_>> {
        let ptr = Box::into_raw(Box::new(self));
        // SAFETY: the capsule takes over the box unless its creation fails.
        unsafe {
            let capsule = ffi::PyCapsule_New(ptr.cast::<c_void>(), NAME.as_ptr(), Some(destroy));
            if capsule.is_null() {
                drop(Box::from_raw(ptr));
            }
            Bound::from_owned_ptr_or_err(py, capsule)
        }
    }
}

struct State {
    var: Py<PyAny>,
    default: Py<PyAny>,
}

static STATE: PyOnceLock<State> = PyOnceLock::new();

pub fn init(py: Python<'_>) -> PyResult<()> {
    STATE.get_or_try_init(py, || {
        let modes = [Mode::Warn, Mode::Warn, Mode::Ignore, Mode::Warn];
        let default = ExtObj {
            bufsize: 8192,
            modes,
            callback: py.None(),
        }
        .into_capsule(py)?;
        // SAFETY: returns a new reference or fails.
        let var = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyContextVar_New(NAME.as_ptr(), default.as_ptr()),
            )?
        };
        Ok::<_, PyErr>(State {
            var: var.unbind(),
            default: default.unbind(),
        })
    })?;
    Ok(())
}

fn state(py: Python<'_>) -> &State {
    STATE.get(py).expect("the module is initialised")
}

/// The `ContextVar` that Python code uses to change the settings.
pub fn context_var(py: Python<'_>) -> &Obj<'_> {
    state(py).var.bind(py)
}

/// Calls `f` with the settings in effect.
fn with_current<R>(py: Python<'_>, f: impl FnOnce(&ExtObj) -> R) -> PyResult<R> {
    let state = state(py);
    let mut capsule = null_mut();
    // SAFETY: `capsule` receives a new reference on success.
    let capsule = unsafe {
        if ffi::PyContextVar_Get(state.var.as_ptr(), state.default.as_ptr(), &mut capsule) < 0 {
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr(py, capsule)
    };
    // SAFETY: capsules of this name hold an `ExtObj`.
    unsafe {
        let ptr = ffi::PyCapsule_GetPointer(capsule.as_ptr(), NAME.as_ptr()).cast::<ExtObj>();
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        Ok(f(&*ptr))
    }
}

/// `np.getbufsize()`: the number of elements in the buffers of ufuncs.
pub fn buffer_size(py: Python<'_>) -> PyResult<usize> {
    with_current(py, |current| current.bufsize as usize)
}

/// `_make_extobj(*, all, divide, over, under, invalid, bufsize, call)`: the
/// current settings with some of them changed.
pub fn make_extobj<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [all, divide, over, under, invalid, bufsize, call] = args.parse(
        "_seterrobj",
        [
            "$all", "$divide", "$over", "$under", "$invalid", "$bufsize", "$call",
        ],
    )?;
    let all = Mode::parse(all)?;
    let mut changed = [None; 4];
    for (changed, arg) in changed.iter_mut().zip([divide, over, under, invalid]) {
        *changed = Mode::parse(arg)?.or(all);
    }
    let bufsize = bufsize.map_or(Ok(-1), int_arg)?;
    if bufsize >= 0 {
        let problem = if bufsize > 10_000_000 {
            "too big"
        } else if bufsize < 5 {
            "too small"
        } else if bufsize % 16 != 0 {
            "not a multiple of 16"
        } else {
            ""
        };
        if !problem.is_empty() {
            return Err(PyValueError::new_err(format!(
                "Buffer size, {bufsize}, is {problem}"
            )));
        }
    }
    if let Some(call) = call
        && !call.is_none()
        && !call.is_callable()
        && !call
            .getattr(intern!(py, "write"))
            .is_ok_and(|write| write.is_callable())
    {
        return Err(PyTypeError::new_err(
            "python object must be callable or have a callable write method",
        ));
    }
    with_current(py, |current| ExtObj {
        bufsize: if bufsize > 0 {
            bufsize
        } else {
            current.bufsize
        },
        modes: std::array::from_fn(|i| changed[i].unwrap_or(current.modes[i])),
        callback: call.map_or_else(
            || current.callback.clone_ref(py),
            |call| call.clone().unbind(),
        ),
    })?
    .into_capsule(py)
}

/// `_get_extobj_dict()`
pub fn get_extobj_dict<'py>(m: &Bound<'py, PyModule>) -> PyResult<Obj<'py>> {
    let py = m.py();
    let dict = PyDict::new(py);
    with_current(py, |current| {
        for ((_, name, _), mode) in KINDS.iter().zip(current.modes) {
            dict.set_item(name, mode.name())?;
        }
        dict.set_item("call", &current.callback)?;
        dict.set_item("bufsize", current.bufsize)
    })??;
    Ok(dict.into_any())
}

/// Reports floating point errors as the settings demand
/// (`PyUFunc_GiveFloatingpointErrors`).
pub fn handle_errors(py: Python<'_>, operation: &str, flags: FpFlags) -> PyResult<()> {
    if flags.is_empty() {
        return Ok(());
    }
    let (modes, callback) = with_current(py, |current| {
        (current.modes, current.callback.clone_ref(py))
    })?;
    let callback = callback.bind(py);
    for ((flag, _, problem), mode) in KINDS.into_iter().zip(modes) {
        if !flags.contains(flag) {
            continue;
        }
        let message = format!("{problem} encountered in {operation}");
        match mode {
            Mode::Ignore => {}
            Mode::Warn => runtime_warning(py, &message)?,
            Mode::Raise => return Err(PyFloatingPointError::new_err(message)),
            // Not `eprintln!`, which panics if the text cannot be written.
            Mode::Print => drop(writeln!(std::io::stderr(), "Warning: {message}")),
            Mode::Call if callback.is_none() => {
                return Err(PyNameError::new_err(format!(
                    "python callback specified for {problem} (in  {operation}) but no function found."
                )));
            }
            Mode::Call => {
                callback.call1((problem, flags.0))?;
            }
            Mode::Log if callback.is_none() => {
                return Err(PyNameError::new_err(format!(
                    "log specified for {problem} (in {operation}) but no object with write method found."
                )));
            }
            Mode::Log => {
                let text = format!("Warning: {message}\n");
                call_method(callback, intern!(py, "write"), (text,))?;
            }
        }
    }
    Ok(())
}
