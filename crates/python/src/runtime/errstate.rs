//! The state behind `np.errstate`: a context variable that holds a capsule with the error modes,
//! the buffer size and the callback (`_core/src/umath/extobj.{c,h}`).

use std::ffi::{CStr, c_int};
use std::ptr;
use std::sync::Arc;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyString};
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, DEFAULT_BUFSIZE, ErrCall, ErrMode, ErrState};
use rustynumpy_math::fpe::FpFlags;

use super::args::{self, int_from_index};
use super::call::{Args, Object, ffi_call_unraisable};
use super::errors::OrCore;
use super::text;
use crate::parse_args;

const CAPSULE_NAME: &CStr = c"numpy.ufunc.extobj";

/// In the order of their numbers in the mask.
const MODES: [ErrMode; 6] =
    [ErrMode::Ignore, ErrMode::Warn, ErrMode::Raise, ErrMode::Call, ErrMode::Print, ErrMode::Log];

const SHIFT_DIVIDE: c_int = 0;
const SHIFT_OVER: c_int = 3;
const SHIFT_UNDER: c_int = 6;
const SHIFT_INVALID: c_int = 9;
/// Warn about everything but underflow.
const DEFAULT_MASK: c_int = (1 << SHIFT_DIVIDE) | (1 << SHIFT_OVER) | (1 << SHIFT_INVALID);

/// What the capsule points to: NumPy's `npy_extobj`.
#[repr(C)]
struct ExtObj {
    mask: c_int,
    bufsize: isize,
    /// An owned reference; `None` if there is no callback.
    callback: *mut ffi::PyObject,
}

/// A copy of the current state.
struct Current<'py> {
    mask: c_int,
    bufsize: isize,
    callback: Object<'py>,
}

unsafe extern "C" fn free_capsule(capsule: *mut ffi::PyObject) {
    unsafe {
        ffi_call_unraisable(|_| {
            let extobj = ffi::PyCapsule_GetPointer(capsule, CAPSULE_NAME.as_ptr()) as *mut ExtObj;
            if extobj.is_null() {
                ffi::PyErr_Clear();
                return Ok(());
            }
            let extobj = Box::from_raw(extobj);
            ffi::Py_XDECREF(extobj.callback);
            Ok(())
        })
    }
}

fn new_capsule<'py>(mask: c_int, bufsize: isize, callback: Object<'py>) -> PyResult<Object<'py>> {
    let py = callback.py();
    let extobj = Box::into_raw(Box::new(ExtObj { mask, bufsize, callback: callback.into_ptr() }));
    // SAFETY: the capsule owns `extobj` and frees it with `free_capsule`.
    unsafe {
        let capsule = ffi::PyCapsule_New(extobj.cast(), CAPSULE_NAME.as_ptr(), Some(free_capsule));
        if capsule.is_null() {
            let extobj = Box::from_raw(extobj);
            ffi::Py_DECREF(extobj.callback);
        }
        Bound::from_owned_ptr_or_err(py, capsule)
    }
}

struct Variable {
    variable: Py<PyAny>,
    default: Py<PyAny>,
}

static VARIABLE: PyOnceLock<Variable> = PyOnceLock::new();

fn variable(py: Python<'_>) -> PyResult<&'static Variable> {
    VARIABLE.get_or_try_init(py, || {
        let default =
            new_capsule(DEFAULT_MASK, DEFAULT_BUFSIZE as isize, py.None().into_bound(py))?;
        // SAFETY: a C string and an object.
        let variable = unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyContextVar_New(CAPSULE_NAME.as_ptr(), default.as_ptr()),
            )?
        };
        Ok(Variable { variable: variable.unbind(), default: default.unbind() })
    })
}

/// The context variable, exported as `_extobj_contextvar`.
pub fn context_variable(py: Python<'_>) -> PyResult<Object<'_>> {
    Ok(variable(py)?.variable.bind(py).clone())
}

/// Look at the current state without copying it (`fetch_curr_extobj_state`).
fn with_extobj<'py, R>(py: Python<'py>, read: impl FnOnce(&ExtObj) -> PyResult<R>) -> PyResult<R> {
    let variable = variable(py)?;
    // SAFETY: the calls get valid objects; the reference to the capsule keeps `ExtObj` alive while
    // `read` runs.
    unsafe {
        let mut capsule = ptr::null_mut();
        let failed = ffi::PyContextVar_Get(
            variable.variable.as_ptr(),
            variable.default.as_ptr(),
            &mut capsule,
        );
        if failed < 0 {
            return Err(PyErr::fetch(py));
        }
        let capsule = Bound::from_owned_ptr_or_err(py, capsule)?;
        let extobj =
            ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE_NAME.as_ptr()) as *const ExtObj;
        if extobj.is_null() {
            return Err(PyErr::fetch(py));
        }
        read(&*extobj)
    }
}

fn current(py: Python<'_>) -> PyResult<Current<'_>> {
    with_extobj(py, |extobj| {
        // SAFETY: the structure owns a reference.
        let callback = unsafe { Bound::from_borrowed_ptr(py, extobj.callback) };
        Ok(Current { mask: extobj.mask, bufsize: extobj.bufsize, callback })
    })
}

/// Number of elements a ufunc buffers when it has to cast (`np.getbufsize()`).
pub fn bufsize(py: Python<'_>) -> PyResult<usize> {
    with_extobj(py, |extobj| Ok(extobj.bufsize as usize))
}

/// The modes and the callback as the core crates want them.
pub fn state(py: Python<'_>) -> PyResult<ErrState> {
    let current = current(py)?;
    let mode = |shift: c_int| MODES[((current.mask >> shift) & 7).min(5) as usize];
    Ok(ErrState {
        divide: mode(SHIFT_DIVIDE),
        over: mode(SHIFT_OVER),
        under: mode(SHIFT_UNDER),
        invalid: mode(SHIFT_INVALID),
        bufsize: current.bufsize as usize,
        call: if current.callback.is_none() {
            None
        } else {
            Some(Arc::new(Callback(current.callback.unbind())))
        },
    })
}

/// The object given to `np.seterrcall`.
struct Callback(Py<PyAny>);

impl ErrCall for Callback {
    fn call(&self, error: &str, flags: FpFlags) -> Result<()> {
        Python::attach(|py| self.0.bind(py).call1((error, flags.bits())).map(drop)).or_core()
    }
    fn write(&self, message: &str) -> Result<()> {
        Python::attach(|py| self.0.bind(py).call_method1("write", (message,)).map(drop)).or_core()
    }
}

/// Make the core crates read the context variable. Can be called again.
pub(super) fn install(py: Python<'_>) -> PyResult<()> {
    variable(py)?;
    errstate::set_provider(Some(|| Python::attach(state).or_core()));
    Ok(())
}

/// `None` (leave the mode as it is) or the number of the mode.
fn err_mode(object: &Object<'_>) -> PyResult<Option<c_int>> {
    if object.is_none() {
        return Ok(None);
    }
    for (number, mode) in MODES.iter().enumerate() {
        if object.eq(PyString::intern(object.py(), mode.as_str()))? {
            return Ok(Some(number as c_int));
        }
    }
    Err(PyValueError::new_err(format!("invalid error mode {}", text::short_repr(object, 100)?)))
}

/// `_make_extobj(*, all, divide, over, under, invalid, bufsize, call)`: a capsule with the current
/// state changed as asked, which Python code then puts into the context variable.
pub fn make_extobj<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    // The error messages show this name.
    parse_args!(args, "_seterrobj",
        all: "$all" => err_mode; None,
        divide: "$divide" => err_mode; None,
        over: "$over" => err_mode; None,
        under: "$under" => err_mode; None,
        invalid: "$invalid" => err_mode; None,
        bufsize: "$bufsize" => int_from_index; -1,
        call: "$call" ? args::any,
    );

    // Negative sizes mean no change.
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
            return Err(PyValueError::new_err(format!("Buffer size, {bufsize}, is {problem}")));
        }
    }
    if let Some(call) = call.filter(|c| !c.is_none() && !c.is_callable())
        && !call.getattr("write").is_ok_and(|write| write.is_callable())
    {
        return Err(PyTypeError::new_err(
            "python object must be callable or have a callable write method",
        ));
    }

    let mut new = current(args.py())?;
    for (mode, shift) in
        [(divide, SHIFT_DIVIDE), (over, SHIFT_OVER), (under, SHIFT_UNDER), (invalid, SHIFT_INVALID)]
    {
        if let Some(mode) = mode.or(all) {
            new.mask = new.mask & !(7 << shift) | mode << shift;
        }
    }
    if bufsize > 0 {
        new.bufsize = bufsize;
    }
    if let Some(call) = call {
        new.callback = call.clone();
    }
    new_capsule(new.mask, new.bufsize, new.callback)
}

/// `_get_extobj_dict()`: what `np.geterr`, `np.getbufsize` and `np.geterrcall` read.
pub fn get_extobj_dict<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    let current = current(py)?;
    let result = PyDict::new(py);
    for (name, shift) in [
        ("divide", SHIFT_DIVIDE),
        ("over", SHIFT_OVER),
        ("under", SHIFT_UNDER),
        ("invalid", SHIFT_INVALID),
    ] {
        let mode = MODES[((current.mask >> shift) & 7).min(5) as usize];
        result.set_item(name, PyString::intern(py, mode.as_str()))?;
    }
    result.set_item("call", current.callback)?;
    result.set_item("bufsize", current.bufsize)?;
    Ok(result.into_any())
}
