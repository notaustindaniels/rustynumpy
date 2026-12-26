//! The small functions of `_multiarray_umath` that need no arrays: global switches, the name of the
//! memory handler, the warning about reloading (`_core/src/multiarray/{alloc.c,multiarraymodule.c}`,
//! `common/blas_utils.c`).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering::Relaxed};

use pyo3::exceptions::{PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyBool, PyString};
use rustynumpy_core::warnings::Category;

use super::capi::{ABI_VERSION, unnamed_capsule};
use super::placeholder::not_ported;
use crate::parse_tuple;
use crate::runtime::args::optional;
use crate::runtime::{Object, hooks, warnings};

fn boolean<'py>(py: Python<'py>, value: bool) -> PyResult<Object<'py>> {
    Ok(PyBool::new(py, value).to_owned().into_any())
}

// ---------------------------------------------------------------------------------------------
// switches

static WARN_IF_NO_MEM_POLICY: OnceLock<AtomicBool> = OnceLock::new();
static MADVISE_HUGEPAGE: AtomicBool = AtomicBool::new(false);
static RELOAD_GUARD: AtomicBool = AtomicBool::new(false);

fn warn_if_no_mem_policy_flag() -> &'static AtomicBool {
    WARN_IF_NO_MEM_POLICY.get_or_init(|| {
        let set = std::env::var_os("NUMPY_WARN_IF_NO_MEM_POLICY");
        AtomicBool::new(set.is_some_and(|v| v.as_encoded_bytes().first() == Some(&b'1')))
    })
}

/// Warn when an array frees memory that it owns without a memory handler?
pub fn warn_if_no_mem_policy() -> bool {
    warn_if_no_mem_policy_flag().load(Relaxed)
}
/// Ask the kernel for huge pages for arrays of 4 MiB and more?
pub fn madvise_hugepage() -> bool {
    MADVISE_HUGEPAGE.load(Relaxed)
}
pub fn set_numpy_warn_if_no_mem_policy<'py>(
    _: &Object<'py>,
    value: &Object<'py>,
) -> PyResult<Object<'py>> {
    boolean(value.py(), warn_if_no_mem_policy_flag().swap(value.is_truthy()?, Relaxed))
}

pub fn get_madvise_hugepage<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    boolean(module.py(), cfg!(target_os = "linux") && madvise_hugepage())
}

pub fn set_madvise_hugepage<'py>(_: &Object<'py>, value: &Object<'py>) -> PyResult<Object<'py>> {
    boolean(value.py(), MADVISE_HUGEPAGE.swap(value.is_truthy()?, Relaxed))
}

/// Only NumPy built for Apple's BLAS remembers what it is told; the others trust the flags after a
/// matrix product in any case, as we can.
pub fn blas_supports_fpe<'py>(_: &Object<'py>, value: &Object<'py>) -> PyResult<Object<'py>> {
    if !value.is_none() && !value.is_exact_instance_of::<PyBool>() {
        return Err(PyTypeError::new_err("BLAS FPE support must be None, True, or False"));
    }
    boolean(value.py(), true)
}

pub fn reload_guard<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    // SAFETY: both functions only need an attached thread.
    let main = unsafe { ffi::PyInterpreterState_Get() == ffi::PyInterpreterState_Main() };
    if !main {
        warnings::warn_at(
            py,
            Category::User,
            "NumPy was imported from a Python sub-interpreter but NumPy does not properly support \
             sub-interpreters. This will likely work for most users but might cause hard to track \
             down issues or subtle bugs. A common user of the rare sub-interpreter feature is \
             wsgi which also allows single-interpreter mode.\nImprovements in the case of bugs \
             are welcome, but is not on the NumPy roadmap, and full support may require \
             significant effort to achieve.",
            2,
        )?;
    } else if RELOAD_GUARD.load(Relaxed) {
        warnings::warn_at(
            py,
            Category::User,
            "The NumPy module was reloaded (imported a second time). This can in some cases \
             result in small but subtle issues and is discouraged.",
            2,
        )?;
    }
    RELOAD_GUARD.store(true, Relaxed);
    Ok(py.None().into_bound(py))
}

pub fn get_ndarray_c_version<'py>(module: &Object<'py>) -> PyResult<Object<'py>> {
    Ok(ABI_VERSION.into_pyobject(module.py())?.into_any())
}

pub fn set_datetimeparse_function<'py>(
    _: &Object<'py>,
    _: &Object<'py>,
    _: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    Err(PyRuntimeError::new_err("This function has been removed"))
}

// ---------------------------------------------------------------------------------------------
// memory handlers

/// The name of the capsules that hold a [`Handler`].
pub const HANDLER_CAPSULE: &CStr = c"mem_handler";

/// `PyDataMemAllocator`: functions like those of the C library, with a context.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Allocator {
    pub ctx: *mut c_void,
    pub malloc: unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void,
    pub calloc: unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void,
    pub realloc: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void,
    pub free: unsafe extern "C" fn(*mut c_void, *mut c_void, usize),
}

/// `PyDataMem_Handler`: what the capsule in the context variable `current_allocator` points to.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Handler {
    pub name: [c_char; 127],
    pub version: u8,
    pub allocator: Allocator,
}

// SAFETY: the functions can be called from any thread, and there is no context.
unsafe impl Sync for Handler {}

unsafe extern "C" fn default_malloc(_: *mut c_void, size: usize) -> *mut c_void {
    unsafe { ffi::PyMem_RawMalloc(size) }
}
unsafe extern "C" fn default_calloc(_: *mut c_void, count: usize, size: usize) -> *mut c_void {
    unsafe { ffi::PyMem_RawCalloc(count, size) }
}
unsafe extern "C" fn default_realloc(_: *mut c_void, old: *mut c_void, size: usize) -> *mut c_void {
    unsafe { ffi::PyMem_RawRealloc(old, size) }
}
unsafe extern "C" fn default_free(_: *mut c_void, memory: *mut c_void, _: usize) {
    unsafe { ffi::PyMem_RawFree(memory) }
}

static DEFAULT: Handler = Handler {
    name: {
        let text = b"default_allocator";
        let mut name = [0; 127];
        let mut i = 0;
        while i < text.len() {
            name[i] = text[i] as c_char;
            i += 1;
        }
        name
    },
    version: 1,
    allocator: Allocator {
        ctx: ptr::null_mut(),
        malloc: default_malloc,
        calloc: default_calloc,
        realloc: default_realloc,
        free: default_free,
    },
};

/// `PyDataMem_DefaultHandler`, a variable of the C API: the capsule of the default handler, or null
/// before [`handler_variable`] was called.
pub static DEFAULT_HANDLER: AtomicPtr<ffi::PyObject> = AtomicPtr::new(ptr::null_mut());

static HANDLER_VARIABLE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

/// The context variable `current_allocator` with the capsule of the memory handler.
pub fn handler_variable(py: Python<'_>) -> PyResult<&Object<'_>> {
    let variable = HANDLER_VARIABLE.get_or_try_init(py, || -> PyResult<_> {
        // SAFETY: `DEFAULT` lives forever; nothing writes to it.
        unsafe {
            let capsule = ffi::PyCapsule_New(
                (&raw const DEFAULT).cast_mut().cast(),
                HANDLER_CAPSULE.as_ptr(),
                None,
            );
            let capsule = Bound::from_owned_ptr_or_err(py, capsule)?;
            let variable = ffi::PyContextVar_New(c"current_allocator".as_ptr(), capsule.as_ptr());
            let variable = Bound::from_owned_ptr_or_err(py, variable)?;
            DEFAULT_HANDLER.store(capsule.into_ptr(), Relaxed);
            Ok(variable.unbind())
        }
    })?;
    Ok(variable.bind(py))
}

/// The capsule of the memory handler for new arrays (`PyDataMem_GetHandler`).
pub fn current_handler(py: Python<'_>) -> PyResult<Object<'_>> {
    let variable = handler_variable(py)?;
    // SAFETY: a context variable with a default, so the result is not null.
    unsafe {
        let mut capsule = ptr::null_mut();
        if ffi::PyContextVar_Get(variable.as_ptr(), ptr::null_mut(), &mut capsule) < 0 {
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr_or_err(py, capsule)
    }
}

/// What a capsule from [`current_handler`] points to.
pub fn handler<'a>(capsule: &'a Object<'_>) -> PyResult<&'a Handler> {
    // SAFETY: capsules with this name hold a handler that lives as long as they do.
    unsafe {
        let handler = ffi::PyCapsule_GetPointer(capsule.as_ptr(), HANDLER_CAPSULE.as_ptr());
        match (handler as *const Handler).as_ref() {
            Some(handler) => Ok(handler),
            None => Err(PyErr::fetch(capsule.py())),
        }
    }
}

/// The handler that the functions below look at: that of an array, or the current one. `None` if
/// the array has none.
fn chosen_handler<'py>(
    py: Python<'py>,
    array: Option<&Object<'py>>,
) -> PyResult<Option<Object<'py>>> {
    let Some(array) = array else {
        return current_handler(py).map(Some);
    };
    if hooks::ARRAY_NDIM.get().and_then(|ndim| ndim(array)).is_none() {
        return Err(PyValueError::new_err("if supplied, argument must be an ndarray"));
    }
    match hooks::ARRAY_HANDLER.get() {
        Some(handler) => handler(array),
        None => Err(not_ported("the memory handler of an array")),
    }
}

pub fn get_handler_name<'py>(module: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    parse_tuple!(args, c"|O:get_handler_name", array: optional());
    let Some(capsule) = chosen_handler(py, array.as_ref())? else {
        return Ok(py.None().into_bound(py));
    };
    let name = &handler(&capsule)?.name;
    // A name without NUL fills the whole array.
    let length = name.iter().position(|&c| c == 0).unwrap_or(name.len());
    // SAFETY: that many bytes belong to the name.
    unsafe {
        let name = ffi::PyUnicode_FromStringAndSize(name.as_ptr(), length as isize);
        Bound::from_owned_ptr_or_err(py, name)
    }
}

pub fn get_handler_version<'py>(module: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = module.py();
    parse_tuple!(args, c"|O:get_handler_version", array: optional());
    let Some(capsule) = chosen_handler(py, array.as_ref())? else {
        return Ok(py.None().into_bound(py));
    };
    Ok(handler(&capsule)?.version.into_pyobject(py)?.into_any())
}

// ---------------------------------------------------------------------------------------------
// constants

struct Units([*const c_char; 15]);
// SAFETY: pointers to constants.
unsafe impl Sync for Units {}

static DATETIME_UNITS: Units = Units([
    c"Y".as_ptr(),
    c"M".as_ptr(),
    c"W".as_ptr(),
    c"<invalid>".as_ptr(),
    c"D".as_ptr(),
    c"h".as_ptr(),
    c"m".as_ptr(),
    c"s".as_ptr(),
    c"ms".as_ptr(),
    c"us".as_ptr(),
    c"ns".as_ptr(),
    c"ps".as_ptr(),
    c"fs".as_ptr(),
    c"as".as_ptr(),
    c"generic".as_ptr(),
]);

/// `DATETIMEUNITS`: a capsule with the array of unit names.
pub fn datetime_units(py: Python<'_>) -> PyResult<Object<'_>> {
    unnamed_capsule(py, (&raw const DATETIME_UNITS.0).cast())
}

/// `_flagdict`: the names that `arr.flags[...]` knows.
pub fn flag_dict(py: Python<'_>) -> PyResult<Object<'_>> {
    let dict = pyo3::types::PyDict::new(py);
    let flags: [(&str, c_int); 14] = [
        ("OWNDATA", 0x4),
        ("O", 0x4),
        ("FORTRAN", 0x2),
        ("F", 0x2),
        ("CONTIGUOUS", 0x1),
        ("C", 0x1),
        ("ALIGNED", 0x100),
        ("A", 0x100),
        ("WRITEBACKIFCOPY", 0x2000),
        ("X", 0x2000),
        ("WRITEABLE", 0x400),
        ("W", 0x400),
        ("C_CONTIGUOUS", 0x1),
        ("F_CONTIGUOUS", 0x2),
    ];
    for (name, value) in flags {
        dict.set_item(PyString::intern(py, name), value)?;
    }
    Ok(dict.into_any())
}
