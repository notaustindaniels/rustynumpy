//! Array memory and its allocation policies (`alloc.c`).

use super::ArrayObject;
use crate::prelude::*;
use crate::support::{python_functions, runtime_warning};
use pyo3::exceptions::PyValueError;
use pyo3::sync::PyOnceLock;
use rustynumpy_core::alloc;
use std::ffi::{CStr, c_char, c_int, c_uint, c_void};
use std::ptr::null_mut;
use std::sync::atomic::AtomicBool;

/// `PyDataMemAllocator`
#[repr(C)]
struct Allocator {
    ctx: *mut c_void,
    malloc: unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void,
    calloc: unsafe extern "C" fn(*mut c_void, usize, usize) -> *mut c_void,
    realloc: unsafe extern "C" fn(*mut c_void, *mut c_void, usize) -> *mut c_void,
    free: unsafe extern "C" fn(*mut c_void, *mut c_void, usize),
}

/// `PyDataMem_Handler`
#[repr(C)]
pub struct Handler {
    name: [c_char; 127],
    version: u8,
    allocator: Allocator,
}

// SAFETY: never changed, and the functions can be called from any thread.
unsafe impl Sync for Handler {}

unsafe extern "C" fn default_malloc(_ctx: *mut c_void, size: usize) -> *mut c_void {
    // SAFETY: any size is fine.
    unsafe { libc::malloc(size) }
}

unsafe extern "C" fn default_calloc(_ctx: *mut c_void, n: usize, size: usize) -> *mut c_void {
    // SAFETY: any size is fine.
    unsafe { libc::calloc(n, size) }
}

unsafe extern "C" fn default_realloc(
    _ctx: *mut c_void,
    ptr: *mut c_void,
    size: usize,
) -> *mut c_void {
    // SAFETY: guaranteed by the caller.
    unsafe { libc::realloc(ptr, size) }
}

unsafe extern "C" fn default_free(_ctx: *mut c_void, ptr: *mut c_void, _size: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe { libc::free(ptr) }
}

static DEFAULT_HANDLER: Handler = Handler {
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
        ctx: null_mut(),
        malloc: default_malloc,
        calloc: default_calloc,
        realloc: default_realloc,
        free: default_free,
    },
};

/// The capsule with the default handler.
pub fn default_handler(py: Python<'_>) -> PyResult<&Obj<'_>> {
    static CAPSULE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
    CAPSULE
        .get_or_try_init(py, || {
            let ptr = (&raw const DEFAULT_HANDLER).cast_mut().cast();
            // SAFETY: a capsule around a static.
            unsafe {
                Bound::from_owned_ptr_or_err(
                    py,
                    ffi::PyCapsule_New(ptr, c"mem_handler".as_ptr(), None),
                )
            }
            .map(Bound::unbind)
        })
        .map(|capsule| capsule.bind(py))
}

static CURRENT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn context(py: Python<'_>) -> PyResult<&Obj<'_>> {
    let var = CURRENT.get_or_try_init(py, || {
        let default = default_handler(py)?.as_ptr();
        // SAFETY: the context variable holds its own reference to the capsule.
        unsafe {
            Bound::from_owned_ptr_or_err(
                py,
                ffi::PyContextVar_New(c"current_handler".as_ptr(), default),
            )
        }
        .map(Bound::unbind)
    })?;
    Ok(var.bind(py))
}

pub fn current_handler(py: Python<'_>) -> PyResult<Obj<'_>> {
    let mut value = null_mut();
    // SAFETY: the variable has a default. Get supplies a new reference.
    unsafe {
        if ffi::PyContextVar_Get(context(py)?.as_ptr(), null_mut(), &mut value) < 0 {
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr_or_err(py, value)
    }
}

pub fn set_handler<'py>(py: Python<'py>, value: Option<&Obj<'py>>) -> PyResult<Obj<'py>> {
    let new = value.unwrap_or(default_handler(py)?);
    let old = current_handler(py)?;
    // SAFETY: the argument is a live Python object. The token returned by
    // Set is owned and can be released immediately.
    unsafe {
        if ffi::PyCapsule_IsValid(new.as_ptr(), c"mem_handler".as_ptr()) == 0 {
            return Err(PyValueError::new_err("Capsule must be named 'mem_handler'"));
        }
        let token = ffi::PyContextVar_Set(context(py)?.as_ptr(), new.as_ptr());
        drop(Bound::from_owned_ptr_or_err(py, token)?);
    }
    alloc::install_allocator(policy);
    Ok(old)
}

// The allocator and context are kept alive by the owning capsule. An
// Allocated can outlive, or be transferred out of, its original context.
#[derive(Debug)]
struct Custom {
    capsule: Py<PyAny>,
    ptr: *const Handler,
}

// SAFETY: as for PyDataMem_Handler, callers may allocate on one thread
// and resize or release on another. The capsule owns the callbacks.
unsafe impl Send for Custom {}
unsafe impl Sync for Custom {}

// SAFETY: handlers installed through the C API have the allocator contract.
unsafe impl alloc::DataAllocator for Custom {
    fn allocate(&self, size: usize, zeroed: bool) -> *mut u8 {
        // SAFETY: the context and callbacks belong to the same handler.
        unsafe {
            let a = &(*self.ptr).allocator;
            if zeroed {
                (a.calloc)(a.ctx, size, 1)
            } else {
                (a.malloc)(a.ctx, size)
            }
            .cast()
        }
    }

    unsafe fn resize(&self, data: *mut u8, size: usize) -> *mut u8 {
        // SAFETY: this block came from the same allocator.
        unsafe {
            let a = &(*self.ptr).allocator;
            (a.realloc)(a.ctx, data.cast(), size).cast()
        }
    }

    unsafe fn free(&self, data: *mut u8, size: usize) {
        // SAFETY: as above.
        unsafe {
            let a = &(*self.ptr).allocator;
            (a.free)(a.ctx, data.cast(), size);
        }
    }
}

fn policy() -> Option<alloc::Policy> {
    Python::try_attach(|py| {
        let capsule = current_handler(py).ok()?;
        if capsule.is(default_handler(py).ok()?) {
            return None;
        }
        // SAFETY: only validated handler capsules enter the context.
        let ptr = unsafe {
            ffi::PyCapsule_GetPointer(capsule.as_ptr(), c"mem_handler".as_ptr()).cast::<Handler>()
        };
        Some(Box::new(Custom {
            capsule: capsule.unbind(),
            ptr,
        }) as alloc::Policy)
    })
    .flatten()
}

/// Transfers the reference to the array that has taken over this allocation.
pub(super) fn take_policy(policy: alloc::Policy) -> *mut ffi::PyObject {
    let any: Box<dyn std::any::Any> = policy;
    any.downcast::<Custom>()
        .expect("extension allocation policy")
        .capsule
        .into_ptr()
}

/// # Safety
/// A live array holding the reference to the policy of its data.
unsafe fn allocator<'a>(py: Python<'a>, array: *mut ArrayObject) -> &'a Allocator {
    // SAFETY: new owners without a policy use the C allocator, as do arrays
    // created before any custom policy was installed.
    unsafe {
        if CURRENT.get(py).is_none() || (*array).mem_handler.is_null() {
            return &DEFAULT_HANDLER.allocator;
        }
        let ptr = ffi::PyCapsule_GetPointer((*array).mem_handler, c"mem_handler".as_ptr());
        &(*ptr.cast::<Handler>()).allocator
    }
}

/// A new reference to the handler for an array with these flags, or null if the
/// array does not own its memory.
pub fn handler_for(py: Python<'_>, flags: ArrayFlags) -> *mut ffi::PyObject {
    if !flags.contains(ArrayFlags::OWNDATA) {
        return null_mut();
    }
    match default_handler(py) {
        Ok(capsule) => capsule.clone().into_ptr(),
        Err(_) => null_mut(),
    }
}

/// The name of the memory of arrays for the module `tracemalloc` (`NPY_TRACE_DOMAIN`).
pub const TRACE_DOMAIN: c_uint = 389047;

python_functions! {
    fn PyTraceMalloc_Track(domain: c_uint, ptr: usize, size: usize) -> c_int;
    fn PyTraceMalloc_Untrack(domain: c_uint, ptr: usize) -> c_int;
}

/// Tells `tracemalloc` which memory an array has got. Also one without elements has some.
pub fn track(_py: Python<'_>, data: *mut u8, size: usize) {
    // SAFETY: an address serves as a name here. A lack of memory only costs the note.
    unsafe { PyTraceMalloc_Track(TRACE_DOMAIN, data.addr(), size.max(1)) };
}

/// Tells `tracemalloc` that an array does not have this memory any more.
fn untrack(_py: Python<'_>, data: *mut u8) {
    // SAFETY: as for `track`. Nothing happens if the address is not known.
    unsafe { PyTraceMalloc_Untrack(TRACE_DOMAIN, data.addr()) };
}

/// Changes the size of the memory of an array. The result is null if that is not possible.
///
/// # Safety
/// `data` must belong to the array. Nobody may use it afterwards, unless this fails.
pub unsafe fn resize_data(
    py: Python<'_>,
    array: *mut ArrayObject,
    data: *mut u8,
    size: usize,
) -> *mut u8 {
    // SAFETY: guaranteed by the caller.
    let resized = unsafe {
        let a = allocator(py, array);
        (a.realloc)(a.ctx, data.cast(), size.max(1)).cast::<u8>()
    };
    if !resized.is_null() {
        untrack(py, data);
        track(py, resized, size);
    }
    resized
}

static WARN_IF_NO_MEM_POLICY: AtomicBool = AtomicBool::new(false);

/// Frees the memory of an array that owns it.
///
/// # Safety
/// The elements must have been released, and nobody may use the memory
/// afterwards.
pub unsafe fn free_data(py: Python<'_>, array: *mut ArrayObject) {
    // SAFETY: the handler remains live through the last release.
    unsafe {
        if (*array).mem_handler.is_null()
            && WARN_IF_NO_MEM_POLICY.load(std::sync::atomic::Ordering::Relaxed)
        {
            let warned = runtime_warning(
                py,
                "Trying to dealloc data, but a memory policy is not set. If you take ownership of the data, you \
                 must set a base owning the data (e.g. a PyCapsule).",
            );
            if let Err(err) = warned {
                err.write_unraisable(py, None);
            }
        }
        untrack(py, (*array).data);
        let a = allocator(py, array);
        let size = super::storage::allocated_bytes(array);
        (a.free)(a.ctx, (*array).data.cast(), size.max(1));
        (*array).data = null_mut();
    }
}

/// The handler of an array, or the one new arrays get. `None` if the array does
/// not own its memory.
fn handler<'a>(py: Python<'a>, name: &str, args: &Args<'_, '_>) -> PyResult<Option<&'a Handler>> {
    args.between(name, 0, 1)?;
    let capsule = match args.positional.first() {
        None => current_handler(py)?.as_ptr(),
        Some(obj) => match obj.cast::<PyArray>() {
            // SAFETY: a live array.
            Ok(array) => unsafe { (*array.as_array_ptr()).mem_handler },
            Err(_) => {
                return Err(PyValueError::new_err(
                    "if supplied, argument must be an ndarray",
                ));
            }
        },
    };
    if capsule.is_null() {
        return Ok(None);
    }
    // SAFETY: capsules of this name hold a handler.
    let handler =
        unsafe { ffi::PyCapsule_GetPointer(capsule, c"mem_handler".as_ptr()) }.cast::<Handler>();
    if handler.is_null() {
        return Err(PyErr::fetch(py));
    }
    // SAFETY: as above; handlers live as long as their capsules.
    Ok(Some(unsafe { &*handler }))
}

pub fn get_handler_name<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Ok(match handler(py, "get_handler_name", args)? {
        None => py.None().into_bound(py),
        // SAFETY: a zero-terminated name.
        Some(handler) => {
            let name = unsafe { CStr::from_ptr(handler.name.as_ptr()) };
            PyString::new(py, &name.to_string_lossy()).into_any()
        }
    })
}

pub fn get_handler_version<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    Ok(match handler(py, "get_handler_version", args)? {
        None => py.None().into_bound(py),
        Some(handler) => handler.version.into_pyobject(py)?.into_any(),
    })
}

pub fn set_warn_if_no_mem_policy<'py>(warn: &Obj<'py>) -> PyResult<Obj<'py>> {
    crate::module::swap_flag(warn.py(), &WARN_IF_NO_MEM_POLICY, warn)
}
