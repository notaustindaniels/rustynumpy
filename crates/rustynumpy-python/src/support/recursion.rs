//! A guard against stack overflows by nested or recursive objects.

use crate::prelude::*;
use pyo3::exceptions::PyRecursionError;
use std::cell::{Cell, RefCell};
use std::ffi::CStr;

/// Stack that has to be left for whatever is not guarded.
const RESERVE: usize = 256 << 10;

/// How many objects may be deleted on the stack, each because of the one before.
const MAX_DELETING: usize = 100;

/// Counts as a nested call of Python while it lives (`Py_EnterRecursiveCall`).
pub struct Recursion(());

impl Recursion {
    /// `place` is the end of the message of the `RecursionError`, starting with a
    /// blank.
    #[inline]
    pub fn enter(py: Python<'_>, place: &CStr) -> PyResult<Recursion> {
        // Python allows a fixed number of nested calls, which is meant for C functions with small stack
        // frames, so have a look at the stack as well.
        if is_stack_low() {
            return Err(PyRecursionError::new_err(format!(
                "maximum recursion depth exceeded{}",
                place.to_string_lossy()
            )));
        }
        // SAFETY: balanced by `drop`.
        if unsafe { ffi::Py_EnterRecursiveCall(place.as_ptr()) } != 0 {
            return Err(PyErr::fetch(py));
        }
        Ok(Recursion(()))
    }
}

impl Drop for Recursion {
    fn drop(&mut self) {
        // SAFETY: undoes `enter`, on the same thread since this type is used as a local variable only.
        unsafe { ffi::Py_LeaveRecursiveCall() }
    }
}

thread_local! {
    /// How many calls of [`release`] are running.
    static DELETING: Cell<usize> = const { Cell::new(0) };
    /// References that have to wait because these are too many.
    static WAITING: RefCell<Vec<*mut ffi::PyObject>> = const { RefCell::new(Vec::new()) };
}

/// Gives up a reference that an array has.
///
/// If it is the last one to another array, this one gives up its references as well, and so on.
/// Long chains would need too much stack, so that at some depth the references wait until the
/// objects before them are gone. The containers of Python have the same (the "trashcan").
///
/// # Safety
/// As for `Py_DECREF`.
pub unsafe fn release(object: *mut ffi::PyObject) {
    // SAFETY: guaranteed by the caller, also for the references that wait.
    let decref = |object| unsafe { ffi::Py_DECREF(object) };
    // SAFETY: a live object.
    let ends_here = unsafe {
        ffi::Py_REFCNT(object) > 1
            || ffi::PyLong_CheckExact(object) != 0
            || ffi::PyFloat_CheckExact(object) != 0
            || ffi::PyUnicode_CheckExact(object) != 0
    };
    if ends_here {
        return decref(object);
    }
    DELETING.with(|deleting| {
        let depth = deleting.get();
        if depth > MAX_DELETING {
            WAITING.with_borrow_mut(|waiting| waiting.push(object));
            return;
        }
        deleting.set(depth + 1);
        decref(object);
        if depth == MAX_DELETING {
            while let Some(object) = WAITING.with_borrow_mut(Vec::pop) {
                decref(object);
            }
        }
        deleting.set(depth);
    });
}

/// Whether the current thread is about to run out of stack.
fn is_stack_low() -> bool {
    thread_local! {
        /// The lowest address that may be in use, 0 if unknown.
        static LIMIT: usize = stack_start().map_or(0, |start| start + RESERVE);
    }
    LIMIT.with(|&limit| stack_position() < limit)
}

/// AddressSanitizer can put address-taken locals on its fake stack to
/// detect use after return. Such addresses say nothing about the space
/// left on the native stack whose bounds we get from the OS.
#[inline]
fn stack_position() -> usize {
    #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
    {
        let position: usize;
        // SAFETY: read the stack pointer into a general-purpose register.
        // Neither instruction changes the stack, flags or memory.
        unsafe {
            #[cfg(target_arch = "x86_64")]
            std::arch::asm!("mov {}, rsp", out(reg) position, options(nomem, nostack, preserves_flags));
            #[cfg(target_arch = "aarch64")]
            std::arch::asm!("mov {}, sp", out(reg) position, options(nomem, nostack, preserves_flags));
        }
        position
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let here = 0_u8;
        std::ptr::from_ref(std::hint::black_box(&here)) as usize
    }
}

/// The lowest address of the stack of the current thread.
#[cfg(target_os = "linux")]
fn stack_start() -> Option<usize> {
    let mut attributes = std::mem::MaybeUninit::<libc::pthread_attr_t>::uninit();
    let (mut start, mut size) = (std::ptr::null_mut(), 0);
    // SAFETY: the attributes are initialised by the first call.
    unsafe {
        if libc::pthread_getattr_np(libc::pthread_self(), attributes.as_mut_ptr()) != 0 {
            return None;
        }
        let failed = libc::pthread_attr_getstack(attributes.as_ptr(), &mut start, &mut size) != 0;
        libc::pthread_attr_destroy(attributes.as_mut_ptr());
        (!failed).then_some(start as usize)
    }
}

#[cfg(target_os = "macos")]
fn stack_start() -> Option<usize> {
    // SAFETY: plain queries of the current thread.
    unsafe {
        let thread = libc::pthread_self();
        // The "address" is the end where the stack begins to grow.
        Some(
            libc::pthread_get_stackaddr_np(thread) as usize
                - libc::pthread_get_stacksize_np(thread),
        )
    }
}

#[cfg(windows)]
fn stack_start() -> Option<usize> {
    #[link(name = "kernel32", kind = "raw-dylib")]
    unsafe extern "system" {
        fn GetCurrentThreadStackLimits(low: *mut usize, high: *mut usize);
    }
    let (mut low, mut high) = (0, 0);
    // SAFETY: plain queries of the current thread.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    Some(low)
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn stack_start() -> Option<usize> {
    None
}
