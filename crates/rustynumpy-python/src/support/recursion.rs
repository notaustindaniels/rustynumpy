//! A guard against stack overflows by nested or recursive objects.

use crate::prelude::*;
use pyo3::exceptions::PyRecursionError;
use std::ffi::CStr;

/// Stack that has to be left for whatever is not guarded.
const RESERVE: usize = 256 << 10;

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

/// Whether the current thread is about to run out of stack.
fn is_stack_low() -> bool {
    thread_local! {
        /// The lowest address that may be in use, 0 if unknown.
        static LIMIT: usize = stack_start().map_or(0, |start| start + RESERVE);
    }
    let here = 0_u8;
    LIMIT.with(|&limit| (std::ptr::from_ref(std::hint::black_box(&here)) as usize) < limit)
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

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn stack_start() -> Option<usize> {
    None
}
