//! Releasing the interpreter lock around engine work.

use crate::prelude::*;

/// Lets a closure over raw array pointers cross `Python::detach`.
struct AssertSend<F>(F);
// SAFETY: the closure runs on the same thread; `Send` is only PyO3's proxy for
// "does not use the interpreter", which callers promise.
unsafe impl<F> Send for AssertSend<F> {}

impl<T, F: FnOnce() -> T> AssertSend<F> {
    fn call(self) -> AssertSend<T> {
        AssertSend((self.0)())
    }
}

/// Runs `f`, releasing the interpreter lock when `release` is true.
///
/// Pass false if `f` may touch Python objects (`dtype.needs_api()`) or is too
/// short for the release to pay off.
#[inline]
pub fn detach_if<'py, T>(py: Python<'py>, release: bool, f: impl FnOnce() -> T) -> T {
    if release {
        let f = AssertSend(f);
        py.detach(move || f.call()).0
    } else {
        f()
    }
}

/// `NPY_BEGIN_THREADS_THRESHOLDED`: releases the lock for loops over more than
/// 500 elements unless they need the interpreter.
#[inline]
pub fn detach_unless<'py, T>(
    py: Python<'py>,
    needs_api: bool,
    size: usize,
    f: impl FnOnce() -> T,
) -> T {
    detach_if(py, !needs_api && size > 500, f)
}
