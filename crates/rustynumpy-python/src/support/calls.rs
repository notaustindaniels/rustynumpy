//! What running calls may still use.
//!
//! Python code can run in the middle of nearly every operation, be it `__float__` of a value that
//! is stored, `__lt__` of an element that is compared, or another thread while an operation goes on
//! without the interpreter lock. This code may resize the array that the operation works with, or
//! give it another shape or dtype. The operation has the address of the memory by then, and
//! references to the shape and the dtype.
//!
//! For this reason, nothing that gets replaced in an existing object is released at once.
//! [`Calls::release_later`] keeps it until every call of this extension has returned that was
//! running at that time, so that all of them can rely on what they have seen. An object that
//! remembers the memory of an array for longer than a call needs a
//! [`Pinned`](crate::array::Pinned).
//!
//! It works like this: there are two periods that take turns, and each call belongs to the one in
//! which it began. When something has been replaced, a new period starts as soon as no call is left
//! from the last but one. After the calls of the old period have ended nobody can know what was
//! replaced in it.
//!
//! The interpreter lock protects all of this. The atomics are only here to do without unsafe code,
//! and compile to ordinary instructions.

use std::any::Any;
use std::marker::PhantomData;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, PoisonError};

type Replaced = Vec<Box<dyn Any + Send>>;

/// The calls that are running, on all threads.
pub struct Calls {
    /// How many there are of each period.
    running: [AtomicUsize; 2],
    /// The period that new calls belong to.
    current: AtomicUsize,
    /// What was replaced in each period.
    replaced: [Mutex<Replaced>; 2],
    is_waiting: AtomicBool,
}

/// Counts as a running call while it lives. It must be dropped by a thread that has the
/// interpreter lock.
pub struct Call<'a> {
    calls: &'a Calls,
    period: usize,
    /// Not for other threads.
    _marker: PhantomData<*const ()>,
}

impl Calls {
    pub const fn new() -> Calls {
        Calls {
            running: [const { AtomicUsize::new(0) }; 2],
            current: AtomicUsize::new(0),
            replaced: [const { Mutex::new(Vec::new()) }; 2],
            is_waiting: AtomicBool::new(false),
        }
    }

    /// To be called whenever Python enters the extension.
    #[inline(always)]
    pub fn begin(&self) -> Call<'_> {
        let period = self.current.load(Relaxed) & 1;
        let running = &self.running[period];
        running.store(running.load(Relaxed) + 1, Relaxed);
        Call {
            calls: self,
            period,
            _marker: PhantomData,
        }
    }

    /// Whether there are other calls than the one that asks.
    pub fn others_are_running(&self) -> bool {
        self.running.iter().map(|n| n.load(Relaxed)).sum::<usize>() > 1
    }

    /// Drops a value when all calls that are running now have returned, the one that asks included.
    pub fn release_later(&self, value: impl Any + Send) {
        let current = self.current.load(Relaxed) & 1;
        self.replaced(current).push(Box::new(value));
        self.is_waiting.store(true, Relaxed);
        self.start_period();
    }

    /// Starts another period if nobody is left from the last but one, so that calls from now on do
    /// not count as those that can know what has been replaced.
    fn start_period(&self) {
        let current = self.current.load(Relaxed) & 1;
        let former = 1 - current;
        if self.running[former].load(Relaxed) == 0
            && self.replaced(former).is_empty()
            && !self.replaced(current).is_empty()
        {
            self.current.store(former, Relaxed);
        }
    }

    /// Releases whatever nobody can know any more.
    #[cold]
    fn release(&self) {
        loop {
            let former = 1 - (self.current.load(Relaxed) & 1);
            if self.running[former].load(Relaxed) != 0 {
                return;
            }
            let unused = std::mem::take(&mut *self.replaced(former));
            if unused.is_empty() {
                return;
            }
            self.start_period();
            let is_waiting = !self.replaced(0).is_empty() || !self.replaced(1).is_empty();
            self.is_waiting.store(is_waiting, Relaxed);
            // This can run Python code, and with it other calls.
            drop(unused);
        }
    }

    fn replaced(&self, period: usize) -> MutexGuard<'_, Replaced> {
        self.replaced[period]
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
    }
}

impl Drop for Call<'_> {
    #[inline(always)]
    fn drop(&mut self) {
        let running = &self.calls.running[self.period & 1];
        let left = running.load(Relaxed) - 1;
        running.store(left, Relaxed);
        if left == 0 && self.calls.is_waiting.load(Relaxed) {
            self.calls.release();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Whether the value that was handed over has been dropped.
    fn hand_over(calls: &Calls) -> impl Fn() -> bool + use<> {
        let value = Arc::new(());
        let weak = Arc::downgrade(&value);
        calls.release_later(value);
        move || weak.upgrade().is_none()
    }

    #[test]
    fn waits_for_the_calls_that_are_running() {
        let calls = Calls::new();
        let outer = calls.begin();
        assert!(!calls.others_are_running());
        let inner = calls.begin();
        assert!(calls.others_are_running());
        let first = hand_over(&calls);
        drop(inner);
        assert!(!first());
        // Calls that begin afterwards do not matter.
        let later = calls.begin();
        drop(outer);
        assert!(first());
        let second = hand_over(&calls);
        assert!(!second());
        drop(later);
        assert!(second());
        assert!(!calls.is_waiting.load(Relaxed));
        assert!(!calls.others_are_running());
    }

    #[test]
    fn calls_that_overlap_all_the_time() {
        let calls = Calls::new();
        let mut running = calls.begin();
        let mut handed_over = Vec::new();
        for _ in 0..100 {
            handed_over.push(hand_over(&calls));
            let next = calls.begin();
            drop(running);
            running = next;
            let waiting = handed_over
                .iter()
                .filter(|is_dropped| !is_dropped())
                .count();
            assert!(waiting <= 2, "{waiting} values are waiting");
        }
        drop(running);
        assert!(handed_over.iter().all(|is_dropped| is_dropped()));
    }

    #[test]
    fn a_long_call_among_short_ones() {
        let calls = Calls::new();
        let long = calls.begin();
        let mut handed_over = Vec::new();
        for _ in 0..10 {
            let short = calls.begin();
            handed_over.push(hand_over(&calls));
            drop(short);
        }
        assert!(handed_over.iter().all(|is_dropped| !is_dropped()));
        drop(long);
        assert!(handed_over.iter().all(|is_dropped| is_dropped()));
    }

    /// Hands over another value when it is dropped, in a call of its own.
    struct Chain(Arc<Calls>, usize, Arc<AtomicUsize>);

    impl Drop for Chain {
        fn drop(&mut self) {
            self.2.fetch_add(1, Relaxed);
            if self.1 > 0 {
                let _call = self.0.begin();
                let next = Chain(self.0.clone(), self.1 - 1, self.2.clone());
                self.0.release_later(next);
            }
        }
    }

    #[test]
    fn values_that_replace_something_when_they_go() {
        let calls = Arc::new(Calls::new());
        let count = Arc::new(AtomicUsize::new(0));
        let call = calls.begin();
        calls.release_later(Chain(calls.clone(), 5, count.clone()));
        assert_eq!(count.load(Relaxed), 0);
        drop(call);
        assert_eq!(count.load(Relaxed), 6);
        assert!(!calls.is_waiting.load(Relaxed));
    }
}
