//! Number of threads and a parallel-for, used only by large matrix kernels
//! (the counterpart of OpenBLAS's `blas_server.c`).
//!
//! Work is run by the calling thread together with a lazily created pool. The
//! pool serves one caller at a time: nested calls, and calls that find it busy,
//! run inline, so no combination of threads can deadlock or oversubscribe.

use std::any::Any;
use std::cell::Cell;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicPtr, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, MutexGuard, PoisonError};

use crate::blas::cpu;

/// No machine we care about gains from more threads in one matrix product.
const THREAD_LIMIT: usize = 256;

/// Chunks handed out per thread, so that a thread that is held up by other
/// work on the machine does not hold up the whole call.
const CHUNKS_PER_THREAD: usize = 4;

/// Thread count in use; 0 until it is first asked for.
static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// Upper bound for the number of threads a kernel uses.
///
/// It is the number of CPUs available to the process, capped by the first of
/// `RUSTYNUMPY_NUM_THREADS`, `OMP_NUM_THREADS` and `OPENBLAS_NUM_THREADS` that
/// holds a positive number, unless [`set_max_threads`] chose another one.
pub fn max_threads() -> usize {
    match MAX_THREADS.load(Ordering::Relaxed) {
        0 => {
            let n = default_threads();
            // A concurrent `set_max_threads` wins over the default.
            match MAX_THREADS.compare_exchange(0, n, Ordering::Relaxed, Ordering::Relaxed) {
                Ok(_) => n,
                Err(chosen) => chosen,
            }
        }
        n => n,
    }
}

/// Set the bound returned by [`max_threads`]; it may exceed the number of CPUs.
/// `0` goes back to the default.
pub fn set_max_threads(n: usize) {
    MAX_THREADS.store(n.min(THREAD_LIMIT), Ordering::Relaxed);
}

fn default_threads() -> usize {
    let cpus = std::thread::available_parallelism().map_or(1, |n| n.get());
    // OMP_NUM_THREADS may be a list with one entry per nesting level.
    let parse = |text: String| text.split(',').next()?.trim().parse::<usize>().ok();
    let cap = ["RUSTYNUMPY_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
        .into_iter()
        .find_map(|name| std::env::var(name).ok().and_then(parse).filter(|&n| n > 0));
    cpus.min(cap.unwrap_or(cpus)).clamp(1, THREAD_LIMIT)
}

thread_local! {
    /// Set while this thread runs a chunk of a parallel call.
    static INSIDE: Cell<bool> = const { Cell::new(false) };
}

/// True while the calling thread already works for a parallel call, in which
/// case [`for_each_range`] runs inline.
pub fn in_parallel() -> bool {
    INSIDE.get()
}

/// Call `f` on disjoint ranges that together cover `0..len`, possibly from
/// several threads at once.
///
/// Every range has at least `min_chunk` elements (unless `len` itself is
/// smaller). How the work is split depends on the number of threads, so `f`
/// must compute the same thing however its input is cut. If `f` panics, the
/// first panic is passed on once all threads have stopped. Floating point
/// status flags raised by helper threads are raised in the calling thread.
pub fn for_each_range<F: Fn(Range<usize>) + Sync>(len: usize, min_chunk: usize, f: F) {
    if len == 0 {
        return;
    }
    let most = len / min_chunk.max(1);
    if most <= 1 || in_parallel() {
        return f(0..len);
    }
    let threads = max_threads().min(most);
    if threads <= 1 {
        return f(0..len);
    }
    let chunks = most.min(threads * CHUNKS_PER_THREAD);
    let bounds = |i: usize| {
        // `i * len / chunks` without overflow.
        let (q, r) = (len / chunks, len % chunks);
        i * q + i * r / chunks
    };
    run(chunks, threads, &|i| f(bounds(i)..bounds(i + 1)));
}

/// A raw pointer that parallel closures may share.
///
/// The user promises that threads only touch disjoint elements through it, or
/// only read.
pub struct SyncPtr<T>(*mut T);

impl<T> SyncPtr<T> {
    /// Share a pointer for writing.
    pub fn new(p: *mut T) -> Self {
        SyncPtr(p)
    }
    /// Share a pointer for reading only.
    pub fn from_const(p: *const T) -> Self {
        SyncPtr(p.cast_mut())
    }
    /// The pointer. A method, so that closures capture the whole wrapper.
    #[inline(always)]
    pub fn get(&self) -> *mut T {
        self.0
    }
}

impl<T> Clone for SyncPtr<T> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<T> Copy for SyncPtr<T> {}
// SAFETY: sending the address is harmless; dereferencing it is `unsafe` and the
// type's documentation states the rule.
unsafe impl<T: Send> Send for SyncPtr<T> {}
unsafe impl<T: Send> Sync for SyncPtr<T> {}

// --- the pool ---------------------------------------------------------------

/// A unit of work, valid until `Pool::run` returns.
#[derive(Clone, Copy)]
struct Job(*const (dyn Fn() + Sync));
// SAFETY: the pointee is `Sync`, and `Pool::run` keeps it alive while in use.
unsafe impl Send for Job {}

struct State {
    job: Option<Job>,
    /// Workers that may still join the current job.
    openings: usize,
    /// Workers running the current job.
    active: usize,
    /// Threads created so far.
    workers: usize,
}

struct Pool {
    /// The process that created the threads; they do not survive a `fork`.
    pid: u32,
    /// Held by the caller being served.
    busy: Mutex<()>,
    state: Mutex<State>,
    work: Condvar,
    idle: Condvar,
}

fn lock(m: &Mutex<State>) -> MutexGuard<'_, State> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

/// The pool of this process. A child created by `fork` gets a new one, because
/// the threads of the old one are gone and its locks may be held for ever.
fn pool() -> &'static Pool {
    static POOL: AtomicPtr<Pool> = AtomicPtr::new(std::ptr::null_mut());
    let pid = std::process::id();
    let current = POOL.load(Ordering::Acquire);
    // SAFETY: pools are leaked, so any non-null pointer stays valid.
    if let Some(pool) = unsafe { current.as_ref() }
        && pool.pid == pid
    {
        return pool;
    }
    let new = Box::into_raw(Box::new(Pool {
        pid,
        busy: Mutex::new(()),
        state: Mutex::new(State { job: None, openings: 0, active: 0, workers: 0 }),
        work: Condvar::new(),
        idle: Condvar::new(),
    }));
    match POOL.compare_exchange(current, new, Ordering::AcqRel, Ordering::Acquire) {
        // SAFETY: as above.
        Ok(_) => unsafe { &*new },
        Err(winner) => {
            // SAFETY: `new` was never shared; `winner` is a leaked pool.
            unsafe {
                drop(Box::from_raw(new));
                &*winner
            }
        }
    }
}

impl Pool {
    fn worker(&'static self) {
        INSIDE.set(true);
        let mut state = lock(&self.state);
        loop {
            let job = match state.job {
                Some(job) if state.openings > 0 => job,
                _ => {
                    state = self.work.wait(state).unwrap_or_else(PoisonError::into_inner);
                    continue;
                }
            };
            state.openings -= 1;
            state.active += 1;
            drop(state);
            // SAFETY: `run` does not return while `active` counts this thread.
            unsafe { (*job.0)() };
            state = lock(&self.state);
            state.active -= 1;
            if state.active == 0 {
                self.idle.notify_all();
            }
        }
    }

    /// Run `job` here and on up to `helpers` workers. `job` must not unwind.
    fn run(&'static self, helpers: usize, job: &(dyn Fn() + Sync)) {
        // SAFETY: only the lifetime changes; workers are done before we return.
        let job_ptr: Job = Job(unsafe {
            std::mem::transmute::<*const (dyn Fn() + Sync), *const (dyn Fn() + Sync + 'static)>(job)
        });
        let mut state = lock(&self.state);
        while state.workers < helpers {
            let name = format!("rustynumpy-{}", state.workers + 1);
            let thread = std::thread::Builder::new().name(name).spawn(move || self.worker());
            if thread.is_err() {
                break; // fewer helpers, same result
            }
            state.workers += 1;
        }
        state.job = Some(job_ptr);
        state.openings = helpers;
        drop(state);
        for _ in 0..helpers {
            self.work.notify_one();
        }
        job();
        let mut state = lock(&self.state);
        // Workers that have not woken up yet are no longer needed.
        state.openings = 0;
        state.job = None;
        while state.active > 0 {
            state = self.idle.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
    }
}

/// Call `f(0..chunks)`, handing out the indices to `threads` threads.
fn run(chunks: usize, threads: usize, f: &(dyn Fn(usize) + Sync)) {
    let pool = pool();
    let guard = match pool.busy.try_lock() {
        Ok(guard) => guard,
        Err(std::sync::TryLockError::Poisoned(e)) => e.into_inner(),
        Err(std::sync::TryLockError::WouldBlock) => return (0..chunks).for_each(f),
    };
    let next = AtomicUsize::new(0);
    let raised = AtomicU32::new(0);
    let panic: Mutex<Option<Box<dyn Any + Send>>> = Mutex::new(None);
    let level = cpu::current();
    let caller = std::thread::current().id();
    let job = || {
        let helper = std::thread::current().id() != caller;
        if helper {
            flags::clear();
        }
        let was_inside = INSIDE.replace(true);
        let result = catch_unwind(AssertUnwindSafe(|| {
            cpu::with_level(level, || {
                loop {
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    if i >= chunks {
                        break;
                    }
                    f(i);
                }
            })
        }));
        INSIDE.set(was_inside);
        if let Err(payload) = result {
            next.store(chunks, Ordering::Relaxed);
            let mut first = panic.lock().unwrap_or_else(PoisonError::into_inner);
            if first.is_none() {
                *first = Some(payload);
            } else {
                // Dropping it could panic again, and `job` must not unwind.
                std::mem::forget(payload);
            }
        }
        if helper {
            raised.fetch_or(flags::get(), Ordering::Relaxed);
        }
    };
    pool.run(threads - 1, &job);
    drop(guard);
    flags::raise(raised.load(Ordering::Relaxed));
    if let Some(payload) = panic.into_inner().unwrap_or_else(PoisonError::into_inner) {
        resume_unwind(payload);
    }
}

/// The hardware's sticky floating point exception flags, in its own encoding.
mod flags {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    mod imp {
        use std::arch::asm;

        const MASK: u32 = 0x3f;

        fn read() -> u32 {
            let mut v = 0u32;
            // SAFETY: stores the 32-bit MXCSR register into `v`.
            unsafe { asm!("stmxcsr [{}]", in(reg) &mut v, options(nostack, preserves_flags)) };
            v
        }
        fn write(v: u32) {
            // SAFETY: only exception flags differ from the value read before.
            unsafe { asm!("ldmxcsr [{}]", in(reg) &v, options(nostack, preserves_flags)) };
        }
        pub fn get() -> u32 {
            read() & MASK
        }
        pub fn clear() {
            write(read() & !MASK);
        }
        pub fn raise(bits: u32) {
            let now = read();
            if bits & !now != 0 {
                write(now | (bits & MASK));
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", not(miri)))]
    mod imp {
        use std::arch::asm;

        const MASK: u64 = 0x9f;

        fn read() -> u64 {
            let v: u64;
            // SAFETY: reads the floating point status register.
            unsafe { asm!("mrs {}, fpsr", out(reg) v, options(nomem, nostack, preserves_flags)) };
            v
        }
        fn write(v: u64) {
            // SAFETY: only exception flags differ from the value read before.
            unsafe { asm!("msr fpsr, {}", in(reg) v, options(nomem, nostack, preserves_flags)) };
        }
        pub fn get() -> u32 {
            (read() & MASK) as u32
        }
        pub fn clear() {
            write(read() & !MASK);
        }
        pub fn raise(bits: u32) {
            write(read() | (bits as u64 & MASK));
        }
    }

    #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
    mod imp {
        pub fn get() -> u32 {
            0
        }
        pub fn clear() {}
        pub fn raise(_bits: u32) {}
    }

    pub use imp::{clear, get, raise};
}
