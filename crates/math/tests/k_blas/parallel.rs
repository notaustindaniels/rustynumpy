//! The parallel-for and the environment variables.

use std::collections::HashSet;
use std::ops::Range;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::process::Command;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use rustynumpy_math::blas::cpu::{self, Level};
use rustynumpy_math::parallel::{
    SyncPtr, for_each_range, in_parallel, max_threads, set_max_threads,
};

use crate::support::thread_settings;

fn ranges(len: usize, min_chunk: usize) -> Vec<Range<usize>> {
    let seen = Mutex::new(Vec::new());
    for_each_range(len, min_chunk, |r| seen.lock().unwrap().push(r));
    let mut seen = seen.into_inner().unwrap();
    seen.sort_by_key(|r| r.start);
    seen
}

#[test]
fn ranges_cover_everything_once() {
    let _guard = thread_settings();
    for threads in [1, 2, 4, 9] {
        set_max_threads(threads);
        for len in [0, 1, 2, 3, 7, 16, 100, 1001] {
            for min_chunk in [0, 1, 2, 5, 40, 2000] {
                let seen = ranges(len, min_chunk);
                let mut next = 0;
                for r in &seen {
                    assert_eq!(r.start, next, "{len} {min_chunk} {seen:?}");
                    assert!(!r.is_empty());
                    assert!(r.len() >= min_chunk.min(len), "{len} {min_chunk} {seen:?}");
                    next = r.end;
                }
                assert_eq!(next, len);
                if threads == 1 {
                    assert!(seen.len() <= 1);
                }
            }
        }
    }
    set_max_threads(0);
}

#[test]
fn several_threads_take_part() {
    let _guard = thread_settings();
    set_max_threads(4);
    // Chunks wait for each other, so one thread alone cannot finish them. The
    // pool may be busy with another test for a moment.
    let mut most = 0;
    for _ in 0..200 {
        let ids = Mutex::new(HashSet::new());
        for_each_range(16, 1, |_| {
            ids.lock().unwrap().insert(std::thread::current().id());
            std::thread::sleep(std::time::Duration::from_millis(5));
        });
        most = most.max(ids.into_inner().unwrap().len());
        if most > 1 {
            break;
        }
    }
    assert!(most > 1 && most <= 4, "{most} threads");
    set_max_threads(0);
}

#[test]
fn nested_calls_run_inline() {
    let _guard = thread_settings();
    set_max_threads(4);
    assert!(!in_parallel());
    let total = AtomicUsize::new(0);
    for_each_range(64, 1, |outer| {
        // Not inside if the pool was busy and the whole call ran inline.
        let nested = in_parallel();
        for _ in outer {
            let here = std::thread::current().id();
            for_each_range(100, 1, |inner| {
                if nested {
                    assert_eq!(std::thread::current().id(), here);
                    assert_eq!(inner, 0..100);
                }
                total.fetch_add(inner.len(), Ordering::Relaxed);
            });
        }
    });
    assert_eq!(total.into_inner(), 6400);
    assert!(!in_parallel());
    set_max_threads(0);
}

#[test]
fn calls_from_many_threads() {
    let _guard = thread_settings();
    set_max_threads(3);
    std::thread::scope(|s| {
        for t in 0..6 {
            s.spawn(move || {
                for round in 0..50 {
                    let mut out = vec![0usize; 200];
                    let p = SyncPtr::new(out.as_mut_ptr());
                    for_each_range(200, 3, |r| {
                        for i in r {
                            // SAFETY: every index belongs to one range.
                            unsafe { *p.get().add(i) += i * t + round };
                        }
                    });
                    assert!(out.iter().enumerate().all(|(i, &v)| v == i * t + round));
                }
            });
        }
    });
    set_max_threads(0);
}

#[test]
fn panics_are_passed_on() {
    let _guard = thread_settings();
    for threads in [1, 4] {
        set_max_threads(threads);
        for bad in [0, 7, 31] {
            let result = catch_unwind(AssertUnwindSafe(|| {
                for_each_range(32, 1, |r| {
                    if r.contains(&bad) {
                        std::panic::panic_any(bad);
                    }
                })
            }));
            assert_eq!(result.unwrap_err().downcast_ref::<usize>(), Some(&bad));
            // The pool still works, and this thread is not marked as nested.
            assert!(!in_parallel());
            assert_eq!(ranges(32, 1).iter().map(|r| r.len()).sum::<usize>(), 32);
        }
    }
    set_max_threads(0);
}

/// Only the first of several panics is passed on. The others must not harm the
/// pool, whatever dropping their payload does.
#[test]
fn payloads_that_panic_when_dropped() {
    struct Bad;
    impl Drop for Bad {
        fn drop(&mut self) {
            panic!("dropped");
        }
    }
    let _guard = thread_settings();
    set_max_threads(4);
    for _ in 0..20 {
        let result = catch_unwind(|| {
            for_each_range(16, 1, |_| {
                // Give the other threads time to start on a chunk.
                std::thread::sleep(std::time::Duration::from_millis(2));
                std::panic::panic_any(Bad);
            })
        });
        std::mem::forget(result.unwrap_err());
        assert_eq!(ranges(32, 1).iter().map(|r| r.len()).sum::<usize>(), 32);
    }
    set_max_threads(0);
}

#[test]
fn workers_use_the_level_of_the_caller() {
    let _guard = thread_settings();
    set_max_threads(4);
    let outside = cpu::current();
    cpu::with_level(Level::Base, || {
        for_each_range(32, 1, |_| assert_eq!(cpu::current(), Level::Base));
    });
    assert_eq!(cpu::current(), outside);
    set_max_threads(0);
}

/// The ufunc engine reads the flags of the calling thread only.
#[cfg(target_arch = "x86_64")]
#[test]
fn floating_point_flags_of_workers_arrive() {
    fn flags() -> u32 {
        let mut v = 0u32;
        unsafe { std::arch::asm!("stmxcsr [{}]", in(reg) &mut v) };
        v & 0x3f
    }
    fn clear() {
        let v = 0x1f80u32;
        unsafe { std::arch::asm!("ldmxcsr [{}]", in(reg) &v) };
    }
    let _guard = thread_settings();
    set_max_threads(4);
    let caller = std::thread::current().id();
    let mut on_worker = false;
    for _ in 0..200 {
        let hit = AtomicUsize::new(0);
        clear();
        for_each_range(16, 1, |_| {
            if std::thread::current().id() != caller {
                let zero = std::hint::black_box(0.0f64);
                std::hint::black_box(1.0 / zero);
                hit.fetch_add(1, Ordering::Relaxed);
            }
            std::thread::sleep(std::time::Duration::from_millis(2));
        });
        let raised = flags() & 4 != 0;
        on_worker = hit.into_inner() > 0;
        assert_eq!(raised, on_worker);
        if on_worker {
            break;
        }
    }
    assert!(on_worker, "no worker took part");
    clear();
    set_max_threads(0);
}

/// Not a test of its own: prints the settings for `environment_variables`.
#[test]
fn probe_environment() {
    if std::env::var_os("K_BLAS_PROBE").is_some() {
        println!("probe:{:?}:{}:", cpu::current(), max_threads());
    }
}

/// The settings of a process with these environment variables.
fn probe(vars: &[(&str, &str)]) -> (String, usize) {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command.args(["--exact", "parallel::probe_environment", "--nocapture"]);
    for name in
        ["RUSTYNUMPY_CPU", "RUSTYNUMPY_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"]
    {
        command.env_remove(name);
    }
    let output = command.env("K_BLAS_PROBE", "1").envs(vars.iter().copied()).output().unwrap();
    let text = String::from_utf8(output.stdout).unwrap();
    let mut parts = text.split("probe:").nth(1).expect(&text).split(':');
    (parts.next().unwrap().to_string(), parts.next().unwrap().parse().unwrap())
}

#[test]
fn environment_variables() {
    let best = format!("{:?}", cpu::detected());
    let cpus = std::thread::available_parallelism().unwrap().get();
    assert_eq!(probe(&[]), (best.clone(), cpus));
    for level in Level::ALL {
        let name = format!("{level:?}").to_lowercase();
        let want = format!("{:?}", level.min(cpu::detected()));
        assert_eq!(probe(&[("RUSTYNUMPY_CPU", &name)]).0, want);
    }
    assert_eq!(probe(&[("RUSTYNUMPY_CPU", "nonsense")]).0, best);

    let threads = |vars: &[(&str, &str)]| probe(vars).1;
    let (ours, omp, openblas) =
        ("RUSTYNUMPY_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS");
    assert_eq!(threads(&[(ours, "1")]), 1);
    assert_eq!(threads(&[(ours, "1"), (omp, "2"), (openblas, "2")]), 1);
    assert_eq!(threads(&[(omp, "1"), (openblas, "2")]), 1);
    assert_eq!(threads(&[(omp, "1,4")]), 1);
    assert_eq!(threads(&[(openblas, " 1 ")]), 1);
    // Never more than there are CPUs, and useless values do not count.
    assert_eq!(threads(&[(ours, "100000")]), cpus);
    assert_eq!(threads(&[(ours, "0"), (omp, "x"), (openblas, "1")]), 1);
}

/// `fork` leaves the pool's threads behind; the child must start its own.
#[cfg(target_os = "linux")]
#[test]
fn works_after_fork() {
    unsafe extern "C" {
        fn fork() -> i32;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        fn _exit(code: i32) -> !;
        fn kill(pid: i32, signal: i32) -> i32;
    }
    const WNOHANG: i32 = 1;
    let _guard = thread_settings();
    set_max_threads(4);
    let count = || {
        let sum = AtomicUsize::new(0);
        for_each_range(64, 1, |r| {
            sum.fetch_add(r.len(), Ordering::Relaxed);
        });
        sum.into_inner()
    };
    assert_eq!(count(), 64);
    // SAFETY: the child only uses the pool and leaves without running
    // destructors or exit handlers.
    unsafe {
        let pid = fork();
        assert!(pid >= 0);
        if pid == 0 {
            _exit(if count() == 64 { 0 } else { 1 });
        }
        let mut status = -1;
        for _ in 0..3000 {
            if waitpid(pid, &mut status, WNOHANG) == pid {
                assert_eq!(status, 0);
                set_max_threads(0);
                return;
            }
            std::thread::sleep(std::time::Duration::from_millis(10));
        }
        kill(pid, 9);
        waitpid(pid, &mut status, 0);
        panic!("the child is stuck");
    }
}
