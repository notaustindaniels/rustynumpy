//! How many threads large matrix products may use.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Upper bound on threads per product, 0 while undecided.
static MAX_THREADS: AtomicUsize = AtomicUsize::new(0);

/// The environment variables OpenBLAS honours, most specific first.
const VARIABLES: [&str; 3] = ["RNP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS"];

fn default_threads() -> usize {
    VARIABLES
        .iter()
        .find_map(|v| std::env::var(v).ok()?.trim().parse::<usize>().ok().filter(|&n| n > 0))
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()))
}

/// Limits the number of threads a matrix product may use; 1 turns
/// multithreading off and 0 restores the default.
///
/// The default is `RNP_NUM_THREADS`, `OPENBLAS_NUM_THREADS` or `OMP_NUM_THREADS`
/// from the environment, or else the number of CPUs available to the process.
/// Only products large enough to profit are split at all.
pub fn set_num_threads(n: usize) {
    MAX_THREADS.store(if n == 0 { default_threads() } else { n }, Ordering::Relaxed);
}

/// The current limit on threads per matrix product.
pub fn num_threads() -> usize {
    match MAX_THREADS.load(Ordering::Relaxed) {
        0 => {
            let n = default_threads();
            MAX_THREADS.store(n, Ordering::Relaxed);
            n
        }
        n => n,
    }
}
