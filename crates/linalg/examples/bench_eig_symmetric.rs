//! Time of the symmetric and Hermitian eigenvalue problem in milliseconds.
//!
//! ```text
//! cargo run --release -p rustynumpy-linalg --example bench_eig_symmetric [threads] [size]
//! ```
//! `tridiagonal` is the reduction alone, which takes most of the time without eigenvectors.
//! `clustered` has eigenvectors that are mostly found by deflation.

use std::time::Instant;

use rustynumpy_linalg::lapack::eig_symmetric::{syevd, sytrd};
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo};
use rustynumpy_math::{c64, c128, parallel};

/// Best time over about a second, at least three runs.
fn time(mut f: impl FnMut()) -> f64 {
    let (mut best, mut runs) = (f64::INFINITY, 0);
    let start = Instant::now();
    while runs < 3 || start.elapsed().as_secs_f64() < 1.0 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    best * 1e3
}

fn matrix<T: BlasScalar>(n: usize, noise: f64) -> Vec<T> {
    let mut state = 1u64;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        T::Real::from_f64_real(((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5) * noise)
    };
    let mut a: Vec<T> = (0..n * n).map(|_| T::from_parts(next(), next())).collect();
    if noise < 1.0 {
        for i in 0..n {
            a[i * (n + 1)] += T::from_f64((i % 4) as f64);
        }
    }
    a
}

fn run<T: BlasScalar>(ty: &str, sizes: &[usize]) {
    for &n in sizes {
        let a = matrix::<T>(n, 1.0);
        let clustered = matrix::<T>(n, 1e-14);
        let tridiagonal = time(|| {
            let mut x = a.clone();
            let (mut d, mut e) = (vec![T::Real::ZERO; n], vec![T::Real::ZERO; n - 1]);
            let mut tau = vec![T::ZERO; n - 1];
            // SAFETY: the view covers `x`.
            unsafe {
                sytrd(Uplo::Lower, Mat::from_slice(&mut x, n, n, n), &mut d, &mut e, &mut tau)
            }
        });
        let solve = |a: &[T], vectors: bool| {
            time(|| {
                let mut x = a.to_vec();
                std::hint::black_box(syevd(n, &mut x, Uplo::Lower, vectors).unwrap());
            })
        };
        println!(
            "{ty:4} {n:5}  tridiagonal {tridiagonal:9.3}  values {:9.3}  vectors {:9.3}  clustered {:9.3}",
            solve(&a, false),
            solve(&a, true),
            solve(&clustered, true),
        );
    }
}

fn main() {
    let mut args = std::env::args().skip(1);
    if let Some(threads) = args.next() {
        parallel::set_max_threads(threads.parse().expect("number of threads"));
    }
    let sizes = match args.next() {
        Some(size) => vec![size.parse().expect("size")],
        None => vec![3, 10, 30, 100, 500, 1000],
    };
    run::<f32>("f4", &sizes);
    run::<f64>("f8", &sizes);
    run::<c64>("c8", &sizes);
    run::<c128>("c16", &sizes);
}
