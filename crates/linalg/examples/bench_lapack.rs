//! Time of the factorisations in microseconds.
//!
//! ```text
//! cargo run --release -p rustynumpy-linalg --example bench_lapack [threads] [filter] [size]
//! ```
//! The numbers include a copy of the matrix. `filter` keeps the lines whose
//! `<routine> <type>` contains it.

use std::time::Instant;

use rustynumpy_linalg::lapack::factor::*;
use rustynumpy_linalg::lapack::householder::*;
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo};
use rustynumpy_math::{c128, parallel};

const SIZES: [usize; 7] = [3, 10, 30, 100, 300, 1000, 2000];

/// Best time over about a second, at least five runs.
fn time(mut f: impl FnMut()) -> f64 {
    let (mut best, mut repeat, mut runs) = (f64::INFINITY, 1u32, 0);
    let start = Instant::now();
    while runs < 5 || start.elapsed().as_secs_f64() < 1.0 {
        let t = Instant::now();
        (0..repeat).for_each(|_| f());
        let t = t.elapsed().as_secs_f64();
        best = best.min(t / repeat as f64);
        runs += 1;
        if t < 1e-4 {
            repeat *= 4;
        }
    }
    best * 1e6
}

fn run<T: BlasScalar>(ty: &str, filter: &str, sizes: &[usize]) {
    let mut lines: Vec<(&str, Vec<f64>)> =
        ["getrf", "gesv", "potrf", "potri", "geqrf", "orgqr"].map(|n| (n, Vec::new())).into();
    lines.retain(|(name, _)| format!("{name} {ty}").contains(filter));
    for (name, times) in &mut lines {
        for &n in sizes {
            let mut state = 1u64;
            let mut next = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                T::Real::from_f64_real((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5)
            };
            let mut a: Vec<T> = (0..n * n).map(|_| T::from_parts(next(), next())).collect();
            if name.starts_with("po") {
                // Positive definite, because the diagonal dominates.
                for i in 0..n {
                    a[i * (n + 1)] = T::from_f64(n as f64);
                }
            }
            let (mut x, mut b) = (a.clone(), vec![T::ONE; n]);
            let (mut ipiv, mut tau) = (vec![0; n], vec![T::ZERO; n]);
            // SAFETY: the views belong to different vectors of these sizes.
            unsafe {
                let m = Mat::from_slice(&mut x, n, n, n);
                let rhs = Mat::from_slice(&mut b, n, 1, n);
                let copy = || m.copy_from(Mat::col_major(a.as_ptr().cast_mut(), n, n, n));
                if *name == "orgqr" {
                    copy();
                    geqrf(m, &mut tau);
                    a.copy_from_slice(&x);
                }
                let copy = || m.copy_from(Mat::col_major(a.as_ptr().cast_mut(), n, n, n));
                times.push(time(|| {
                    copy();
                    match *name {
                        "getrf" => assert_eq!(getrf(m, &mut ipiv), 0),
                        "gesv" => assert_eq!(gesv(m, &mut ipiv, rhs), 0),
                        "potrf" => assert_eq!(potrf(Uplo::Lower, m), 0),
                        "potri" => {
                            assert_eq!(potrf(Uplo::Lower, m), 0);
                            assert_eq!(potri(Uplo::Lower, m), 0);
                        }
                        "geqrf" => geqrf(m, &mut tau),
                        _ => orgqr(m, &tau),
                    }
                }));
            }
        }
        print!("{name:>6} {ty}");
        times.iter().zip(sizes).for_each(|(t, n)| print!("  {n}: {t:.2}"));
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(threads) = args.first() {
        parallel::set_max_threads(threads.parse().expect("a number of threads"));
    }
    let filter = args.get(1).map_or("", String::as_str);
    let size = args.get(2).map(|n| [n.parse().expect("a size")]);
    let sizes = size.as_ref().map_or(&SIZES[..], |n| &n[..]);
    run::<f64>("f64", filter, sizes);
    run::<c128>("c128", filter, sizes);
}
