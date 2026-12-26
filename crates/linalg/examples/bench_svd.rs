//! Time of singular values and least squares in milliseconds.
//!
//! ```text
//! cargo run --release -p rustynumpy-linalg --example bench_svd [threads] [filter] [size]
//! ```
//! `filter` keeps the lines whose `<name> <type>` contains it. The numbers include a copy
//! of the matrix.

use std::time::Instant;

use rustynumpy_linalg::lapack::svd::{Job, gelsd, gesdd};
use rustynumpy_math::blas::{BlasScalar, RealScalar};
use rustynumpy_math::{c128, parallel};

/// Best time over about two seconds, at least three runs.
fn time(mut f: impl FnMut()) -> f64 {
    let (mut best, mut runs) = (f64::INFINITY, 0);
    let start = Instant::now();
    while runs < 3 || start.elapsed().as_secs_f64() < 2.0 {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
        runs += 1;
    }
    best * 1e3
}

fn run<T: BlasScalar>(ty: &str, filter: &str, sizes: &[usize]) {
    for name in ["values", "reduced", "tall", "lstsq"] {
        if !format!("{name} {ty}").contains(filter) {
            continue;
        }
        print!("{name:8} {ty}");
        for &n in sizes {
            let m = if name == "tall" { 4 * n } else { n };
            let mut state = 1u64;
            let mut next = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                T::Real::from_f64_real((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5)
            };
            let a: Vec<T> = (0..m * n).map(|_| T::from_parts(next(), next())).collect();
            let job = if name == "values" { Job::Values } else { Job::Reduced };
            let t = time(|| {
                let mut a = a.clone();
                if name == "lstsq" {
                    let mut b = vec![T::ONE; n];
                    gelsd(n, n, 1, &mut a, &mut b, T::Real::EPSILON).unwrap();
                } else {
                    gesdd(m, n, &mut a, job).unwrap();
                }
            });
            print!(" {t:10.3}");
        }
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if let Some(threads) = args.first() {
        parallel::set_max_threads(threads.parse().expect("a number of threads"));
    }
    let filter = args.get(1).map_or("", String::as_str);
    let sizes = match args.get(2).and_then(|a| a.parse().ok()) {
        Some(n) => vec![n],
        None => vec![4, 20, 100, 500, 1000],
    };
    println!("{:10} {sizes:?}", "");
    run::<f64>("f64", filter, &sizes);
    run::<c128>("c128", filter, &sizes);
}
