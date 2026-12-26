//! Time of the eigenvalue solver for general matrices in microseconds.
//!
//! ```text
//! cargo run --release -p rustynumpy-linalg --example bench_geev [threads] [filter] [size]
//! ```
//! `filter` keeps the lines whose `<routine> <type>` contains it.

use std::time::Instant;

use rustynumpy_linalg::lapack::eig_general::{EigScalar, geev};
use rustynumpy_math::blas::BlasScalar;
use rustynumpy_math::{c64, c128, parallel};

const SIZES: [usize; 8] = [2, 5, 10, 30, 75, 150, 300, 1000];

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
    best * 1e6
}

fn run<T: EigScalar>(ty: &str, filter: &str, sizes: &[usize]) {
    for (name, vectors) in [("eigvals", false), ("eig", true)] {
        let name = format!("{name} {ty}");
        if !name.contains(filter) {
            continue;
        }
        print!("{name:12}");
        for &n in sizes {
            let mut state = 1u64;
            let mut next = || {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                <T::Real as BlasScalar>::from_f64((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5)
            };
            let a: Vec<T> = (0..n * n).map(|_| T::from_parts(next(), next())).collect();
            print!(" {:10.1}", time(|| assert!(geev(n, &mut a.clone(), false, vectors).is_ok())));
        }
        println!();
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let threads = args.get(1).map_or(1, |v| v.parse().expect("number of threads"));
    let filter = args.get(2).map_or("", String::as_str);
    let sizes: Vec<usize> =
        args.get(3).map_or_else(|| SIZES.to_vec(), |v| vec![v.parse().expect("size")]);
    parallel::set_max_threads(threads);
    println!("{:12}{}", "", sizes.iter().map(|n| format!(" {n:10}")).collect::<String>());
    run::<f32>("f32", filter, &sizes);
    run::<f64>("f64", filter, &sizes);
    run::<c64>("c64", filter, &sizes);
    run::<c128>("c128", filter, &sizes);
}
