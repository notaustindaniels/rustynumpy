//! Speed of the matrix kernels in GFLOP/s.
//!
//! ```text
//! cargo run --release -p rustynumpy-math --example bench_blas [threads] [filter]
//! ```
//! `RUSTYNUMPY_CPU=base|v3|v4` selects the instruction set; `filter` keeps the
//! lines whose `<routine> <type>` contains it.

use std::time::Instant;

use rustynumpy_math::blas::{
    BlasScalar, Diag, RealScalar, Side, Trans, Uplo, asum, axpy, cpu, dotu, gemm, gemv, ger, hemm,
    hemv, her2, her2k, herk, iamax, nrm2, scal, trmm, trmv, trsm, trsv,
};
use rustynumpy_math::{c64, c128, parallel};

fn matrix<T: BlasScalar>(len: usize, seed: u64) -> Vec<T> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        T::Real::from_f64_real((state >> 40) as f64 / (1u64 << 24) as f64 - 0.5)
    };
    (0..len).map(|_| T::from_parts(next(), next())).collect()
}

/// Best rate over about 0.2 s of repetitions.
fn rate(flops: f64, mut f: impl FnMut()) -> f64 {
    f();
    let mut best = f64::INFINITY;
    let start = Instant::now();
    let mut repeat = 1u32;
    while start.elapsed().as_secs_f64() < 0.2 {
        let t = Instant::now();
        for _ in 0..repeat {
            f();
        }
        let t = t.elapsed().as_secs_f64();
        best = best.min(t / repeat as f64);
        if t < 1e-4 {
            repeat *= 4;
        }
    }
    flops / best / 1e9
}

struct Report<'a> {
    filter: &'a str,
    ty: &'static str,
}

impl Report<'_> {
    fn line(&self, routine: &str, sizes: &[usize], mut f: impl FnMut(usize) -> f64) {
        if !format!("{routine} {}", self.ty).contains(self.filter) {
            return;
        }
        print!("{routine:>6} {:>4}", self.ty);
        for &n in sizes {
            print!("  {n:>5}:{:8.2}", f(n));
        }
        println!();
    }
}

fn bench<T: BlasScalar>(ty: &'static str, filter: &str) {
    let r = Report { filter, ty };
    // Real operations per multiplication and addition.
    let unit = if T::IS_COMPLEX { 8.0 } else { 2.0 };
    let small = [2, 4, 8, 16, 32, 64];
    let large = [100, 150, 200, 500, 1000];
    let gemm_line = |r: &Report, sizes: &[usize]| {
        r.line("gemm", sizes, |n| {
            let (a, b) = (matrix::<T>(n * n, 1), matrix::<T>(n * n, 2));
            let mut c = vec![T::ZERO; n * n];
            let ld = n as isize;
            rate(unit * (n * n * n) as f64, || unsafe {
                gemm(
                    n,
                    n,
                    n,
                    T::ONE,
                    a.as_ptr(),
                    ld,
                    1,
                    false,
                    b.as_ptr(),
                    ld,
                    1,
                    false,
                    T::ZERO,
                    c.as_mut_ptr(),
                    ld,
                    1,
                )
            })
        })
    };
    gemm_line(&r, &small);
    gemm_line(&r, &large);
    for (name, trans) in [("gemv", Trans::Trans), ("gemvN", Trans::No)] {
        r.line(name, &[10, 100, 500, 1000, 2000], |n| {
            let (a, x) = (matrix::<T>(n * n, 1), matrix::<T>(n, 2));
            let mut y = vec![T::ZERO; n];
            let ld = n as isize;
            rate(unit * (n * n) as f64, || unsafe {
                let (a, x) = (a.as_ptr(), x.as_ptr());
                gemv(trans, n, n, T::ONE, a, 1, ld, x, 1, T::ZERO, y.as_mut_ptr(), 1)
            })
        });
    }
    let level2 = [10, 100, 500, 1000];
    r.line("hemv", &level2, |n| {
        let (a, x) = (matrix::<T>(n * n, 1), matrix::<T>(n, 2));
        let mut y = vec![T::ZERO; n];
        let ld = n as isize;
        rate(unit * (n * n) as f64, || unsafe {
            let (a, x) = (a.as_ptr(), x.as_ptr());
            hemv(Uplo::Lower, n, T::ONE, a, 1, ld, x, 1, T::ZERO, y.as_mut_ptr(), 1)
        })
    });
    r.line("ger", &level2, |n| {
        let mut a = matrix::<T>(n * n, 1);
        let x = matrix::<T>(n, 2);
        let tiny = T::from_f64(1e-12);
        rate(unit * (n * n) as f64, || unsafe {
            let x = x.as_ptr();
            ger(n, n, tiny, x, 1, x, 1, true, a.as_mut_ptr(), 1, n as isize)
        })
    });
    r.line("her2", &level2, |n| {
        let mut a = matrix::<T>(n * n, 1);
        let x = matrix::<T>(n, 2);
        let tiny = T::from_f64(1e-12);
        rate(unit * (n * n) as f64, || unsafe {
            let x = x.as_ptr();
            her2(Uplo::Lower, n, tiny, x, 1, x, 1, a.as_mut_ptr(), 1, n as isize)
        })
    });
    // Well conditioned, so that repeated solves and products stay finite.
    let triangle = |n: usize| {
        let mut a = matrix::<T>(n * n, 1);
        for v in &mut a {
            *v = v.scale(T::Real::from_f64_real(1e-3 / n as f64));
        }
        for i in 0..n {
            a[i * n + i] = T::ONE;
        }
        a
    };
    let (left, lower, no, nu) = (Side::Left, Uplo::Lower, Trans::No, Diag::NonUnit);
    for (name, solve) in [("trsv", true), ("trmv", false)] {
        r.line(name, &level2, |n| {
            let (a, mut x) = (triangle(n), matrix::<T>(n, 2));
            let f = if solve { trsv } else { trmv };
            rate(unit / 2.0 * (n * n) as f64, || unsafe {
                f(lower, no, nu, n, a.as_ptr(), 1, n as isize, x.as_mut_ptr(), 1)
            })
        });
    }
    let level3 = [4, 16, 32, 100, 500, 1000];
    for (name, solve) in [("trsm", true), ("trmm", false)] {
        r.line(name, &level3, |n| {
            let (a, mut b) = (triangle(n), matrix::<T>(n * n, 2));
            let f = if solve { trsm } else { trmm };
            let ld = n as isize;
            rate(unit / 2.0 * (n * n * n) as f64, || unsafe {
                f(left, lower, no, nu, n, n, T::ONE, a.as_ptr(), 1, ld, b.as_mut_ptr(), 1, ld)
            })
        });
    }
    r.line("herk", &level3, |n| {
        let a = matrix::<T>(n * n, 1);
        let mut c = vec![T::ZERO; n * n];
        let (one, zero, ld) = (T::Real::ONE, T::Real::ZERO, n as isize);
        rate(unit / 2.0 * (n * n * n) as f64, || unsafe {
            herk(lower, no, n, n, one, a.as_ptr(), 1, ld, zero, c.as_mut_ptr(), 1, ld)
        })
    });
    r.line("her2k", &level3, |n| {
        let (a, b) = (matrix::<T>(n * n, 1), matrix::<T>(n * n, 2));
        let mut c = vec![T::ZERO; n * n];
        let (zero, ld) = (T::Real::ZERO, n as isize);
        rate(unit * (n * n * n) as f64, || unsafe {
            let (a, b) = (a.as_ptr(), b.as_ptr());
            her2k(lower, no, n, n, T::ONE, a, 1, ld, b, 1, ld, zero, c.as_mut_ptr(), 1, ld)
        })
    });
    r.line("hemm", &level3, |n| {
        let (a, b) = (matrix::<T>(n * n, 1), matrix::<T>(n * n, 2));
        let mut c = vec![T::ZERO; n * n];
        let (zero, ld) = (T::ZERO, n as isize);
        rate(unit * (n * n * n) as f64, || unsafe {
            let (a, b) = (a.as_ptr(), b.as_ptr());
            hemm(left, lower, n, n, T::ONE, a, 1, ld, b, 1, ld, zero, c.as_mut_ptr(), 1, ld)
        })
    });
    let level1 = [10, 100, 1000, 10_000, 100_000];
    let x = matrix::<T>(100_000, 1);
    let mut y = matrix::<T>(100_000, 2);
    let mut sink = 0.0;
    r.line("dot", &level1, |n| {
        rate(unit * n as f64, || unsafe {
            sink += dotu(n, x.as_ptr(), 1, y.as_ptr(), 1).real().to_f64();
        })
    });
    r.line("axpy", &level1, |n| {
        let tiny = T::from_f64(1e-12);
        rate(unit * n as f64, || unsafe { axpy(n, tiny, x.as_ptr(), 1, y.as_mut_ptr(), 1) })
    });
    r.line("scal", &level1, |n| {
        rate(unit / 2.0 * n as f64, || unsafe { scal(n, T::ONE, y.as_mut_ptr(), 1) })
    });
    r.line("nrm2", &level1, |n| {
        rate(unit * n as f64, || unsafe { sink += nrm2(n, x.as_ptr(), 1).to_f64() })
    });
    r.line("asum", &level1, |n| {
        rate(unit / 2.0 * n as f64, || unsafe { sink += asum(n, x.as_ptr(), 1).to_f64() })
    });
    r.line("iamax", &level1, |n| {
        rate(unit / 2.0 * n as f64, || unsafe { sink += iamax(n, x.as_ptr(), 1) as f64 })
    });
    assert!(sink.is_finite());
}

fn main() {
    let mut args = std::env::args().skip(1).peekable();
    let threads = args.peek().and_then(|a| a.parse().ok());
    if let Some(n) = threads {
        parallel::set_max_threads(n);
        args.next();
    }
    let filter = args.next().unwrap_or_default();
    println!("level {:?}, {} threads, GFLOP/s", cpu::current(), parallel::max_threads());
    bench::<f64>("f64", &filter);
    bench::<f32>("f32", &filter);
    bench::<c128>("c128", &filter);
    bench::<c64>("c64", &filter);
}
