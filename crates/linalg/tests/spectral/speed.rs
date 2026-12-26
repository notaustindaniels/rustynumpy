//! Measurements, not a test, to compare with the same calls of NumPy and one thread:
//! `RUSTYNUMPY_NUM_THREADS=1 cargo test --release -p rustynumpy-linalg --test spectral speed --
//! --ignored --nocapture`

use std::time::{Duration, Instant};

use rustynumpy_core::{DType, NdArray, Result};
use rustynumpy_linalg::norms::{matrix_norm, norm};
use rustynumpy_linalg::spectral::*;

/// Best time of one call in µs.
fn time<R>(mut f: impl FnMut() -> Result<R>) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(500) {
        let start = Instant::now();
        let mut calls = 0;
        while calls < 100 && start.elapsed() < Duration::from_millis(2) {
            std::hint::black_box(f().unwrap());
            calls += 1;
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e6 / f64::from(calls));
    }
    best
}

#[test]
#[ignore = "measures time and needs an optimised build"]
fn speed() {
    for (name, dtype) in [("d", DType::F64), ("D", DType::C128)] {
        for shape in [&[3, 3][..], &[30, 30], &[300, 300], &[10_000, 3, 3]] {
            let size = shape.iter().product::<usize>();
            let elements: Vec<f64> =
                (0..size).map(|i| (i * i * 7919 % 100_003) as f64 / 100_003.0 - 0.5).collect();
            let a =
                NdArray::from_shape_vec(shape, elements).unwrap().astype(dtype.clone()).unwrap();
            let h = (&a + &a.m_t().unwrap()).copy().unwrap();
            let show = |what: &str, t: f64| println!("{name} {what:<9}{shape:<15?}{t:12.2}");
            show("eigh", time(|| eigh(&h)));
            show("eigvalsh", time(|| eigvalsh(&h)));
            show("svd", time(|| svd(&a)));
            show("svdvals", time(|| svdvals(&a)));
            show("eig", time(|| eig(&a)));
            show("eigvals", time(|| eigvals(&a)));
            show("pinv", time(|| pinv(&a)));
            if shape.len() == 2 {
                show("lstsq", time(|| lstsq(&a, &a)));
            }
            show("norm", time(|| norm(&a)));
            show("mnorm", time(|| matrix_norm(&a)));
        }
    }
}
