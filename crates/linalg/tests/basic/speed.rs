//! Measurements, not a test, to compare with the same calls of NumPy and one thread:
//! `RUSTYNUMPY_NUM_THREADS=1 cargo test --release -p rustynumpy-linalg --test basic speed --
//! --ignored --nocapture`

use std::time::{Duration, Instant};

use rustynumpy_core::umath::matmul;
use rustynumpy_core::{DType, NdArray, Result};
use rustynumpy_linalg::basic::*;

/// Best time of one call in µs.
fn time<R>(mut f: impl FnMut() -> Result<R>) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(300) {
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
        for shape in [&[3, 3][..], &[100, 100], &[500, 500], &[10_000, 3, 3], &[1000, 10, 10]] {
            let n = shape[shape.len() - 1];
            let size = shape.iter().product::<usize>();
            let elements: Vec<f64> = (0..size).map(|i| (i * 7919 % 1009) as f64 / 1009.0).collect();
            let a =
                NdArray::from_shape_vec(shape, elements).unwrap().astype(dtype.clone()).unwrap();
            let shift = rustynumpy_core::manip::identity(n).unwrap() * n as f64;
            let spd = matmul(&a, a.m_t().unwrap()).unwrap() + shift;
            let b =
                a.i(rustynumpy_core::s![rustynumpy_core::Ellipsis, ..1]).unwrap().copy().unwrap();
            let show = |what: &str, t: f64| println!("{name} {what:<9}{shape:<15?}{t:12.2}");
            show("solve", time(|| solve(&spd, &b)));
            show("inv", time(|| inv(&spd)));
            show("det", time(|| det(&spd)));
            show("cholesky", time(|| cholesky(&spd)));
            show("qr", time(|| qr(&spd)));
        }
    }
}
