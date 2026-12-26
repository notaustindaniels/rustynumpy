//! Measurements, not a test:
//! `cargo test --profile fastrel -p rustynumpy-core --test linear speed -- --ignored --nocapture`.
//! The environment variable `SPEED` selects the lines that contain it.

use std::time::{Duration, Instant};

use rustynumpy_core::linear::products::{convolve, cross, dot, inner, kron, tensordot};
use rustynumpy_core::umath::{matmul, matvec, vecdot, vecmat};
use rustynumpy_core::{DType, NdArray, Result};

/// Best time of one call in µs.
fn time(mut f: impl FnMut() -> Result<NdArray>) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(150) {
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

fn numbers(dtype: &DType, shape: &[usize]) -> NdArray {
    let size = shape.iter().product::<usize>();
    let elements: Vec<f64> = (0..size).map(|i| (i * 7919 % 101) as f64 / 8.0).collect();
    NdArray::from_shape_vec(shape, elements).unwrap().astype(dtype).unwrap()
}

#[test]
#[ignore = "measures time and needs an optimised build"]
fn speed() {
    let filter = std::env::var("SPEED").unwrap_or_default();
    for char in "dfDFlhe".chars() {
        let dtype = DType::from_text(&char.to_string(), false).unwrap();
        let new = |shape: &[usize]| numbers(&dtype, shape);
        let show = |name: &str, f: &mut dyn FnMut() -> Result<NdArray>| {
            let name = format!("{char} {name}");
            if name.contains(&filter) {
                println!("{name:<24}{:12.3}", time(f));
            }
        };
        for n in [2, 3, 5, 8, 16, 32, 100, 300, 1000] {
            if n > 300 && "lh".contains(char) || n == 1000 && char == 'e' {
                continue;
            }
            let (a, b) = (new(&[n, n]), new(&[n, n]).t().copy().unwrap());
            show(&format!("matmul {n}"), &mut || matmul(&a, &b));
            if n > 1 && n <= 300 {
                show(&format!("dot {n}"), &mut || dot(&a, &b));
            }
            show(&format!("syrk {n}"), &mut || matmul(&a, a.t()));
            let v = new(&[n]);
            show(&format!("matvec {n}"), &mut || matvec(&a, &v));
            show(&format!("matmul_v {n}"), &mut || matmul(&v, &a));
        }
        let (a, b) = (new(&[100_000, 3, 3]), new(&[100_000, 3, 3]));
        show("matmul 1e5x3x3", &mut || matmul(&a, &b));
        let v = new(&[100_000, 3]);
        show("matvec 1e5x3x3", &mut || matvec(&a, &v));
        show("vecmat 1e5x3x3", &mut || vecmat(&v, &a));
        show("vecdot 1e5x3", &mut || vecdot(&v, &v));
        show("cross 1e5x3", &mut || cross(&v, &v));
        let (a, b) = (new(&[1000, 10, 10]), new(&[1000, 10, 10]));
        show("matmul 1000x10x10", &mut || matmul(&a, &b));
        let v = new(&[30, 40, 50]);
        show("tensordot", &mut || tensordot(&v, &v, ([0, 1], [0, 1])));
        for n in [3, 100, 10_000] {
            let v = new(&[n]);
            show(&format!("dot 1d {n}"), &mut || dot(&v, &v));
            show(&format!("inner 1d {n}"), &mut || inner(&v, &v));
            show(&format!("convolve {n}x5"), &mut || convolve(&v, new(&[5])));
            show(&format!("convolve {n}x50"), &mut || convolve(&v, new(&[50])));
        }
        let v = new(&[30, 30]);
        show("kron 30x30", &mut || kron(&v, &v));
        let v = new(&[1000, 1000]);
        show("dot number", &mut || dot(&v, 3i64));
    }
}
