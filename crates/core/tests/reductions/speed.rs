//! Measurements, not a test:
//! `cargo test --profile fastrel -p rustynumpy-core --test reductions speed -- --ignored --nocapture`

use std::hint::black_box;
use std::time::{Duration, Instant};

use rustynumpy_core::NdArray;

/// Best time of one call in ns.
fn time(mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(60) {
        let start = Instant::now();
        let mut calls = 0;
        while calls < 200 && start.elapsed() < Duration::from_millis(2) {
            f();
            calls += 1;
        }
        best = best.min(start.elapsed().as_secs_f64() * 1e9 / calls as f64);
    }
    best
}

#[test]
#[ignore = "measures time and needs an optimised build"]
fn speed() {
    for n in [10, 1000, 1_000_000] {
        let raw = (0..n).map(|i: usize| (i.wrapping_mul(7919) * 10_007 % 12_671) as f64 / 128.0);
        let a: Vec<f64> = raw.collect();
        let floats = a.iter().map(|x| *x as f32).collect::<Vec<_>>();
        let integers = a.iter().map(|x| *x as i64).collect::<Vec<_>>();
        let arrays = [NdArray::from_vec(a), NdArray::from_vec(floats), NdArray::from_vec(integers)];
        for a in &arrays {
            let square = match n {
                1_000_000 => Some(a.reshape([1000, 1000]).unwrap()),
                _ => None,
            };
            let measure = |name: &str, f: &dyn Fn(&NdArray, Option<isize>) -> NdArray| {
                let mut line = format!("{} {n:8} {name:8}", a.dtype().char());
                let mut all = vec![(a, None)];
                if let Some(square) = &square {
                    all.extend([(square, Some(0)), (square, Some(1))]);
                }
                for (a, axis) in all {
                    let ns = time(|| drop(black_box(f(black_box(a), axis))));
                    line += &format!(" {ns:12.1}");
                }
                println!("{line}");
            };
            measure("sum", &|a, axis| a.sum(axis).unwrap());
            measure("max", &|a, axis| a.max(axis).unwrap());
            measure("mean", &|a, axis| a.mean(axis).unwrap());
            measure("var", &|a, axis| a.var(axis).unwrap());
            measure("std", &|a, axis| a.std(axis).unwrap());
            measure("argmax", &|a, axis| a.argmax(axis).unwrap());
            measure("argmin", &|a, axis| a.argmin(axis).unwrap());
            measure("cumsum", &|a, axis| a.cumsum(axis).unwrap());
            measure("ptp", &|a, axis| a.ptp(axis).unwrap());
            measure("round", &|a, _| a.round(2).unwrap());
        }
    }
}
