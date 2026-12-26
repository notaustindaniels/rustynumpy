//! Measurements, not a test:
//! `cargo test --profile fastrel -p rustynumpy-core --test einsum speed -- --ignored --nocapture`.
//! The environment variable `SPEED` selects the lines that contain it.

use std::time::{Duration, Instant};

use rustynumpy_core::linear::einsum::{EinsumOpts, einsum_path, einsum_with};
use rustynumpy_core::{DType, NdArray};

/// Best time of one call in µs.
fn time(mut f: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    let begin = Instant::now();
    while begin.elapsed() < Duration::from_millis(150) {
        let start = Instant::now();
        let mut calls = 0;
        while calls < 100 && start.elapsed() < Duration::from_millis(2) {
            f();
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
    let cases: &[(&str, &[&[usize]])] = &[
        ("ij,jk->ik", &[&[3, 3], &[3, 3]]),
        ("ij,jk->ik", &[&[100, 100], &[100, 100]]),
        ("ii->", &[&[3, 3]]),
        ("ii->", &[&[1000, 1000]]),
        ("i->", &[&[100_000]]),
        ("i,i->", &[&[3]]),
        ("i,i->", &[&[1000]]),
        ("i,i->", &[&[100_000]]),
        ("i,i->i", &[&[10_000], &[10_000]]),
        ("ij->ji", &[&[100, 100]]),
        ("ijk->j", &[&[5, 5, 5]]),
        ("ijk->j", &[&[50, 60, 70]]),
        ("ijk->k", &[&[50, 60, 70]]),
        ("ijk->i", &[&[50, 60, 70]]),
        ("bij,bjk->bik", &[&[50, 10, 10], &[50, 10, 10]]),
        ("ij,jk,kl->il", &[&[5, 5], &[5, 5], &[5, 5]]),
        ("ij,jk,kl->il", &[&[20, 20], &[20, 20], &[20, 20]]),
        ("i,ij,j->", &[&[100], &[100, 100], &[100]]),
    ];
    for char in "dflDbe?".chars() {
        let dtype = DType::from_text(&char.to_string(), false).unwrap();
        for (text, shapes) in cases {
            let mut ops: Vec<_> = shapes.iter().map(|shape| numbers(&dtype, shape)).collect();
            if ops.len() <= text.split("->").next().unwrap().matches(',').count() {
                ops.push(ops[0].copy().unwrap());
            }
            for optimize in [false, true] {
                let name = format!("{char} {text} {} {optimize}", shapes[0][0]);
                if (ops.len() > 1 || !optimize) && name.contains(&filter) {
                    let opts = EinsumOpts { optimize: optimize.into(), ..Default::default() };
                    let us = time(|| {
                        drop(std::hint::black_box(einsum_with(*text, &ops, &opts).unwrap()))
                    });
                    println!("{name:<32}{us:12.3}");
                }
            }
        }
    }
    // For comparison with `ij,jk->ik` in steps.
    for char in "dflb".chars() {
        let a = numbers(&DType::from_text(&char.to_string(), false).unwrap(), &[100, 100]);
        println!("{:<32}{:12.3}", format!("matmul {char}"), time(|| drop(a.dot(&a).unwrap())));
    }
    let a = numbers(&DType::F64, &[5, 5]);
    let us = time(|| drop(einsum_path("ij,jk,kl,lm->im", [&a, &a, &a, &a]).unwrap()));
    println!("{:<32}{us:12.3}", "path");
}
