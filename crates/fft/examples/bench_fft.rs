//! Time of the transforms in microseconds, as `numpy.fft` would be called.
//!
//! ```text
//! cargo run --release -p rustynumpy-fft --example bench_fft [filter]
//! ```
//! `filter` keeps the lines that contain it. The same calls in Python:
//! `timeit.repeat("np.fft.fft(a)", ...)` with `a = np.random.random(shape).astype(dtype)`.

use std::hint::black_box;
use std::time::Instant;

use rustynumpy_core::error::Result;
use rustynumpy_core::{DType, NdArray};
use rustynumpy_fft::*;

/// Best time over about half a second, at least five runs.
fn time(mut f: impl FnMut()) -> f64 {
    let (mut best, mut repeat, mut runs) = (f64::INFINITY, 1u32, 0);
    let start = Instant::now();
    while runs < 5 || start.elapsed().as_secs_f64() < 0.5 {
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

fn main() -> Result<()> {
    let filter = std::env::args().nth(1).unwrap_or_default();
    let shapes: &[&[usize]] = &[
        &[8],
        &[1000],
        &[1 << 16],
        &[1 << 20],
        &[100_003],
        &[1000, 1000],
        &[10000, 8],
        &[10000, 16],
        &[1000, 100],
        &[100, 1000],
        &[64, 64, 64],
    ];
    let first = |f: fn(&NdArray, &FftOpts) -> Result<NdArray>| {
        move |a: &NdArray| f(a, &FftOpts { axis: 0.into(), ..Default::default() })
    };
    let ortho = |a: &NdArray| fft_with(a, &FftOpts { norm: Norm::Ortho, ..Default::default() });
    let functions: [(&str, bool, &dyn Fn(&NdArray) -> Result<NdArray>); 9] = [
        ("fft", false, &fft),
        ("ifft", false, &ifft),
        ("rfft", true, &rfft),
        ("irfft", false, &irfft),
        ("fft ortho", false, &ortho),
        ("fft axis=0", false, &first(fft_with)),
        ("rfft axis=0", true, &first(rfft_with)),
        ("fftn", false, &fftn),
        ("rfftn", true, &rfftn),
    ];
    for shape in shapes {
        let size: usize = shape.iter().product();
        let numbers: Vec<f64> =
            (0..size).map(|i| (i as f64 * 0.618033988749895).fract() - 0.5).collect();
        let a = NdArray::from_shape_vec(shape.to_vec(), numbers)?;
        for (name, real, f) in functions {
            if shape.len() == 1 && (name.contains("axis") || name.ends_with('n')) {
                continue;
            }
            for dtype in if real { [DType::F64, DType::F32] } else { [DType::C128, DType::C64] } {
                let line = format!("{name} {dtype} {shape:?}");
                if !line.contains(&filter) {
                    continue;
                }
                let a = a.astype(&dtype)?;
                f(&a)?;
                println!("{line}\t{:.3}", time(|| drop(black_box(f(black_box(&a)).unwrap()))));
            }
        }
    }
    Ok(())
}
