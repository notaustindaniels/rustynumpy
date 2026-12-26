//! Best times of methods of `Generator`, in nanoseconds for each number.
//!
//! ```text
//! cargo run --release -p rustynumpy-random --example bench_generator
//! ```

use std::hint::black_box;
use std::time::Instant;

use rustynumpy_core::create::full;
use rustynumpy_core::{DType, Result};
use rustynumpy_random::generator::{IntegersOpts, RandomOpts, StandardNormalOpts};
use rustynumpy_random::{Generator, MT19937, default_rng};

const N: usize = 1_000_000;

fn best(name: &str, count: usize, mut run: impl FnMut() -> Result<()>) -> Result<()> {
    let mut best = f64::INFINITY;
    for _ in 0..15 {
        let start = Instant::now();
        run()?;
        best = best.min(start.elapsed().as_secs_f64());
    }
    println!("{name}\t{:.2}", best * 1e9 / count as f64);
    Ok(())
}

fn main() -> Result<()> {
    let rng = default_rng(1)?;
    let legacy = Generator::new(MT19937::new(1)?);
    let single = || Some(DType::F32);
    let of = |dtype| IntegersOpts { size: N.into(), dtype: Some(dtype), ..Default::default() };
    macro_rules! table {
        ($($name:literal: $count:expr, $made:expr;)*) => {
            $(best($name, $count, || Ok(drop(black_box($made?))))?;)*
        };
    }
    let shapes = full(N, 2.5)?;
    table! {
        "random": N, rng.random(N);
        "random f4": N, rng.random_with(
            &RandomOpts { size: N.into(), dtype: single(), ..Default::default() });
        "random MT19937": N, legacy.random(N);
        "standard_normal": N, rng.standard_normal(N);
        "standard_normal f4": N, rng.standard_normal_with(
            &StandardNormalOpts { size: N.into(), dtype: single(), ..Default::default() });
        "standard_normal MT19937": N, legacy.standard_normal(N);
        "normal(1, 2)": N, rng.normal(1.0, 2.0, N);
        "standard_exponential": N, rng.standard_exponential(N);
        "integers(1000)": N, rng.integers(0, 1000, N);
        "integers(2**40)": N, rng.integers(0, 1i64 << 40, N);
        "integers(200) u1": N, rng.integers_with(200, &of(DType::U8));
        "integers(200) u4": N, rng.integers_with(200, &of(DType::U32));
        "gamma(array)": N, rng.gamma(&shapes, 1.0, None);
        "poisson(3)": N, rng.poisson(3.0, N);
        "binomial(10, 0.3)": N, rng.binomial(10, 0.3, N);
        "permutation": N, rng.permutation(N, 0);
        "random()": 1, rng.random(None);
        "normal(1, 2)()": 1, rng.normal(1.0, 2.0, None);
    }
    Ok(())
}
