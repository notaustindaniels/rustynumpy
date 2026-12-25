//! Measurements, not a test:
//! `cargo test --profile fastrel -p rustynumpy-math --test k_sort -- --ignored --nocapture`

use std::time::Instant;

use rustynumpy_math::sorting::*;

use crate::data::{build, typed};
use crate::identity;

/// Best time in ms of several runs on a fresh copy.
fn best(n: usize, mut run: impl FnMut() -> f64) -> f64 {
    (0..if n < 10_000 { 300 } else { 9 }).map(|_| run()).fold(f64::MAX, f64::min)
}

fn measure<T: SortKey>(dtype: &str, v: &[T]) {
    let n = v.len();
    let sort = |f: &dyn Fn(&mut [T])| {
        best(n, || {
            let mut v = v.to_vec();
            let start = Instant::now();
            f(&mut v);
            start.elapsed().as_secs_f64() * 1e3
        })
    };
    let argsort = |f: &dyn Fn(&[T], &mut [i64])| {
        best(n, || {
            let mut idx = identity(n);
            let start = Instant::now();
            f(v, &mut idx);
            start.elapsed().as_secs_f64() * 1e3
        })
    };
    println!(
        "{n:8} {dtype}: sort {:.4}, without vectors {:.4}, introsort {:.4}, timsort {:.4}, \
         argsort {:.4}, stable {:.4}, partition {:.4}, argpartition {:.4}",
        sort(&|v| sort_kernel::<T>(SortKind::Quick, false)(v).unwrap()),
        sort(&|v| {
            T::sort_fast(v, false, false);
        }),
        sort(&|v| quicksort(v, false)),
        sort(&|v| timsort(v, false).unwrap()),
        argsort(&|v, i| argsort_kernel::<T>(SortKind::Quick, false)(v, i).unwrap()),
        argsort(&|v, i| argsort_kernel::<T>(SortKind::Stable, false)(v, i).unwrap()),
        sort(&|v| partition(v, &[n / 2])),
        argsort(&|v, i| argpartition(v, i, &[n / 2])),
    );
}

#[test]
#[ignore = "takes long and needs an optimised build"]
fn speed() {
    for n in [20, 100, 1000, 1_000_000] {
        let bytes = |dtype: &str| build(dtype, "random", n, 1);
        // Uniform in 0..1, like np.random.
        let floats: Vec<f64> =
            typed::<u64>(&bytes("u8")).iter().map(|&x| (x >> 11) as f64 * 2f64.powi(-53)).collect();
        measure("f8", &floats);
        measure("f4", &floats.iter().map(|&x| x as f32).collect::<Vec<_>>());
        measure("i8", &typed::<i64>(&bytes("i8")));
        measure("i4", &typed::<i32>(&bytes("i4")));
        measure("i2", &typed::<i16>(&bytes("i2")));
        measure("u1", &typed::<u8>(&bytes("u1")));
        measure("M8", &typed::<Datetime>(&bytes("M8[s]")));
        measure("c16", &typed::<rustynumpy_math::c128>(&bytes("c16")));
    }
}
