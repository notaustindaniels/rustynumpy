//! NumPy's own tests that compare the algorithms with each other: arrays of every length up to
//! 512 with special values, and orders that are bad for quicksort.

use std::cmp::Ordering;

use rustynumpy_core::sorting::{
    SortKind, SortOpts, argpartition, argsort_with, partition, sort_with,
};
use rustynumpy_core::{Element, NdArray, s};

const KINDS: [SortKind; 3] = [SortKind::Quicksort, SortKind::Heapsort, SortKind::Stable];

/// A linear congruential generator.
struct Random(u64);

impl Random {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 17
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn opts(kind: SortKind, descending: bool) -> SortOpts {
    SortOpts {
        kind: (!descending).then_some(kind),
        descending: descending.then_some(true),
        stable: descending.then_some(kind == SortKind::Stable),
        ..Default::default()
    }
}

/// Elements are the same if `order` says so.
fn check<T: Element + PartialOrd + std::fmt::Debug>(
    v: Vec<T>,
    order: fn(&T, &T) -> Ordering,
    k: usize,
) {
    let a = NdArray::from_vec(v.clone());
    let same = |x: &T, y: &T| order(x, y).is_eq();
    for descending in [false, true] {
        let mut expected: Vec<(T, usize)> = v.iter().copied().zip(0..).collect();
        expected.sort_by(|(x, _), (y, _)| {
            let nan = |x: &T| x.partial_cmp(x).is_none();
            // NaNs go to the end in both directions.
            let flip = descending && !nan(x) && !nan(y);
            if flip { order(y, x) } else { order(x, y) }
        });
        for kind in KINDS {
            let opts = &opts(kind, descending);
            let sorted: Vec<T> = sort_with(&a, -1, opts).unwrap().to_vec().unwrap();
            let idx: Vec<i64> = argsort_with(&a, -1, opts).unwrap().to_vec().unwrap();
            assert_eq!(sorted.len(), v.len());
            for (i, (x, place)) in expected.iter().enumerate() {
                assert!(same(&sorted[i], x), "{kind:?} {descending} at {i} of {v:?}");
                assert!(same(&v[idx[i] as usize], x), "{kind:?} {descending} at {i} of {v:?}");
                assert!(kind != SortKind::Stable || idx[i] as usize == *place);
            }
            let mut idx = idx;
            idx.sort();
            assert!(idx.into_iter().eq(0..v.len() as i64));
        }
        if descending {
            continue;
        }
        let part: Vec<T> = partition(&a, k, -1).unwrap().to_vec().unwrap();
        let idx: Vec<i64> = argpartition(&a, k, -1).unwrap().to_vec().unwrap();
        for part in [part, idx.iter().map(|&i| v[i as usize]).collect()] {
            assert!(same(&part[k], &expected[k].0));
            assert!(part[..k].iter().all(|x| order(x, &part[k]).is_le()));
            assert!(part[k..].iter().all(|x| order(x, &part[k]).is_ge()));
        }
    }
}

/// Numbers before NaNs.
macro_rules! nan_last {
    ($t:ty) => {
        |a: &$t, b: &$t| a.partial_cmp(b).unwrap_or_else(|| a.is_nan().cmp(&b.is_nan()))
    };
}

#[test]
fn integers_of_every_length() {
    let mut rng = Random(1);
    let lengths: Vec<usize> = if cfg!(miri) { vec![1, 2, 16, 17, 60] } else { (1..512).collect() };
    macro_rules! all {
        ($($t:ty)*) => { $(
            for &n in &lengths {
                let mut v: Vec<$t> = (0..n).map(|_| rng.next() as $t).collect();
                for _ in 0..10 {
                    v[rng.below(n)] = <$t>::MIN;
                    v[rng.below(n)] = <$t>::MAX;
                }
                v[n - 1] = <$t>::MAX;
                check(v, |a, b| a.cmp(b), rng.below(n));
            }
        )* };
    }
    all!(i8 u8 i16 u16 i32 u32 i64 u64);
}

#[test]
fn floats_of_every_length() {
    let mut rng = Random(2);
    let lengths: Vec<usize> = if cfg!(miri) { vec![1, 2, 16, 17, 60] } else { (1..512).collect() };
    macro_rules! all {
        ($($t:ty, $of:expr;)*) => { $(
            for &n in &lengths {
                let of = $of;
                let specials = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -0.0, 0.0];
                let plain: Vec<$t> = (0..n).map(|_| of(rng.below(1 << 20) as f64 / 1e6 - 0.5)).collect();
                let mut mixed = plain.clone();
                for x in specials {
                    mixed[rng.below(n)] = of(x);
                }
                let mut last = plain;
                last[n - 1] = of(f64::INFINITY);
                let ends = (0..n).map(|_| of(specials[1 + rng.below(2)])).collect();
                for v in [mixed, last, ends] {
                    check(v, nan_last!($t), rng.below(n));
                }
            }
        )* };
    }
    all!(rustynumpy_core::element::f16, rustynumpy_core::element::f16::from_f64;
         f32, |x: f64| x as f32; f64, |x: f64| x;);
}

#[test]
#[cfg_attr(miri, ignore)]
fn all_half_precision_numbers() {
    use rustynumpy_core::element::f16;
    let v: Vec<f16> = (0..=u16::MAX).map(|i| f16::from_bits(i.wrapping_mul(40503))).collect();
    check(v, nan_last!(f16), 30000);
}

/// Orders for which a plain quicksort or quickselect needs quadratic time.
#[test]
#[cfg_attr(miri, ignore)]
fn degraded_orders() {
    const N: usize = 300_000;
    let mut v: Vec<i64> = (0..N as i64).collect();
    let mut size = N;
    while size > 3 {
        v.swap(size / 2, size - 2);
        size -= 2;
    }
    let a = NdArray::from_vec(v.clone());
    let ordered = sort_with(&a, -1, &SortOpts::default()).unwrap();
    assert!(ordered.to_vec::<i64>().unwrap().into_iter().eq(0..N as i64));
    let idx = argsort_with(&a, -1, &SortOpts::default()).unwrap().to_vec::<i64>().unwrap();
    assert!(idx.into_iter().map(|i| v[i as usize]).eq(0..N as i64));

    for n in [N, N + 1] {
        let mut v: Vec<i64> = (0..n as i64).collect();
        v.rotate_right(n / 2 + n % 2);
        let part = partition(&NdArray::from_vec(v), n / 2 + 1, -1).unwrap();
        assert_eq!(part.i(s![n / 2 + 1]).unwrap().to_vec::<i64>().unwrap(), [n as i64 / 2 + 1]);
    }
}
