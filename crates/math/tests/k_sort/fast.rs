//! The fast sorts of `sort_kernel`, with and without vector instructions, against
//! the ports of NumPy's algorithms, which the golden records check.

use rustynumpy_math::f16;
use rustynumpy_math::sorting::*;

use crate::data::{PATTERNS, build, bytes_of, noise, typed};

/// Numbers whose bits matter except in NaNs.
trait Bits: SortKey {
    fn bits(self) -> u64;
}
macro_rules! bits {
    ($($t:ty: |$x:ident| $bits:expr),*) => {$(
        impl Bits for $t {
            fn bits(self) -> u64 {
                let $x = self;
                let bits = $bits;
                bits as u64
            }
        }
    )*};
}
bits!(u8: |x| x, i8: |x| x, u16: |x| x, i16: |x| x, u32: |x| x, i32: |x| x, u64: |x| x, i64: |x| x,
      f16: |x| if x.is_nan() { 0x7e00 } else { x.to_bits() },
      f32: |x| if x.is_nan() { 0x7fc00000 } else { x.to_bits() },
      f64: |x| if x.is_nan() { 0x7ff8 << 48 } else { x.to_bits() },
      Datetime: |x| x.0, Timedelta: |x| x.0);

fn bits<T: Bits>(v: &[T]) -> Vec<u64> {
    v.iter().map(|x| x.bits()).collect()
}

/// Returns whether the fast sort was used.
fn check<T: Bits>(v: &[T], what: &str) -> bool {
    let mut used = false;
    for descending in [false, true] {
        let mut expected = v.to_vec();
        quicksort(&mut expected, descending);
        let mut found = v.to_vec();
        sort_kernel::<T>(SortKind::Quick, descending)(&mut found).unwrap();
        assert!(bits(&found) == bits(&expected), "{what}, descending: {descending}");
        // The stable sort keeps the order of NaNs too.
        let mut stable = v.to_vec();
        timsort(&mut stable, descending).unwrap();
        for vectors in [false, true] {
            let mut found = v.to_vec();
            if T::sort_fast(&mut found, descending, vectors) {
                used = true;
                assert!(
                    bytes_of(&found) == bytes_of(&stable),
                    "{what}, descending: {descending}, vectors: {vectors}"
                );
            }
        }
    }
    used
}

fn check_type<T: Bits>(dtype: &str) {
    let mut used = 0;
    for pattern in PATTERNS {
        // Around the sizes of vectors, networks and blocks, and the thresholds.
        let all: Vec<usize> = (0..300)
            .chain((300..700).step_by(7))
            .chain([1000, 2047, 4095, 4096, 4097, 9999])
            .collect();
        // Few under miri, which is slow.
        let sizes = if cfg!(miri) { &[0, 1, 17, 40, 130] } else { &all[..] };
        for &n in sizes {
            let v = typed::<T>(&build(dtype, pattern, n, n as u64));
            used += check(&v, &format!("{dtype} {pattern} {n}")) as usize;
        }
    }
    assert!(
        used > if cfg!(miri) { 9 } else { 1000 },
        "{dtype}: the fast sort was used {used} times only"
    );
}

#[test]
fn fast_integers() {
    check_type::<u8>("u1");
    check_type::<i8>("i1");
    check_type::<u16>("u2");
    check_type::<i16>("i2");
    check_type::<u32>("u4");
    check_type::<i32>("i4");
}
#[test]
fn fast_long_integers_and_times() {
    check_type::<u64>("u8");
    check_type::<i64>("i8");
    check_type::<Datetime>("M8[s]");
    check_type::<Timedelta>("m8[s]");
}
#[test]
fn fast_floats() {
    check_type::<f16>("f2");
    check_type::<f32>("f4");
    check_type::<f64>("f8");
}

/// Numbers with only one kind of zero, with NaNs and infinities, few and many
/// distinct ones, in lengths that take the vector code through deep recursion.
#[test]
fn fast_large() {
    for (n, distinct) in [(50_000, 2), (50_000, 37), (60_000, 3000), (100_003, 1 << 40)] {
        let r = noise(n, 5);
        let ints: Vec<i64> =
            r.iter().map(|x| (x % distinct) as i64 - distinct as i64 / 2).collect();
        assert!(check(&ints, "i8"));
        assert!(check(&ints.iter().map(|&x| x as i32).collect::<Vec<_>>(), "i4"));
        let mut floats: Vec<f64> = ints.iter().map(|&x| x as f64 / 3.0).collect();
        assert!(check(&floats, "f8"));
        for i in (0..n).step_by(11) {
            floats[i] = match r[i] % 4 {
                0 => f64::NAN,
                1 => f64::INFINITY,
                2 => f64::NEG_INFINITY,
                _ => f64::from_bits(0xFFF0_0000_0000_0001 + r[i] % 1000),
            };
        }
        assert!(check(&floats, "f8 with NaNs"));
        assert!(check(&floats.iter().map(|&x| x as f32).collect::<Vec<_>>(), "f4 with NaNs"));
        // Both zeros: NumPy's order.
        floats[1] = -0.0;
        floats[n - 2] = 0.0;
        assert!(!check(&floats, "f8 with both zeros"));
        // Few runs.
        let mut runs: Vec<u64> = (0..n as u64).collect();
        runs[n / 2..].reverse();
        assert!(check(&runs, "two runs"));
    }
}

/// Random lengths up to several partitions, few or many distinct values in any part
/// of the number, and the extreme values, which are also what fills up vectors.
#[test]
fn fast_random_lengths() {
    let (rounds, limits) = if cfg!(miri) { (3, [40, 90, 200]) } else { (400, [260, 1200, 9000]) };
    for (round, r) in noise(rounds, 99).into_iter().enumerate() {
        let n = (r >> 32) as usize % limits[round % 3];
        let distinct = [2, 3, 10, 1000, u64::MAX][(r % 5) as usize];
        let shift = r >> 8 & 63;
        let v: Vec<i64> = noise(n, r)
            .iter()
            .map(|&x| match x % 16 {
                0 if distinct > 5 => i64::MAX,
                1 if distinct > 5 => i64::MIN,
                _ => (((x >> 4) % distinct) << shift) as i64,
            })
            .collect();
        let what = format!("{n} numbers, {distinct} distinct, shifted by {shift}");
        check(&v, &what);
        check(&v.iter().map(|&x| Timedelta(x)).collect::<Vec<_>>(), &what);
        check(&v.iter().map(|&x| (x ^ x >> 32) as u32).collect::<Vec<_>>(), &what);
        check(&v.iter().map(|&x| f64::from_bits(x as u64 | 1)).collect::<Vec<_>>(), &what);
    }
}
