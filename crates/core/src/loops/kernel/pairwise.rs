//! Sums that split their input in halves (`@TYPE@_pairwise_sum` in
//! `loops_utils.h.src`).
//!
//! The rounding error of a pairwise sum grows with the logarithm of the length
//! only. The grouping is NumPy's, so results agree to the last bit.

use std::mem::size_of;
use std::ops::Add;

use crate::element::{Complex, Element, c64, c128, f16};

/// Values per block that is summed without splitting.
const BLOCK: usize = 128;
/// Halving a length of 64 bits down to a block needs fewer levels than this.
const DEPTH: usize = 64;

/// Elements that are summed by halves.
pub trait Summand: Element {
    /// The type partial sums have: `f32` for `f16`, else the type itself.
    type Sum: Copy + Add<Output = Self::Sum>;
    /// Negative zero, the neutral element: it does not turn `-0.0` into `0.0`.
    const START: Self::Sum;
    /// Floating point numbers per element.
    const PARTS: usize = 1;
    fn widen(self) -> Self::Sum;
}

macro_rules! summand {
    ($($t:ty, $sum:ty, $start:expr, $parts:expr, |$x:ident| $widen:expr;)*) => {$(
        impl Summand for $t {
            type Sum = $sum;
            const START: $sum = $start;
            const PARTS: usize = $parts;
            #[inline(always)]
            fn widen(self) -> $sum {
                let $x = self;
                $widen
            }
        }
    )*};
}
summand! {
    f16, f32, -0.0, 1, |x| super::super::basic::half_to_f32(x);
    f32, f32, -0.0, 1, |x| x;
    f64, f64, -0.0, 1, |x| x;
    c64, c64, Complex::new(-0.0, -0.0), 2, |x| x;
    c128, c128, Complex::new(-0.0, -0.0), 2, |x| x;
}

/// Up to [`BLOCK`] numbers with eight accumulators, or four complex ones.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
unsafe fn block<T: Summand, const L: usize>(p: *const u8, s: isize, n: usize) -> T::Sum {
    let at = |i: usize| unsafe { T::read(p.wrapping_offset(i as isize * s)).widen() };
    let mut i = 0;
    let mut sum = T::START;
    if n >= L {
        let mut r = [T::START; L];
        for (k, r) in r.iter_mut().enumerate() {
            *r = at(k);
        }
        i = L;
        while i + L <= n {
            for (k, r) in r.iter_mut().enumerate() {
                *r = *r + at(i + k);
            }
            i += L;
        }
        // Neighbours first: ((r0 + r1) + (r2 + r3)) + ((r4 + r5) + (r6 + r7)).
        let mut w = L;
        while w > 1 {
            w /= 2;
            for k in 0..w {
                r[k] = r[2 * k] + r[2 * k + 1];
            }
        }
        sum = r[0];
    }
    while i < n {
        sum = sum + at(i);
        i += 1;
    }
    sum
}

#[inline(always)]
unsafe fn any_block<T: Summand>(p: *const u8, s: isize, n: usize) -> T::Sum {
    let z = size_of::<T>() as isize;
    unsafe {
        match (T::PARTS == 2, s == z) {
            // A constant stride lets the compiler use vectors.
            (false, true) => block::<T, 8>(p, z, n),
            (false, false) => block::<T, 8>(p, s, n),
            (true, true) => block::<T, 4>(p, z, n),
            (true, false) => block::<T, 4>(p, s, n),
        }
    }
}

/// Sum of `n` elements at `p`, `p + s`, ...; negative zero if there are none.
/// Add the result to the start of a reduction, which NumPy does not split.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
pub unsafe fn sum<T: Summand>(p: *const u8, s: isize, n: usize) -> T::Sum {
    let most = BLOCK / T::PARTS;
    if n <= most {
        return unsafe { any_block::<T>(p, s, n) };
    }
    // The recursion of NumPy with a stack of its own, so that all of it is
    // compiled for the CPU level of the caller. `todo` holds second halves,
    // with the number of finished sums that wait for each of them.
    let (mut sums, mut n_sums) = ([T::START; DEPTH], 0);
    let mut todo = [(0usize, 0usize, 0usize); DEPTH];
    let mut n_todo = 0;
    let (mut start, mut len) = (0, n);
    loop {
        while len > most {
            let half = len * T::PARTS / 2;
            let half = (half - half % 8) / T::PARTS;
            todo[n_todo] = (start + half, len - half, n_sums);
            n_todo += 1;
            len = half;
        }
        sums[n_sums] = unsafe { any_block::<T>(p.wrapping_offset(start as isize * s), s, len) };
        n_sums += 1;
        // Join pairs until the next second half belongs to the last sum.
        let waiting = if n_todo > 0 { todo[n_todo - 1].2 + 1 } else { 1 };
        while n_sums > waiting {
            n_sums -= 1;
            sums[n_sums - 1] = sums[n_sums - 1] + sums[n_sums];
        }
        if n_todo == 0 {
            return sums[0];
        }
        n_todo -= 1;
        (start, len) = (todo[n_todo].0, todo[n_todo].1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// NumPy's function as it is written there.
    fn reference(v: &[f64]) -> f64 {
        let n = v.len();
        if n < 8 {
            return v.iter().fold(-0.0, |a, b| a + b);
        }
        if n > BLOCK {
            let mut h = n / 2;
            h -= h % 8;
            return reference(&v[..h]) + reference(&v[h..]);
        }
        let mut r: [f64; 8] = v[..8].try_into().unwrap();
        let end = n - n % 8;
        for i in 8..end {
            r[i % 8] += v[i];
        }
        let s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
        v[end..].iter().fold(s, |a, b| a + b)
    }

    #[test]
    fn same_grouping_as_the_recursion() {
        let v: Vec<f64> = (0..5000).map(|i| ((i * 7919) % 1009) as f64 * 0.1 - 3.7).collect();
        let w: Vec<f64> = v.iter().flat_map(|&x| [x, f64::NAN]).collect();
        for n in (0..700).chain([1000, 1024, 1025, 2047, 4096, 4999]) {
            let want = reference(&v[..n]).to_bits();
            let (p, q) = (v.as_ptr() as *const u8, w.as_ptr() as *const u8);
            unsafe {
                assert_eq!(sum::<f64>(p, 8, n).to_bits(), want, "{n}");
                assert_eq!(sum::<f64>(q, 16, n).to_bits(), want, "{n} strided");
            }
        }
    }

    #[test]
    fn negative_zero_survives() {
        let v = [-0.0f64; 300];
        for n in [0, 1, 7, 8, 200, 300] {
            let s = unsafe { sum::<f64>(v.as_ptr() as *const u8, 8, n) };
            assert_eq!(s.to_bits(), (-0.0f64).to_bits());
        }
    }
}
