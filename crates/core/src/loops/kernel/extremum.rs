//! `maximum`, `minimum`, `fmax` and `fmin` of floats
//! (`loops_minmax.dispatch.c.src`).

use std::marker::PhantomData;
use std::mem::size_of;

use super::{Kernel, select};
use crate::element::Element;
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn};

/// Accumulators of a reduction of 8-byte elements: four AVX-512 registers.
const LANES_64: usize = 32;
const LANES_32: usize = 64;

pub trait Real: Element + PartialOrd + Default {
    const MIN: Self;
    const MAX: Self;
    const NAN: Self;
}
impl Real for f32 {
    const MIN: f32 = f32::NEG_INFINITY;
    const MAX: f32 = f32::INFINITY;
    const NAN: f32 = f32::NAN;
}
impl Real for f64 {
    const MIN: f64 = f64::NEG_INFINITY;
    const MAX: f64 = f64::INFINITY;
    const NAN: f64 = f64::NAN;
}

/// The larger (`MAX`) or smaller of two numbers. A NaN wins if `PROPAGATE`, else
/// the other number does. The second operand is taken if both are equal, which
/// shows for zeros of different sign: this is what the instructions do.
#[inline(always)]
fn pick<T: Real, const MAX: bool, const PROPAGATE: bool>(a: T, b: T) -> T {
    let first = if MAX { a > b } else { a < b };
    #[allow(clippy::eq_op)]
    let nan = if PROPAGATE { a != a } else { b != b };
    if first | nan { a } else { b }
}
/// [`pick`] that takes the first of two equal numbers.
#[inline(always)]
fn pick_first<T: Real, const MAX: bool, const PROPAGATE: bool>(a: T, b: T) -> T {
    if a == b { a } else { pick::<T, MAX, PROPAGATE>(a, b) }
}

/// Extremum of `acc` and `n > 0` elements at any distance in NumPy's order: `step`
/// folds eight interleaved runs, `combine` their results by halves and then the rest.
/// The order shows if the functions disagree about zeros of different sign.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
pub(crate) unsafe fn interleaved<T: Element>(
    mut acc: T,
    p: *const u8,
    s: isize,
    n: usize,
    step: impl Fn(T, T) -> T,
    combine: impl Fn(T, T) -> T,
) -> T {
    let at = |i: usize| unsafe { T::read(p.wrapping_offset(i as isize * s)) };
    let mut i = 0;
    if n >= 8 {
        let mut m: [T; 8] = std::array::from_fn(at);
        i = 8;
        while i + 8 <= n {
            for (k, m) in m.iter_mut().enumerate() {
                *m = step(*m, at(i + k));
            }
            i += 8;
        }
        let f = &combine;
        acc = f(acc, f(f(f(m[0], m[1]), f(m[2], m[3])), f(f(m[4], m[5]), f(m[6], m[7]))));
    }
    while i < n {
        acc = combine(acc, at(i));
        i += 1;
    }
    acc
}

/// The zero that a reduction of contiguous elements returns if there are zeros of both
/// signs. NumPy's answer depends on the width of the vectors; this is the one of its
/// portable build (16 bytes), on every CPU. Call it if the extremum of `acc` and the
/// elements is a zero.
///
/// Equal elements replace each other from left to right in every lane, and the higher
/// lanes win in the end. The elements after the last vector replace the result, unless
/// `rest_loses`: then they are used only if there is no zero before them.
///
/// # Safety
/// `p` must be readable for `n` elements.
#[cold]
#[inline(never)]
unsafe fn zero_of<T: Real>(acc: T, p: *const u8, n: usize, rest_loses: bool) -> T {
    let at = |i: usize| unsafe { T::read(p.add(i * size_of::<T>())) };
    let is_zero = |x: &T| *x == T::default();
    // In the order in which they win.
    let lanes: &[usize] = if size_of::<T>() == 4 { &[3, 1, 2, 0] } else { &[1, 0] };
    let full = n - n % lanes.len();
    if !rest_loses && let Some(x) = (full..n).rev().map(at).find(is_zero) {
        return x;
    }
    // Every lane starts with `acc`.
    let last = |lane: &usize| (*lane..full).step_by(lanes.len()).rev().map(at).find(is_zero);
    if is_zero(&acc) {
        return last(&lanes[0]).unwrap_or(acc);
    }
    lanes.iter().find_map(last).or_else(|| (full..n).map(at).find(is_zero)).unwrap_or(acc)
}

struct Extremum<T, const MAX: bool, const PROPAGATE: bool>(PhantomData<T>);

impl<T: Real, const MAX: bool, const PROPAGATE: bool> Extremum<T, MAX, PROPAGATE> {
    /// Extremum of `acc` and `n` contiguous elements. The sign of a zero is arbitrary.
    #[inline(always)]
    unsafe fn fold<const L: usize>(acc: T, p: *const u8, n: usize) -> T {
        let mut acc = acc;
        let mut i = 0;
        let z = size_of::<T>();
        // SAFETY: `i` never exceeds `n`.
        unsafe {
            if !Self::blocks::<L>(&mut acc, p, &mut i, n)
                || !Self::blocks::<8>(&mut acc, p, &mut i, n)
            {
                return T::NAN;
            }
            while i < n {
                acc = pick::<T, MAX, PROPAGATE>(acc, T::read(p.add(i * z)));
                i += 1;
            }
        }
        acc
    }

    /// Combine `acc` with as many blocks of `L` elements as there are from element `i` on.
    /// Returns false if the result is NaN because of one of them.
    ///
    /// Each lane keeps the extremum of its numbers and a mask that remembers
    /// NaNs, which is cheaper than to carry a NaN along.
    #[inline(always)]
    unsafe fn blocks<const L: usize>(acc: &mut T, p: *const u8, i: &mut usize, n: usize) -> bool {
        if n - *i < L {
            return true;
        }
        let worst = if MAX { T::MIN } else { T::MAX };
        let better = |x: T, r: T| if MAX { x > r } else { x < r };
        let z = size_of::<T>();
        let mut lanes = [worst; L];
        let mut nans = [0u32; L];
        let mut numbers = [0u32; L];
        #[allow(clippy::eq_op)]
        while *i + L <= n {
            for k in 0..L {
                let x = unsafe { T::read(p.add((*i + k) * z)) };
                lanes[k] = if better(x, lanes[k]) { x } else { lanes[k] };
                if PROPAGATE {
                    nans[k] |= (x != x) as u32;
                } else {
                    numbers[k] |= (x == x) as u32;
                }
            }
            *i += L;
        }
        if PROPAGATE && nans.iter().fold(0, |r, m| r | m) != 0 {
            return false;
        }
        // If all elements are NaN the lanes still hold the start value.
        if PROPAGATE || numbers.iter().fold(0, |r, m| r | m) != 0 {
            // By halves: log2(L) dependent steps instead of L.
            let mut w = L;
            while w > 1 {
                w /= 2;
                let (lo, hi) = lanes.split_at_mut(w);
                for (r, x) in lo.iter_mut().zip(hi) {
                    *r = if better(*x, *r) { *x } else { *r };
                }
            }
            *acc = pick::<T, MAX, PROPAGATE>(*acc, lanes[0]);
        }
        true
    }
}

impl<T: Real, const MAX: bool, const PROPAGATE: bool> Kernel for Extremum<T, MAX, PROPAGATE> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        let (sa, sb, so) = (steps[0], steps[1], steps[2]);
        let z = size_of::<T>();
        let c = z as isize;
        let f = pick::<T, MAX, PROPAGATE>;
        unsafe {
            if a == o && sa == 0 && so == 0 {
                let mut acc = T::read(a);
                if sb == c {
                    let start = acc;
                    acc = if z == 4 {
                        Self::fold::<LANES_32>(acc, b, n)
                    } else {
                        Self::fold::<LANES_64>(acc, b, n)
                    };
                    if acc == T::default() {
                        acc = zero_of(start, b, n, !PROPAGATE && z == 4);
                    }
                } else {
                    // The compiler exchanged the operands of `fmax` and `fmin` in one place.
                    acc = if PROPAGATE {
                        interleaved(acc, b, sb, n, f, f)
                    } else {
                        interleaved(acc, b, sb, n, pick_first::<T, MAX, PROPAGATE>, f)
                    };
                }
                T::write(o, acc);
                rustynumpy_math::fpe::clear();
                return Ok(());
            }
            // `fmaxf` and `fminf` of the elements that do not fill 16 bytes: see below.
            let rest = if PROPAGATE || z != 4 { 0 } else { n % 4 };
            let full = n - rest;
            if sa == c && sb == c && so == c {
                if a == o {
                    // The compiler sees that the operands are the same.
                    for i in 0..full {
                        T::write(o.add(i * z), f(T::read(o.add(i * z)), T::read(b.add(i * z))));
                    }
                } else {
                    for i in 0..full {
                        T::write(o.add(i * z), f(T::read(a.add(i * z)), T::read(b.add(i * z))));
                    }
                }
            } else if sa == c && sb == 0 && so == c && full > 0 {
                let y = T::read(b);
                for i in 0..full {
                    T::write(o.add(i * z), f(T::read(a.add(i * z)), y));
                }
            } else {
                for i in 0..full as isize {
                    let x = T::read(a.wrapping_offset(i * sa));
                    let y = T::read(b.wrapping_offset(i * sb));
                    T::write(o.wrapping_offset(i * so), f(x, y));
                }
            }
            // In `accumulate` every result is the first operand of the next step.
            let accumulates = n > 1 && sa == so && o == a.wrapping_offset(sa);
            for i in full as isize..n as isize {
                let x = T::read(a.wrapping_offset(i * sa));
                let y = T::read(b.wrapping_offset(i * sb));
                // NumPy's binary takes the first of two equal numbers for two elements, which
                // it computes together, and the second one for the third or if the second
                // element needs the result of the first. Only zeros show it.
                let first = i < full as isize + 2 && !accumulates;
                let r = if first { pick_first::<T, MAX, PROPAGATE>(x, y) } else { f(x, y) };
                T::write(o.wrapping_offset(i * so), r);
            }
        }
        // Vectorised comparisons raise "invalid" for NaNs.
        rustynumpy_math::fpe::clear();
        Ok(())
    }
}

/// Kernel of `maximum` (`MAX`, `PROPAGATE_NAN`), `minimum` (`!MAX`), `fmax` and
/// `fmin` (`!PROPAGATE_NAN`) for `f32` or `f64`, including their reductions.
/// Which of two zeros they return follows NumPy's portable build.
pub fn float_extremum<T: Real, const MAX: bool, const PROPAGATE_NAN: bool>() -> LoopFn {
    select::<Extremum<T, MAX, PROPAGATE_NAN>>()
}

#[cfg(test)]
mod tests {
    use super::super::{CpuLevel, select_at};
    use super::*;
    use crate::ufunc::test_ctx;

    fn check<const MAX: bool, const P: bool>(v: &[f64], level: CpuLevel) {
        let run = select_at::<Extremum<f64, MAX, P>>(level);
        let ctx = test_ctx();
        for stride in [1usize, 2] {
            let n = (v.len() - 1) / stride;
            let mut want = v[0];
            for i in 0..n {
                want = pick::<f64, MAX, P>(want, v[1 + i * stride]);
            }
            let mut acc = v[0];
            let o = &mut acc as *mut f64 as *mut u8;
            let args = [o, v[1..].as_ptr() as *mut u8, o];
            unsafe { run(&ctx, &args, &[n], &[0, 8 * stride as isize, 0]) }.unwrap();
            assert!(acc == want || acc.is_nan() && want.is_nan(), "{acc} {want} {n} {level:?}");
        }
    }

    #[test]
    fn reductions_treat_nans_like_the_pairwise_rule() {
        for level in [CpuLevel::Base, CpuLevel::V2, CpuLevel::V3, CpuLevel::V4] {
            for n in [1, 2, 31, 32, 33, 34, 64, 65, 200] {
                let plain: Vec<f64> = (0..n).map(|i| ((i * 37) % 101) as f64 - 50.0).collect();
                let mut cases = vec![plain.clone(), vec![f64::NAN; n]];
                cases.push(vec![f64::NEG_INFINITY; n]);
                cases.push(vec![f64::INFINITY; n]);
                for at in [0, 1, n / 2, n - 1] {
                    let mut v = plain.clone();
                    v[at.min(n - 1)] = f64::NAN;
                    cases.push(v);
                    let mut v = vec![f64::NAN; n];
                    v[at.min(n - 1)] = f64::NEG_INFINITY;
                    cases.push(v);
                }
                for v in &cases {
                    check::<true, true>(v, level);
                    check::<false, true>(v, level);
                    check::<true, false>(v, level);
                    check::<false, false>(v, level);
                }
            }
        }
    }
}
