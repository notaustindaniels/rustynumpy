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

pub trait Real: Element + PartialOrd {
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

struct Extremum<T, const MAX: bool, const PROPAGATE: bool>(PhantomData<T>);

impl<T: Real, const MAX: bool, const PROPAGATE: bool> Extremum<T, MAX, PROPAGATE> {
    /// Extremum of `acc` and `n` contiguous elements.
    ///
    /// Each lane keeps the extremum of its numbers and a mask that remembers
    /// NaNs, which is cheaper than to carry a NaN along.
    #[inline(always)]
    unsafe fn fold<const L: usize>(acc: T, p: *const u8, n: usize) -> T {
        let worst = if MAX { T::MIN } else { T::MAX };
        let better = |x: T, r: T| if MAX { x > r } else { x < r };
        let z = size_of::<T>();
        let mut lanes = [worst; L];
        let mut nans = [0u32; L];
        let mut numbers = [0u32; L];
        let mut i = 0;
        #[allow(clippy::eq_op)]
        while i + L <= n {
            for k in 0..L {
                let x = unsafe { T::read(p.add((i + k) * z)) };
                lanes[k] = if better(x, lanes[k]) { x } else { lanes[k] };
                if PROPAGATE {
                    nans[k] |= (x != x) as u32;
                } else {
                    numbers[k] |= (x == x) as u32;
                }
            }
            i += L;
        }
        let mut acc = acc;
        if i > 0 {
            if PROPAGATE && nans.iter().any(|&m| m != 0) {
                return T::NAN;
            }
            // If all elements are NaN the lanes still hold the start value.
            if PROPAGATE || numbers.iter().any(|&m| m != 0) {
                let r = lanes.iter().fold(worst, |r, &x| if better(x, r) { x } else { r });
                acc = pick::<T, MAX, PROPAGATE>(acc, r);
            }
        }
        while i < n {
            acc = pick::<T, MAX, PROPAGATE>(acc, unsafe { T::read(p.add(i * z)) });
            i += 1;
        }
        acc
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
                    acc = if z == 4 {
                        Self::fold::<LANES_32>(acc, b, n)
                    } else {
                        Self::fold::<LANES_64>(acc, b, n)
                    };
                } else {
                    for i in 0..n as isize {
                        acc = f(acc, T::read(b.wrapping_offset(i * sb)));
                    }
                }
                T::write(o, acc);
            } else if sa == c && sb == c && so == c {
                for i in 0..n {
                    T::write(o.add(i * z), f(T::read(a.add(i * z)), T::read(b.add(i * z))));
                }
            } else {
                for i in 0..n as isize {
                    let x = T::read(a.wrapping_offset(i * sa));
                    let y = T::read(b.wrapping_offset(i * sb));
                    T::write(o.wrapping_offset(i * so), f(x, y));
                }
            }
        }
        // Vectorised comparisons raise "invalid" for NaNs.
        rustynumpy_math::fpe::clear();
        Ok(())
    }
}

/// Kernel of `maximum` (`MAX`, `PROPAGATE_NAN`), `minimum` (`!MAX`), `fmax` and
/// `fmin` (`!PROPAGATE_NAN`) for `f32` or `f64`, including their reductions.
/// Among zeros of both signs a reduction may return either.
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
