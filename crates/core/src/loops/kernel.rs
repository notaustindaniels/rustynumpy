//! One source per loop, compiled for several CPU levels.
//!
//! Write the scalar operation as a closure and pass it to [`unary`], [`binary`]
//! or [`reorderable`]; for anything else implement [`Kernel`] and use
//! [`select`]. The CPU is examined once, when the loop table is built, so a call
//! costs nothing extra. Debug builds compile the base level only: test the others
//! with `--profile fastrel`.

mod extremum;
pub mod lanes;
mod logical;
mod masked;
pub mod pairwise;

use std::marker::PhantomData;
use std::mem::size_of;
use std::sync::OnceLock;

use crate::element::Element;
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn};

pub(crate) use extremum::interleaved;
pub use extremum::{Real, float_extremum};
pub(crate) use logical::Logical;
pub use logical::{all, any, logical_and, logical_or};
pub use masked::{Mask, run_masked};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum CpuLevel {
    Base,
    V2,
    V3,
    V4,
}

/// A loop body, compiled once per CPU level. `run` and everything it calls in
/// the hot path must be `#[inline(always)]` (closures are inlined).
pub trait Kernel: 'static {
    /// # Safety
    /// As for [`LoopFn`].
    unsafe fn run(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()>;
}

unsafe fn base<K: Kernel>(c: &LoopCtx, a: &[*mut u8], d: &[usize], s: &[isize]) -> Result<()> {
    unsafe { K::run(c, a, d, s) }
}

/// Defines the wrapper of a level and its detection from one feature list, so
/// that no feature can be enabled without having been detected.
macro_rules! level {
    ($run:ident, $have:ident: $($f:tt),*) => {
        #[cfg(all(target_arch = "x86_64", all_cpu_levels))]
        $(#[target_feature(enable = $f)])*
        unsafe fn $run<K: Kernel>(
            c: &LoopCtx, a: &[*mut u8], d: &[usize], s: &[isize],
        ) -> Result<()> {
            unsafe { K::run(c, a, d, s) }
        }
        #[cfg(target_arch = "x86_64")]
        fn $have() -> bool {
            true $(&& is_x86_feature_detected!($f))*
        }
    };
}
level!(v2, has_v2: "sse3", "ssse3", "sse4.1", "sse4.2", "popcnt");
level!(v3, has_v3: "avx2", "fma", "bmi1", "bmi2", "f16c", "popcnt", "lzcnt", "movbe");
level!(v4, has_v4: "avx512f", "avx512dq", "avx512bw", "avx512vl", "avx512cd",
       "avx2", "fma", "bmi1", "bmi2", "f16c", "popcnt", "lzcnt", "movbe");

/// Best level this machine supports.
pub fn detected() -> CpuLevel {
    #[cfg(target_arch = "x86_64")]
    if has_v4() {
        return CpuLevel::V4;
    } else if has_v3() {
        return CpuLevel::V3;
    } else if has_v2() {
        return CpuLevel::V2;
    }
    CpuLevel::Base
}

/// Level in use: the detected one, capped by `RUSTYNUMPY_CPU=base|v2|v3|v4`.
pub fn cpu_level() -> CpuLevel {
    static LEVEL: OnceLock<CpuLevel> = OnceLock::new();
    *LEVEL.get_or_init(|| {
        let cap = match std::env::var("RUSTYNUMPY_CPU").as_deref() {
            Ok("base") => CpuLevel::Base,
            Ok("v2") => CpuLevel::V2,
            Ok("v3") => CpuLevel::V3,
            _ => CpuLevel::V4,
        };
        detected().min(cap)
    })
}

/// The compiled version of `K` for `level`, or the best one below it that the
/// machine supports. Debug builds contain only the base level (see `build.rs`).
pub fn select_at<K: Kernel>(level: CpuLevel) -> LoopFn {
    #[cfg(all(target_arch = "x86_64", all_cpu_levels))]
    match level.min(detected()) {
        CpuLevel::V4 => return v4::<K>,
        CpuLevel::V3 => return v3::<K>,
        CpuLevel::V2 => return v2::<K>,
        CpuLevel::Base => {}
    }
    let _ = level;
    base::<K>
}
/// The compiled version of `K` for this process.
pub fn select<K: Kernel>() -> LoopFn {
    select_at::<K>(cpu_level())
}

/// The value of a closure that captures nothing.
#[inline(always)]
pub(crate) fn conjure<F: Copy>() -> F {
    const { assert!(size_of::<F>() == 0, "loop closures cannot capture") };
    // SAFETY: `F` is zero-sized and `Copy`, and the caller owned a value of it.
    unsafe { std::mem::transmute_copy(&()) }
}

pub struct Unary<A, O, F>(PhantomData<(A, O, F)>);
impl<A: Element, O: Element, F: Fn(A) -> O + Copy + 'static> Kernel for Unary<A, O, F> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        let (za, zo) = (size_of::<A>(), size_of::<O>());
        let f = conjure::<F>();
        unsafe {
            if sa == za as isize && so == zo as isize {
                for i in 0..n {
                    O::write(o.add(i * zo), f(A::read(a.add(i * za))));
                }
            } else {
                for i in 0..n as isize {
                    O::write(o.wrapping_offset(i * so), f(A::read(a.wrapping_offset(i * sa))));
                }
            }
        }
        Ok(())
    }
}

pub struct Binary<A, B, O, F>(PhantomData<(A, B, O, F)>);
impl<A: Element, B: Element, O: Element, F: Fn(A, B) -> O + Copy + 'static> Kernel
    for Binary<A, B, O, F>
{
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        let (sa, sb, so) = (steps[0], steps[1], steps[2]);
        let (za, zb, zo) = (size_of::<A>(), size_of::<B>(), size_of::<O>());
        let (ca, cb, co) = (sa == za as isize, sb == zb as isize, so == zo as isize);
        let f = conjure::<F>();
        unsafe {
            if ca && cb && co {
                for i in 0..n {
                    O::write(o.add(i * zo), f(A::read(a.add(i * za)), B::read(b.add(i * zb))));
                }
            } else if ca && sb == 0 && co && n > 0 {
                let y = B::read(b);
                for i in 0..n {
                    O::write(o.add(i * zo), f(A::read(a.add(i * za)), y));
                }
            } else if sa == 0 && cb && co && n > 0 {
                let x = A::read(a);
                for i in 0..n {
                    O::write(o.add(i * zo), f(x, B::read(b.add(i * zb))));
                }
            } else {
                for i in 0..n as isize {
                    let x = A::read(a.wrapping_offset(i * sa));
                    let y = B::read(b.wrapping_offset(i * sb));
                    O::write(o.wrapping_offset(i * so), f(x, y));
                }
            }
        }
        Ok(())
    }
}

/// [`Binary`] whose reduction runs strictly in order, with the result so far in a register.
pub struct Ordered<T, F>(PhantomData<(T, F)>);
impl<T: Element, F: Fn(T, T) -> T + Copy + 'static> Kernel for Ordered<T, F> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        if !is_reduction(args, steps) {
            return unsafe { Binary::<T, T, T, F>::run(c, args, dims, steps) };
        }
        let f = conjure::<F>();
        unsafe {
            let mut acc = T::read(args[0]);
            for i in 0..dims[0] as isize {
                acc = f(acc, T::read(args[1].wrapping_offset(i * steps[1])));
            }
            T::write(args[2], acc);
        }
        Ok(())
    }
}

/// [`Binary`] of a closure whose type has no name.
///
/// # Safety
/// As for [`LoopFn`].
#[inline(always)]
pub(crate) unsafe fn run_binary<T: Element, O: Element, F: Fn(T, T) -> O + Copy + 'static>(
    _: F,
    c: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    unsafe { Binary::<T, T, O, F>::run(c, args, dims, steps) }
}

/// Is a binary loop called with `[out, in, out]` by a reduction?
#[inline(always)]
pub(crate) fn is_reduction(args: &[*mut u8], steps: &[isize]) -> bool {
    args[0] == args[2] && steps[0] == 0 && steps[2] == 0
}

/// [`Binary`] whose reduction may be evaluated in any order.
pub struct Reorderable<T, F>(PhantomData<(T, F)>);
impl<T: Element, F: Fn(T, T) -> T + Copy + 'static> Kernel for Reorderable<T, F> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        if !is_reduction(args, steps) {
            return unsafe { Binary::<T, T, T, F>::run(c, args, dims, steps) };
        }
        let (p, s, n, f) = (args[1], steps[1], dims[0], conjure::<F>());
        unsafe {
            let acc = T::read(args[0]);
            // 256 bytes of accumulators keep two to four registers busy per level.
            let r = match size_of::<T>() {
                1 => fold::<T, 256>(acc, p, s, n, f),
                2 => fold::<T, 128>(acc, p, s, n, f),
                4 => fold::<T, 64>(acc, p, s, n, f),
                _ => fold::<T, 32>(acc, p, s, n, f),
            };
            T::write(args[2], r);
        }
        Ok(())
    }
}

/// Fold `n` elements with `L` independent accumulators if they are contiguous.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
pub unsafe fn fold<T: Element, const L: usize>(
    mut acc: T,
    p: *const u8,
    s: isize,
    n: usize,
    f: impl Fn(T, T) -> T,
) -> T {
    let z = size_of::<T>();
    let mut i = 0;
    unsafe {
        if s == z as isize && n >= L {
            if n * z >= 8192 {
                // Reads across cache lines take twice as long. A reduction usually starts at
                // the second element.
                while i < 64 / z && !(p as usize + i * z).is_multiple_of(64) {
                    acc = f(acc, T::read(p.add(i * z)));
                    i += 1;
                }
            }
            let mut lanes = [acc; L];
            for (k, r) in lanes.iter_mut().enumerate() {
                *r = T::read(p.add((i + k) * z));
            }
            i += L;
            while i + L <= n {
                for (k, r) in lanes.iter_mut().enumerate() {
                    *r = f(*r, T::read(p.add((i + k) * z)));
                }
                i += L;
            }
            // Combine by halves: log2(L) dependent steps instead of L.
            let mut w = L;
            while w > 1 {
                w /= 2;
                let (lo, hi) = lanes.split_at_mut(w);
                for (r, x) in lo.iter_mut().zip(hi) {
                    *r = f(*r, *x);
                }
            }
            acc = f(acc, lanes[0]);
        }
        while i < n {
            acc = f(acc, T::read(p.wrapping_offset(i as isize * s)));
            i += 1;
        }
    }
    acc
}

/// `unary(|x: f64| x.floor())`
pub fn unary<A: Element, O: Element, F: Fn(A) -> O + Copy + 'static>(_: F) -> LoopFn {
    select::<Unary<A, O, F>>()
}
/// `binary(|a: f64, b: f64| a < b)`
pub fn binary<A: Element, B: Element, O: Element, F: Fn(A, B) -> O + Copy + 'static>(
    _: F,
) -> LoopFn {
    select::<Binary<A, B, O, F>>()
}
/// `ordered(|a: f64, b: f64| a / b)`: like [`binary`], and faster in reductions.
pub fn ordered<T: Element, F: Fn(T, T) -> T + Copy + 'static>(_: F) -> LoopFn {
    select::<Ordered<T, F>>()
}
/// `reorderable(|a: i64, b: i64| a.max(b))`: only for operations whose result
/// does not depend on grouping (min, max, and, or, xor, integer add, multiply).
pub fn reorderable<T: Element, F: Fn(T, T) -> T + Copy + 'static>(_: F) -> LoopFn {
    select::<Reorderable<T, F>>()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ufunc::test_ctx;

    const LEVELS: [CpuLevel; 4] = [CpuLevel::Base, CpuLevel::V2, CpuLevel::V3, CpuLevel::V4];
    const VALS: [f64; 9] =
        [0.5, -1.5, 2.5, f64::NAN, f64::INFINITY, -0.0, 0.0, -1e300, 4503599627370497.5];

    /// Every level, length, stride and operand kind against a scalar loop.
    fn check<O: Element, F>(f: F, bits: impl Fn(O) -> u64)
    where
        F: Fn(f64, f64) -> O + Copy + 'static,
    {
        let ctx = test_ctx();
        let z = size_of::<O>() as isize;
        for level in LEVELS {
            let run = select_at::<Binary<f64, f64, O, F>>(level);
            for n in [0usize, 1, 2, 3, 7, 8, 15, 16, 17, 33, 100] {
                for (sa, sb, so) in [(8, 8, z), (0, 8, z), (8, 0, z), (16, 8, z), (-8, 24, 3 * z)] {
                    let a: Vec<f64> = (0..3 * n + 1).map(|i| VALS[i % 9]).collect();
                    let b: Vec<f64> = (0..3 * n + 1).map(|i| VALS[(i / 9 + i) % 9]).collect();
                    let mut o = vec![0u8; (3 * n + 1) * z as usize];
                    let pa = a.as_ptr().wrapping_add(if sa < 0 { n } else { 0 }) as *mut u8;
                    let args = [pa, b.as_ptr() as *mut u8, o.as_mut_ptr()];
                    unsafe { run(&ctx, &args, &[n], &[sa, sb, so]) }.unwrap();
                    for i in 0..n as isize {
                        let (x, y, r) = unsafe {
                            (
                                f64::read(pa.wrapping_offset(i * sa)),
                                f64::read(args[1].wrapping_offset(i * sb)),
                                O::read(args[2].wrapping_offset(i * so)),
                            )
                        };
                        assert_eq!(bits(r), bits(f(x, y)), "{level:?} n={n} i={i} {x} {y}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_level_gives_the_scalar_result() {
        let canon = |x: f64| if x.is_nan() { 1 } else { x.to_bits() };
        check(|a, b| a < b, |r: bool| r as u64);
        check(|a, b| a + b, canon);
        check(|a, b| a * b + a, canon); // must not fuse
        check(|a, _| f64::floor(a), canon);
        check(|a, _| f64::round_ties_even(a), canon);
        check(|a, b| if a >= b || a.is_nan() { a } else { b }, canon);
    }

    #[test]
    fn reductions_match_at_every_level() {
        fn go<T: Element + PartialEq + std::fmt::Debug, F: Fn(T, T) -> T + Copy + 'static>(
            v: &[T],
            f: F,
        ) {
            let ctx = test_ctx();
            for level in LEVELS {
                let run = select_at::<Reorderable<T, F>>(level);
                for n in [0, 1, 2, 31, 32, 33, 63, 64, 65, 255, 256, 257, 600] {
                    for s in [1usize, 2] {
                        let mut acc = v[0];
                        let want = (0..n).fold(acc, |r, i| f(r, v[i * s]));
                        let p = &mut acc as *mut T as *mut u8;
                        let args = [p, v.as_ptr() as *mut u8, p];
                        let steps = [0, (s * size_of::<T>()) as isize, 0];
                        unsafe { run(&ctx, &args, &[n], &steps) }.unwrap();
                        assert_eq!(acc, want, "{level:?} n={n} s={s}");
                    }
                }
            }
        }
        let i: Vec<i64> = (0..1200).map(|i| (i * 7919) % 1009 - 500).collect();
        go(&i, |a, b| a.max(b));
        go(&i, |a: i64, b| a.wrapping_add(b));
        go(&i.iter().map(|&x| x as u8).collect::<Vec<_>>(), |a, b| a.min(b));
        let mut d: Vec<f64> = i.iter().map(|&x| x as f64).collect();
        go(&d, |a, b| if a >= b || a.is_nan() { a } else { b });
        d[777] = f64::NAN;
        d.truncate(1200);
        let run = reorderable(|a: f64, b: f64| if a >= b || a.is_nan() { a } else { b });
        let ctx = test_ctx();
        let mut acc = d[0];
        let p = &mut acc as *mut f64 as *mut u8;
        unsafe { run(&ctx, &[p, d.as_ptr() as *mut u8, p], &[1200], &[0, 8, 0]) }.unwrap();
        assert!(acc.is_nan());
    }
}
