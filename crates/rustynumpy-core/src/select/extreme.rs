//! Finding the index of the largest or smallest of contiguous numbers.
//!
//! Gives the results of `multiarray/argfunc.dispatch.c.src` and the `@TYPE@_argmax`
//! and `@TYPE@_argmin` functions of `multiarray/arraytypes.c.src`. NumPy keeps track
//! of the index of the best element in every vector lane. The code here first looks
//! for the best value only, block by block, and then for its position in the block it
//! came from. That is simpler, works for all sizes of numbers in the same way and lets
//! the compiler choose the instructions.

use crate::dtype::{DType, TypeNum};
use crate::match_numeric;
use crate::math::{c64, c128, f16};
use crate::sort_kernels::Datetime64;
#[cfg(target_arch = "x86_64")]
use crate::sort_kernels::cpu::{self, SimdLevel};

/// Returns the index of the first extreme element. Takes at least one element.
pub(super) type FindFn = unsafe fn(*const u8, usize) -> usize;

/// Arrays with fewer bytes are not worth looking at twice.
const SHORT: usize = 256;

/// The size in bytes of the blocks whose extremes are compared with the best one so far.
const BLOCK: usize = 4096;

/// Something to find extremes of.
trait Search: Copy {
    /// Returns the index of the first extreme element of a non-empty slice.
    fn find<const MAX: bool>(values: &[Self]) -> usize;
}

/// Numbers that can be compared as integers of the same size.
trait Number: Copy {
    type Key: Copy + Ord;
    /// The keys of NaN and NaT, the first of which counts as largest and as smallest, are
    /// not between these.
    const LOWEST: Self::Key;
    const HIGHEST: Self::Key;
    fn key(self) -> Self::Key;
    /// The other key that is equal to this one, if there is one.
    #[inline(always)]
    fn alias(key: Self::Key) -> Self::Key {
        key
    }
}

macro_rules! integers {
    ($($t:ty),*) => {$(
        impl Number for $t {
            type Key = $t;
            const LOWEST: $t = <$t>::MIN;
            const HIGHEST: $t = <$t>::MAX;
            #[inline(always)]
            fn key(self) -> $t {
                self
            }
        }
    )*};
}

integers!(i8, u8, i16, u16, i32, u32, i64, u64);

/// The key of a float has the order of the IEEE predicate totalOrder, in which -0.0 is
/// directly below 0.0.
macro_rules! floats {
    ($($t:ty: $key:ty),*) => {$(
        impl Number for $t {
            type Key = $key;
            const LOWEST: $key = !(<$t>::INFINITY.to_bits() as $key) | <$key>::MIN;
            const HIGHEST: $key = <$t>::INFINITY.to_bits() as $key;
            #[inline(always)]
            fn key(self) -> $key {
                let bits = self.to_bits() as $key;
                bits ^ ((bits >> (<$key>::BITS - 1)) & <$key>::MAX)
            }
            #[inline(always)]
            fn alias(key: $key) -> $key {
                if key == 0 || key == -1 { !key } else { key }
            }
        }
    )*};
}

floats!(f16: i16, f32: i32, f64: i64);

impl Number for Datetime64 {
    type Key = i64;
    const LOWEST: i64 = i64::MIN + 1;
    const HIGHEST: i64 = i64::MAX;
    #[inline(always)]
    fn key(self) -> i64 {
        self.0
    }
}

/// The index of the first value for which `f` is true.
#[inline(always)]
fn position<T: Copy>(values: &[T], f: impl Fn(T) -> bool) -> Option<usize> {
    // The inner loops always run to the end, so that they can be vectorised.
    let (chunks, rest) = values.as_chunks::<32>();
    for (i, chunk) in chunks.iter().enumerate() {
        if chunk.iter().fold(false, |any, &x| any | f(x)) {
            let bits = chunk
                .iter()
                .enumerate()
                .fold(0, |bits, (j, &x)| bits | u32::from(f(x)) << j);
            return Some(i * 32 + bits.trailing_zeros() as usize);
        }
    }
    let first = rest.iter().position(|&x| f(x))?;
    Some(chunks.len() * 32 + first)
}

#[inline(always)]
fn better<T: PartialOrd, const MAX: bool>(a: T, b: T) -> bool {
    if MAX { a > b } else { a < b }
}

#[inline(always)]
fn find<T: Number, const MAX: bool>(values: &[T]) -> usize {
    let unordered = |key: T::Key| (key < T::LOWEST) | (key > T::HIGHEST);
    let better = |a: T::Key, b: T::Key| better::<_, MAX>(a, b) && a != T::alias(b);
    let mut best = values[0].key();
    if size_of_val(values) < SHORT {
        let mut index = 0;
        for (i, x) in values.iter().enumerate() {
            let key = x.key();
            if unordered(key) {
                return i;
            }
            if better(key, best) {
                best = key;
                index = i;
            }
        }
        return index;
    }

    let size = BLOCK / size_of::<T>();
    let mut best_block = 0;
    for (i, block) in values.chunks(size).enumerate() {
        // The compiler leaves out the extreme that is not used.
        let (low, high) = block.iter().fold((best, best), |(low, high), x| {
            (low.min(x.key()), high.max(x.key()))
        });
        if unordered(low) || unordered(high) {
            let first = position(block, |x| unordered(x.key()));
            return i * size + first.unwrap_or(0);
        }
        let extreme = if MAX { high } else { low };
        if better(extreme, best) {
            best = extreme;
            best_block = i * size;
        }
    }
    let end = values.len().min(best_block + size);
    let alias = T::alias(best);
    let first = position(&values[best_block..end], |x| {
        (x.key() == best) | (x.key() == alias)
    });
    best_block + first.unwrap_or(0)
}

impl<T: Number> Search for T {
    #[inline(always)]
    fn find<const MAX: bool>(values: &[T]) -> usize {
        find::<T, MAX>(values)
    }
}

/// An element of type bool. Any byte but zero is true.
#[derive(Clone, Copy)]
#[repr(transparent)]
struct Bool(u8);

impl Search for Bool {
    /// The first true or false element, or else the first of all (`BOOL_argmax`,
    /// `BOOL_argmin`).
    #[inline(always)]
    fn find<const MAX: bool>(values: &[Bool]) -> usize {
        position(values, |x| (x.0 != 0) == MAX).unwrap_or(0)
    }
}

macro_rules! complex {
    ($($t:ty),*) => {$(
        impl Search for $t {
            /// The order is lexicographic. The first number with a NaN in it is both
            /// largest and smallest.
            #[inline(always)]
            fn find<const MAX: bool>(values: &[$t]) -> usize {
                let unordered = |x: $t| x.re.is_nan() | x.im.is_nan();
                let mut best = values[0];
                let mut index = 0;
                for (i, &x) in values.iter().enumerate() {
                    if unordered(x) {
                        return i;
                    }
                    if better::<_, MAX>(x.re, best.re)
                        || x.re == best.re && better::<_, MAX>(x.im, best.im)
                    {
                        best = x;
                        index = i;
                    }
                }
                index
            }
        }
    )*};
}

complex!(c64, c128);
rnp_math::extended_only! {
    use rnp_math::{LongDouble as L,Float};
    complex!(rnp_math::CLongDouble);

    impl Search for L {
        fn find<const MAX:bool>(values:&[Self])->usize {
            let mut best=0;
            for (i,&value) in values.iter().enumerate(){
                if value.is_nan(){ return i }
                if better::<_,MAX>(value,values[best]) {best=i;}
            }
            best
        }
    }
}

/// # Safety
/// There must be `n > 0` contiguous and aligned elements of type `T`.
unsafe fn baseline<T: Search, const MAX: bool>(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    T::find::<MAX>(unsafe { std::slice::from_raw_parts(data.cast::<T>(), n) })
}

/// # Safety
/// As for [`baseline`], and the CPU must have the instructions.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,bmi1,lzcnt,popcnt")]
unsafe fn avx2<T: Search, const MAX: bool>(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    T::find::<MAX>(unsafe { std::slice::from_raw_parts(data.cast::<T>(), n) })
}

/// # Safety
/// As for [`avx2`].
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl,bmi1,lzcnt,popcnt")]
unsafe fn avx512<T: Search, const MAX: bool>(data: *const u8, n: usize) -> usize {
    // SAFETY: guaranteed by the caller.
    T::find::<MAX>(unsafe { std::slice::from_raw_parts(data.cast::<T>(), n) })
}

/// Picks the function for the instruction sets that this machine has.
fn compiled<T: Search, const MAX: bool>() -> FindFn {
    #[cfg(target_arch = "x86_64")]
    match cpu::level() {
        SimdLevel::Scalar => {}
        SimdLevel::Avx2 => return avx2::<T, MAX>,
        _ => return avx512::<T, MAX>,
    }
    baseline::<T, MAX>
}

/// The function that finds the first largest or smallest number of a dtype, or `None`
/// if its elements are not numbers. They must be contiguous, aligned and in native
/// byte order.
pub(super) fn find_fn<const MAX: bool>(dtype: &DType) -> Option<FindFn> {
    Some(match dtype.num() {
        TypeNum::Bool => compiled::<Bool, MAX>(),
        TypeNum::Datetime | TypeNum::Timedelta => compiled::<Datetime64, MAX>(),
        num => match_numeric!(num, T => compiled::<T, MAX>(), _ => return None),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The versions that this machine can run.
    fn versions<T: Search, const MAX: bool>() -> Vec<FindFn> {
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut versions: Vec<FindFn> = vec![baseline::<T, MAX>];
        #[cfg(target_arch = "x86_64")]
        {
            let level = cpu::detected_level();
            if level >= SimdLevel::Avx2 {
                versions.push(avx2::<T, MAX>);
            }
            if level >= SimdLevel::Avx512 {
                versions.push(avx512::<T, MAX>);
            }
        }
        versions
    }

    fn check<T: Search, const MAX: bool>(values: &[T], expected: usize) {
        let (data, n) = (values.as_ptr().cast::<u8>(), values.len());
        for (i, find) in versions::<T, MAX>().into_iter().enumerate() {
            // SAFETY: the slice is aligned and not empty.
            let found = unsafe { find(data, n) };
            assert_eq!(found, expected, "{n} elements, version {i}");
        }
    }

    /// Moves the largest and the smallest value, and one that wins against both, over
    /// arrays with many sizes.
    fn check_positions<T: Search>(low: T, middle: T, high: T, special: Option<T>) {
        for n in (1..200).chain([1000, 1024, 1025, 5000]) {
            for at in (0..n).step_by(1 + n / 23) {
                let mut values = vec![middle; n];
                values[at] = high;
                values[n - 1 - (n - 1 - at) / 2] = high;
                check::<T, true>(&values, at);
                values[at] = low;
                values[n - 1 - (n - 1 - at) / 2] = low;
                check::<T, false>(&values, at);
                if let Some(special) = special {
                    values[0] = high;
                    values[at] = special;
                    values[n - 1] = special;
                    check::<T, true>(&values, at);
                    check::<T, false>(&values, at);
                }
            }
        }
    }

    #[test]
    fn finds_the_first_extreme() {
        check_positions::<i8>(-128, 3, 127, None);
        check_positions::<u8>(0, 200, 255, None);
        check_positions::<i16>(-300, -299, 0, None);
        check_positions::<u16>(1, 2, 65535, None);
        check_positions::<i32>(i32::MIN, 0, i32::MAX, None);
        check_positions::<u32>(0, 1, u32::MAX, None);
        check_positions::<i64>(i64::MIN, 0, i64::MAX, None);
        check_positions::<u64>(1 << 62, 1 << 63, u64::MAX, None);
        let half = f16::from_f64;
        check_positions(half(-2.0), half(-1.0), half(1e-7), Some(f16::NAN));
        check_positions(
            half(f64::NEG_INFINITY),
            half(0.0),
            half(65504.0),
            Some(f16::NAN),
        );
        check_positions::<f32>(-1.0, 0.0, 1e-45, Some(f32::NAN));
        check_positions::<f64>(f64::NEG_INFINITY, 0.0, f64::INFINITY, Some(-f64::NAN));
        let c = |re, im| c64 { re, im };
        check_positions(
            c(0.0, -1.0),
            c(0.0, 0.0),
            c(0.0, 1.0),
            Some(c(-5.0, f32::NAN)),
        );
        let c = |re, im| c128 { re, im };
        check_positions(
            c(-1.0, 9.0),
            c(0.0, 0.0),
            c(1.0, -9.0),
            Some(c(f64::NAN, 0.0)),
        );
    }

    #[test]
    fn zeros_of_both_signs_are_equal() {
        for n in [3, 70, 3000] {
            for first in (0..n - 1).step_by(1 + n / 23) {
                for (second, zero) in [(first + 1, 0.0), (n - 1, 0.0), (n - 1, -0.0)] {
                    let mut values = vec![-1.0f64; n];
                    values[first] = zero;
                    values[second] = -zero;
                    check::<f64, true>(&values, first);
                    let halves: Vec<f16> = values.iter().map(|&x| f16::from_f64(x)).collect();
                    check::<f16, true>(&halves, first);
                    let negated: Vec<f64> = values.iter().map(|x| -x).collect();
                    check::<f64, false>(&negated, first);
                }
            }
        }
    }

    #[test]
    fn bools_are_bytes() {
        let bools = |values: Vec<u8>| values.into_iter().map(Bool).collect::<Vec<_>>();
        for n in [1, 5, 63, 64, 65, 300] {
            for at in 0..n {
                let mut values = vec![0u8; n];
                values[at] = 2;
                values[n - 1] = 1;
                check::<_, true>(&bools(values), at);
                let mut values = vec![3u8; n];
                values[at] = 0;
                values[n - 1] = 0;
                check::<_, false>(&bools(values), at);
            }
            check::<_, true>(&bools(vec![0; n]), 0);
            check::<_, false>(&bools(vec![7; n]), 0);
        }
    }
}
