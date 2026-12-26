//! Fast in-place sorts whose result does not depend on the algorithm.
//!
//! NumPy uses vector instructions for these (x86-simd-sort, Highway) where the CPU
//! has them. Here numbers are mapped to signed integers of the same order, which
//! are sorted
//! * with AVX-512 if the CPU has it,
//! * else 32-bit ones with a radix sort if there are many,
//! * else with the standard library's branchless quicksort.
//!
//! Equal integers are identical, but equal floating point numbers need not be. If
//! both zeros occur, their order shows which algorithm was used, so NumPy's own
//! one has to do it. NaNs come out in their original order.
//!
//! Times in ms for random numbers, best of several runs on a Xeon with AVX-512;
//! measured with the test `speed` of `tests/k_sort` and the profile `release`, and
//! with NumPy 2.5.3 with and without its use of vector instructions:
//!
//! | numbers | type | AVX-512 | without | introsort | NumPy  | NumPy without |
//! |--------:|------|--------:|--------:|----------:|-------:|--------------:|
//! | 1000    | f64  | 0.0065  | 0.0067  | 0.0086    | 0.0026 | 0.0066        |
//! | 1000    | i32  | 0.0030  | 0.0038  | 0.0065    | 0.0014 | 0.0066        |
//! | 10^6    | f64  | 10.7    | 16.0    | 57.8      | 5.5    | 65.5          |
//! | 10^6    | f32  | 7.0     | 7.1     | 59.2      | 3.4    | 66.2          |
//! | 10^6    | i64  | 9.4     | 14.7    | 36.0      | 6.0    | 58.7          |
//! | 10^6    | i32  | 6.1     | 5.4     | 34.9      | 3.0    | 59.4          |
//! | 10^6    | i16  |         | 2.4     | 31.7      | 2.6    | 52.4          |
//! | 10^6    | u8   |         | 1.2     | 19.3      | 31.4   | 31.4          |
//!
//! A radix sort of 64-bit integers takes 12 to 14 ms, no better than the standard
//! library, and as much memory again.
//!
//! There is nothing like this for sorting indices or for partitions, as their
//! results show the algorithm. Those only avoid branches; see `quick::swap_blocks`.

use crate::f16;

use super::key::SortKey;
use super::radix::{RadixKey, radixsort};

/// Ranges of up to this many numbers are left to insertion sort, unless there are
/// vector instructions.
const SHORT: usize = 16;

/// How many numbers are better sorted by insertion.
#[inline]
fn insertion_limit(vectors: bool) -> usize {
    #[cfg(target_arch = "x86_64")]
    if vectors && super::avx512::available() {
        return 4;
    }
    let _ = vectors;
    SHORT
}

/// A signed integer type with a fast sort.
pub(super) trait Lane: Copy + Ord + std::ops::Not<Output = Self> + 'static {
    /// `vectors` allows AVX-512.
    fn sort_lanes(v: &mut [Self], vectors: bool);
}

macro_rules! lanes {
    ($($t:ty: $module:ident, radix from $radix_from:expr);*) => {$(
        impl Lane for $t {
            fn sort_lanes(v: &mut [Self], vectors: bool) {
                #[cfg(target_arch = "x86_64")]
                if vectors && super::avx512::available() {
                    // SAFETY: the instructions are available.
                    return unsafe { super::avx512::$module::sort(v) };
                }
                let _ = vectors;
                if v.len() < $radix_from || radixsort(v, false).is_err() {
                    v.sort_unstable();
                }
            }
        }
    )*};
}
lanes!(i32: int32, radix from 512; i64: int64, radix from usize::MAX);

impl Lane for i16 {
    fn sort_lanes(v: &mut [Self], _vectors: bool) {
        if v.len() < 128 || radixsort(v, false).is_err() {
            v.sort_unstable();
        }
    }
}

/// A number with a one-to-one map to a [`Lane`] that keeps the order.
///
/// # Safety
/// Both types must have the same size and alignment and accept all bit patterns.
unsafe trait Mapped: SortKey {
    type Lane: Lane;
    fn to_lane(self) -> Self::Lane;
    fn from_lane(lane: Self::Lane) -> Self;
}

macro_rules! mapped_integers {
    ($($t:ty => $lane:ty, $flip:expr);*) => {$(
        // SAFETY: integers of the same size.
        unsafe impl Mapped for $t {
            type Lane = $lane;
            #[inline(always)]
            fn to_lane(self) -> $lane {
                (self ^ $flip) as $lane
            }
            #[inline(always)]
            fn from_lane(lane: $lane) -> $t {
                lane as $t ^ $flip
            }
        }
    )*};
}
mapped_integers!(i32 => i32, 0; u32 => i32, 1 << 31; i64 => i64, 0; u64 => i64, 1 << 63);

macro_rules! mapped_floats {
    ($($t:ty => $lane:ty, $unsigned:ty);*) => {$(
        // SAFETY: a floating point number and an integer of the same size.
        unsafe impl Mapped for $t {
            type Lane = $lane;
            /// Sign and magnitude to two's complement: flip the other bits of
            /// negative numbers.
            #[inline(always)]
            fn to_lane(self) -> $lane {
                let bits = self.to_bits() as $lane;
                bits ^ ((bits >> (<$lane>::BITS - 1)) as $unsigned >> 1) as $lane
            }
            #[inline(always)]
            fn from_lane(lane: $lane) -> $t {
                let bits = lane ^ ((lane >> (<$lane>::BITS - 1)) as $unsigned >> 1) as $lane;
                <$t>::from_bits(bits as $unsigned)
            }
        }
        impl Float for $t {
            #[inline(always)]
            fn is_missing(self) -> bool {
                self.is_nan()
            }
            #[inline(always)]
            fn zero_class(self) -> u8 {
                let bits = self.to_bits();
                (bits == 0) as u8 | (((bits << 1 == 0) & (bits != 0)) as u8) << 1
            }
        }
    )*};
}
mapped_floats!(f16 => i16, u16; f32 => i32, u32; f64 => i64, u64);

trait Float: Mapped {
    fn is_missing(self) -> bool;
    /// 1 for 0.0, 2 for -0.0 and 0 for everything else.
    fn zero_class(self) -> u8;
}

/// Sort 32-bit and 64-bit integers.
#[allow(private_bounds)]
pub(super) fn integers<T: Mapped>(v: &mut [T], descending: bool, vectors: bool) -> bool {
    if v.len() <= insertion_limit(vectors) {
        return false;
    }
    if v.len() > SHORT && nearly_sorted(v, descending) {
        return super::timsort(v, descending).is_ok();
    }
    sort_mapped(v, descending, vectors, T::to_lane, T::from_lane);
    true
}

/// Sort 8-bit and 16-bit integers.
pub(super) fn small_integers<T: RadixKey>(v: &mut [T], descending: bool, _vectors: bool) -> bool {
    v.len() >= 64 && radixsort(v, descending).is_ok()
}

/// Sort dates: `i64::MIN` is NaT and goes to the end.
pub(super) fn times(v: &mut [i64], descending: bool, vectors: bool) -> bool {
    if v.len() <= insertion_limit(vectors) {
        return false;
    }
    // In descending order NaT is the last one anyway.
    let shift = !descending as i64;
    sort_mapped(
        v,
        descending,
        vectors,
        |x: i64| x.wrapping_sub(shift),
        |lane: i64| lane.wrapping_add(shift),
    );
    true
}

/// Sort floating point numbers.
#[allow(private_bounds)]
pub(super) fn floats<T: Float>(v: &mut [T], descending: bool, vectors: bool) -> bool {
    if v.len() <= insertion_limit(vectors) {
        return false;
    }
    let (mut zeros, mut missing) = (0, 0);
    for x in v.iter() {
        zeros |= x.zero_class();
        missing += x.is_missing() as usize;
    }
    if zeros == 3 || (missing > 0 && v.len() <= SHORT) {
        return false;
    }
    if v.len() > SHORT && nearly_sorted(v, descending) {
        return super::timsort(v, descending).is_ok();
    }
    let mut numbers = v.len();
    if missing > 0 {
        let mut nans = Vec::new();
        if nans.try_reserve_exact(missing).is_err() {
            return false;
        }
        numbers = 0;
        for i in 0..v.len() {
            let x = v[i];
            if x.is_missing() {
                nans.push(x);
            } else {
                v[numbers] = x;
                numbers += 1;
            }
        }
        v[numbers..].copy_from_slice(&nans);
    }
    sort_mapped(&mut v[..numbers], descending, vectors, T::to_lane, T::from_lane);
    true
}

/// Whether there are only a few ascending and descending runs. Timsort makes use
/// of them, the sorts of this module do not. Random data is recognised at once.
fn nearly_sorted<T: SortKey>(v: &[T], descending: bool) -> bool {
    let mut turns = 0;
    let mut down = false;
    v.windows(2).all(|w| {
        let next = if descending { T::gt(w[1], w[0]) } else { T::lt(w[1], w[0]) };
        turns += (next != down) as usize;
        down = next;
        turns < 8
    })
}

/// Map, sort and map back in place.
#[inline(always)]
fn sort_mapped<T: Copy, L: Lane>(
    v: &mut [T],
    descending: bool,
    vectors: bool,
    to: impl Fn(T) -> L,
    from: impl Fn(L) -> T,
) {
    const {
        assert!(size_of::<T>() == size_of::<L>() && align_of::<T>() == align_of::<L>());
    }
    let (base, n) = (v.as_mut_ptr(), v.len());
    // SAFETY: size and alignment match and all types in question accept any bits.
    unsafe {
        for i in 0..n {
            let lane = to(*base.add(i));
            base.add(i).cast::<L>().write(if descending { !lane } else { lane });
        }
        L::sort_lanes(std::slice::from_raw_parts_mut(base.cast(), n), vectors);
        for i in 0..n {
            let lane = *base.add(i).cast::<L>();
            base.add(i).write(from(if descending { !lane } else { lane }));
        }
    }
}
