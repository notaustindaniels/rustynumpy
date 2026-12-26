//! Pairwise summation, for `np.add.reduce` and everything built on it.
//!
//! Ported from `umath/loops_utils.h.src`. Adding up numbers from left to right gives a
//! rounding error that grows with their count `n`, whereas this grows with `log(n)`:
//!
//! - more than 128 numbers are split into two halves,
//! - up to 128 numbers are added to eight running sums in turn, and those in pairs,
//! - fewer than 8 are added from left to right.
//!
//! The sum of an array depends on this order, so it is part of NumPy's behaviour.
//!
//! NumPy only sums pairwise when the reduction runs over the inner loop. The loop then
//! computes `out = out + sum`, which starts with the identity of the reduction or its
//! `initial` argument. Other reductions work from left to right.

use crate::libm::CMath;
use crate::{Complex, Float, c64, c128, f16};
use core::convert::identity;
use core::ops::Add;

mod sealed {
    pub trait Sealed {}
}

/// Types that NumPy sums pairwise: `f16`, `f32`, `f64`, `c64` and `c128`.
pub trait PairwiseSum: Copy + sealed::Sealed {
    /// The type of the sum, which is `f32` for `f16` and `Self` otherwise.
    type Sum: Copy + Add<Output = Self::Sum>;
    /// The number of running sums. The real and the imaginary part count separately, so
    /// complex numbers have half as many.
    #[doc(hidden)]
    const SUMS: usize;
    /// The sum of nothing. It is negative so that a sum of `-0.0` is `-0.0`.
    #[doc(hidden)]
    const EMPTY: Self::Sum;
    #[doc(hidden)]
    fn widen(self) -> Self::Sum;
    /// Hides from the compiler where a number comes from, and that it does not matter
    /// when it is computed.
    #[doc(hidden)]
    fn opaque(sum: Self::Sum) -> Self::Sum;
}

macro_rules! implement_pairwise_sum {
    ($($element:ty => $sum:ty, $sums:literal sums from $empty:expr, $widen:expr, $opaque:expr;)*) => {$(
        impl sealed::Sealed for $element {}
        impl PairwiseSum for $element {
            type Sum = $sum;
            const SUMS: usize = $sums;
            const EMPTY: $sum = $empty;
            #[inline(always)]
            fn widen(self) -> $sum {
                $widen(self)
            }
            #[inline(always)]
            fn opaque(sum: $sum) -> $sum {
                $opaque(sum)
            }
        }
    )*};
}
implement_pairwise_sum! {
    f16 => f32, 8 sums from -0.0, f16::to_f32, CMath::opaque;
    f32 => f32, 8 sums from -0.0, identity, CMath::opaque;
    f64 => f64, 8 sums from -0.0, identity, CMath::opaque;
    c64 => c64, 4 sums from Complex { re: -0.0, im: -0.0 }, identity, opaque_parts;
    c128 => c128, 4 sums from Complex { re: -0.0, im: -0.0 }, identity, opaque_parts;
}

#[inline(always)]
fn opaque_parts<T: Float>(z: Complex<T>) -> Complex<T> {
    Complex {
        re: z.re.opaque(),
        im: z.im.opaque(),
    }
}

/// How many elements are summed without splitting them into halves.
const fn block_size<E: PairwiseSum>() -> usize {
    16 * E::SUMS
}

/// The sum of the elements.
pub fn sum<E: PairwiseSum>(src: &[E]) -> E::Sum {
    // SAFETY: a slice is valid for its length.
    unsafe { sum_strided(src.as_ptr(), size_of::<E>() as isize, src.len()) }
}

/// The sum of `len` elements that are `stride` bytes apart.
///
/// # Safety
///
/// `src` must be valid for reading them. They need not be aligned.
pub unsafe fn sum_strided<E: PairwiseSum>(src: *const E, stride: isize, len: usize) -> E::Sum {
    #[cfg(target_arch = "x86_64")]
    if len >= E::SUMS && crate::simd::level() >= crate::simd::Level::X86V3 {
        // SAFETY: guaranteed by the caller. The CPU has AVX2.
        return unsafe { sum_recursively(src, stride, len, sum_block_avx2::<E>) };
    }
    // SAFETY: guaranteed by the caller.
    unsafe { sum_recursively(src, stride, len, sum_block::<E>) }
}

/// Splits long arrays and leaves up to [`block_size`] elements to `sum_block`.
unsafe fn sum_recursively<E: PairwiseSum>(
    src: *const E,
    stride: isize,
    len: usize,
    sum_block: unsafe fn(*const E, isize, usize) -> E::Sum,
) -> E::Sum {
    // SAFETY: guaranteed by the caller. The second half begins below `len`.
    unsafe {
        if len <= block_size::<E>() {
            return sum_block(src, stride, len);
        }
        let half = len / 2;
        let half = half - half % E::SUMS;
        let rest = src.byte_offset(half as isize * stride);
        sum_recursively(src, stride, half, sum_block)
            + sum_recursively(rest, stride, len - half, sum_block)
    }
}

/// [`sum_block`], compiled for AVX2. The results are the same.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_block_avx2<E: PairwiseSum>(src: *const E, stride: isize, len: usize) -> E::Sum {
    // SAFETY: guaranteed by the caller.
    unsafe { sum_block(src, stride, len) }
}

/// Sums up to [`block_size`] elements.
#[inline(always)]
unsafe fn sum_block<E: PairwiseSum>(src: *const E, stride: isize, len: usize) -> E::Sum {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if stride == size_of::<E>() as isize {
            // Let the compiler know the stride, so that it can vectorise the loop.
            sum_block_strided(src, size_of::<E>() as isize, len)
        } else {
            sum_block_strided(src, stride, len)
        }
    }
}

/// See [`sum_block`].
#[inline(always)]
unsafe fn sum_block_strided<E: PairwiseSum>(src: *const E, stride: isize, len: usize) -> E::Sum {
    // SAFETY: the caller guarantees that `len` elements can be read, and `i` stays below.
    unsafe {
        let mut p = src;
        let mut total = E::EMPTY;
        let mut rest = len;
        if len >= E::SUMS {
            let mut sums = [E::EMPTY; 8];
            for sum in &mut sums[..E::SUMS] {
                *sum = p.read_unaligned().widen();
                p = p.wrapping_byte_offset(stride);
            }
            rest -= E::SUMS;
            while rest >= E::SUMS {
                for (i, sum) in sums[..E::SUMS].iter_mut().enumerate() {
                    let term = p.wrapping_byte_offset(i as isize * stride).read_unaligned();
                    *sum = *sum + term.widen();
                }
                p = p.wrapping_byte_offset(E::SUMS as isize * stride);
                rest -= E::SUMS;
            }
            // Vectors of two would do for this as well, but then the compiler also adds
            // whatever is in the unused lanes, which can overflow.
            let add = |i: usize, j: usize| E::opaque(E::opaque(sums[i]) + sums[j]);
            let (a, b) = (add(0, 1), add(2, 3));
            total = E::opaque(a + b);
            if E::SUMS == 8 {
                let (a, b) = (add(4, 5), add(6, 7));
                total = total + (a + b);
            }
        }
        for _ in 0..rest {
            total = total + p.read_unaligned().widen();
            p = p.wrapping_byte_offset(stride);
        }
        total
    }
}
