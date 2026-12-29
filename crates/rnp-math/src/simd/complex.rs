//! Products, squares and magnitudes of complex numbers.
//!
//! Ported from `umath/loops_arithm_fp.dispatch.c.src` and
//! `umath/loops_unary_complex.dispatch.c.src`.
//!
//! These round differently from the functions with the same names in [`crate::cmath`],
//! which are what NumPy uses for scalars and for reductions.

use super::vector::portable::Lanes;
use super::vector::{MAX_LANES, Vector, copy_unaligned};
#[cfg(target_arch = "x86_64")]
use super::{Level, level, vector::PairVector};
use crate::complex::{Complex, c64, c128};
use crate::{Float, cmath, fpstatus};
#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::{__m256, __m256d, __m512, __m512d};

/// Multiplies contiguous elements. The pointers must be valid for the given number of
/// elements, but need not be aligned. The destination may be the same as a source, but
/// must not overlap it in any other way.
type MultiplyFn<T> = unsafe fn(*const Complex<T>, *const Complex<T>, *mut Complex<T>, usize);

/// Magnitudes of contiguous elements. The pointers must be valid for the given number of
/// elements and must not overlap. They need not be aligned.
type AbsoluteFn<T> = unsafe fn(*const Complex<T>, *mut T, usize);

/// The number of elements that are copied to the stack at a time.
const PIECE: usize = 64;

/// The type of the parts together with the functions for it.
trait Part: Float {
    /// Chooses a function for the current [`Level`] and operands with these strides.
    ///
    /// `None` means that NumPy has no vectorised loop for them and uses its scalar loop,
    /// which rounds differently.
    fn select_multiply(a_stride: isize, b_stride: isize) -> Option<MultiplyFn<Self>>;
    /// Like [`Self::select_multiply`].
    fn select_absolute(src_stride: isize, dst_stride: isize) -> Option<AbsoluteFn<Self>>;
}

/// Whether NumPy can gather or scatter `T` with a stride (`npyv_loadable_stride_f32` and
/// so on).
///
/// The instructions for that take 32-bit offsets. The check for them turns down all
/// negative strides by accident, because the size it divides them by is unsigned.
#[cfg(target_arch = "x86_64")]
fn suits_gather<T>(stride: isize, lanes: usize) -> bool {
    stride as usize / size_of::<T>() <= i32::MAX as usize / lanes
}

macro_rules! implement_part {
    ($part:ident, $v3:ident, $v4:ident, lanes: $lanes:literal, avx2_gather: $gather:literal) => {
        impl Part for $part {
            #[inline]
            #[allow(unused_variables)]
            fn select_multiply(a_stride: isize, b_stride: isize) -> Option<MultiplyFn<$part>> {
                #[cfg(target_arch = "x86_64")]
                if level() >= Level::X86V3 {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn v3(
                        a: *const Complex<$part>,
                        b: *const Complex<$part>,
                        dst: *mut Complex<$part>,
                        len: usize,
                    ) {
                        // SAFETY: guaranteed by the caller.
                        unsafe { multiply::<$v3>(a.cast(), b.cast(), dst.cast(), 2 * len) }
                    }
                    let vectorized = !$gather
                        || suits_gather::<$part>(a_stride, 8) && suits_gather::<$part>(b_stride, 8);
                    return vectorized.then_some(v3);
                }
                Some(multiply_one_by_one)
            }

            #[inline]
            #[allow(unused_variables)]
            fn select_absolute(src_stride: isize, dst_stride: isize) -> Option<AbsoluteFn<$part>> {
                #[cfg(target_arch = "x86_64")]
                {
                    #[target_feature(enable = "avx2,fma")]
                    unsafe fn v3(src: *const Complex<$part>, dst: *mut $part, len: usize) {
                        // SAFETY: guaranteed by the caller.
                        unsafe { absolute::<$v3, true>(src, dst, len) }
                    }
                    #[target_feature(enable = "avx512f,avx512bw,avx512cd,avx512dq,avx512vl")]
                    unsafe fn v4(src: *const Complex<$part>, dst: *mut $part, len: usize) {
                        // SAFETY: guaranteed by the caller.
                        unsafe { absolute::<$v4, true>(src, dst, len) }
                    }
                    match level() {
                        Level::X86V4 => {
                            let vectorized = suits_gather::<$part>(src_stride, 16)
                                && suits_gather::<$part>(dst_stride, 16);
                            return vectorized.then_some(v4);
                        }
                        Level::X86V3 => {
                            let vectorized = !$gather || suits_gather::<$part>(src_stride, 8);
                            return vectorized.then_some(v3);
                        }
                        Level::Baseline => {}
                    }
                }
                Some(absolute::<Lanes<$part, $lanes>, { cfg!(target_arch = "aarch64") }>)
            }
        }
    };
}
implement_part!(f32, __m256, __m512, lanes: 4, avx2_gather: true);
implement_part!(f64, __m256d, __m512d, lanes: 2, avx2_gather: false);

/// The product, with the same rounding as [`PairVector::complex_mul`] on AArch64, where
/// NumPy uses fused multiply-add too, and that of [`cmath::multiply`] elsewhere.
#[inline]
fn multiply_one<T: Float>(a: Complex<T>, b: Complex<T>) -> Complex<T> {
    if cfg!(target_arch = "aarch64") {
        Complex::new(
            a.re.mul_add(b.re, -(a.im * b.im)),
            a.re.mul_add(b.im, a.im * b.re),
        )
    } else {
        cmath::multiply(a, b)
    }
}

/// The portable [`MultiplyFn`].
unsafe fn multiply_one_by_one<T: Float>(
    a: *const Complex<T>,
    b: *const Complex<T>,
    dst: *mut Complex<T>,
    len: usize,
) {
    for i in 0..len {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let product = multiply_one(a.add(i).read_unaligned(), b.add(i).read_unaligned());
            dst.add(i).write_unaligned(product);
        }
    }
}

/// Multiplies `len / 2` complex numbers whose parts are `len` numbers in a row.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn multiply<V: PairVector>(
    a: *const V::Scalar,
    b: *const V::Scalar,
    dst: *mut V::Scalar,
    len: usize,
) {
    // SAFETY: guaranteed by the caller. The offsets stay below `len`.
    unsafe {
        let mut i = 0;
        while len - i >= V::LANES {
            V::load(a.add(i))
                .complex_mul(V::load(b.add(i)))
                .store(dst.add(i));
            i += V::LANES;
        }
        if i < len {
            let n = len - i;
            let (mut x, mut y) = ([V::Scalar::ONE; MAX_LANES], [V::Scalar::ONE; MAX_LANES]);
            copy_unaligned(a.add(i), x.as_mut_ptr(), n);
            copy_unaligned(b.add(i), y.as_mut_ptr(), n);
            V::load(x.as_ptr())
                .complex_mul(V::load(y.as_ptr()))
                .store(x.as_mut_ptr());
            copy_unaligned(x.as_ptr(), dst.add(i), n);
        }
    }
}

/// The magnitudes of complex numbers.
///
/// With `larger` and `smaller` denoting the magnitudes of the parts, computes
/// `larger * sqrt(1 + (smaller / larger)**2)`, which neither overflows nor underflows
/// unless the result does. Discards the flags.
#[inline(always)]
unsafe fn absolute<V: Vector, const FUSED: bool>(
    src: *const Complex<V::Scalar>,
    dst: *mut V::Scalar,
    len: usize,
) {
    let before = fpstatus::get();
    // SAFETY: guaranteed by the caller. The offsets stay below `len`.
    unsafe {
        let mut i = 0;
        while len - i >= V::LANES {
            let (re, im) = V::load_pairs(src.add(i).cast());
            absolute_vector::<V, FUSED>(re, im).store(dst.add(i));
            i += V::LANES;
        }
        if i < len {
            let mut pairs = [Complex::<V::Scalar>::ZERO; MAX_LANES];
            let mut magnitudes = [V::Scalar::ZERO; MAX_LANES];
            copy_unaligned(src.add(i), pairs.as_mut_ptr(), len - i);
            let (re, im) = V::load_pairs(pairs.as_ptr().cast());
            absolute_vector::<V, FUSED>(re, im).store(magnitudes.as_mut_ptr());
            copy_unaligned(magnitudes.as_ptr(), dst.add(i), len - i);
        }
    }
    fpstatus::restore(before);
}

/// See [`absolute`].
#[inline(always)]
unsafe fn absolute_vector<V: Vector, const FUSED: bool>(re: V, im: V) -> V {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let infinity = V::splat(V::Scalar::INFINITY);
        let nan = V::splat(V::Scalar::NAN);
        let zero = V::splat(V::Scalar::ZERO);
        let one = V::splat(V::Scalar::ONE);

        // An infinity in one part makes the result infinite, even if the other is NaN.
        let (re, im) = (re.abs(), im.abs());
        let (re_inf, im_inf) = (re.eq(infinity), im.eq(infinity));
        let (re, im) = (
            V::select(im_inf, infinity, re),
            V::select(re_inf, infinity, im),
        );
        // Otherwise a NaN makes it NaN.
        let (re_nan, im_nan) = (re.is_nan(), im.is_nan());
        let (re, im) = (V::select(im_nan, nan, re), V::select(re_nan, nan, im));

        let larger = re.max(im);
        // x86 MIN and MAX take their second operand for unordered
        // pairs. Carry the normalized imaginary NaN through both
        // paths so the payload is independent of register allocation.
        let smaller = if cfg!(target_arch = "x86_64") {
            re.min(im)
        } else {
            im.min(re)
        };
        // Avoid 0 / 0 and inf / inf.
        let indeterminate = V::or(larger.eq(zero), smaller.eq(infinity));
        let ratio = V::select(indeterminate, zero, smaller.div(larger));
        let sum = if FUSED {
            ratio.mul_add(ratio, one)
        } else {
            ratio.mul(ratio).add(one)
        };
        let result = sum.sqrt().mul(larger);
        // NEON propagates a signaling NaN in either position. When
        // both are quiet, the two NumPy wheels use opposite operand
        // orders. Use the normalized pair so infinity still wins.
        #[cfg(target_arch = "aarch64")]
        let result = {
            let payload = if cfg!(target_os = "macos") {
                im.quiet_nan_pair(re)
            } else {
                re.quiet_nan_pair(im)
            };
            V::select(V::or(re_nan, im_nan), payload, result)
        };
        result
    }
}

/// Whether two arrays with strides overlap without being the same (`is_mem_overlap`).
///
/// If so, the elements have to be computed one by one, because a result may be the
/// argument of a later one. That is how `np.multiply.accumulate` works.
fn overlaps(a: *const u8, a_stride: isize, b: *const u8, b_stride: isize, len: usize) -> bool {
    let last = len as isize - 1;
    // The first and the last address of the elements.
    let range = |p: *const u8, stride: isize| {
        let end = p.wrapping_offset(stride * last);
        (p.min(end), p.max(end))
    };
    let (a, b) = (range(a, a_stride), range(b, b_stride));
    a != b && a.0 <= b.1 && b.0 <= a.1
}

/// The address of element `i`.
#[inline(always)]
fn at<T>(p: *const T, stride: isize, i: usize) -> *const T {
    p.wrapping_byte_offset(i as isize * stride)
}

/// The address of element `i`.
#[inline(always)]
fn at_mut<T>(p: *mut T, stride: isize, i: usize) -> *mut T {
    p.wrapping_byte_offset(i as isize * stride)
}

/// See [`multiply_c64_strided`].
#[inline(always)]
unsafe fn multiply_strided<T: Part>(
    a: *const Complex<T>,
    a_stride: isize,
    b: *const Complex<T>,
    b_stride: isize,
    dst: *mut Complex<T>,
    dst_stride: isize,
    len: usize,
) {
    let contiguous = size_of::<Complex<T>>() as isize;
    let one_by_one = dst_stride == 0
        || overlaps(a.cast(), a_stride, dst.cast(), dst_stride, len)
        || overlaps(b.cast(), b_stride, dst.cast(), dst_stride, len);
    let f = if one_by_one {
        None
    } else {
        T::select_multiply(a_stride, b_stride)
    };
    // SAFETY: guaranteed by the caller. The offsets stay below `len` elements, or `PIECE`
    // for the buffers.
    unsafe {
        let Some(f) = f else {
            for i in 0..len {
                let x = at(a, a_stride, i).read_unaligned();
                let y = at(b, b_stride, i).read_unaligned();
                at_mut(dst, dst_stride, i).write_unaligned(cmath::multiply(x, y));
            }
            return;
        };
        if a_stride == contiguous && b_stride == contiguous && dst_stride == contiguous {
            return f(a, b, dst, len);
        }
        let mut buffers = [[Complex::<T>::ZERO; PIECE]; 2];
        let [x, y] = &mut buffers;
        for start in (0..len).step_by(PIECE) {
            let n = PIECE.min(len - start);
            for i in 0..n {
                x[i] = at(a, a_stride, start + i).read_unaligned();
                y[i] = at(b, b_stride, start + i).read_unaligned();
            }
            if dst_stride == contiguous {
                f(x.as_ptr(), y.as_ptr(), dst.add(start), n);
            } else {
                f(x.as_ptr(), y.as_ptr(), x.as_mut_ptr(), n);
                for i in 0..n {
                    at_mut(dst, dst_stride, start + i).write_unaligned(x[i]);
                }
            }
        }
    }
}

/// See [`square_c64_strided`].
#[inline(always)]
unsafe fn square_strided<T: Part>(
    src: *const Complex<T>,
    src_stride: isize,
    dst: *mut Complex<T>,
    dst_stride: isize,
    len: usize,
) {
    let contiguous = size_of::<Complex<T>>() as isize;
    // SAFETY: guaranteed by the caller.
    unsafe {
        if src_stride != contiguous && dst_stride != contiguous {
            // NumPy has no vectorised loop for this case.
            for i in 0..len {
                let z = at(src, src_stride, i).read_unaligned();
                at_mut(dst, dst_stride, i).write_unaligned(cmath::square(z));
            }
            return;
        }
        multiply_strided(src, src_stride, src, src_stride, dst, dst_stride, len)
    }
}

/// See [`absolute_c64_strided`].
#[inline(always)]
unsafe fn absolute_strided<T: Part>(
    src: *const Complex<T>,
    src_stride: isize,
    dst: *mut T,
    dst_stride: isize,
    len: usize,
) {
    let src_contiguous = src_stride == size_of::<Complex<T>>() as isize;
    let dst_contiguous = dst_stride == size_of::<T>() as isize;
    let one_by_one = overlaps(src.cast(), src_stride, dst.cast(), dst_stride, len);
    let f = if one_by_one {
        None
    } else {
        T::select_absolute(src_stride, dst_stride)
    };
    // SAFETY: guaranteed by the caller. The offsets stay below `len` elements, or `PIECE`
    // for the buffers.
    unsafe {
        let Some(f) = f else {
            for i in 0..len {
                let z = at(src, src_stride, i).read_unaligned();
                at_mut(dst, dst_stride, i).write_unaligned(cmath::absolute(z));
            }
            return;
        };
        if src_contiguous && dst_contiguous {
            return f(src, dst, len);
        }
        let mut arguments = [Complex::<T>::ZERO; PIECE];
        let mut magnitudes = [T::ZERO; PIECE];
        for start in (0..len).step_by(PIECE) {
            let n = PIECE.min(len - start);
            for i in 0..n {
                arguments[i] = at(src, src_stride, start + i).read_unaligned();
            }
            f(arguments.as_ptr(), magnitudes.as_mut_ptr(), n);
            for i in 0..n {
                at_mut(dst, dst_stride, start + i).write_unaligned(magnitudes[i]);
            }
        }
    }
}

macro_rules! complex_functions {
    ($(
        $complex:ident($part:ident) $dtype:literal:
        $multiply:ident, $multiply_strided:ident, $square:ident, $square_strided:ident,
        $absolute:ident, $absolute_strided:ident;
    )*) => {$(
        #[doc = concat!("`np.multiply` for `", $dtype, "`.")]
        ///
        /// # Panics
        ///
        /// If the lengths differ.
        pub fn $multiply(a: &[$complex], b: &[$complex], dst: &mut [$complex]) {
            assert_eq!(a.len(), dst.len(), "the arrays differ in length");
            assert_eq!(b.len(), dst.len(), "the arrays differ in length");
            // SAFETY: slices are valid for their length, and a mutable one does not
            // overlap any other.
            unsafe {
                let stride = size_of::<$complex>() as isize;
                $multiply_strided(
                    a.as_ptr(),
                    stride,
                    b.as_ptr(),
                    stride,
                    dst.as_mut_ptr(),
                    stride,
                    dst.len(),
                )
            }
        }

        #[doc = concat!("[`", stringify!($multiply), "`] for arrays with strides, in bytes.")]
        ///
        /// Like NumPy this multiplies the elements one by one with
        /// [`cmath::multiply`](crate::cmath::multiply) if results may be arguments of
        /// later products, as in `np.multiply.reduce` and `accumulate`, or if AVX2 would
        /// have to gather `f32` with a negative stride.
        ///
        /// # Safety
        ///
        /// `a` and `b` must be valid for reading, and `dst` for writing, `len` elements
        /// that are the given numbers of bytes apart.
        pub unsafe fn $multiply_strided(
            a: *const $complex,
            a_stride: isize,
            b: *const $complex,
            b_stride: isize,
            dst: *mut $complex,
            dst_stride: isize,
            len: usize,
        ) {
            // SAFETY: guaranteed by the caller.
            unsafe { multiply_strided(a, a_stride, b, b_stride, dst, dst_stride, len) }
        }

        #[doc = concat!("`np.square` for `", $dtype, "`.")]
        ///
        /// # Panics
        ///
        /// If the lengths differ.
        pub fn $square(src: &[$complex], dst: &mut [$complex]) {
            $multiply(src, src, dst)
        }

        #[doc = concat!("[`", stringify!($square), "`] for arrays with strides, in bytes.")]
        ///
        /// Like NumPy this squares the elements one by one with
        /// [`cmath::square`](crate::cmath::square) if neither array is contiguous, if they
        /// overlap without being the same, or if AVX2 would have to gather `f32` with a
        /// negative stride.
        ///
        /// # Safety
        ///
        /// `src` must be valid for reading, and `dst` for writing, `len` elements that are
        /// the given numbers of bytes apart.
        pub unsafe fn $square_strided(
            src: *const $complex,
            src_stride: isize,
            dst: *mut $complex,
            dst_stride: isize,
            len: usize,
        ) {
            // SAFETY: guaranteed by the caller.
            unsafe { square_strided(src, src_stride, dst, dst_stride, len) }
        }

        #[doc = concat!("`np.absolute` for `", $dtype, "`.")]
        ///
        /// # Panics
        ///
        /// If the lengths differ.
        pub fn $absolute(src: &[$complex], dst: &mut [$part]) {
            assert_eq!(src.len(), dst.len(), "the arrays differ in length");
            // SAFETY: slices are valid for their length, and a mutable one does not
            // overlap any other.
            unsafe {
                $absolute_strided(
                    src.as_ptr(),
                    size_of::<$complex>() as isize,
                    dst.as_mut_ptr(),
                    size_of::<$part>() as isize,
                    dst.len(),
                )
            }
        }

        #[doc = concat!("[`", stringify!($absolute), "`] for arrays with strides, in bytes.")]
        ///
        /// Like NumPy this calls [`cmath::absolute`](crate::cmath::absolute) for one
        /// element after the other, which also raises flags, if the arrays overlap without
        /// being the same, if AVX2 would have to gather `f32` with a negative stride, or
        /// if AVX-512 is available and either stride is negative.
        ///
        /// # Safety
        ///
        /// `src` must be valid for reading, and `dst` for writing, `len` elements that are
        /// the given numbers of bytes apart.
        pub unsafe fn $absolute_strided(
            src: *const $complex,
            src_stride: isize,
            dst: *mut $part,
            dst_stride: isize,
            len: usize,
        ) {
            // SAFETY: guaranteed by the caller.
            unsafe { absolute_strided(src, src_stride, dst, dst_stride, len) }
        }
    )*};
}

complex_functions! {
    c64(f32) "complex64": multiply_c64, multiply_c64_strided, square_c64, square_c64_strided,
        absolute_c64, absolute_c64_strided;
    c128(f64) "complex128": multiply_c128, multiply_c128_strided, square_c128,
        square_c128_strided, absolute_c128, absolute_c128_strided;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn neon_magnitude_nan_payloads() {
        let q = f32::from_bits(0xffc0_0007);
        let s = f32::from_bits(0xff80_0009);
        let x = [
            c64::new(q, 1.0),
            c64::new(1.0, q),
            c64::new(s, 1.0),
            c64::new(1.0, s),
            c64::new(q, s),
            c64::new(s, f32::INFINITY),
        ];
        let mut out = [0.0; 6];
        absolute_c64(&x, &mut out);
        let nan = f32::NAN.to_bits();
        let inf = f32::INFINITY.to_bits();
        // The wheel preserves a lone quiet payload in the imaginary
        // component on Apple Silicon and the real component on Linux.
        let expected = if cfg!(target_os = "macos") {
            [nan, nan | 7, nan | 9, nan | 9, nan, inf]
        } else {
            [nan | 7, nan, nan | 9, nan | 9, nan, inf]
        };
        assert_eq!(out.map(f32::to_bits), expected);
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn baseline_magnitude_nan_payloads() {
        let q = f32::from_bits(0xffc0_0007);
        let s = f32::from_bits(0xff80_0009);
        let x = [
            c64::new(q, 1.0),
            c64::new(1.0, q),
            c64::new(s, 1.0),
            c64::new(1.0, s),
            c64::new(q, s),
            c64::new(s, f32::INFINITY),
        ];
        let mut out = [0.0; 6];
        // SAFETY: separate buffers of x.len() elements. Exercise
        // the baseline even on AVX hosts, including the tail.
        unsafe {
            absolute::<Lanes<f32, 4>, false>(x.as_ptr(), out.as_mut_ptr(), x.len());
        }
        let nan = f32::NAN.to_bits();
        assert_eq!(
            out.map(f32::to_bits),
            [nan, nan | 7, nan, nan | 9, nan, f32::INFINITY.to_bits()]
        );
    }

    #[test]
    fn overlapping_arrays() {
        let memory = [0u8; 256];
        let p = memory.as_ptr();
        let at = |offset: usize| p.wrapping_add(offset);
        // The same elements, or others.
        assert!(!overlaps(p, 8, p, 8, 10));
        assert!(!overlaps(p, 8, at(80), 8, 10));
        assert!(!overlaps(at(80), 8, p, 8, 10));
        assert!(!overlaps(at(72), -8, at(80), 8, 10));
        // Shifted, reversed, or of another extent.
        assert!(overlaps(p, 8, at(8), 8, 10));
        assert!(overlaps(at(8), 8, p, 8, 10));
        assert!(overlaps(p, 16, p, 8, 10));
        assert!(overlaps(p, 0, p, 8, 10));
        // NumPy only compares the ends, so it takes an array and its reverse for the same.
        // Its iterator never arranges them like this.
        assert!(!overlaps(at(72), -8, p, 8, 10));
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn strides_that_can_be_gathered() {
        assert!(suits_gather::<f32>(0, 8));
        assert!(suits_gather::<f32>(1 << 20, 8));
        assert!(!suits_gather::<f32>(-8, 8));
        assert!(!suits_gather::<f64>(1 << 32, 8));
        assert!(suits_gather::<f64>((i32::MAX as isize / 16) * 8, 16));
        assert!(!suits_gather::<f64>((i32::MAX as isize / 16 + 1) * 8, 16));
    }
}
