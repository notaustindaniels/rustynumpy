//! Loops over numbers of native byte order, contiguous ones in blocks of vectors
//! (`_aligned_contig_cast_*`, `_aligned_cast_*` in `lowlevel_strided_loops.c.src`).

use std::hint::black_box;
use std::mem::MaybeUninit;

use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::half;

use super::super::CastFn;
use super::super::steps::is_aligned;
use super::{CastTo, Truncate};
use crate::datetime::calendar::NAT;
use crate::dtype::TypeNum;
use crate::element::{Element, c64, c128, f16};
use crate::error::Result;

/// Elements converted at a time where a conversion needs an intermediate result.
const BLOCK: usize = 128;

/// Convert `n` elements; see [`super::super::CastFn`].
pub(super) unsafe fn strided<S, D>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Element + CastTo<D> + CastTo<f32> + CastTo<f64>,
    D: Element,
    i32: CastTo<D>,
    f16: CastTo<D>,
    f32: CastTo<D>,
    f64: CastTo<D>,
{
    if n == 0 {
        return Ok(());
    }
    // SAFETY: the caller guarantees `n` valid elements at these strides.
    unsafe {
        if ss == size_of::<S>() as isize && ds == size_of::<D>() as isize {
            contiguous::<S, D>(src, dst, n);
        } else if ss == 0 {
            fill::<D>(dst, ds, n, S::read(src).cast_to());
        } else {
            for i in 0..n as isize {
                let x = S::read(src.wrapping_offset(i * ss));
                D::write(dst.wrapping_offset(i * ds), x.cast_to());
            }
        }
    }
    Ok(())
}

unsafe fn fill<D: Element>(dst: *mut u8, ds: isize, n: usize, value: D) {
    unsafe {
        if ds == size_of::<D>() as isize {
            for i in 0..n {
                D::write(dst.add(i * size_of::<D>()), value);
            }
        } else {
            for i in 0..n as isize {
                D::write(dst.wrapping_offset(i * ds), value);
            }
        }
    }
}

/// Does `n` contiguous elements the simple way.
#[inline(always)]
unsafe fn each<S: Element, D: Element>(src: *const u8, dst: *mut u8, n: usize, f: impl Fn(S) -> D) {
    unsafe {
        for i in 0..n {
            D::write(dst.add(i * size_of::<D>()), f(S::read(src.add(i * size_of::<S>()))));
        }
    }
}

/// Runs `f(start, len)` for blocks that together are `0..n`.
#[inline(always)]
fn blocks(n: usize, mut f: impl FnMut(usize, usize)) {
    let mut start = 0;
    while start < n {
        let len = (n - start).min(BLOCK);
        f(start, len);
        start += len;
    }
}

/// Converts to an intermediate type and from there to the result.
#[inline(always)]
unsafe fn two_steps<S, M: Copy, D>(
    src: *const u8,
    dst: *mut u8,
    n: usize,
    first: impl Fn(*const u8, *mut M, usize),
    second: impl Fn(*const M, *mut u8, usize),
) {
    let mut buffer = [MaybeUninit::<M>::uninit(); BLOCK];
    blocks(n, |start, len| unsafe {
        first(src.add(start * size_of::<S>()), buffer.as_mut_ptr() as *mut M, len);
        second(buffer.as_ptr() as *const M, dst.add(start * size_of::<D>()), len);
    });
}

/// Real parts of complex numbers.
unsafe fn real_parts<S: Element, R: Element>(src: *const u8, dst: *mut R, n: usize) {
    debug_assert_eq!(size_of::<S>(), 2 * size_of::<R>());
    unsafe {
        for i in 0..n {
            *dst.add(i) = R::read(src.add(i * size_of::<S>()));
        }
    }
}

/// `n` contiguous elements.
unsafe fn contiguous<S, D>(src: *const u8, dst: *mut u8, n: usize)
where
    S: Element + CastTo<D> + CastTo<f32> + CastTo<f64>,
    D: Element,
    i32: CastTo<D>,
    f16: CastTo<D>,
    f32: CastTo<D>,
    f64: CastTo<D>,
{
    use TypeNum::*;
    // All conditions are constants, so that one branch remains for each pair of types.
    let small_int = const { matches!(D::NUM, Byte | UByte | Short | UShort | Int) };
    // SAFETY: the caller guarantees `n` elements, and each step below handles `len` of them
    // inside these. Pointers are only cast to the types that `S::NUM` and `D::NUM` name.
    unsafe {
        match const { (S::NUM, D::NUM) } {
            (Half, Bool) => each::<S, D>(src, dst, n, CastTo::cast_to),
            // Vectors of 32 bits are compared in half the time.
            (Long | ULong, Bool) => two_steps::<S, i32, D>(
                src,
                dst,
                n,
                |src, buf, len| {
                    each::<u64, i32>(src, buf as *mut u8, len, |v| (v | v >> 32) as i32)
                },
                |buf, dst, len| each::<i32, D>(buf as *const u8, dst, len, CastTo::cast_to),
            ),
            (Half, Float) => half::f16_to_f32_raw(src as *const f16, dst as *mut f32, n),
            (Half, Double | CDouble) => half_to_wide::<D>(src, dst, n),
            (Half, CFloat | Long | ULong) => two_steps::<S, f32, D>(
                src,
                dst,
                n,
                |src, buf, len| half::f16_to_f32_raw(src as *const f16, buf, len),
                |buf, dst, len| each::<f32, D>(buf as *const u8, dst, len, CastTo::cast_to),
            ),
            (Half, UInt) => two_steps::<S, f32, D>(
                src,
                dst,
                n,
                |src, buf, len| half::f16_to_f32_raw(src as *const f16, buf, len),
                // Everything finite fits an `i32`; the rest has to become what a 64 bit
                // conversion gives.
                |buf, dst, len| {
                    truncate_f32(buf as *const u8, dst, len, |v| {
                        (if v == i32::MIN { 0 } else { v }).cast_to()
                    })
                },
            ),
            (Half, _) => two_steps::<S, f32, D>(
                src,
                dst,
                n,
                |src, buf, len| half::f16_to_f32_raw(src as *const f16, buf, len),
                |buf, dst, len| truncate_f32(buf as *const u8, dst, len, i32::cast_to),
            ),

            (Float, Half) => half::f32_to_f16_raw(src as *const f32, dst as *mut f16, n),
            (CFloat, Half) => {
                two_steps::<S, f32, D>(src, dst, n, |s, b, len| real_parts::<S, f32>(s, b, len), {
                    |b, d, len| half::f32_to_f16_raw(b, d as *mut f16, len)
                })
            }
            (Double, Half) => each::<S, D>(src, dst, n, CastTo::cast_to),
            (CDouble, Half) => each::<S, D>(src, dst, n, CastTo::cast_to),
            (_, Half) => two_steps::<S, f32, D>(
                src,
                dst,
                n,
                |src, buf, len| each::<S, f32>(src, buf as *mut u8, len, CastTo::cast_to),
                |buf, dst, len| half::f32_to_f16_raw(buf, dst as *mut f16, len),
            ),

            (Float, _) if small_int => truncate_f32(src, dst, n, i32::cast_to),
            (Double, _) if small_int => truncate_f64(src, dst, n, i32::cast_to),
            (CFloat, _) if small_int => two_steps::<S, f32, D>(
                src,
                dst,
                n,
                |src, buf, len| real_parts::<S, f32>(src, buf, len),
                |buf, dst, len| truncate_f32(buf as *const u8, dst, len, i32::cast_to),
            ),
            (CDouble, _) if small_int => two_steps::<S, f64, D>(
                src,
                dst,
                n,
                |src, buf, len| real_parts::<S, f64>(src, buf, len),
                |buf, dst, len| truncate_f64(buf as *const u8, dst, len, i32::cast_to),
            ),

            // NumPy's compiler converts whole groups of four to `u32` with 32 bit
            // conversions, with other results out of range than for single numbers. For
            // complex numbers it does so only if they are aligned and not very few, and leaves
            // the last group alone in order not to read past the end.
            (Float | Double | CFloat | CDouble, UInt) => {
                let aligned = is_aligned(src, 0, n, size_of::<S>()) && is_aligned(dst, 0, n, 4);
                let grouped = match S::NUM.is_complex() {
                    false => n & !3,
                    true if aligned && (S::NUM == CFloat || n > 5) => (n - 1) & !3,
                    true => 0,
                };
                match S::NUM {
                    Float => groups_f32(src, dst, grouped),
                    Double => groups_f64(src, dst, grouped),
                    CFloat => two_steps::<S, f32, D>(
                        src,
                        dst,
                        grouped,
                        |src, buf, len| real_parts::<S, f32>(src, buf, len),
                        |buf, dst, len| groups_f32(buf as *const u8, dst, len),
                    ),
                    _ => two_steps::<S, f64, D>(
                        src,
                        dst,
                        grouped,
                        |src, buf, len| real_parts::<S, f64>(src, buf, len),
                        |buf, dst, len| groups_f64(buf as *const u8, dst, len),
                    ),
                }
                let (src, dst) = (src.add(grouped * size_of::<S>()), dst.add(4 * grouped));
                each::<S, D>(src, dst, n - grouped, CastTo::cast_to);
            }
            (CFloat, CDouble) => each::<f32, f64>(src, dst, 2 * n, CastTo::cast_to),
            (CDouble, CFloat) => each::<f64, f32>(src, dst, 2 * n, CastTo::cast_to),
            _ => each::<S, D>(src, dst, n, CastTo::cast_to),
        }
    }
}

/// To `f64` or `c128`: exact, and keeps signalling NaNs as they are without raising INVALID.
///
/// # Safety
/// `src` must be readable and `dst` writable for `n` elements.
unsafe fn half_to_wide<D: Element>(src: *const u8, dst: *mut u8, n: usize)
where
    f16: CastTo<D>,
    f32: CastTo<D>,
{
    let mut buffer = [0.0f32; BLOCK];
    // SAFETY: the caller guarantees `n` elements, and the blocks lie inside these.
    blocks(n, |start, len| unsafe {
        let (src, dst) = (src.add(2 * start), dst.add(size_of::<D>() * start));
        // The halves are asked, not the floats: a comparison of these would raise INVALID.
        if (0..len).fold(false, |any, i| any | half::isnan(f16::read(src.add(2 * i)))) {
            each::<f16, D>(src, dst, len, CastTo::cast_to);
        } else {
            half::f16_to_f32_raw(src as *const f16, buffer.as_mut_ptr(), len);
            each::<f32, D>(buffer.as_ptr() as *const u8, dst, len, CastTo::cast_to);
        }
    });
}

macro_rules! groups_to_u32 {
    ($name:ident, $t:ident, $four:ident) => {
        /// Truncates `n % 4 == 0` numbers to `u32` as vectorised C code does: numbers from
        /// 2**31 on are reduced by it and converted to `i32`, then the sum is made good.
        #[inline(always)]
        unsafe fn $name(src: *const u8, dst: *mut u8, n: usize) {
            debug_assert!(n.is_multiple_of(4));
            for i in (0..n).step_by(4) {
                // SAFETY: the caller guarantees `n` numbers on both sides.
                unsafe { $four(src.add(i * size_of::<$t>()) as *const $t, dst.add(4 * i)) };
            }
        }
        #[cfg(not(all(target_arch = "x86_64", not(miri))))]
        #[inline(always)]
        unsafe fn $four(src: *const $t, dst: *mut u8) {
            const LIMIT: $t = 2147483648.0;
            for i in 0..4 {
                // SAFETY: the caller guarantees four numbers on both sides.
                unsafe {
                    let x = src.add(i).read_unaligned();
                    let large = x >= LIMIT;
                    let v = (x - if large { LIMIT } else { 0.0 }).to_i32() as u32;
                    u32::write(dst.add(4 * i), v ^ (large as u32) << 31);
                }
            }
        }
    };
}
groups_to_u32!(groups_f32, f32, four_f32);
groups_to_u32!(groups_f64, f64, four_f64);

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn four_f32(src: *const f32, dst: *mut u8) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; the caller guarantees four numbers on both sides.
    unsafe {
        let (x, limit) = (_mm_loadu_ps(src), _mm_set1_ps(2147483648.0));
        let top = _mm_set1_epi32(i32::MIN);
        let large = _mm_cmpge_ps(x, limit);
        let v = _mm_cvttps_epi32(_mm_sub_ps(x, _mm_and_ps(large, limit)));
        let v = _mm_xor_si128(v, _mm_and_si128(_mm_castps_si128(large), top));
        _mm_storeu_si128(dst as *mut __m128i, v);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn four_f64(src: *const f64, dst: *mut u8) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; the caller guarantees four numbers on both sides.
    unsafe {
        let (limit, top) = (_mm_set1_pd(2147483648.0), _mm_set1_epi32(i32::MIN));
        let (x, y) = (_mm_loadu_pd(src), _mm_loadu_pd(src.add(2)));
        let (large_x, large_y) = (_mm_cmpge_pd(x, limit), _mm_cmpge_pd(y, limit));
        let low = _mm_cvttpd_epi32(_mm_sub_pd(x, _mm_and_pd(large_x, limit)));
        let high = _mm_cvttpd_epi32(_mm_sub_pd(y, _mm_and_pd(large_y, limit)));
        // The even halves of the masks.
        let large = _mm_shuffle_ps::<0b10_00_10_00>(_mm_castpd_ps(large_x), _mm_castpd_ps(large_y));
        let v = _mm_unpacklo_epi64(low, high);
        let v = _mm_xor_si128(v, _mm_and_si128(_mm_castps_si128(large), top));
        _mm_storeu_si128(dst as *mut __m128i, v);
    }
}

macro_rules! truncate_loop {
    ($(#[$doc:meta])* $name:ident, $t:ident, $convert:ident) => {
        $(#[$doc])*
        #[inline(always)]
        unsafe fn $name<D: Element>(
            src: *const u8,
            dst: *mut u8,
            n: usize,
            narrow: impl Fn(i32) -> D,
        ) {
            #[allow(unused_mut)]
            let mut done = 0;
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            while n - done >= 16 {
                let mut ints = [0i32; 16];
                // SAFETY: at least 16 elements are left on both sides.
                unsafe {
                    $convert(src.add(done * size_of::<$t>()) as *const $t, &mut ints);
                    for (i, &v) in ints.iter().enumerate() {
                        D::write(dst.add((done + i) * size_of::<D>()), narrow(v));
                    }
                }
                done += 16;
            }
            // SAFETY: `n - done` elements are left.
            unsafe {
                let (src, dst) = (src.add(done * size_of::<$t>()), dst.add(done * size_of::<D>()));
                each::<$t, D>(src, dst, n - done, |x| narrow(x.to_i32()));
            }
        }
    };
}
truncate_loop! {
    /// `n` numbers to integers of at most 32 bits, via `i32`.
    truncate_f32, f32, sixteen_f32
}
truncate_loop! {
    /// `n` numbers to integers of at most 32 bits, via `i32`.
    truncate_f64, f64, sixteen_f64
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn sixteen_f32(src: *const f32, out: &mut [i32; 16]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; the caller has 16 numbers.
    unsafe {
        for i in 0..4 {
            let v = _mm_cvttps_epi32(_mm_loadu_ps(src.add(4 * i)));
            _mm_storeu_si128(out.as_mut_ptr().add(4 * i) as *mut __m128i, v);
        }
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[inline(always)]
unsafe fn sixteen_f64(src: *const f64, out: &mut [i32; 16]) {
    use std::arch::x86_64::*;
    // SAFETY: SSE2 is part of x86-64; the caller has 16 numbers.
    unsafe {
        for i in 0..4 {
            let low = _mm_cvttpd_epi32(_mm_loadu_pd(src.add(4 * i)));
            let high = _mm_cvttpd_epi32(_mm_loadu_pd(src.add(4 * i + 2)));
            let v = _mm_unpacklo_epi64(low, high);
            _mm_storeu_si128(out.as_mut_ptr().add(4 * i) as *mut __m128i, v);
        }
    }
}

/// Real parts to integers, with not-a-time for NaN; see [`super::super::CastFn`].
pub(super) unsafe fn real_to_time<S, R>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Element + CastTo<R>,
    R: Element + Default + CastTo<i64>,
{
    for i in 0..n as isize {
        // SAFETY: the caller guarantees `n` valid elements at these strides.
        unsafe {
            let x: R = S::read(src.wrapping_offset(i * ss)).cast_to();
            // The conversion of a NaN would raise INVALID. The black box keeps the compiler from
            // making vectors, only to take them apart again for the conversion.
            #[allow(clippy::eq_op)]
            let v = if x != x { black_box(NAT) } else { x.cast_to() };
            i64::write(dst.wrapping_offset(i * ds), v);
        }
    }
    Ok(())
}

/// Kernels for `longdouble` where C on x86-64 converts it in another way than `double`:
/// to 8 and 16 bits by an instruction for 16 bits (`u16` needs 32), to `u32` never as part
/// of a vector, and to halves by rounding to `float` first.
pub(super) fn extended(from: TypeNum, to: TypeNum) -> Option<CastFn> {
    use TypeNum::*;
    Some(match (from, to) {
        (LongDouble, Byte) => one_by_one::<f64, i8>,
        (LongDouble, UByte) => one_by_one::<f64, u8>,
        (LongDouble, Short) => one_by_one::<f64, i16>,
        (LongDouble, UInt) => one_by_one::<f64, u32>,
        (CLongDouble, Byte) => one_by_one::<c128, i8>,
        (CLongDouble, UByte) => one_by_one::<c128, u8>,
        (CLongDouble, Short) => one_by_one::<c128, i16>,
        (CLongDouble, UInt) => one_by_one::<c128, u32>,
        (LongDouble, Half) => rounded_twice::<f64>,
        (CLongDouble, Half) => rounded_twice::<c128>,
        _ => return None,
    })
}

unsafe fn one_by_one<S, D>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Element + CastTo<f64>,
    D: Element,
    f64: CastTo<D>,
{
    for i in 0..n as isize {
        // SAFETY: the caller guarantees `n` valid elements at these strides.
        let mut x: f64 = unsafe { S::read(src.wrapping_offset(i * ss)) }.cast_to();
        if D::NUM != TypeNum::UInt && !(x > -32769.0 && x < 32768.0) {
            fpe::raise(FpFlags::INVALID);
            x = -32768.0;
        }
        // SAFETY: as above.
        unsafe { D::write(dst.wrapping_offset(i * ds), x.cast_to()) };
    }
    Ok(())
}

unsafe fn rounded_twice<S>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Element + CastTo<f32>,
{
    for i in 0..n as isize {
        // SAFETY: the caller guarantees `n` valid elements at these strides.
        unsafe {
            let x: f32 = S::read(src.wrapping_offset(i * ss)).cast_to();
            f16::write(dst.wrapping_offset(i * ds), half::from_f32(x));
        }
    }
    Ok(())
}

const _: () = assert!(size_of::<c64>() == 8 && size_of::<c128>() == 16);
