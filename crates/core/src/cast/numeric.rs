//! Conversions between bool, integer, float and complex elements
//! (`lowlevel_strided_loops.c.src`, `convert_datatype.c`).

mod exact;
mod kernels;

use super::steps::{is_aligned, swap_loop, swap_unit, swapping};
use super::{CastFn, CastInfo, CastLevel, CastLoop, CastOpts, Place, copy_loop};
use crate::dtype::{DType, DTypeClass, TypeNum, can_cast_types};
use crate::element::{Complex, c64, c128, f16};
use crate::error::Result;
use crate::warnings::{self, Category};
use crate::with_number_type;

/// Value conversion with NumPy's (C on x86-64) semantics.
///
/// Integers wrap, anything nonzero is `true` and complex drops the imaginary part. Floats
/// that do not fit an integer raise INVALID and give what C happens to compute: the
/// "integer indefinite" value 0x80..0 of a conversion to 32 bits (for `i32` and shorter
/// types) or 64 bits (for `u32` and longer ones), cut to the target. Integers become halves
/// through `f32`, as in NumPy.
pub trait CastTo<D> {
    fn cast_to(self) -> D;
}

/// Truncation towards zero with the flags and the invalid results of `cvttsd2si`.
trait Truncate: Copy {
    fn to_i32(self) -> i32;
    fn to_i64(self) -> i64;
}

macro_rules! truncate {
    ($($t:ident, $set:ident, $to_i32:ident, $to_i64:ident);*) => {$(
        impl Truncate for $t {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            #[inline(always)]
            fn to_i32(self) -> i32 {
                use std::arch::x86_64::*;
                // SAFETY: SSE2 is part of x86-64.
                unsafe { $to_i32($set(self)) }
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            #[inline(always)]
            fn to_i64(self) -> i64 {
                use std::arch::x86_64::*;
                // SAFETY: SSE2 is part of x86-64.
                unsafe { $to_i64($set(self)) }
            }

            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            #[inline(always)]
            fn to_i32(self) -> i32 {
                let wide = self as f64;
                if wide > -2147483649.0 && wide < 2147483648.0 { return self as i32; }
                rustynumpy_math::fpe::raise(rustynumpy_math::fpe::FpFlags::INVALID);
                i32::MIN
            }
            #[cfg(not(all(target_arch = "x86_64", not(miri))))]
            #[inline(always)]
            fn to_i64(self) -> i64 {
                const LIMIT: $t = 9223372036854775808.0;
                if self >= -LIMIT && self < LIMIT { return self as i64; }
                rustynumpy_math::fpe::raise(rustynumpy_math::fpe::FpFlags::INVALID);
                i64::MIN
            }
        }
    )*};
}
truncate! {
    f32, _mm_set_ss, _mm_cvttss_si32, _mm_cvttss_si64;
    f64, _mm_set_sd, _mm_cvttsd_si32, _mm_cvttsd_si64
}

macro_rules! via_as {
    ($($s:ty => [$($d:ty),*]);* $(;)?) => {
        $($(impl CastTo<$d> for $s { #[inline(always)] fn cast_to(self) -> $d { self as $d } })*)*
    };
}
via_as! {
    i8 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    u8 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    i16 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    u16 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    i32 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    u32 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    i64 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    u64 => [i8, u8, i16, u16, i32, u32, i64, u64, f32, f64];
    f32 => [f32, f64];
    f64 => [f32, f64];
}

macro_rules! float_to_int {
    ($($s:ty),*) => {$(
        impl CastTo<i64> for $s {
            #[inline(always)]
            fn cast_to(self) -> i64 { self.to_i64() }
        }
        impl CastTo<u32> for $s {
            #[inline(always)]
            fn cast_to(self) -> u32 { self.to_i64() as u32 }
        }
        impl CastTo<u64> for $s {
            #[inline(always)]
            fn cast_to(self) -> u64 {
                const LIMIT: $s = 9223372036854775808.0;
                if self >= LIMIT {
                    (self - LIMIT).to_i64() as u64 ^ (1 << 63)
                } else {
                    self.to_i64() as u64
                }
            }
        }
        float_to_int!(@small $s => i8, u8, i16, u16, i32);
    )*};
    (@small $s:ty => $($d:ty),*) => {$(
        impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast_to(self) -> $d { self.to_i32() as $d }
        }
    )*};
}
float_to_int!(f32, f64);

// bool <-> real
macro_rules! bool_casts {
    ($($t:ty => $zero:expr, $one:expr);* $(;)?) => {$(
        impl CastTo<bool> for $t {
            #[inline(always)]
            fn cast_to(self) -> bool { self != $zero }
        }
        impl CastTo<$t> for bool {
            #[inline(always)]
            fn cast_to(self) -> $t { if self { $one } else { $zero } }
        }
    )*};
}
bool_casts! {
    i8 => 0, 1; u8 => 0, 1; i16 => 0, 1; u16 => 0, 1; i32 => 0, 1; u32 => 0, 1;
    i64 => 0, 1; u64 => 0, 1; f32 => 0.0, 1.0; f64 => 0.0, 1.0;
    f16 => f16::ZERO, f16::ONE;
}
impl CastTo<bool> for bool {
    #[inline(always)]
    fn cast_to(self) -> bool {
        self
    }
}

// half <-> real
macro_rules! half_casts {
    ($($t:ty),*) => {$(
        impl CastTo<$t> for f16 {
            #[inline(always)]
            fn cast_to(self) -> $t { rustynumpy_math::half::to_f32(self).cast_to() }
        }
        impl CastTo<f16> for $t {
            #[inline(always)]
            fn cast_to(self) -> f16 { rustynumpy_math::half::from_f32(self.cast_to()) }
        }
    )*};
}
half_casts!(i8, u8, i16, u16, i32, u32, i64, u64);
impl CastTo<f32> for f16 {
    #[inline(always)]
    fn cast_to(self) -> f32 {
        rustynumpy_math::half::to_f32(self)
    }
}
impl CastTo<f64> for f16 {
    #[inline(always)]
    fn cast_to(self) -> f64 {
        rustynumpy_math::half::to_f64(self)
    }
}
impl CastTo<f16> for f32 {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        rustynumpy_math::half::from_f32(self)
    }
}
impl CastTo<f16> for f64 {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        rustynumpy_math::half::from_f64(self)
    }
}
impl CastTo<f16> for f16 {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        self
    }
}

// complex
macro_rules! complex_casts {
    ($($t:ty),*) => {$(
        impl CastTo<c64> for $t {
            #[inline(always)]
            fn cast_to(self) -> c64 { Complex::new(self.cast_to(), 0.0) }
        }
        impl CastTo<c128> for $t {
            #[inline(always)]
            fn cast_to(self) -> c128 { Complex::new(self.cast_to(), 0.0) }
        }
        impl CastTo<$t> for c64 {
            #[inline(always)]
            fn cast_to(self) -> $t { self.re.cast_to() }
        }
        impl CastTo<$t> for c128 {
            #[inline(always)]
            fn cast_to(self) -> $t { self.re.cast_to() }
        }
    )*};
}
complex_casts!(i8, u8, i16, u16, i32, u32, i64, u64, f16, f32, f64);
macro_rules! complex_misc {
    ($($c:ty),*) => {$(
        impl CastTo<bool> for $c {
            #[inline(always)]
            // Always looks at both parts, like NumPy: either can be a signalling NaN.
            fn cast_to(self) -> bool { (self.re != 0.0) | (self.im != 0.0) }
        }
        impl CastTo<$c> for bool {
            #[inline(always)]
            fn cast_to(self) -> $c { Complex::new(self.cast_to(), 0.0) }
        }
        impl CastTo<c64> for $c {
            #[inline(always)]
            fn cast_to(self) -> c64 { Complex::new(self.re as f32, self.im as f32) }
        }
        impl CastTo<c128> for $c {
            #[inline(always)]
            fn cast_to(self) -> c128 { Complex::new(self.re as f64, self.im as f64) }
        }
    )*};
}
complex_misc!(c64, c128);

/// Position of a kind in the order bool, unsigned, signed, float, complex
/// (`dtype_kind_to_ordering`).
fn kind_order(num: TypeNum) -> usize {
    match num {
        n if n.is_bool() => 0,
        n if n.is_unsigned() => 1,
        n if n.is_signed() => 2,
        n if n.is_float() => 4,
        _ => 5,
    }
}

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    let Some(t) = to.type_num() else { return Ok(None) };
    let f = from.num();
    let to =
        given.cloned().unwrap_or_else(|| if f == t { from.to_native() } else { DType::builtin(t) });
    let level = if f.canonical() == t.canonical() {
        if from.is_swapped() == to.is_swapped() { CastLevel::No } else { CastLevel::Equiv }
    } else if can_cast_types(f, t) {
        CastLevel::Safe
    } else if kind_order(f) <= kind_order(t) {
        CastLevel::SameKind
    } else {
        CastLevel::Unsafe
    };
    Ok(Some(CastInfo::new(to, level).same_value()))
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(
    from: &DType,
    to: &DType,
    opts: CastOpts,
    place: Place,
) -> Result<CastLoop> {
    let (f, t) = (from.num(), to.num());
    if f.canonical() == t.canonical() {
        let size = from.itemsize();
        let same_order = from.is_swapped() == to.is_swapped();
        return Ok(if same_order { copy_loop(size) } else { swap_loop(size, swap_unit(from)) });
    }
    if f.is_complex() && !t.is_complex() && !t.is_bool() {
        warnings::warn(
            Category::Complex,
            "Casting complex values to real discards the imaginary part",
        )?;
    }
    let native = !from.is_swapped() && !to.is_swapped();
    // Like NumPy, which forgets the request for a check when it adds steps that change the
    // byte order.
    if opts.same_value && !t.is_bool() && native {
        return Ok(exact::cast_loop(f, t));
    }

    let kernel = kernels::extended(f, t).unwrap_or_else(|| {
        with_number_type!(f, S => {
            with_number_type!(t, D => kernels::strided::<S, D> as CastFn, _ => unreachable!())
        }, _ => unreachable!("numeric dtypes"))
    });
    let both_swapped = from.is_swapped() && to.is_swapped();
    let cast = if f.is_complex()
        && t == TypeNum::UInt
        && !both_swapped
        && (!native || place == Place::Structure)
    {
        complex_to_u32(from, to, kernel, place)
    } else if native {
        CastLoop::direct(kernel)
    } else {
        // SAFETY: `swapping` passes on what its caller guarantees.
        swapping(from, to, move |src, ss, dst, ds, n| unsafe { kernel(src, ss, dst, ds, n) })
    };
    // No use looking for errors where there are none. Comparing a signalling NaN with 0 is
    // one, but not for halves, which are compared as integers.
    let exact = f.is_bool()
        || f.is_integer() && (t.is_integer() || t.is_bool())
        || f == TypeNum::Half && t.is_bool();
    Ok(if exact { cast.no_fpe() } else { cast })
}

/// Complex numbers to `u32` where one side is swapped, or in structures. If the operands are
/// misaligned, NumPy uses the kernel for misaligned data also between its buffers. That one
/// converts numbers one by one, with other results out of range than the vectorised one.
fn complex_to_u32(from: &DType, to: &DType, kernel: CastFn, place: Place) -> CastLoop {
    let (size, to_size) = (from.itemsize() as isize, to.itemsize() as isize);
    // SAFETY: `swapping` passes on what its caller guarantees.
    let grouped =
        swapping(from, to, move |src, ss, dst, ds, n| unsafe { kernel(src, ss, dst, ds, n) });
    let single = swapping(from, to, move |src, ss, dst, ds, n| {
        for i in 0..n as isize {
            // SAFETY: as above.
            unsafe {
                kernel(src.wrapping_offset(i * ss), size, dst.wrapping_offset(i * ds), to_size, 1)?;
            }
        }
        Ok(())
    });
    if place == Place::Structure {
        return single;
    }
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        let aligned =
            is_aligned(src, ss, n, size as usize) && is_aligned(dst, ds, n, to_size as usize);
        // SAFETY: guaranteed by the caller.
        unsafe { if aligned { &grouped } else { &single }.call(src, ss, dst, ds, n) }
    })
}

/// Kernel from numbers to `datetime64` or `timedelta64` or back (`*_to_DATETIME`, ... in
/// `arraytypes.c.src`). Times are integers, but NaN becomes not-a-time without INVALID.
pub(super) fn time_kernel(from: TypeNum, to: TypeNum) -> CastFn {
    if from.is_datetime() {
        return with_number_type!(to, D => kernels::strided::<i64, D> as CastFn,
            _ => unreachable!("numeric dtypes"));
    }
    match from {
        TypeNum::Half => kernels::real_to_time::<f16, f32>,
        TypeNum::Float => kernels::real_to_time::<f32, f32>,
        TypeNum::Double | TypeNum::LongDouble => kernels::real_to_time::<f64, f64>,
        TypeNum::CFloat => kernels::real_to_time::<c64, f32>,
        TypeNum::CDouble | TypeNum::CLongDouble => kernels::real_to_time::<c128, f64>,
        _ => with_number_type!(from, S => kernels::strided::<S, i64> as CastFn,
            _ => unreachable!("numeric dtypes")),
    }
}

/// Bool to bool, writing only 0 and 1.
pub(super) fn normalize_bool() -> CastLoop {
    CastLoop::direct(kernels::strided::<bool, bool>).no_fpe()
}
