//! Conversions between bool, integer, float and complex elements.

use super::CastFn;
use crate::dtype::TypeNum;
use crate::element::{Complex, Element, c64, c128, f16};
use crate::error::Result;
use crate::with_number_type;

/// Value conversion with NumPy's (C on x86-64) semantics: integers wrap,
/// anything nonzero is `true`, complex drops the imaginary part and floats that
/// do not fit an integer give the "integer indefinite" value.
pub trait CastTo<D> {
    fn cast_to(self) -> D;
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

// Float to integer. `as` saturates, C on x86-64 yields 0x80..0 instead.
macro_rules! float_to_int {
    ($($s:ty),*) => {$(
        impl CastTo<i64> for $s {
            #[inline(always)]
            fn cast_to(self) -> i64 {
                const LIM: $s = 9223372036854775808.0;
                if self >= -LIM && self < LIM { self as i64 } else { i64::MIN }
            }
        }
        impl CastTo<i32> for $s {
            #[inline(always)]
            fn cast_to(self) -> i32 {
                let x = self as f64;
                if x > -2147483649.0 && x < 2147483648.0 { x as i32 } else { i32::MIN }
            }
        }
        impl CastTo<u64> for $s {
            #[inline(always)]
            fn cast_to(self) -> u64 {
                const LIM: $s = 9223372036854775808.0;
                if self >= LIM {
                    CastTo::<i64>::cast_to(self - LIM) as u64 ^ (1 << 63)
                } else {
                    CastTo::<i64>::cast_to(self) as u64
                }
            }
        }
        impl CastTo<u32> for $s {
            #[inline(always)]
            fn cast_to(self) -> u32 { CastTo::<i64>::cast_to(self) as u32 }
        }
        float_to_int!(@small $s => i8, u8, i16, u16);
    )*};
    (@small $s:ty => $($d:ty),*) => {$(
        impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast_to(self) -> $d { CastTo::<i32>::cast_to(self) as $d }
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

// half <-> real, always through a wider float
macro_rules! half_casts {
    ($($t:ty),*) => {$(
        impl CastTo<$t> for f16 {
            #[inline(always)]
            fn cast_to(self) -> $t { self.to_f32().cast_to() }
        }
        impl CastTo<f16> for $t {
            #[inline(always)]
            fn cast_to(self) -> f16 { f16::from_f64(self.cast_to()) }
        }
    )*};
}
half_casts!(i8, u8, i16, u16, i32, u32, i64, u64);
impl CastTo<f32> for f16 {
    #[inline(always)]
    fn cast_to(self) -> f32 {
        self.to_f32()
    }
}
impl CastTo<f64> for f16 {
    #[inline(always)]
    fn cast_to(self) -> f64 {
        self.to_f64()
    }
}
impl CastTo<f16> for f32 {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        f16::from_f32(self)
    }
}
impl CastTo<f16> for f64 {
    #[inline(always)]
    fn cast_to(self) -> f16 {
        f16::from_f64(self)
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
            fn cast_to(self) -> bool { self.re != 0.0 || self.im != 0.0 }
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

unsafe fn cast_strided<S, D>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()>
where
    S: Element + CastTo<D>,
    D: Element,
{
    let (sz, dz) = (size_of::<S>() as isize, size_of::<D>() as isize);
    unsafe {
        if ss == sz && ds == dz {
            for i in 0..n {
                D::write(dst.add(i * dz as usize), S::read(src.add(i * sz as usize)).cast_to());
            }
        } else if ss == 0 {
            let v = if n > 0 { S::read(src).cast_to() } else { return Ok(()) };
            for i in 0..n as isize {
                D::write(dst.wrapping_offset(i * ds), v);
            }
        } else {
            for i in 0..n as isize {
                D::write(
                    dst.wrapping_offset(i * ds),
                    S::read(src.wrapping_offset(i * ss)).cast_to(),
                );
            }
        }
    }
    Ok(())
}

/// Kernel for a pair of builtin numeric types in native byte order.
pub(super) fn numeric_cast(from: TypeNum, to: TypeNum) -> Option<CastFn> {
    with_number_type!(from, S => {
        with_number_type!(to, D => Some(cast_strided::<S, D> as CastFn), _ => None)
    }, _ => None)
}
