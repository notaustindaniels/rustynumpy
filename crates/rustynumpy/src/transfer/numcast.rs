//! Conversions between numeric elements, with the results a C cast gives.
//!
//! C leaves out-of-range float to integer conversions undefined, but programs
//! do see what the hardware produces. On x86-64 that is the "integer indefinite"
//! value `0x80…0`, truncated for narrower targets; elsewhere conversions
//! saturate, as Rust's `as` does.

use rnp_math::{c64, c128, f16};

/// A numpy bool: any nonzero byte is true.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(transparent)]
pub struct Bool(pub u8);

/// `D` value of an `S` element after a C-style cast.
pub trait CastTo<D> {
    fn cast(self) -> D;
}

#[inline(always)]
fn f64_to_i32(x: f64) -> i32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of x86-64.
    unsafe {
        use std::arch::x86_64::*;
        _mm_cvttsd_si32(_mm_set_sd(x))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i32
    }
}

#[inline(always)]
fn f64_to_i64(x: f64) -> i64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE2 is part of x86-64.
    unsafe {
        use std::arch::x86_64::*;
        _mm_cvttsd_si64(_mm_set_sd(x))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i64
    }
}

#[inline(always)]
fn f32_to_i32(x: f32) -> i32 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86-64.
    unsafe {
        use std::arch::x86_64::*;
        _mm_cvttss_si32(_mm_set_ss(x))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i32
    }
}

#[inline(always)]
fn f32_to_i64(x: f32) -> i64 {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: SSE is part of x86-64.
    unsafe {
        use std::arch::x86_64::*;
        _mm_cvttss_si64(_mm_set_ss(x))
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        x as i64
    }
}

const TWO_63: f64 = 9_223_372_036_854_775_808.0;

#[inline(always)]
fn f64_to_u64(x: f64) -> u64 {
    if cfg!(target_arch = "x86_64") {
        // What compilers emit without AVX-512: the signed conversion, shifted
        // down for the upper half.
        if x >= TWO_63 { (f64_to_i64(x - TWO_63) as u64) ^ (1 << 63) } else { f64_to_i64(x) as u64 }
    } else {
        x as u64
    }
}

#[inline(always)]
fn f32_to_u64(x: f32) -> u64 {
    if cfg!(target_arch = "x86_64") {
        const LIMIT: f32 = TWO_63 as f32;
        if x >= LIMIT { (f32_to_i64(x - LIMIT) as u64) ^ (1 << 63) } else { f32_to_i64(x) as u64 }
    } else {
        x as u64
    }
}

macro_rules! cast {
    ($($s:ty => $d:ty : |$x:ident| $body:expr;)*) => {$(
        impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast(self) -> $d {
                let $x = self;
                $body
            }
        }
    )*};
}

/// Integers to everything, given the integer types.
macro_rules! from_int {
    ($($s:ty)*) => {$(
        cast! {
            $s => Bool: |x| Bool((x != 0) as u8);
            $s => i8: |x| x as i8;
            $s => u8: |x| x as u8;
            $s => i16: |x| x as i16;
            $s => u16: |x| x as u16;
            $s => i32: |x| x as i32;
            $s => u32: |x| x as u32;
            $s => i64: |x| x as i64;
            $s => u64: |x| x as u64;
            // Through single precision, as NumPy does.
            $s => f16: |x| f16::from_f32(x as f32);
            $s => f32: |x| x as f32;
            $s => f64: |x| x as f64;
            $s => c64: |x| c64 { re: x as f32, im: 0.0 };
            $s => c128: |x| c128 { re: x as f64, im: 0.0 };
        }
    )*};
}
from_int!(i8 u8 i16 u16 i32 u32 i64 u64);

cast! {
    f64 => Bool: |x| Bool((x != 0.0) as u8);
    f64 => i8: |x| f64_to_i32(x) as i8;
    f64 => u8: |x| f64_to_i32(x) as u8;
    f64 => i16: |x| f64_to_i32(x) as i16;
    f64 => u16: |x| f64_to_i32(x) as u16;
    f64 => i32: |x| f64_to_i32(x);
    f64 => u32: |x| if cfg!(target_arch = "x86_64") { f64_to_i64(x) as u32 } else { x as u32 };
    f64 => i64: |x| f64_to_i64(x);
    f64 => u64: |x| f64_to_u64(x);
    f64 => f16: |x| f16::from_f64(x);
    f64 => f32: |x| x as f32;
    f64 => f64: |x| x;
    f64 => c64: |x| c64 { re: x as f32, im: 0.0 };
    f64 => c128: |x| c128 { re: x, im: 0.0 };

    f32 => Bool: |x| Bool((x != 0.0) as u8);
    f32 => i8: |x| f32_to_i32(x) as i8;
    f32 => u8: |x| f32_to_i32(x) as u8;
    f32 => i16: |x| f32_to_i32(x) as i16;
    f32 => u16: |x| f32_to_i32(x) as u16;
    f32 => i32: |x| f32_to_i32(x);
    f32 => u32: |x| if cfg!(target_arch = "x86_64") { f32_to_i64(x) as u32 } else { x as u32 };
    f32 => i64: |x| f32_to_i64(x);
    f32 => u64: |x| f32_to_u64(x);
    f32 => f16: |x| f16::from_f32(x);
    f32 => f32: |x| x;
    f32 => f64: |x| x as f64;
    f32 => c64: |x| c64 { re: x, im: 0.0 };
    f32 => c128: |x| c128 { re: x as f64, im: 0.0 };

    f16 => f16: |x| x;
    f16 => f64: |x| x.to_f64();
    f16 => c128: |x| c128 { re: x.to_f64(), im: 0.0 };
    f16 => Bool: |x| Bool((x.to_f32() != 0.0) as u8);
    c64 => Bool: |x| Bool((x.re != 0.0 || x.im != 0.0) as u8);
    c64 => c64: |x| x;
    c64 => c128: |x| c128 { re: x.re as f64, im: x.im as f64 };
    c128 => Bool: |x| Bool((x.re != 0.0 || x.im != 0.0) as u8);
    c128 => c64: |x| c64 { re: x.re as f32, im: x.im as f32 };
    c128 => c128: |x| x;
}

/// Conversions that go through another type first.
macro_rules! via {
    ($($s:ty => |$x:ident| $mid:expr => $($d:ty)*;)*) => {$(
        $(impl CastTo<$d> for $s {
            #[inline(always)]
            fn cast(self) -> $d {
                let $x = self;
                $mid.cast()
            }
        })*
    )*};
}
via! {
    f16 => |x| x.to_f32() => i8 u8 i16 u16 i32 u32 i64 u64 f32 c64;
    // The imaginary part is dropped; callers warn about that.
    c64 => |x| x.re => i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64;
    c128 => |x| x.re => i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64;
    Bool => |x| x.0 => Bool i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64 c64 c128;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn floats_to_integers_like_c() {
        let i: i8 = 300.7f64.cast();
        assert_eq!(i, 44);
        let i: i64 = (-1.9f64).cast();
        assert_eq!(i, -1);
        let u: u64 = 1.5e19f64.cast();
        assert_eq!(u, 15_000_000_000_000_000_000);
        if cfg!(target_arch = "x86_64") {
            let i: i32 = f64::NAN.cast();
            assert_eq!(i, i32::MIN);
            let u: u8 = 1e20f64.cast();
            assert_eq!(u, 0);
            let u: u64 = (-1.0f64).cast();
            assert_eq!(u, u64::MAX);
        }
    }

    #[test]
    fn truth_values() {
        let b: Bool = f64::NAN.cast();
        assert_eq!(b, Bool(1));
        let b: Bool = c128 { re: 0.0, im: 2.0 }.cast();
        assert_eq!(b, Bool(1));
        let b: Bool = (-0.0f32).cast();
        assert_eq!(b, Bool(0));
    }
}
