//! Conversion loops for the native C long double. Integers use the
//! significand directly to preserve all 64 bits in either direction.

use super::{Bool, CastTo, c64, c128, f16};
use rnp_math::{CLongDouble as C, Float, LongDouble as L, fpstatus};

macro_rules! real_sources {
    ($($s:ty: |$x:ident| $body:expr;)*) => {$(
        cast! {
            $s => L: |$x| $body;
            $s => C: |x| C::new(x.cast_to(), L::ZERO);
        }
    )*};
}

real_sources! {
    Bool: |x| if x.0 != 0 { L::ONE } else { L::ZERO };
    i8: |x| L::from_i64(i64::from(x));
    u8: |x| L::from_u64(u64::from(x));
    i16: |x| L::from_i64(i64::from(x));
    u16: |x| L::from_u64(u64::from(x));
    i32: |x| L::from_i64(i64::from(x));
    u32: |x| L::from_u64(u64::from(x));
    i64: |x| L::from_i64(x);
    u64: |x| L::from_u64(x);
    f16: |x| L::from_f32(x.to_f32());
    f32: |x| L::from_f32(x);
    f64: |x| L::from_f64(x);
    L: |x| x;
}

cast! {
    L => Bool: |x| Bool((x != L::ZERO) as u8);
    L => i8: |x| signed(x, NARROW_BITS) as i8;
    L => u8: |x| narrow_unsigned(x, 16) as u8;
    L => i16: |x| signed(x, NARROW_BITS) as i16;
    L => u16: |x| narrow_unsigned(x, 32) as u16;
    L => i32: |x| signed(x,32) as i32;
    L => u32: |x| unsigned(x,32) as u32;
    L => i64: |x| signed(x,64) as i64;
    L => u64: |x| unsigned(x,64) as u64;
    L => f16: |x| f16::from_f32(x.to_f32());
    L => f32: |x| x.to_f32();
    L => f64: |x| x.to_f64();
    L => c64: |x| c64::new(x.to_f32(), 0.0);
    L => c128: |x| c128::new(x.to_f64(), 0.0);
    C => Bool: |x| Bool((x.re != L::ZERO || x.im != L::ZERO) as u8);
    C => c64: |x| c64::new(x.re.to_f32(), x.im.to_f32());
    C => c128: |x| c128::new(x.re.to_f64(), x.im.to_f64());
    C => C: |x| x;
    c64 => C: |x| C::new(L::from_f32(x.re), L::from_f32(x.im));
    c128 => C: |x| C::new(L::from_f64(x.re), L::from_f64(x.im));
}
real_part! {
    C => i8 u8 i16 u16 i32 u32 i64 u64 f16 f32 f64 L;
    c64 => L;
    c128 => L;
}

// The x87 casts to a byte and a signed short use a signed 16-bit
// intermediate. The invalid flag and integer-indefinite result depend on
// that width. Unsigned shorts still go through a signed 32-bit conversion.
const NARROW_BITS: u32 = if cfg!(target_arch = "x86_64") { 16 } else { 32 };

// GCC on Arm uses the unsigned binary128-to-u32 helper for both
// unsigned widths. Negative integers signal invalid and saturate to zero.
// x87 has no direct unsigned conversion and narrows a signed result.
fn narrow_unsigned(x: L, x87_bits: u32) -> i128 {
    if cfg!(target_arch = "x86_64") {
        signed(x, x87_bits)
    } else {
        unsigned(x, 32)
    }
}

fn signed(x: L, bits: u32) -> i128 {
    let limit = 1i128 << (bits - 1);
    if let Some(n) = x.integer()
        && (-limit..limit).contains(&n)
    {
        return n;
    }
    fpstatus::raise_invalid();
    // x87 returns the integer indefinite value. The Arm binary128
    // runtime saturates at the nearer end of the integer range.
    if cfg!(target_arch = "x86_64") || x.is_sign_negative() {
        -limit
    } else {
        limit - 1
    }
}

fn unsigned(x: L, bits: u32) -> i128 {
    if cfg!(target_arch = "x86_64") {
        if bits == 32 {
            return signed(x, 64);
        }
        let high = L::from_u64(1 << 63);
        return if x >= high {
            signed(x - high, 64) + (1i128 << 63)
        } else {
            signed(x, 64)
        };
    }
    let limit = 1i128 << bits;
    if let Some(n) = x.integer()
        && (0..limit).contains(&n)
    {
        return n;
    }
    fpstatus::raise_invalid();
    if x.is_sign_negative() { 0 } else { limit - 1 }
}
