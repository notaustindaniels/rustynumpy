//! IEEE 754 half precision numbers, ported from NumPy's `halffloat.cpp` and
//! `half_private.hpp`.
//!
//! Conversions round half to even, go directly from `f64` to `f16` (no double
//! rounding through `f32`), keep NaN payloads the way NumPy does, and raise the
//! overflow/underflow flags of [`crate::fpstatus`].

use crate::fpstatus;
use core::cmp::Ordering;
use core::fmt;

/// A half precision (binary16) floating point number: NumPy's `float16`.
#[allow(non_camel_case_types)]
#[derive(Clone, Copy, Default)]
#[repr(transparent)]
pub struct f16(u16);

impl f16 {
    pub const ZERO: f16 = f16(0x0000);
    pub const NEG_ZERO: f16 = f16(0x8000);
    pub const ONE: f16 = f16(0x3c00);
    pub const NEG_ONE: f16 = f16(0xbc00);
    pub const INFINITY: f16 = f16(0x7c00);
    pub const NEG_INFINITY: f16 = f16(0xfc00);
    pub const NAN: f16 = f16(0x7e00);
    /// Largest finite value, 65504.
    pub const MAX: f16 = f16(0x7bff);
    pub const MIN: f16 = f16(0xfbff);
    /// Smallest positive normal value, 2⁻¹⁴.
    pub const MIN_POSITIVE: f16 = f16(0x0400);
    /// Difference between 1 and the next larger value, 2⁻¹⁰.
    pub const EPSILON: f16 = f16(0x1400);

    #[inline]
    pub const fn from_bits(bits: u16) -> f16 {
        f16(bits)
    }

    #[inline]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    #[inline]
    pub fn from_f32(x: f32) -> f16 {
        f16(f32_bits_to_half(x.to_bits()))
    }

    #[inline]
    pub fn from_f64(x: f64) -> f16 {
        f16(f64_bits_to_half(x.to_bits()))
    }

    #[inline]
    pub const fn to_f32(self) -> f32 {
        f32::from_bits(half_to_f32_bits(self.0))
    }

    #[inline]
    pub const fn to_f64(self) -> f64 {
        f64::from_bits(half_to_f64_bits(self.0))
    }

    #[inline]
    pub const fn is_nan(self) -> bool {
        self.0 & 0x7fff > 0x7c00
    }

    #[inline]
    pub const fn is_infinite(self) -> bool {
        self.0 & 0x7fff == 0x7c00
    }

    #[inline]
    pub const fn is_finite(self) -> bool {
        self.0 & 0x7c00 != 0x7c00
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.0 & 0x7fff == 0
    }

    #[inline]
    pub const fn is_sign_negative(self) -> bool {
        self.0 & 0x8000 != 0
    }

    #[inline]
    pub const fn copysign(self, sign: f16) -> f16 {
        f16((self.0 & 0x7fff) | (sign.0 & 0x8000))
    }

    #[inline]
    pub const fn abs(self) -> f16 {
        f16(self.0 & 0x7fff)
    }

    /// Distance to the next representable value away from zero, like `np.spacing`.
    pub fn spacing(self) -> f16 {
        let h = self.0;
        let h_exp = h & 0x7c00;
        let h_sig = h & 0x03ff;
        let ret = if h_exp == 0x7c00 {
            fpstatus::raise_invalid();
            0x7e00
        } else if h == 0x7bff {
            fpstatus::raise_overflow();
            0x7c00
        } else if h & 0x8000 != 0 && h_sig == 0 {
            // Negative boundary case.
            if h_exp > 0x2c00 {
                h_exp - 0x2c00
            } else if h_exp > 0x0400 {
                1 << ((h_exp >> 10) - 2)
            } else {
                1
            }
        } else if h_exp > 0x2800 {
            h_exp - 0x2800
        } else if h_exp > 0x0400 {
            1 << ((h_exp >> 10) - 1)
        } else {
            1
        };
        f16(ret)
    }

    /// The next representable value after `self` in the direction of `to`.
    pub fn nextafter(self, to: f16) -> f16 {
        let (x, y) = (self.0, to.0);
        let ret = if self.is_nan() || to.is_nan() {
            0x7e00
        } else if self == to {
            y
        } else if self.is_zero() {
            (y & 0x8000) + 1
        } else if x & 0x8000 == 0 {
            if x as i16 > y as i16 { x - 1 } else { x + 1 }
        } else if y & 0x8000 == 0 || x & 0x7fff > y & 0x7fff {
            x - 1
        } else {
            x + 1
        };
        let ret = f16(ret);
        if ret.is_infinite() && self.is_finite() {
            fpstatus::raise_overflow();
        }
        ret
    }
}

impl PartialEq for f16 {
    #[inline]
    fn eq(&self, other: &f16) -> bool {
        // Equal bits, or both zeros of either sign; NaN never compares equal.
        !self.is_nan() && !other.is_nan() && (self.0 == other.0 || (self.0 | other.0) & 0x7fff == 0)
    }
}

impl PartialOrd for f16 {
    #[inline]
    fn partial_cmp(&self, other: &f16) -> Option<Ordering> {
        self.to_f32().partial_cmp(&other.to_f32())
    }
}

impl core::ops::Neg for f16 {
    type Output = f16;
    #[inline]
    fn neg(self) -> f16 {
        f16(self.0 ^ 0x8000)
    }
}

impl fmt::Debug for f16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Debug::fmt(&self.to_f32(), f)
    }
}

impl fmt::Display for f16 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.to_f32(), f)
    }
}

impl From<f16> for f32 {
    #[inline]
    fn from(x: f16) -> f32 {
        x.to_f32()
    }
}

impl From<f16> for f64 {
    #[inline]
    fn from(x: f16) -> f64 {
        x.to_f64()
    }
}

/// Converts the bits of an `f32` to half precision bits, rounding half to even.
pub fn f32_bits_to_half(f: u32) -> u16 {
    let h_sgn = ((f & 0x8000_0000) >> 16) as u16;
    let mut f_exp = f & 0x7f80_0000;

    // Exponent overflow/NaN converts to signed inf/NaN.
    if f_exp >= 0x4780_0000 {
        if f_exp == 0x7f80_0000 {
            let f_sig = f & 0x007f_ffff;
            if f_sig != 0 {
                // Propagate the payload, but make sure it stays a NaN.
                let ret = 0x7c00 + (f_sig >> 13) as u16;
                return h_sgn + if ret == 0x7c00 { ret + 1 } else { ret };
            }
            return h_sgn + 0x7c00;
        }
        fpstatus::raise_overflow();
        return h_sgn + 0x7c00;
    }

    // Exponent underflow converts to a subnormal half or signed zero.
    if f_exp <= 0x3800_0000 {
        if f_exp < 0x3300_0000 {
            if f & 0x7fff_ffff != 0 {
                fpstatus::raise_underflow();
            }
            return h_sgn;
        }
        f_exp >>= 23;
        let mut f_sig = 0x0080_0000 + (f & 0x007f_ffff);
        if f_sig & ((1u32 << (126 - f_exp)) - 1) != 0 {
            fpstatus::raise_underflow();
        }
        f_sig >>= 113 - f_exp;
        // Round half to even; the shift can lose up to 11 bits, which the
        // second condition recovers from the original value.
        if (f_sig & 0x0000_3fff) != 0x0000_1000 || (f & 0x0000_07ff) != 0 {
            f_sig += 0x0000_1000;
        }
        return h_sgn + (f_sig >> 13) as u16;
    }

    // Regular case with no overflow or underflow.
    let h_exp = ((f_exp - 0x3800_0000) >> 13) as u16;
    let mut f_sig = f & 0x007f_ffff;
    if (f_sig & 0x0000_3fff) != 0x0000_1000 {
        f_sig += 0x0000_1000;
    }
    // Rounding may carry into the exponent, at most turning into infinity.
    let h_sig = (f_sig >> 13) as u16 + h_exp;
    if h_sig == 0x7c00 {
        fpstatus::raise_overflow();
    }
    h_sgn + h_sig
}

/// Converts the bits of an `f64` to half precision bits, rounding half to even.
pub fn f64_bits_to_half(d: u64) -> u16 {
    let h_sgn = ((d & 0x8000_0000_0000_0000) >> 48) as u16;
    let mut d_exp = d & 0x7ff0_0000_0000_0000;

    if d_exp >= 0x40f0_0000_0000_0000 {
        if d_exp == 0x7ff0_0000_0000_0000 {
            let d_sig = d & 0x000f_ffff_ffff_ffff;
            if d_sig != 0 {
                let ret = 0x7c00 + (d_sig >> 42) as u16;
                return h_sgn + if ret == 0x7c00 { ret + 1 } else { ret };
            }
            return h_sgn + 0x7c00;
        }
        fpstatus::raise_overflow();
        return h_sgn + 0x7c00;
    }

    if d_exp <= 0x3f00_0000_0000_0000 {
        if d_exp < 0x3e60_0000_0000_0000 {
            if d & 0x7fff_ffff_ffff_ffff != 0 {
                fpstatus::raise_underflow();
            }
            return h_sgn;
        }
        d_exp >>= 52;
        let mut d_sig = 0x0010_0000_0000_0000 + (d & 0x000f_ffff_ffff_ffff);
        if d_sig & ((1u64 << (1051 - d_exp)) - 1) != 0 {
            fpstatus::raise_underflow();
        }
        // Doubles have room to shift left, so no bits are lost here.
        d_sig <<= d_exp - 998;
        if (d_sig & 0x003f_ffff_ffff_ffff) != 0x0010_0000_0000_0000 {
            d_sig += 0x0010_0000_0000_0000;
        }
        return h_sgn + (d_sig >> 53) as u16;
    }

    let h_exp = ((d_exp - 0x3f00_0000_0000_0000) >> 42) as u16;
    let mut d_sig = d & 0x000f_ffff_ffff_ffff;
    if (d_sig & 0x0000_07ff_ffff_ffff) != 0x0000_0200_0000_0000 {
        d_sig += 0x0000_0200_0000_0000;
    }
    let h_sig = (d_sig >> 42) as u16 + h_exp;
    if h_sig == 0x7c00 {
        fpstatus::raise_overflow();
    }
    h_sgn + h_sig
}

/// Converts half precision bits to the bits of the equal `f32`.
pub const fn half_to_f32_bits(h: u16) -> u32 {
    let mut h_exp = h & 0x7c00;
    let f_sgn = (h as u32 & 0x8000) << 16;
    match h_exp {
        0x0000 => {
            let mut h_sig = h & 0x03ff;
            if h_sig == 0 {
                return f_sgn;
            }
            h_sig <<= 1;
            while h_sig & 0x0400 == 0 {
                h_sig <<= 1;
                h_exp += 1;
            }
            f_sgn + ((127 - 15 - h_exp as u32) << 23) + ((h_sig as u32 & 0x03ff) << 13)
        }
        0x7c00 => f_sgn + 0x7f80_0000 + ((h as u32 & 0x03ff) << 13),
        _ => f_sgn + (((h as u32 & 0x7fff) + 0x1c000) << 13),
    }
}

/// Converts half precision bits to the bits of the equal `f64`.
pub const fn half_to_f64_bits(h: u16) -> u64 {
    let mut h_exp = h & 0x7c00;
    let d_sgn = (h as u64 & 0x8000) << 48;
    match h_exp {
        0x0000 => {
            let mut h_sig = h & 0x03ff;
            if h_sig == 0 {
                return d_sgn;
            }
            h_sig <<= 1;
            while h_sig & 0x0400 == 0 {
                h_sig <<= 1;
                h_exp += 1;
            }
            d_sgn + ((1023 - 15 - h_exp as u64) << 52) + ((h_sig as u64 & 0x03ff) << 42)
        }
        0x7c00 => d_sgn + 0x7ff0_0000_0000_0000 + ((h as u64 & 0x03ff) << 42),
        _ => d_sgn + (((h as u64 & 0x7fff) + 0xfc000) << 42),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_half_round_trips() {
        for bits in 0..=u16::MAX {
            let h = f16::from_bits(bits);
            assert_eq!(f16::from_f32(h.to_f32()).to_bits(), bits, "via f32");
            assert_eq!(f16::from_f64(h.to_f64()).to_bits(), bits, "via f64");
            if !h.is_nan() {
                assert_eq!(h.to_f32() as f64, h.to_f64());
            }
        }
    }

    #[test]
    fn ties_round_to_even() {
        // Halfway between 1.0 and the next half, and between that and the one after.
        assert_eq!(f16::from_f64(1.0 + 2f64.powi(-11)).to_bits(), 0x3c00);
        assert_eq!(f16::from_f64(1.0 + 3.0 * 2f64.powi(-11)).to_bits(), 0x3c02);
        // No double rounding: slightly above the tie must round up.
        assert_eq!(
            f16::from_f64(1.0 + 2f64.powi(-11) + 2f64.powi(-40)).to_bits(),
            0x3c01
        );
        assert_eq!(f16::from_f32(65519.0).to_bits(), 0x7bff);
        assert_eq!(f16::from_f32(65520.0).to_bits(), 0x7c00);
    }
}
