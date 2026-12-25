//! Machine limits of the floating point types: the numbers behind `np.finfo`
//! (`HALF_get_constant` and friends in `multiarray/arraytypes.c.src`, `_core/getlimits.py`).

use crate::f16;

/// Properties of a binary floating point type, named like the attributes of `np.finfo`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FloatInfo<T> {
    /// Size of the type.
    pub bits: u32,
    /// Explicitly stored bits of the significand.
    pub nmant: i32,
    /// Bits of the exponent.
    pub nexp: i32,
    /// Bits needed for the range `maxexp - minexp`.
    pub iexp: i32,
    /// Exponent of the smallest normal number.
    pub minexp: i32,
    /// Smallest power of two that overflows.
    pub maxexp: i32,
    /// Exponent of `eps`.
    pub machep: i32,
    /// Exponent of `epsneg`.
    pub negep: i32,
    /// Decimal digits that always survive.
    pub precision: i32,
    /// `10**-precision`.
    pub resolution: T,
    /// Distance from 1 to the next larger number.
    pub eps: T,
    /// Distance from 1 to the next smaller number.
    pub epsneg: T,
    /// Smallest positive normal number, `np.finfo(..).tiny`.
    pub smallest_normal: T,
    /// Smallest positive number.
    pub smallest_subnormal: T,
    /// Largest finite number.
    pub max: T,
    /// Lowest finite number.
    pub min: T,
}

/// Limits of `f16`.
pub const F16: FloatInfo<f16> = FloatInfo {
    bits: 16,
    nmant: 10,
    nexp: 5,
    iexp: 5,
    minexp: -14,
    maxexp: 16,
    machep: -10,
    negep: -11,
    precision: 3,
    resolution: f16::from_bits(0x1419),
    eps: f16::EPSILON,
    epsneg: f16::from_bits(0x1000),
    smallest_normal: f16::MIN_POSITIVE,
    smallest_subnormal: f16::from_bits(1),
    max: f16::MAX,
    min: f16::MIN,
};

/// Limits of `f32`.
pub const F32: FloatInfo<f32> = FloatInfo {
    bits: 32,
    nmant: 23,
    nexp: 8,
    iexp: 8,
    minexp: -126,
    maxexp: 128,
    machep: -23,
    negep: -24,
    precision: 6,
    resolution: 1e-6,
    eps: f32::EPSILON,
    epsneg: f32::EPSILON / 2.0,
    smallest_normal: f32::MIN_POSITIVE,
    smallest_subnormal: f32::from_bits(1),
    max: f32::MAX,
    min: f32::MIN,
};

/// Limits of `f64`.
pub const F64: FloatInfo<f64> = FloatInfo {
    bits: 64,
    nmant: 52,
    nexp: 11,
    iexp: 11,
    minexp: -1022,
    maxexp: 1024,
    machep: -52,
    negep: -53,
    precision: 15,
    resolution: 1e-15,
    eps: f64::EPSILON,
    epsneg: f64::EPSILON / 2.0,
    smallest_normal: f64::MIN_POSITIVE,
    smallest_subnormal: f64::from_bits(1),
    max: f64::MAX,
    min: f64::MIN,
};
