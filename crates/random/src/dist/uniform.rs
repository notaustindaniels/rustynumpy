//! Uniform floats and nonnegative integers (`distributions.c`).

use crate::BitSource;

/// Uniform in `[0, 1)` with 53 random bits.
#[inline]
pub fn standard_uniform<B: BitSource + ?Sized>(bits: &mut B) -> f64 {
    bits.next_double()
}

/// Uniform in `[0, 1)` with 24 random bits.
#[inline]
pub fn standard_uniform_f32<B: BitSource + ?Sized>(bits: &mut B) -> f32 {
    (bits.next_u32() >> 8) as f32 * (1.0 / 16777216.0)
}

/// Fill `out` with [`standard_uniform`].
pub fn standard_uniform_fill<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = standard_uniform(bits));
}

/// Fill `out` with [`standard_uniform_f32`].
pub fn standard_uniform_fill_f32<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f32]) {
    out.iter_mut().for_each(|x| *x = standard_uniform_f32(bits));
}

/// Uniform in `[lower, lower + range)`. The second parameter is the width, not the
/// upper end.
#[inline]
pub fn uniform<B: BitSource + ?Sized>(bits: &mut B, lower: f64, range: f64) -> f64 {
    lower + range * bits.next_double()
}

/// Uniform nonnegative `i64` (`random_positive_int64` and `random_positive_int`;
/// `RandomState.tomaxint`).
#[inline]
pub fn positive_i64<B: BitSource + ?Sized>(bits: &mut B) -> i64 {
    (bits.next_u64() >> 1) as i64
}

/// Uniform nonnegative `i32`.
#[inline]
pub fn positive_i32<B: BitSource + ?Sized>(bits: &mut B) -> i32 {
    (bits.next_u32() >> 1) as i32
}
