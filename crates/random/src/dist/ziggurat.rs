//! Normal and exponential variates by the ziggurat method (`distributions.c`).

use super::tables::*;
use super::uniform::standard_uniform_f32;
use crate::BitSource;

/// Exponential variate with mean 1.
#[inline]
pub fn standard_exponential<B: BitSource + ?Sized>(bits: &mut B) -> f64 {
    loop {
        let r = bits.next_u64() >> 3;
        let layer = r as u8;
        let r = r >> 8;
        let x = r as f64 * WE_F64[layer as usize];
        if r < KE_F64[layer as usize] {
            return x;
        }
        if let Some(x) = exponential_edge(bits, layer, x) {
            return x;
        }
    }
}

/// The tail and the part of a layer that the density cuts; `None` means try again.
#[cold]
fn exponential_edge<B: BitSource + ?Sized>(bits: &mut B, layer: u8, x: f64) -> Option<f64> {
    if layer == 0 {
        // 1 - U instead of U avoids log(0).
        return Some(EXP_R - (-bits.next_double()).ln_1p());
    }
    let (above, below) = (FE_F64[layer as usize - 1], FE_F64[layer as usize]);
    ((above - below) * bits.next_double() + below < (-x).exp()).then_some(x)
}

/// Exponential variate with mean 1, single precision.
#[inline]
pub fn standard_exponential_f32<B: BitSource + ?Sized>(bits: &mut B) -> f32 {
    loop {
        let r = bits.next_u32() >> 1;
        let layer = r as u8;
        let r = r >> 8;
        let x = r as f32 * WE_F32[layer as usize];
        if r < KE_F32[layer as usize] {
            return x;
        }
        if let Some(x) = exponential_edge_f32(bits, layer, x) {
            return x;
        }
    }
}

#[cold]
fn exponential_edge_f32<B: BitSource + ?Sized>(bits: &mut B, layer: u8, x: f32) -> Option<f32> {
    if layer == 0 {
        return Some(EXP_R_F32 - (-standard_uniform_f32(bits)).ln_1p());
    }
    let (above, below) = (FE_F32[layer as usize - 1], FE_F32[layer as usize]);
    ((above - below) * standard_uniform_f32(bits) + below < (-x).exp()).then_some(x)
}

/// Normal variate with mean 0 and variance 1.
#[inline]
pub fn standard_normal<B: BitSource + ?Sized>(bits: &mut B) -> f64 {
    loop {
        // From the low end: 8 bits layer, 1 bit sign, 52 bits position.
        let r = bits.next_u64();
        let layer = r as u8;
        let sign = (r >> 8) & 1;
        let position = (r >> 9) & 0x000f_ffff_ffff_ffff;
        let x = position as f64 * WI_F64[layer as usize];
        let x = f64::from_bits(x.to_bits() ^ (sign << 63));
        if position < KI_F64[layer as usize] {
            return x;
        }
        if let Some(x) = normal_edge(bits, layer, position, x) {
            return x;
        }
    }
}

#[cold]
fn normal_edge<B: BitSource + ?Sized>(
    bits: &mut B,
    layer: u8,
    position: u64,
    x: f64,
) -> Option<f64> {
    if layer == 0 {
        loop {
            let xx = -NOR_INV_R * (-bits.next_double()).ln_1p();
            let yy = -(-bits.next_double()).ln_1p();
            if yy + yy > xx * xx {
                let x = NOR_R + xx;
                return Some(if (position >> 8) & 1 != 0 { -x } else { x });
            }
        }
    }
    let (above, below) = (FI_F64[layer as usize - 1], FI_F64[layer as usize]);
    ((above - below) * bits.next_double() + below < (-0.5 * x * x).exp()).then_some(x)
}

/// Normal variate with mean 0 and variance 1, single precision.
#[inline]
pub fn standard_normal_f32<B: BitSource + ?Sized>(bits: &mut B) -> f32 {
    loop {
        // From the low end: 8 bits layer, 1 bit sign, 23 bits position.
        let r = bits.next_u32();
        let layer = r as u8;
        let sign = (r >> 8) & 1;
        let position = r >> 9;
        let x = position as f32 * WI_F32[layer as usize];
        let x = f32::from_bits(x.to_bits() ^ (sign << 31));
        if position < KI_F32[layer as usize] {
            return x;
        }
        if let Some(x) = normal_edge_f32(bits, layer, position, x) {
            return x;
        }
    }
}

#[cold]
fn normal_edge_f32<B: BitSource + ?Sized>(
    bits: &mut B,
    layer: u8,
    position: u32,
    x: f32,
) -> Option<f32> {
    if layer == 0 {
        loop {
            let xx = -NOR_INV_R_F32 * (-standard_uniform_f32(bits)).ln_1p();
            let yy = -(-standard_uniform_f32(bits)).ln_1p();
            if yy + yy > xx * xx {
                let x = NOR_R_F32 + xx;
                return Some(if (position >> 8) & 1 != 0 { -x } else { x });
            }
        }
    }
    let (above, below) = (FI_F32[layer as usize - 1], FI_F32[layer as usize]);
    // NumPy evaluates the density in double precision here.
    let density = (-0.5 * x as f64 * x as f64).exp();
    ((((above - below) * standard_uniform_f32(bits) + below) as f64) < density).then_some(x)
}

/// Fill `out` with [`standard_exponential`].
pub fn standard_exponential_fill<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = standard_exponential(bits));
}

/// Fill `out` with [`standard_exponential_f32`].
pub fn standard_exponential_fill_f32<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f32]) {
    out.iter_mut().for_each(|x| *x = standard_exponential_f32(bits));
}

/// Fill `out` with exponential variates by inversion (`method="inv"`).
pub fn standard_exponential_inv_fill<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = -(-bits.next_double()).ln_1p());
}

/// Fill `out` with single precision exponential variates by inversion.
pub fn standard_exponential_inv_fill_f32<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f32]) {
    // The logarithm is taken in double precision, as in NumPy.
    out.iter_mut().for_each(|x| *x = -(-standard_uniform_f32(bits) as f64).ln_1p() as f32);
}

/// Fill `out` with [`standard_normal`].
pub fn standard_normal_fill<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f64]) {
    out.iter_mut().for_each(|x| *x = standard_normal(bits));
}

/// Fill `out` with [`standard_normal_f32`].
pub fn standard_normal_fill_f32<B: BitSource + ?Sized>(bits: &mut B, out: &mut [f32]) {
    out.iter_mut().for_each(|x| *x = standard_normal_f32(bits));
}
