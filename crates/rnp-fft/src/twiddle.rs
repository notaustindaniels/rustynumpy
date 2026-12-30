//! Twiddle factors `exp(2*pi*i*k/n)`.
//!
//! Ported from `sincos_2pibyn` in `numpy/fft/pocketfft/pocketfft_hdronly.h`.
//!
//! Only about `sqrt(2n)` sines and cosines are evaluated; every factor is the
//! product of one entry from each of two small tables. Both tables are kept in
//! `f64` for `f32` transforms too, as in the C++ code (`Thigh`).

use crate::float::FftFloat;
use rnp_math::{Complex, Float};

use crate::error::FftError;
use crate::scratch::vec_with_capacity;

/// `(double)(0.25L * pi / n)` as computed with x87 extended precision.
///
/// The C++ code divides in `long double` and then rounds to `double`. Rust has
/// no such type, so both roundings are done on integers. This reproduces the
/// x86-64 result on every platform.
pub(crate) fn quarter_pi_over(n: usize) -> f64 {
    /// Significand of the 80-bit value nearest to pi; `pi/4 = PI_64 * 2^-64`.
    const PI_64: u128 = 0xC90F_DAA2_2168_C235;

    /// Rounds `m` (with `sticky` set if nonzero bits follow it) to `bits`
    /// significant bits, ties to even. Returns the significand and the shift.
    fn round(m: u128, sticky: bool, bits: u32) -> (u128, u32) {
        let len = 128 - m.leading_zeros();
        if len <= bits {
            return (m, 0);
        }
        let shift = len - bits;
        let half = 1u128 << (shift - 1);
        let rest = m & ((1 << shift) - 1);
        let q = m >> shift;
        let up = rest > half || (rest == half && (sticky || q & 1 == 1));
        (q + up as u128, shift)
    }

    let n = n as u128;
    // The quotient has at least 64 significant bits for every n < 2^63.
    let numerator = PI_64 << 64;
    let (quotient, remainder) = (numerator / n, numerator % n);
    let (extended, s1) = round(quotient, remainder != 0, 64);
    let (double, s2) = round(extended, false, 53);
    let exponent = s1 as i32 + s2 as i32 - 128;
    // `double` has at most 53 bits and the result is a normal number, so both
    // the conversion and the scaling are exact.
    double as f64 * f64::from_bits(((1023 + exponent) as u64) << 52)
}

/// Generator for `exp(2*pi*i*k/n)`, `0 <= k <= n`.
pub(crate) struct SinCos2PiByN<T: FftFloat> {
    n: usize,
    mask: usize,
    shift: u32,
    v1: Vec<Complex<T::High>>,
    v2: Vec<Complex<T::High>>,
}

impl<T: FftFloat> SinCos2PiByN<T> {
    pub(crate) fn new(n: usize) -> Result<Self, FftError> {
        let ang = T::angle(n);
        let nval = (n + 2) / 2;
        let mut shift = 1;
        while (1usize << shift) * (1usize << shift) < nval {
            shift += 1;
        }
        let mask = (1usize << shift) - 1;

        let mut v1 = vec_with_capacity(mask + 1)?;
        v1.push(Complex::ONE);
        v1.extend((1..=mask).map(|i| calc(i, n, ang)));

        let len2 = (nval + mask) / (mask + 1);
        let mut v2 = vec_with_capacity(len2)?;
        v2.push(Complex::ONE);
        v2.extend((1..len2).map(|i| calc(i * (mask + 1), n, ang)));
        Ok(SinCos2PiByN {
            n,
            mask,
            shift,
            v1,
            v2,
        })
    }

    /// `exp(2*pi*i*k/n)`; `k` must not exceed `n`.
    #[inline]
    pub(crate) fn get(&self, k: usize) -> Complex<T> {
        let upper = 2 * k > self.n;
        let k = if upper { self.n - k } else { k };
        let (x1, x2) = (self.v1[k & self.mask], self.v2[k >> self.shift]);
        let re = T::from_high(x1.re * x2.re - x1.im * x2.im);
        let im = T::from_high(x1.re * x2.im + x1.im * x2.re);
        Complex {
            re,
            im: if upper { -im } else { im },
        }
    }
}

/// `exp(2*pi*i*x/n)` using only sines and cosines of angles up to `pi/4`, with
/// `ang = pi/(4n)`.
fn calc<H: Float>(x: usize, n: usize, ang: H) -> Complex<H> {
    let sin = |a: usize| (H::from_usize(a) * ang).sin();
    let cos = |a: usize| (H::from_usize(a) * ang).cos();
    let mut x = x << 3;
    if x < 4 * n {
        // first half
        if x < 2 * n {
            // first quadrant
            if x < n {
                return Complex::new(cos(x), sin(x));
            }
            return Complex::new(sin(2 * n - x), cos(2 * n - x));
        }
        // second quadrant
        x -= 2 * n;
        if x < n {
            return Complex::new(-sin(x), cos(x));
        }
        return Complex::new(-cos(2 * n - x), sin(2 * n - x));
    }
    x = 8 * n - x;
    if x < 2 * n {
        // third quadrant
        if x < n {
            return Complex::new(cos(x), -sin(x));
        }
        return Complex::new(sin(2 * n - x), -cos(2 * n - x));
    }
    // fourth quadrant
    x -= 2 * n;
    if x < n {
        return Complex::new(-sin(x), -cos(x));
    }
    Complex::new(-cos(2 * n - x), -sin(2 * n - x))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `double(0.25L*pi/n)` from gcc on x86-64, including lengths where the
    /// double rounding differs from a correctly rounded quotient.
    #[test]
    fn angle_matches_x87() {
        for &(n, bits) in ANGLES {
            assert_eq!(quarter_pi_over(n as usize).to_bits(), bits, "n = {n}");
        }
    }

    include!("../tests/data/angles.rs");
}
