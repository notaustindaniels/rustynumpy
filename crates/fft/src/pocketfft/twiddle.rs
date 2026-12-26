//! Exact-to-the-bit twiddle factors: `sincos_2pibyn` of `fft/pocketfft/pocketfft_hdronly.h`.

use rustynumpy_core::Result;

use super::buffer::table;
use super::num::{Cmplx, Real};

/// The angle `pi / (4 n)` as pocketfft gets it on x86-64: pi and the quotient are rounded
/// to the 64-bit significand of `long double` first and to `f64` afterwards.
fn eighth_turn(n: usize) -> f64 {
    // pi * 2^62, rounded to 64 bits.
    const PI: u128 = 0xC90F_DAA2_2168_C235;
    // The quotient is `q * 2^-128`. It has at least 64 bits, because n < 2^64.
    let n = n as u128;
    let (q, rest) = ((PI << 64) / n, (PI << 64) % n);
    let shift = 64 - q.leading_zeros();
    let mut significand = q >> shift;
    if shift > 0 {
        let half = 1 << (shift - 1);
        let tail = q & ((1 << shift) - 1);
        let up = tail > half || (tail == half && (rest != 0 || significand & 1 == 1));
        significand += up as u128;
    } else {
        // `rest / n` is the part that was cut off.
        let up = 2 * rest > n || (2 * rest == n && significand & 1 == 1);
        significand += up as u128;
    }
    // Integer to float conversion rounds to nearest, ties to even.
    let exponent = shift as i32 - 128;
    significand as f64 * f64::from_bits(((1023 + exponent) as u64) << 52)
}

/// Table of `exp(2 pi i k / n)` for all `k < n` that stores only about `2 sqrt(n)` values.
///
/// The table is computed in `f64` with the `sin` and `cos` of the platform, as NumPy does,
/// so that the last bit agrees with a NumPy that uses the same C library.
pub struct SinCos2PiByN {
    n: usize,
    mask: usize,
    shift: u32,
    fine: Vec<Cmplx<f64>>,
    coarse: Vec<Cmplx<f64>>,
}

impl SinCos2PiByN {
    /// Fails with a memory error if `n` is 0 or larger than any array could be.
    pub fn new(n: usize) -> Result<Self> {
        if n == 0 || n > usize::MAX / 16 {
            return Err(super::buffer::no_memory());
        }
        let angle = eighth_turn(n);
        let nval = (n + 2) / 2;
        let mut shift = 1;
        while (1usize << shift) * (1usize << shift) < nval {
            shift += 1;
        }
        let mask = (1usize << shift) - 1;
        let one = Cmplx::new(1.0, 0.0);
        let mut fine = table(mask + 1)?;
        fine.push(one);
        fine.extend((1..=mask).map(|i| Self::calc(i, n, angle)));
        let count = (nval + mask) / (mask + 1);
        let mut coarse = table(count)?;
        coarse.push(one);
        coarse.extend((1..count).map(|i| Self::calc(i * (mask + 1), n, angle)));
        Ok(SinCos2PiByN { n, mask, shift, fine, coarse })
    }

    /// `exp(2 pi i x / n)`, with all arguments of `sin` and `cos` in the first octant.
    fn calc(x: usize, n: usize, angle: f64) -> Cmplx<f64> {
        let sincos = |k: usize| {
            let a = k as f64 * angle;
            (a.sin(), a.cos())
        };
        // `x` counts eighths of 1/n from here on; the full turn is 8 n.
        let x = 8 * x;
        let lower_half = x >= 4 * n;
        let x = if lower_half { 8 * n - x } else { x };
        let (r, i) = if x < 2 * n {
            if x < n {
                let (s, c) = sincos(x);
                (c, s)
            } else {
                sincos(2 * n - x)
            }
        } else {
            let x = x - 2 * n;
            if x < n {
                let (s, c) = sincos(x);
                (-s, c)
            } else {
                let (s, c) = sincos(2 * n - x);
                (-c, s)
            }
        };
        Cmplx::new(r, if lower_half { -i } else { i })
    }

    /// Real and imaginary part of `exp(2 pi i k / n)`. Panics unless `k <= n`.
    pub fn pair<T: Real>(&self, k: usize) -> (T, T) {
        let w = self.get(k);
        (w.r, w.i)
    }

    #[inline]
    pub(super) fn get<T: Real>(&self, k: usize) -> Cmplx<T> {
        let upper = 2 * k <= self.n;
        let k = if upper { k } else { self.n - k };
        let (a, b) = (self.fine[k & self.mask], self.coarse[k >> self.shift]);
        let r = T::of(a.r * b.r - a.i * b.i);
        let i = T::of(a.r * b.i + a.i * b.r);
        Cmplx::new(r, if upper { i } else { -i })
    }
}
