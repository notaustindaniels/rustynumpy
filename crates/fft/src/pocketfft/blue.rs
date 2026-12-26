//! Bluestein's algorithm for lengths with large prime factors: `fftblue` of
//! `fft/pocketfft/pocketfft_hdronly.h`.

use rustynumpy_core::Result;

use super::buffer::{Scratch, table};
use super::cfftp::Cfftp;
use super::num::{Cmplx, Real, Value, pairs_mut};
use super::simd::{Job, vectorized};
use super::twiddle::SinCos2PiByN;
use super::util::good_size_cmplx;

/// Plan that expresses a transform of length `n` as a convolution of a length that is easy
/// to transform.
pub struct FftBlue<T> {
    n: usize,
    n2: usize,
    plan: Cfftp<T>,
    /// The chirp `exp(i pi k^2 / n)`.
    bk: Vec<Cmplx<T>>,
    /// First half of its transform, which is symmetric.
    bkf: Vec<Cmplx<T>>,
}

impl<T: Real> FftBlue<T> {
    /// `n` must not be 0.
    pub fn new(n: usize) -> Result<Self> {
        let n2 = good_size_cmplx(2 * n - 1);
        let plan = Cfftp::new(n2)?;
        let tmp = SinCos2PiByN::new(2 * n)?;
        let mut bk = table(n)?;
        bk.push(Cmplx::new(T::ONE, T::ZERO));
        let mut coeff = 0;
        for m in 1..n {
            coeff += 2 * m - 1;
            if coeff >= 2 * n {
                coeff -= 2 * n;
            }
            bk.push(tmp.get(coeff));
        }

        // Transform the zero-padded chirp, scaled so that the convolution is normalised.
        let mut chirp = Scratch::<Cmplx<T>>::complex::<T>(n2)?;
        let mut scratch = Scratch::<Cmplx<T>>::complex::<T>(n2)?;
        let xn2 = T::ONE / T::of(n2 as f64);
        chirp[0] = bk[0].scale(xn2);
        for m in 1..n {
            let v = bk[m].scale(xn2);
            chirp[m] = v;
            chirp[n2 - m] = v;
        }
        plan.exec::<true, T>(&mut chirp, &mut scratch, T::ONE);
        let mut bkf = table(n2 / 2 + 1)?;
        bkf.extend_from_slice(&chirp[..n2 / 2 + 1]);
        Ok(FftBlue { n, n2, plan, bk, bkf })
    }

    pub(super) fn table_bytes(&self) -> usize {
        self.plan.table_bytes() + (self.bk.len() + self.bkf.len()) * size_of::<Cmplx<T>>()
    }

    /// Length of the scratch space of [`FftBlue::exec`].
    pub(super) fn scratch_len(&self) -> usize {
        2 * self.n2
    }

    /// Transform `n` complex numbers in place and multiply them by `fct`.
    pub(super) fn exec<const FWD: bool, V: Value<T>>(
        &self,
        c: &mut [Cmplx<V>],
        scratch: &mut [Cmplx<V>],
        fct: T,
    ) {
        assert!(c.len() == self.n);
        let (akf, scratch) = scratch.split_at_mut(self.n2);
        vectorized(Modulate::<FWD, V, T> { blue: self, c, akf });
        self.plan.exec::<true, V>(akf, scratch, T::ONE);
        if FWD {
            vectorized(Convolve::<false, V, T> { blue: self, akf });
        } else {
            vectorized(Convolve::<true, V, T> { blue: self, akf });
        }
        self.plan.exec::<false, V>(akf, scratch, T::ONE);
        vectorized(Demodulate::<FWD, V, T> { blue: self, c, akf, fct });
    }

    /// Length of the scratch space of [`FftBlue::exec_real`].
    pub(super) fn real_scratch_len(&self) -> usize {
        2 * (self.n + self.scratch_len())
    }

    /// Real transform of `n` numbers in place, through the complex one. Data order as in
    /// [`super::rfftp::Rfftp`].
    pub(super) fn exec_real<const FWD: bool, V: Value<T>>(
        &self,
        c: &mut [V],
        scratch: &mut [V],
        fct: T,
    ) {
        let n = self.n;
        assert!(c.len() == n);
        let (tmp, scratch) = pairs_mut(scratch).split_at_mut(n);
        // As in pocketfft, this zero is negative if `c[0]` is, and NaN if `c[0]` is not finite.
        let zero = c[0] * T::ZERO;
        if FWD {
            for m in 0..n {
                tmp[m] = Cmplx::new(c[m], zero);
            }
            self.exec::<true, V>(tmp, scratch, fct);
            c[0] = tmp[0].r;
            for m in 1..n {
                let v = tmp[m.div_ceil(2)];
                c[m] = if m % 2 == 1 { v.r } else { v.i };
            }
        } else {
            tmp[0] = Cmplx::new(c[0], zero);
            for m in 1..=n / 2 {
                let i = if 2 * m < n { c[2 * m] } else { zero };
                tmp[m] = Cmplx::new(c[2 * m - 1], i);
            }
            for m in 1..n.div_ceil(2) {
                tmp[n - m] = Cmplx::new(tmp[m].r, -tmp[m].i);
            }
            self.exec::<false, V>(tmp, scratch, fct);
            for m in 0..n {
                c[m] = tmp[m].r;
            }
        }
    }
}

/// Multiply the input by the chirp and pad it with zeros.
struct Modulate<'a, const FWD: bool, V, T> {
    blue: &'a FftBlue<T>,
    c: &'a [Cmplx<V>],
    akf: &'a mut [Cmplx<V>],
}

impl<const FWD: bool, V: Value<T>, T: Real> Job for Modulate<'_, FWD, V, T> {
    #[inline(always)]
    fn run(self) {
        let n = self.blue.n;
        let (data, padding) = self.akf.split_at_mut(n);
        for ((to, c), b) in data.iter_mut().zip(self.c).zip(&self.blue.bk) {
            *to = c.twiddle::<FWD, T>(*b);
        }
        // Not plainly zero: sign and NaN come from the data.
        padding.fill(data[0].scale(T::ZERO));
    }
}

/// Multiply by the transformed chirp (or its conjugate).
struct Convolve<'a, const CONJ: bool, V, T> {
    blue: &'a FftBlue<T>,
    akf: &'a mut [Cmplx<V>],
}

impl<const CONJ: bool, V: Value<T>, T: Real> Job for Convolve<'_, CONJ, V, T> {
    #[inline(always)]
    fn run(self) {
        let (n2, bkf, akf) = (self.blue.n2, &self.blue.bkf[..], self.akf);
        akf[0] = akf[0].twiddle::<CONJ, T>(bkf[0]);
        for m in 1..n2.div_ceil(2) {
            akf[m] = akf[m].twiddle::<CONJ, T>(bkf[m]);
            akf[n2 - m] = akf[n2 - m].twiddle::<CONJ, T>(bkf[m]);
        }
        if n2 & 1 == 0 {
            akf[n2 / 2] = akf[n2 / 2].twiddle::<CONJ, T>(bkf[n2 / 2]);
        }
    }
}

/// Multiply by the chirp again and scale.
struct Demodulate<'a, const FWD: bool, V, T> {
    blue: &'a FftBlue<T>,
    c: &'a mut [Cmplx<V>],
    akf: &'a [Cmplx<V>],
    fct: T,
}

impl<const FWD: bool, V: Value<T>, T: Real> Job for Demodulate<'_, FWD, V, T> {
    #[inline(always)]
    fn run(self) {
        for ((c, a), b) in self.c.iter_mut().zip(self.akf).zip(&self.blue.bk) {
            *c = a.twiddle::<FWD, T>(*b).scale(self.fct);
        }
    }
}
