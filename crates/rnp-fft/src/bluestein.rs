//! Transforms of lengths with large prime factors (Bluestein's algorithm).
//!
//! Ported from `class fftblue` in `numpy/fft/pocketfft/pocketfft_hdronly.h`.

use core::ptr::copy_nonoverlapping;

use rnp_math::Complex;

use crate::cfftp::Cfftp;
use crate::error::FftError;
use crate::float::FftFloat;
use crate::scratch::vec_with_capacity;
use crate::simd::{CVec, Elem, Isa, Kernel, Mode, Span, for_span};
use crate::twiddle::SinCos2PiByN;
use crate::util::good_size_cmplx;

/// Plan that turns a transform of length `n` into a convolution of the
/// convenient length `n2`.
pub(crate) struct Fftblue<F> {
    n: usize,
    n2: usize,
    plan: Cfftp<F>,
    /// The chirp `exp(i*pi*m^2/n)`, `n` values.
    bk: Vec<Complex<F>>,
    /// Transform of the zero-padded chirp, `n2/2 + 1` values. The rest follows
    /// from symmetry. Includes the normalisation.
    bkf: Vec<Complex<F>>,
}

impl<F: FftFloat> Fftblue<F> {
    /// Plans a transform; `n` must not be zero.
    pub(crate) fn new(n: usize) -> Result<Fftblue<F>, FftError> {
        debug_assert!(n > 0);
        let n2 = good_size_cmplx(n * 2 - 1);
        let plan = Cfftp::new(n2)?;

        // initialize b_k
        let tmp = SinCos2PiByN::<F>::new(2 * n)?;
        let mut bk = vec_with_capacity(n)?;
        bk.push(Complex::ONE);
        let mut coeff = 0;
        for m in 1..n {
            coeff += 2 * m - 1;
            if coeff >= 2 * n {
                coeff -= 2 * n;
            }
            bk.push(tmp.get(coeff));
        }

        // initialize the zero-padded, Fourier transformed b_k. Add normalisation.
        let xn2 = F::ONE / F::from_usize(n2);
        let mut tbkf: Vec<Complex<F>> = vec_with_capacity(n2)?;
        tbkf.extend(bk.iter().map(|b| b.scale(xn2)));
        tbkf.resize(n2, Complex::ZERO);
        for m in 1..n {
            tbkf[n2 - m] = tbkf[m];
        }
        let mut other: Vec<Complex<F>> = vec_with_capacity(n2)?;
        other.resize(n2, Complex::ZERO);
        // SAFETY: both buffers hold `n2` numbers and `One0` needs no CPU features.
        let result = unsafe {
            let (p1, p2) = (tbkf.as_mut_ptr().cast(), other.as_mut_ptr().cast());
            plan.passes::<F::One0, true>(1, p1, p2)
        };
        let result = if result == tbkf.as_mut_ptr().cast() {
            &tbkf
        } else {
            &other
        };
        let mut bkf = vec_with_capacity(n2 / 2 + 1)?;
        bkf.extend_from_slice(&result[..n2 / 2 + 1]);
        Ok(Fftblue {
            n,
            n2,
            plan,
            bk,
            bkf,
        })
    }

    /// Bytes of heap memory held.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.plan.heap_bytes()
            + (self.bk.capacity() + self.bkf.capacity()) * size_of::<Complex<F>>()
    }

    /// Elements of work space needed by [`Fftblue::fft`].
    pub(crate) fn work_len(&self) -> usize {
        4 * self.n2
    }

    /// Transforms the `n` complex numbers at `c` in place, without scaling.
    /// Returns `c`.
    ///
    /// # Safety
    /// `c` must be valid for `2 * n` elements and `work`, which must not overlap
    /// it, for `work_len()`. The CPU must support `M::Isa`.
    pub(crate) unsafe fn fft<M: Mode<F>, const FWD: bool>(
        &self,
        c: *mut M::E,
        work: *mut M::E,
    ) -> *mut M::E {
        // SAFETY: the buffers are as large as the kernels need.
        unsafe {
            let bk = self.bk.as_ptr().cast();
            // initialize a_k and FFT it
            let (p1, p2) = (work, work.add(2 * self.n2));
            M::Isa::call(ChirpIn::<F, M, FWD> {
                n: self.n,
                n2: self.n2,
                c,
                bk,
                akf: p1,
            });
            let akf = self.plan.passes::<M, true>(1, p1, p2);
            let other = if akf == p1 { p2 } else { p1 };
            // do the convolution
            let bkf = self.bkf.as_ptr().cast();
            if FWD {
                M::Isa::call(Convolve::<F, M, false> {
                    n2: self.n2,
                    akf,
                    bkf,
                });
            } else {
                M::Isa::call(Convolve::<F, M, true> {
                    n2: self.n2,
                    akf,
                    bkf,
                });
            }
            // inverse FFT
            let akf = self.plan.passes::<M, false>(1, akf, other);
            // multiply by b_k
            M::Isa::call(ChirpOut::<F, M, FWD> {
                n: self.n,
                akf,
                bk,
                c,
            });
        }
        c
    }

    /// Transforms the `n` real numbers at `c`, without scaling: from real data
    /// to a spectrum in FFTPACK order, or back. Returns where the result is.
    ///
    /// # Safety
    /// `c` must be valid for `n` elements and `work`, which must not overlap it,
    /// for `2 * n + work_len()`. The CPU must support `M::Isa`.
    pub(crate) unsafe fn fft_real<M: Mode<F>>(
        &self,
        c: *mut M::E,
        work: *mut M::E,
        forward: bool,
    ) -> *mut M::E {
        let n = self.n;
        let (tmp, work) = (work, work.wrapping_add(2 * n));
        // SAFETY: `tmp` holds `n` complex numbers and `c` holds `n` real ones.
        unsafe {
            // Zero unless the first number is not finite; then everything
            // becomes NaN, as in the C++ code.
            let zero = (*c).scale(F::ZERO);
            if forward {
                for m in 0..n {
                    *tmp.add(2 * m) = *c.add(m);
                    *tmp.add(2 * m + 1) = zero;
                }
                self.fft::<M, true>(tmp, work);
                // The spectrum is all there, once r0 has moved next to r1.
                *tmp.add(1) = *tmp;
                tmp.add(1)
            } else {
                *tmp = *c;
                *tmp.add(1) = zero;
                copy_nonoverlapping(c.add(1), tmp.add(2), n - 1);
                if n & 1 == 0 {
                    *tmp.add(n + 1) = zero;
                }
                for m in 1..n.div_ceil(2) {
                    *tmp.add(2 * (n - m)) = *tmp.add(2 * m);
                    *tmp.add(2 * (n - m) + 1) = (*tmp.add(2 * m + 1)).neg();
                }
                self.fft::<M, false>(tmp, work);
                for m in 0..n {
                    *c.add(m) = *tmp.add(2 * m);
                }
                c
            }
        }
    }
}

/// `akf[m] = c[m] * bk[m]`, padded with zeros.
struct ChirpIn<F, M: Mode<F>, const FWD: bool> {
    n: usize,
    n2: usize,
    c: *const M::E,
    bk: *const F,
    akf: *mut M::E,
}

impl<F: FftFloat, M: Mode<F>, const FWD: bool> Kernel for ChirpIn<F, M, FWD> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { n, n2, c, bk, akf } = self;
        // SAFETY: the caller provides `n` and `n2 >= n` complex numbers.
        unsafe {
            for_span::<F, M, _>(
                0,
                n,
                Chirp::<F, M::E, FWD> {
                    src: c,
                    bk,
                    dst: akf,
                },
            );
            // Zero unless the first number is not finite; then everything
            // becomes NaN, as in the C++ code.
            let zero = [(*akf).scale(F::ZERO), (*akf.add(1)).scale(F::ZERO)];
            for m in n..n2 {
                *akf.add(2 * m) = zero[0];
                *akf.add(2 * m + 1) = zero[1];
            }
        }
    }
}

/// `c[m] = akf[m] * bk[m]`
struct ChirpOut<F, M: Mode<F>, const FWD: bool> {
    n: usize,
    akf: *const M::E,
    bk: *const F,
    c: *mut M::E,
}

impl<F: FftFloat, M: Mode<F>, const FWD: bool> Kernel for ChirpOut<F, M, FWD> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { n, akf, bk, c } = self;
        // SAFETY: the caller provides `n` complex numbers.
        unsafe {
            for_span::<F, M, _>(
                0,
                n,
                Chirp::<F, M::E, FWD> {
                    src: akf,
                    bk,
                    dst: c,
                },
            )
        }
    }
}

/// `dst[m] = src[m] * bk[m]`
struct Chirp<F, E, const FWD: bool> {
    src: *const E,
    bk: *const F,
    dst: *mut E,
}

impl<F: FftFloat, E: Elem<F>, const FWD: bool> Span<F> for Chirp<F, E, FWD> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, m: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let bk = V::load_tw(self.bk.add(2 * m));
            V::load(self.src.add(2 * m))
                .mul_tw::<FWD>(bk)
                .store(self.dst.add(2 * m));
        }
    }
}

/// `akf[m] *= bkf[m]`, where `bkf` is symmetric and only half of it stored.
struct Convolve<F, M: Mode<F>, const FWD: bool> {
    n2: usize,
    akf: *mut M::E,
    bkf: *const F,
}

impl<F: FftFloat, M: Mode<F>, const FWD: bool> Kernel for Convolve<F, M, FWD> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let Self { n2, akf, bkf } = self;
        // SAFETY: `akf` holds `n2` numbers and `bkf` `n2 / 2 + 1`.
        unsafe {
            let single = Chirp::<F, M::E, FWD> {
                src: akf,
                bk: bkf,
                dst: akf,
            };
            single.step::<M::O>(0);
            for_span::<F, M, _>(
                1,
                n2.div_ceil(2),
                ConvolvePair::<F, M::E, FWD> { n2, akf, bkf },
            );
            if n2 & 1 == 0 {
                single.step::<M::O>(n2 / 2);
            }
        }
    }
}

struct ConvolvePair<F, E, const FWD: bool> {
    n2: usize,
    akf: *mut E,
    bkf: *const F,
}

impl<F: FftFloat, E: Elem<F>, const FWD: bool> Span<F> for ConvolvePair<F, E, FWD> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, m: usize) {
        // SAFETY: `0 < m` and `m + SLOTS <= n2.div_ceil(2)`, so both groups of
        // numbers lie inside the array and do not overlap.
        unsafe {
            let bkf = V::load_tw(self.bkf.add(2 * m));
            let up = self.akf.add(2 * m);
            V::load(up).mul_tw::<FWD>(bkf).store(up);
            let down = self.akf.add(2 * (self.n2 - m));
            V::load_rev(down).mul_tw::<FWD>(bkf).store_rev(down);
        }
    }
}
