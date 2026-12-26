//! Mixed-radix real transforms: `rfftp` of `fft/pocketfft/pocketfft_hdronly.h`.

use std::marker::PhantomData;

use rustynumpy_core::Result;

use super::buffer::table;
use super::cfftp::push_other_factors;
use super::num::{Columns, Real, Value};
use super::radb::{radb2, radb3, radb4, radb5, radbg};
use super::radf::{radf2, radf3, radf4, radf5, radfg};
use super::simd::{Job, use_avx2, with_avx2};
use super::twiddle::SinCos2PiByN;

struct Factor<T> {
    ip: usize,
    /// Twiddle factors `(re, im)`, `(ip - 1) * (ido - 1)` numbers; empty for the last factor.
    tw: Vec<T>,
    /// All `ip`-th roots of unity, only for factors that need the generic butterfly.
    roots: Vec<T>,
}

/// Plan for real transforms of one length, by its prime factors.
///
/// Spectra have the "halfcomplex" order `R0, R1, I1, R2, I2, ..`; the last imaginary part is
/// absent if the length is even.
pub struct Rfftp<T> {
    length: usize,
    factors: Vec<Factor<T>>,
}

/// Largest factor with its own butterfly.
const MAX_FIXED_RADIX: usize = 5;

fn factorize(mut len: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    while len.is_multiple_of(4) {
        factors.push(4);
        len >>= 2;
    }
    push_other_factors(len, &mut factors);
    factors
}

impl<T: Real> Rfftp<T> {
    /// `length` must not be 0.
    pub fn new(length: usize) -> Result<Self> {
        assert!(length > 0);
        let mut plan = Rfftp { length, factors: Vec::new() };
        if length == 1 {
            return Ok(plan);
        }
        // Get all memory before starting to compute.
        let mut l1 = 1;
        for ip in factorize(length) {
            // For the last factor `ido` is 1 and there are no twiddle factors.
            let ido = length / (l1 * ip);
            let tw = table((ip - 1) * (ido - 1))?;
            let roots = table(if ip > MAX_FIXED_RADIX { 2 * ip } else { 0 })?;
            plan.factors.push(Factor { ip, tw, roots });
            l1 *= ip;
        }
        let twiddle = SinCos2PiByN::new(length)?;
        let mut l1 = 1;
        for Factor { ip, tw, roots } in &mut plan.factors {
            let ip = *ip;
            let ido = length / (l1 * ip);
            for j in 1..ip {
                for i in 1..=(ido - 1) / 2 {
                    let w = twiddle.get::<T>(j * l1 * i);
                    tw.extend([w.r, w.i]);
                }
                // Rows of odd length have an unused last element.
                tw.resize(j * (ido - 1), T::ZERO);
            }
            if ip > MAX_FIXED_RADIX {
                roots.resize(2 * ip, T::ZERO);
                roots[0] = T::ONE;
                for i in 1..=(ip - 1) / 2 {
                    let w = twiddle.get::<T>(i * (length / ip));
                    let ic = ip - i;
                    (roots[2 * i], roots[2 * i + 1]) = (w.r, w.i);
                    (roots[2 * ic], roots[2 * ic + 1]) = (w.r, -w.i);
                }
            }
            l1 *= ip;
        }
        Ok(plan)
    }

    pub(super) fn table_bytes(&self) -> usize {
        self.factors.iter().map(|f| f.tw.len() + f.roots.len()).sum::<usize>() * size_of::<T>()
    }

    /// Transform `c` in place and multiply it by `fct`: real data to a spectrum if `FWD`,
    /// otherwise the reverse.
    ///
    /// `c` and `scratch` must have the length of the plan.
    pub(super) fn exec<const FWD: bool, V: Value<T>>(
        &self,
        c: &mut [V],
        scratch: &mut [V],
        fct: T,
    ) {
        struct Exec<'a, const FWD: bool, W, V, T> {
            plan: &'a Rfftp<T>,
            c: &'a mut [V],
            scratch: &'a mut [V],
            fct: T,
            columns: PhantomData<W>,
        }
        impl<const FWD: bool, W: Columns<T, V>, V: Value<T>, T: Real> Job for Exec<'_, FWD, W, V, T> {
            #[inline(always)]
            fn run(self) {
                self.plan.run::<FWD, W, V>(self.c, self.scratch, self.fct)
            }
        }
        let plan = self;
        if use_avx2() {
            let columns = PhantomData::<V::Columns>;
            // SAFETY: AVX2 is available.
            unsafe { with_avx2(Exec::<FWD, _, V, T> { plan, c, scratch, fct, columns }) }
        } else {
            let columns = PhantomData::<V>;
            Exec::<FWD, _, V, T> { plan, c, scratch, fct, columns }.run()
        }
    }

    /// `W` holds the columns that are processed at once.
    #[inline(always)]
    fn run<const FWD: bool, W: Columns<T, V>, V: Value<T>>(
        &self,
        c: &mut [V],
        scratch: &mut [V],
        fct: T,
    ) {
        assert!(c.len() == self.length && scratch.len() == self.length);
        if self.length == 1 {
            c[0] = c[0] * fct;
            return;
        }
        // The data is in `p1`; `swapped` says whether that is `scratch`.
        let (mut p1, mut p2, mut swapped) = (&mut *c, scratch, false);
        if FWD {
            let mut l1 = self.length;
            for Factor { ip, tw, roots } in self.factors.iter().rev() {
                let ip = *ip;
                let ido = self.length / l1;
                l1 /= ip;
                debug_assert!(tw.len() == (ip - 1) * (ido - 1));
                // SAFETY: `ido * ip * l1` is the length of both slices, `new` made
                // `(ip - 1) * (ido - 1)` twiddle numbers, and `ido` is odd for odd factors
                // because these come after the even ones.
                unsafe {
                    match ip {
                        2 => radf2::<W, V, T>(ido, l1, p1, p2, tw),
                        3 => radf3::<W, V, T>(ido, l1, p1, p2, tw),
                        4 => radf4::<W, V, T>(ido, l1, p1, p2, tw),
                        5 => radf5::<W, V, T>(ido, l1, p1, p2, tw),
                        _ => radfg(ido, ip, l1, p1, p2, tw, roots),
                    }
                }
                // The generic butterfly leaves its result in its input.
                if ip <= MAX_FIXED_RADIX {
                    std::mem::swap(&mut p1, &mut p2);
                    swapped = !swapped;
                }
            }
        } else {
            let mut l1 = 1;
            for Factor { ip, tw, roots } in &self.factors {
                let ip = *ip;
                let ido = self.length / (ip * l1);
                debug_assert!(tw.len() == (ip - 1) * (ido - 1));
                // SAFETY: as above.
                unsafe {
                    match ip {
                        2 => radb2::<W, V, T>(ido, l1, p1, p2, tw),
                        3 => radb3::<W, V, T>(ido, l1, p1, p2, tw),
                        4 => radb4::<W, V, T>(ido, l1, p1, p2, tw),
                        5 => radb5::<W, V, T>(ido, l1, p1, p2, tw),
                        _ => radbg(ido, ip, l1, p1, p2, tw, roots),
                    }
                }
                std::mem::swap(&mut p1, &mut p2);
                swapped = !swapped;
                l1 *= ip;
            }
        }
        if swapped {
            // Now `p1` is the scratch space and `p2` is `c`.
            if fct != T::ONE {
                for (to, from) in p2.iter_mut().zip(p1.iter()) {
                    *to = *from * fct;
                }
            } else {
                p2.copy_from_slice(p1);
            }
        } else if fct != T::ONE {
            for v in p1 {
                *v = *v * fct;
            }
        }
    }
}
