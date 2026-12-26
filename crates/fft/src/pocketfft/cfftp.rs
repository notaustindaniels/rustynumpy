//! Mixed-radix complex transforms: `cfftp` of `fft/pocketfft/pocketfft_hdronly.h`.

use std::marker::PhantomData;

use rustynumpy_core::Result;

use super::buffer::table;
use super::num::{Cmplx, Columns, Real, Value, pm};
use super::radix::{Radix2, Radix3, Radix4, Radix5, Radix7, Radix8, Radix11, pass};
use super::simd::{Job, use_avx2, with_avx2};
use super::twiddle::SinCos2PiByN;

struct Factor<T> {
    ip: usize,
    /// Twiddle factors, `(ip - 1) * (ido - 1)`.
    tw: Vec<Cmplx<T>>,
    /// All `ip`-th roots of unity, only for factors that need the generic butterfly.
    roots: Vec<Cmplx<T>>,
}

/// Plan for complex transforms of one length, by its prime factors.
pub struct Cfftp<T> {
    length: usize,
    factors: Vec<Factor<T>>,
}

/// Largest factor with its own butterfly.
const MAX_FIXED_RADIX: usize = 11;

fn factorize(mut len: usize) -> Vec<usize> {
    let mut factors = Vec::new();
    while len & 7 == 0 {
        factors.push(8);
        len >>= 3;
    }
    while len & 3 == 0 {
        factors.push(4);
        len >>= 2;
    }
    push_other_factors(len, &mut factors);
    factors
}

/// Append a single factor of two, which has to come first, and all odd factors.
pub(super) fn push_other_factors(mut len: usize, factors: &mut Vec<usize>) {
    if len & 1 == 0 {
        len >>= 1;
        factors.push(2);
        let last = factors.len() - 1;
        factors.swap(0, last);
    }
    let mut divisor = 3;
    while divisor <= len / divisor {
        while len.is_multiple_of(divisor) {
            factors.push(divisor);
            len /= divisor;
        }
        divisor += 2;
    }
    if len > 1 {
        factors.push(len);
    }
}

impl<T: Real> Cfftp<T> {
    /// `length` must not be 0.
    pub fn new(length: usize) -> Result<Self> {
        assert!(length > 0);
        let mut plan = Cfftp { length, factors: Vec::new() };
        if length == 1 {
            return Ok(plan);
        }
        // Get all memory before starting to compute.
        let mut l1 = 1;
        for ip in factorize(length) {
            let ido = length / (l1 * ip);
            let tw = table((ip - 1) * (ido - 1))?;
            let roots = table(if ip > MAX_FIXED_RADIX { ip } else { 0 })?;
            plan.factors.push(Factor { ip, tw, roots });
            l1 *= ip;
        }
        let twiddle = SinCos2PiByN::new(length)?;
        let mut l1 = 1;
        for Factor { ip, tw, roots } in &mut plan.factors {
            let ip = *ip;
            let ido = length / (l1 * ip);
            for j in 1..ip {
                tw.extend((1..ido).map(|i| twiddle.get(j * l1 * i)));
            }
            if ip > MAX_FIXED_RADIX {
                roots.extend((0..ip).map(|j| twiddle.get(j * l1 * ido)));
            }
            l1 *= ip;
        }
        Ok(plan)
    }

    pub(super) fn table_bytes(&self) -> usize {
        self.factors.iter().map(|f| f.tw.len() + f.roots.len()).sum::<usize>()
            * size_of::<Cmplx<T>>()
    }

    /// Transform `c` in place and multiply it by `fct`.
    ///
    /// `c` and `scratch` must have the length of the plan.
    pub(super) fn exec<const FWD: bool, V: Value<T>>(
        &self,
        c: &mut [Cmplx<V>],
        scratch: &mut [Cmplx<V>],
        fct: T,
    ) {
        struct Exec<'a, const FWD: bool, W, V, T> {
            plan: &'a Cfftp<T>,
            c: &'a mut [Cmplx<V>],
            scratch: &'a mut [Cmplx<V>],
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
        c: &mut [Cmplx<V>],
        scratch: &mut [Cmplx<V>],
        fct: T,
    ) {
        assert!(c.len() == self.length && scratch.len() == self.length);
        if self.length == 1 {
            c[0] = c[0].scale(fct);
            return;
        }
        let mut l1 = 1;
        // The data is in `p1`; `swapped` says whether that is `scratch`.
        let (mut p1, mut p2, mut swapped) = (&mut *c, scratch, false);
        for factor in &self.factors {
            let ip = factor.ip;
            let ido = self.length / (l1 * ip);
            let tw = &factor.tw[..];
            debug_assert!(tw.len() == (ip - 1) * (ido - 1));
            // SAFETY: `ido * ip * l1` is the length of both slices, and `new` made
            // `(ip - 1) * (ido - 1)` twiddle factors.
            unsafe {
                match ip {
                    2 => pass::<FWD, 2, Radix2, W, V, T>(ido, l1, p1, p2, tw),
                    3 => pass::<FWD, 3, Radix3, W, V, T>(ido, l1, p1, p2, tw),
                    4 => pass::<FWD, 4, Radix4, W, V, T>(ido, l1, p1, p2, tw),
                    5 => pass::<FWD, 5, Radix5, W, V, T>(ido, l1, p1, p2, tw),
                    7 => pass::<FWD, 7, Radix7, W, V, T>(ido, l1, p1, p2, tw),
                    8 => pass::<FWD, 8, Radix8, W, V, T>(ido, l1, p1, p2, tw),
                    11 => pass::<FWD, 11, Radix11, W, V, T>(ido, l1, p1, p2, tw),
                    _ => pass_generic::<FWD, V, T>(ido, ip, l1, p1, p2, tw, &factor.roots),
                }
            }
            // The generic pass leaves its result in its input.
            if ip <= MAX_FIXED_RADIX {
                std::mem::swap(&mut p1, &mut p2);
                swapped = !swapped;
            }
            l1 *= ip;
        }
        if swapped {
            // Now `p1` is the scratch space and `p2` is `c`.
            if fct != T::ONE {
                for (to, from) in p2.iter_mut().zip(p1.iter()) {
                    *to = from.scale(fct);
                }
            } else {
                p2.copy_from_slice(p1);
            }
        } else if fct != T::ONE {
            for v in p1 {
                *v = v.scale(fct);
            }
        }
    }
}

/// Butterfly for any odd prime factor `ip > 11` (`passg`). The result is left in `cc`.
#[inline(always)]
fn pass_generic<const FWD: bool, V: Value<T>, T: Real>(
    ido: usize,
    ip: usize,
    l1: usize,
    cc: &mut [Cmplx<V>],
    ch: &mut [Cmplx<V>],
    wa: &[Cmplx<T>],
    roots: &[Cmplx<T>],
) {
    let ipph = ip.div_ceil(2);
    let idl1 = ido * l1;
    assert!(ip >= 5 && cc.len() == ip * idl1 && ch.len() == ip * idl1 && roots.len() == ip);
    let wal = |i: usize| {
        let w = roots[i];
        Cmplx::new(w.r, if FWD { -w.i } else { w.i })
    };

    for k in 0..l1 {
        ch[ido * k..][..ido].copy_from_slice(&cc[ido * ip * k..][..ido]);
    }
    for j in 1..ipph {
        let jc = ip - j;
        let (low, high) = ch.split_at_mut(idl1 * jc);
        for k in 0..l1 {
            let (plus, minus) =
                (&mut low[ido * (k + l1 * j)..][..ido], &mut high[ido * k..][..ido]);
            let (a, b) = (&cc[ido * (j + ip * k)..][..ido], &cc[ido * (jc + ip * k)..][..ido]);
            for i in 0..ido {
                (plus[i], minus[i]) = pm(a[i], b[i]);
            }
        }
    }
    for ik in 0..idl1 {
        let mut sum = ch[ik];
        for j in 1..ipph {
            sum = sum + ch[ik + idl1 * j];
        }
        cc[ik] = sum;
    }
    let column = |j: usize| &ch[idl1 * j..][..idl1];
    for l in 1..ipph {
        let lc = ip - l;
        let (low, high) = cc.split_at_mut(idl1 * lc);
        let (even, odd) = (&mut low[idl1 * l..][..idl1], &mut high[..idl1]);
        {
            let (w1, w2) = (wal(l), wal(2 * l));
            let (h0, h1, h2) = (column(0), column(1), column(2));
            let (g1, g2) = (column(ip - 1), column(ip - 2));
            for ik in 0..idl1 {
                even[ik] = Cmplx::new(
                    h0[ik].r + h1[ik].r * w1.r + h2[ik].r * w2.r,
                    h0[ik].i + h1[ik].i * w1.r + h2[ik].i * w2.r,
                );
                odd[ik] = Cmplx::new(
                    g1[ik].i * -w1.i - g2[ik].i * w2.i,
                    g1[ik].r * w1.i + g2[ik].r * w2.i,
                );
            }
        }
        let mut iwal = 2 * l;
        let mut next = || {
            iwal += l;
            if iwal > ip {
                iwal -= ip;
            }
            wal(iwal)
        };
        let mut j = 3;
        while j < ipph - 1 {
            let (w1, w2) = (next(), next());
            let (h1, h2) = (column(j), column(j + 1));
            let (g1, g2) = (column(ip - j), column(ip - j - 1));
            for ik in 0..idl1 {
                even[ik].r = even[ik].r + (h1[ik].r * w1.r + h2[ik].r * w2.r);
                even[ik].i = even[ik].i + (h1[ik].i * w1.r + h2[ik].i * w2.r);
                odd[ik].r = odd[ik].r - (g1[ik].i * w1.i + g2[ik].i * w2.i);
                odd[ik].i = odd[ik].i + (g1[ik].r * w1.i + g2[ik].r * w2.i);
            }
            j += 2;
        }
        if j < ipph {
            let w = next();
            let (h, g) = (column(j), column(ip - j));
            for ik in 0..idl1 {
                even[ik].r = even[ik].r + h[ik].r * w.r;
                even[ik].i = even[ik].i + h[ik].i * w.r;
                odd[ik].r = odd[ik].r - g[ik].i * w.i;
                odd[ik].i = odd[ik].i + g[ik].r * w.i;
            }
        }
    }

    for j in 1..ipph {
        let jc = ip - j;
        let (low, high) = cc.split_at_mut(idl1 * jc);
        let (even, odd) = (&mut low[idl1 * j..][..idl1], &mut high[..idl1]);
        if ido == 1 {
            for ik in 0..idl1 {
                (even[ik], odd[ik]) = pm(even[ik], odd[ik]);
            }
            continue;
        }
        let w1 = &wa[(j - 1) * (ido - 1)..][..ido - 1];
        let w2 = &wa[(jc - 1) * (ido - 1)..][..ido - 1];
        for k in 0..l1 {
            let (a, b) = (&mut even[ido * k..][..ido], &mut odd[ido * k..][..ido]);
            (a[0], b[0]) = pm(a[0], b[0]);
            for i in 1..ido {
                let (x1, x2) = pm(a[i], b[i]);
                a[i] = x1.twiddle::<FWD, T>(w1[i - 1]);
                b[i] = x2.twiddle::<FWD, T>(w2[i - 1]);
            }
        }
    }
}
