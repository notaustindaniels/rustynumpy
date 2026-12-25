//! Complex transforms by mixed-radix passes.
//!
//! Ported from `class cfftp` in `numpy/fft/pocketfft/pocketfft_hdronly.h`, with
//! hard-coded passes for the radices 2, 3, 4, 5, 7, 8 and 11 and a generic one.
//!
//! Index conventions follow the C++ code: a pass of radix `R` reads
//! `CC(i, b, k) = cc[i + ido * (b + R * k)]`, writes
//! `CH(i, k, c) = ch[i + ido * (k + l1 * c)]`, and `WA(x, i)` are its twiddle
//! factors. The C++ code always runs through `i` inside `k`, one number at a
//! time. Here either loop is vectorised, whichever is long enough; the numbers
//! are independent of each other, so the order does not matter.

use core::array::from_fn;
use core::marker::PhantomData;
use core::ptr::copy_nonoverlapping;

use rnp_math::Complex;

use crate::error::FftError;
use crate::float::FftFloat;
use crate::scratch::vec_with_capacity;
use crate::simd::{CVec, Elem, Isa, Kernel, Mode, Span, for_span};
use crate::twiddle::SinCos2PiByN;

struct Factor {
    /// Radix of the pass.
    fct: usize,
    /// Offset of the twiddle factors in `Cfftp::mem`.
    tw: usize,
    /// Offset of the roots of unity needed by the generic pass.
    tws: usize,
}

/// Plan for a complex transform by mixed-radix passes.
pub(crate) struct Cfftp<F> {
    length: usize,
    mem: Vec<Complex<F>>,
    fact: Vec<Factor>,
}

/// Radices of the passes, in the order they are executed.
fn factorize(length: usize) -> Vec<usize> {
    let mut fact = Vec::new();
    let mut len = length;
    while len & 7 == 0 {
        fact.push(8);
        len >>= 3;
    }
    while len & 3 == 0 {
        fact.push(4);
        len >>= 2;
    }
    if len & 1 == 0 {
        len >>= 1;
        // factor 2 should be at the front of the factor list
        fact.push(2);
        let last = fact.len() - 1;
        fact.swap(0, last);
    }
    push_odd_factors(&mut fact, len);
    fact
}

/// Appends the prime factors of the odd number `len` in ascending order.
pub(crate) fn push_odd_factors(fact: &mut Vec<usize>, mut len: usize) {
    let mut divisor = 3;
    while divisor * divisor <= len {
        while len.is_multiple_of(divisor) {
            fact.push(divisor);
            len /= divisor;
        }
        divisor += 2;
    }
    if len > 1 {
        fact.push(len);
    }
}

impl<F: FftFloat> Cfftp<F> {
    /// Plans a transform; `length` must not be zero.
    pub(crate) fn new(length: usize) -> Result<Cfftp<F>, FftError> {
        debug_assert!(length > 0);
        if length == 1 {
            return Ok(Cfftp { length, mem: Vec::new(), fact: Vec::new() });
        }
        let radices = factorize(length);

        let mut twsize = 0;
        let mut l1 = 1;
        for &ip in &radices {
            let ido = length / (l1 * ip);
            twsize += (ip - 1) * (ido - 1) + if ip > 11 { ip } else { 0 };
            l1 *= ip;
        }

        let twiddle = SinCos2PiByN::new(length)?;
        let mut mem = vec_with_capacity(twsize)?;
        let mut fact = Vec::with_capacity(radices.len());
        let mut l1 = 1;
        for ip in radices {
            let ido = length / (l1 * ip);
            let tw = mem.len();
            for j in 1..ip {
                mem.extend((1..ido).map(|i| twiddle.get::<F>(j * l1 * i)));
            }
            let tws = mem.len();
            if ip > 11 {
                mem.extend((0..ip).map(|j| twiddle.get::<F>(j * l1 * ido)));
            }
            fact.push(Factor { fct: ip, tw, tws });
            l1 *= ip;
        }
        debug_assert_eq!(mem.len(), twsize);
        Ok(Cfftp { length, mem, fact })
    }

    /// Bytes of heap memory held.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.mem.capacity() * size_of::<Complex<F>>()
            + self.fact.capacity() * size_of::<Factor>()
    }

    /// Whether [`Cfftp::passes`] leaves the result in its second buffer.
    pub(crate) fn result_in_second(&self) -> bool {
        // The generic pass leaves its result where its input was.
        self.fact.iter().filter(|f| has_pass(f.fct)).count() % 2 == 1
    }

    /// Runs all passes without normalisation on the data in `p1`. Returns where
    /// the result is: `p1` or `p2`. The other buffer holds garbage afterwards.
    ///
    /// # Safety
    /// `p1` and `p2` must not overlap and be valid for `2 * length` elements.
    /// The CPU must support `M::Isa`.
    pub(crate) unsafe fn passes<M: Mode<F>, const FWD: bool>(
        &self,
        mut p1: *mut M::E,
        mut p2: *mut M::E,
    ) -> *mut M::E {
        let mut l1 = 1;
        for f in &self.fact {
            let ip = f.fct;
            let l2 = ip * l1;
            let ido = self.length / l2;
            let wa = self.mem[f.tw..].as_ptr().cast::<F>();
            macro_rules! pass {
                ($radix:ident, $r:literal) => {
                    Pass::<F, M, $radix, $r, FWD> { ido, l1, cc: p1, ch: p2, wa, _radix: PhantomData }
                };
            }
            // SAFETY: the caller vouches for the buffers and the CPU, and the
            // plan holds the twiddle factors of each pass.
            unsafe {
                match ip {
                    2 => M::Isa::call(pass!(Radix2, 2)),
                    3 => M::Isa::call(pass!(Radix3, 3)),
                    4 => M::Isa::call(pass!(Radix4, 4)),
                    5 => M::Isa::call(pass!(Radix5, 5)),
                    7 => M::Isa::call(pass!(Radix7, 7)),
                    8 => M::Isa::call(pass!(Radix8, 8)),
                    11 => M::Isa::call(pass!(Radix11, 11)),
                    _ => {
                        let csarr = self.mem[f.tws..].as_ptr().cast::<F>();
                        M::Isa::call(GenericPass::<F, M, FWD> { ido, ip, l1, cc: p1, ch: p2, wa, csarr });
                        core::mem::swap(&mut p1, &mut p2);
                    }
                }
            }
            core::mem::swap(&mut p1, &mut p2);
            l1 = l2;
        }
        p1
    }
}

/// Whether there is a hard-coded pass for this radix.
fn has_pass(ip: usize) -> bool {
    matches!(ip, 2 | 3 | 4 | 5 | 7 | 8 | 11)
}

/// A transform of `R` points, applied to every slot of the registers.
trait Butterfly<F, const R: usize> {
    fn run<V: CVec<F>, const FWD: bool>(x: [V; R]) -> [V; R];
}

/// Sine of a twiddle factor for the given direction.
#[inline(always)]
fn sine<F: FftFloat, const FWD: bool>(s: F) -> F {
    if FWD { -s } else { s }
}

struct Radix2;
impl<F: FftFloat> Butterfly<F, 2> for Radix2 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([c0, c1]: [V; 2]) -> [V; 2] {
        [c0.add(c1), c0.sub(c1)]
    }
}

struct Radix3;
impl<F: FftFloat> Butterfly<F, 3> for Radix3 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([t0, c1, c2]: [V; 3]) -> [V; 3] {
        let (t1, t2) = (c1.add(c2), c1.sub(c2));
        let ca = t0.add(t1.scale(-F::HALF));
        let cb = t2.scale(sine::<F, FWD>(F::TW3I)).rot90();
        [t0.add(t1), ca.add(cb), ca.sub(cb)]
    }
}

struct Radix4;
impl<F: FftFloat> Butterfly<F, 4> for Radix4 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([c0, c1, c2, c3]: [V; 4]) -> [V; 4] {
        let (t2, t1) = (c0.add(c2), c0.sub(c2));
        let (t3, t4) = (c1.add(c3), c1.sub(c3).rotx90::<FWD>());
        [t2.add(t3), t1.add(t4), t2.sub(t3), t1.sub(t4)]
    }
}

struct Radix5;
impl<F: FftFloat> Butterfly<F, 5> for Radix5 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([t0, c1, c2, c3, c4]: [V; 5]) -> [V; 5] {
        let [(tw1r, s1), (tw2r, s2)] = F::TW5;
        let (tw1i, tw2i) = (sine::<F, FWD>(s1), sine::<F, FWD>(s2));
        let (t1, t4) = (c1.add(c4), c1.sub(c4));
        let (t2, t3) = (c2.add(c3), c2.sub(c3));
        let step = |xr: [F; 2], xi: [F; 2]| {
            let ca = t0.add(t1.scale(xr[0])).add(t2.scale(xr[1]));
            let cb = t4.scale(xi[0]).add(t3.scale(xi[1])).rot90();
            (ca.add(cb), ca.sub(cb))
        };
        let (y1, y4) = step([tw1r, tw2r], [tw1i, tw2i]);
        let (y2, y3) = step([tw2r, tw1r], [tw2i, -tw1i]);
        [t0.add(t1).add(t2), y1, y2, y3, y4]
    }
}

struct Radix7;
impl<F: FftFloat> Butterfly<F, 7> for Radix7 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([t1, c1, c2, c3, c4, c5, c6]: [V; 7]) -> [V; 7] {
        let [(tw1r, s1), (tw2r, s2), (tw3r, s3)] = F::TW7;
        let tw1i = sine::<F, FWD>(s1);
        let tw2i = sine::<F, FWD>(s2);
        let tw3i = sine::<F, FWD>(s3);
        let (t2, t7) = (c1.add(c6), c1.sub(c6));
        let (t3, t6) = (c2.add(c5), c2.sub(c5));
        let (t4, t5) = (c3.add(c4), c3.sub(c4));
        let step = |xr: [F; 3], xi: [F; 3]| {
            let ca = t1.add(t2.scale(xr[0])).add(t3.scale(xr[1])).add(t4.scale(xr[2]));
            let cb = t7.scale(xi[0]).add(t6.scale(xi[1])).add(t5.scale(xi[2])).rot90();
            (ca.add(cb), ca.sub(cb))
        };
        let (y1, y6) = step([tw1r, tw2r, tw3r], [tw1i, tw2i, tw3i]);
        let (y2, y5) = step([tw2r, tw3r, tw1r], [tw2i, -tw3i, -tw1i]);
        let (y3, y4) = step([tw3r, tw1r, tw2r], [tw3i, -tw1i, tw2i]);
        [t1.add(t2).add(t3).add(t4), y1, y2, y3, y4, y5, y6]
    }
}

struct Radix8;
impl<F: FftFloat> Butterfly<F, 8> for Radix8 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([c0, c1, c2, c3, c4, c5, c6, c7]: [V; 8]) -> [V; 8] {
        let (a1, a5) = (c1.add(c5), c1.sub(c5));
        let (a3, a7) = (c3.add(c7), c3.sub(c7).rotx90::<FWD>());
        let (a1, a3) = (a1.add(a3), a1.sub(a3).rotx90::<FWD>());
        let (a5, a7) = (a5.add(a7), a5.sub(a7));
        // ROTX45 and ROTX135
        let (a5, a7) = if FWD {
            (a5.add(a5.rotm90()), a7.rotm90().sub(a7))
        } else {
            (a5.addsub(a5.swap()), a7.rot90().sub(a7))
        };
        let (a5, a7) = (a5.scale(F::HSQT2), a7.scale(F::HSQT2));
        let (a0, a4) = (c0.add(c4), c0.sub(c4));
        let (a2, a6) = (c2.add(c6), c2.sub(c6).rotx90::<FWD>());
        let (a0, a2) = (a0.add(a2), a0.sub(a2));
        let (a4, a6) = (a4.add(a6), a4.sub(a6));
        [
            a0.add(a1),
            a4.add(a5),
            a2.add(a3),
            a6.add(a7),
            a0.sub(a1),
            a4.sub(a5),
            a2.sub(a3),
            a6.sub(a7),
        ]
    }
}

struct Radix11;
impl<F: FftFloat> Butterfly<F, 11> for Radix11 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>(c: [V; 11]) -> [V; 11] {
        let [(tw1r, s1), (tw2r, s2), (tw3r, s3), (tw4r, s4), (tw5r, s5)] = F::TW11;
        let tw1i = sine::<F, FWD>(s1);
        let tw2i = sine::<F, FWD>(s2);
        let tw3i = sine::<F, FWD>(s3);
        let tw4i = sine::<F, FWD>(s4);
        let tw5i = sine::<F, FWD>(s5);
        let t1 = c[0];
        let (t2, t11) = (c[1].add(c[10]), c[1].sub(c[10]));
        let (t3, t10) = (c[2].add(c[9]), c[2].sub(c[9]));
        let (t4, t9) = (c[3].add(c[8]), c[3].sub(c[8]));
        let (t5, t8) = (c[4].add(c[7]), c[4].sub(c[7]));
        let (t6, t7) = (c[5].add(c[6]), c[5].sub(c[6]));
        let step = |xr: [F; 5], xi: [F; 5]| {
            let ca = t1
                .add(t2.scale(xr[0]))
                .add(t3.scale(xr[1]))
                .add(t4.scale(xr[2]))
                .add(t5.scale(xr[3]))
                .add(t6.scale(xr[4]));
            let cb = t11
                .scale(xi[0])
                .add(t10.scale(xi[1]))
                .add(t9.scale(xi[2]))
                .add(t8.scale(xi[3]))
                .add(t7.scale(xi[4]))
                .rot90();
            (ca.add(cb), ca.sub(cb))
        };
        let (y1, y10) = step([tw1r, tw2r, tw3r, tw4r, tw5r], [tw1i, tw2i, tw3i, tw4i, tw5i]);
        let (y2, y9) = step([tw2r, tw4r, tw5r, tw3r, tw1r], [tw2i, tw4i, -tw5i, -tw3i, -tw1i]);
        let (y3, y8) = step([tw3r, tw5r, tw2r, tw1r, tw4r], [tw3i, -tw5i, -tw2i, tw1i, tw4i]);
        let (y4, y7) = step([tw4r, tw3r, tw1r, tw5r, tw2r], [tw4i, -tw3i, tw1i, tw5i, -tw2i]);
        let (y5, y6) = step([tw5r, tw1r, tw4r, tw2r, tw3r], [tw5i, -tw1i, tw4i, -tw2i, tw3i]);
        [
            t1.add(t2).add(t3).add(t4).add(t5).add(t6),
            y1, y2, y3, y4, y5, y6, y7, y8, y9, y10,
        ]
    }
}

/// `pass2` to `pass11`.
///
/// # Safety
/// `cc` and `ch` must be valid for `2 * ido * R * l1` elements and not overlap;
/// `wa` must point to `(R - 1) * (ido - 1)` twiddle factors.
struct Pass<F, M: Mode<F>, B, const R: usize, const FWD: bool> {
    ido: usize,
    l1: usize,
    cc: *const M::E,
    ch: *mut M::E,
    wa: *const F,
    _radix: PhantomData<B>,
}

/// Up to this many registers, `i` is too short to be worth vectorising over.
const SHORT_IDO: usize = 4;

impl<F: FftFloat, M: Mode<F>, B: Butterfly<F, R>, const R: usize, const FWD: bool> Kernel
    for Pass<F, M, B, R, FWD>
{
    type Out = ();

    #[inline(always)]
    unsafe fn run(self) {
        let (ido, l1) = (self.ido, self.l1);
        // SAFETY: all indices below are the ones of the C++ pass, which stay
        // within the arrays described in the documentation of the type.
        unsafe {
            if ido == 1 {
                for_span::<F, M, _>(0, l1, LastPass(&self));
                return;
            }
            let mut k = 0;
            if M::W::SLOTS > 1 && ido <= SHORT_IDO * M::W::SLOTS {
                while k + M::W::SLOTS <= l1 {
                    self.block_of_k::<M::W>(k);
                    k += M::W::SLOTS;
                }
            }
            while k < l1 {
                self.first_i::<M::O>(k);
                for_span::<F, M, _>(1, ido, RowOfI(&self, k));
                k += 1;
            }
        }
    }
}

impl<F: FftFloat, M: Mode<F>, B: Butterfly<F, R>, const R: usize, const FWD: bool>
    Pass<F, M, B, R, FWD>
{
    #[inline(always)]
    unsafe fn cc(&self, i: usize, b: usize, k: usize) -> *const M::E {
        // SAFETY: see the type.
        unsafe { self.cc.add(2 * (i + self.ido * (b + R * k))) }
    }
    #[inline(always)]
    unsafe fn ch(&self, i: usize, k: usize, c: usize) -> *mut M::E {
        // SAFETY: see the type.
        unsafe { self.ch.add(2 * (i + self.ido * (k + self.l1 * c))) }
    }
    #[inline(always)]
    unsafe fn wa(&self, x: usize, i: usize) -> *const F {
        // SAFETY: see the type.
        unsafe { self.wa.add(2 * (i - 1 + x * (self.ido - 1))) }
    }

    /// All `i` for the values `k .. k + V::SLOTS`.
    #[inline(always)]
    unsafe fn block_of_k<V: CVec<F, E = M::E>>(&self, k: usize) {
        let step_in = 2 * self.ido * R;
        let step_out = 2 * self.ido;
        // SAFETY: `k + SLOTS <= l1`.
        unsafe {
            let y = B::run::<V, FWD>(from_fn(|b| V::load_step(self.cc(0, b, k), step_in)));
            for c in 0..R {
                y[c].store_step(self.ch(0, k, c), step_out);
            }
            for i in 1..self.ido {
                let y = B::run::<V, FWD>(from_fn(|b| V::load_step(self.cc(i, b, k), step_in)));
                y[0].store_step(self.ch(i, k, 0), step_out);
                for c in 1..R {
                    y[c].mul_tw::<FWD>(V::splat_tw(self.wa(c - 1, i)))
                        .store_step(self.ch(i, k, c), step_out);
                }
            }
        }
    }

    /// `i == 0`: no twiddle factors.
    #[inline(always)]
    unsafe fn first_i<V: CVec<F, E = M::E>>(&self, k: usize) {
        // SAFETY: `k < l1`.
        unsafe {
            let y = B::run::<V, FWD>(from_fn(|b| V::load(self.cc(0, b, k))));
            for c in 0..R {
                y[c].store(self.ch(0, k, c));
            }
        }
    }
}

/// `ido == 1`: a loop over `k` without twiddle factors.
struct LastPass<'a, P>(&'a P);

impl<F: FftFloat, M: Mode<F>, B: Butterfly<F, R>, const R: usize, const FWD: bool> Span<F>
    for LastPass<'_, Pass<F, M, B, R, FWD>>
{
    type E = M::E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = M::E>>(&self, k: usize) {
        let pass = self.0;
        // SAFETY: `k + SLOTS <= l1`.
        unsafe {
            let y = B::run::<V, FWD>(from_fn(|b| V::load_step(pass.cc(0, b, k), 2 * R)));
            for c in 0..R {
                y[c].store(pass.ch(0, k, c));
            }
        }
    }
}

/// A loop over `i >= 1` for one value of `k`.
struct RowOfI<'a, P>(&'a P, usize);

impl<F: FftFloat, M: Mode<F>, B: Butterfly<F, R>, const R: usize, const FWD: bool> Span<F>
    for RowOfI<'_, Pass<F, M, B, R, FWD>>
{
    type E = M::E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = M::E>>(&self, i: usize) {
        let (pass, k) = (self.0, self.1);
        // SAFETY: `k < l1` and `i + SLOTS <= ido`.
        unsafe {
            let y = B::run::<V, FWD>(from_fn(|b| V::load(pass.cc(i, b, k))));
            y[0].store(pass.ch(i, k, 0));
            for c in 1..R {
                y[c].mul_tw::<FWD>(V::load_tw(pass.wa(c - 1, i))).store(pass.ch(i, k, c));
            }
        }
    }
}

/// `passg`: any odd prime radix from 13. The result ends up in `cc`.
///
/// # Safety
/// `cc` and `ch` must be valid for `2 * ido * ip * l1` elements and not overlap;
/// `wa` must point to `(ip - 1) * (ido - 1)` twiddle factors and `csarr` to the
/// `ip`-th roots of unity.
struct GenericPass<F, M: Mode<F>, const FWD: bool> {
    ido: usize,
    ip: usize,
    l1: usize,
    cc: *mut M::E,
    ch: *mut M::E,
    wa: *const F,
    csarr: *const F,
}

impl<F: FftFloat, M: Mode<F>, const FWD: bool> Kernel for GenericPass<F, M, FWD> {
    type Out = ();

    #[inline(always)]
    unsafe fn run(self) {
        let Self { ido, ip, l1, cc, ch, wa, .. } = self;
        let ipph = ip.div_ceil(2);
        let idl1 = ido * l1;
        // SAFETY: indices are those of the C++ pass.
        unsafe {
            if ido == 1 {
                for_span::<F, M, _>(0, l1, Gather { cc, ch, ip, l1 });
            } else {
                for k in 0..l1 {
                    let c0 = cc.add(2 * ido * ip * k);
                    let h0 = ch.add(2 * ido * k);
                    copy_nonoverlapping(c0, h0, 2 * ido);
                    for j in 1..ipph {
                        let jc = ip - j;
                        for_span::<F, M, _>(0, ido, SumDiff {
                            a: c0.add(2 * ido * j),
                            b: c0.add(2 * ido * jc),
                            sum: h0.add(2 * idl1 * j),
                            diff: h0.add(2 * idl1 * jc),
                        });
                    }
                }
            }
            // The values of `ik` are independent of each other, but the loops
            // over `l` and `j` run through all of them about ip^2/8 times.
            // Blocks keep that within the L1 cache.
            let block = (1024 / ip).max(4) * M::W::SLOTS;
            for start in (0..idl1).step_by(block) {
                self.combine(start, idl1.min(start + block));
            }
            // shuffling and twiddling
            for j in 1..ipph {
                let jc = ip - j;
                let (x1, x2) = (cc.add(2 * idl1 * j), cc.add(2 * idl1 * jc));
                if ido == 1 {
                    for_span::<F, M, _>(0, l1, SumDiff { a: x1, b: x2, sum: x1, diff: x2 });
                    continue;
                }
                for k in 0..l1 {
                    let (x1, x2) = (x1.add(2 * ido * k), x2.add(2 * ido * k));
                    SumDiff { a: x1, b: x2, sum: x1, diff: x2 }.step::<M::O>(0);
                    for_span::<F, M, _>(1, ido, TwiddledSumDiff::<F, M::E, FWD> {
                        x1,
                        x2,
                        w1: wa.add(2 * (j - 1) * (ido - 1)),
                        w2: wa.add(2 * (jc - 1) * (ido - 1)),
                    });
                }
            }
        }
    }
}

impl<F: FftFloat, M: Mode<F>, const FWD: bool> GenericPass<F, M, FWD> {
    /// The root of unity `wal[i]`.
    #[inline(always)]
    unsafe fn wal(&self, i: usize) -> (F, F) {
        debug_assert!(i < self.ip);
        // SAFETY: there are `ip` of them.
        unsafe { (*self.csarr.add(2 * i), sine::<F, FWD>(*self.csarr.add(2 * i + 1))) }
    }

    /// The linear combinations for the numbers `start..end` of each row.
    #[inline(always)]
    unsafe fn combine(&self, start: usize, end: usize) {
        let Self { ip, cc, ch, .. } = *self;
        let ipph = ip.div_ceil(2);
        let idl1 = self.ido * self.l1;
        // SAFETY: indices are those of the C++ pass.
        unsafe {
            let cx2 = |b: usize| cc.add(2 * idl1 * b);
            let ch2 = |b: usize| ch.add(2 * idl1 * b).cast_const();

            for_span::<F, M, _>(start, end, SumAll { first: ch, step: 2 * idl1, n: ipph, out: cc });
            for l in 1..ipph {
                let lc = ip - l;
                for_span::<F, M, _>(start, end, CombineFirst {
                    c: [ch2(0), ch2(1), ch2(2)],
                    s: [ch2(ip - 1), ch2(ip - 2)],
                    w: [self.wal(l), self.wal(2 * l)],
                    out: [cx2(l), cx2(lc)],
                });
                let mut iwal = 2 * l;
                let mut next_wal = || {
                    iwal += l;
                    if iwal > ip {
                        iwal -= ip;
                    }
                    self.wal(iwal)
                };
                let (mut j, mut jc) = (3, ip - 3);
                while j < ipph - 1 {
                    let w = [next_wal(), next_wal()];
                    for_span::<F, M, _>(start, end, CombineTwo {
                        c: [ch2(j), ch2(j + 1)],
                        s: [ch2(jc), ch2(jc - 1)],
                        w,
                        out: [cx2(l), cx2(lc)],
                    });
                    j += 2;
                    jc -= 2;
                }
                if j < ipph {
                    for_span::<F, M, _>(start, end, CombineOne {
                        c: ch2(j),
                        s: ch2(jc),
                        w: next_wal(),
                        out: [cx2(l), cx2(lc)],
                    });
                }
            }
        }
    }
}

/// First step of the generic pass for `ido == 1`, as a loop over `k`.
struct Gather<E> {
    cc: *const E,
    ch: *mut E,
    ip: usize,
    l1: usize,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for Gather<E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, k: usize) {
        let Self { cc, ch, ip, l1 } = *self;
        // SAFETY: guaranteed by the caller.
        unsafe {
            let load = |j: usize| V::load_step(cc.add(2 * (j + ip * k)), 2 * ip);
            load(0).store(ch.add(2 * k));
            for j in 1..ip.div_ceil(2) {
                let (a, b) = (load(j), load(ip - j));
                a.add(b).store(ch.add(2 * (k + l1 * j)));
                a.sub(b).store(ch.add(2 * (k + l1 * (ip - j))));
            }
        }
    }
}

/// `sum = a + b, diff = a - b`
struct SumDiff<E> {
    a: *const E,
    b: *const E,
    sum: *mut E,
    diff: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for SumDiff<E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (a, b) = (V::load(self.a.add(2 * i)), V::load(self.b.add(2 * i)));
            a.add(b).store(self.sum.add(2 * i));
            a.sub(b).store(self.diff.add(2 * i));
        }
    }
}

/// [`SumDiff`] in place, followed by twiddle factors. The first number has none.
struct TwiddledSumDiff<F, E, const FWD: bool> {
    x1: *mut E,
    x2: *mut E,
    w1: *const F,
    w2: *const F,
}

impl<F: FftFloat, E: Elem<F>, const FWD: bool> Span<F> for TwiddledSumDiff<F, E, FWD> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (p1, p2) = (self.x1.add(2 * i), self.x2.add(2 * i));
            let (a, b) = (V::load(p1), V::load(p2));
            let (w1, w2) = (self.w1.add(2 * (i - 1)), self.w2.add(2 * (i - 1)));
            a.add(b).mul_tw::<FWD>(V::load_tw(w1)).store(p1);
            a.sub(b).mul_tw::<FWD>(V::load_tw(w2)).store(p2);
        }
    }
}

/// Sum of `n` rows.
struct SumAll<E> {
    first: *const E,
    step: usize,
    n: usize,
    out: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for SumAll<E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let mut p = self.first.add(2 * i);
            let mut sum = V::load(p);
            for _ in 1..self.n {
                p = p.add(self.step);
                sum = sum.add(V::load(p));
            }
            sum.store(self.out.add(2 * i));
        }
    }
}

/// `out[0] = c0 + c1 * w0.r + c2 * w1.r`, `out[1] = i * (s0 * w0.i + s1 * w1.i)`
struct CombineFirst<F, E> {
    c: [*const E; 3],
    s: [*const E; 2],
    w: [(F, F); 2],
    out: [*mut E; 2],
}

impl<F: FftFloat, E: Elem<F>> Span<F> for CombineFirst<F, E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        let [w1, w2] = self.w;
        // SAFETY: guaranteed by the caller.
        unsafe {
            let [c0, c1, c2] = self.c.map(|p| V::load(p.add(2 * i)));
            c0.add(c1.scale(w1.0)).add(c2.scale(w2.0)).store(self.out[0].add(2 * i));
            let [s1, s2] = self.s.map(|p| V::load(p.add(2 * i)));
            // (-a.i - b.i, a.r + b.r)
            let (a, b) = (s1.scale(w1.1).swap(), s2.scale(w2.1).swap());
            a.neg_re().addsub(b).store(self.out[1].add(2 * i));
        }
    }
}

/// Adds two more terms to the results of [`CombineFirst`].
struct CombineTwo<F, E> {
    c: [*const E; 2],
    s: [*const E; 2],
    w: [(F, F); 2],
    out: [*mut E; 2],
}

impl<F: FftFloat, E: Elem<F>> Span<F> for CombineTwo<F, E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        let [w1, w2] = self.w;
        // SAFETY: guaranteed by the caller.
        unsafe {
            let [c1, c2] = self.c.map(|p| V::load(p.add(2 * i)));
            let [s1, s2] = self.s.map(|p| V::load(p.add(2 * i)));
            let [o1, o2] = self.out.map(|p| p.add(2 * i));
            V::load(o1).add(c1.scale(w1.0).add(c2.scale(w2.0))).store(o1);
            V::load(o2).addsub(s1.scale(w1.1).add(s2.scale(w2.1)).swap()).store(o2);
        }
    }
}

/// Adds one more term to the results of [`CombineFirst`].
struct CombineOne<F, E> {
    c: *const E,
    s: *const E,
    w: (F, F),
    out: [*mut E; 2],
}

impl<F: FftFloat, E: Elem<F>> Span<F> for CombineOne<F, E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, i: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (c, s) = (V::load(self.c.add(2 * i)), V::load(self.s.add(2 * i)));
            let [o1, o2] = self.out.map(|p| p.add(2 * i));
            V::load(o1).add(c.scale(self.w.0)).store(o1);
            V::load(o2).addsub(s.scale(self.w.1).swap()).store(o2);
        }
    }
}
