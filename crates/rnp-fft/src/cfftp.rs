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
//!
//! For the same reason, not every pass has to be finished before the next one
//! starts. After passes with a combined radix of `B`, the data consist of `B`
//! blocks of consecutive numbers, and all passes that follow combine only numbers
//! from the same block. Finishing one block after the other keeps the data in the
//! first level cache.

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
            return Ok(Cfftp {
                length,
                mem: Vec::new(),
                fact: Vec::new(),
            });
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
        self.mem.capacity() * size_of::<Complex<F>>() + self.fact.capacity() * size_of::<Factor>()
    }

    /// Whether [`Cfftp::passes`] leaves the result in its second buffer.
    pub(crate) fn result_in_second(&self) -> bool {
        // The generic pass leaves its result where its input was.
        self.fact.iter().filter(|f| has_pass(f.fct)).count() % 2 == 1
    }

    /// How many blocks to make for [`Cfftp::passes`], such that none has more than
    /// `limit` numbers.
    pub(crate) fn blocks(&self, limit: usize) -> usize {
        blocks(self.length, limit, self.fact.iter().map(|f| f.fct))
    }

    /// Runs all passes without normalisation on the data in `p1`. Returns where
    /// the result is: `p1` or `p2`. The other buffer holds garbage afterwards.
    ///
    /// `blocks` must be the product of the radices of the first passes, possibly
    /// none of them. Number `b + blocks * m` of the result is at place
    /// `length / blocks * b + m`.
    ///
    /// # Safety
    /// `p1` and `p2` must not overlap and be valid for `2 * length` elements.
    /// The CPU must support `M::Isa`.
    pub(crate) unsafe fn passes<M: Mode<F>, const FWD: bool>(
        &self,
        blocks: usize,
        mut p1: *mut M::E,
        mut p2: *mut M::E,
    ) -> *mut M::E {
        let mut passes = &self.fact[..];
        let mut l1 = 1;
        // SAFETY: the caller vouches for the buffers and the CPU. The blocks are
        // consecutive parts of both buffers.
        unsafe {
            while l1 < blocks {
                let Some((f, rest)) = passes.split_first() else {
                    break;
                };
                self.pass::<M, FWD>(f, self.length, l1, &mut p1, &mut p2);
                l1 *= f.fct;
                passes = rest;
            }
            debug_assert_eq!(l1, blocks);
            let length = self.length / blocks;
            let mut result = p1;
            for b in (0..blocks).rev() {
                let (mut q1, mut q2) = (p1.add(2 * length * b), p2.add(2 * length * b));
                let mut l1 = 1;
                for f in passes {
                    self.pass::<M, FWD>(f, length, l1, &mut q1, &mut q2);
                    l1 *= f.fct;
                }
                // The first block is the last one.
                result = q1;
            }
            result
        }
    }

    /// Runs one pass on `length` numbers at `p1`, and exchanges `p1` and `p2` if
    /// that is necessary for the result to be at `p1`.
    ///
    /// # Safety
    /// As for [`Cfftp::passes`], for `2 * length` elements. The pass must be one of
    /// this plan, and `l1` its product of the preceding radices, starting with the
    /// block.
    unsafe fn pass<M: Mode<F>, const FWD: bool>(
        &self,
        f: &Factor,
        length: usize,
        l1: usize,
        p1: &mut *mut M::E,
        p2: &mut *mut M::E,
    ) {
        let ip = f.fct;
        let ido = length / (l1 * ip);
        let (cc, ch) = (*p1, *p2);
        let wa = self.mem[f.tw..].as_ptr().cast::<F>();
        macro_rules! pass {
            ($radix:ident, $r:literal) => {
                M::Isa::call(Pass::<F, M, $radix, $r, FWD> {
                    ido,
                    l1,
                    cc,
                    ch,
                    wa,
                    _radix: PhantomData,
                })
            };
        }
        // SAFETY: guaranteed by the caller. The plan holds the twiddle factors.
        unsafe {
            match ip {
                2 => pass!(Radix2, 2),
                3 => pass!(Radix3, 3),
                4 => pass!(Radix4, 4),
                5 => pass!(Radix5, 5),
                7 => pass!(Radix7, 7),
                8 => pass!(Radix8, 8),
                11 => pass!(Radix11, 11),
                _ => {
                    let csarr = self.mem[f.tws..].as_ptr().cast::<F>();
                    M::Isa::call(GenericPass::<F, M, FWD> {
                        ido,
                        ip,
                        l1,
                        cc,
                        ch,
                        wa,
                        csarr,
                    });
                }
            }
        }
        // The generic pass leaves its result where its input was.
        if has_pass(ip) {
            core::mem::swap(p1, p2);
        }
    }
}

/// The product of the first of the given radices, taking as few as possible for
/// `length / product` not to exceed `limit`.
pub(crate) fn blocks(length: usize, limit: usize, radices: impl Iterator<Item = usize>) -> usize {
    let mut blocks = 1;
    for radix in radices {
        if length / blocks <= limit {
            break;
        }
        blocks *= radix;
    }
    blocks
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

/// Outputs `l` and `R - l` of a transform of odd length `R = 2 * N + 1`
/// (`PMSIGNC`, `PM` and `PARTSTEP` of the C++ code). `sum[j]` and `diff[j]` are
/// the sum and the difference of inputs `j + 1` and `R - 1 - j`.
#[inline(always)]
fn odd_pair<F: FftFloat, V: CVec<F>, const N: usize>(
    first: V,
    sum: [V; N],
    diff: [V; N],
    re: [F; N],
    im: [F; N],
) -> (V, V) {
    let mut ca = first.add(sum[0].scale(re[0]));
    let mut cb = diff[0].scale(im[0]);
    for j in 1..N {
        ca = ca.add(sum[j].scale(re[j]));
        cb = cb.add(diff[j].scale(im[j]));
    }
    let cb = cb.rot90();
    (ca.add(cb), ca.sub(cb))
}

struct Radix5;
impl<F: FftFloat> Butterfly<F, 5> for Radix5 {
    #[inline(always)]
    fn run<V: CVec<F>, const FWD: bool>([t0, c1, c2, c3, c4]: [V; 5]) -> [V; 5] {
        let [(tw1r, s1), (tw2r, s2)] = F::TW5;
        let (tw1i, tw2i) = (sine::<F, FWD>(s1), sine::<F, FWD>(s2));
        let sum = [c1.add(c4), c2.add(c3)];
        let diff = [c1.sub(c4), c2.sub(c3)];
        let (y1, y4) = odd_pair(t0, sum, diff, [tw1r, tw2r], [tw1i, tw2i]);
        let (y2, y3) = odd_pair(t0, sum, diff, [tw2r, tw1r], [tw2i, -tw1i]);
        [t0.add(sum[0]).add(sum[1]), y1, y2, y3, y4]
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
        let sum = [c1.add(c6), c2.add(c5), c3.add(c4)];
        let diff = [c1.sub(c6), c2.sub(c5), c3.sub(c4)];
        let (y1, y6) = odd_pair(t1, sum, diff, [tw1r, tw2r, tw3r], [tw1i, tw2i, tw3i]);
        let (y2, y5) = odd_pair(t1, sum, diff, [tw2r, tw3r, tw1r], [tw2i, -tw3i, -tw1i]);
        let (y3, y4) = odd_pair(t1, sum, diff, [tw3r, tw1r, tw2r], [tw3i, -tw1i, tw2i]);
        [
            t1.add(sum[0]).add(sum[1]).add(sum[2]),
            y1,
            y2,
            y3,
            y4,
            y5,
            y6,
        ]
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
        let sum = [
            c[1].add(c[10]),
            c[2].add(c[9]),
            c[3].add(c[8]),
            c[4].add(c[7]),
            c[5].add(c[6]),
        ];
        let diff = [
            c[1].sub(c[10]),
            c[2].sub(c[9]),
            c[3].sub(c[8]),
            c[4].sub(c[7]),
            c[5].sub(c[6]),
        ];
        let (y1, y10) = odd_pair(
            t1,
            sum,
            diff,
            [tw1r, tw2r, tw3r, tw4r, tw5r],
            [tw1i, tw2i, tw3i, tw4i, tw5i],
        );
        let (y2, y9) = odd_pair(
            t1,
            sum,
            diff,
            [tw2r, tw4r, tw5r, tw3r, tw1r],
            [tw2i, tw4i, -tw5i, -tw3i, -tw1i],
        );
        let (y3, y8) = odd_pair(
            t1,
            sum,
            diff,
            [tw3r, tw5r, tw2r, tw1r, tw4r],
            [tw3i, -tw5i, -tw2i, tw1i, tw4i],
        );
        let (y4, y7) = odd_pair(
            t1,
            sum,
            diff,
            [tw4r, tw3r, tw1r, tw5r, tw2r],
            [tw4i, -tw3i, tw1i, tw5i, -tw2i],
        );
        let (y5, y6) = odd_pair(
            t1,
            sum,
            diff,
            [tw5r, tw1r, tw4r, tw2r, tw3r],
            [tw5i, -tw1i, tw4i, -tw2i, tw3i],
        );
        let y0 = t1
            .add(sum[0])
            .add(sum[1])
            .add(sum[2])
            .add(sum[3])
            .add(sum[4]);
        [y0, y1, y2, y3, y4, y5, y6, y7, y8, y9, y10]
    }
}

/// Loads the inputs of a butterfly, which are `next` elements apart.
///
/// Not written with closures, because the compiler does not always inline those
/// into the functions that enable the instruction set, which is slow.
///
/// # Safety
/// `V::load` must be possible at all these places.
#[inline(always)]
unsafe fn loads<F, V: CVec<F>, const R: usize>(p: *const V::E, next: usize) -> [V; R] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut x = [V::load(p); R];
        for b in 1..R {
            x[b] = V::load(p.add(next * b));
        }
        x
    }
}

/// [`loads`] with [`CVec::load_step`].
///
/// # Safety
/// `V::load_step` must be possible at all these places.
#[inline(always)]
unsafe fn load_steps<F, V: CVec<F>, const R: usize>(
    p: *const V::E,
    next: usize,
    step: usize,
) -> [V; R] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let mut x = [V::load_step(p, step); R];
        for b in 1..R {
            x[b] = V::load_step(p.add(next * b), step);
        }
        x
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
            let next_b = 2 * self.ido;
            let y = B::run::<V, FWD>(load_steps(self.cc(0, 0, k), next_b, step_in));
            for c in 0..R {
                y[c].store_step(self.ch(0, k, c), step_out);
            }
            for i in 1..self.ido {
                let y = B::run::<V, FWD>(load_steps(self.cc(i, 0, k), next_b, step_in));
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
            let y = B::run::<V, FWD>(loads(self.cc(0, 0, k), 2 * self.ido));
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
            let y = B::run::<V, FWD>(load_steps(pass.cc(0, 0, k), 2, 2 * R));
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
            let y = B::run::<V, FWD>(loads(pass.cc(i, 0, k), 2 * pass.ido));
            y[0].store(pass.ch(i, k, 0));
            for c in 1..R {
                y[c].mul_tw::<FWD>(V::load_tw(pass.wa(c - 1, i)))
                    .store(pass.ch(i, k, c));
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
        let Self {
            ido,
            ip,
            l1,
            cc,
            ch,
            wa,
            ..
        } = self;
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
                        for_span::<F, M, _>(
                            0,
                            ido,
                            SumDiff {
                                a: c0.add(2 * ido * j),
                                b: c0.add(2 * ido * jc),
                                sum: h0.add(2 * idl1 * j),
                                diff: h0.add(2 * idl1 * jc),
                            },
                        );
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
                    for_span::<F, M, _>(
                        0,
                        l1,
                        SumDiff {
                            a: x1,
                            b: x2,
                            sum: x1,
                            diff: x2,
                        },
                    );
                    continue;
                }
                for k in 0..l1 {
                    let (x1, x2) = (x1.add(2 * ido * k), x2.add(2 * ido * k));
                    SumDiff {
                        a: x1,
                        b: x2,
                        sum: x1,
                        diff: x2,
                    }
                    .step::<M::O>(0);
                    for_span::<F, M, _>(
                        1,
                        ido,
                        TwiddledSumDiff::<F, M::E, FWD> {
                            x1,
                            x2,
                            w1: wa.add(2 * (j - 1) * (ido - 1)),
                            w2: wa.add(2 * (jc - 1) * (ido - 1)),
                        },
                    );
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
        unsafe {
            (
                *self.csarr.add(2 * i),
                sine::<F, FWD>(*self.csarr.add(2 * i + 1)),
            )
        }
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

            for_span::<F, M, _>(
                start,
                end,
                SumAll {
                    first: ch,
                    step: 2 * idl1,
                    n: ipph,
                    out: cc,
                },
            );
            for l in 1..ipph {
                let lc = ip - l;
                for_span::<F, M, _>(
                    start,
                    end,
                    CombineFirst {
                        c: [ch2(0), ch2(1), ch2(2)],
                        s: [ch2(ip - 1), ch2(ip - 2)],
                        w: [self.wal(l), self.wal(2 * l)],
                        out: [cx2(l), cx2(lc)],
                    },
                );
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
                    for_span::<F, M, _>(
                        start,
                        end,
                        CombineTwo {
                            c: [ch2(j), ch2(j + 1)],
                            s: [ch2(jc), ch2(jc - 1)],
                            w,
                            out: [cx2(l), cx2(lc)],
                        },
                    );
                    j += 2;
                    jc -= 2;
                }
                if j < ipph {
                    for_span::<F, M, _>(
                        start,
                        end,
                        CombineOne {
                            c: ch2(j),
                            s: ch2(jc),
                            w: next_wal(),
                            out: [cx2(l), cx2(lc)],
                        },
                    );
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
            let at = |j: usize| cc.add(2 * (j + ip * k));
            V::load_step(at(0), 2 * ip).store(ch.add(2 * k));
            for j in 1..ip.div_ceil(2) {
                let a = V::load_step(at(j), 2 * ip);
                let b = V::load_step(at(ip - j), 2 * ip);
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
            let [c0, c1, c2] = self.c.map(|p| p.add(2 * i));
            let (c0, c1, c2) = (V::load(c0), V::load(c1), V::load(c2));
            c0.add(c1.scale(w1.0))
                .add(c2.scale(w2.0))
                .store(self.out[0].add(2 * i));
            let [s1, s2] = self.s.map(|p| p.add(2 * i));
            let (s1, s2) = (V::load(s1), V::load(s2));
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
            let [c1, c2] = self.c.map(|p| p.add(2 * i));
            let (c1, c2) = (V::load(c1), V::load(c2));
            let [s1, s2] = self.s.map(|p| p.add(2 * i));
            let (s1, s2) = (V::load(s1), V::load(s2));
            let [o1, o2] = self.out.map(|p| p.add(2 * i));
            V::load(o1)
                .add(c1.scale(w1.0).add(c2.scale(w2.0)))
                .store(o1);
            V::load(o2)
                .addsub(s1.scale(w1.1).add(s2.scale(w2.1)).swap())
                .store(o2);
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::Engine;

    #[test]
    fn radices_in_the_order_of_the_cpp_code() {
        let expected: [(usize, &[usize]); 14] = [
            (1, &[]),
            (2, &[2]),
            (4, &[4]),
            (8, &[8]),
            (16, &[2, 8]),
            (32, &[8, 4]),
            (48, &[2, 8, 3]),
            (96, &[8, 4, 3]),
            (1000, &[8, 5, 5, 5]),
            (1024, &[2, 8, 8, 8]),
            (1155, &[3, 5, 7, 11]),
            (2 * 13 * 13, &[2, 13, 13]),
            (4 * 1009, &[4, 1009]),
            (9 * 25 * 49, &[3, 3, 5, 5, 7, 7]),
        ];
        for (length, radices) in expected {
            assert_eq!(factorize(length), radices, "{length}");
        }
        for length in 1..3000 {
            assert_eq!(factorize(length).iter().product::<usize>(), length);
        }
    }

    #[test]
    fn as_few_blocks_as_possible() {
        let blocks = |limit| blocks(1000, limit, [8, 5, 5, 5].into_iter());
        assert_eq!(
            [1001, 1000, 999, 125, 124, 25, 24, 5, 4, 1, 0].map(blocks),
            [1, 1, 8, 8, 40, 40, 200, 200, 1000, 1000, 1000]
        );
    }

    /// Going block by block after any number of passes gives the same result in
    /// another order.
    #[test]
    fn blocks_do_not_change_the_result() {
        fn check<const FWD: bool>(length: usize) {
            let plan = Cfftp::<f64>::new(length).unwrap();
            let run = |blocks: usize| {
                let mut data: Vec<_> = (0..length)
                    .map(|i| Complex::new((i * i % 17) as f64 - 8.3, (i * i % 11) as f64 - 5.1))
                    .collect();
                let mut other = vec![Complex::ZERO; length];
                let (p1, p2) = (data.as_mut_ptr().cast(), other.as_mut_ptr().cast());
                // SAFETY: the buffers have the right size, and every CPU will do.
                let result = unsafe { plan.passes::<<f64 as Engine>::One0, FWD>(blocks, p1, p2) };
                assert_eq!(result == p2, plan.result_in_second());
                let result = if result == p1 { data } else { other };
                (0..length)
                    .map(|i| result[length / blocks * (i % blocks) + i / blocks])
                    .flat_map(|z| [z.re.to_bits(), z.im.to_bits()])
                    .collect::<Vec<_>>()
            };
            let expected = run(1);
            let mut blocks = 1;
            for radix in factorize(length) {
                blocks *= radix;
                assert!(run(blocks) == expected, "{blocks} blocks of {length}");
            }
        }
        for length in [
            2,
            8,
            13,
            30,
            77,
            96,
            121,
            128,
            210,
            1000,
            1024,
            1386,
            13 * 17 * 4,
        ] {
            check::<true>(length);
            check::<false>(length);
        }
    }
}
