//! Real transforms by mixed-radix passes.
//!
//! Ported from `class rfftp` in `numpy/fft/pocketfft/pocketfft_hdronly.h`, with
//! hard-coded passes for the radices 2 to 5 and a generic one.
//!
//! Spectra are in FFTPACK order: `r0, r1, i1, r2, i2, ...`, ending with a lone
//! real part if the length is even.
//!
//! The inner loops of the C++ code handle a pair of elements `(i-1, i)` and its
//! mirror image `(ic-1, ic)` at a time. Such a pair is a complex number, so the
//! loops are written in terms of [`CVec`] here, which allows several pairs to
//! be processed together. The forward passes read `CC(a, k, b)` from
//! `cc[a + ido * (k + l1 * b)]` and write `CH(a, b, k)` to
//! `ch[a + ido * (b + R * k)]`; for the backward passes it is the other way
//! round.
//!
//! As explained in [`cfftp`](crate::cfftp), the passes can work on one block of
//! the data after the other. The backward transform does so once it has done a
//! few passes, and the forward transform, which runs through the same passes in
//! reverse, until there are just a few left.

use core::marker::PhantomData;
use core::mem::MaybeUninit;
use core::ptr::copy_nonoverlapping;

use rnp_math::Complex;

use crate::cfftp::{blocks, push_odd_factors};
use crate::error::FftError;
use crate::float::FftFloat;
use crate::scratch::vec_with_capacity;
use crate::simd::{CVec, Elem, Isa, Kernel, Mode, Span, for_span};
use crate::twiddle::SinCos2PiByN;

struct Factor {
    /// Radix of the pass.
    fct: usize,
    /// Offset of the twiddle factors in `Rfftp::mem`.
    tw: usize,
    /// Offset of the roots of unity needed by the generic passes.
    tws: usize,
}

/// Plan for a real transform by mixed-radix passes.
pub(crate) struct Rfftp<F> {
    length: usize,
    /// Twiddle factors as pairs of cosine and sine.
    mem: Vec<Complex<F>>,
    fact: Vec<Factor>,
}

/// Radices of the passes, in the order the backward transform executes them.
fn factorize(length: usize) -> Vec<usize> {
    let mut fact = Vec::new();
    let mut len = length;
    while len.is_multiple_of(4) {
        fact.push(4);
        len >>= 2;
    }
    if len.is_multiple_of(2) {
        len >>= 1;
        // factor 2 should be at the front of the factor list
        fact.push(2);
        let last = fact.len() - 1;
        fact.swap(0, last);
    }
    push_odd_factors(&mut fact, len);
    fact
}

impl<F: FftFloat> Rfftp<F> {
    /// Plans a transform; `length` must not be zero.
    pub(crate) fn new(length: usize) -> Result<Rfftp<F>, FftError> {
        debug_assert!(length > 0);
        if length == 1 {
            return Ok(Rfftp {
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
            twsize += (ip - 1) * ((ido - 1) / 2) + if ip > 5 { ip } else { 0 };
            l1 *= ip;
        }

        let twid = SinCos2PiByN::<F>::new(length)?;
        let mut mem = vec_with_capacity(twsize)?;
        let mut fact = Vec::with_capacity(radices.len());
        let mut l1 = 1;
        for ip in radices {
            // The last factor has ido == 1 and thus no twiddle factors.
            let ido = length / (l1 * ip);
            let tw = mem.len();
            for j in 1..ip {
                mem.extend((1..=(ido - 1) / 2).map(|i| twid.get(j * l1 * i)));
            }
            let tws = mem.len();
            if ip > 5 {
                // special factors required by the generic passes
                mem.push(Complex::ONE);
                mem.resize(tws + ip, Complex::ONE);
                for i in 1..ip.div_ceil(2) {
                    let w: Complex<F> = twid.get(i * (length / ip));
                    mem[tws + i] = w;
                    mem[tws + ip - i] = w.conj();
                }
            }
            fact.push(Factor { fct: ip, tw, tws });
            l1 *= ip;
        }
        debug_assert_eq!(mem.len(), twsize);
        Ok(Rfftp { length, mem, fact })
    }

    /// Bytes of heap memory held.
    pub(crate) fn heap_bytes(&self) -> usize {
        self.mem.capacity() * size_of::<Complex<F>>() + self.fact.capacity() * size_of::<Factor>()
    }

    /// Whether [`Rfftp::passes`] leaves the result of a forward (`FWD`) transform
    /// in its second buffer.
    pub(crate) fn result_in_second<const FWD: bool>(&self) -> bool {
        // `radfg` leaves its result where its input was, `radbg` does not.
        let swaps = self.fact.iter().filter(|f| !FWD || f.fct <= 5).count();
        swaps % 2 == 1
    }

    /// How many blocks to make for [`Rfftp::passes`], such that none has more than
    /// `limit` numbers.
    pub(crate) fn blocks(&self, limit: usize) -> usize {
        blocks(self.length, limit, self.fact.iter().map(|f| f.fct))
    }

    /// Runs all passes of a real to half-complex (`FWD`) or half-complex to real
    /// transform, without normalisation, on the data in `p1`. Returns where the
    /// result is: `p1` or `p2`. The other buffer holds garbage afterwards.
    ///
    /// `blocks` must be the product of the first radices, possibly none of them.
    /// Number `b + blocks * m` of the real data is at place
    /// `length / blocks * b + m`.
    ///
    /// # Safety
    /// `p1` and `p2` must not overlap and be valid for `length` elements. The
    /// CPU must support `M::Isa`.
    pub(crate) unsafe fn passes<M: Mode<F>, const FWD: bool>(
        &self,
        blocks: usize,
        mut p1: *mut M::E,
        mut p2: *mut M::E,
    ) -> *mut M::E {
        // The passes on everything come first in the list.
        let mut count = 0;
        let mut product = 1;
        while product < blocks && count < self.fact.len() {
            product *= self.fact[count].fct;
            count += 1;
        }
        debug_assert_eq!(product, blocks);
        let (whole, parts) = self.fact.split_at(count);
        let length = self.length / blocks;
        // SAFETY: the caller vouches for the buffers and the CPU. The blocks are
        // consecutive parts of both buffers.
        unsafe {
            if !FWD {
                self.run::<M, FWD>(whole, self.length, &mut p1, &mut p2);
            }
            let (mut r1, mut r2) = (p1, p2);
            for b in (0..blocks).rev() {
                // The first block is the last one.
                (r1, r2) = (p1.add(length * b), p2.add(length * b));
                self.run::<M, FWD>(parts, length, &mut r1, &mut r2);
            }
            if FWD {
                self.run::<M, FWD>(whole, self.length, &mut r1, &mut r2);
            }
            r1
        }
    }

    /// Runs passes on `length` numbers at `p1`, and exchanges `p1` and `p2` if that
    /// is necessary for the result to be at `p1`.
    ///
    /// # Safety
    /// As for [`Rfftp::passes`], for `length` elements. The passes must follow one
    /// another in this plan.
    unsafe fn run<M: Mode<F>, const FWD: bool>(
        &self,
        passes: &[Factor],
        length: usize,
        p1: &mut *mut M::E,
        p2: &mut *mut M::E,
    ) {
        let mut l1 = if FWD {
            passes.iter().map(|f| f.fct).product()
        } else {
            1
        };
        for n in 0..passes.len() {
            let f = &passes[if FWD { passes.len() - 1 - n } else { n }];
            let ip = f.fct;
            if FWD {
                l1 /= ip;
            }
            let ido = length / (l1 * ip);
            let (cc, ch) = (*p1, *p2);
            let wa = self.mem[f.tw..].as_ptr().cast::<F>();
            macro_rules! pass {
                ($radix:ident) => {
                    M::Isa::call(Pass::<F, M, $radix> {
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
                match (FWD, ip) {
                    (true, 2) => pass!(RadF2),
                    (true, 3) => pass!(RadF3),
                    (true, 4) => pass!(RadF4),
                    (true, 5) => pass!(RadF5),
                    (false, 2) => pass!(RadB2),
                    (false, 3) => pass!(RadB3),
                    (false, 4) => pass!(RadB4),
                    (false, 5) => pass!(RadB5),
                    _ => {
                        let csarr = self.mem[f.tws..].as_ptr().cast::<F>();
                        if FWD {
                            M::Isa::call(RadFG::<F, M> {
                                ido,
                                ip,
                                l1,
                                cc: *p1,
                                ch,
                                wa,
                                csarr,
                            });
                        } else {
                            M::Isa::call(RadBG::<F, M> {
                                ido,
                                ip,
                                l1,
                                cc: *p1,
                                ch,
                                wa,
                                csarr,
                            });
                        }
                    }
                }
            }
            // `radfg` leaves its result where its input was.
            if !FWD || ip <= 5 {
                core::mem::swap(p1, p2);
            }
            if !FWD {
                l1 *= ip;
            }
        }
    }
}

/// One of the hard-coded passes.
///
/// # Safety
/// `cc` and `ch` must be valid for `ido * R * l1` elements and not overlap; `wa`
/// must point to `(R - 1) * ((ido - 1) / 2)` twiddle factors.
struct Pass<F, M: Mode<F>, B> {
    ido: usize,
    l1: usize,
    cc: *const M::E,
    ch: *mut M::E,
    wa: *const F,
    _radix: PhantomData<B>,
}

/// What the hard-coded passes do for one value of `k`.
trait Radix<F: FftFloat>: Sized {
    /// Radix of the pass.
    const R: usize;
    /// Whether this is a pass of the forward transform.
    const FWD: bool;

    /// The purely real elements: the first of each row and, if `ido` is even,
    /// the last.
    ///
    /// # Safety
    /// `k < l1`.
    unsafe fn ends<M: Mode<F>>(pass: &Pass<F, M, Self>, k: usize);
    /// The pairs `(i-1, i)` for `i = 2 * p + 2` and the following values of `p`.
    ///
    /// # Safety
    /// `k < l1` and `p + SLOTS <= (ido - 1) / 2`.
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(pass: &Pass<F, M, Self>, k: usize, p: usize);
}

impl<F: FftFloat, M: Mode<F>, B: Radix<F>> Kernel for Pass<F, M, B> {
    type Out = ();
    #[inline(always)]
    unsafe fn run(self) {
        let mut k = 0;
        let lanes = <<M::Batch as Mode<F>>::E as Elem<F>>::LANES;
        // Short rows are not worth vectorising over `i`. Doing it over `k`
        // instead takes a transposition, which pays off up to this length.
        if <M::E as Elem<F>>::LANES == 1 && self.ido <= 2 * lanes {
            while k + lanes <= self.l1 {
                // SAFETY: `k + lanes <= l1`. With one lane, `M::E` is `F`.
                unsafe { self.block_of_k::<M::Batch>(k) };
                k += lanes;
            }
        }
        while k < self.l1 {
            // SAFETY: `k < l1`.
            unsafe { self.single_k(k) };
            k += 1;
        }
    }
}

impl<F: FftFloat, M: Mode<F>, B: Radix<F>> Pass<F, M, B> {
    #[inline(always)]
    unsafe fn single_k(&self, k: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            B::ends(self, k);
            for_span::<F, M, _>(0, (self.ido - 1) / 2, Pairs(self, k));
        }
    }

    /// Handles as many values of `k` as `V::E` has lanes. The rows are transposed
    /// such that the pass can treat them like a batch of transforms.
    #[inline(always)]
    unsafe fn block_of_k<V: Mode<F>>(&self, k: usize) {
        let mut input = [const { MaybeUninit::<V::E>::uninit() }; MAX_BLOCK];
        let mut output = [const { MaybeUninit::<V::E>::uninit() }; MAX_BLOCK];
        let input = input.as_mut_ptr().cast::<V::E>();
        let output = output.as_mut_ptr().cast::<V::E>();
        let (ido, l1) = (self.ido, self.l1);
        let all = ido * B::R;
        debug_assert!(all <= MAX_BLOCK);
        let (cc, ch) = (self.cc.cast::<F>(), self.ch.cast::<F>());
        // SAFETY: guaranteed by the caller.
        unsafe {
            if B::FWD {
                for b in 0..B::R {
                    load_rows(cc.add(ido * (k + l1 * b)), ido, input.add(ido * b));
                }
            } else {
                load_rows(cc.add(all * k), all, input);
            }
            let wa = self.wa;
            Pass::<F, V, B> {
                ido,
                l1: 1,
                cc: input,
                ch: output,
                wa,
                _radix: PhantomData,
            }
            .single_k(0);
            if B::FWD {
                store_rows(output, all, ch.add(all * k));
            } else {
                for c in 0..B::R {
                    store_rows(output.add(ido * c), ido, ch.add(ido * (k + l1 * c)));
                }
            }
        }
    }
}

/// Room for twice as many numbers as any vector has lanes times the largest radix.
const MAX_BLOCK: usize = 2 * 8 * 5;

/// Transposes as many contiguous rows of `len` floats as `E` has lanes.
///
/// # Safety
/// The rows must be readable and `len` elements writable at `to`.
#[inline(always)]
unsafe fn load_rows<F: FftFloat, E: Elem<F>>(rows: *const F, len: usize, to: *mut E) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if len == 1 {
            to.write(E::read(rows));
            return;
        }
        let mut i = 0;
        while i + 4 <= len {
            to.add(i)
                .cast::<[E; 4]>()
                .write(E::gather4(|j| rows.add(len * j + i)));
            i += 4;
        }
        while i < len {
            to.add(i).write(E::gather1(|j| rows.add(len * j + i)));
            i += 1;
        }
    }
}

/// Counterpart of [`load_rows`].
///
/// # Safety
/// `len` elements must be readable at `from` and the rows writable.
#[inline(always)]
unsafe fn store_rows<F: FftFloat, E: Elem<F>>(from: *const E, len: usize, rows: *mut F) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if len == 1 {
            (*from).write(rows);
            return;
        }
        let mut i = 0;
        while i + 4 <= len {
            E::scatter4(from.add(i).cast::<[E; 4]>().read(), |j| {
                rows.add(len * j + i)
            });
            i += 4;
        }
        while i < len {
            (*from.add(i)).scatter1(|j| rows.add(len * j + i));
            i += 1;
        }
    }
}

struct Pairs<'a, P>(&'a P, usize);

impl<F: FftFloat, M: Mode<F>, B: Radix<F>> Span<F> for Pairs<'_, Pass<F, M, B>> {
    type E = M::E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = M::E>>(&self, p: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe { B::pairs::<M, V>(self.0, self.1, p) }
    }
}

impl<F: FftFloat, M: Mode<F>, B> Pass<F, M, B> {
    /// `a + ido * (k + l1 * b)`
    #[inline(always)]
    fn by_k(&self, a: usize, k: usize, b: usize) -> usize {
        a + self.ido * (k + self.l1 * b)
    }
    /// `a + ido * (b + r * k)`
    #[inline(always)]
    fn by_radix(&self, a: usize, b: usize, k: usize, r: usize) -> usize {
        a + self.ido * (b + r * k)
    }
    /// The twiddle factors `(WA(x, i-2), WA(x, i-1))` of the pairs from `p` on.
    #[inline(always)]
    unsafe fn tw<V: CVec<F, E = M::E>>(&self, x: usize, p: usize) -> V::Tw {
        // SAFETY: see the type.
        unsafe { V::load_tw(self.wa.add(2 * (p + x * ((self.ido - 1) / 2)))) }
    }
    /// `i - 1`, the first element of pair `p`.
    #[inline(always)]
    fn up(p: usize) -> usize {
        2 * p + 1
    }
    /// `ic - 1`, the first element of the mirror image of pair `p`.
    #[inline(always)]
    fn down(&self, p: usize) -> usize {
        self.ido - 2 * p - 3
    }
}

struct RadF2;
impl<F: FftFloat> Radix<F> for RadF2 {
    const R: usize = 2;
    const FWD: bool = true;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let ido = s.ido;
        // SAFETY: indices are those of radf2.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_k(a, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 2));
            let (c0, c1) = (cc(0, 0), cc(0, 1));
            *ch(0, 0) = c0.add(c1);
            *ch(ido - 1, 1) = c0.sub(c1);
            if ido & 1 == 0 {
                *ch(0, 1) = cc(ido - 1, 1).neg();
                *ch(ido - 1, 0) = cc(ido - 1, 0);
            }
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radf2.
        unsafe {
            let cc = |b| s.cc.add(s.by_k(up, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 2));
            let c0 = V::load(cc(0));
            let t2 = V::load(cc(1)).mul_tw::<true>(s.tw::<V>(0, p));
            c0.add(t2).store(ch(up, 0));
            c0.sub_conj(t2).store_rev(ch(down, 1));
        }
    }
}

struct RadF3;
impl<F: FftFloat> Radix<F> for RadF3 {
    const R: usize = 3;
    const FWD: bool = true;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        // SAFETY: indices are those of radf3.
        unsafe {
            let cc = |b| *s.cc.add(s.by_k(0, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 3));
            let (c0, c1, c2) = (cc(0), cc(1), cc(2));
            let cr2 = c1.add(c2);
            *ch(0, 0) = c0.add(cr2);
            *ch(0, 2) = c2.sub(c1).scale(F::TW3I);
            *ch(s.ido - 1, 1) = c0.add(cr2.scale(-F::HALF));
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radf3.
        unsafe {
            let cc = |b| s.cc.add(s.by_k(up, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 3));
            let c0 = V::load(cc(0));
            let d2 = V::load(cc(1)).mul_tw::<true>(s.tw::<V>(0, p));
            let d3 = V::load(cc(2)).mul_tw::<true>(s.tw::<V>(1, p));
            let (d2, d3) = (d2.add(d3), d2.rot_diff(d3));
            c0.add(d2).store(ch(up, 0));
            let t2 = c0.add(d2.scale(-F::HALF));
            let t3 = d3.scale(F::TW3I);
            t2.add(t3).store(ch(up, 2));
            t2.sub_conj(t3).store_rev(ch(down, 1));
        }
    }
}

struct RadF4;
impl<F: FftFloat> Radix<F> for RadF4 {
    const R: usize = 4;
    const FWD: bool = true;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let ido = s.ido;
        // SAFETY: indices are those of radf4.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_k(a, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 4));
            let (c0, c1, c2, c3) = (cc(0, 0), cc(0, 1), cc(0, 2), cc(0, 3));
            let tr1 = c3.add(c1);
            *ch(0, 2) = c3.sub(c1);
            let tr2 = c0.add(c2);
            *ch(ido - 1, 1) = c0.sub(c2);
            *ch(0, 0) = tr2.add(tr1);
            *ch(ido - 1, 3) = tr2.sub(tr1);
            if ido & 1 == 0 {
                let c = |b| cc(ido - 1, b);
                let ti1 = c(1).add(c(3)).scale(-F::HSQT2);
                let tr1 = c(1).sub(c(3)).scale(F::HSQT2);
                *ch(ido - 1, 0) = c(0).add(tr1);
                *ch(ido - 1, 2) = c(0).sub(tr1);
                *ch(0, 3) = ti1.add(c(2));
                *ch(0, 1) = ti1.sub(c(2));
            }
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radf4.
        unsafe {
            let cc = |b| s.cc.add(s.by_k(up, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 4));
            let c1 = V::load(cc(0));
            let c2 = V::load(cc(1)).mul_tw::<true>(s.tw::<V>(0, p));
            let c3 = V::load(cc(2)).mul_tw::<true>(s.tw::<V>(1, p));
            let c4 = V::load(cc(3)).mul_tw::<true>(s.tw::<V>(2, p));
            let (t1, t4) = (c4.add(c2), c2.rot_diff(c4));
            let (t2, t3) = (c1.add(c3), c1.sub(c3));
            t2.add(t1).store(ch(up, 0));
            t2.sub_conj(t1).store_rev(ch(down, 3));
            t3.add(t4).store(ch(up, 2));
            t3.sub_conj(t4).store_rev(ch(down, 1));
        }
    }
}

struct RadF5;
impl<F: FftFloat> Radix<F> for RadF5 {
    const R: usize = 5;
    const FWD: bool = true;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let [(tr11, ti11), (tr12, ti12)] = F::TW5;
        // SAFETY: indices are those of radf5.
        unsafe {
            let cc = |b| *s.cc.add(s.by_k(0, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 5));
            let (c0, c1, c2, c3, c4) = (cc(0), cc(1), cc(2), cc(3), cc(4));
            let (cr2, ci5) = (c4.add(c1), c4.sub(c1));
            let (cr3, ci4) = (c3.add(c2), c3.sub(c2));
            *ch(0, 0) = c0.add(cr2).add(cr3);
            *ch(s.ido - 1, 1) = c0.add(cr2.scale(tr11)).add(cr3.scale(tr12));
            *ch(0, 2) = ci5.scale(ti11).add(ci4.scale(ti12));
            *ch(s.ido - 1, 3) = c0.add(cr2.scale(tr12)).add(cr3.scale(tr11));
            *ch(0, 4) = ci5.scale(ti12).sub(ci4.scale(ti11));
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let [(tr11, ti11), (tr12, ti12)] = F::TW5;
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radf5.
        unsafe {
            let cc = |b| s.cc.add(s.by_k(up, k, b));
            let ch = |a, b| s.ch.add(s.by_radix(a, b, k, 5));
            let c0 = V::load(cc(0));
            let d2 = V::load(cc(1)).mul_tw::<true>(s.tw::<V>(0, p));
            let d3 = V::load(cc(2)).mul_tw::<true>(s.tw::<V>(1, p));
            let d4 = V::load(cc(3)).mul_tw::<true>(s.tw::<V>(2, p));
            let d5 = V::load(cc(4)).mul_tw::<true>(s.tw::<V>(3, p));
            let (d2, d5) = (d2.add(d5), d2.rot_diff(d5));
            let (d3, d4) = (d3.add(d4), d3.rot_diff(d4));
            c0.add(d2).add(d3).store(ch(up, 0));
            let t2 = c0.add(d2.scale(tr11)).add(d3.scale(tr12));
            let t3 = c0.add(d2.scale(tr12)).add(d3.scale(tr11));
            let t5 = d5.scale(ti11).add(d4.scale(ti12));
            let t4 = d5.scale(ti12).sub(d4.scale(ti11));
            t2.add(t5).store(ch(up, 2));
            t2.sub_conj(t5).store_rev(ch(down, 1));
            t3.add(t4).store(ch(up, 4));
            t3.sub_conj(t4).store_rev(ch(down, 3));
        }
    }
}

struct RadB2;
impl<F: FftFloat> Radix<F> for RadB2 {
    const R: usize = 2;
    const FWD: bool = false;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let ido = s.ido;
        // SAFETY: indices are those of radb2.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_radix(a, b, k, 2));
            let ch = |a, b| s.ch.add(s.by_k(a, k, b));
            let (c0, c1) = (cc(0, 0), cc(ido - 1, 1));
            *ch(0, 0) = c0.add(c1);
            *ch(0, 1) = c0.sub(c1);
            if ido & 1 == 0 {
                *ch(ido - 1, 0) = cc(ido - 1, 0).scale(F::TWO);
                *ch(ido - 1, 1) = cc(0, 1).scale(-F::TWO);
            }
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radb2.
        unsafe {
            let c0 = V::load(s.cc.add(s.by_radix(up, 0, k, 2)));
            let c1 = V::load_rev(s.cc.add(s.by_radix(down, 1, k, 2)));
            let ch = |b| s.ch.add(s.by_k(up, k, b));
            c0.add_conj(c1).store(ch(0));
            c0.addsub(c1).mul_tw::<false>(s.tw::<V>(0, p)).store(ch(1));
        }
    }
}

struct RadB3;
impl<F: FftFloat> Radix<F> for RadB3 {
    const R: usize = 3;
    const FWD: bool = false;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        // SAFETY: indices are those of radb3.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_radix(a, b, k, 3));
            let ch = |b| s.ch.add(s.by_k(0, k, b));
            let c0 = cc(0, 0);
            let tr2 = cc(s.ido - 1, 1).scale(F::TWO);
            let cr2 = c0.add(tr2.scale(-F::HALF));
            *ch(0) = c0.add(tr2);
            let ci3 = cc(0, 2).scale(F::TWO * F::TW3I);
            *ch(2) = cr2.add(ci3);
            *ch(1) = cr2.sub(ci3);
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radb3.
        unsafe {
            let cc = |b| s.cc.add(s.by_radix(up, b, k, 3));
            let ch = |b| s.ch.add(s.by_k(up, k, b));
            let (c0, a) = (V::load(cc(0)), V::load(cc(2)));
            let b = V::load_rev(s.cc.add(s.by_radix(down, 1, k, 3)));
            let t2 = a.add_conj(b);
            let c2 = c0.add(t2.scale(-F::HALF));
            c0.add(t2).store(ch(0));
            let c3 = a.addsub(b).scale(F::TW3I).swap();
            // c2 + i * c3 and c2 - i * c3, with c3 already swapped
            let d2 = c2.addsub(c3);
            let d3 = c2.add_conj(c3);
            d2.mul_tw::<false>(s.tw::<V>(0, p)).store(ch(1));
            d3.mul_tw::<false>(s.tw::<V>(1, p)).store(ch(2));
        }
    }
}

struct RadB4;
impl<F: FftFloat> Radix<F> for RadB4 {
    const R: usize = 4;
    const FWD: bool = false;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let ido = s.ido;
        // SAFETY: indices are those of radb4.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_radix(a, b, k, 4));
            let ch = |a, b| s.ch.add(s.by_k(a, k, b));
            let (c0, c3) = (cc(0, 0), cc(ido - 1, 3));
            let (tr2, tr1) = (c0.add(c3), c0.sub(c3));
            let tr3 = cc(ido - 1, 1).scale(F::TWO);
            let tr4 = cc(0, 2).scale(F::TWO);
            *ch(0, 0) = tr2.add(tr3);
            *ch(0, 2) = tr2.sub(tr3);
            *ch(0, 3) = tr1.add(tr4);
            *ch(0, 1) = tr1.sub(tr4);
            if ido & 1 == 0 {
                let (c3, c1) = (cc(0, 3), cc(0, 1));
                let (ti1, ti2) = (c3.add(c1), c3.sub(c1));
                let (c0, c2) = (cc(ido - 1, 0), cc(ido - 1, 2));
                let (tr2, tr1) = (c0.add(c2), c0.sub(c2));
                *ch(ido - 1, 0) = tr2.add(tr2);
                *ch(ido - 1, 1) = tr1.sub(ti1).scale(F::SQRT2);
                *ch(ido - 1, 2) = ti2.add(ti2);
                *ch(ido - 1, 3) = tr1.add(ti1).scale(-F::SQRT2);
            }
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radb4.
        unsafe {
            let cc = |b| s.cc.add(s.by_radix(up, b, k, 4));
            let cc_rev = |b| s.cc.add(s.by_radix(down, b, k, 4));
            let ch = |b| s.ch.add(s.by_k(up, k, b));
            let (a, d) = (V::load(cc(0)), V::load_rev(cc_rev(3)));
            let (t2, t1) = (a.add_conj(d), a.addsub(d));
            let (c, b) = (V::load(cc(2)), V::load_rev(cc_rev(1)));
            let (t3, t4) = (c.add_conj(b), c.addsub(b).swap());
            t2.add(t3).store(ch(0));
            let c3 = t2.sub(t3);
            let c2 = t1.addsub(t4);
            let c4 = t1.add_conj(t4);
            c2.mul_tw::<false>(s.tw::<V>(0, p)).store(ch(1));
            c3.mul_tw::<false>(s.tw::<V>(1, p)).store(ch(2));
            c4.mul_tw::<false>(s.tw::<V>(2, p)).store(ch(3));
        }
    }
}

struct RadB5;
impl<F: FftFloat> Radix<F> for RadB5 {
    const R: usize = 5;
    const FWD: bool = false;

    #[inline(always)]
    unsafe fn ends<M: Mode<F>>(s: &Pass<F, M, Self>, k: usize) {
        let [(tr11, ti11), (tr12, ti12)] = F::TW5;
        // SAFETY: indices are those of radb5.
        unsafe {
            let cc = |a, b| *s.cc.add(s.by_radix(a, b, k, 5));
            let ch = |b| s.ch.add(s.by_k(0, k, b));
            let twice = |x: M::E| x.add(x);
            let c0 = cc(0, 0);
            let ti5 = twice(cc(0, 2));
            let ti4 = twice(cc(0, 4));
            let tr2 = twice(cc(s.ido - 1, 1));
            let tr3 = twice(cc(s.ido - 1, 3));
            *ch(0) = c0.add(tr2).add(tr3);
            let cr2 = c0.add(tr2.scale(tr11)).add(tr3.scale(tr12));
            let cr3 = c0.add(tr2.scale(tr12)).add(tr3.scale(tr11));
            let ci5 = ti5.scale(ti11).add(ti4.scale(ti12));
            let ci4 = ti5.scale(ti12).sub(ti4.scale(ti11));
            *ch(4) = cr2.add(ci5);
            *ch(1) = cr2.sub(ci5);
            *ch(3) = cr3.add(ci4);
            *ch(2) = cr3.sub(ci4);
        }
    }
    #[inline(always)]
    unsafe fn pairs<M: Mode<F>, V: CVec<F, E = M::E>>(s: &Pass<F, M, Self>, k: usize, p: usize) {
        let [(tr11, ti11), (tr12, ti12)] = F::TW5;
        let (up, down) = (Pass::<F, M, Self>::up(p), s.down(p));
        // SAFETY: indices are those of radb5.
        unsafe {
            let cc = |b| s.cc.add(s.by_radix(up, b, k, 5));
            let cc_rev = |b| s.cc.add(s.by_radix(down, b, k, 5));
            let ch = |b| s.ch.add(s.by_k(up, k, b));
            let c0 = V::load(cc(0));
            let (a, b) = (V::load(cc(2)), V::load_rev(cc_rev(1)));
            let (t2, t5) = (a.add_conj(b), a.addsub(b));
            let (a, b) = (V::load(cc(4)), V::load_rev(cc_rev(3)));
            let (t3, t4) = (a.add_conj(b), a.addsub(b));
            c0.add(t2).add(t3).store(ch(0));
            let c2 = c0.add(t2.scale(tr11)).add(t3.scale(tr12));
            let c3 = c0.add(t2.scale(tr12)).add(t3.scale(tr11));
            let c5 = t5.scale(ti11).add(t4.scale(ti12)).swap();
            let c4 = t5.scale(ti12).sub(t4.scale(ti11)).swap();
            let (d3, d4) = (c3.addsub(c4), c3.add_conj(c4));
            let (d2, d5) = (c2.addsub(c5), c2.add_conj(c5));
            d2.mul_tw::<false>(s.tw::<V>(0, p)).store(ch(1));
            d3.mul_tw::<false>(s.tw::<V>(1, p)).store(ch(2));
            d4.mul_tw::<false>(s.tw::<V>(2, p)).store(ch(3));
            d5.mul_tw::<false>(s.tw::<V>(3, p)).store(ch(4));
        }
    }
}

/// `radfg`: forward pass for any odd prime radix from 7. The result ends up in
/// `cc`.
///
/// # Safety
/// `cc` and `ch` must be valid for `ido * ip * l1` elements and not overlap;
/// `wa` must point to `(ip - 1) * ((ido - 1) / 2)` twiddle factors and `csarr`
/// to the `ip`-th roots of unity.
struct RadFG<F, M: Mode<F>> {
    ido: usize,
    ip: usize,
    l1: usize,
    cc: *mut M::E,
    ch: *mut M::E,
    wa: *const F,
    csarr: *const F,
}

impl<F: FftFloat, M: Mode<F>> Kernel for RadFG<F, M> {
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
            csarr,
        } = self;
        let ipph = ip.div_ceil(2);
        let idl1 = ido * l1;
        let half = (ido - 1) / 2;
        // SAFETY: indices are those of the C++ pass.
        unsafe {
            for j in 1..ipph {
                let jc = ip - j;
                for k in 0..l1 {
                    let a = cc.add(ido * k + idl1 * j);
                    let b = cc.add(ido * k + idl1 * jc);
                    let (x, y) = (*a, *b);
                    *b = y.sub(x);
                    *a = y.add(x);
                    for_span::<F, M, _>(
                        0,
                        half,
                        FoldTwiddled {
                            a: a.add(1),
                            b: b.add(1),
                            w1: wa.add(2 * (j - 1) * half),
                            w2: wa.add(2 * (jc - 1) * half),
                        },
                    );
                }
            }
            for_blocks(ip, idl1, M::W::SLOTS, |start, end| {
                combine_rows(ip, idl1, start, end, cc, ch, csarr);
                copy_nonoverlapping(cc.add(start), ch.add(start), end - start);
                sum_rows(ipph, idl1, start, end, cc, ch);
            });
            for k in 0..l1 {
                let c = cc.add(ido * ip * k);
                let h = ch.add(ido * k);
                copy_nonoverlapping(h, c, ido);
                for j in 1..ipph {
                    let j2 = 2 * j - 1;
                    let a = h.add(idl1 * j);
                    let b = h.add(idl1 * (ip - j));
                    let mirrored = c.add(ido * j2);
                    let direct = c.add(ido * (j2 + 1));
                    *mirrored.add(ido - 1) = *a;
                    *direct = *b;
                    for_span::<F, M, _>(
                        0,
                        half,
                        Unfold {
                            ido,
                            a,
                            b,
                            direct,
                            mirrored,
                        },
                    );
                }
            }
        }
    }
}

/// Multiplies two rows with twiddle factors and replaces them by their sum and
/// `i` times their difference.
struct FoldTwiddled<F, E> {
    a: *mut E,
    b: *mut E,
    w1: *const F,
    w2: *const F,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for FoldTwiddled<F, E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, p: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (a, b) = (self.a.add(2 * p), self.b.add(2 * p));
            let x = V::load(a).mul_tw::<true>(V::load_tw(self.w1.add(2 * p)));
            let y = V::load(b).mul_tw::<true>(V::load_tw(self.w2.add(2 * p)));
            x.add(y).store(a);
            x.rot_diff(y).store(b);
        }
    }
}

/// Last step of [`RadFG`]: back to half-complex order.
struct Unfold<E> {
    ido: usize,
    a: *const E,
    b: *const E,
    direct: *mut E,
    mirrored: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for Unfold<E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, p: usize) {
        let (up, down) = (2 * p + 1, self.ido - 2 * p - 3);
        // SAFETY: guaranteed by the caller.
        unsafe {
            let (a, b) = (V::load(self.a.add(up)), V::load(self.b.add(up)));
            a.add(b).store(self.direct.add(up));
            a.sub_conj(b).store_rev(self.mirrored.add(down));
        }
    }
}

/// `radbg`: backward pass for any odd prime radix from 7. The result ends up in
/// `ch`, but `cc` is overwritten.
///
/// # Safety
/// As for [`RadFG`].
struct RadBG<F, M: Mode<F>> {
    ido: usize,
    ip: usize,
    l1: usize,
    cc: *mut M::E,
    ch: *mut M::E,
    wa: *const F,
    csarr: *const F,
}

impl<F: FftFloat, M: Mode<F>> Kernel for RadBG<F, M> {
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
            csarr,
        } = self;
        let ipph = ip.div_ceil(2);
        let idl1 = ido * l1;
        let half = (ido - 1) / 2;
        // SAFETY: indices are those of the C++ pass.
        unsafe {
            for k in 0..l1 {
                let c = cc.add(ido * ip * k);
                let h = ch.add(ido * k);
                copy_nonoverlapping(c, h, ido);
                for j in 1..ipph {
                    let j2 = 2 * j - 1;
                    let a = h.add(idl1 * j);
                    let b = h.add(idl1 * (ip - j));
                    let mirrored = c.add(ido * j2).cast_const();
                    let direct = c.add(ido * (j2 + 1)).cast_const();
                    *a = (*mirrored.add(ido - 1)).scale(F::TWO);
                    *b = (*direct).scale(F::TWO);
                    for_span::<F, M, _>(
                        0,
                        half,
                        Fold {
                            ido,
                            direct,
                            mirrored,
                            a,
                            b,
                        },
                    );
                }
            }
            for_blocks(ip, idl1, M::W::SLOTS, |start, end| {
                combine_rows(ip, idl1, start, end, ch, cc, csarr);
                sum_rows(ipph, idl1, start, end, ch, ch);
            });
            for j in 1..ipph {
                let jc = ip - j;
                for k in 0..l1 {
                    let (at_j, at_jc) = (ido * k + idl1 * j, ido * k + idl1 * jc);
                    let (x, y) = (*cc.add(at_j), *cc.add(at_jc));
                    *ch.add(at_jc) = x.add(y);
                    *ch.add(at_j) = x.sub(y);
                    for_span::<F, M, _>(
                        0,
                        half,
                        UnfoldTwiddled {
                            a: cc.add(at_j + 1),
                            b: cc.add(at_jc + 1),
                            w1: wa.add(2 * (j - 1) * half),
                            w2: wa.add(2 * (jc - 1) * half),
                            out1: ch.add(at_j + 1),
                            out2: ch.add(at_jc + 1),
                        },
                    );
                }
            }
        }
    }
}

/// First step of [`RadBG`]: from half-complex order to sums and differences.
struct Fold<E> {
    ido: usize,
    direct: *const E,
    mirrored: *const E,
    a: *mut E,
    b: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for Fold<E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, p: usize) {
        let (up, down) = (2 * p + 1, self.ido - 2 * p - 3);
        // SAFETY: guaranteed by the caller.
        unsafe {
            let x = V::load(self.direct.add(up));
            let y = V::load_rev(self.mirrored.add(down));
            x.add_conj(y).store(self.a.add(up));
            x.addsub(y).store(self.b.add(up));
        }
    }
}

/// `out1 = (a + i * b) * w1`, `out2 = (a - i * b) * w2`
struct UnfoldTwiddled<F, E> {
    a: *const E,
    b: *const E,
    w1: *const F,
    w2: *const F,
    out1: *mut E,
    out2: *mut E,
}

impl<F: FftFloat, E: Elem<F>> Span<F> for UnfoldTwiddled<F, E> {
    type E = E;
    #[inline(always)]
    unsafe fn step<V: CVec<F, E = E>>(&self, p: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let a = V::load(self.a.add(2 * p));
            let b = V::load(self.b.add(2 * p)).swap();
            let w1 = V::load_tw(self.w1.add(2 * p));
            let w2 = V::load_tw(self.w2.add(2 * p));
            a.addsub(b).mul_tw::<false>(w1).store(self.out1.add(2 * p));
            a.add_conj(b)
                .mul_tw::<false>(w2)
                .store(self.out2.add(2 * p));
        }
    }
}

/// Splits `0..n` into blocks for loops that run over `ip` rows many times.
///
/// The elements of a row are independent of each other, but the C++ code passes
/// over all of them about `ip^2/8` times. Blocks keep that within the L1 cache.
#[inline(always)]
fn for_blocks(ip: usize, n: usize, slots: usize, mut f: impl FnMut(usize, usize)) {
    let block = (1024 / ip).max(4) * 2 * slots;
    let mut start = 0;
    while start < n {
        let end = n.min(start + block);
        f(start, end);
        start = end;
    }
}

/// The linear combinations of `radfg` and `radbg` for elements `start..end` of
/// each row: from rows of `src` to rows 1 to `ip - 1` of `dst`.
///
/// # Safety
/// `src` and `dst` must be valid for `ip` rows of `idl1` elements and not
/// overlap; `csarr` must point to the `ip`-th roots of unity.
#[inline(always)]
unsafe fn combine_rows<F: FftFloat, E: Elem<F>>(
    ip: usize,
    idl1: usize,
    start: usize,
    end: usize,
    src: *const E,
    dst: *mut E,
    csarr: *const F,
) {
    let ipph = ip.div_ceil(2);
    let n = end - start;
    // SAFETY: rows below `ip` and roots below `ip` exist. The slices of `src`
    // are initialised, and so are those of `dst` once `set2` and `set3` ran.
    unsafe {
        let row = |b: usize| core::slice::from_raw_parts(src.add(idl1 * b + start), n);
        let out = |b: usize| dst.add(idl1 * b + start);
        let root = |i: usize| (*csarr.add(2 * i), *csarr.add(2 * i + 1));
        for l in 1..ipph {
            let lc = ip - l;
            let (w1, w2) = (root(l), root(2 * l));
            set3(out(l), [row(0), row(1), row(2)], [w1.0, w2.0]);
            set2(out(lc), [row(ip - 1), row(ip - 2)], [w1.1, w2.1]);
            let y = core::slice::from_raw_parts_mut(out(l), n);
            let yc = core::slice::from_raw_parts_mut(out(lc), n);

            let mut iang = 2 * l;
            let mut next_root = || {
                iang += l;
                if iang >= ip {
                    iang -= ip;
                }
                root(iang)
            };
            let (mut j, mut jc) = (3, ip - 3);
            while j < ipph - 3 {
                let w = [next_root(), next_root(), next_root(), next_root()];
                add4(
                    y,
                    [row(j), row(j + 1), row(j + 2), row(j + 3)],
                    w.map(|w| w.0),
                );
                add4(
                    yc,
                    [row(jc), row(jc - 1), row(jc - 2), row(jc - 3)],
                    w.map(|w| w.1),
                );
                j += 4;
                jc -= 4;
            }
            while j < ipph - 1 {
                let w = [next_root(), next_root()];
                add2(y, [row(j), row(j + 1)], w.map(|w| w.0));
                add2(yc, [row(jc), row(jc - 1)], w.map(|w| w.1));
                j += 2;
                jc -= 2;
            }
            if j < ipph {
                let w = next_root();
                add1(y, row(j), w.0);
                add1(yc, row(jc), w.1);
            }
        }
    }
}

/// Adds rows 1 to `ipph - 1` of `src` to row 0 of `out`.
///
/// # Safety
/// `src` must be valid for `ipph` rows of `idl1` initialised elements and `out`
/// for one, which may be the first row of `src`.
#[inline(always)]
unsafe fn sum_rows<F: FftFloat, E: Elem<F>>(
    ipph: usize,
    idl1: usize,
    start: usize,
    end: usize,
    src: *const E,
    out: *mut E,
) {
    // SAFETY: row 0 is not among the ones that are read.
    unsafe {
        let y = core::slice::from_raw_parts_mut(out.add(start), end - start);
        for j in 1..ipph {
            let row = core::slice::from_raw_parts(src.add(idl1 * j + start), end - start);
            for (y, &a) in y.iter_mut().zip(row) {
                *y = y.add(a);
            }
        }
    }
}

/// `y = a + k0 * b + k1 * c`
///
/// # Safety
/// `y` must be valid for as many elements as the slices and not overlap them.
#[inline(always)]
unsafe fn set3<F: FftFloat, E: Elem<F>>(y: *mut E, [a, b, c]: [&[E]; 3], k: [F; 2]) {
    let n = a.len();
    let (b, c) = (&b[..n], &c[..n]);
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { *y.add(i) = a[i].add(b[i].scale(k[0])).add(c[i].scale(k[1])) };
    }
}

/// `y = k0 * a + k1 * b`
///
/// # Safety
/// As for [`set3`].
#[inline(always)]
unsafe fn set2<F: FftFloat, E: Elem<F>>(y: *mut E, [a, b]: [&[E]; 2], k: [F; 2]) {
    let n = a.len();
    let b = &b[..n];
    for i in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { *y.add(i) = a[i].scale(k[0]).add(b[i].scale(k[1])) };
    }
}

/// `y += k0 * a + k1 * b + k2 * c + k3 * d`
#[inline(always)]
fn add4<F: FftFloat, E: Elem<F>>(y: &mut [E], [a, b, c, d]: [&[E]; 4], k: [F; 4]) {
    let n = y.len();
    let (a, b, c, d) = (&a[..n], &b[..n], &c[..n], &d[..n]);
    for i in 0..n {
        let sum = a[i]
            .scale(k[0])
            .add(b[i].scale(k[1]))
            .add(c[i].scale(k[2]))
            .add(d[i].scale(k[3]));
        y[i] = y[i].add(sum);
    }
}

/// `y += k0 * a + k1 * b`
#[inline(always)]
fn add2<F: FftFloat, E: Elem<F>>(y: &mut [E], [a, b]: [&[E]; 2], k: [F; 2]) {
    let n = y.len();
    let (a, b) = (&a[..n], &b[..n]);
    for i in 0..n {
        y[i] = y[i].add(a[i].scale(k[0]).add(b[i].scale(k[1])));
    }
}

/// `y += k * a`
#[inline(always)]
fn add1<F: FftFloat, E: Elem<F>>(y: &mut [E], a: &[E], k: F) {
    for (y, a) in y.iter_mut().zip(a) {
        *y = y.add(a.scale(k));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::float::Engine;

    #[test]
    fn radices_in_the_order_of_the_cpp_code() {
        let expected: [(usize, &[usize]); 11] = [
            (1, &[]),
            (2, &[2]),
            (4, &[4]),
            (8, &[2, 4]),
            (16, &[4, 4]),
            (24, &[2, 4, 3]),
            (1000, &[2, 4, 5, 5, 5]),
            (1024, &[4, 4, 4, 4, 4]),
            (1155, &[3, 5, 7, 11]),
            (2 * 13 * 13, &[2, 13, 13]),
            (4 * 1009, &[4, 1009]),
        ];
        for (length, radices) in expected {
            assert_eq!(factorize(length), radices, "{length}");
        }
        for length in 1..3000 {
            assert_eq!(factorize(length).iter().product::<usize>(), length);
        }
    }

    /// Going block by block before or after any number of passes gives the same
    /// result, given the real data in another order.
    #[test]
    fn blocks_do_not_change_the_result() {
        fn check<const FWD: bool>(length: usize) {
            let plan = Rfftp::<f64>::new(length).unwrap();
            let run = |blocks: usize| {
                let place = |i: usize| length / blocks * (i % blocks) + i / blocks;
                let mut data = vec![0.0; length];
                for i in 0..length {
                    data[if FWD { place(i) } else { i }] = (i * i % 17) as f64 - 8.3;
                }
                let mut other = vec![0.0; length];
                let (p1, p2) = (data.as_mut_ptr(), other.as_mut_ptr());
                // SAFETY: the buffers have the right size, and every CPU will do.
                let result = unsafe { plan.passes::<<f64 as Engine>::One0, FWD>(blocks, p1, p2) };
                assert_eq!(result == p2, plan.result_in_second::<FWD>());
                let result = if result == p1 { data } else { other };
                (0..length)
                    .map(|i| result[if FWD { i } else { place(i) }].to_bits())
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
