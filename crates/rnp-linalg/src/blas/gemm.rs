//! General matrix products (`xGEMM`).
//!
//! The reference is `f2c_blas.c` for what is computed and OpenBLAS's
//! `interface/gemm.c` and `driver/level3` for how: operands are cut into blocks
//! that fit the caches (Goto's algorithm), `A` is copied into panels as wide as
//! the micro-kernel, and the kernels in `simd.rs` do the arithmetic.
//!
//! Floating point flags matter because `matmul` reports them. Padding lanes
//! therefore repeat a real row instead of holding zeros: `0 * inf` in a lane
//! nobody looks at would otherwise raise a bogus "invalid value".

use super::scratch::with_scratch;
use super::simd::{Kernel, Simd, SimdLevel, SimdReal, Tile, TileSet, fused, simd_level, transpose};
use super::threads::num_threads;
use crate::scalar::Scalar;
use rnp_math::Float;
use rnp_math::fpstatus;

/// A read-only operand of a product: element `(i, j)` is at
/// `ptr + i * rs + j * cs`, conjugated if `conj` is set.
#[derive(Clone, Copy)]
pub struct Operand<T> {
    /// Element `(0, 0)`.
    pub ptr: *const T,
    /// Distance between rows, in elements.
    pub rs: isize,
    /// Distance between columns, in elements.
    pub cs: isize,
    /// Whether to use the complex conjugate; ignored for real types.
    pub conj: bool,
}

impl<T> Operand<T> {
    /// A strided operand that is used as it is.
    #[inline(always)]
    pub fn new(ptr: *const T, rs: isize, cs: isize) -> Operand<T> {
        Operand {
            ptr,
            rs,
            cs,
            conj: false,
        }
    }

    #[inline(always)]
    fn t(self) -> Operand<T> {
        Operand {
            rs: self.cs,
            cs: self.rs,
            ..self
        }
    }

    #[inline(always)]
    pub(super) fn offset(self, i: usize, j: usize) -> Operand<T> {
        // The offsets stay inside the operand, which spans less than isize::MAX.
        let ptr = self
            .ptr
            .wrapping_offset(i as isize * self.rs + j as isize * self.cs);
        Operand { ptr, ..self }
    }
}

/// Products with up to this many scalar multiplications use plain loops if they
/// would need packing.
const TINY: usize = 64;
/// Matrices of up to this many bytes are used in place, without packing.
const DIRECT: usize = 32 << 10;
/// Products with fewer scalar multiplications than this never use threads.
const PARALLEL: usize = 192 * 192 * 192;

/// `C = alpha * A * B + beta * C` for an `m` x `k` matrix `A`, a `k` x `n` matrix
/// `B` and an `m` x `n` matrix `C`, all with arbitrary row and column strides.
///
/// `C` is not read if `beta` is zero, and `A` and `B` are not read if `alpha` is
/// zero. Large products are split over threads, see
/// [`set_num_threads`](super::set_num_threads).
///
/// # Safety
/// Every element of `A` and `B` must be valid for reads and every element of `C`
/// for reads and writes. The elements of `C` must be distinct and must not
/// overlap `A` or `B`.
pub unsafe fn gemm<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    // SAFETY: forwarded from the caller.
    unsafe {
        if k == 0 || alpha == T::zero() {
            scale(m, n, beta, c, rsc, csc);
            return;
        }
        // The kernels want the columns of C to be contiguous.
        if rsc == 1 || m == 1 {
            gemm_columns(m, n, k, alpha, a, b, beta, c, csc);
        } else if csc == 1 || n == 1 {
            gemm_columns(n, m, k, alpha, b.t(), a.t(), beta, c, rsc);
        } else {
            gemm_scattered(m, n, k, alpha, a, b, beta, c, rsc, csc);
        }
    }
}

/// Whether scaling by `alpha` changes nothing. A complex one still turns infinities
/// into NaN, as it does with OpenBLAS.
#[inline(always)]
pub(super) fn is_unit<T: Scalar>(alpha: T) -> bool {
    !T::COMPLEX && alpha == T::one()
}

/// Prepares `C` for adding a product to it. Returns whether it may hold anything,
/// so that the first product has to replace it.
#[inline]
unsafe fn start<T: Scalar>(m: usize, n: usize, beta: T, c: *mut T, ldc: isize) -> bool {
    if beta == T::zero() {
        return true;
    }
    // SAFETY: forwarded.
    unsafe { scale(m, n, beta, c, 1, ldc) };
    false
}

/// `C *= beta`, without reading `C` if `beta` is zero.
pub(super) unsafe fn scale<T: Scalar>(
    m: usize,
    n: usize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if beta == T::one() {
        return;
    }
    let (m, n, rsc, csc) = if rsc.unsigned_abs() <= csc.unsigned_abs() {
        (m, n, rsc, csc)
    } else {
        (n, m, csc, rsc)
    };
    for j in 0..n {
        let col = c.wrapping_offset(j as isize * csc);
        // SAFETY: the caller vouches for every element of C.
        unsafe {
            if beta == T::zero() {
                if rsc == 1 {
                    for i in 0..m {
                        *col.add(i) = T::zero();
                    }
                } else {
                    for i in 0..m {
                        *col.offset(i as isize * rsc) = T::zero();
                    }
                }
            } else {
                for i in 0..m {
                    let p = col.offset(i as isize * rsc);
                    *p = beta * *p;
                }
            }
        }
    }
}

/// Handles a `C` without contiguous rows or columns through a buffer.
unsafe fn gemm_scattered<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    // Column blocks keep the buffer small for large products.
    let width = n.min((1 << 16) / m.min(1 << 13) + 1);
    let mut buf = vec![T::zero(); m * width];
    let mut j0 = 0;
    while j0 < n {
        let w = width.min(n - j0);
        // SAFETY: the buffer holds `m * w` elements; the rest is forwarded.
        unsafe {
            let (one, zero) = (T::one(), T::zero());
            gemm_columns(
                m,
                w,
                k,
                alpha,
                a,
                b.offset(0, j0),
                zero,
                buf.as_mut_ptr(),
                m as isize,
            );
            for j in 0..w {
                for i in 0..m {
                    let p = c.offset(i as isize * rsc + (j0 + j) as isize * csc);
                    let x = buf[j * m + i];
                    // As in the kernels, a sum that starts from zero.
                    let old = if beta == zero {
                        zero
                    } else if beta == one {
                        *p
                    } else {
                        beta * *p
                    };
                    *p = old + x;
                }
            }
        }
        j0 += w;
    }
}

/// `gemm` for contiguous columns of `C`; splits large products over threads.
unsafe fn gemm_columns<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    beta: T,
    c: *mut T,
    ldc: isize,
) {
    let work = m.saturating_mul(n).saturating_mul(k);
    let threads = if work < PARALLEL {
        1
    } else {
        num_threads().min(work / (PARALLEL / 2))
    };
    if threads <= 1 {
        // SAFETY: forwarded.
        unsafe {
            let fresh = start(m, n, beta, c, ldc);
            // Copying A is not worth it if it fits the L1 cache anyway, or if it
            // is used for a few columns of C only.
            let small = m.saturating_mul(k).saturating_mul(size_of::<T>()) <= DIRECT || n <= 8;
            return if !T::COMPLEX && a.rs == 1 && small && work > 8 {
                gemm_direct(m, n, k, alpha, a, b, c, ldc, fresh);
            } else if work <= TINY {
                T::Real::dispatch(TinyProduct {
                    m,
                    n,
                    k,
                    alpha,
                    a,
                    b,
                    c,
                    ldc,
                    fresh,
                });
            } else {
                gemm_serial(m, n, k, alpha, a, b, c, ldc, fresh);
            };
        }
    }

    // Each thread computes some of the columns, or some of the rows, of C on its
    // own. The cuts respect the size of the micro-kernel.
    let tiles = tile_set::<T>(simd_level());
    let (total, unit) = if n >= m {
        (n, tiles.nr)
    } else {
        (m, tiles.mv * tiles.lanes)
    };
    let units = total.div_ceil(unit);
    let threads = threads.min(units);
    let job = Job {
        alpha,
        a,
        b,
        beta,
        c,
        ldc,
    };
    let part = |t: usize| {
        let lo = (units * t / threads * unit).min(total);
        let hi = (units * (t + 1) / threads * unit).min(total);
        // SAFETY: the parts of C are disjoint, and nobody writes A or B.
        unsafe {
            if n >= m {
                job.run(m, hi - lo, k, 0, lo);
            } else {
                job.run(hi - lo, n, k, lo, 0);
            }
        }
    };
    std::thread::scope(|scope| {
        let part = &part;
        let spawn = |t: usize| {
            let work = move || {
                fpstatus::clear();
                part(t);
                fpstatus::take()
            };
            // Without the resources for another thread this one does the work.
            std::thread::Builder::new()
                .spawn_scoped(scope, work)
                .map_err(|_| part(t))
                .ok()
        };
        let workers: Vec<_> = (1..threads).map(spawn).collect();
        part(0);
        // Exceptions in a worker must be visible to whoever called us.
        let mut flags = fpstatus::FpFlags::NONE;
        for worker in workers.into_iter().flatten() {
            match worker.join() {
                Ok(f) => flags |= f,
                Err(panic) => std::panic::resume_unwind(panic),
            }
        }
        if !flags.is_empty() {
            fpstatus::raise(flags);
        }
    });
}

/// The operands of a product that is split over threads.
#[derive(Clone, Copy)]
struct Job<T> {
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    beta: T,
    c: *mut T,
    ldc: isize,
}

// SAFETY: threads only read through `a` and `b`, and write disjoint parts of `c`.
unsafe impl<T: Sync + Send> Sync for Job<T> {}

impl<T: Scalar> Job<T> {
    /// Computes the `m` x `n` block of `C` at `(i, j)`.
    unsafe fn run(&self, m: usize, n: usize, k: usize, i: usize, j: usize) {
        if m == 0 || n == 0 {
            return;
        }
        // SAFETY: the block is inside C.
        unsafe {
            let c = self.c.offset(i as isize + j as isize * self.ldc);
            let fresh = start(m, n, self.beta, c, self.ldc);
            gemm_serial(
                m,
                n,
                k,
                self.alpha,
                self.a.offset(i, 0),
                self.b.offset(0, j),
                c,
                self.ldc,
                fresh,
            );
        }
    }
}

/// `C += alpha * A * B` with plain loops, for products too small to be worth
/// packing anything. As in the functions below, `fresh` means `C = 0 + alpha * A * B`.
struct TinyProduct<T> {
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    ldc: isize,
    fresh: bool,
}

impl<T: Scalar> Kernel<T::Real> for TinyProduct<T> {
    type Out = ();

    /// Rounds real numbers like the other kernels.
    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let TinyProduct { a, b, .. } = self;
        let unit = is_unit(self.alpha);
        for j in 0..self.n {
            for i in 0..self.m {
                let mut sum = T::zero();
                // SAFETY: the caller vouches for all elements.
                unsafe {
                    let (mut pa, mut pb) = (
                        a.ptr.wrapping_offset(i as isize * a.rs),
                        b.ptr.wrapping_offset(j as isize * b.cs),
                    );
                    for _ in 0..self.k {
                        sum = fused::<S, T>((*pa).conj_if(a.conj), (*pb).conj_if(b.conj), sum);
                        pa = pa.wrapping_offset(a.cs);
                        pb = pb.wrapping_offset(b.rs);
                    }
                    let p = self.c.offset(i as isize + j as isize * self.ldc);
                    let old = if self.fresh { T::zero() } else { *p };
                    *p = old + if unit { sum } else { self.alpha * sum };
                }
            }
        }
    }
}

/// `C += alpha * A * B` for real matrices, reading contiguous columns of `A` in
/// place.
unsafe fn gemm_direct<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    ldc: isize,
    fresh: bool,
) {
    /// Steps of the inner dimension per pass.
    const KC: usize = 256;
    let tiles = tile_set::<T>(simd_level());
    let (lanes, nr) = (tiles.lanes, tiles.nr);
    let mr = tiles.mv * lanes;
    let mut p = 0;
    while p < k {
        let kb = KC.min(k - p);
        let mut j = 0;
        while j < n {
            let w = nr.min(n - j);
            let mut tile = Tile {
                k: kb,
                a: a.offset(0, p).ptr as *const T::Real,
                a_col: a.cs,
                padded: false,
                b: b.offset(p, j).ptr as *const T::Real,
                b_row: b.rs,
                b_col: b.cs,
                alpha,
                c: c.wrapping_offset(j as isize * ldc),
                ldc,
                last: lanes,
                fresh: fresh && p == 0,
            };
            let mut i = 0;
            while i < m {
                let h = mr.min(m - i);
                let vectors = tiles.vectors(h);
                tile.last = h - (vectors - 1) * lanes;
                // SAFETY: the tile lies inside C, and rows `i..i + h` inside A.
                unsafe { tiles.table[(vectors - 1) * nr + w - 1](&tile) };
                tile.a = tile.a.wrapping_add(h);
                tile.c = tile.c.wrapping_add(h);
                i += h;
            }
            j += w;
        }
        p += kb;
    }
}

/// The micro-kernels for an instruction set, which must come from [`simd_level`].
#[inline]
fn tile_set<T: Scalar>(level: SimdLevel) -> TileSet<T> {
    struct Query<T>(core::marker::PhantomData<T>);
    impl<T: Scalar> Kernel<T::Real> for Query<T> {
        type Out = TileSet<T>;
        #[inline(always)]
        unsafe fn run<S: Simd<E = T::Real>>(self) -> TileSet<T> {
            S::tiles::<T>()
        }
    }
    // SAFETY: the CPU supports the level, and the kernel has no operands.
    unsafe { T::Real::dispatch_at(level, Query(core::marker::PhantomData)) }
}

/// Block sizes: `kc` steps of the inner dimension, `mc` rows, `nc` columns.
///
/// A micro-panel of `B` (`kc * nr`) should take at most half of the L1 cache, a
/// block of `A` (`kc * mc`) at most half of L2.
fn blocking<T: Scalar>(level: SimdLevel, tiles: &TileSet<T>) -> (usize, usize, usize) {
    let size = size_of::<T>();
    let (l1, l2) = match level {
        SimdLevel::Avx512 => (48 << 10, 1 << 20),
        _ => (32 << 10, 512 << 10),
    };
    let kc = (l1 / 2 / (tiles.nr * size)).clamp(64, 512) / 8 * 8;
    let mr = tiles.mv * tiles.lanes;
    let mc = (l2 / 2 / (kc * size)).max(mr) / mr * mr;
    let nc = 4096 / tiles.nr * tiles.nr;
    (kc, mc, nc)
}

/// `C += alpha * A * B` on one thread.
unsafe fn gemm_serial<T: Scalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: Operand<T>,
    b: Operand<T>,
    c: *mut T,
    ldc: isize,
    fresh: bool,
) {
    // The layout of the panels depends on the level, which must not change meanwhile.
    let level = simd_level();
    let tiles = tile_set::<T>(level);
    let (mr, nr) = (tiles.mv * tiles.lanes, tiles.nr);
    let rows = tiles.vectors(m) * tiles.lanes;
    let (kc, mc, nc) = if m.max(n).max(k) <= 64 {
        // The sizes of the blocks take several divisions to compute.
        (k, rows, n)
    } else {
        blocking(level, &tiles)
    };

    // Copying B only pays off if every element is used many times. Until then
    // the kernels read it in place, unless it needs conjugating.
    let pack_b = b.conj || (m > 4 * mr && n.saturating_mul(k) > 4096);
    let a_len = mc.min(rows) * kc.min(k);
    let b_len = if pack_b { nc.min(n) * kc.min(k) } else { 0 };
    let reals = (a_len.next_multiple_of(16) + b_len) * T::PARTS;

    with_scratch(reals * size_of::<T::Real>(), |buf| {
        let pa = buf as *mut T::Real;
        // SAFETY: the buffer holds both blocks; the rest is forwarded.
        unsafe {
            let pb = pa.add(a_len.next_multiple_of(16) * T::PARTS);
            let mut jc = 0;
            while jc < n {
                let nb = nc.min(n - jc);
                let mut pc = 0;
                while pc < k {
                    let kb = kc.min(k - pc);
                    let bb = b.offset(pc, jc);
                    if pack_b {
                        T::Real::dispatch_at(
                            level,
                            PackB {
                                k: kb,
                                n: nb,
                                nr,
                                b: bb,
                                out: pb,
                            },
                        );
                    }
                    let mut ic = 0;
                    while ic < m {
                        let mb = mc.min(m - ic);
                        T::Real::dispatch_at(
                            level,
                            PackA {
                                m: mb,
                                k: kb,
                                mr,
                                a: a.offset(ic, pc),
                                out: pa,
                            },
                        );
                        let c = c.offset(ic as isize + jc as isize * ldc);
                        let packed = pack_b.then_some(pb as *const T::Real);
                        let fresh = fresh && pc == 0;
                        macro_kernel(&tiles, mb, nb, kb, alpha, pa, bb, packed, c, ldc, fresh);
                        ic += mb;
                    }
                    pc += kb;
                }
                jc += nb;
            }
        }
    });
}

/// Multiplies a packed block of `A` with a block of `B`.
unsafe fn macro_kernel<T: Scalar>(
    tiles: &TileSet<T>,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    pa: *const T::Real,
    b: Operand<T>,
    packed: Option<*const T::Real>,
    c: *mut T,
    ldc: isize,
    fresh: bool,
) {
    let (lanes, nr) = (tiles.lanes, tiles.nr);
    let mr = tiles.mv * lanes;
    let parts = T::PARTS as isize;
    let mut j = 0;
    while j < n {
        let w = nr.min(n - j);
        let (bp, b_row, b_col) = match packed {
            // Panels are stored one after the other.
            Some(pb) => (pb.wrapping_add(j * k * T::PARTS), w as isize, 1),
            None => (b.offset(0, j).ptr as *const T::Real, b.rs, b.cs),
        };
        let mut tile = Tile {
            k,
            a: pa,
            a_col: 0,
            padded: true,
            b: bp,
            b_row: b_row * parts,
            b_col: b_col * parts,
            alpha,
            c,
            ldc,
            last: lanes,
            fresh,
        };
        let mut i = 0;
        while i < m {
            let h = mr.min(m - i);
            let vectors = tiles.vectors(h);
            tile.last = h - (vectors - 1) * lanes;
            tile.a_col = (vectors * lanes) as isize * parts;
            // SAFETY: the tile lies inside C, and panels are `mr` rows wide.
            unsafe {
                tile.a = pa.add(i * k * T::PARTS);
                tile.c = c.offset(i as isize + j as isize * ldc);
                tiles.table[(vectors - 1) * nr + w - 1](&tile);
            }
            i += h;
        }
        j += w;
    }
}

/// Copies a block of `A` into panels of `mr` rows, column after column.
///
/// The last panel is only as wide as the vectors it needs; its unused lanes
/// repeat the last row. Complex numbers are stored as one vector of real parts
/// followed by one of imaginary parts.
struct PackA<T: Scalar> {
    m: usize,
    k: usize,
    mr: usize,
    a: Operand<T>,
    out: *mut T::Real,
}

impl<T: Scalar> Kernel<T::Real> for PackA<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let PackA {
            m,
            k,
            mr,
            a,
            mut out,
        } = self;
        let mut i = 0;
        while i < m {
            let h = mr.min(m - i);
            let whole = h / S::N;
            let rest = h % S::N;
            let src = a.offset(i, 0);
            if a.rs == 1 {
                for p in 0..k {
                    let col = src.ptr.wrapping_offset(p as isize * a.cs);
                    // SAFETY: rows `i..i + h` of column `p` exist, and the panel
                    // has room for whole vectors.
                    unsafe {
                        for v in 0..whole {
                            pack_vector::<S, T>(col.add(v * S::N), a.conj, out);
                            out = out.add(S::N * T::PARTS);
                        }
                        if rest > 0 {
                            let at = |l: usize| *col.add(whole * S::N + l.min(rest - 1));
                            pack_lanes::<S, T>(at, a.conj, out);
                            out = out.add(S::N * T::PARTS);
                        }
                    }
                }
            } else if a.cs == 1 {
                // SAFETY: as above.
                unsafe { pack_rows::<S, T>(h, k, src, out) };
                out = out.wrapping_add(h.next_multiple_of(S::N) * k * T::PARTS);
            } else {
                for p in 0..k {
                    let col = src.ptr.wrapping_offset(p as isize * a.cs);
                    let mut left = h;
                    let mut row = col;
                    while left > 0 {
                        let last = left.min(S::N) - 1;
                        // SAFETY: as above.
                        unsafe {
                            let at = |l: usize| *row.wrapping_offset(l.min(last) as isize * a.rs);
                            pack_lanes::<S, T>(at, a.conj, out);
                            out = out.add(S::N * T::PARTS);
                        }
                        row = row.wrapping_offset(S::N as isize * a.rs);
                        left -= last + 1;
                    }
                }
            }
            i += h;
        }
    }
}

/// Packs `h` contiguous rows of `k` elements into a panel, `S::N` rows and `S::N`
/// reals at a time.
#[inline(always)]
unsafe fn pack_rows<S: Simd, T: Scalar<Real = S::E>>(
    h: usize,
    k: usize,
    a: Operand<T>,
    out: *mut S::E,
) {
    let width = h.next_multiple_of(S::N) * T::PARTS;
    let step = S::N / T::PARTS;
    let mut i = 0;
    // SAFETY: the caller vouches for the rows and a panel of whole vectors.
    unsafe {
        while i < h {
            let last = (h - i).min(S::N) - 1;
            let row = |l: usize| a.ptr.wrapping_offset((i + l.min(last)) as isize * a.rs);
            let out = out.add(i * T::PARTS);
            let mut p = 0;
            while step > 0 && k - p >= step {
                let mut v = [S::zero(); 16];
                for l in 0..S::N {
                    v[l] = S::load(row(l).add(p) as *const S::E);
                }
                transpose::<S>(&mut v);
                for l in 0..S::N {
                    // Odd vectors hold imaginary parts.
                    let x = if T::COMPLEX && a.conj && l % 2 == 1 {
                        S::mul(v[l], S::splat(-S::E::ONE))
                    } else {
                        v[l]
                    };
                    let (q, part) = (p + l / T::PARTS, l % T::PARTS);
                    S::store(out.add(q * width + part * S::N), x);
                }
                p += step;
            }
            while p < k {
                pack_lanes::<S, T>(|l| *row(l).add(p), a.conj, out.add(p * width));
                p += 1;
            }
            i += last + 1;
        }
    }
}

/// Packs `S::N` contiguous elements.
#[inline(always)]
unsafe fn pack_vector<S: Simd, T: Scalar<Real = S::E>>(p: *const T, conj: bool, out: *mut S::E) {
    let p = p as *const S::E;
    // SAFETY: the caller vouches for `S::N` elements at both ends.
    unsafe {
        if T::COMPLEX {
            let (re, im) = S::deinterleave(S::load(p), S::load(p.add(S::N)));
            S::store(out, re);
            let im = if conj {
                S::mul(im, S::splat(-S::E::ONE))
            } else {
                im
            };
            S::store(out.add(S::N), im);
        } else {
            S::store(out, S::load(p));
        }
    }
}

/// Packs `S::N` elements given by a function.
#[inline(always)]
unsafe fn pack_lanes<S: Simd, T: Scalar<Real = S::E>>(
    at: impl Fn(usize) -> T,
    conj: bool,
    out: *mut S::E,
) {
    for l in 0..S::N {
        let x = at(l).conj_if(conj);
        // SAFETY: the caller vouches for `S::N` elements at `out`.
        unsafe {
            *out.add(l) = x.re();
            if T::COMPLEX {
                *out.add(S::N + l) = x.im();
            }
        }
    }
}

/// Copies a block of `B` into panels of `nr` columns, row after row. The last
/// panel is as wide as the columns that are left.
struct PackB<T: Scalar> {
    k: usize,
    n: usize,
    nr: usize,
    b: Operand<T>,
    out: *mut T::Real,
}

impl<T: Scalar> Kernel<T::Real> for PackB<T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let PackB { k, n, nr, b, out } = self;
        let mut out = out as *mut T;
        let mut j = 0;
        while j < n {
            let w = nr.min(n - j);
            let src = b.offset(0, j);
            for p in 0..k {
                let row = src.ptr.wrapping_offset(p as isize * b.rs);
                for l in 0..w {
                    // SAFETY: the element exists, and the panel has room for it.
                    unsafe {
                        let x = *row.wrapping_offset(l as isize * b.cs);
                        *out = x.conj_if(b.conj);
                        out = out.add(1);
                    }
                }
            }
            j += w;
        }
    }
}
