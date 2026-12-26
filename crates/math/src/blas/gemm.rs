//! The general matrix product (`?gemm` of `f2c_blas.c`), organised as in
//! GotoBLAS: blocks of `A` and `B` are packed so that they stay in cache, and a
//! micro-kernel does the arithmetic.

use std::mem::MaybeUninit;
use std::ops::Range;

use super::Uplo;
use super::kernel::{self, Kernels, NEGATE_IMAG, OVERWRITE};
use super::level1::scale_matrix;
use super::level2::gemv_conj;
use super::scalar::BlasScalar;
use super::scratch::Scratch;
use crate::parallel::{self, SyncPtr};

/// Bytes of a packed block of `A`: about half of a second level cache.
const A_BLOCK_BYTES: usize = 512 << 10;
/// Bytes of a packed block of `B`, which lives in the last level cache.
const B_BLOCK_BYTES: usize = 8 << 20;
/// Products of real numbers that are worth a thread of their own: some ten
/// microseconds of work, about what it takes to wake a thread up.
pub(super) const WORK_PER_CHUNK: usize = 1 << 20;
/// Up to this many products of real numbers, `B` is used where it is.
const UNPACKED_B_WORK: usize = 64 * 64 * 64;
/// Up to this many products of real numbers, `A` is used where it is if its
/// columns are contiguous.
const UNPACKED_A_WORK: usize = 64 * 64 * 64;

/// Length of the inner products summed in one go. Changing it changes rounding.
fn block_k<T: BlasScalar>() -> usize {
    match size_of::<T>() {
        4 => 512,
        8 => 384,
        _ => 256,
    }
}

/// A little work space on the stack.
#[repr(align(64))]
struct Local(MaybeUninit<[u8; 2048]>);

/// Operands of a product whose `C` has contiguous columns (`rsc == 1`), or an
/// arbitrary layout.
#[derive(Clone, Copy)]
struct Product<T> {
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: SyncPtr<T>,
    rsa: isize,
    csa: isize,
    conj_a: bool,
    b: SyncPtr<T>,
    rsb: isize,
    csb: isize,
    c: SyncPtr<T>,
    rsc: isize,
    csc: isize,
    /// The part of `C` to compute, or `None` for all of it.
    triangle: Option<Triangle>,
    /// `NEGATE_IMAG` and, if `C` is to be overwritten, `OVERWRITE`.
    flags: u8,
}

/// `C = alpha * op(A) * op(B) + beta * C`, where `op` conjugates if the flag is
/// set, `A` is `m` by `k`, `B` is `k` by `n` and `C` is `m` by `n`.
///
/// Element `(i, j)` of `A` is at `a + i * rsa + j * csa`, and so on: transpose
/// an operand by exchanging its strides. `C` is not read if `beta` is zero.
/// The result does not depend on the number of threads.
///
/// # Safety
/// Every element of the three matrices must be in bounds and aligned; `C` must
/// have distinct elements and must not overlap `A` or `B`.
pub unsafe fn gemm<T: BlasScalar>(
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    conj_a: bool,
    b: *const T,
    rsb: isize,
    csb: isize,
    conj_b: bool,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    let (a, b) = ((a, rsa, csa, conj_a), (b, rsb, csb, conj_b));
    product(None, m, n, k, alpha, a, b, beta, c, rsc, csc)
}

/// Pointer, strides and whether to conjugate.
pub(super) type Factor<T> = (*const T, isize, isize, bool);

/// `C += alpha * op(A) * op(B)` for one triangle of the `n` by `n` matrix `C`.
/// The other triangle is neither read nor written.
pub(super) unsafe fn gemm_triangle<T: BlasScalar>(
    uplo: Uplo,
    n: usize,
    k: usize,
    alpha: T,
    a: Factor<T>,
    b: Factor<T>,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if n == 0 || k == 0 || alpha == T::ZERO {
        return;
    }
    let triangle = Some(Triangle { lower: uplo == Uplo::Lower, below: 0 });
    product(triangle, n, n, k, alpha, a, b, T::ONE, c, rsc, csc)
}

/// The elements of `C` to compute if not all.
#[derive(Clone, Copy)]
struct Triangle {
    lower: bool,
    /// How far the first element of the part of `C` at hand is below the
    /// diagonal.
    below: isize,
}

impl Triangle {
    /// Which of the `rows` rows from row `i` on have elements in some of the
    /// `cols` columns from column `j` on.
    #[inline(always)]
    fn rows(&self, i: usize, rows: usize, j: usize, cols: usize) -> Range<usize> {
        let below = self.below + i as isize - j as isize;
        if self.lower {
            (-below).clamp(0, rows as isize) as usize..rows
        } else {
            0..(cols as isize - below).clamp(0, rows as isize) as usize
        }
    }

    /// Whether all elements of these rows and columns belong to it.
    #[inline(always)]
    fn contains(&self, i: usize, rows: usize, j: usize, cols: usize) -> bool {
        let below = self.below + i as isize - j as isize;
        if self.lower { below >= cols as isize - 1 } else { below + rows as isize <= 1 }
    }
}

unsafe fn product<T: BlasScalar>(
    triangle: Option<Triangle>,
    m: usize,
    n: usize,
    k: usize,
    alpha: T,
    (a, rsa, csa, conj_a): Factor<T>,
    (b, rsb, csb, conj_b): Factor<T>,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    if k == 0 || alpha == T::ZERO {
        return scale_matrix(m, n, beta, c, rsc, csc);
    }
    // A matrix times a vector.
    if n == 1 {
        return gemv_conj(conj_a, m, k, alpha, a, rsa, csa, conj_b, b, rsb, beta, c, rsc);
    }
    if m == 1 {
        return gemv_conj(conj_b, n, k, alpha, b, csb, rsb, conj_a, a, csa, beta, c, csc);
    }

    let mut p = Product {
        m,
        n,
        k,
        alpha,
        a: SyncPtr::from_const(a),
        rsa,
        csa,
        conj_a,
        b: SyncPtr::from_const(b),
        rsb,
        csb,
        c: SyncPtr::new(c),
        rsc,
        csc,
        triangle,
        flags: if conj_b && T::IS_COMPLEX { NEGATE_IMAG } else { 0 },
    };
    // The kernels conjugate `A` while packing and otherwise only whole products:
    // op(A) * conj(B) = conj(conj(op(A)) * B).
    p.conj_a = conj_a != conj_b;
    // They want contiguous columns of `C`; C^T = B^T * A^T.
    if rsc.unsigned_abs() != 1 && csc.unsigned_abs() == 1 {
        p = Product {
            m: n,
            n: m,
            a: p.b,
            rsa: csb,
            csa: rsb,
            conj_a: conj_a != conj_b,
            b: p.a,
            rsb: csa,
            csb: rsa,
            rsc: csc,
            csc: rsc,
            triangle: triangle.map(|t| Triangle { lower: !t.lower, ..t }),
            flags: if conj_a && T::IS_COMPLEX { NEGATE_IMAG } else { 0 },
            ..p
        };
    }
    if p.rsc == -1 && triangle.is_none() {
        let last = p.m as isize - 1;
        p.c = SyncPtr::new(p.c.get().offset(last * p.rsc));
        p.a = SyncPtr::new(p.a.get().offset(last * p.rsa));
        p.rsc = 1;
        p.rsa = -p.rsa;
    }
    if beta == T::ZERO {
        p.flags |= OVERWRITE;
    } else if beta != T::ONE {
        scale_matrix(p.m, p.n, beta, p.c.get(), p.rsc, p.csc);
    }

    let kernels = kernel::current::<T>();
    let work = p.m.saturating_mul(p.n).saturating_mul(k).saturating_mul(work_factor::<T>());
    let work = if triangle.is_some() { work / 2 } else { work };
    if work >= 2 * WORK_PER_CHUNK && parallel::max_threads() > 1 && !parallel::in_parallel() {
        p.run_parallel(kernels, work);
    } else {
        p.run(kernels, work);
    }
}

/// Real products per product of `T`.
fn work_factor<T: BlasScalar>() -> usize {
    if T::IS_COMPLEX { 4 } else { 1 }
}

/// Where a kernel finds its panels of `A`.
#[derive(Clone, Copy)]
struct ASource<T> {
    /// Packed panels, or the matrix itself.
    ptr: *const T,
    /// Distance between columns if `ptr` is the matrix itself.
    direct: Option<isize>,
    /// The packed last panel if `direct` and the height is not a multiple of
    /// the vector length.
    tail: *const T,
}

/// Where a kernel finds its panels of `B`.
#[derive(Clone, Copy)]
struct BSource<T> {
    ptr: *const T,
    /// `(rsb, csb)` if `ptr` is the matrix itself instead of packed panels.
    direct: Option<(isize, isize)>,
}

impl<T: BlasScalar> Product<T> {
    /// The product of rows `i..i + m` of `A` and columns `j..j + n` of `B`.
    unsafe fn part(&self, i: usize, m: usize, j: usize, n: usize) -> Self {
        let (i, j) = (i as isize, j as isize);
        Product {
            m,
            n,
            a: SyncPtr::new(self.a.get().offset(i * self.rsa)),
            b: SyncPtr::new(self.b.get().offset(j * self.csb)),
            c: SyncPtr::new(self.c.get().offset(i * self.rsc + j * self.csc)),
            triangle: self.triangle.map(|t| Triangle { below: t.below + i - j, ..t }),
            ..*self
        }
    }

    /// Rows of `A` packed at once for blocks of `kc` columns.
    fn block_m(kernels: &Kernels<T>, kc: usize) -> usize {
        let mr = kernels.lanes * kernels.vr;
        let rows = A_BLOCK_BYTES / (size_of::<T>() * kc);
        (rows / mr).max(1) * mr
    }

    /// Columns of `B` packed at once.
    fn block_n(kernels: &Kernels<T>) -> usize {
        B_BLOCK_BYTES / (size_of::<T>() * block_k::<T>()) / kernels.nr * kernels.nr
    }

    /// Compute the product on this thread.
    unsafe fn run(&self, kernels: &Kernels<T>, work: usize) {
        let nc = Self::block_n(kernels);
        // Packing `B` pays off once each of its elements is used often enough.
        let pack_b = work > UNPACKED_B_WORK;
        for j in (0..self.n).step_by(nc) {
            let part = self.part(0, self.m, j, (self.n - j).min(nc));
            let packed = pack_b.then(|| Scratch::<T>::new(part.n * part.k.min(block_k::<T>())));
            for (l, kc) in blocks(self.k, block_k::<T>()) {
                let b = part.b.get().offset(l as isize * self.rsb);
                let b = match &packed {
                    Some(space) => {
                        part.pack_b(kernels, b, kc, 0, part.n.div_ceil(kernels.nr), space.ptr());
                        BSource { ptr: space.ptr().cast_const(), direct: None }
                    }
                    None => BSource { ptr: b.cast_const(), direct: Some((self.rsb, self.csb)) },
                };
                part.rows(kernels, l, kc, b, work <= UNPACKED_A_WORK);
            }
        }
    }

    /// Compute the product on several threads. Every element of `C` still goes
    /// through the same operations as in [`Product::run`].
    unsafe fn run_parallel(&self, kernels: &Kernels<T>, work: usize) {
        let mr = kernels.lanes * kernels.vr;
        let row_panels = self.m.div_ceil(mr);
        let col_panels = self.n.div_ceil(kernels.nr);
        let threads = parallel::max_threads();
        if row_panels < 2 * threads && col_panels > row_panels {
            // A wide product: give each thread its own columns. The small `A`
            // is packed once per thread.
            let min = (WORK_PER_CHUNK / (work / col_panels).max(1)).max(1);
            parallel::for_each_range(col_panels, min, |r| {
                let j = r.start * kernels.nr;
                let part = self.part(0, self.m, j, (r.end * kernels.nr).min(self.n) - j);
                part.run(kernels, usize::MAX);
            });
            return;
        }
        // Share the packed `B`, and give each thread its own rows.
        let nc = Self::block_n(kernels);
        let min = (WORK_PER_CHUNK / (work / row_panels).max(1)).max(1);
        for j in (0..self.n).step_by(nc) {
            let part = self.part(0, self.m, j, (self.n - j).min(nc));
            let space = Scratch::<T>::new(part.n * part.k.min(block_k::<T>()));
            let packed = SyncPtr::new(space.ptr());
            for (l, kc) in blocks(self.k, block_k::<T>()) {
                let panels = part.n.div_ceil(kernels.nr);
                let min_panels = (64 * 1024 / (kc * kernels.nr)).max(1);
                parallel::for_each_range(panels, min_panels, |r| {
                    let b = part.b.get().offset(l as isize * self.rsb);
                    part.pack_b(kernels, b, kc, r.start, r.end, packed.get());
                });
                parallel::for_each_range(row_panels, min, |r| {
                    let i = r.start * mr;
                    let rows = part.part(i, (r.end * mr).min(self.m) - i, 0, part.n);
                    let b = BSource { ptr: packed.get().cast_const(), direct: None };
                    rows.rows(kernels, l, kc, b, false);
                });
            }
        }
    }

    /// Pack panels `first..last` of `kc` rows of `B` starting at `b`.
    unsafe fn pack_b(
        &self,
        kernels: &Kernels<T>,
        b: *const T,
        kc: usize,
        first: usize,
        last: usize,
        dst: *mut T,
    ) {
        for panel in first..last {
            let j = panel * kernels.nr;
            let cols = (self.n - j).min(kernels.nr);
            let src = b.offset(j as isize * self.csb);
            (kernels.pack_b)(cols, kc, src, self.rsb, self.csb, dst.add(j * kc));
        }
    }

    /// Add the products with columns `l..l + kc` of `A` to all rows of `C`.
    unsafe fn rows(&self, kernels: &Kernels<T>, l: usize, kc: usize, b: BSource<T>, small: bool) {
        let mr = kernels.lanes * kernels.vr;
        let a = self.a.get().cast_const().offset(l as isize * self.csa);
        let flags = if l == 0 { self.flags } else { self.flags & !OVERWRITE };
        // Complex kernels need real and imaginary parts apart.
        if small && self.rsa == 1 && !T::IS_COMPLEX {
            let tail = self.m % mr;
            let height = tail.next_multiple_of(kernels.lanes);
            let mut source = ASource { ptr: a, direct: Some(self.csa), tail: std::ptr::null() };
            // Tiny products should not pay for a visit to the allocator.
            let mut local = Local(MaybeUninit::uninit());
            let space;
            if height != tail {
                let to = if height * kc * size_of::<T>() <= size_of::<Local>() {
                    local.0.as_mut_ptr().cast::<T>()
                } else {
                    space = Scratch::<T>::new(height * kc);
                    space.ptr()
                };
                let src = a.add(self.m - tail);
                (kernels.pack_a)(height, tail, kc, src, 1, self.csa, false, to);
                source.tail = to;
            }
            self.block(kernels, kc, source, b, flags);
            return;
        }
        let mc = Self::block_m(kernels, kc).min(self.m.next_multiple_of(kernels.lanes));
        let space = Scratch::<T>::new(mc * kc);
        for i in (0..self.m).step_by(mc) {
            let m = (self.m - i).min(mc);
            for top in (0..m).step_by(mr) {
                let rows = (m - top).min(mr);
                (kernels.pack_a)(
                    rows.next_multiple_of(kernels.lanes),
                    rows,
                    kc,
                    a.offset((i + top) as isize * self.rsa),
                    self.rsa,
                    self.csa,
                    self.conj_a,
                    space.ptr().add(top * kc),
                );
            }
            let source = ASource { ptr: space.ptr(), direct: None, tail: std::ptr::null() };
            self.part(i, m, 0, self.n).block(kernels, kc, source, b, flags);
        }
    }

    /// Run the micro-kernel over a block of `A` and all columns of `B`.
    unsafe fn block(
        &self,
        kernels: &Kernels<T>,
        kc: usize,
        a: ASource<T>,
        b: BSource<T>,
        flags: u8,
    ) {
        let mr = kernels.lanes * kernels.vr;
        // For tiles across a diagonal or without contiguous columns.
        let tile =
            (self.rsc != 1 || self.triangle.is_some()).then(|| Scratch::<T>::new(mr * kernels.nr));
        for j in (0..self.n).step_by(kernels.nr) {
            let cols = (self.n - j).min(kernels.nr);
            let (bp, rsb, csb) = match b.direct {
                Some((rsb, csb)) => (b.ptr.offset(j as isize * csb), rsb, csb),
                None => (b.ptr.add(j * kc), cols as isize, 1),
            };
            for i in (0..self.m).step_by(mr) {
                let rows = (self.m - i).min(mr);
                let height = rows.next_multiple_of(kernels.lanes);
                let (ap, inca) = match a.direct {
                    Some(csa) if height == rows => (a.ptr.add(i), csa),
                    Some(_) => (a.tail, height as isize),
                    None => (a.ptr.add(i * kc), height as isize),
                };
                // Skip vectors without elements of the triangle.
                let part = match self.triangle {
                    Some(t) => t.rows(i, rows, j, cols),
                    None => 0..rows,
                };
                if part.is_empty() {
                    continue;
                }
                let skip = part.start / kernels.lanes * kernels.lanes;
                // In packed complex panels the parts are apart, so one vector is
                // `lanes` real numbers from the next in any case.
                let ap = ap.cast::<T::Real>().add(skip).cast::<T>();
                let (i, rows) = (i + skip, part.end - skip);
                let vectors = rows.div_ceil(kernels.lanes);
                let f = kernels.micro[(cols - 1) * kernels.vr + vectors - 1];
                let c = self.c.get().offset(i as isize * self.rsc + j as isize * self.csc);
                let whole = self.triangle.is_none_or(|t| t.contains(i, rows, j, cols));
                let tile = match &tile {
                    Some(tile) if self.rsc != 1 || !whole => tile.ptr(),
                    _ => {
                        f(kc, self.alpha, ap, inca, bp, rsb, csb, c, self.csc, rows, flags);
                        continue;
                    }
                };
                let wanted = |s: usize| match self.triangle {
                    Some(t) if !whole => t.rows(i, rows, j + s, 1),
                    _ => 0..rows,
                };
                if flags & OVERWRITE == 0 {
                    if !whole {
                        tile.write_bytes(0, mr * cols);
                    }
                    for s in 0..cols {
                        let (from, to) = (c.offset(s as isize * self.csc), tile.add(s * mr));
                        for r in wanted(s) {
                            to.add(r).write(from.offset(r as isize * self.rsc).read());
                        }
                    }
                }
                f(kc, self.alpha, ap, inca, bp, rsb, csb, tile, mr as isize, rows, flags);
                for s in 0..cols {
                    let (from, to) = (tile.add(s * mr), c.offset(s as isize * self.csc));
                    for r in wanted(s) {
                        to.offset(r as isize * self.rsc).write(from.add(r).read());
                    }
                }
            }
        }
    }
}

/// `(start, length)` of the blocks of `size` that make up `0..len`.
fn blocks(len: usize, size: usize) -> impl Iterator<Item = (usize, usize)> {
    (0..len).step_by(size).map(move |i| (i, (len - i).min(size)))
}
