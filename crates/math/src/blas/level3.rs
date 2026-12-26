//! Matrix-matrix operations besides the general product (level 3 of
//! `f2c_blas.c`: `?syrk`, `?herk`, `?syr2k`, `?her2k`, `?symm`, `?hemm`, `?trmm`,
//! `?trsm`). All of them hand most of their work to [`gemm`].
//!
//! Element `(i, j)` of a matrix is at `a + i * rsa + j * csa`. Triangles that an
//! operation does not own are neither read nor written.

use super::gemm::{Factor, WORK_PER_CHUNK, gemm, gemm_triangle};
use super::kernel;
use super::level1::{scal_real, scale_matrix, scale_vector};
use super::level2::{Triangle, expand, trmv, trsv};
use super::scalar::BlasScalar;
use super::scratch::Scratch;
use super::{Diag, Side, Trans, Uplo};
use crate::parallel::{self, SyncPtr};

/// Columns of a symmetric matrix that are written out at a time.
const SYMMETRIC_PANEL: usize = 256;

/// `C = alpha * A * A^T + beta * C`, or `alpha * A^T * A` if `trans` transposes,
/// for the triangle `uplo` of the `n` by `n` matrix `C`; the other dimension of
/// `A` is `k`.
///
/// Panics if `trans` conjugates complex numbers; that is what [`herk`] is for.
pub unsafe fn syrk<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    assert!(!T::IS_COMPLEX || !trans.is_conj(), "syrk does not conjugate; use herk");
    let (rs, cs) = if trans.is_transposed() { (csa, rsa) } else { (rsa, csa) };
    let c = TriangleMut::new(uplo, n, c, rsc, csc);
    c.scale(beta);
    c.add_product(k, alpha, (a, rs, cs, false), (a, rs, cs, false));
}

/// `C = alpha * A * A^H + beta * C`, or `alpha * A^H * A` if `trans` transposes,
/// for the triangle `uplo` of the Hermitian matrix `C`. The diagonal becomes
/// real, unless there is nothing to do (`beta` is one and nothing is added).
///
/// Panics if `trans` is anything but `No` or `ConjTrans` for complex numbers.
pub unsafe fn herk<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    n: usize,
    k: usize,
    alpha: T::Real,
    a: *const T,
    rsa: isize,
    csa: isize,
    beta: T::Real,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    let turn = hermitian_side::<T>(trans);
    let (rs, cs) = if turn { (csa, rsa) } else { (rsa, csa) };
    if beta == T::Real::ONE && (k == 0 || alpha == T::Real::ZERO) {
        return;
    }
    let c = TriangleMut::new(uplo, n, c, rsc, csc);
    c.scale_hermitian(beta);
    c.add_product(k, T::from_real(alpha), (a, rs, cs, turn), (a, rs, cs, !turn));
    c.make_diagonal_real();
}

/// `C = alpha * (A * B^T + B * A^T) + beta * C`, or `alpha * (A^T * B + B^T * A)`
/// if `trans` transposes, for the triangle `uplo` of `C`.
///
/// Panics if `trans` conjugates complex numbers; that is what [`her2k`] is for.
pub unsafe fn syr2k<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *const T,
    rsb: isize,
    csb: isize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    assert!(!T::IS_COMPLEX || !trans.is_conj(), "syr2k does not conjugate; use her2k");
    let (a, b) = if trans.is_transposed() {
        ((a, csa, rsa, false), (b, csb, rsb, false))
    } else {
        ((a, rsa, csa, false), (b, rsb, csb, false))
    };
    let c = TriangleMut::new(uplo, n, c, rsc, csc);
    c.scale(beta);
    c.add_product(k, alpha, a, b);
    c.add_product(k, alpha, b, a);
}

/// `C = alpha * A * B^H + conj(alpha) * B * A^H + beta * C`, or
/// `alpha * A^H * B + conj(alpha) * B^H * A + beta * C` if `trans` transposes, for
/// the triangle `uplo` of the Hermitian matrix `C`. The diagonal becomes real,
/// unless there is nothing to do (`beta` is one and nothing is added).
///
/// Panics if `trans` is anything but `No` or `ConjTrans` for complex numbers.
pub unsafe fn her2k<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    n: usize,
    k: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *const T,
    rsb: isize,
    csb: isize,
    beta: T::Real,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    let turn = hermitian_side::<T>(trans);
    let (a, rsa, csa) = if turn { (a, csa, rsa) } else { (a, rsa, csa) };
    let (b, rsb, csb) = if turn { (b, csb, rsb) } else { (b, rsb, csb) };
    if beta == T::Real::ONE && (k == 0 || alpha == T::ZERO) {
        return;
    }
    let c = TriangleMut::new(uplo, n, c, rsc, csc);
    c.scale_hermitian(beta);
    c.add_product(k, alpha, (a, rsa, csa, turn), (b, rsb, csb, !turn));
    c.add_product(k, alpha.conj(), (b, rsb, csb, turn), (a, rsa, csa, !turn));
    c.make_diagonal_real();
}

/// Whether the adjoint comes first in a Hermitian product.
fn hermitian_side<T: BlasScalar>(trans: Trans) -> bool {
    let adjoint = trans.is_transposed();
    assert!(
        !T::IS_COMPLEX || adjoint == trans.is_conj(),
        "Hermitian products need No or ConjTrans"
    );
    adjoint
}

/// One triangle of a square matrix.
#[derive(Clone, Copy)]
struct TriangleMut<T> {
    lower: bool,
    n: usize,
    c: *mut T,
    rs: isize,
    cs: isize,
}

impl<T: BlasScalar> TriangleMut<T> {
    fn new(uplo: Uplo, n: usize, c: *mut T, rs: isize, cs: isize) -> Self {
        TriangleMut { lower: uplo == Uplo::Lower, n, c, rs, cs }
    }

    unsafe fn scale(&self, beta: T) {
        self.each_line(|len, p, inc| scale_vector(len, beta, p, inc));
    }

    /// Scale by a real number, ignoring the imaginary parts of the diagonal.
    unsafe fn scale_hermitian(&self, beta: T::Real) {
        if beta == T::Real::ZERO {
            return self.scale(T::ZERO);
        }
        self.make_diagonal_real();
        if beta != T::Real::ONE {
            self.each_line(|len, p, inc| scal_real(len, beta, p, inc));
        }
    }

    /// Call `f(length, first element, stride)` for the columns of the triangle
    /// or, if those are contiguous, for its rows.
    unsafe fn each_line(&self, f: impl Fn(usize, *mut T, isize)) {
        // Rows are the columns of the other triangle of the transposed matrix.
        let turn = self.cs == 1;
        let (rs, cs) = if turn { (self.cs, self.rs) } else { (self.rs, self.cs) };
        for j in 0..self.n {
            let (first, len) = if self.lower != turn { (j, self.n - j) } else { (0, j + 1) };
            let p = self.c.offset(first as isize * rs + j as isize * cs);
            f(len, p, rs);
        }
    }

    unsafe fn make_diagonal_real(&self) {
        if T::IS_COMPLEX {
            for i in 0..self.n as isize {
                let d = self.c.offset(i * (self.rs + self.cs));
                *d = T::from_real((*d).real());
            }
        }
    }

    /// Add the triangle of `alpha * op(A) * op(B)^T`, where both factors are
    /// `n` by `k`.
    unsafe fn add_product(&self, k: usize, alpha: T, a: Factor<T>, b: Factor<T>) {
        let uplo = if self.lower { Uplo::Lower } else { Uplo::Upper };
        let b = (b.0, b.2, b.1, b.3);
        gemm_triangle(uplo, self.n, k, alpha, a, b, self.c, self.rs, self.cs)
    }
}

/// `C = alpha * A * B + beta * C` (`Side::Left`) or `alpha * B * A + beta * C`
/// for a symmetric `A` of which only the triangle `uplo` is read. `B` and `C` are
/// `m` by `n`.
pub unsafe fn symm<T: BlasScalar>(
    side: Side,
    uplo: Uplo,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *const T,
    rsb: isize,
    csb: isize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    symmetric_product(false, side, uplo, m, n, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc)
}

/// Like [`symm`] for a Hermitian `A`. The imaginary parts of its diagonal are
/// taken as zero.
pub unsafe fn hemm<T: BlasScalar>(
    side: Side,
    uplo: Uplo,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *const T,
    rsb: isize,
    csb: isize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    symmetric_product(true, side, uplo, m, n, alpha, a, rsa, csa, b, rsb, csb, beta, c, rsc, csc)
}

unsafe fn symmetric_product<T: BlasScalar>(
    hermitian: bool,
    side: Side,
    uplo: Uplo,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *const T,
    rsb: isize,
    csb: isize,
    beta: T,
    c: *mut T,
    rsc: isize,
    csc: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    let hermitian = hermitian && T::IS_COMPLEX;
    // C = B * A is C^T = A^T * B^T, and A^T is A or conj(A).
    let right = side == Side::Right;
    let (m, n, rsb, csb, rsc, csc) =
        if right { (n, m, csb, rsb, csc, rsc) } else { (m, n, rsb, csb, rsc, csc) };
    scale_matrix(m, n, beta, c, rsc, csc);
    if alpha == T::ZERO {
        return;
    }
    let (rs, cs, conj) = match uplo {
        Uplo::Lower => (rsa, csa, false),
        Uplo::Upper => (csa, rsa, hermitian),
    };
    let conj = conj != (right && hermitian);
    let panel = Scratch::<T>::new(m * m.min(SYMMETRIC_PANEL));
    let ld = m as isize;
    for l in (0..m).step_by(SYMMETRIC_PANEL) {
        let cols = (m - l).min(SYMMETRIC_PANEL);
        expand(hermitian, conj, m, l, cols, a, rs, cs, panel.ptr(), 1, ld);
        let b = b.offset(l as isize * rsb);
        gemm(m, n, cols, alpha, panel.ptr(), 1, ld, false, b, rsb, csb, false, T::ONE, c, rsc, csc);
    }
}

/// `B = alpha * op(A) * B` (`Side::Left`) or `alpha * B * op(A)` for a triangular
/// `A`. `B` is `m` by `n`.
///
/// Only the triangle `uplo` of `A` is read, and its diagonal only if `diag` is
/// `NonUnit`.
pub unsafe fn trmm<T: BlasScalar>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *mut T,
    rsb: isize,
    csb: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    scale_matrix(m, n, alpha, b, rsb, csb);
    if alpha == T::ZERO {
        return;
    }
    let p = LowerProblem::new(side, uplo, trans, diag, m, n, a, rsa, csa, b, rsb, csb);
    if p.n == 1 {
        let (trans, m, incb) = vector_case(side, trans, m, n, rsb, csb);
        return trmv(uplo, trans, diag, m, a, rsa, csa, b, incb);
    }
    p.share_columns(LowerProblem::multiply);
}

/// Solve `op(A) * X = alpha * B` (`Side::Left`) or `X * op(A) = alpha * B` for a
/// triangular `A`, overwriting the `m` by `n` matrix `B` with `X`.
///
/// Only the triangle `uplo` of `A` is read, and its diagonal only if `diag` is
/// `NonUnit`. A zero on the diagonal gives inf and NaN.
pub unsafe fn trsm<T: BlasScalar>(
    side: Side,
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    m: usize,
    n: usize,
    alpha: T,
    a: *const T,
    rsa: isize,
    csa: isize,
    b: *mut T,
    rsb: isize,
    csb: isize,
) {
    if m == 0 || n == 0 {
        return;
    }
    scale_matrix(m, n, alpha, b, rsb, csb);
    if alpha == T::ZERO {
        return;
    }
    let p = LowerProblem::new(side, uplo, trans, diag, m, n, a, rsa, csa, b, rsb, csb);
    if p.n == 1 {
        let (trans, m, incb) = vector_case(side, trans, m, n, rsb, csb);
        return trsv(uplo, trans, diag, m, a, rsa, csa, b, incb);
    }
    p.share_columns(LowerProblem::solve);
}

/// The arguments of the level 2 routine if `B` is a vector.
fn vector_case(
    side: Side,
    trans: Trans,
    m: usize,
    n: usize,
    rsb: isize,
    csb: isize,
) -> (Trans, usize, isize) {
    match side {
        Side::Left => (trans, m, rsb),
        Side::Right => (trans.transposed(), n, csb),
    }
}

/// `B = L * B` or `B = L^-1 * B` with a lower triangular `L` of order `m` and `n`
/// columns: what every combination of options is turned into.
#[derive(Clone, Copy)]
struct LowerProblem<T> {
    m: usize,
    n: usize,
    a: Triangle<T>,
    b: *mut T,
    rsb: isize,
    csb: isize,
}

impl<T: BlasScalar> LowerProblem<T> {
    unsafe fn new(
        side: Side,
        uplo: Uplo,
        trans: Trans,
        diag: Diag,
        m: usize,
        n: usize,
        a: *const T,
        rsa: isize,
        csa: isize,
        b: *mut T,
        rsb: isize,
        csb: isize,
    ) -> Self {
        // B * op(A) is the transpose of op(A)^T * B^T.
        let (trans, m, n, rsb, csb) = match side {
            Side::Left => (trans, m, n, rsb, csb),
            Side::Right => (trans.transposed(), n, m, csb, rsb),
        };
        let mut p =
            LowerProblem { m, n, a: Triangle::new(uplo, trans, diag, a, rsa, csa), b, rsb, csb };
        if !p.a.lower {
            // Counting backwards turns an upper triangle into a lower one.
            let last = m as isize - 1;
            p.a.a = p.a.a.offset(last * (p.a.rs + p.a.cs));
            (p.a.rs, p.a.cs, p.a.lower) = (-p.a.rs, -p.a.cs, true);
            p.b = p.b.offset(last * p.rsb);
            p.rsb = -p.rsb;
        }
        p
    }

    /// Order of the triangles given to the triangular kernels.
    fn leaf() -> usize {
        if T::IS_COMPLEX { 24 } else { 32 }
    }

    /// Split into the first rows, the size of the second part and the second
    /// part.
    unsafe fn halves(&self) -> (Self, Self) {
        let half = (self.m / 2).next_multiple_of(Self::leaf());
        let mut rest = *self;
        rest.m -= half;
        rest.a.a = self.a.ptr(half, half);
        rest.b = self.b.offset(half as isize * self.rsb);
        (LowerProblem { m: half, ..*self }, rest)
    }

    /// `rest.B += alpha * A[rest, top] * top.B`
    unsafe fn update(&self, alpha: T, top: &Self, rest: &Self) {
        gemm(
            rest.m,
            self.n,
            top.m,
            alpha,
            self.a.ptr(top.m, 0),
            self.a.rs,
            self.a.cs,
            self.a.conj,
            top.b,
            self.rsb,
            self.csb,
            false,
            T::ONE,
            rest.b,
            self.rsb,
            self.csb,
        );
    }

    /// Run `f` for all columns of `B`, which do not depend on each other. Few
    /// columns stay together: then the products within `f` use threads.
    unsafe fn share_columns(&self, f: unsafe fn(&Self)) {
        let kernels = kernel::current::<T>();
        // Half of the widest panel: fine enough to give threads equal shares.
        let width = kernels.lanes << (kernels.tri_solve.len() - 2);
        // The last panel takes the remaining columns too: a single one would be
        // a matrix-vector product, which rounds differently.
        let panels = self.n / width;
        let factor = if T::IS_COMPLEX { 4 } else { 1 };
        let work = (self.m.saturating_mul(self.m) / 2).saturating_mul(factor * width);
        if panels < parallel::max_threads() || panels.saturating_mul(work) < 2 * WORK_PER_CHUNK {
            return f(self);
        }
        let LowerProblem { m, n, a, rsb, csb, .. } = *self;
        let (pa, pb) = (SyncPtr::from_const(a.a), SyncPtr::new(self.b));
        let (rs, cs, lower, unit, conj) = (a.rs, a.cs, a.lower, a.unit, a.conj);
        parallel::for_each_range(panels, (WORK_PER_CHUNK / work.max(1)).max(1), |range| {
            let first = range.start * width;
            let end = if range.end == panels { n } else { range.end * width };
            let b = pb.get().offset(first as isize * csb);
            let a = Triangle { a: pa.get().cast_const(), rs, cs, lower, unit, conj };
            f(&LowerProblem { m, n: end - first, a, b, rsb, csb });
        });
    }

    unsafe fn multiply(&self) {
        if self.m <= Self::leaf() {
            return self.small(true);
        }
        let (top, rest) = self.halves();
        rest.multiply();
        self.update(T::ONE, &top, &rest);
        top.multiply();
    }

    unsafe fn solve(&self) {
        if self.m <= Self::leaf() {
            return self.small(false);
        }
        let (top, rest) = self.halves();
        top.solve();
        self.update(-T::ONE, &top, &rest);
        rest.solve();
    }

    /// The case of a small triangle: copy it, and work on panels of columns
    /// copied to contiguous memory.
    unsafe fn small(&self, multiply: bool) {
        let kernels = kernel::current::<T>();
        let table = if multiply { kernels.tri_mul } else { kernels.tri_solve };
        let (m, unit) = (self.m, self.a.unit);
        let triangle = Scratch::<T>::new(m * m);
        for i in 0..m {
            for j in 0..i {
                triangle.ptr().add(i * m + j).write(self.a.at(i, j));
            }
            if !unit {
                let d = self.a.at(i, i);
                // Complex kernels multiply by the reciprocal.
                let d = if T::IS_COMPLEX && !multiply { d.recip() } else { d };
                triangle.ptr().add(i * m + i).write(d);
            }
        }
        let widest = kernels.lanes << (table.len() - 1);
        let (pa, pb) = (SyncPtr::new(triangle.ptr()), SyncPtr::new(self.b));
        let LowerProblem { n, rsb, csb, .. } = *self;
        let panels = self.n.div_ceil(widest);
        // About 2^19 products per chunk.
        let min = (WORK_PER_CHUNK / (m * m * widest)).max(1);
        parallel::for_each_range(panels, min, |range| {
            let space = Scratch::<T>::new(m * widest);
            let mut j = range.start * widest;
            let end = (range.end * widest).min(n);
            while j < end {
                let cols = (end - j).min(widest);
                let size = cols.div_ceil(kernels.lanes).next_power_of_two();
                let width = size * kernels.lanes;
                let b = pb.get().offset(j as isize * csb);
                copy_in(m, cols, b, rsb, csb, width, space.ptr());
                table[size.trailing_zeros() as usize](m, unit, pa.get(), space.ptr());
                copy_out(m, cols, space.ptr(), width, b, rsb, csb);
                j += cols;
            }
        });
    }
}

/// Copy `cols` columns to a panel of `width`. Complex panels have the real parts
/// of a row before its imaginary parts. The last column fills the remaining
/// space, where it cannot raise floating point flags of its own.
unsafe fn copy_in<T: BlasScalar>(
    m: usize,
    cols: usize,
    b: *const T,
    rsb: isize,
    csb: isize,
    width: usize,
    panel: *mut T,
) {
    for i in 0..m {
        let src = b.offset(i as isize * rsb);
        let row = panel.add(i * width);
        if !T::IS_COMPLEX {
            for j in 0..cols {
                *row.add(j) = *src.offset(j as isize * csb);
            }
            for j in cols..width {
                *row.add(j) = *row.add(cols - 1);
            }
            continue;
        }
        let row = row.cast::<T::Real>();
        for j in 0..width {
            let v = *src.offset(j.min(cols - 1) as isize * csb);
            *row.add(j) = v.real();
            *row.add(width + j) = v.imag();
        }
    }
}

/// Copy the first `cols` columns of a panel back.
unsafe fn copy_out<T: BlasScalar>(
    m: usize,
    cols: usize,
    panel: *const T,
    width: usize,
    b: *mut T,
    rsb: isize,
    csb: isize,
) {
    for i in 0..m {
        let dst = b.offset(i as isize * rsb);
        let row = panel.add(i * width);
        if !T::IS_COMPLEX {
            for j in 0..cols {
                *dst.offset(j as isize * csb) = *row.add(j);
            }
            continue;
        }
        let row = row.cast::<T::Real>();
        for j in 0..cols {
            *dst.offset(j as isize * csb) = T::from_parts(*row.add(j), *row.add(width + j));
        }
    }
}
