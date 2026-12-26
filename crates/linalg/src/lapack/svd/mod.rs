//! Singular values and least squares
//! (`f2c_{s,d,c,z}_lapack.c`: `?gesdd`, `?gelsd` and what they call).
//!
//! [`gesdd`] and [`gelsd`] are safe functions on slices. The modules hold the
//! routines below them, which work on views as the rest of [`lapack`](super) does. The
//! bidiagonal matrix in the middle of both algorithms is always real, so most of them
//! exist for real numbers only.
//!
//! `numpy.linalg` converts matrices in single precision to `f64` or `c128` first and
//! rounds the results, so it uses nothing here for `f32` and `c64`.
//!
//! Where the LAPACK in compiled NumPy, which is newer than the C code in its
//! sources, differs visibly, this follows compiled NumPy.

pub mod bdsqr;
pub mod bidiagonal;
pub mod compact;
pub mod complex;
pub mod divide;
pub mod dqds;
pub mod secular;
pub mod solve;

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Trans, Uplo};

use self::bidiagonal::{Factor, gebrd, orgbr, ormbr};
use self::complex::{lacp2, lacrm, larcm};
use self::divide::{bdsdc, rescale};
use self::solve::lalsd;
use super::householder::{gelqf, geqrf, orglq, orgqr, ormlq, ormqr};
use super::util::{Kind, Norm, block, lacpy, lange, lascl, laset, prec, safmin};

/// Which singular vectors [`gesdd`] computes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Job {
    /// None (`'N'`).
    Values,
    /// The first `min(m, n)` left and right ones (`'S'`).
    Reduced,
    /// All: `u` and `vt` are square (`'A'`).
    Full,
}

/// Singular values and vectors: `A = u * diag(s) * vt`.
#[derive(Clone, Debug, PartialEq)]
pub struct Svd<T: BlasScalar> {
    /// The `min(m, n)` singular values in decreasing order.
    pub s: Vec<T::Real>,
    /// The left vectors in the columns, column-major with `m` rows. Empty for
    /// [`Job::Values`].
    pub u: Vec<T>,
    /// The conjugated right vectors in the rows, column-major with `n` columns.
    /// Empty for [`Job::Values`].
    pub vt: Vec<T>,
}

/// The `info` of a matrix with a NaN, or for [`gelsd`] an infinity.
pub const NOT_FINITE: i32 = -4;

/// The `info` if there is not enough memory for the vectors, as in LAPACK's C interface.
pub const OUT_OF_MEMORY: i32 = -1010;

/// The number of elements of an `m` by `n` matrix.
fn size(m: usize, n: usize) -> usize {
    m.checked_mul(n).expect("matrix is too large")
}

/// The elements of an `m` by `n` matrix of zeros. All vectors of a long matrix can need far
/// more memory than the matrix.
fn zeros<T: BlasScalar>(m: usize, n: usize) -> Result<Vec<T>, i32> {
    let mut a = Vec::new();
    let len = m.checked_mul(n).ok_or(OUT_OF_MEMORY)?;
    a.try_reserve_exact(len).map_err(|_| OUT_OF_MEMORY)?;
    a.resize(len, T::ZERO);
    Ok(a)
}

/// The norm to scale a matrix with norm `norm` to, if it is less than `small` or more than
/// the inverse of that.
fn target<R: RealScalar>(norm: R, small: R) -> Option<R> {
    let large = R::ONE / small;
    if norm > R::ZERO && norm < small {
        Some(small)
    } else if norm > large {
        Some(large)
    } else {
        None
    }
}

/// Set the elements below the diagonal to zero.
unsafe fn clear_lower<T: BlasScalar>(a: Mat<T>) {
    if a.rows() > 1 {
        laset(Some(Uplo::Lower), T::ZERO, T::ZERO, a.sub(1, 0, a.rows() - 1, a.cols()));
    }
}

/// Set the elements above the diagonal to zero.
unsafe fn clear_upper<T: BlasScalar>(a: Mat<T>) {
    clear_lower(a.t())
}

/// A matrix reduced to bidiagonal form by [`gebrd`].
struct Bidiagonal<T: BlasScalar> {
    a: Mat<T>,
    uplo: Uplo,
    d: Vec<T::Real>,
    e: Vec<T::Real>,
    tauq: Vec<T>,
    taup: Vec<T>,
}

impl<T: BlasScalar> Bidiagonal<T> {
    unsafe fn new(a: Mat<T>) -> Self {
        let k = a.rows().min(a.cols());
        let uplo = if a.rows() >= a.cols() { Uplo::Upper } else { Uplo::Lower };
        let (mut d, mut e) = (vec![T::Real::ZERO; k], vec![T::Real::ZERO; k]);
        let (mut tauq, mut taup) = (vec![T::ZERO; k], vec![T::ZERO; k]);
        gebrd(a, &mut d, &mut e, &mut tauq, &mut taup);
        Bidiagonal { a, uplo, d, e, tauq, taup }
    }

    /// Replace `d` by the singular values.
    unsafe fn values(&mut self) -> usize {
        bdsdc(self.uplo, &mut self.d, &mut self.e, None)
    }

    /// Replace `d` by the singular values, and compute the vectors of the bidiagonal
    /// matrix.
    unsafe fn inner_vectors(&mut self, vectors: &mut Inner<T::Real>) -> usize {
        let k = self.d.len();
        vectors.k = k;
        vectors.u = vec![T::Real::ZERO; k * k];
        vectors.vt = vec![T::Real::ZERO; k * k];
        bdsdc(self.uplo, &mut self.d, &mut self.e, Some((vectors.u(), vectors.vt())))
    }

    /// Replace `d` by the singular values, and compute the vectors of the matrix that was
    /// reduced. `u` and `vt` may have more columns and rows than there are values.
    unsafe fn vectors(&mut self, u: Mat<T>, vt: Mat<T>) -> usize {
        let mut inner = Inner::default();
        let info = self.inner_vectors(&mut inner);
        if info != 0 {
            return info;
        }
        let k = inner.k;
        for (inner, all) in [(inner.u(), u), (inner.vt(), vt)] {
            all.fill(T::ZERO, T::ZERO);
            lacp2(inner, all.sub(0, 0, k, k));
            all.from(k, k).fill(T::ZERO, T::ONE);
        }
        ormbr(Factor::Q, Side::Left, Trans::No, self.a, &self.tauq, u);
        ormbr(Factor::P, Side::Right, Trans::ConjTrans, self.a, &self.taup, vt);
        0
    }

    /// [`vectors`](Self::vectors) by computing the orthogonal factors first. That
    /// is faster if they are far from square, as the inner vectors are real.
    unsafe fn vectors_by_factors(&mut self, u: Mat<T>, vt: Mat<T>) -> usize {
        let (m, n) = (self.a.rows(), self.a.cols());
        let k = self.d.len();
        lacpy(Some(Uplo::Lower), self.a.sub(0, 0, m, k), u.sub(0, 0, m, k));
        lacpy(Some(Uplo::Upper), self.a.sub(0, 0, k, n), vt.sub(0, 0, k, n));
        orgbr(Factor::Q, n, u, &self.tauq);
        orgbr(Factor::P, m, vt, &self.taup);
        let mut inner = Inner::default();
        let info = self.inner_vectors(&mut inner);
        if info != 0 {
            return info;
        }
        let (mut left, mut right) = (vec![T::ZERO; m * k], vec![T::ZERO; k * n]);
        let left = Mat::from_slice(&mut left, m, k, m);
        let right = Mat::from_slice(&mut right, k, n, k);
        let (u, vt) = (u.sub(0, 0, m, k), vt.sub(0, 0, k, n));
        lacrm(u, inner.u(), left);
        u.copy_from(left);
        larcm(inner.vt(), vt, right);
        vt.copy_from(right);
        0
    }
}

/// Singular vectors of a bidiagonal matrix.
#[derive(Default)]
struct Inner<R> {
    k: usize,
    u: Vec<R>,
    vt: Vec<R>,
}

impl<R: RealScalar> Inner<R> {
    fn u(&mut self) -> Mat<R> {
        Mat::from_slice(&mut self.u, self.k, self.k, self.k.max(1))
    }
    fn vt(&mut self) -> Mat<R> {
        Mat::from_slice(&mut self.vt, self.k, self.k, self.k.max(1))
    }
}

/// The singular value decomposition of the `m` by `n` matrix `a`, which is
/// column-major without gaps and is destroyed.
///
/// The error is the `info` of LAPACK: [`NOT_FINITE`] if there is a NaN, and a positive
/// number if there is no convergence; or [`OUT_OF_MEMORY`].
///
/// With infinities and without a NaN all results are NaN; LAPACK mostly has NaN for the
/// values, arbitrary vectors, and for some matrices never returns. LAPACK leaves the
/// vectors alone if `m` or `n` is zero; here they are complete, so [`Job::Full`] gives a
/// unit matrix.
///
/// Panics if `a` does not have `m * n` elements.
pub fn gesdd<T: BlasScalar>(m: usize, n: usize, a: &mut [T], job: Job) -> Result<Svd<T>, i32> {
    assert_eq!(a.len(), size(m, n), "gesdd: length of the matrix");
    let k = m.min(n);
    let (cols, rows) = match job {
        Job::Values => (0, 0),
        Job::Reduced => (k, k),
        Job::Full => (m, n),
    };
    let mut result = Svd { s: vec![T::Real::ZERO; k], u: zeros(m, cols)?, vt: zeros(rows, n)? };
    let u = Mat::from_slice(&mut result.u, m, cols, m.max(1));
    let vt = Mat::from_slice(&mut result.vt, rows, n, rows.max(1));
    let a = Mat::from_slice(a, m, n, m.max(1));
    // SAFETY: the views are those of slices, which are not used until the end.
    unsafe {
        if k == 0 {
            u.fill(T::ZERO, T::ONE);
            vt.fill(T::ZERO, T::ONE);
            return Ok(result);
        }
        let norm = lange(Norm::Max, a);
        if norm.is_nan() {
            return Err(NOT_FINITE);
        }
        if norm.is_infinite() {
            // Scaling turns the infinities into NaN.
            let nan = T::Real::from_f64_real(f64::NAN);
            result.s.fill(nan);
            for x in result.u.iter_mut().chain(&mut result.vt) {
                *x = T::from_parts(nan, if T::IS_COMPLEX { nan } else { T::Real::ZERO });
            }
            return Ok(result);
        }
        let scaled = target(norm, safmin::<T::Real>().sqrt() / prec::<T::Real>());
        if let Some(target) = scaled {
            lascl(Kind::General, norm, target, a);
        }
        let done =
            if m >= n { decompose_tall(a, job, u, vt) } else { decompose_wide(a, job, u, vt) };
        result.s = done.map_err(|info| info as i32)?;
        if let Some(target) = scaled {
            rescale(target, norm, &mut result.s);
        }
    }
    Ok(result)
}

/// The smallest longer side for which a matrix with the shorter side `k` is first
/// reduced to a triangle, and for which [`Bidiagonal::vectors_by_factors`] is used.
fn crossovers<T: BlasScalar>(k: usize) -> (usize, usize) {
    let share = |a: f64, b: f64| (k as f64 * a / b) as usize;
    if T::IS_COMPLEX { (share(17.0, 9.0), share(5.0, 3.0)) } else { (share(11.0, 6.0), usize::MAX) }
}

/// [`gesdd`] for a matrix with at least as many rows as columns.
unsafe fn decompose_tall<T: BlasScalar>(
    a: Mat<T>,
    job: Job,
    u: Mat<T>,
    vt: Mat<T>,
) -> Result<Vec<T::Real>, usize> {
    let (m, n) = (a.rows(), a.cols());
    let (triangle, factors) = crossovers::<T>(n);
    if m < triangle {
        return decompose(a, job, u, vt, m >= factors);
    }
    let mut tau = vec![T::ZERO; n];
    geqrf(a, &mut tau);
    let top = a.sub(0, 0, n, n);
    if job == Job::Values {
        clear_lower(top);
        return decompose(top, job, u, vt, false);
    }
    // Q goes to `q`, and `r` is the space of R.
    let mut small = vec![T::ZERO; n * n];
    let small = Mat::from_slice(&mut small, n, n, n);
    let mut inner = vec![T::ZERO; n * n];
    let inner = Mat::from_slice(&mut inner, n, n, n);
    let mut product = vec![T::ZERO; m * n];
    let (q, r, product) = if job == Job::Full {
        lacpy(Some(Uplo::Lower), a, u.sub(0, 0, m, n));
        orgqr(u, &tau);
        clear_lower(top);
        (u, top, Mat::from_slice(&mut product, m, n, m))
    } else {
        lacpy(Some(Uplo::Upper), top, small);
        orgqr(a, &tau);
        (a, small, u)
    };
    let s = decompose(r, Job::Reduced, inner, vt, false)?;
    product.gemm(T::ONE, q.sub(0, 0, m, n), inner, T::ZERO);
    if job == Job::Full {
        u.sub(0, 0, m, n).copy_from(product);
    }
    Ok(s)
}

/// [`gesdd`] for a matrix with more columns than rows.
unsafe fn decompose_wide<T: BlasScalar>(
    a: Mat<T>,
    job: Job,
    u: Mat<T>,
    vt: Mat<T>,
) -> Result<Vec<T::Real>, usize> {
    let (m, n) = (a.rows(), a.cols());
    let (triangle, factors) = crossovers::<T>(m);
    if n < triangle {
        return decompose(a, job, u, vt, n >= factors);
    }
    let mut tau = vec![T::ZERO; m];
    gelqf(a, &mut tau);
    let left = a.sub(0, 0, m, m);
    if job == Job::Values {
        clear_upper(left);
        return decompose(left, job, u, vt, false);
    }
    let mut small = vec![T::ZERO; m * m];
    let small = Mat::from_slice(&mut small, m, m, m);
    let mut inner = vec![T::ZERO; m * m];
    let inner = Mat::from_slice(&mut inner, m, m, m);
    let mut product = vec![T::ZERO; m * n];
    let (q, l, product) = if job == Job::Full {
        lacpy(Some(Uplo::Upper), a, vt.sub(0, 0, m, n));
        orglq(vt, &tau);
        clear_upper(left);
        (vt, left, Mat::from_slice(&mut product, m, n, m))
    } else {
        lacpy(Some(Uplo::Lower), left, small);
        orglq(a, &tau);
        (a, small, vt)
    };
    let s = decompose(l, Job::Reduced, u, inner, false)?;
    product.gemm(T::ONE, inner, q.sub(0, 0, m, n), T::ZERO);
    if job == Job::Full {
        vt.sub(0, 0, m, n).copy_from(product);
    }
    Ok(s)
}

/// [`gesdd`] by direct reduction to bidiagonal form.
unsafe fn decompose<T: BlasScalar>(
    a: Mat<T>,
    job: Job,
    u: Mat<T>,
    vt: Mat<T>,
    by_factors: bool,
) -> Result<Vec<T::Real>, usize> {
    let mut reduced = Bidiagonal::new(a);
    let info = if job == Job::Values {
        reduced.values()
    } else if by_factors {
        reduced.vectors_by_factors(u, vt)
    } else {
        reduced.vectors(u, vt)
    };
    if info == 0 { Ok(reduced.d) } else { Err(info) }
}

/// Minimise the norm of `b - a * x` for each of `nrhs` right-hand sides.
///
/// `a` is `m` by `n` and is destroyed. `b` has `max(m, n)` rows, of which the first `m`
/// are the right-hand sides at first; the first `n` become the solutions of smallest
/// norm. If `m >= n` and `a` has full rank, the squares of the elements from row `n` on
/// add up to those of the residual. Both are column-major without gaps.
///
/// Singular values up to `rcond` times the largest count as zero. An `rcond` that is
/// not between 0 and 1 means the relative accuracy of the type.
///
/// The result has the singular values in decreasing order, and the number of those
/// that are not zero. The error is the `info` of LAPACK: [`NOT_FINITE`] if there is a NaN
/// or an infinity in `a`, and a positive number if there is no convergence. LAPACK does
/// not touch `b` if `a` is empty; here the solutions are zero then.
///
/// Panics if `a` or `b` do not have the right length.
pub fn gelsd<T: BlasScalar>(
    m: usize,
    n: usize,
    nrhs: usize,
    a: &mut [T],
    b: &mut [T],
    rcond: T::Real,
) -> Result<(Vec<T::Real>, usize), i32> {
    let (k, rows) = (m.min(n), m.max(n));
    assert_eq!(a.len(), size(m, n), "gelsd: length of the matrix");
    assert_eq!(b.len(), size(rows, nrhs), "gelsd: length of the right-hand sides");
    let a = Mat::from_slice(a, m, n, m.max(1));
    let b = Mat::from_slice(b, rows, nrhs, rows.max(1));
    // SAFETY: the views are those of slices, which are not used otherwise.
    unsafe {
        if k == 0 {
            b.sub(0, 0, n, nrhs).fill(T::ZERO, T::ZERO);
            return Ok((Vec::new(), 0));
        }
        let norm = lange(Norm::Max, a);
        if !norm.is_finite() {
            return Err(NOT_FINITE);
        }
        if norm == T::Real::ZERO {
            b.fill(T::ZERO, T::ZERO);
            return Ok((vec![T::Real::ZERO; k], 0));
        }
        let small = safmin::<T::Real>() / prec::<T::Real>();
        let scaled = target(norm, small);
        if let Some(target) = scaled {
            lascl(Kind::General, norm, target, a);
        }
        let norm_b = lange(Norm::Max, b.sub(0, 0, m, nrhs));
        let scaled_b = target(norm_b, small);
        if let Some(target) = scaled_b {
            lascl(Kind::General, norm_b, target, b.sub(0, 0, m, nrhs));
        }
        b.from(m, 0).fill(T::ZERO, T::ZERO);
        let solved = if m >= n { solve_tall(a, b, rcond) } else { solve_wide(a, b, rcond) };
        let (mut s, rank) = solved.map_err(|info| info as i32)?;

        // The rows of the residual stay scaled, as in LAPACK. NumPy's residuals are wrong
        // for tiny and huge right-hand sides because of that.
        let x = b.sub(0, 0, n, nrhs);
        if let Some(target) = scaled {
            lascl(Kind::General, norm, target, x);
            rescale(target, norm, &mut s);
        }
        if let Some(target) = scaled_b {
            lascl(Kind::General, target, norm_b, x);
        }
        Ok((s, rank))
    }
}

/// [`gelsd`] for a matrix with at least as many rows as columns.
unsafe fn solve_tall<T: BlasScalar>(
    a: Mat<T>,
    b: Mat<T>,
    rcond: T::Real,
) -> Result<(Vec<T::Real>, usize), usize> {
    let (m, n) = (a.rows(), a.cols());
    let (mut a, mut c) = (a, b);
    if m >= block::svd_crossover(n) {
        let mut tau = vec![T::ZERO; n];
        geqrf(a, &mut tau);
        ormqr(Side::Left, Trans::ConjTrans, a, &tau, b);
        a = a.sub(0, 0, n, n);
        c = b.sub(0, 0, n, b.cols());
        clear_lower(a);
    }
    let Bidiagonal { uplo, mut d, mut e, tauq, taup, .. } = Bidiagonal::new(a);
    ormbr(Factor::Q, Side::Left, Trans::ConjTrans, a, &tauq, c);
    let x = b.sub(0, 0, n, b.cols());
    let rank = lalsd(uplo, &mut d, &mut e, x, rcond)?;
    ormbr(Factor::P, Side::Left, Trans::No, a, &taup, x);
    Ok((d, rank))
}

/// [`gelsd`] for a matrix with more columns than rows.
unsafe fn solve_wide<T: BlasScalar>(
    a: Mat<T>,
    b: Mat<T>,
    rcond: T::Real,
) -> Result<(Vec<T::Real>, usize), usize> {
    let (m, n) = (a.rows(), a.cols());
    let top = b.sub(0, 0, m, b.cols());
    let triangle = n >= block::svd_crossover(m);
    let mut tau = vec![T::ZERO; m];
    let mut space = Vec::new();
    let mut inner = a;
    if triangle {
        gelqf(a, &mut tau);
        space.resize(m * m, T::ZERO);
        inner = Mat::from_slice(&mut space, m, m, m);
        lacpy(Some(Uplo::Lower), a.sub(0, 0, m, m), inner);
    }
    let Bidiagonal { uplo, mut d, mut e, tauq, taup, .. } = Bidiagonal::new(inner);
    ormbr(Factor::Q, Side::Left, Trans::ConjTrans, inner, &tauq, top);
    let rank = lalsd(uplo, &mut d, &mut e, top, rcond)?;
    // The rows of `b` below are still zero.
    if triangle {
        ormbr(Factor::P, Side::Left, Trans::No, inner, &taup, top);
        ormlq(Side::Left, Trans::ConjTrans, a, &tau, b);
    } else {
        ormbr(Factor::P, Side::Left, Trans::No, a, &taup, b);
    }
    Ok((d, rank))
}
