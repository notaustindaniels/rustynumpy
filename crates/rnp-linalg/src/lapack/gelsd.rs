//! Minimum norm solution of least squares problems by means of the singular value
//! decomposition: `xGELSD`, `xLALSD`.
//!
//! For matrices of more than a few dozen rows and columns LAPACK keeps the singular
//! vectors in a compact form (`xLASDA`, `xLALSA`, `xLALS0`, `xLASD6` to `xLASD8`).
//! Here they are computed explicitly with the same divide and conquer method as in
//! [`super::bdsdc`]. Rank decisions are the same.

use super::Error;
use super::bdsdc::lasd0;
use super::bdsqr::{lasdq, lower_to_upper};
use super::bidiag::gebrd;
use super::gesdd::{max_abs as max_abs_matrix, scale, scale_into_range};
use super::householder::{copy_transposed, geqrf, ormqr};
use super::rotations::{lascl, lascl_slice, max_abs, rotate_columns};
use super::stedc::SMLSIZ;
use super::steqr::sort;
use crate::blas::level1::iamax_v;
use crate::blas::level2::Op;
use crate::blas::level3::{Side, gemm_v};
use crate::scalar::{Real, Scalar, sign};
use crate::view::{Mat, Vct, disjoint};
use rnp_math::Float;

/// Finds the vectors `x` of smallest norm that minimise `|b - A * x|`, one for each
/// column `b` of `B`, and returns the effective rank of `A` (`xGELSD`).
///
/// Singular values not larger than `rcond` times the largest are treated as zero;
/// if `rcond` does not lie between 0 and 1, the rounding error of the type takes its
/// place. All singular values are stored in `s`, in descending order.
///
/// For an `m` x `n` matrix, `B` must have `max(m, n)` rows, of which the first `m`
/// hold the right-hand sides on entry and the first `n` the solutions on return. If
/// `m > n` and the rank is `n`, the squared magnitudes of the other elements of a
/// column add up to the squared residual, unless `A` or `B` needed scaling because
/// their elements were extremely large or small. `a` is destroyed.
///
/// # Errors
/// [`Error::BadInput`] if `a` contains NaN or infinity, [`Error::NoConvergence`] if
/// the singular value decomposition fails.
///
/// # Panics
/// If a shape does not fit or the matrices overlap.
#[track_caller]
pub fn gelsd<T: Scalar>(
    a: Mat<'_, T>,
    b: Mat<'_, T>,
    s: &mut [T::Real],
    rcond: T::Real,
) -> Result<usize, Error> {
    let (m, n, nrhs) = (a.rows(), a.cols(), b.cols());
    let (long, short) = (m.max(n), m.min(n));
    assert_eq!(
        b.rows(),
        long,
        "B must have as many rows as the longer side of A"
    );
    assert_eq!(
        s.len(),
        short,
        "one singular value per row or column is needed"
    );
    assert!(disjoint(a, b), "the matrices overlap");
    let zero = T::zero();
    if short == 0 {
        // With no unknowns, all of B is residual.
        b.sub(0, 0, n, nrhs).fill(zero, zero);
        return Ok(0);
    }
    let norm = max_abs_matrix(a);
    if !norm.is_finite() {
        // LAPACK fails as well after a while, or does not terminate.
        return Err(Error::BadInput);
    }
    if norm == T::Real::ZERO {
        b.fill(zero, zero);
        s.fill(T::Real::ZERO);
        return Ok(0);
    }
    let small = T::Real::SAFE_MIN / T::Real::PREC;
    let a_scaled = scale_into_range(a, norm, small);
    let rhs = b.sub(0, 0, m, nrhs);
    let b_norm = max_abs_matrix(rhs);
    let b_scaled = scale_into_range(rhs, b_norm, small);
    b.sub(m, 0, long - m, nrhs).fill(zero, zero);

    // As for the singular value decomposition, work on the adjoint of a wide matrix
    // and reduce matrices that are much longer than wide to a triangle first.
    let wide = m < n;
    let reduce = long >= (short as f32 * 1.6) as usize;
    let mut e = vec![T::Real::ZERO; short];
    let top = b.sub(0, 0, short, nrhs);
    let mut tau = Vec::new();
    let rank;
    if wide {
        let mut buf = vec![zero; n * m];
        let t = Mat::packed(&mut buf, n, m);
        copy_transposed(a, true, t);
        if reduce {
            tau.resize(m, zero);
            geqrf(t, &mut tau);
            let mut tri = vec![zero; m * m];
            let l = Mat::packed(&mut tri, m, m);
            for j in 0..m {
                for i in 0..=j {
                    l.set(j, i, t.at(i, j).conj());
                }
            }
            let reflections = gebrd(l, s, &mut e);
            reflections.apply_q(Op::C, l, top);
            rank = lalsd(false, s, &mut e, top, rcond)?;
            reflections.apply_p(Op::N, false, l, top);
            ormqr(Side::Left, Op::N, t, &tau, b);
        } else {
            // A is reduced to lower bidiagonal form.
            let reflections = gebrd(t, s, &mut e);
            reflections.apply_p(Op::C, false, t, top);
            rank = lalsd(true, s, &mut e, top, rcond)?;
            reflections.apply_q(Op::N, t, b);
        }
    } else {
        let mut core = a;
        if reduce {
            tau.resize(n, zero);
            geqrf(a, &mut tau);
            ormqr(Side::Left, Op::C, a, &tau, b);
            core = a.sub(0, 0, n, n);
            for j in 0..n {
                core.col_at(j + 1, j, n - j - 1).fill(zero);
            }
        }
        let reflections = gebrd(core, s, &mut e);
        reflections.apply_q(Op::C, core, b.sub(0, 0, core.rows(), nrhs));
        rank = lalsd(false, s, &mut e, top, rcond)?;
        reflections.apply_p(Op::N, false, core, top);
    }

    let x = b.sub(0, 0, n, nrhs);
    if let Some(target) = a_scaled {
        scale(x, norm, target);
        lascl_slice(target, norm, s);
    }
    if let Some(target) = b_scaled {
        scale(x, target, b_norm);
    }
    Ok(rank)
}

/// Solves the least squares problem for a square bidiagonal matrix with diagonal `d`
/// and off-diagonal `e`, which lies below the diagonal if `lower` is set
/// (`xLALSD`). The solutions replace `b`, the singular values `d`.
fn lalsd<T: Scalar>(
    lower: bool,
    d: &mut [T::Real],
    e: &mut [T::Real],
    b: Mat<'_, T>,
    rcond: T::Real,
) -> Result<usize, Error> {
    let n = d.len();
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let eps = T::Real::EPS;
    let rcond = if rcond <= zero || rcond >= one {
        eps
    } else {
        rcond
    };
    if n == 1 {
        if d[0] == zero {
            b.fill(T::zero(), T::zero());
            return Ok(0);
        }
        scale(b, d[0], one);
        d[0] = Float::abs(d[0]);
        return Ok(1);
    }
    let e = &mut e[..n - 1];
    // The bidiagonal matrix is real, so treat the parts of B separately. Rows of B
    // become columns, on which the kernels work faster.
    let rows = b.cols() * T::PARTS;
    let mut buf = vec![zero; 2 * rows * n];
    let (buf, scratch) = buf.split_at_mut(rows * n);
    let bt = Mat::packed(buf, rows, n);
    let scratch = Mat::packed(scratch, rows, n);
    for i in 0..n {
        for j in 0..b.cols() {
            let x = b.at(i, j);
            bt.set(j * T::PARTS, i, x.re());
            if T::COMPLEX {
                bt.set(j * T::PARTS + 1, i, x.im());
            }
        }
    }
    // B := M^T * B, in terms of the transposed matrix.
    let multiply = |op: Op, start: usize, m: Mat<'_, T::Real>| {
        let part = bt.sub(0, start, rows, m.rows());
        let w = scratch.sub(0, start, rows, m.rows());
        w.copy_from(part);
        gemm_v(Op::N, op, one, w, m, zero, part);
    };

    if lower {
        let mut c = vec![zero; n - 1];
        let mut s = vec![zero; n - 1];
        lower_to_upper(d, e, &mut c, &mut s);
        rotate_columns(true, &c, &s, bt);
    }
    let norm = max_abs([&*d, &*e]);
    if norm == zero {
        b.fill(T::zero(), T::zero());
        return Ok(0);
    }
    lascl_slice(norm, one, d);
    lascl_slice(norm, one, e);

    let mut vectors = vec![zero; 2 * n * n];
    let (u, v) = vectors.split_at_mut(n * n);
    let (u, v) = (Mat::packed(u, n, n), Mat::packed(v, n, n));
    u.fill(zero, one);
    v.fill(zero, one);
    // First row and number of rows of each independent block.
    let mut blocks = vec![(0, n)];
    if n > SMLSIZ {
        for x in d.iter_mut() {
            if Float::abs(*x) < eps {
                *x = sign(eps, *x);
            }
        }
        blocks.clear();
        let mut start = 0;
        for i in 0..n - 1 {
            if Float::abs(e[i]) < eps {
                blocks.push((start, i + 1 - start));
                start = i + 1;
            }
        }
        blocks.push((start, n - start));
    }
    for &(start, size) in &blocks {
        if size == 1 {
            // May stay negative for now.
            continue;
        }
        let end = start + size;
        let (d, e) = (&mut d[start..end], &mut e[start..end - 1]);
        let (u, v) = (
            u.sub(start, start, size, size),
            v.sub(start, start, size, size),
        );
        if size <= SMLSIZ && !T::COMPLEX {
            lasdq(false, d, e, v, bt.sub(0, start, rows, size))?;
        } else {
            if size <= SMLSIZ {
                lasdq(false, d, e, v, u)?;
            } else {
                lasd0(d, e, u, v)?;
            }
            multiply(Op::N, start, u);
        }
    }

    // Divide by the singular values, leaving out negligible ones.
    let largest = d[iamax_v(Vct::new(d))];
    let tol = rcond * Float::abs(largest);
    let mut rank = 0;
    for (i, x) in d.iter_mut().enumerate() {
        let row = bt.col(i);
        if Float::abs(*x) <= tol {
            row.fill(zero);
        } else {
            rank += 1;
            lascl(*x, one, |mul| scale_parts::<T>(row, mul));
        }
        *x = Float::abs(*x);
    }
    for &(start, size) in &blocks {
        if size > 1 {
            multiply(Op::T, start, v.sub(start, start, size, size));
        }
    }

    lascl_slice(one, norm, d);
    sort(true, d);
    lascl(norm, one, |mul| {
        for i in 0..n {
            scale_parts::<T>(bt.col(i), mul);
        }
    });
    for i in 0..n {
        for j in 0..b.cols() {
            let im = if T::COMPLEX {
                bt.at(j * T::PARTS + 1, i)
            } else {
                zero
            };
            b.set(i, j, T::new(bt.at(j * T::PARTS, i), im));
        }
    }
    Ok(rank)
}

/// Multiplies elements that are stored as separate parts. As in Fortran this is a
/// complex product, which carries NaN over to the other part.
fn scale_parts<T: Scalar>(x: Vct<'_, T::Real>, mul: T::Real) {
    if !T::COMPLEX {
        for i in 0..x.len() {
            x.set(i, x.at(i) * mul);
        }
        return;
    }
    let mul = T::from_real(mul);
    for i in (0..x.len()).step_by(2) {
        let y = T::new(x.at(i), x.at(i + 1)) * mul;
        x.set(i, y.re());
        x.set(i + 1, y.im());
    }
}
