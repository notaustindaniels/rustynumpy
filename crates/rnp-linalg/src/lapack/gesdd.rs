//! Singular value decomposition of general matrices by divide and conquer:
//! `xGESDD`.

use super::Error;
use super::bdsdc::{bdsdc, singular_values};
use super::bidiag::gebrd;
use super::householder::{copy_transposed, geqrf, orgqr};
use super::rotations::{lascl, lascl_slice, scale_fully};
use crate::blas::level2::Op;
use crate::blas::level3::gemm_v;
use crate::scalar::{Real, Scalar};
use crate::view::{Mat, disjoint};
use rnp_math::Float;

/// Which singular vectors [`gesdd`] computes; `k` is the smaller dimension of the
/// matrix.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SvdVectors {
    /// None, only the singular values (`JOBZ = 'N'`).
    None,
    /// The first `k` on both sides (`JOBZ = 'S'`).
    Thin,
    /// All, so that `U` and `V^H` are square (`JOBZ = 'A'`).
    Full,
}

/// Computes the singular value decomposition `A = U * diag(s) * V^H` (`xGESDD`).
///
/// The singular values come out in descending order. For an `m` x `n` matrix and
/// `k = min(m, n)`, `u` must be `m` x `k` and `vt` `k` x `n` for
/// [`SvdVectors::Thin`], `m` x `m` and `n` x `n` for [`SvdVectors::Full`]; for
/// [`SvdVectors::None`] they are ignored and may be empty. `a` is destroyed. If
/// `k` is zero, nothing happens.
///
/// # Errors
/// [`Error::BadInput`] if `a` contains NaN, [`Error::NoConvergence`] if the
/// iteration fails. The outputs hold no useful values then.
///
/// # Panics
/// If a shape does not fit or the matrices overlap.
#[track_caller]
pub fn gesdd<T: Scalar>(
    vectors: SvdVectors,
    a: Mat<'_, T>,
    s: &mut [T::Real],
    u: Mat<'_, T>,
    vt: Mat<'_, T>,
) -> Result<(), Error> {
    let (m, n) = (a.rows(), a.cols());
    // `long` and `short` refer to the dimensions of A.
    let (long, short) = (m.max(n), m.min(n));
    assert_eq!(
        s.len(),
        short,
        "one singular value per row or column is needed"
    );
    match vectors {
        SvdVectors::None => {}
        SvdVectors::Thin => {
            assert!(u.rows() == m && u.cols() == short, "U has the wrong shape");
            assert!(
                vt.rows() == short && vt.cols() == n,
                "VT has the wrong shape"
            );
        }
        SvdVectors::Full => {
            assert!(u.rows() == m && u.cols() == m, "U has the wrong shape");
            assert!(vt.rows() == n && vt.cols() == n, "VT has the wrong shape");
        }
    }
    if vectors != SvdVectors::None {
        let apart = disjoint(a, u) && disjoint(a, vt) && disjoint(u, vt);
        assert!(apart, "the matrices overlap");
    }
    if short == 0 {
        return Ok(());
    }
    let norm = max_abs(a);
    if norm.is_nan() {
        return Err(Error::BadInput);
    }
    let small = T::Real::SAFE_MIN.sqrt() / T::Real::PREC;
    let scaled = scale_into_range(a, norm, small);

    // Work on the transpose of a wide matrix, and calculate the transpose of V^H. LAPACK
    // calculates V^H itself, and its adjoint would have other signs of zeros.
    let wide = m < n;
    let mut buf = Vec::new();
    let a = if wide {
        buf.resize(n * m, T::zero());
        let t = Mat::packed(&mut buf, n, m);
        copy_transposed(a, false, t);
        t
    } else {
        a
    };
    // A matrix that is much longer than wide is reduced to triangular form first.
    // The crossover point is a matter of speed, but also decides some signs.
    let ratio = if T::COMPLEX { 17.0 / 9.0 } else { 11.0 / 6.0 };
    let reduce = long >= (short as f64 * ratio) as usize;
    let mut tau = Vec::new();
    let mut tri = Vec::new();
    let b = if reduce {
        tau.resize(short, T::zero());
        geqrf(a, &mut tau);
        // R, or R^T = L for a wide matrix.
        tri.resize(short * short, T::zero());
        let b = Mat::packed(&mut tri, short, short);
        for j in 0..short {
            for i in 0..=j {
                if wide {
                    b.set(j, i, a.at(i, j));
                } else {
                    b.set(i, j, a.at(i, j));
                }
            }
        }
        b
    } else {
        a
    };
    let mut e = vec![T::Real::ZERO; short];
    let reflections = gebrd(b, s, &mut e);

    if vectors == SvdVectors::None {
        singular_values(s, &mut e)?;
    } else {
        let order = short * short;
        let mut real = vec![T::Real::ZERO; 2 * order];
        let (left, right) = real.split_at_mut(order);
        let left = Mat::packed(left, short, short);
        let right = Mat::packed(right, short, short);
        // The transpose of a wide matrix has been reduced to upper bidiagonal form,
        // so the matrix itself to lower bidiagonal form, unless it was reduced to a
        // triangle before.
        let lower = wide && !reduce;
        bdsdc(lower, s, &mut e, left, right)?;
        // Which side belongs to the longer dimension of the matrix.
        let (long_real, short_real) = if wide { (right, left) } else { (left, right) };

        // The shorter side, `short` x `short`.
        let mut short_buf = Vec::new();
        let short_out = if wide {
            // The left vectors, which can be computed in place.
            u
        } else {
            short_buf.resize(order, T::zero());
            Mat::packed(&mut short_buf, short, short)
        };
        copy_real(short_real, short_out);
        // The longer side.
        let count = if vectors == SvdVectors::Full {
            long
        } else {
            short
        };
        let mut long_buf = Vec::new();
        let long_out = if wide {
            long_buf.resize(long * count, T::zero());
            Mat::packed(&mut long_buf, long, count)
        } else {
            u
        };
        if reduce {
            let mut core = vec![T::zero(); order];
            let core = Mat::packed(&mut core, short, short);
            copy_real(long_real, core);
            if wide {
                reflections.apply_p(Op::N, true, b, core);
                reflections.apply_q(Op::N, b, short_out);
            } else {
                reflections.apply_q(Op::N, b, core);
                reflections.apply_p(Op::N, true, b, short_out);
            }
            for j in 0..short {
                let reflection = a.col_at(j, j, long - j);
                long_out.col_at(j, j, long - j).copy_from(reflection);
            }
            orgqr(long_out, &tau);
            let q = long_out.sub(0, 0, long, short);
            gemm_v(Op::N, Op::N, T::one(), q, core, T::zero(), a);
            q.copy_from(a);
        } else {
            long_out.fill(T::zero(), T::one());
            copy_real(long_real, long_out.sub(0, 0, short, short));
            reflections.apply_q(Op::N, b, long_out);
            reflections.apply_p(Op::N, true, b, short_out);
        }
        copy_transposed(if wide { long_out } else { short_out }, false, vt);
    }
    if let Some(target) = scaled {
        lascl_slice(target, norm, s);
    }
    Ok(())
}

/// Copies a real matrix.
pub(crate) fn copy_real<T: Scalar>(src: Mat<'_, T::Real>, dst: Mat<'_, T>) {
    for j in 0..src.cols() {
        for i in 0..src.rows() {
            dst.set(i, j, T::from_real(src.at(i, j)));
        }
    }
}

/// If the largest magnitude `norm` in `a` lies outside the interval from `small` to
/// `1 / small`, scales `a` accordingly and returns the new norm.
pub(crate) fn scale_into_range<T: Scalar>(
    a: Mat<'_, T>,
    norm: T::Real,
    small: T::Real,
) -> Option<T::Real> {
    let big = T::Real::ONE / small;
    let target = if norm > T::Real::ZERO && norm < small {
        small
    } else if norm > big {
        big
    } else {
        return None;
    };
    scale(a, norm, target);
    Some(target)
}

/// `A *= cto / cfrom` without intermediate over- or underflow (`xLASCL`).
pub(crate) fn scale<T: Scalar>(a: Mat<'_, T>, cfrom: T::Real, cto: T::Real) {
    lascl(cfrom, cto, |mul| {
        for j in 0..a.cols() {
            scale_fully(a.col(j), mul);
        }
    });
}

/// Largest magnitude in a matrix, NaN if there is any (`xLANGE` with `NORM = 'M'`).
pub(crate) fn max_abs<T: Scalar>(a: Mat<'_, T>) -> T::Real {
    let mut norm = T::Real::ZERO;
    for j in 0..a.cols() {
        for i in 0..a.rows() {
            let x = a.at(i, j).modulus();
            if norm < x || x.is_nan() {
                norm = x;
            }
        }
    }
    norm
}
