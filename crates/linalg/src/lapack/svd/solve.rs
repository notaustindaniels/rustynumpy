//! Least squares with a bidiagonal matrix
//! (`f2c_{s,d,c,z}_lapack.c`: `?lalsd`).

use rustynumpy_math::blas::{BlasScalar, Mat, Uplo};

use super::bdsqr::{lasdq, lower_to_upper, unused};
use super::compact::Compact;
use super::complex::larcm;
use super::divide::{for_each_part, rescale};
use crate::lapack::util::{Kind, Norm, block, eps, lanst, lascl, laset, lasrt, space};

/// The right vectors of a part of the matrix.
enum Right<R: BlasScalar> {
    /// The part has a single row.
    One,
    /// The matrix of the vectors.
    Small(Vec<R>),
    Large(Compact<R>),
}

/// Minimise the norm of `b - A * x` for the bidiagonal matrix `A` with the diagonal `d`
/// and `e` next to it, and replace `b` by the solution `x` of smallest norm.
///
/// Singular values up to `rcond` times the largest count as zero; an `rcond` that is not
/// between 0 and 1 means the relative accuracy of the type. `d` becomes the singular
/// values in decreasing order, and the result is the number of those that are not zero.
/// `e` is destroyed. The error is a positive number if there is no convergence.
pub unsafe fn lalsd<T: BlasScalar>(
    uplo: Uplo,
    d: &mut [T::Real],
    e: &mut [T::Real],
    b: Mat<T>,
    rcond: T::Real,
) -> Result<usize, usize> {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let (n, nrhs) = (d.len(), b.cols());
    assert_eq!(b.rows(), n, "lalsd: right-hand sides do not fit");
    let rcond = if rcond <= zero || rcond >= one { eps::<T::Real>() } else { rcond };
    if n == 0 {
        return Ok(0);
    }
    if n == 1 {
        if d[0] == zero {
            b.fill(T::ZERO, T::ZERO);
            return Ok(0);
        }
        lascl(Kind::General, d[0], one, b);
        d[0] = d[0].abs();
        return Ok(1);
    }
    let e = &mut e[..n - 1];
    if uplo == Uplo::Lower {
        lower_to_upper(d, e, |i, c, s| b.row(i).rot(b.row(i + 1), c, s));
    }
    let norm = lanst(Norm::Max, d, e);
    if norm == zero {
        b.fill(T::ZERO, T::ZERO);
        return Ok(0);
    }
    rescale(norm, one, d);
    rescale(norm, one, e);

    // Compute the singular values and multiply `b` by the left vectors.
    let mut parts = Vec::new();
    let small = |d: &mut [T::Real], e: &mut [T::Real], b: Mat<T>| {
        let n = d.len();
        let mut vt = vec![zero; n * n];
        let view = Mat::from_slice(&mut vt, n, n, n);
        laset(None, zero, one, view);
        match lasdq(false, d, e, view, unused(), b) {
            0 => Ok(Right::Small(vt)),
            info => Err(info),
        }
    };
    if n <= block::SMALL_PROBLEM {
        parts.push((0..n, small(d, e, b)?));
    } else {
        let copy = e.to_vec();
        let info = for_each_part(d, &copy, |d, rows| {
            let b = b.sub(rows.start, 0, rows.len(), nrhs);
            let d = &mut d[rows.clone()];
            let e = &mut e[rows.start..rows.end - 1];
            let vectors = if rows.len() == 1 {
                Ok(Right::One)
            } else if rows.len() <= block::SMALL_PROBLEM {
                small(d, e, b)
            } else {
                Compact::new(d, e).map(|compact| {
                    compact.left(b);
                    Right::Large(compact)
                })
            };
            match vectors {
                Ok(vectors) => {
                    parts.push((rows, vectors));
                    0
                }
                Err(info) => info,
            }
        });
        if info != 0 {
            return Err(info);
        }
    }

    let largest = d.iter().fold(zero, |max, d| if d.abs() > max { d.abs() } else { max });
    let tol = rcond * largest;
    let mut rank = 0;
    for (i, d) in d.iter_mut().enumerate() {
        let row = b.sub(i, 0, 1, nrhs);
        if d.abs() <= tol {
            row.fill(T::ZERO, T::ZERO);
        } else {
            lascl(Kind::General, *d, one, row);
            rank += 1;
        }
        *d = d.abs();
    }

    // Multiply by the right vectors.
    let mut work = Vec::new();
    for (rows, vectors) in &mut parts {
        let len = rows.len();
        let b = b.sub(rows.start, 0, len, nrhs);
        match vectors {
            Right::One => {}
            Right::Small(vt) => {
                let product = Mat::col_major(space(&mut work, len * nrhs), len, nrhs, len);
                larcm(Mat::from_slice(vt, len, len, len).t(), b, product);
                b.copy_from(product);
            }
            Right::Large(compact) => compact.right(b),
        }
    }
    rescale(one, norm, d);
    lasrt(true, d);
    lascl(Kind::General, norm, one, b);
    Ok(rank)
}
