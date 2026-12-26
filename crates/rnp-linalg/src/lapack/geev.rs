//! Eigenvalues and eigenvectors of general matrices: `xGEEV`.

use super::Error;
use super::gesdd::{max_abs, scale_into_range};
use super::hessenberg::{gebal, gehrd, orghr};
use super::hqr::hseqr;
use super::rotations::{lartg, lascl};
use super::trevc::{trevc_complex, trevc_real};
use crate::blas::level1::{nrm2_v, rot_v, scal_real, scal_v};
use crate::lapack::householder::lapy2;
use crate::scalar::{Real, Scalar};
use crate::view::{Mat, disjoint};
use rnp_math::{Complex, Float};

/// Computes the eigenvalues `w` of a square matrix and, if `v` is given, its right
/// eigenvectors, the columns of `V` with `A * V = V * diag(w)` (`xGEEV`).
///
/// Both are complex even for real matrices, whose complex eigenvalues come in
/// conjugate pairs, the one with positive imaginary part first. Eigenvectors have norm
/// 1; the largest element of a complex one is real. `A` is overwritten.
///
/// # Errors
/// If `A` contains NaN or infinity, or the QR algorithm does not converge.
///
/// # Panics
/// If the dimensions do not match or the matrices overlap.
pub fn geev<T: Scalar>(
    a: Mat<'_, T>,
    w: &mut [Complex<T::Real>],
    v: Option<Mat<'_, Complex<T::Real>>>,
) -> Result<(), Error> {
    let n = a.rows();
    assert!(a.cols() == n && w.len() == n);
    if let Some(v) = v {
        assert!(v.rows() == n && v.cols() == n);
        assert!(disjoint(a, v), "the matrices overlap");
    }
    if n == 0 {
        return Ok(());
    }
    let norm = max_abs(a);
    if !Float::is_finite(norm) {
        return Err(Error::BadInput);
    }
    let small = T::Real::SAFE_MIN.sqrt() / T::Real::PREC;
    let scaled = scale_into_range(a, norm, small);

    let balance = gebal(a);
    let mut tau = vec![T::zero(); n - 1];
    gehrd(a, balance.lo, balance.hi, &mut tau);
    let failed;
    if let Some(v) = v {
        if T::COMPLEX {
            // SAFETY: `Scalar` is sealed: a type with an imaginary part is the complex
            // number made of two of its `Real`.
            let z: Mat<'_, T> = unsafe { Mat::from_raw(v.as_ptr().cast(), n, n, v.ld()) };
            orghr(a, balance.lo, balance.hi, &tau, z);
            failed = hseqr(true, a, balance.lo, balance.hi, w, z);
            if failed == 0 {
                trevc_complex(a, z);
                balance.restore(z);
                normalize_complex(z);
            }
        } else {
            let mut buf = vec![T::Real::ZERO; n * n];
            let z = Mat::packed(&mut buf, n, n);
            // SAFETY: a type without imaginary part is its own `Real`.
            let a: Mat<'_, T::Real> = unsafe { Mat::from_raw(a.as_ptr().cast(), n, n, a.ld()) };
            let tau: Vec<T::Real> = tau.iter().map(|x| x.re()).collect();
            orghr(a, balance.lo, balance.hi, &tau, z);
            failed = hseqr(true, a, balance.lo, balance.hi, w, z);
            if failed == 0 {
                trevc_real(a, z);
                balance.restore(z);
                expand(w, z, v);
            }
        }
    } else {
        let none = Mat::new(&mut [], 0, n, 0);
        failed = hseqr(false, a, balance.lo, balance.hi, w, none);
    }
    if failed != 0 {
        return Err(Error::NoConvergence(failed));
    }
    if let Some(target) = scaled {
        lascl(target, norm, |mul| {
            for x in w.iter_mut() {
                *x = if T::COMPLEX {
                    *x * Complex::from(mul)
                } else {
                    // `DGEEV` has one vector for each part.
                    *x * mul
                };
            }
        });
    }
    Ok(())
}

/// Scales the columns of a matrix to norm 1 and rotates each so that its largest
/// element is real.
fn normalize_complex<T: Scalar>(v: Mat<'_, T>) {
    for i in 0..v.cols() {
        let column = v.col(i);
        scal_real(T::Real::ONE / nrm2_v(column), column);
        let sizes = (0..column.len()).map(|k| column.at(k).norm_sqr());
        let (k, largest) = first_largest(sizes);
        scal_v(column.at(k).conj().div_real(largest.sqrt()), column);
        column.set(k, T::from_real(column.at(k).re()));
    }
}

/// Position and value of the first largest number, ignoring NaN (`IDAMAX`).
fn first_largest<R: Real>(x: impl Iterator<Item = R>) -> (usize, R) {
    let mut best = (0, R::ZERO);
    for (i, x) in x.enumerate() {
        if i == 0 || x > best.1 {
            best = (i, x);
        }
    }
    best
}

/// Normalises the eigenvectors of a real matrix, which are stored in `z` such that a
/// conjugate pair takes up two columns, and writes them out as complex numbers.
fn expand<R: Real>(w: &[Complex<R>], z: Mat<'_, R>, v: Mat<'_, Complex<R>>) {
    let n = z.rows();
    let mut i = 0;
    while i < n {
        let re = z.col(i);
        if w[i].im == R::ZERO {
            scal_real(R::ONE / nrm2_v(re), re);
            for k in 0..n {
                v.set(
                    k,
                    i,
                    Complex {
                        re: re.at(k),
                        im: R::ZERO,
                    },
                );
            }
            i += 1;
            continue;
        }
        let im = z.col(i + 1);
        let scale = R::ONE / lapy2(nrm2_v(re), nrm2_v(im));
        scal_real(scale, re);
        scal_real(scale, im);
        let (k, _) = first_largest((0..n).map(|k| re.at(k) * re.at(k) + im.at(k) * im.at(k)));
        let (cs, sn, _) = lartg(re.at(k), im.at(k));
        rot_v(re, im, cs, sn);
        im.set(k, R::ZERO);
        for k in 0..n {
            v.set(
                k,
                i,
                Complex {
                    re: re.at(k),
                    im: im.at(k),
                },
            );
            v.set(
                k,
                i + 1,
                Complex {
                    re: re.at(k),
                    im: -im.at(k),
                },
            );
        }
        i += 2;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_matrix() {
        // Eigenvalues 1 + i and 1 - i, as in the documentation of numpy.linalg.eig.
        let mut a = [1.0f64, 1.0, -1.0, 1.0];
        let mut w = [Complex { re: 0.0, im: 0.0 }; 2];
        let mut v = [w[0]; 4];
        geev(
            Mat::packed(&mut a, 2, 2),
            &mut w,
            Some(Mat::packed(&mut v, 2, 2)),
        )
        .unwrap();
        assert_eq!(
            w,
            [Complex { re: 1.0, im: 1.0 }, Complex { re: 1.0, im: -1.0 }]
        );
        let r = 0.5f64.sqrt();
        for (x, y) in v.iter().zip([(r, 0.0), (0.0, -r), (r, 0.0), (0.0, r)]) {
            assert!(
                (x.re - y.0).abs() < 1e-15 && (x.im - y.1).abs() < 1e-15,
                "{v:?}"
            );
        }
    }

    #[test]
    fn rejects_values_that_are_not_finite() {
        for x in [f32::NAN, f32::INFINITY] {
            let mut w = [Complex { re: 0.0, im: 0.0 }; 1];
            assert_eq!(
                geev(Mat::packed(&mut [x], 1, 1), &mut w, None),
                Err(Error::BadInput)
            );
        }
    }
}
