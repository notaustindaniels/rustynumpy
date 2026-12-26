//! The Dirichlet and the multivariate normal distribution.
//!
//! Ported from the methods `dirichlet` and `multivariate_normal` in
//! `numpy/random/_generator.pyx` and `numpy/random/mtrand.pyx`. Matrices are
//! slices in row-major order.

use crate::bitgen::BitGen;
use crate::distributions::{random_beta, random_standard_gamma};
use crate::error::{RandomError, Result};
use crate::legacy::{AugBitGen, legacy_standard_gamma};

/// Fills the rows of `out`, each of the length of `alpha`, with draws from the
/// Dirichlet distribution, like `Generator.dirichlet`.
///
/// Fails if an element of `alpha` is negative.
pub fn random_dirichlet<B: BitGen + ?Sized>(
    bitgen: &mut B,
    alpha: &[f64],
    out: &mut [f64],
) -> Result<()> {
    if alpha.iter().any(|&a| a < 0.0) {
        return Err(RandomError::value("alpha < 0"));
    }
    // The comparison is false for NaN, like that with the maximum in NumPy.
    if !alpha.iter().all(|&a| a < 0.1) {
        dirichlet_from_gamma(alpha, out, |shape| random_standard_gamma(bitgen, shape));
        return Ok(());
    }

    // If all elements of alpha are small, it may happen that all gamma variates
    // are zero, and normalising them would give NaN. Use the slower
    // stick-breaking method with beta variates then. The probability of NaN
    // with the threshold of 0.1 is smaller than 1.8e-31.
    out.fill(0.0);
    // tails[j] is the sum of alpha[j..].
    let mut tails = alpha.to_vec();
    let mut sum = 0.0;
    for tail in tails.iter_mut().rev() {
        sum += *tail;
        *tail = sum;
    }
    let Some(last) = alpha.len().checked_sub(1) else {
        return Ok(());
    };
    if sum > 0.0 {
        for row in out.chunks_exact_mut(alpha.len()) {
            let mut rest = 1.0;
            for j in 0..last {
                let v = random_beta(bitgen, alpha[j], tails[j + 1]);
                row[j] = rest * v;
                rest *= 1.0 - v;
                if tails[j + 1] == 0.0 {
                    // v must be 1, so nothing is left for the others.
                    break;
                }
            }
            row[last] = rest;
        }
    }
    Ok(())
}

/// Fills the rows of `out`, each of the length of `alpha`, with draws from the
/// Dirichlet distribution, like `RandomState.dirichlet`.
///
/// Fails if an element of `alpha` is not positive.
pub fn legacy_dirichlet<B: BitGen + ?Sized>(
    aug: &mut AugBitGen<B>,
    alpha: &[f64],
    out: &mut [f64],
) -> Result<()> {
    if alpha.iter().any(|&a| a <= 0.0) {
        return Err(RandomError::value("alpha <= 0"));
    }
    dirichlet_from_gamma(alpha, out, |shape| legacy_standard_gamma(aug, shape));
    Ok(())
}

/// Normalises vectors of gamma variates.
fn dirichlet_from_gamma(alpha: &[f64], out: &mut [f64], mut gamma: impl FnMut(f64) -> f64) {
    for row in out.chunks_exact_mut(alpha.len().max(1)) {
        let mut sum = 0.0;
        for (x, &shape) in row.iter_mut().zip(alpha) {
            *x = gamma(shape);
            sum += *x;
        }
        let factor = 1.0 / sum;
        for x in row {
            *x *= factor;
        }
    }
}

/// Checks the shapes of the arguments of `multivariate_normal` and returns the
/// number of dimensions of the distribution.
pub fn check_multivariate_normal(mean_shape: &[usize], cov_shape: &[usize]) -> Result<usize> {
    let &[d] = mean_shape else {
        return Err(RandomError::value("mean must be 1 dimensional"));
    };
    match *cov_shape {
        [rows, columns] if rows == columns => {
            if rows != d {
                return Err(RandomError::value("mean and cov must have same length"));
            }
            Ok(d)
        }
        _ => Err(RandomError::value("cov must be 2 dimensional and square")),
    }
}

/// A decomposition of a `d` by `d` covariance matrix, computed by a linear
/// algebra library. The variants are the values of the `method` argument of
/// `Generator.multivariate_normal`.
#[derive(Clone, Copy, Debug)]
pub enum CovarianceFactors<'a> {
    /// The result of `numpy.linalg.svd(cov)`: `cov = (u * s) @ vh`.
    Svd {
        /// Left singular vectors in columns.
        u: &'a [f64],
        /// Singular values.
        s: &'a [f64],
        /// Right singular vectors in rows.
        vh: &'a [f64],
    },
    /// The result of `numpy.linalg.eigh(cov)`: `cov = (v * w) @ v.T`.
    Eigh {
        /// Eigenvalues.
        w: &'a [f64],
        /// Eigenvectors in columns.
        v: &'a [f64],
    },
    /// The result of `numpy.linalg.cholesky(cov)`: `cov = l @ l.T`.
    Cholesky {
        /// The lower triangular factor.
        l: &'a [f64],
    },
}

impl CovarianceFactors<'_> {
    /// Whether `cov` is symmetric and positive semidefinite up to `tol`, the
    /// condition behind the warning or error of `multivariate_normal`.
    ///
    /// # Panics
    /// If the lengths of the slices do not match.
    pub fn is_positive_semidefinite(&self, cov: &[f64], tol: f64) -> bool {
        match *self {
            // The decomposition would have failed.
            CovarianceFactors::Cholesky { .. } => true,
            CovarianceFactors::Eigh { w, .. } => !w.iter().any(|&w| w < -tol),
            CovarianceFactors::Svd { s, vh, .. } => {
                let d = s.len();
                assert!(vh.len() == d * d && cov.len() == d * d);
                // allclose((vh.T * s) @ vh, cov, rtol=tol, atol=tol)
                (0..d * d).all(|k| {
                    let (i, j) = (k / d, k % d);
                    let x: f64 = (0..d).map(|l| vh[l * d + i] * s[l] * vh[l * d + j]).sum();
                    let y = cov[k];
                    (x - y).abs() <= tol + tol * y.abs() && y.is_finite() || x == y
                })
            }
        }
    }

    /// The matrix `A` with `A @ A.T == cov` by which `Generator` multiplies
    /// vectors of independent normal variates.
    pub fn factor(&self) -> Vec<f64> {
        let scale_columns = |m: &[f64], scale: Vec<f64>| -> Vec<f64> {
            assert_eq!(m.len(), scale.len() * scale.len());
            let columns = scale.iter().cycle();
            m.iter().zip(columns).map(|(&x, &s)| x * s).collect()
        };
        match *self {
            CovarianceFactors::Cholesky { l } => l.to_vec(),
            // Tiny negative eigenvalues must not turn into NaN.
            CovarianceFactors::Eigh { w, v } => {
                scale_columns(v, w.iter().map(|&w| w.abs().sqrt()).collect())
            }
            CovarianceFactors::Svd { u, s, .. } => {
                scale_columns(u, s.iter().map(|&s| s.sqrt()).collect())
            }
        }
    }

    /// The matrix `A` that `RandomState` uses, which knows the variant
    /// [`Svd`](CovarianceFactors::Svd) only and takes its right singular
    /// vectors. For the other variants, the same as
    /// [`factor`](CovarianceFactors::factor).
    pub fn legacy_factor(&self) -> Vec<f64> {
        let CovarianceFactors::Svd { s, vh, .. } = *self else {
            return self.factor();
        };
        let d = s.len();
        assert_eq!(vh.len(), d * d);
        (0..d * d)
            .map(|k| s[k % d].sqrt() * vh[k % d * d + k / d])
            .collect()
    }
}

/// Turns the rows of `x`, independent standard normal variates, into draws from
/// the multivariate normal distribution: `x = mean + x @ factor.T`.
///
/// NumPy leaves the product to the BLAS library, whose results may differ in
/// the last digits because it adds in another order.
///
/// # Panics
/// If `factor` is not a square matrix with the length of `mean`.
pub fn transform_multivariate_normal(mean: &[f64], factor: &[f64], x: &mut [f64]) {
    let d = mean.len();
    assert_eq!(factor.len(), d * d, "factor must be a square matrix");
    if d == 0 {
        return;
    }
    let mut z = vec![0.0; d];
    for row in x.chunks_exact_mut(d) {
        z.copy_from_slice(row);
        for ((x, &mean), a) in row.iter_mut().zip(mean).zip(factor.chunks_exact(d)) {
            *x = mean + a.iter().zip(&z).map(|(&a, &z)| a * z).sum::<f64>();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Pcg64;

    #[test]
    fn dirichlet_rows_sum_to_one() {
        for alpha in [
            &[0.5, 1.0, 20.0][..],
            &[0.01, 0.0, 0.09, 0.02],
            &[1e-300; 2],
        ] {
            let mut out = vec![-1.0; alpha.len() * 100];
            random_dirichlet(&mut Pcg64::new(5), alpha, &mut out).unwrap();
            for row in out.chunks(alpha.len()) {
                assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-14, "{row:?}");
                assert!(row.iter().all(|x| (0.0..=1.0).contains(x)));
            }
        }
    }

    #[test]
    fn dirichlet_degenerate() {
        let mut out = [7.0; 6];
        random_dirichlet(&mut Pcg64::new(5), &[0.0; 3], &mut out).unwrap();
        assert_eq!(out, [0.0; 6]);
        random_dirichlet(&mut Pcg64::new(5), &[], &mut []).unwrap();
        // Everything goes to the only category with a positive parameter.
        random_dirichlet(&mut Pcg64::new(5), &[0.05, 0.0, 0.0], &mut out).unwrap();
        assert_eq!(out, [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);
        for alpha in [[1.0, -0.5], [f64::NEG_INFINITY, 0.0]] {
            let error = random_dirichlet(&mut Pcg64::new(5), &alpha, &mut out).unwrap_err();
            assert_eq!(error.message(), "alpha < 0");
        }
        let mut aug = AugBitGen::new(Pcg64::new(5));
        let error = legacy_dirichlet(&mut aug, &[1.0, 0.0], &mut out).unwrap_err();
        assert_eq!(error.message(), "alpha <= 0");
    }

    #[test]
    fn covariance_factors() {
        // [[4, 2], [2, 3]]
        let cov = [4.0, 2.0, 2.0, 3.0];
        let l = [2.0, 0.0, 1.0, 2f64.sqrt()];
        let root = 17f64.sqrt();
        let w = [(7.0 - root) / 2.0, (7.0 + root) / 2.0];
        let vector = |w: f64| {
            let norm = 2f64.hypot(w - 4.0);
            [2.0 / norm, (w - 4.0) / norm]
        };
        let (a, b) = (vector(w[0]), vector(w[1]));
        let v = [a[0], b[0], a[1], b[1]];
        // In descending order, with the signs of one pair flipped.
        let (s, u) = ([w[1], w[0]], [b[0], -a[0], b[1], -a[1]]);
        let vh = [b[0], b[1], -a[0], -a[1]];
        let all = [
            CovarianceFactors::Cholesky { l: &l },
            CovarianceFactors::Eigh { w: &w, v: &v },
            CovarianceFactors::Svd {
                u: &u,
                s: &s,
                vh: &vh,
            },
        ];
        for factors in all {
            assert!(factors.is_positive_semidefinite(&cov, 1e-8));
            for a in [factors.factor(), factors.legacy_factor()] {
                for (k, &expected) in cov.iter().enumerate() {
                    let (i, j) = (k / 2 * 2, k % 2 * 2);
                    let product = a[i] * a[j] + a[i + 1] * a[j + 1];
                    assert!((product - expected).abs() < 1e-14);
                }
            }
        }
        assert!(!all[1].is_positive_semidefinite(&cov, -5.0));
        assert!(!all[2].is_positive_semidefinite(&[4.0, 2.0, 1.0, 3.0], 1e-8));
        assert!(!all[2].is_positive_semidefinite(&[f64::INFINITY, 2.0, 2.0, 3.0], 1e-8));
    }

    #[test]
    fn transformation() {
        let mut x = [1.0, 2.0, -1.0, 0.5];
        transform_multivariate_normal(&[10.0, 20.0], &[2.0, 0.0, 1.0, 3.0], &mut x);
        assert_eq!(x, [12.0, 27.0, 8.0, 20.5]);
    }

    #[test]
    fn shapes() {
        let message = |mean: &[usize], cov: &[usize]| {
            let result = check_multivariate_normal(mean, cov);
            result.unwrap_err().message().to_owned()
        };
        assert_eq!(check_multivariate_normal(&[3], &[3, 3]), Ok(3));
        assert_eq!(message(&[], &[3, 3]), "mean must be 1 dimensional");
        for cov in [&[3][..], &[3, 2], &[3, 3, 3]] {
            assert_eq!(message(&[3], cov), "cov must be 2 dimensional and square");
        }
        assert_eq!(message(&[2], &[3, 3]), "mean and cov must have same length");
    }
}
