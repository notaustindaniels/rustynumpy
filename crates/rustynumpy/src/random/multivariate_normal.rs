//! The multivariate normal distribution.

use super::Generator;
use super::kernel::check_multivariate_normal;
use super::multivariate::with_axis;
use crate::args::options::options;
use crate::error::Result;
use crate::linalg::{self, SvdResult};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, IsClose, Kind, float64};
use rustynumpy_core as engine;

options! {
    /// Options of [`multivariate_normal`](super::Generator::multivariate_normal). The size can also
    /// be given directly.
    MultivariateNormal from shape(size) {
        /// `size=`: the shape of the result without its last axis.
        size: some_shape;
        /// `check_valid=`: what happens if the covariance matrix is not valid.
        check_valid: value(CheckValid) = CheckValid::Warn;
        /// `tol=`: the tolerance of this check.
        tol: into(f64) = 1e-8;
        /// `method=`: how the matrix is factorized, only for a [`Generator`](super::Generator).
        method: some(CovarianceMethod);
    }
}

/// `check_valid=` of [`multivariate_normal`](super::Generator::multivariate_normal): what happens if
/// the covariance matrix is not symmetric and positive semidefinite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CheckValid {
    /// `"warn"`: a `RuntimeWarning`.
    #[default]
    Warn,
    /// `"raise"`: a `ValueError`.
    Raise,
    /// `"ignore"`: nothing.
    Ignore,
}

/// `method=` of [`multivariate_normal`](super::Generator::multivariate_normal): how the covariance
/// matrix is factorized. Each method gives other numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CovarianceMethod {
    /// `"svd"`: the singular value decomposition, which is the slowest one, and can handle
    /// everything.
    #[default]
    Svd,
    /// `"eigh"`: the eigenvalue decomposition.
    Eigh,
    /// `"cholesky"`: the fastest one. It fails if the matrix is not positive definite, whatever
    /// `check_valid` is.
    Cholesky,
}

impl CheckValid {
    fn report(self, is_valid: impl FnOnce() -> Result<bool>) -> Result<()> {
        const TEXT: &str = "covariance is not symmetric positive-semidefinite.";
        if self == CheckValid::Ignore || is_valid()? {
            return Ok(());
        }
        match self {
            CheckValid::Raise => Err(engine::Error::value(TEXT))?,
            _ => warn(WarningKind::Runtime, TEXT),
        }
        Ok(())
    }
}

/// `multivariate_normal`, with independent standard normal numbers in the last axis of `x`.
fn transform(
    x: &Array,
    mean: &ArrayView<'_>,
    cov: &ArrayView<'_>,
    options: &MultivariateNormal,
    legacy: bool,
) -> Result<Array> {
    let tol = options.tol;
    let check = options.check_valid;
    let rows = x.reshape((-1, mean.size()))?;
    let result = match options.method.unwrap_or_default() {
        CovarianceMethod::Svd => {
            let SvdResult { u, s, vh } = linalg::svd(cov, ())?;
            check.report(|| {
                let product = (vh.t() * &s).matmul(&vh);
                crate::allclose(product, cov, IsClose::new().rtol(tol).atol(tol))
            })?;
            if legacy {
                rows.matmul(crate::sqrt(&s)?.reshape((-1, 1))? * vh) + mean
            } else {
                mean + rows.matmul((u * crate::sqrt(&s)?).t())
            }
        }
        CovarianceMethod::Eigh => {
            let (s, u) = linalg::eigh(cov, ())?;
            check.report(|| Ok(!s.less(-tol).any(())?.truth()?))?;
            // Tiny negative eigenvalues must not turn into NaN.
            mean + rows.matmul((u * crate::sqrt(s.abs())?).t())
        }
        CovarianceMethod::Cholesky => mean + rows.matmul(linalg::cholesky(cov, ())?.t()),
    };
    Ok(result.reshape(x.shape())?.into_owned())
}

/// Checks the arguments, and draws the numbers that [`transform`] needs with `standard_normal`.
pub(super) fn multivariate_normal(
    mean: &ArrayView<'_>,
    cov: &ArrayView<'_>,
    options: &MultivariateNormal,
    legacy: bool,
    standard_normal: impl FnOnce(&[isize]) -> Result<Array>,
) -> Result<Array> {
    if [mean, cov]
        .iter()
        .any(|a| a.dtype().kind() == Kind::Complex)
    {
        return Err(engine::Error::type_("mean and cov must not be complex"))?;
    }
    let d = check_multivariate_normal(mean.shape(), cov.shape()).map_err(engine::Error::from)?;
    let x = standard_normal(&with_axis(options.size.clone(), d))?;
    transform(&x, mean, &cov.astype(float64)?.into(), options, legacy)
}

impl Generator {
    /// `rng.multivariate_normal(mean, cov, size, check_valid, tol, method)`: the normal distribution
    /// in several dimensions, with the vector of the means and the covariance matrix.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// let cov = [[1.0, 0.8], [0.8, 1.0]];
    /// let points = rng.multivariate_normal([0.0, 0.0], cov, 100_000)?;
    /// assert_eq!(points.shape(), [100_000, 2]);
    /// assert!(np::allclose(points.t().matmul(&points) / 1e5, cov, np::IsClose::new().atol(0.02))?);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the shapes do not fit together, or the matrix cannot be factorized.
    #[track_caller]
    pub fn multivariate_normal(
        &mut self,
        mean: impl ArrayLike,
        cov: impl ArrayLike,
        options: impl Into<MultivariateNormal>,
    ) -> Result<Array> {
        let (mean, cov) = (mean.asarray(), cov.asarray());
        multivariate_normal(&mean, &cov, &options.into(), false, |shape| {
            self.standard_normal(shape)
        })
    }
}
