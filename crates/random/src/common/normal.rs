//! `multivariate_normal` of `Generator` and `RandomState`, apart from the normal variates.

use std::str::FromStr;

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{Error, ErrorKind, Result};
use rustynumpy_core::umath::{matmul, ufuncs};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{bail, umath};
use rustynumpy_linalg::lapack::eig_symmetric::syevd;
use rustynumpy_linalg::lapack::factor::potrf;
use rustynumpy_linalg::lapack::svd::{Job, Svd, gesdd};
use rustynumpy_math::blas::{Mat, Uplo};

use super::walk::{cast, elements};

/// What to do if a covariance matrix is not positive semidefinite.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum CheckValid {
    /// Issue a `RuntimeWarning` (`"warn"`).
    #[default]
    Warn,
    /// Fail with a `ValueError` (`"raise"`).
    Raise,
    /// Nothing; it is not checked (`"ignore"`).
    Ignore,
}

impl FromStr for CheckValid {
    type Err = Error;
    fn from_str(text: &str) -> Result<CheckValid> {
        Ok(match text {
            "warn" => CheckValid::Warn,
            "raise" => CheckValid::Raise,
            "ignore" => CheckValid::Ignore,
            _ => bail!(Value, "check_valid must equal 'warn', 'raise', or 'ignore'"),
        })
    }
}

/// How `multivariate_normal` finds a matrix `A` with `A @ A.T == cov`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MultivariateNormalMethod {
    /// By the singular value decomposition (`"svd"`), the slowest and most robust way.
    #[default]
    Svd,
    /// By eigenvalues (`"eigh"`).
    Eigh,
    /// By the decomposition of Cholesky (`"cholesky"`), the fastest way, for positive definite
    /// matrices only.
    Cholesky,
}
use MultivariateNormalMethod as Method;

impl FromStr for MultivariateNormalMethod {
    type Err = Error;
    fn from_str(text: &str) -> Result<Method> {
        Ok(match text {
            "svd" => Method::Svd,
            "eigh" => Method::Eigh,
            "cholesky" => Method::Cholesky,
            _ => bail!(Value, "method must be one of {{'eigh', 'svd', 'cholesky'}}"),
        })
    }
}

/// The parameters of a normal distribution in several dimensions.
pub struct Normal<'a> {
    /// The expected values, one for each dimension.
    pub mean: &'a NdArray,
    /// The covariances, a square matrix.
    pub cov: &'a NdArray,
    /// How to decompose `cov`.
    pub method: MultivariateNormalMethod,
    /// Is this for `RandomState`? It adds the numbers up in another order.
    pub legacy: bool,
}

/// A square matrix of `float64` in C order.
struct Square {
    n: usize,
    values: Vec<f64>,
}

impl Square {
    /// From a matrix whose columns are stored one after the other.
    fn from_columns(n: usize, columns: &[f64]) -> Square {
        let at = |i: usize| columns[i % n * n + i / n];
        Square { n, values: (0..columns.len()).map(at).collect() }
    }
    /// Multiply each column by a factor.
    fn scale_columns(&mut self, factors: &[f64]) {
        for (i, value) in self.values.iter_mut().enumerate() {
            *value *= factors[i % self.n];
        }
    }
    fn into_array(self) -> Result<NdArray> {
        NdArray::from_shape_vec((self.n, self.n), self.values)
    }
}

impl Normal<'_> {
    /// Check the parameters before anything is drawn.
    pub fn check(&self) -> Result<()> {
        self.check_types()?;
        self.check_shapes()
    }

    /// The part of [`check`](Normal::check) that comes before NumPy looks at `size`.
    pub fn check_types(&self) -> Result<()> {
        let is_complex = |array: &NdArray| array.dtype().num().is_complex();
        if !self.legacy && (is_complex(self.mean) || is_complex(self.cov)) {
            bail!(Type, "mean and cov must not be complex");
        }
        Ok(())
    }

    /// The part of [`check`](Normal::check) that comes after NumPy looks at `size`.
    pub fn check_shapes(&self) -> Result<()> {
        let (mean, cov) = (self.mean, self.cov);
        if mean.ndim() != 1 {
            bail!(Value, "mean must be 1 dimensional");
        }
        if cov.ndim() != 2 || cov.shape()[0] != cov.shape()[1] {
            bail!(Value, "cov must be 2 dimensional and square");
        }
        if mean.shape()[0] != cov.shape()[0] {
            bail!(Value, "mean and cov must have same length");
        }
        Ok(())
    }

    /// Variates from normal ones, both with one in each row. The parameters have been
    /// [checked](Normal::check). `valid` returns what to do about an invalid matrix, and by how
    /// much it may be wrong; it is only called if this can be found out.
    pub fn transform(
        &self,
        x: &NdArray,
        valid: impl FnOnce() -> Result<(CheckValid, f64)>,
    ) -> Result<NdArray> {
        let n = self.mean.size();
        // Also for other types, so that the tolerance means something.
        let cov = cast(self.cov, &DType::F64, Casting::Unsafe)?;
        let mut columns: Vec<f64> = elements(&cov.t()).collect();
        let error = |message: &str| Err(Error::new(ErrorKind::LinAlg, message));
        let (factor, is_valid) = match self.method {
            Method::Svd => {
                let Ok(Svd { s, u, vt }) = gesdd(n, n, &mut columns, Job::Full) else {
                    return error("SVD did not converge");
                };
                let (u, vt) = (Square::from_columns(n, &u), Square::from_columns(n, &vt));
                let is_valid = check(valid, |tolerance| is_product(&s, &vt, &cov, tolerance))?;
                let roots: Vec<f64> = s.iter().map(|s| s.sqrt()).collect();
                if self.legacy {
                    // `np.sqrt(s)[:, None] * v`
                    let Square { n, mut values } = vt;
                    for (i, value) in values.iter_mut().enumerate() {
                        *value *= roots[i / n];
                    }
                    (Square { n, values }, is_valid)
                } else {
                    let mut u = u;
                    u.scale_columns(&roots);
                    (u, is_valid)
                }
            }
            Method::Eigh => {
                let Ok(s) = syevd(n, &mut columns, Uplo::Lower, true) else {
                    return error("Eigenvalues did not converge");
                };
                let is_valid = check(valid, |tolerance| Ok(!s.iter().any(|&s| s < -tolerance)))?;
                let mut u = Square::from_columns(n, &columns);
                // They can be slightly negative.
                u.scale_columns(&s.iter().map(|s| s.abs().sqrt()).collect::<Vec<f64>>());
                (u, is_valid)
            }
            Method::Cholesky => {
                let view = Mat::from_slice(&mut columns, n, n, n.max(1));
                // SAFETY: the view covers the vector, which nothing else uses in the meantime.
                if unsafe { potrf(Uplo::Lower, view) } != 0 {
                    return error("Matrix is not positive definite");
                }
                let mut l = Square::from_columns(n, &columns);
                for i in 0..n {
                    l.values[i * n + i + 1..(i + 1) * n].fill(0.0);
                }
                // An invalid matrix has no such decomposition.
                (l, None)
            }
        };
        if let Some(check) = is_valid {
            let message = "covariance is not symmetric positive-semidefinite.";
            match check {
                CheckValid::Raise => bail!(Value, "{message}"),
                _ => warn(Category::Runtime, message)?,
            }
        }
        let factor = factor.into_array()?;
        if self.legacy {
            let made = matmul(x, &factor)?;
            ufuncs::ADD.call_into([(&made).into(), self.mean.into()], &made)?;
            return Ok(made);
        }
        umath::add(self.mean, &matmul(x, factor.t())?)
    }
}

/// What to do about an invalid matrix, if it is one.
fn check(
    valid: impl FnOnce() -> Result<(CheckValid, f64)>,
    test: impl FnOnce(f64) -> Result<bool>,
) -> Result<Option<CheckValid>> {
    let (check, tolerance) = valid()?;
    Ok((check != CheckValid::Ignore && !test(tolerance)?).then_some(check))
}

/// `np.allclose(np.dot(vt.T * s, vt), cov, rtol=tolerance, atol=tolerance)`
fn is_product(s: &[f64], vt: &Square, cov: &NdArray, tolerance: f64) -> Result<bool> {
    let vt = NdArray::from_shape_vec((vt.n, vt.n), vt.values.clone())?;
    let mut scaled = Square { n: s.len(), values: elements(&vt.t()).collect() };
    scaled.scale_columns(s);
    let product = matmul(&scaled.into_array()?, &vt)?;
    let is_close = |(a, b): (f64, f64)| {
        // The same infinity is close, too.
        a == b || (b.is_finite() && (a - b).abs() <= tolerance + tolerance * b.abs())
    };
    Ok(elements::<f64>(&product).zip(elements(cov)).all(is_close))
}
