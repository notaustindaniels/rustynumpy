use rustynumpy_core::create::{IntoArray, asarray};
use rustynumpy_core::dtype::info::finfo;
use rustynumpy_core::linear::products::{dot, outer};
use rustynumpy_core::manip::{VanderOpts, vander_with};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{NdArray, NewAxis, Operand, Result, bail, s, ufuncs, umath};
use rustynumpy_linalg::basic::inv;
use rustynumpy_linalg::spectral::{LstsqOpts, lstsq_with};

/// Which covariance matrix [`polyfit_with`] returns: its argument `cov`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum PolyfitCov {
    /// `False`
    #[default]
    No,
    /// `True`: scaled by the sum of the squared residuals per degree of freedom, as if the
    /// weights were only relative.
    Scaled,
    /// `"unscaled"`: the weights are taken to be the inverse standard deviations.
    Unscaled,
}

impl From<bool> for PolyfitCov {
    fn from(v: bool) -> PolyfitCov {
        if v { PolyfitCov::Scaled } else { PolyfitCov::No }
    }
}

/// Every text but `"unscaled"` counts as a boolean.
impl From<&str> for PolyfitCov {
    fn from(v: &str) -> PolyfitCov {
        if v == "unscaled" { PolyfitCov::Unscaled } else { (!v.is_empty()).into() }
    }
}

/// Options of [`polyfit_with`].
#[derive(Clone, Debug, Default)]
pub struct PolyfitOpts {
    /// Singular values up to `rcond` times the largest one count as zero. By default this is the
    /// spacing of the numbers of `x` at 1 times their number.
    pub rcond: Option<Operand>,
    /// Return the results of the least squares fit, and do not warn if it is badly conditioned.
    pub full: bool,
    /// Weights of the points, by which the residuals are multiplied before they are squared.
    pub w: Option<NdArray>,
    /// Return the covariance matrix, unless `full` is set.
    pub cov: PolyfitCov,
    #[doc(hidden)]
    pub __more: (),
}

/// Results of [`polyfit_with`]. The options decide which there are.
#[derive(Clone, Debug)]
pub struct PolyfitResult {
    /// The coefficients, highest power first. If `y` is a matrix, a column for each of its columns.
    pub p: NdArray,
    /// With `full`: the sum of the squared residuals for each column of `y`, or an empty array if
    /// there are no more points than coefficients or the rank is too small.
    pub residuals: Option<NdArray>,
    /// With `full`: the rank of the scaled Vandermonde matrix.
    pub rank: Option<NdArray>,
    /// With `full`: the singular values of the scaled Vandermonde matrix.
    pub singular_values: Option<NdArray>,
    /// With `full`: the value of `rcond` that was used.
    pub rcond: Option<Operand>,
    /// With `cov`: the covariance matrix of the coefficients. If `y` is a matrix, the last axis
    /// stands for its columns.
    pub cov: Option<NdArray>,
}

/// The polynomial of degree `deg` that fits the points `(x[i], y[i])` best, in the sense of least
/// squares: `np.polyfit(x, y, deg)`.
///
/// Warns with [`Category::Rank`] if the points do not determine the coefficients well.
///
/// ```
/// use rustynumpy_lib::poly::polyfit;
/// let p = polyfit([0.0, 1.0, 2.0], [1.0, 3.0, 5.0], 1)?.to_vec::<f64>()?;
/// assert!((p[0] - 2.0).abs() < 1e-14 && (p[1] - 1.0).abs() < 1e-14);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyfit(x: impl IntoArray, y: impl IntoArray, deg: isize) -> Result<NdArray> {
    Ok(polyfit_with(x, y, deg, &PolyfitOpts::default())?.p)
}

/// `np.polyfit(x, y, deg, rcond, full, w, cov)`
///
/// ```
/// use rustynumpy_lib::poly::{PolyfitCov, PolyfitOpts, polyfit_with};
/// let opts = PolyfitOpts { cov: PolyfitCov::Scaled, ..Default::default() };
/// let fit = polyfit_with([0.0, 1.0, 2.0, 3.0], [0.0, 1.1, 1.9, 3.0], 1, &opts)?;
/// assert_eq!(fit.cov.unwrap().shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn polyfit_with(
    x: impl IntoArray,
    y: impl IntoArray,
    deg: isize,
    opts: &PolyfitOpts,
) -> Result<PolyfitResult> {
    let order = deg.saturating_add(1);
    let x = umath::add(asarray(x)?, 0.0)?;
    let y = umath::add(asarray(y)?, 0.0)?;
    if deg < 0 {
        bail!(Value, "expected deg >= 0");
    }
    if x.ndim() != 1 {
        bail!(Type, "expected 1D vector for x");
    }
    if x.size() == 0 {
        bail!(Type, "expected non-empty vector for x");
    }
    if !(1..=2).contains(&y.ndim()) {
        bail!(Type, "expected 1D or 2D array for y");
    }
    if x.shape()[0] != y.shape()[0] {
        bail!(Type, "expected x and y to have same length");
    }
    let rcond = match &opts.rcond {
        Some(v) => v.clone(),
        None => {
            let info = finfo(x.dtype())?;
            NdArray::from_elem(x.size() as f64 * info.eps).astype(&info.dtype)?.into()
        }
    };

    let lhs = vander_with(&x, &VanderOpts { n: Some(order), ..Default::default() })?;
    // `y` is a copy already.
    let rhs = &y;
    if let Some(w) = &opts.w {
        let w = umath::add(w, 0.0)?;
        if w.ndim() != 1 {
            bail!(Type, "expected a 1-d array for weights");
        }
        if w.shape()[0] != y.shape()[0] {
            bail!(Type, "expected w and y to have the same length");
        }
        let column = w.i(s![.., NewAxis])?;
        ufuncs::MULTIPLY.call_into([(&lhs).into(), (&column).into()], &lhs)?;
        let w = if rhs.ndim() == 2 { column } else { w };
        ufuncs::MULTIPLY.call_into([rhs.into(), w.into()], rhs)?;
    }

    // Columns of length 1 make the problem better conditioned.
    let scale = umath::sqrt(umath::multiply(&lhs, &lhs)?.sum(0)?)?;
    ufuncs::DIVIDE.call_into([(&lhs).into(), (&scale).into()], &lhs)?;
    let lstsq_opts = LstsqOpts { rcond: Some(rcond.clone()), ..Default::default() };
    let (c, residuals, rank, s) = lstsq_with(&lhs, rhs, &lstsq_opts)?;
    let p = umath::divide(c.t(), &scale)?.t();
    if !opts.full && rank.item::<i32>()? as isize != order {
        warn(Category::Rank, "Polyfit may be poorly conditioned")?;
    }

    let mut result = PolyfitResult {
        p,
        residuals: None,
        rank: None,
        singular_values: None,
        rcond: None,
        cov: None,
    };
    if opts.full {
        result.residuals = Some(residuals);
        result.rank = Some(rank);
        result.singular_values = Some(s);
        result.rcond = Some(rcond);
        return Ok(result);
    }
    if opts.cov == PolyfitCov::No {
        return Ok(result);
    }
    let base = inv(&dot(lhs.t(), &lhs)?)?;
    ufuncs::DIVIDE.call_into([(&base).into(), outer(&scale, &scale)?.into()], &base)?;
    let factor: Operand = if opts.cov == PolyfitCov::Unscaled {
        WeakScalar::Int(1.into()).into()
    } else {
        let freedom = x.size() as isize - order;
        if freedom <= 0 {
            bail!(
                Value,
                "the number of data points must exceed order to scale the covariance matrix"
            );
        }
        umath::divide(residuals, freedom)?.into()
    };
    let base = if y.ndim() == 1 { base } else { base.i(s![.., .., NewAxis])? };
    result.cov = Some(umath::multiply(base, factor)?);
    Ok(result)
}
