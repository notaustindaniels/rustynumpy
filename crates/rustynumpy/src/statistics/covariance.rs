//! Covariances and correlation coefficients.

use super::{Average, average_with_weights};
use crate::args::{accept, options::options};
use crate::error::Result;
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayLike, ArrayView, DType, Kind, ufunc};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, ErrorKind};

options! {
    /// Options of [`np::cov`](crate::cov) and [`np::corrcoef`](crate::corrcoef). `y` can also be
    /// given directly.
    Cov from array(y) {
        /// `y=`: more variables and observations, in the same form as the first ones.
        y: array;
        /// `rowvar=`: whether each row is a variable, and the observations are in the columns.
        /// Otherwise it is the other way round.
        rowvar: value(bool) = true;
        /// `bias=`: whether to divide by the number of observations, and not by one less.
        bias: flag;
        /// `ddof=`: what to subtract from the number of observations, instead of 1.
        ddof: some_integer;
        /// `fweights=`: how often each observation was made.
        fweights: array;
        /// `aweights=`: how much each observation counts.
        aweights: array;
        /// `dtype=`: at least 64 bits by default.
        dtype: dtype;
    }
}

/// `np.cov(m, y, rowvar, bias, ddof, fweights, aweights, dtype)`: the covariance matrix. The rows of
/// `m` are the variables, and the columns are the observations.
///
/// ```
/// # use rustynumpy as np;
/// use np::Cov;
/// let (x, y) = (np::array([1, 2, 3]), np::array([2, 4, 9]));
/// assert_eq!(np::cov(&x, ())?, 1.0); // the variance
/// assert_eq!(np::cov(&x, &y)?, [[1.0, 3.5], [3.5, 13.0]]);
///
/// let table = np::stack([&x, &y], 1)?; // a column for each variable
/// assert_eq!(np::cov(&table, Cov::new().rowvar(false))?, np::cov(&x, &y)?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are more than two dimensions, or the numbers of observations and weights differ.
#[track_caller]
pub fn cov(m: impl ArrayLike, options: impl Into<Cov>) -> Result<Array> {
    Ok(covariances(m.asarray(), options.into())?)
}

/// A matrix with a row for each variable.
fn variables(
    m: &ArrayView<'_>,
    is_transposed: bool,
    options: &Cov,
    dtype: &DType,
) -> Result<Array> {
    let rows = crate::atleast_2d(m);
    match is_transposed && !options.rowvar {
        true => rows.t().astype(dtype),
        false => rows.astype(dtype),
    }
}

fn covariances(m: ArrayView<'_>, options: Cov) -> engine::Result<Array> {
    if m.ndim() > 2 {
        return Err(Error::value("m has more than 2 dimensions"));
    }
    if options.y.as_ref().is_some_and(|y| y.ndim() > 2) {
        return Err(Error::value("y has more than 2 dimensions"));
    }
    let dtype = match (options.dtype.get()?, &options.y) {
        (Some(dtype), _) => dtype.clone(),
        (None, Some(y)) => crate::result_type((&m, y, crate::float64))?,
        (None, None) => crate::result_type((&m, crate::float64))?,
    };
    let mut x = variables(&m, m.ndim() != 1, &options, &dtype)?;
    if x.shape()[0] == 0 {
        return Ok(crate::zeros((0, 0), ())?);
    }
    if let Some(y) = &options.y {
        let has_one_row = crate::atleast_2d(y).shape()[0] == 1;
        x = crate::concatenate([x, variables(y, !has_one_row, &options, &dtype)?], 0)?;
    }
    let ddof = options.ddof.unwrap_or(isize::from(!options.bias));
    let observations = x.shape()[1];

    let mut weights = None;
    if let Some(fweights) = &options.fweights {
        let fweights = fweights.astype(crate::float64)?;
        if crate::not_equal(&fweights, crate::round(&fweights, ())?)?.any_true()? {
            return Err(Error::type_("fweights must be integer"));
        }
        check_weights(&fweights, "fweights", observations)?;
        weights = Some(fweights);
    }
    if let Some(aweights) = &options.aweights {
        let aweights = aweights.astype(crate::float64)?;
        check_weights(&aweights, "aweights", observations)?;
        weights = Some(match weights {
            Some(weights) => weights * aweights,
            None => aweights,
        });
    }

    let average = Average {
        weights: weights.clone(),
        ..Average::new().axis(1)
    };
    let (means, sums) = average_with_weights(&x, average)?;
    let sum = sums.get(0)?;
    let mut freedom = match (&weights, &options.aweights) {
        (None, _) => crate::array(observations as i64 - ddof as i64),
        (Some(_), _) if ddof == 0 => sum.into_owned(),
        (Some(_), None) => crate::subtract(sum, ddof)?,
        (Some(weights), Some(aweights)) => {
            let squares = crate::multiply(weights, aweights.astype(crate::float64)?)?.sum(())?;
            crate::subtract(&sum, crate::divide(crate::multiply(ddof, squares)?, &sum)?)?
        }
    };
    if crate::less_equal(&freedom, 0)?.truth()? {
        warn(WarningKind::Runtime, "Degrees of freedom <= 0 for slice");
        freedom = crate::array(0.0);
    }
    ufunc::SUBTRACT.update(&mut x, means.reshape((-1, 1))?, ())?;
    let transposed = match &weights {
        Some(weights) => crate::multiply(&x, weights)?.t().into_owned(),
        None => x.t().into_owned(),
    };
    let mut covariances = crate::dot(&x, crate::conjugate(transposed)?)?;
    ufunc::MULTIPLY.update(&mut covariances, crate::divide(1, freedom)?, ())?;
    Ok(covariances.squeeze(())?.into_owned())
}

fn check_weights(weights: &Array, name: &str, observations: usize) -> engine::Result<()> {
    let fail = |message: String| Err(Error::new(ErrorKind::Runtime, message));
    if weights.ndim() > 1 {
        return fail(format!("cannot handle multidimensional {name}"));
    }
    if weights.shape() != [observations] {
        return fail(format!("incompatible numbers of samples and {name}"));
    }
    if crate::less(weights, 0)?.any_true()? {
        return Err(Error::value(format!("{name} cannot be negative")));
    }
    Ok(())
}

/// `np.corrcoef(x, y, rowvar, dtype)`: the correlation coefficients of Pearson. The rows of `x` are the
/// variables, and the columns are the observations.
///
/// ```
/// # use rustynumpy as np;
/// let (x, y) = ([1, 2, 3, 4], [1, 3, 2, 4]);
/// assert!(np::allclose(np::corrcoef(x, y)?, [[1.0, 0.8], [0.8, 1.0]], ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Options: `y`, `rowvar` and `dtype` of [`Cov`].
///
/// # Errors
/// If there are more than two dimensions, or the numbers of observations differ.
#[track_caller]
pub fn corrcoef(x: impl ArrayLike, options: impl Into<Cov>) -> Result<Array> {
    let options = options.into();
    let others = [
        ("bias", options.bias),
        ("ddof", options.ddof.is_some()),
        ("fweights", options.fweights.is_some()),
        ("aweights", options.aweights.is_some()),
    ];
    let given = others.into_iter().find(|(_, is_given)| *is_given);
    accept("corrcoef", given.map(|(name, _)| name))?;

    let mut c = covariances(x.asarray(), options)?;
    if c.ndim() == 0 {
        // NaN if the variance is 0 or not finite.
        return crate::divide(&c, &c);
    }
    let deviation = crate::sqrt(crate::diag(&c, ())?.real()?)?;
    ufunc::DIVIDE.update(&mut c, deviation.reshape((-1, 1))?, ())?;
    ufunc::DIVIDE.update(&mut c, &deviation, ())?;
    // Rounding errors must not make them larger than 1.
    if c.dtype().kind() == Kind::Complex {
        c.real_mut()?.update(.., |part| crate::clip(part, -1, 1))?;
        c.imag_mut()?.update(.., |part| crate::clip(part, -1, 1))?;
        return Ok(c);
    }
    crate::clip(c, -1, 1)
}
