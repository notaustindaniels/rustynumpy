//! Distributions whose results are vectors. They become the last axis of an array.

use super::bit_generators::Bits;
use super::draw::{Param, Size, converted, incompatible_size, written};
use super::kernel::constraints::{Constraint, check_multinomial_pvals};
use super::kernel::distributions::{BinomialCache, random_multinomial};
use super::kernel::legacy::legacy_random_multinomial;
use super::kernel::{
    self, MvhgMethod, check_multivariate_hypergeometric, random_multivariate_hypergeometric_count,
    random_multivariate_hypergeometric_marginals,
};
use super::{Generator, Parameter};
use crate::args::options::options;
use crate::args::{Integer, Operand};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, Kind, calls, float64};
use rustynumpy_core as engine;
use rustynumpy_core::dims::Dims;

options! {
    /// Options of [`multivariate_hypergeometric`](super::Generator::multivariate_hypergeometric).
    /// The size can also be given directly.
    MultivariateHypergeometric from shape(size) {
        /// `size=`: the shape of the result without its last axis.
        size: some_shape;
        /// `method=`
        method: some(SampleMethod);
    }
}

/// `method=` of
/// [`multivariate_hypergeometric`](super::Generator::multivariate_hypergeometric).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum SampleMethod {
    /// `"marginals"`: draws a number for each color. The sum of all colors must be below 10⁹.
    #[default]
    Marginals,
    /// `"count"`: takes single items out of a list of all. This can be faster if there are few of
    /// them.
    Count,
}

/// The shape of an array of vectors of the length `n`.
pub(super) fn with_axis(size: Option<Dims>, n: usize) -> Dims {
    let mut shape = size.unwrap_or_default();
    shape.push(n as isize);
    shape
}

/// `dirichlet`. The kernel `f` gets the parameters and the place for the results.
pub(super) fn dirichlet(
    alpha: &ArrayView<'_>,
    size: impl Size,
    f: impl FnOnce(&[f64], &mut [f64]) -> kernel::Result<()>,
) -> engine::Result<Array> {
    let alpha = converted::<f64>(alpha.view())?;
    match alpha.ndim() {
        1 => {}
        0 => return Err(engine::Error::type_("len() of unsized object")),
        _ => return Err(engine::Error::value("object too deep for desired array")),
    }
    let shape = with_axis(size.into_size(), alpha.size());
    let alpha = alpha.to_vec::<f64>()?;
    written(&shape, |out| Ok(f(&alpha, out)?))
}

/// Checks `pvals` of `multinomial`, which was converted from `given`.
fn check_pvals(given: &ArrayView<'_>, pvals: &[f64], d: usize) -> engine::Result<()> {
    let is_vector = given.ndim() == 1;
    let checked = check_multinomial_pvals(pvals, d, is_vector, false);
    if checked.is_err() && given.dtype().kind() == Kind::Float && given.dtype() != float64 {
        // The conversion may be to blame, and not the numbers.
        if given.sum(())?.less(1.0001).truth()? {
            check_multinomial_pvals(pvals, d, is_vector, true)?;
        }
    }
    Ok(checked?)
}

/// `RandomState.multinomial`
pub(super) fn legacy_multinomial(
    rng: &mut Bits,
    cache: &mut BinomialCache,
    n: impl Integer,
    given: &ArrayView<'_>,
    size: impl Size,
) -> engine::Result<Array> {
    let pvals = converted::<f64>(given.view())?;
    match pvals.ndim() {
        1 => {}
        0 => return Err(engine::Error::type_("pvals must be a 1-d sequence")),
        _ => return Err(engine::Error::value("object too deep for desired array")),
    }
    let (n, d, pvals) = (n.to_isize() as i64, pvals.size(), pvals.to_vec::<f64>()?);
    check_pvals(given, &pvals, d)?;
    Constraint::NonNegative.check("n", n as f64)?;
    written(&with_axis(size.into_size(), d), |out| {
        for counts in out.chunks_exact_mut(d.max(1)) {
            legacy_random_multinomial(rng, n, counts, &pvals, cache);
        }
        Ok(())
    })
}

/// `Generator.multinomial`
fn multinomial(
    rng: &mut Bits,
    cache: &mut BinomialCache,
    n: Operand<'_>,
    given: &ArrayView<'_>,
    size: Option<Dims>,
) -> engine::Result<Array> {
    let trials = Param::<i64>::new(n)?;
    let pvals = converted::<f64>(given.view())?;
    let shape = &pvals.raw().shape;
    let d = pvals.shape().last().copied().unwrap_or(0);
    if d == 0 {
        return Err(engine::Error::value(
            "pvals must have at least 1 dimension and the last dimension of pvals must be \
             greater than 0.",
        ));
    }
    let values = pvals.to_vec::<f64>()?;
    check_pvals(given, &values, d)?;
    if let (&Param::One(n), 1) = (&trials, given.ndim()) {
        Constraint::NonNegative.check("n", n as f64)?;
        return written(&with_axis(size, d), |out| {
            for counts in out.chunks_exact_mut(d) {
                random_multinomial(rng, n, counts, &values, cache);
            }
            Ok(())
        });
    }

    trials.check_all("n", Constraint::NonNegative)?;
    let rows = Array::of_vec((0..(values.len() / d) as i64).collect());
    let rows = rows.reshaped(&shape[..shape.len() - 1])?;
    let trials = trials.into_array();
    let outer = match size {
        None => calls::broadcast_shape(&[&trials, &rows])?,
        Some(size) => {
            let empty = Array::zeroed(&size, &DType::of::<i8>())?;
            let shape = calls::broadcast_shape(&[&trials, &rows, &empty])?;
            if shape != size {
                return Err(incompatible_size(&size, &shape));
            }
            shape
        }
    };
    let trials = calls::broadcast_to(&trials, &outer)?;
    let rows = calls::broadcast_to(&rows, &outer)?;
    let (trials, rows) = (trials.typed_view::<i64>()?, rows.typed_view::<i64>()?);
    written(&with_axis(Some(outer), d), |out| {
        for ((counts, &n), &row) in out.chunks_exact_mut(d).zip(&trials).zip(&rows) {
            let pvals = &values[row as usize * d..][..d];
            random_multinomial(rng, n, counts, pvals, cache);
        }
        Ok(())
    })
}

/// Whether there are integers that do not fit into an `i64`.
fn has_too_large(colors: &ArrayView<'_>) -> engine::Result<bool> {
    if colors.dtype() != DType::of::<u64>() {
        return Ok(false);
    }
    Ok(colors.to_vec::<u64>()?.iter().any(|&n| n > i64::MAX as u64))
}

/// `Generator.multivariate_hypergeometric`
fn multivariate_hypergeometric(
    rng: &mut Bits,
    colors: &ArrayView<'_>,
    nsample: i64,
    options: MultivariateHypergeometric,
) -> engine::Result<Array> {
    let method = match options.method.unwrap_or_default() {
        SampleMethod::Marginals => MvhgMethod::Marginals,
        SampleMethod::Count => MvhgMethod::Count,
    };
    if nsample < 0 {
        return Err(engine::Error::value("nsample must be nonnegative."));
    }
    let is_integer = colors.dtype().kind().is_integer() || colors.size() == 0;
    if colors.ndim() != 1 || !is_integer || has_too_large(colors)? {
        return Err(engine::Error::value(format!(
            "colors must be a one-dimensional sequence of nonnegative integers not exceeding \
             {}.",
            i64::MAX
        )));
    }
    let colors = colors
        .cast_to(DType::of::<i64>().engine())?
        .to_vec::<i64>()?;
    check_multivariate_hypergeometric(&colors, nsample, method)?;
    written(&with_axis(options.size, colors.len()), |out| {
        match method {
            _ if colors.is_empty() => {}
            MvhgMethod::Marginals => {
                random_multivariate_hypergeometric_marginals(rng, &colors, nsample, out);
            }
            MvhgMethod::Count => {
                random_multivariate_hypergeometric_count(rng, &colors, nsample, out)?;
            }
        }
        Ok(())
    })
}

impl Generator {
    /// `rng.dirichlet(alpha, size)`: the Dirichlet distribution: vectors of positive numbers that
    /// add up to 1, with an average proportional to `alpha`. It is the Beta distribution for more
    /// than two possible results.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // Two strings, cut into three pieces.
    /// let pieces = rng.dirichlet([10.0, 5.0, 3.0], 2)?;
    /// assert_eq!(pieces.round(3)?, [[0.523, 0.263, 0.215], [0.496, 0.337, 0.166]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If `alpha` has not one dimension, or a negative element.
    #[track_caller]
    pub fn dirichlet(&mut self, alpha: impl ArrayLike, size: impl Size) -> Result<Array> {
        Ok(dirichlet(&alpha.asarray(), size, |alpha, out| {
            kernel::random_dirichlet(&mut self.bits, alpha, out)
        })?)
    }

    /// `rng.multinomial(n, pvals, size)`: the multinomial distribution: how often each result comes
    /// up in `n` experiments, if `pvals` are the probabilities of the results.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// // Throw a die twenty times, and this twice.
    /// let counts = rng.multinomial(20, [1.0 / 6.0; 6], 2)?;
    /// assert_eq!(counts, [[3, 6, 1, 6, 1, 3], [3, 5, 3, 3, 1, 5]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// `n` can be an array, and `pvals` can have more dimensions than one. They are broadcast.
    ///
    /// # Errors
    /// If `n` is negative, a probability is not between 0 and 1, or the sum of all probabilities
    /// but the last one is above 1.
    #[track_caller]
    pub fn multinomial(
        &mut self,
        n: impl Parameter,
        pvals: impl ArrayLike,
        size: impl Size,
    ) -> Result<Array> {
        let Generator { bits, binomial } = self;
        let (n, size) = (n.operand(), size.into_size());
        Ok(multinomial(bits, binomial, n, &pvals.asarray(), size)?)
    }

    /// `rng.multivariate_hypergeometric(colors, nsample, size, method)`: how many balls of each
    /// color there are among `nsample`, taken from an urn with `colors[i]` balls of the color `i`.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut rng = np::random::default_rng(1)?;
    /// assert_eq!(rng.multivariate_hypergeometric([16, 8, 4], 6, ())?, [2, 2, 2]);
    /// assert_eq!(rng.multivariate_hypergeometric([16, 8, 4], 6, 1000)?.shape(), [1000, 3]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If a number is negative, there are less than `nsample` in all, or 10⁹ and more for the
    /// default method.
    #[track_caller]
    pub fn multivariate_hypergeometric(
        &mut self,
        colors: impl ArrayLike,
        nsample: impl Integer,
        options: impl Into<MultivariateHypergeometric>,
    ) -> Result<Array> {
        let (colors, nsample) = (colors.asarray(), nsample.to_isize() as i64);
        Ok(multivariate_hypergeometric(
            &mut self.bits,
            &colors,
            nsample,
            options.into(),
        )?)
    }
}
