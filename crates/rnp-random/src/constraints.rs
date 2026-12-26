//! Parameter checks, with the messages of NumPy's exceptions.
//!
//! Ported from `check_constraint`, `check_array_constraint` and `kahan_sum` in
//! `numpy/random/_common.pyx` and from the checks at the head of the methods in
//! `_generator.pyx` and `mtrand.pyx`.
//!
//! The samplers in [`distributions`](crate::distributions) and
//! [`legacy`](crate::legacy) trust their arguments. The methods of
//! [`Generator`](crate::Generator) and [`RandomState`](crate::RandomState) check
//! scalars with [`Constraint::check`]; code that broadcasts arrays of parameters
//! can use [`Constraint::check_all`], because NumPy words some messages
//! differently for arrays.

use std::ffi::c_long;

use crate::error::{RandomError, Result};

/// The largest `lam` that `poisson` accepts:
/// `i64::MAX - 10 * sqrt(i64::MAX)`, so that a draw of ten standard deviations
/// above the mean still fits an `i64`.
pub const POISSON_LAM_MAX: f64 = 9.223372006484771e18;

/// The same limit for `RandomState`, whose integers have the C type `long`.
pub const LEGACY_POISSON_LAM_MAX: f64 = if size_of::<c_long>() == 8 {
    POISSON_LAM_MAX
} else {
    2147020237.4999895
};

/// A requirement on one parameter of a distribution (`constraint_type`).
///
/// Unless noted otherwise, a requirement excludes NaN.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Constraint {
    /// Any value.
    None,
    /// `x >= 0` or NaN. Excludes `-0.0`.
    NonNegative,
    /// `x > 0` or NaN.
    Positive,
    /// `x > 0`.
    PositiveNotNan,
    /// `0 <= x <= 1`.
    Bounded01,
    /// `0 < x <= 1`.
    BoundedGt01,
    /// `0 <= x < 1`.
    BoundedLt01,
    /// `x > 1`.
    Gt1,
    /// `x >= 1`.
    Gte1,
    /// `0 <= x <= POISSON_LAM_MAX`.
    Poisson,
    /// `0 <= x <= LEGACY_POISSON_LAM_MAX`.
    LegacyPoisson,
    /// `x >= 0` for an integer that must fit the C type `long`.
    LegacyNonNegativeInboundsLong,
}

/// What is wrong with a value, or with any element of an array.
#[derive(Default)]
struct Violations {
    nan: bool,
    low: bool,
    high: bool,
}

impl Constraint {
    #[inline]
    fn holds(self, x: f64) -> bool {
        match self {
            Constraint::None => true,
            Constraint::NonNegative => x.is_sign_positive() || x.is_nan(),
            Constraint::Positive => x > 0.0 || x.is_nan(),
            Constraint::PositiveNotNan => x > 0.0,
            Constraint::Bounded01 => (0.0..=1.0).contains(&x),
            Constraint::BoundedGt01 => x > 0.0 && x <= 1.0,
            Constraint::BoundedLt01 => (0.0..1.0).contains(&x),
            Constraint::Gt1 => x > 1.0,
            Constraint::Gte1 => x >= 1.0,
            Constraint::Poisson => (0.0..=POISSON_LAM_MAX).contains(&x),
            Constraint::LegacyPoisson => (0.0..=LEGACY_POISSON_LAM_MAX).contains(&x),
            Constraint::LegacyNonNegativeInboundsLong => (0.0..=c_long::MAX as f64).contains(&x),
        }
    }

    /// Checks a scalar parameter called `name`.
    ///
    /// NumPy checks integers as doubles too, so convert them with `as f64`.
    pub fn check(self, name: &str, value: f64) -> Result<()> {
        self.run(name, std::iter::once(value), false)
    }

    /// Checks all elements of an array parameter called `name`.
    ///
    /// Convert `f32` and integers with `as f64`; the outcome does not depend on
    /// the rounding.
    pub fn check_all(self, name: &str, values: impl IntoIterator<Item = f64>) -> Result<()> {
        self.run(name, values, true)
    }

    fn run(self, name: &str, values: impl IntoIterator<Item = f64>, array: bool) -> Result<()> {
        let mut bad = Violations::default();
        for x in values {
            if !self.holds(x) {
                bad.nan |= x.is_nan();
                bad.low |= x <= 1.0;
                bad.high |= x > 1.0;
            }
        }
        if bad.nan || bad.low || bad.high {
            return Err(RandomError::value(self.message(name, &bad, array)));
        }
        Ok(())
    }

    fn message(self, name: &str, bad: &Violations, array: bool) -> String {
        let nan = if array { "contains NaNs" } else { "is NaN" };
        match self {
            Constraint::None => unreachable!("holds for every value"),
            Constraint::NonNegative => format!("{name} < 0"),
            Constraint::PositiveNotNan if bad.nan => format!("{name} must not be NaN"),
            Constraint::Positive | Constraint::PositiveNotNan => format!("{name} <= 0"),
            Constraint::Bounded01 => format!("{name} < 0, {name} > 1 or {name} {nan}"),
            Constraint::BoundedGt01 => {
                format!("{name} <= 0, {name} > 1 or {name} contains NaNs")
            }
            Constraint::BoundedLt01 => format!("{name} < 0, {name} >= 1 or {name} {nan}"),
            Constraint::Gt1 => format!("{name} <= 1 or {name} {nan}"),
            Constraint::Gte1 => format!("{name} < 1 or {name} {nan}"),
            // For arrays NumPy looks for large values first, and with a
            // comparison that NaN fails as well.
            Constraint::Poisson | Constraint::LegacyPoisson if bad.high || (array && bad.nan) => {
                format!("{name} value too large")
            }
            Constraint::Poisson | Constraint::LegacyPoisson => {
                format!("{name} < 0 or {name} {nan}")
            }
            Constraint::LegacyNonNegativeInboundsLong if !bad.low => format!(
                "{name} is out of bounds for long, consider using the new generator API for 64bit \
                 integers."
            ),
            Constraint::LegacyNonNegativeInboundsLong => format!("{name} < 0"),
        }
    }
}

/// The sum of `values` with Kahan's compensation, which NumPy uses for
/// probabilities. Zero for an empty slice.
pub fn kahan_sum(values: &[f64]) -> f64 {
    let Some((&first, rest)) = values.split_first() else {
        return 0.0;
    };
    let mut sum = first;
    let mut c = 0.0;
    for &value in rest {
        let y = value - c;
        let t = sum + y;
        c = (t - sum) - y;
        sum = t;
    }
    sum
}

/// Checks the bounds of `Generator.uniform` and returns `high - low`.
pub fn check_uniform(low: f64, high: f64) -> Result<f64> {
    let range = high - low;
    if !range.is_finite() {
        return Err(RandomError::overflow(
            "high - low range exceeds valid bounds",
        ));
    }
    Constraint::NonNegative.check("high - low", range)?;
    Ok(range)
}

/// Checks the bounds of `RandomState.uniform` and returns `high - low`, which
/// may be negative.
pub fn check_legacy_uniform(low: f64, high: f64) -> Result<f64> {
    let range = high - low;
    check_uniform_ranges([range])?;
    Ok(range)
}

/// Checks the values of `high - low` for array arguments of `uniform`.
///
/// `Generator` goes on to check [`Constraint::NonNegative`] for the name
/// `"high - low"`, `RandomState` does not.
pub fn check_uniform_ranges(ranges: impl IntoIterator<Item = f64>) -> Result<()> {
    if ranges.into_iter().any(|range| !range.is_finite()) {
        return Err(RandomError::overflow("Range exceeds valid bounds"));
    }
    Ok(())
}

/// Checks `(left, mode, right)` of the triangular distribution: one triple for
/// scalars or all triples of broadcast arrays.
pub fn check_triangular(params: impl IntoIterator<Item = (f64, f64, f64)>) -> Result<()> {
    let (mut mode_low, mut mode_high, mut empty) = (false, false, false);
    for (left, mode, right) in params {
        mode_low |= left > mode;
        mode_high |= mode > right;
        empty |= left == right;
    }
    if mode_low {
        Err(RandomError::value("left > mode"))
    } else if mode_high {
        Err(RandomError::value("mode > right"))
    } else if empty {
        Err(RandomError::value("left == right"))
    } else {
        Ok(())
    }
}

/// Checks the parameters of `Generator.negative_binomial`.
pub fn check_negative_binomial(n: f64, p: f64) -> Result<()> {
    Constraint::PositiveNotNan.check("n", n)?;
    Constraint::BoundedGt01.check("p", p)?;
    check_negative_binomial_lam([(n, p)])
}

/// Checks for pairs `(n, p)` that `Generator.negative_binomial` does not need a
/// Poisson variate with a `lam` that is too large.
///
/// For arrays, check `n` with [`Constraint::PositiveNotNan`] and `p` with
/// [`Constraint::BoundedGt01`] first.
pub fn check_negative_binomial_lam(params: impl IntoIterator<Item = (f64, f64)>) -> Result<()> {
    let too_large = |(n, p): (f64, f64)| (1.0 - p) / p * (n + 10.0 * n.sqrt()) > POISSON_LAM_MAX;
    if params.into_iter().any(too_large) {
        return Err(RandomError::value(
            "n too large or p too small, see Generator.negative_binomial Notes",
        ));
    }
    Ok(())
}

/// Checks `(ngood, nbad, nsample)` of `Generator.hypergeometric`: one triple for
/// scalars or all triples of broadcast arrays.
pub fn check_hypergeometric(params: impl IntoIterator<Item = (i64, i64, i64)>) -> Result<()> {
    const MAX: i64 = 1000000000;
    let (mut too_many, mut too_few) = (false, false);
    let mut negative = [false; 3];
    for (good, bad, sample) in params {
        too_many |= good >= MAX || bad >= MAX;
        too_few |= good.wrapping_add(bad) < sample;
        for (flag, x) in negative.iter_mut().zip([good, bad, sample]) {
            *flag |= x < 0;
        }
    }
    if too_many {
        return Err(RandomError::value(format!(
            "both ngood and nbad must be less than {MAX}"
        )));
    }
    if too_few {
        return Err(RandomError::value("ngood + nbad < nsample"));
    }
    match negative {
        [true, ..] => Err(RandomError::value("ngood < 0")),
        [_, true, _] => Err(RandomError::value("nbad < 0")),
        [.., true] => Err(RandomError::value("nsample < 0")),
        _ => Ok(()),
    }
}

/// Checks the parameters of `RandomState.hypergeometric`.
///
/// For arrays, check [`check_legacy_hypergeometric_total`] first, then `ngood`
/// with [`Constraint::LegacyNonNegativeInboundsLong`], `nbad` with
/// [`Constraint::NonNegative`] and `nsample` with [`Constraint::Gte1`].
pub fn check_legacy_hypergeometric(ngood: i64, nbad: i64, nsample: i64) -> Result<()> {
    check_legacy_hypergeometric_total([(ngood, nbad, nsample)])?;
    Constraint::LegacyNonNegativeInboundsLong.check("ngood", ngood as f64)?;
    Constraint::NonNegative.check("nbad", nbad as f64)?;
    Constraint::Gte1.check("nsample", nsample as f64)
}

/// Checks that `nsample` does not exceed `ngood + nbad` in triples
/// `(ngood, nbad, nsample)`.
///
/// Fails as well if the sum does not fit an `i64`. NumPy lets it wrap around to
/// a negative number, with the same effect.
pub fn check_legacy_hypergeometric_total(
    params: impl IntoIterator<Item = (i64, i64, i64)>,
) -> Result<()> {
    if params
        .into_iter()
        .any(|(good, bad, sample)| good.wrapping_add(bad) < sample)
    {
        return Err(RandomError::value("ngood + nbad < nsample"));
    }
    Ok(())
}

/// The sum of all probabilities but the last of `multinomial` may exceed one by
/// this much.
const PVALS_TOLERANCE: f64 = 1e-12;

/// Checks the `pvals` of `multinomial`: `pvals` holds rows of `d` probabilities.
///
/// `one_dimensional` tells whether `pvals` is a plain vector. Set
/// `lost_precision` if the caller converted the probabilities from another
/// floating point type and their sum in that type is less than 1.0001; NumPy
/// then blames the conversion.
pub fn check_multinomial_pvals(
    pvals: &[f64],
    d: usize,
    one_dimensional: bool,
    lost_precision: bool,
) -> Result<()> {
    Constraint::Bounded01.check_all("pvals", pvals.iter().copied())?;
    for row in pvals.chunks_exact(d.max(1)) {
        if kahan_sum(&row[..row.len() - 1]) > 1.0 + PVALS_TOLERANCE {
            let slice = if one_dimensional {
                "[:-1]"
            } else {
                "[...,:-1]"
            };
            return Err(RandomError::value(if lost_precision {
                format!(
                    "sum(pvals{slice}.astype(np.float64)) > 1.0. The pvals array is cast to \
                     64-bit floating point prior to checking the sum. Precision changes when \
                     casting may cause problems even if the sum of the original pvals is valid."
                )
            } else {
                format!("sum(pvals{slice}) > 1.0")
            }));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use Constraint::*;

    #[test]
    fn lam_max() {
        let max = i64::MAX as f64;
        assert_eq!(POISSON_LAM_MAX, max - max.sqrt() * 10.0);
        let max = c_long::MAX as f64;
        assert_eq!(LEGACY_POISSON_LAM_MAX, max - max.sqrt() * 10.0);
        let max = i32::MAX as f64;
        assert_eq!(2147020237.4999895, max - max.sqrt() * 10.0);
    }

    #[test]
    fn signed_zero_and_nan() {
        assert!(NonNegative.check("x", 0.0).is_ok());
        assert!(NonNegative.check("x", -0.0).is_err());
        assert!(NonNegative.check("x", f64::NAN).is_ok());
        assert!(NonNegative.check("x", -f64::NAN).is_ok());
        assert!(Positive.check("x", f64::NAN).is_ok());
        assert!(PositiveNotNan.check("x", f64::NAN).is_err());
        for c in [Bounded01, BoundedGt01, BoundedLt01, Gt1, Gte1, Poisson] {
            assert!(c.check("x", f64::NAN).is_err());
        }
    }

    #[test]
    fn empty_arrays_pass() {
        for c in [None, NonNegative, PositiveNotNan, Bounded01, Gt1, Poisson] {
            assert!(c.check_all("x", []).is_ok());
        }
    }

    #[test]
    fn kahan() {
        assert_eq!(kahan_sum(&[]), 0.0);
        assert_eq!(kahan_sum(&[0.1; 10]), 1.0);
        assert_ne!([0.1; 10].iter().sum::<f64>(), 1.0);
    }
}
