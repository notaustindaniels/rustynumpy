//! Limits of parameters (`check_constraint` and `check_array_constraint` in `random/_common.pyx`).

use rustynumpy_core::array::NdArray;
use rustynumpy_core::error::{Error, Result};

use super::walk::elements;

/// The largest `lam` for which a `Generator` draws from the Poisson distribution.
pub const POISSON_LAM_MAX: f64 = 9.223372006484771e18;

/// What a parameter has to fulfil.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Constraint {
    None,
    NonNegative,
    Positive,
    PositiveNotNan,
    Bounded01,
    BoundedGt01,
    BoundedLt01,
    Gt1,
    Gte1,
    /// Also for `RandomState`, whose limit is the same where a C `long` has 64 bits.
    Poisson,
    /// The parameters of `RandomState.hypergeometric`.
    NonNegativeLong,
}
use Constraint as C;

impl Constraint {
    /// `check_constraint`
    pub fn check(self, value: f64, name: &str) -> Result<()> {
        let message = match self {
            C::NonNegative if !value.is_nan() && value.is_sign_negative() => format!("{name} < 0"),
            C::PositiveNotNan if value.is_nan() => format!("{name} must not be NaN"),
            C::Positive | C::PositiveNotNan if value <= 0.0 => format!("{name} <= 0"),
            C::Bounded01 if !(0.0..=1.0).contains(&value) => {
                format!("{name} < 0, {name} > 1 or {name} is NaN")
            }
            C::BoundedGt01 if !(value > 0.0 && value <= 1.0) => {
                format!("{name} <= 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedLt01 if !(0.0..1.0).contains(&value) => {
                format!("{name} < 0, {name} >= 1 or {name} is NaN")
            }
            C::Gt1 if value.is_nan() || value <= 1.0 => format!("{name} <= 1 or {name} is NaN"),
            C::Gte1 if value.is_nan() || value < 1.0 => format!("{name} < 1 or {name} is NaN"),
            C::Poisson if value.is_nan() || value < 0.0 => format!("{name} < 0 or {name} is NaN"),
            C::Poisson if value > POISSON_LAM_MAX => format!("{name} value too large"),
            C::NonNegativeLong if value < 0.0 => format!("{name} < 0"),
            C::NonNegativeLong if value > i64::MAX as f64 => {
                format!(
                    "{name} is out of bounds for long, consider using \
                     the new generator API for 64bit integers."
                )
            }
            _ => return Ok(()),
        };
        Err(Error::value(message))
    }

    /// `check_array_constraint`, whose messages are not always the same.
    pub fn check_all<I: Iterator<Item = f64>>(
        self,
        values: impl Fn() -> I,
        name: &str,
    ) -> Result<()> {
        let any = |test: fn(f64) -> bool| values().any(test);
        let message = match self {
            C::NonNegative if any(|v| !v.is_nan() && v.is_sign_negative()) => format!("{name} < 0"),
            C::PositiveNotNan if any(f64::is_nan) => format!("{name} must not be NaN"),
            C::Positive | C::PositiveNotNan if any(|v| v <= 0.0) => format!("{name} <= 0"),
            C::Bounded01 if any(|v| !(0.0..=1.0).contains(&v)) => {
                format!("{name} < 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedGt01 if any(|v| v.is_nan() || v <= 0.0 || v > 1.0) => {
                format!("{name} <= 0, {name} > 1 or {name} contains NaNs")
            }
            C::BoundedLt01 if any(|v| !(0.0..1.0).contains(&v)) => {
                format!("{name} < 0, {name} >= 1 or {name} contains NaNs")
            }
            C::Gt1 if any(|v| v.is_nan() || v <= 1.0) => {
                format!("{name} <= 1 or {name} contains NaNs")
            }
            C::Gte1 if any(|v| v.is_nan() || v < 1.0) => {
                format!("{name} < 1 or {name} contains NaNs")
            }
            C::Poisson if any(|v| v.is_nan() || v > POISSON_LAM_MAX) => {
                format!("{name} value too large")
            }
            C::Poisson if any(|v| v < 0.0) => format!("{name} < 0 or {name} contains NaNs"),
            C::NonNegativeLong if any(|v| v < 0.0) => format!("{name} < 0"),
            _ => return Ok(()),
        };
        Err(Error::value(message))
    }

    /// The same for the elements of an array of `int64` or `float64`.
    pub(super) fn check_array(self, array: &NdArray, name: &str, integers: bool) -> Result<()> {
        match (self, integers) {
            (C::None, _) => Ok(()),
            (_, true) => self.check_all(|| elements::<i64>(array).map(|v| v as f64), name),
            (_, false) => self.check_all(|| elements::<f64>(array), name),
        }
    }
}
