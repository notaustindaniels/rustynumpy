//! The methods that estimate quantiles: `_QuantileMethods` and what belongs to it in
//! `lib/_function_base_impl.py`.

use std::fmt;
use std::str::FromStr;

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::create::{ArrayOpts, array_with, full};
use rustynumpy_core::pytext::repr_str;
use rustynumpy_core::{DType, Error, NdArray, Operand, Result, bail, umath};

use super::scalars::{add, copy_where, multiply, subtract};

/// How to estimate a quantile that lies between two elements (`method=`). The first nine are
/// those of Hyndman and Fan, in their order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum QuantileMethod {
    /// `"inverted_cdf"`: the smallest element whose rank reaches the quantile. The only method
    /// that knows weights.
    InvertedCdf,
    /// `"averaged_inverted_cdf"`
    AveragedInvertedCdf,
    /// `"closest_observation"`
    ClosestObservation,
    /// `"interpolated_inverted_cdf"`
    InterpolatedInvertedCdf,
    /// `"hazen"`
    Hazen,
    /// `"weibull"`
    Weibull,
    /// `"linear"`: interpolate between the neighbours of position `q * (n - 1)`.
    #[default]
    Linear,
    /// `"median_unbiased"`
    MedianUnbiased,
    /// `"normal_unbiased"`
    NormalUnbiased,
    /// `"lower"`: the neighbour before that position.
    Lower,
    /// `"higher"`: the neighbour after it.
    Higher,
    /// `"midpoint"`: the mean of both neighbours.
    Midpoint,
    /// `"nearest"`: the closer neighbour.
    Nearest,
}

use QuantileMethod::*;

const ALL: [QuantileMethod; 13] = [
    InvertedCdf,
    AveragedInvertedCdf,
    ClosestObservation,
    InterpolatedInvertedCdf,
    Hazen,
    Weibull,
    Linear,
    MedianUnbiased,
    NormalUnbiased,
    Lower,
    Higher,
    Midpoint,
    Nearest,
];

impl QuantileMethod {
    /// NumPy's name of the method.
    pub fn as_str(self) -> &'static str {
        match self {
            InvertedCdf => "inverted_cdf",
            AveragedInvertedCdf => "averaged_inverted_cdf",
            ClosestObservation => "closest_observation",
            InterpolatedInvertedCdf => "interpolated_inverted_cdf",
            Hazen => "hazen",
            Weibull => "weibull",
            Linear => "linear",
            MedianUnbiased => "median_unbiased",
            NormalUnbiased => "normal_unbiased",
            Lower => "lower",
            Higher => "higher",
            Midpoint => "midpoint",
            Nearest => "nearest",
        }
    }

    /// Does the method always choose an element, so that there is nothing to interpolate?
    pub(super) fn is_discrete(self) -> bool {
        matches!(self, InvertedCdf | ClosestObservation | Lower | Higher | Nearest)
    }

    /// Where the quantiles `q` are in `n` sorted elements. Discrete methods give integers;
    /// others give positions between elements, which may lie before the first or after the last.
    pub(super) fn virtual_index(self, n: usize, q: &NdArray) -> Result<NdArray> {
        // What NumPy computes from a single quantile is a scalar after the first step.
        let inner = || umath::multiply(n as isize - 1, q);
        let position = || subtract(umath::multiply(n, q)?, 1);
        let by_parameters = |alpha: Operand, slope: Operand| {
            let shift = add(alpha, umath::multiply(q, slope)?)?;
            subtract(add(umath::multiply(n, q)?, shift)?, 1)?.to_array()
        };
        match self {
            InvertedCdf => boundary(&position()?.to_array()?, |fraction, _| fraction.eq(0)),
            AveragedInvertedCdf => position()?.to_array(),
            ClosestObservation => {
                boundary(&subtract(position()?, 0.5)?.to_array()?, |fraction, floor| {
                    umath::bitwise_and(fraction.eq(0)?, umath::remainder(floor, 2)?.eq(1)?)
                })
            }
            // `slope` is 1 - alpha - beta.
            InterpolatedInvertedCdf => by_parameters(0.into(), 0.into()),
            Hazen => by_parameters(0.5.into(), 0.0.into()),
            Weibull => by_parameters(0.into(), 1.into()),
            Linear => inner(),
            MedianUnbiased => {
                by_parameters((1.0 / 3.0).into(), (1.0 - 1.0 / 3.0 - 1.0 / 3.0).into())
            }
            NormalUnbiased => {
                by_parameters((3.0 / 8.0).into(), (1.0 - 3.0 / 8.0 - 3.0 / 8.0).into())
            }
            Lower => umath::floor(inner()?)?.astype(DType::INTP),
            Higher => umath::ceil(inner()?)?.astype(DType::INTP),
            Midpoint => {
                let sum = add(umath::floor(inner()?)?, umath::ceil(inner()?)?)?;
                multiply(0.5, sum)?.to_array()
            }
            Nearest => inner()?.round(0)?.astype(DType::INTP),
        }
    }

    /// Weight of the second of two neighbours, from the distance to the first one
    /// (`_get_gamma`). It has the dtype of `index`.
    pub(super) fn gamma(self, index: &NdArray, previous: &NdArray) -> Result<NdArray> {
        let gamma = umath::subtract(index, previous)?;
        let steps = |default: f64, special: f64, mask: NdArray| -> Result<NdArray> {
            let out = full(gamma.shape(), default)?;
            copy_where(&out, special, &mask, Casting::Unsafe)?;
            Ok(out)
        };
        let gamma = match self {
            AveragedInvertedCdf => steps(1.0, 0.5, gamma.eq(0)?)?,
            Midpoint => steps(0.5, 0.0, umath::remainder(index, 1)?.eq(0)?)?,
            _ => gamma,
        };
        gamma.astype_with(index.dtype(), &AstypeOpts { copy: false, ..Default::default() })
    }
}

/// The position after `index`, or the one before it where the condition on the fractional part
/// and the integral part of `index` holds.
fn boundary(
    index: &NdArray,
    choose_previous: impl FnOnce(&NdArray, &NdArray) -> Result<NdArray>,
) -> Result<NdArray> {
    let previous = umath::floor(index)?;
    let next = add(&previous, 1)?.to_array()?;
    let fraction = subtract(index, &previous)?.to_array()?;
    let out = array_with(&next, &ArrayOpts::default())?;
    let mask = choose_previous(&fraction, &previous)?;
    copy_where(&out, &previous, &mask, Casting::Unsafe)?;
    let out = out.astype(DType::INTP)?;
    copy_where(&out, 0, &out.lt(0)?, Casting::SameKind)?;
    Ok(out)
}

impl fmt::Display for QuantileMethod {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for QuantileMethod {
    type Err = Error;
    fn from_str(name: &str) -> Result<QuantileMethod> {
        if let Some(method) = ALL.into_iter().find(|m| m.as_str() == name) {
            return Ok(method);
        }
        let known: Vec<String> = ALL.iter().map(|m| format!("'{m}'")).collect();
        bail!(
            Value,
            "{} is not a valid method. Use one of: dict_keys([{}])",
            repr_str(&name.chars().map(u32::from).collect::<Vec<_>>()),
            known.join(", ")
        )
    }
}
