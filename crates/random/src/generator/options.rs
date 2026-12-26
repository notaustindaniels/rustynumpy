//! Optional arguments of the methods of `Generator`.

use std::convert::Infallible;
use std::str::FromStr;

use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::operand::Operand;

use crate::common::{CheckValid, MultivariateNormalMethod, Size};

macro_rules! float_options {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        #[derive(Clone, Debug, Default)]
        pub struct $name {
            /// The shape of the result.
            pub size: Size,
            /// `float64` (the default) or `float32`.
            pub dtype: Option<DType>,
            /// A contiguous array of this dtype for the result.
            pub out: Option<NdArray>,
            #[doc(hidden)]
            pub __more: (),
        }
    )*};
}
float_options! {
    /// Optional arguments of [`Generator::random_with`](super::Generator::random_with).
    RandomOpts;
    /// Optional arguments of
    /// [`Generator::standard_normal_with`](super::Generator::standard_normal_with).
    StandardNormalOpts;
    /// Optional arguments of
    /// [`Generator::standard_gamma_with`](super::Generator::standard_gamma_with).
    StandardGammaOpts;
}

/// How to draw from the standard exponential distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum StandardExponentialMethod {
    /// The ziggurat method (`"zig"`).
    #[default]
    Zig,
    /// The inverse of the cumulative distribution function (`"inv"`), which takes one uniform
    /// number for each variate.
    Inv,
}

/// NumPy takes every string but `"zig"` for `"inv"`.
impl FromStr for StandardExponentialMethod {
    type Err = Infallible;
    fn from_str(text: &str) -> std::result::Result<Self, Infallible> {
        Ok(if text == "zig" { Self::Zig } else { Self::Inv })
    }
}

/// Optional arguments of
/// [`Generator::standard_exponential_with`](super::Generator::standard_exponential_with).
#[derive(Clone, Debug, Default)]
pub struct StandardExponentialOpts {
    /// The shape of the result.
    pub size: Size,
    /// `float64` (the default) or `float32`.
    pub dtype: Option<DType>,
    /// The method, which decides which numbers are drawn.
    pub method: StandardExponentialMethod,
    /// A contiguous array of this dtype for the result.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Optional arguments of [`Generator::integers_with`](super::Generator::integers_with).
#[derive(Clone, Debug, Default)]
pub struct IntegersOpts {
    /// The upper limit. Without one, `low` is the upper limit and 0 the lower one.
    pub high: Option<Operand>,
    /// The shape of the result.
    pub size: Size,
    /// A type of integers or `bool`; `int64` by default.
    pub dtype: Option<DType>,
    /// Can the upper limit itself be drawn?
    pub endpoint: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Optional arguments of [`Generator::choice_with`](super::Generator::choice_with).
#[derive(Clone, Debug)]
pub struct ChoiceOpts {
    /// The shape of the sample.
    pub size: Size,
    /// Can the same element be drawn more than once? True by default.
    pub replace: bool,
    /// The probability of each element. By default all are the same.
    pub p: Option<NdArray>,
    /// The axis along which the elements of the population lie.
    pub axis: isize,
    /// Is the order of a sample without replacement random, too? True by default; it is faster
    /// without.
    pub shuffle: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ChoiceOpts {
    fn default() -> ChoiceOpts {
        ChoiceOpts {
            size: Size::default(),
            replace: true,
            p: None,
            axis: 0,
            shuffle: true,
            __more: (),
        }
    }
}

/// Optional arguments of [`Generator::permuted_with`](super::Generator::permuted_with).
#[derive(Clone, Debug, Default)]
pub struct PermutedOpts {
    /// Shuffle each line along this axis on its own. By default all elements change places with each
    /// other.
    pub axis: Option<isize>,
    /// An array with the shape of the argument for the result; it can be the argument itself.
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// How to draw from the multivariate hypergeometric distribution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum MultivariateHypergeometricMethod {
    /// Draw from a list of all items (`"count"`), which takes memory for each of them.
    Count,
    /// One univariate variate for each color (`"marginals"`), for up to 1e9 items.
    #[default]
    Marginals,
}

impl FromStr for MultivariateHypergeometricMethod {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self> {
        Ok(match text {
            "count" => Self::Count,
            "marginals" => Self::Marginals,
            _ => bail!(Value, "method must be \"count\" or \"marginals\"."),
        })
    }
}

/// Optional arguments of
/// [`Generator::multivariate_hypergeometric_with`](super::Generator::multivariate_hypergeometric_with).
#[derive(Clone, Debug, Default)]
pub struct MultivariateHypergeometricOpts {
    /// The shape of the result without its last axis.
    pub size: Size,
    /// The method, which decides which numbers are drawn.
    pub method: MultivariateHypergeometricMethod,
    #[doc(hidden)]
    pub __more: (),
}

/// Optional arguments of
/// [`Generator::multivariate_normal_with`](super::Generator::multivariate_normal_with).
#[derive(Clone, Debug)]
pub struct MultivariateNormalOpts {
    /// The shape of the result without its last axis.
    pub size: Size,
    /// What to do if the covariance matrix is not positive semidefinite.
    pub check_valid: CheckValid,
    /// By how much singular values or eigenvalues can be wrong; `1e-8` by default.
    pub tol: f64,
    /// How to decompose the covariance matrix.
    pub method: MultivariateNormalMethod,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MultivariateNormalOpts {
    fn default() -> MultivariateNormalOpts {
        MultivariateNormalOpts {
            size: Size::default(),
            check_valid: CheckValid::default(),
            tol: 1e-8,
            method: MultivariateNormalMethod::default(),
            __more: (),
        }
    }
}
