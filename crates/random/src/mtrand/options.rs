//! Optional arguments of the methods of `RandomState`.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::operand::Operand;

use crate::common::{CheckValid, Size};

/// Optional arguments of [`RandomState::randint_with`](super::RandomState::randint_with).
#[derive(Clone, Debug, Default)]
pub struct RandintOpts {
    /// The upper limit. Without one, `low` is the upper limit and 0 the lower one.
    pub high: Option<Operand>,
    /// The shape of the result.
    pub size: Size,
    /// A type of integers or `bool`; `int64` by default.
    pub dtype: Option<DType>,
    #[doc(hidden)]
    pub __more: (),
}

/// Optional arguments of
/// [`RandomState::random_integers_with`](super::RandomState::random_integers_with).
#[derive(Clone, Debug, Default)]
pub struct RandomIntegersOpts {
    /// The largest number. Without one, `low` is the largest number and 1 the smallest one.
    pub high: Option<Operand>,
    /// The shape of the result.
    pub size: Size,
    #[doc(hidden)]
    pub __more: (),
}

/// Optional arguments of [`RandomState::choice_with`](super::RandomState::choice_with).
#[derive(Clone, Debug)]
pub struct ChoiceOpts {
    /// The shape of the sample.
    pub size: Size,
    /// Can the same element be drawn more than once? True by default.
    pub replace: bool,
    /// The probability of each element. By default all are the same.
    pub p: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ChoiceOpts {
    fn default() -> ChoiceOpts {
        ChoiceOpts { size: Size::default(), replace: true, p: None, __more: () }
    }
}

/// Optional arguments of
/// [`RandomState::multivariate_normal_with`](super::RandomState::multivariate_normal_with).
#[derive(Clone, Debug)]
pub struct MultivariateNormalOpts {
    /// The shape of the result without its last axis.
    pub size: Size,
    /// What to do if the covariance matrix is not positive semidefinite.
    pub check_valid: CheckValid,
    /// By how much the product of the decomposed matrix can be wrong; `1e-8` by default.
    pub tol: f64,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MultivariateNormalOpts {
    fn default() -> MultivariateNormalOpts {
        let (size, check_valid) = Default::default();
        MultivariateNormalOpts { size, check_valid, tol: 1e-8, __more: () }
    }
}
