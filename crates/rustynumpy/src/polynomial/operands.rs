//! What polynomials can be combined with, and where they can be evaluated.

use crate::args::Operand;
use crate::error::Result;
use crate::{Array, ArrayLike};
use rustynumpy_core as engine;

/// What can be added to a polynomial of the type `P`, and so on: a polynomial of the same type, a
/// number, or a list of coefficients.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be combined with `{P}`",
    label = "neither a polynomial of the same type, nor a number, nor a list of coefficients"
)]
pub trait Operative<P> {
    /// The coefficients, after a check whether this fits to the polynomial.
    #[doc(hidden)]
    fn coefficients(&self, polynomial: &P) -> engine::Result<Operand<'_>>;
}

#[diagnostic::do_not_recommend]
impl<P, T: ArrayLike> Operative<P> for T {
    fn coefficients(&self, _: &P) -> engine::Result<Operand<'_>> {
        Ok(self.operand())
    }
}

/// A polynomial.
#[doc(hidden)]
pub trait Evaluate {
    /// The values at some points.
    fn values(&self, x: Operand<'_>) -> engine::Result<Array>;
}

/// Where a polynomial of the type `P` can be evaluated: everything that is [`ArrayLike`], or
/// another polynomial.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "a polynomial cannot be evaluated at `{Self}`",
    label = "neither an array, nor a number, nor a list of numbers, nor a polynomial"
)]
pub trait Argument<P> {
    /// An array, or a polynomial.
    type Values;

    #[doc(hidden)]
    fn evaluate(&self, polynomial: &P) -> Result<Self::Values>;
}

#[diagnostic::do_not_recommend]
impl<P: Evaluate, X: ArrayLike> Argument<P> for X {
    type Values = Array;

    #[track_caller]
    fn evaluate(&self, polynomial: &P) -> Result<Array> {
        Ok(polynomial.values(self.operand())?)
    }
}
