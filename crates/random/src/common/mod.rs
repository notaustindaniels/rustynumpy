//! What `Generator`, `RandomState` and the Python extension have in common: checks of parameters,
//! broadcasting, filling arrays, integers from a range, shuffling and distributions of vectors
//! (`random/_common.pyx`, `random/_bounded_integers.pyx.in` and parts of `random/_generator.pyx`
//! and `random/mtrand.pyx`).
//!
//! The functions leave open where the bits come from and what the arguments are:
//!
//! * [`Stream`] is a bit generator behind a lock,
//! * [`Argument`] is a parameter: an [`Operand`](rustynumpy_core::Operand) in Rust, any object in
//!   Python,
//! * [`SizeArg`] is the argument `size`.
//!
//! Conversions happen in the order in which NumPy does them, so that the first problem NumPy
//! reports is the one that is reported here.

mod argument;
mod arith;
mod constraint;
pub mod distributions;
mod draws;
mod integers;
mod multivariate;
mod normal;
mod related;
mod shuffling;
mod walk;

pub use argument::{Argument, Size, SizeArg};
pub use arith::{any, any_true, space};
pub use constraint::{Constraint, POISSON_LAM_MAX};
pub use draws::{
    Drawn, FillKernel, Float, Number, Param, Stream, Target, Variate, check_output, draws, fill,
    fills, float_draws, float_type, unsupported,
};
pub use integers::{Range, truncate};
pub use multivariate::{
    dirichlet, legacy_dirichlet, legacy_multinomial, multinomial, multivariate_hypergeometric,
    sample_size,
};
pub use normal::{CheckValid, MultivariateNormalMethod, Normal};
pub use related::{hypergeometric, negative_binomial, triangular, uniform};
pub use shuffling::{
    ChoiceMessages, check_probabilities, different_indices, different_integers, indices,
    permute_lines, shuffle_array, shuffle_with,
};
pub use walk::{Walk, cast, elements};
