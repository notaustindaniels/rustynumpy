//! Distributions (`random/src/distributions`, `random/src/legacy`).
//!
//! Every function draws from a [`BitSource`](crate::BitSource), consumes its output in
//! exactly the order NumPy's C code does and returns the same bits. The functions are
//! generic over `B: BitSource + ?Sized`: with a concrete generator the hot loops inline,
//! and `&mut dyn BitSource` works as well.
//!
//! * Names are those of the C functions without the `random_` prefix. `_fill` fills a
//!   slice, `_f32` is the single precision version, which has its own stream.
//! * [`legacy`] holds what `RandomState` uses where it differs from `Generator`.
//!   Distributions that `RandomState` shares with `Generator` are only here.
//! * Parameters are not validated, as in C: NumPy checks them once per call, before
//!   the loop. Nothing here is memory-unsafe for bad parameters, but results
//!   are then meaningless, and a few rejection loops may never end. Functions
//!   that can panic say so.
//! * Integer results that do not fit into an `i64` behave as on x86-64, where the
//!   conversion yields `i64::MIN`.

mod binomial;
mod bounded;
mod continuous;
mod discrete;
mod hypergeometric;
pub mod legacy;
mod special;
mod tables;
mod uniform;
mod ziggurat;

pub use binomial::{Binomial, binomial, multinomial};
pub use bounded::{BoundedBuffer, BoundedInt, bounded, bounded_fill, bounded_u64, interval};
pub use continuous::*;
pub use discrete::{geometric, logseries, negative_binomial, poisson, zipf};
pub use hypergeometric::{
    hypergeometric, multivariate_hypergeometric_count, multivariate_hypergeometric_marginals,
};
pub use special::{kahan_sum, log_factorial, loggam};
pub use uniform::{
    positive_i32, positive_i64, standard_uniform, standard_uniform_f32, standard_uniform_fill,
    standard_uniform_fill_f32, uniform,
};
pub use ziggurat::{
    standard_exponential, standard_exponential_f32, standard_exponential_fill,
    standard_exponential_fill_f32, standard_exponential_inv_fill,
    standard_exponential_inv_fill_f32, standard_normal, standard_normal_f32, standard_normal_fill,
    standard_normal_fill_f32,
};
