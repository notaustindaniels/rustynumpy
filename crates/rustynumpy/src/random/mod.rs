//! Random numbers: `np.random`.
//!
//! ```
//! # use rustynumpy as np;
//! let mut rng = np::random::default_rng(42)?;
//! assert_eq!(rng.random(())?, 0.7739560485559633);
//! assert_eq!(rng.integers(1..=6, 5)?, [4, 3, 3, 6, 1]);
//! let heights = rng.normal(1.75, 0.1, (1000, 2))?;
//! assert_eq!(heights.mean(0)?.round(2)?, [1.74, 1.75]);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! The same seed and the same calls give the numbers that NumPy has.
//!
//! * [`default_rng`] makes a [`Generator`], whose methods are the distributions.
//! * Their last argument is the [`Size`]: `()` for a single number, which is an `f64` or `i64`, or
//!   the shape of an [`Array`](crate::Array).
//! * The parameters before it can be numbers or arrays, see [`Parameter`].
//! * [`Generator::spawn`] and [`SeedSequence`] make independent generators for several threads.
//! * [`BitGenerator`] lists the algorithms behind a generator, and what has their state.
//! * [`RandomState`] and the functions of this module, like [`rand`] and [`seed`], are for programs
//!   that need the numbers of old versions of NumPy.

mod bit_generators;
mod distributions;
mod draw;
mod generator;
mod integers;
mod multivariate;
mod multivariate_normal;
mod random_state;
mod sampling;
mod seeds;

use rustynumpy_core::random_kernels as kernel;

pub use bit_generators::{
    BitGenerator, BitGeneratorState, MT19937, PCG64, PCG64DXSM, Philox, SFC64,
};
pub use draw::{Draw, Drawn, ExponentialMethod, IntoDraw, Outcome, Parameter, Real, Size};
pub use generator::{Generator, default_rng};
pub use integers::IntegerRange;
pub use multivariate::{MultivariateHypergeometric, SampleMethod};
pub use multivariate_normal::{CheckValid, CovarianceMethod, MultivariateNormal};
pub use random_state::{
    LegacyState, RandomState, beta, binomial, bytes, chisquare, choice, dirichlet, exponential, f,
    gamma, geometric, get_bit_generator, get_state, gumbel, hypergeometric, laplace, logistic,
    lognormal, logseries, multinomial, multivariate_normal, negative_binomial,
    noncentral_chisquare, noncentral_f, normal, pareto, permutation, poisson, power, rand, randint,
    randn, random, random_integers, random_sample, ranf, rayleigh, sample, seed, set_bit_generator,
    set_state, shuffle, standard_cauchy, standard_exponential, standard_gamma, standard_normal,
    standard_t, triangular, uniform, vonmises, wald, weibull, zipf,
};
pub use sampling::{Choice, Shuffle};
pub use seeds::{LegacySeed, Seed, SeedSequence};
