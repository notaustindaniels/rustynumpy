# R-api: notes of its authors

use rustynumpy_random::{Generator, default_rng, SharedBitGenerator, BitGenerator, BitGeneratorState, SeedSequence, MT19937, PCG64, PCG64DXSM, Philox, SFC64};
use rustynumpy_random::generator::{*Opts, Size, StateValue, CheckValid, MultivariateNormalMethod, MultivariateHypergeometricMethod, StandardExponentialMethod};

Conventions: parameters are impl Into<Operand> (numbers or &NdArray), size is impl Into<Size> (None, n, (), tuples, arrays, slices, Vec).
Results are Result<NdArray>; size None with scalar parameters gives a 0-d array. All methods take &self and lock once per call.
0-d arrays as parameters count as NumPy scalars.

default_rng(seed) -> Result<Generator>    // seed: None, integers, arrays of integers, SeedSequence, a bit generator, Generator
Generator::new(impl Into<SharedBitGenerator>); .bit_generator() -> &SharedBitGenerator; .spawn(n) -> Result<Vec<Generator>>
Fills: random(size), standard_normal(size), standard_exponential(size), standard_gamma(shape, size)
  *_with(&RandomOpts | &StandardNormalOpts | &StandardExponentialOpts | (shape, &StandardGammaOpts)): size, dtype (f4/f8), out; method Zig/Inv for the exponential
Continuous (.., size): beta(a,b) exponential(scale) uniform(low,high) normal(loc,scale) gamma(shape,scale) f(dfnum,dfden)
  noncentral_f(dfnum,dfden,nonc) chisquare(df) noncentral_chisquare(df,nonc) standard_cauchy() standard_t(df) vonmises(mu,kappa)
  pareto(a) weibull(a) power(a) laplace gumbel logistic (loc,scale) lognormal(mean,sigma) rayleigh(scale) wald(mean,scale) triangular(left,mode,right)
Discrete (.., size): binomial(n,p) negative_binomial(n,p) poisson(lam) zipf(a) geometric(p) hypergeometric(ngood,nbad,nsample) logseries(p)
integers(low, high, size); integers_with(low, &IntegersOpts{high: Option<Operand>, size, dtype, endpoint})
bytes(length) -> Result<Vec<u8>>
choice(a, size); choice_with(a, &ChoiceOpts{size, replace, p, axis, shuffle})
shuffle(&NdArray, axis) in place; shuffle_slice(&mut [T]) same stream as a Python list
permutation(x, axis); permuted(&x, axis: impl Into<Axis>); permuted_with(&x, &PermutedOpts{axis: Option<isize>, out})
multinomial(n, pvals, size); dirichlet(alpha, size)
multivariate_hypergeometric(colors, nsample, size); _with(.., &MultivariateHypergeometricOpts{size, method: Marginals|Count})
multivariate_normal(&mean, &cov, size); _with(.., &MultivariateNormalOpts{size, check_valid: Warn|Raise|Ignore, tol, method: Svd|Eigh|Cholesky})

SharedBitGenerator (Clone shares it): lock() -> guard of Box<dyn BitGenerator> (do not call Generator methods of the same one meanwhile),
  name(), state(), set_state(&state), is_same(&other); From<each bit generator>, From<Box<dyn BitGenerator>>, TryFrom<&BitGeneratorState>
StateValue {Text, Integer(BigInt), Words32, Words64, Dict}: From<&BitGeneratorState>, TryFrom<&StateValue> for BitGeneratorState, .get(key)

For R-legacy and the Python layer: rustynumpy_random::common
trait Stream { type Bits; locked(body); draw(body); fill(kernel, &mut [T]) }     // SharedBitGenerator and Python's Draws implement it
trait Argument { is_number, to_array, to_f64, to_i64, as_array, integer, whole_numbers }   // f64, Operand, Python objects
trait SizeArg { dims, with_last(d), is_empty, matches(shape), text }                        // Dims (Size::arg()), Python objects
enum Drawn { Float, Single, Int, Scalar(NdArray), Array(NdArray) }.into_array()
draws(stream, [Param; N], size, out, |bits, [Number; N]| ..) = `cont`/`disc`; Param::{new, or, number, int, array}.integer(); enum Constraint
fill(stream, size, out, fills::Uniform|Normal|..); float_draws = `cont_f`; check_output; float_type; unsupported
Range{low, high, size, masked, closed}.draw(stream, &dtype)       // masked: true for RandomState.randint
uniform(stream, [low, high], size, generator: bool); triangular; hypergeometric(.., max, constraints, draw fn); negative_binomial
shuffle_array, shuffle_with(stream, n, |j, i| swap), permute_lines, check_probabilities(.., &ChoiceMessages), indices, different_indices, different_integers
multinomial, legacy_multinomial, dirichlet, legacy_dirichlet(.., gamma closure), multivariate_hypergeometric, sample_size
Normal{mean, cov, method, legacy}.check() / .transform(&x, || Ok((check_valid, tol)))
distributions::<name>(stream, params.., size): one function per Generator distribution

Known gaps (missing):
- integers with arrays of dtype object as limits does not work in Rust yet: comparing and casting objects comes with F-object. The code is there; its 59 golden cases are one ignored test.
- multivariate_normal is not bit-exact, as the package allows. For 1 to 40 dimensions the Python results agreed with real NumPy to a relative 1e-12 or better. The Rust test checks that the factor reproduces cov within 1e-12 and that the normal variates and the final state are those of standard_normal; there is no golden file for its values.
- Through Python, Generator.permutation of an n-d array has owndata False where NumPy has True. Plain indexing with an integer array does the same, so it belongs to the indexing package.
- Slower than NumPy for 1e6 values in Rust: poisson(3) by 10 %, binomial(10, 0.3) by 6 %, integers of type uint8 by 4 % (7.28 against 7.01 ns before the last change, 7.1 after it).
