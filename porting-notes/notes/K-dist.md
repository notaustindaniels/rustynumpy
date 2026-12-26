# K-dist: notes of its authors

All in `rustynumpy_random::dist`; `B: BitSource + ?Sized`, first argument `bits: &mut B`. Names are the C names without `random_`.
Parameters are NOT validated (as in C): the caller must do NumPy's check_constraint first. Bad parameters are memory-safe but may give nonsense or an endless rejection loop.

Fills (out: &mut [f64] or &mut [f32]): standard_uniform_fill, standard_uniform_fill_f32, standard_normal_fill, standard_normal_fill_f32, standard_exponential_fill, standard_exponential_fill_f32, standard_exponential_inv_fill, standard_exponential_inv_fill_f32 (method="inv").
Single f64: standard_uniform, standard_normal, standard_exponential, standard_cauchy.
Single f32: standard_uniform_f32, standard_normal_f32, standard_exponential_f32, standard_gamma_f32(shape: f32), gamma_f32(shape, scale).
f64 with parameters: uniform(lower, RANGE) (range = high - low), normal(loc, scale), exponential(scale), standard_gamma(shape), gamma(shape, scale), beta(a, b), chisquare(df), f(dfnum, dfden), noncentral_chisquare(df, nonc), noncentral_f(dfnum, dfden, nonc), pareto(a), weibull(a), power(a), laplace(loc, scale), gumbel, logistic, lognormal(mean, sigma), rayleigh(mode), standard_t(df), wald(mean, scale), vonmises(mu, kappa), triangular(left, mode, right).
i64: poisson(lam), negative_binomial(n: f64, p), geometric(p), logseries(p), zipf(a), hypergeometric(good, bad, sample: i64) (panics if an argument is negative, good+bad overflows or sample > good+bad), positive_i64 (tomaxint, random_positive_int), positive_i32 -> i32.
binomial(bits, p: f64, n: i64, cache: &mut Binomial) -> i64: p comes before n, as in C. `Binomial::new()` is NumPy's binomial_t; keep one per Generator/RandomState and reuse it for any parameters.
multinomial(bits, n: i64, out: &mut [i64], pvals: &[f64], cache): one row, overwrites `out`; panics if the lengths differ.
multivariate_hypergeometric_count / _marginals(bits, colors: &[i64], nsample: i64, out: &mut [i64]) -> Result<()>: `out` holds whole rows of colors.len(), overwritten. sum(colors) is computed inside. Returns NumPy's ValueError/MemoryError texts for nsample < 0, negative colors, sum overflow, sum >= 1e9 (marginals), sum too large (count), nsample > sum. Panics if `out` is not whole rows.

Integers:
- trait BoundedInt (sealed): bool, i8..i64, u8..u64.
- bounded_fill::<T, B>(bits, low: T, high: T, masked: bool, out: &mut [T]): closed interval [low, high]. masked=false is Generator.integers, masked=true is RandomState.randint.
- bounded(bits, &mut BoundedBuffer, low, high, masked) -> T: element function of the broadcasting path. Use ONE BoundedBuffer::new() per output array.
- bounded_u64(bits, off, rng, masked) -> u64: random_bounded_uint64; use (0, i, false) for Generator's int shuffle/choice.
- interval(bits, max: u64) -> u64: random_interval, for RandomState shuffles and Generator's bytewise shuffle.

Helpers: loggam(x), log_factorial(k: i64) (panics if k < 0), kahan_sum(&[f64]).

`dist::legacy` (RandomState):
- SavedGauss(pub Option<f64>) is has_gauss/gauss. Part of RandomState's state; reset to default when seeding.
- With `saved: &mut SavedGauss` as 2nd argument: gauss (standard_normal), normal, lognormal, standard_gamma, gamma, chisquare, noncentral_chisquare, f, noncentral_f, wald, standard_t, standard_cauchy, beta, negative_binomial.
- Without it: standard_exponential, exponential, pareto, weibull, power, rayleigh, vonmises, zipf, geometric, logseries, hypergeometric, binomial(bits, p, n, cache), multinomial(bits, n, out, pvals, cache).
- Everything else RandomState needs is shared and only in `dist`: poisson, laplace, gumbel, logistic, triangular, uniform, standard_uniform_fill, interval, positive_i64, bounded* with masked=true.

Out-of-range double-to-int conversions give i64::MIN as on x86-64, so legacy geometric/zipf reproduce NumPy there.

Known gaps (missing):
- random_uint has no function of its own: it is `bits.next_u64()`. random_positive_int and random_positive_int64 are one function (positive_i64), because long is 64 bits here.
- Deliberate difference: when the doubles 0.0 and 0.5 come in a row, NumPy's hypergeometric (HRUA) reads outside its factorial table and segfaults (reproduced while generating the golden files). The port rejects that proposal and draws again.
- Deliberate difference: geometric with p >= 1/3 never returns in NumPy when the uniform is above every partial sum (probability about 2**-53 per draw). The port stops when the sum no longer grows.
- Deliberate difference: hypergeometric with good + bad near 2**63 overflows signed integers in C; the port computes those sums unsigned.
- Legacy hypergeometric is untested where a single draw needs more bits than recorded or NumPy itself runs for minutes: totals of 1e7 or more with sample > 2/3 of the total, and totals of 2**42 or more with sample > 10. The code path is the same as for smaller urns.
- Two BTPE details are not pinned by any test, only checked against the source by reading: the `nrq/2 - 1` boundary and the last Stirling coefficient (its effect is about 1e-15).
- Golden values assume glibc on a CPU with FMA. With FMA disabled through GLIBC_TUNABLES, 50 of 4164 continuous and 64 of 11720 legacy checks failed at the commit before the rejection-limit test (not rerun since), because glibc's exp/log/pow round differently there.
- Not in this package and not done: Generator/RandomState methods, check_constraint and the cont/disc broadcasting of _common.pyx, the array-level checks and messages of _bounded_integers.pyx.in, and dirichlet, choice, shuffle, permutation and multivariate_normal, which live in the .pyx classes.

Changed later:
`dist::legacy::SavedGauss` changed from the tuple struct `SavedGauss(pub Option<f64>)` to `SavedGauss { pub has_gauss: bool, pub gauss: f64 }`. `SavedGauss::default()` still means "nothing saved". No other public item changed.

Known gaps (remaining):
- Three deliberate differences from NumPy are commented in the code but not listed in section 11 of docs/ARCHITECTURE.md, which I left alone because it is a shared file. (1) HRUA rejects the 0/0 proposal that makes NumPy read out of bounds. (2) geometric with p >= 1/3 stops when the partial sum no longer grows, where NumPy loops forever. (3) Hypergeometric sums near 2**63 are computed unsigned.
- As in NumPy, some parameters never finish: NaN gamma shape, legacy zipf with a > 1024, legacy vonmises with huge kappa. hypergeometric panics (documented) if an argument is negative, good + bad overflows or sample > good + bad. The Generator/RandomState layer has to check arguments first, as the .pyx files do.
- SavedGauss.has_gauss is a bool; NumPy keeps a C int, so set_state with has_gauss=5 reads back as 5 there and would read back as 1 here.
- The last Stirling coefficient of BTPE (140) is pinned only by comparison with the source. Changing it to 141 altered none of 3.1 million bisected rejection limits, so it has no visible effect in practice.
- Golden values assume glibc on a CPU with FMA (engineer's note; I did not test other CPUs or libms).
- Speed, 20,000-element runs against real NumPy on a loaded machine, best of 300. In those runs binomial(1000, 0.4) took 37.8 against 30.0 ns, poisson(100) 31.8 against 26.4 ns and hypergeometric(50, 70, 30) 55.8 against 48 ns, so these are 15-25% slower. gamma(3) is faster (7.7 against 14.6 ns). In a noisier earlier run the fills were as fast or faster, e.g. standard_normal 1.8 against 12.2 ns. An inline floor gained only 1-5% and was not kept. The package text names no numeric target.
