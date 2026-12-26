# V-exp: vector versions of the elementary functions, part 1  (crates/math/src/real/vector/, crates/core/src/loops/math.rs)

The loops of the elementary functions call the C library for one element after the other (`each`, `each_pair` in `crates/core/src/loops/math.rs`). That is NumPy's
baseline. On CPUs with AVX2 or AVX-512 NumPy uses vector code and is much faster (100,000 numbers, NumPy / port): exp f4 42 / 362 us, exp f8 121 / 513, exp2 f4 40 / 350,
exp2 f8 84 / 323, expm1 f4 35 / 1330, expm1 f8 107 / 912, log f4 35 / 443, log f8 128 / 769, log2 f4 33 / 337, log2 f8 85 / 786, log1p f4 51 / 1360, log1p f8 149 / 1480,
power f8 405 / 1660. Your job is to close this gap for the levels `V3` and `V4` of `cpu_level()`. Another engineer continues with the trigonometric and hyperbolic functions
on top of your framework (package V-trig), so it has to be small and easy to use.

NumPy's sources (for the behaviour, not for copying the assembly of SVML): `umath/loops_exponent_log.dispatch.c.src` (exp, log; V3 and V4), `umath/loops_umath_fp.dispatch.c.src`
(exp2, log2, log10, expm1, log1p, power through Intel's SVML; V4 only), `umath/loops_half.dispatch.c.src` (half precision).

## Design
* Write every function as a **scalar function without branches** (`#[inline(always)] fn exp(x: f64) -> f64`: `mul_add`, bit operations, selects) and let the compiler vectorise the
  loop for each CPU level, as all other loops do (`Kernel`, `unary`). Then strided, reversed, buffered and contiguous operands give **bit for bit the same results**, which matters more
  to users than the last 20 % of speed. No `std::arch` unless measurements show that it is needed; small tables are fine if the compiler makes gathers of them.
* `mul_add` is only fast with FMA: the levels `Base` and `V2` keep calling the C library, also on other architectures until somebody measures them. Results of `Base` do not change by a bit.
* **Floating point errors** must be the same as in NumPy: `np.log(0)` divide, `np.log(-1)` invalid, `np.exp(1000)` overflow, `np.exp(-1000)` underflow, nothing for infinities and quiet NaNs, and
  no false alarm from an intermediate step (conversion of a huge number to an integer, 2**k out of range, a dead lane of a select). Suggested: the loop works on blocks (64 to 256 elements),
  a cheap reduction finds out whether all inputs of the block are in the range that the fast path handles; if not, those elements, and only those, go through the C library. The decision is made per
  element, never per block, so that a result does not depend on the neighbours.
* **Accuracy**: at most 1 ulp for f8 and f4 (measure against `mpmath`-made or `libm`-double references over the whole range, all binades, 10^7 random and special points; f4 exhaustively: all 2^32 inputs run in
  minutes with the vector code against the f64 function of the C library). f4 may compute in f64 internally if that is fast enough. `power`: at most 1 ulp, with the exact cases exact (integer powers that are
  representable, x**0.5 of squares, x**0, 1**y, x**1), signs and special values of C99. If a function cannot reach 1 ulp at reasonable speed, write down what it reaches and why.
* Monotonic near the ends of the ranges, `exp(0) == 1`, `log(1) == 0`, exact powers of two for `exp2` of integers and `log2` of powers of two, `log10` exact for exact powers of ten.
* f2 (half precision): convert to f4, use the f4 kernel, convert back; one double rounding is what NumPy does as well (`test_validate_fp16_transcendentals` allows 1 ulp).
* Complex functions, long double (a type number of its own with the bits of f64) and `real::*` for Rust callers: leave them on the C library unless they profit for free.

## Tests
* `crates/math/tests/vector_math/`: accuracy as above in a form that takes seconds (a fixed random sample, all binades, the special values, the worst cases you found), all special values, errors by flags, equal results for
  every length 0..200, stride and alignment; the long exhaustive runs as `#[ignore]` tests with their results in the module documentation.
* The golden tests of the ufuncs were recorded with NumPy's baseline and compare bit for bit. They must stay exact at the levels `Base` and `V2` and in debug builds; for `V3` and `V4` allow 1 ulp (`power` likewise) for exactly these functions, in one place of the testkit.
* `RUSTYNUMPY_CPU=v3` and `v4` for everything with `--profile fastrel`. NumPy's own judge: `$S/bin/accept _core/tests/test_umath_accuracy.py _core/tests/test_umath.py` if the Python layer is merged by then.

## Speed
Target: at most 2x the time of NumPy with all its CPU features (single thread, 1000 and 100,000 elements, f4 and f8), and never slower than now, also for 1 to 10 elements. Measure with an example in `crates/math/examples/` and against
`$S/pyenv/bin/python -m timeit`; put the table into the module documentation.
