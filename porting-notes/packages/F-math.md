# F-math: scalar mathematics  (crates/math/src/{half,real,cmath,fpe}.rs)

Port `_core/src/npymath/*` and `_core/src/common/{half.hpp,half_private.hpp,float_status.hpp}`. Users: every ufunc loop, casts, scalars.

* fpe.rs: `pub struct FpFlags(u8)` (Copy, bit constants DIVIDE=1 OVERFLOW=2 UNDERFLOW=4 INVALID=8 as in npy_math.h, `EMPTY`, `contains`,
  `union`, `is_empty`, BitOr/BitOrAssign), `clear()`, `get() -> FpFlags`, `take()` (get then clear), `raise(FpFlags)`. Implement with inline asm on
  the SSE control/status register (x86_64) and FPSR (aarch64); the asm must act as a memory barrier so that the compiler cannot
  move the stores of a loop across it (say why in a comment). Under `cfg(miri)` and on other architectures use a thread-local software
  flag word. `with(f) -> (R, FpFlags)` helper. Only the sticky flags change, never rounding mode or masks.
* half.rs: exact port of the conversions: f16<->f32, f16<->f64 (a single, correct rounding: `half::f16::from_f64` rounds twice on machines with
  F16C, so never use it), raising OVERFLOW/UNDERFLOW/INVALID exactly when NumPy does; integers to f16 go through f32/f64 as NumPy's casts do (check
  arraytypes.c.src); spacing, nextafter, copysign, signbit, comparisons (`lt`, `le`, `eq` with NaN), divmod. Slice versions
  `f16_to_f32_slice`/`f32_to_f16_slice` using F16C when present (same results and flags as the scalar code). NaN payloads: match NumPy.
* real.rs: a trait `Real` (f16 where it makes sense via f32, f32, f64) or plain functions for both types covering everything in npy_math_internal.h.src and
  the elementwise helpers used by loops: nextafter, spacing, heaviside, deg2rad, rad2deg, logaddexp, logaddexp2, log2_1p,
  exp2_1m, floor_divide, remainder, fmod, divmod (Python semantics incl. signed zeros, inf, NaN and the flags they raise), frexp, ldexp, modf, rint
  (half to even), copysign, signbit, cbrt, exp2, expm1, log1p, sinh..atanh, hypot, atan2, pow, fmax/fmin (NaN aware) and maximum/minimum
  (NaN propagating), integer gcd/lcm, shifts with the out-of-range semantics of npy_lshift/npy_rshift, popcount.
  Elementary functions must be the platform's libm (glibc here), as in NumPy: use std's methods where they forward to libm (sin, exp, ln, powf,
  tanh, cbrt, exp_m1, ln_1p, hypot, atan2, ...) and `unsafe extern "C"` declarations for the ones std computes differently: std's asinh, acosh, atanh are its own
  formulas, exp2/log2/log10 must be checked too. f32 functions call the f32 libm versions. Use the `libm` crate only under cfg(miri).
* cmath.rs: npy_math_complex.c.src in pure Rust for c64 and c128 (cabs, carg, cexp, clog, clog2, clog10, clog1p, cexp2, cexpm1 as loops use them, cpow with its
  integer-power special cases, csqrt, csin, ccos, ctan, csinh, ccosh, ctanh, casin, cacos, catan, casinh, cacosh, catanh) and complex multiply/divide
  (Smith's algorithm as in loops.c.src), reciprocal, square, comparison (lexicographic with NaN rules), sign, maximum/minimum. Real NumPy here uses
  glibc's versions of the C99 functions, so agree within a few ULP per component, exactly on all special values (every combination of
  0, -0, 1, inf, -inf, nan in both parts), including the floating point flags NumPy's tests look at (test_umath.py: TestCpow, TestCabs, TestCarg,
  test_branch_cuts, check_complex_value ... and test_umath_complex.py).
Also `consts`/finfo data per type (eps, tiny, smallest subnormal, max, nmant, ...) as `const`s if not in std.
Tests: golden records from real NumPy ufuncs on scalars of f16/f32/f64/c64/c128, special values and 10^4-scale random bit patterns, results and
raised flags (`np.errstate(all='call')` or `np.seterrcall`, or warnings) where deterministic. Exhaustive tests over all 65536 f16 values for the
conversions, and all f32->f16 rounding boundaries.
