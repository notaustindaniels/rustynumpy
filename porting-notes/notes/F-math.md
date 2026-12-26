# F-math: notes of its authors

fpe:
  FpFlags (EMPTY DIVIDE=1 OVERFLOW=2 UNDERFLOW=4 INVALID=8 ALL; bits, from_bits_truncate, contains, intersects, union, difference, is_empty, |, |=)
  clear(); get() -> FpFlags; take() -> FpFlags; raise(FpFlags); with(|| ..) -> (R, FpFlags)
  guarded(x): f32/f64, keeps arithmetic on x inside the branch that contains the call. Trait Pin { pin, pin_after }.
  Conventions for loops:
  - call clear() before and take() after. Both are memory barriers: arithmetic between loads and stores of array memory stays between them. Values living only in registers need `with`.
  - ordered comparisons (<, >) may raise INVALID for NaN in optimised or vectorised code. Loops of maximum, minimum, fmax, fmin, complex absolute and comparisons without error reporting must end with clear(), as NumPy's do.
  - constant arithmetic sets no flag: use raise().
half (type f16 = ::half::f16; never use f16::from_f64):
  to_f32 to_f64 from_f32 from_f64 from_i64 from_u64 (cast smaller integers up first)
  isnan isinf isfinite iszero signbit copysign spacing nextafter divmod
  eq ne lt le gt ge; eq_nonan lt_nonan le_nonan
  f16_to_f32_slice(&[f16], &mut [f32]), f32_to_f16_slice(&[f32], &mut [f16]) (panic if lengths differ)
  unsafe f16_to_f32_raw(*const f16, *mut f32, len), f32_to_f16_raw(*const f32, *mut f16, len): may be unaligned
real (generic: trait Real for f16, f32, f64; trait Float for f32, f64):
  Real: type Wide (f32 for f16), const INFO: FloatInfo<Self>, widen(self), narrow(Wide)
  Float: constants (PI, LN_2, LOG2_E, EPSILON, MAX, ...), from_f64, to_f64, c_* libm calls
  fn(T)->T: sin cos tan asin acos atan sinh cosh tanh asinh acosh atanh exp exp2 expm1 log log2 log10 log1p cbrt sqrt
    floor ceil trunc rint square reciprocal deg2rad rad2deg log2_1p exp2_1m spacing sign absolute negative
  fn(T,T)->T: add subtract multiply divide atan2 hypot pow fmod logaddexp logaddexp2 floor_divide remainder heaviside
    copysign nextafter maximum minimum fmax fmin
  fn(T)->bool: isnan isinf isfinite signbit
  divmod(x,y)->(q,r); frexp(x)->(T,i32); modf(x)->(fraction, integer); ldexp(x,i32); ldexp_i64(x,i64)
  Integer (i8..u64): gcd lcm lshift rshift (NumPy's out-of-range rules) popcount -> u8
  FloatInfo<T> { bits nmant nexp iexp minexp maxexp machep negep precision resolution eps epsneg smallest_normal
    smallest_subnormal max min }; constants F16, F32, F64
  Names are C names: ufunc arctan2 = atan2, power = pow, arcsin = asin.
  maximum/minimum/fmax/fmin of +0 and -0 return the second argument for f32/f64, the first for f16.
cmath (generic over F: Float, Complex<F>, i.e. c64 and c128):
  cabs carg -> F; cexp cexp2 cexpm1 clog clog2 clog10 clog1p csqrt csin ccos ctan csinh ccosh ctanh
  casin cacos catan casinh cacosh catanh; cpow(a, b)
  add subtract multiply divide reciprocal square negative conjugate rint sign
  absolute(z) -> F: formula of the ufunc np.absolute (not hypot); its loop must clear the flags
  eq ne lt le gt ge (lexicographic; ordered ones raise INVALID for a NaN that decides)
  maximum minimum fmax fmin; isnan isinf isfinite is_true
Raised flags of scalar functions are those of NumPy's loops for the same element, except as listed above.

Known gaps (missing):
- Inverse complex functions (casin cacos catan casinh cacosh catanh) use msun's algorithm, NumPy's own fallback, not glibc's: up to 4 ULP per component from NumPy on the golden data (900-1500 arguments per function). A larger sample was not measured. Special values and flags match.
- Complex divide does not reproduce a spurious OVERFLOW of the x86-64 wheel: GCC vectorises NumPy's loop and an unused lane can overflow for numerators near the type's maximum. Results are equal. The generator takes the flags of those elements from the algorithm evaluated step by step in NumPy and asserts that only OVERFLOW differs.
- cmath::absolute is the portable (non-FMA) formula. NumPy fuses the multiplication and addition when it dispatches to AVX2/FMA, so results on such CPUs can differ in the last bit. The golden data was made with X86_V3 and higher disabled.
- fmax/fmin of f32 with zeros of opposite sign: NumPy itself returns the second argument in its vector loop and the first in the scalar tail; the port always returns the second.
- maximum, minimum, fmax, fmin and complex absolute can raise INVALID or other flags per element, depending on the compiler. NumPy's loops clear the flags, so callers must too; the tests compare only their results.
- aarch64 code (FPSR access, guarded) has never been compiled or run: only the x86_64 target is installed.
- On another C library than the recorded one (glibc 2.39 with FMA) bit equality is not expected. The tests then allow 4 ULP (8 for the inverse complex functions), an absolute bound for functions with cancellation, and up to 5 differing blocks of 256 for f16. This was checked only with the libm crate.
- Under miri and on architectures other than x86_64 and aarch64 only raise() sets flags; errors of ordinary arithmetic are not seen there.
- Long double (npy_*l) variants are not provided.
- real::floor/ceil/trunc are slower than NumPy's SSE4.1 loops (1.9 against 0.2 ns per f64 for floor); loops that need the speed should use the instruction directly.

Changed later:
None in names or signatures. cmath::multiply (and square, cpow) now raises exactly NumPy's flags but is not auto-vectorised. Golden files math_complex_c8 and math_complex_c16 have additional records; the other golden files regenerate unchanged.

Known gaps (remaining):
- Licence question, not mentioned in the engineer's report: cexp, clog (including the x*x+y*y-1 summation), csqrt, ccosh, csinh, ctanh and the C99 multiplication in cpow do not port npy_math_complex.c.src but follow glibc's algorithms step by step (the module comment says 'this module follows glibc'). glibc is LGPL-2.1+, this project BSD-3-Clause, and LICENSES/THIRD-PARTY.md does not mention it. I recognised the structure from knowledge of glibc and had no glibc source to compare. Somebody has to decide whether this is acceptable; the alternative is NumPy's own msun code, which would lose bit equality.
- The six inverse complex functions use msun's algorithm, not glibc's: up to 6 ULP per component from NumPy in 2.5 million arguments per function and type (the report said 4, which holds for the golden data only). Around 20-50% of results differ in the last bits. Flags match except in 4 of about 42 million calls, all where the result is within 1 ULP of the smallest normal number.
- cmath::multiply is no longer vectorised by the compiler: c64 0.67 ns instead of 0.29 ns per element in a contiguous loop, c128 0.65 instead of 0.79 ns. A c64 multiply ufunc loop that needs NumPy's speed needs its own kernel with separate real and imaginary lanes and a scalar tail that uses this function.
- NumPy's own spurious OVERFLOW in complex divide for numerators near the maximum is not reproduced (about 0.03% of my fuzz data, values equal).
- fmax/fmin of zeros with opposite sign: NumPy's answer depends on array length, type and CPU features. The port always returns the second argument. With the golden setup (AVX2 and higher disabled) NumPy returns the first for f32 scalars, one-element arrays and loop tails, so np.fmax(np.float32(0), np.float32(-0.0)) differs in the sign of zero. With all CPU features on, f64 has the same length dependence.
- cmath::absolute uses the formula without FMA; NumPy on AVX2/FMA machines can differ in the last bit. All golden data and my fuzz were made with X86_V3 and higher disabled, so agreement with NumPy's AVX2/AVX512 loops for sin, exp, log etc. is not claimed.
- aarch64: the library now type-checks, and a program using all complex functions generated aarch64 code (the inline assembly was accepted); only linking failed for lack of a cross linker. Nothing was run there.
- Under Miri the flag, unaligned-memory, length-check and predicate tests passed. The run then stopped at the first golden-file test because file access is isolated, so the golden tests were not run under Miri. The FFI, inline asm and F16C code cannot be checked by Miri.
- real::floor/ceil/trunc take 1.4-1.9 ns per f64, slower than NumPy's SSE4.1 loops according to the engineer (NumPy's speed not measured by me). Long double variants are not provided, in line with docs/ARCHITECTURE.md section 11.
