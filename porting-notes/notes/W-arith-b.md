# W-arith-b: notes of its authors

Ufuncs (rustynumpy_core::umath, statics in umath::ufuncs): bitwise_and, bitwise_or, bitwise_xor, bitwise_count, invert (alias bitwise_not), left_shift, right_shift, gcd, lcm, power (alias pow), float_power. Usual signatures, e.g. umath::power(&a, 3) -> Result<NdArray>.

impl NdArray:
  pub fn pow(&self, exponent: impl Into<Operand>) -> Result<NdArray>
      Python's `a ** e`. Plain numbers only: 2 -> square (any dtype but object); -1 -> reciprocal and 0.5 -> sqrt (float/complex arrays). Everything else -> power. The Python extension should use this for __pow__, not umath::power: last bits, dtypes (bool ** 2 is int8) and warning names differ.
  pub fn pow_assign(&self, exponent: impl Into<Operand>) -> Result<()>
      Python's `a **= e`, writes into the memory of the array.
  The short cuts need the kernels of square/reciprocal (W-arith-a) and sqrt (W-math).

New loop flags (crate::ufunc::LoopFlags, set with LoopDef::flags):
  LATE_ERRORS = 16: an Err of the loop does not stop the call; the remaining runs are done and the first error is returned after them. Set on the integer rows of power. Only for calls without buffering; buffered calls stop at the first error.
  EXACT_RUNS = 32: the result depends on the steps, so the call is divided and buffered as by NumPy's iterator even if nothing needs a cast. Set on ff->f and dd->d of power.

For F-reduce: honour both flags. NumPy goes on with the other lanes after a negative exponent in reduce/accumulate. A loop that returns Err has written the results in front of the failing element.
For F-object: object rows go into the same ufuncs; tests are ready in arith_ext_objects (remove the ignore of `objects`).
For W-datetime: `times` tests the error messages for timedelta64 operands.

Conventions of power: 0**0 = 1; integers wrap; the exponent short cuts apply only if steps[1] == 0 and dims[0] > 0.

Known gaps (missing):
- longdouble/clongdouble combined with another dtype or a plain number in power, float_power and ** gives float64/complex128 instead of longdouble (e.g. longdouble_array ** 3): the type search takes dd->d first because longdouble is f64 in this port. Deliberate consequence of the port's design; such cases are left out by the generator. Loops for longdouble with longdouble are right.
- Integer power with a negative exponent, buffered call (cast or unaligned operands) with out=: NumPy copies uninitialised buffer contents to out before raising; the port stops at the first error and leaves out unchanged. Deliberate.
- power of f32/f64 on CPUs where NumPy uses SVML (AVX-512, Linux): the port uses libm, so last bits can differ from a NumPy with SVML, and it is slower (see performance). The golden files are recorded with these CPU features disabled.
- reduce/accumulate/reduceat/at of these ufuncs are not tested through the public API, because F-reduce has not landed; only the loops were tested with the arguments of reductions.

Changed later:
None. The public API is as in the engineer's report (NdArray::pow, NdArray::pow_assign, LoopFlags::LATE_ERRORS, LoopFlags::EXACT_RUNS).

Known gaps (remaining):
- Speed: np.power of f32/f64 is 3 to 6 times slower than NumPy on CPUs with AVX-512, where NumPy uses SVML (1000 elements: f32 4.1 against 1.0 ns, f64 8.9 against 2.4 ns per element). The 1.2x target is missed there. Against NumPy with AVX-512 disabled the port is equal or faster. Last bits can also differ from a NumPy that uses SVML.
- The test `reductions` is only a placeholder: its body calls `unknown(..)`, because UFunc::reduce_with and the others are not in full yet. When F-reduce lands, replace it with /tmp/claude-0/s/451962231063/scratchpad/tmp/W-arith-b/reductions.rs (scratch file, not in the repository). I ran that code on a temporary merge with F-reduce commit d621c8e: 14,990 of 15,000 cases matched, and the other 10 were NumPy's SystemError described below. out= was not covered.
- F-reduce at d621c8e does not use LoopFlags::LATE_ERRORS: a power reduction with a negative exponent and out= stops at the first error, while NumPy, by its source, runs the remaining inner loops and fills more of out. Read from the code, not tested.
- ufunc.at of these ufuncs is untested (belongs to W-index).
- Integer power with a negative exponent, in a call that needs a buffer (cast, swapped, unaligned, or certain strided N-d operands), with out= or **=: the port leaves out unchanged. NumPy writes the results before the error and then uninitialised memory. Deliberate and documented.
- Integer power with a negative exponent where a conversion in the same call also raises a floating point error: NumPy gives FloatingPointError under errstate raise and SystemError under warn, the port always gives the ValueError. Documented, not reproduced; the generators skip these cases.
- bitwise_xor with a repeated bool operand whose byte is neither 0 nor 1: NumPy gets the last few elements wrong, and how many depends on the CPU's vector width. The port gives the logically right value. Documented.
- Outside this package: float values out of range cast to a byte-swapped uint32 differ from NumPy (undefined in C). It showed up in 2 random power calls and is already in F-ufunc's notes; my generator leaves >u4 out.
- longdouble or clongdouble combined with another dtype or a plain number in power, float_power and ** gives float64/complex128, a consequence of longdouble being f64 in this port. Not changed.
- Still ignored, waiting for other packages: `objects` (F-object), `times` (W-datetime), `square_and_reciprocal_by_operator` (W-arith-a).
