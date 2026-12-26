# W-arith-b: powers, bits, gcd  (crates/core/src/loops/arith_ext.rs, a directory if needed)

Ufuncs: `names.py W-arith-b` (bitwise_and/or/xor, bitwise_count, invert, left_shift, right_shift, gcd, lcm, power, float_power); number and bool rows only (object rows: F-object).
Sources: `umath/loops.c.src`, `loops_autovec.dispatch.c.src`, `loops_umath_fp.dispatch.c.src` (power, arctan2), `npymath/npy_math_internal.h.src` (`npy_gcd`, `npy_lcm`, `npy_lshift`, `npy_rshift`, `npy_popcount`), `npymath/npy_math_complex.c.src` (`npy_cpow` with its small integer cases), `multiarray/number.c` (`array_power`: in 2.5.3 fast paths for scalar exponents
moved partly into the ufunc: find where `x**2`, `x**0.5`, `x**-1`, `x**1`, `x**0` are treated and keep the same results, dtypes and warnings), `ufunc_type_resolution.c` is F-resolve's.
* Integers: `power` with a negative exponent raises ValueError "Integers to negative integer powers are not allowed." (when exactly: per element, also for reductions), wrapping multiplication by squaring, 0**0 = 1; shifts by >= bits or negative counts give 0 / -1 as `npy_rshift` does; gcd/lcm of MIN, of 0; bitwise_count of negative numbers uses the absolute value.
* Floats: `pow` through `math` (libm) with NumPy's flags; float16 via float32; complex power special cases (exponent 0, zero base, integer exponents up to 100 by multiplication) bit-exact.
* Operators of `NdArray` for `<<`, `>>`, `&`, `|`, `^`, `!` exist in array/ops.rs: check them.
* Speed and golden coverage as in W-arith-a.md (read its last points; all strides, sizes, CPU levels).
Tests to mine: test_umath.py (TestPower, TestFloat_power, TestLogAddExp no, TestBitwiseUFuncs, TestInt, test_bitwise_count, TestRationalFunctions), test_ufunc.py.
