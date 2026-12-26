# V-trig: vector versions of the elementary functions, part 2  (crates/math/src/real/vector/, crates/core/src/loops/math.rs)

Read `V-exp.md` first: the same design, rules, tests and targets hold here, and its framework is what you build on. Do not change the framework without need; if you do, run its tests.

Functions, f4, f8 and f2 (through f4), for the levels `V3` and `V4`: `sin`, `cos`, `tan`, `arcsin`, `arccos`, `arctan`, `arctan2`, `sinh`, `cosh`, `tanh`, `arcsinh`, `arccosh`, `arctanh`, `cbrt`.
100,000 numbers, NumPy / port: sin f4 61 / 646 us, cos f4 79 / 798, tan f4 39 / 1280, tan f8 216 / 1230, arcsin f8 565 / 2190, arctan f4 50 / 1030, arctan f8 112 / 1250, arctan2 f8 385 / 2490,
sinh f4 35 / 2310, sinh f8 177 / 2110, tanh f4 28 / 1270, tanh f8 218 / 2000, cbrt f4 45 / 1570, cbrt f8 162 / 1750. sin and cos of f8 are as fast as in NumPy already (both call the C library); take a
vector version only if it is accurate to 1 ulp for |x| < 10^5 and at least twice as fast, and leave larger arguments to the C library.

NumPy's sources: `umath/loops_trigonometric.dispatch.cpp` (sin, cos of f4), `umath/loops_hyperbolic.dispatch.cpp.src` (tanh), `umath/loops_umath_fp.dispatch.c.src` (the rest, through Intel's SVML).
* Reduction of the argument: Cody and Waite with enough parts for the range you accept; larger arguments go to the C library per element. Exact zeros and signs: sin(-0.0) = -0.0, tan, arctan, arcsin, sinh, tanh, cbrt keep the sign of zero.
* `arctan2`: all special cases of C99 (signed zeros, infinities, both zero), quadrants without branches.
* `cbrt`: exact for cubes. `arcsin`/`arccos`: invalid outside [-1, 1]; `arctanh`: divide at ±1, invalid outside; `arccosh`: invalid below 1.
* `deg2rad`, `rad2deg`, `hypot`, `logaddexp`, `logaddexp2`: check with a profiler whether they profit from your or the first part's kernels; `logaddexp` needs log1p and exp.
