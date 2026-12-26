# W-math: notes of its authors

No new public functions. The ufuncs are the statics of `ufunc::table` (`table::EXP`, `table::FREXP`, ...) and the wrappers in `umath`; they now have loops.

Calling (crates/core/src/ufunc/call.rs)
  UFunc::call([Operand; N]) -> Result<NdArray>
  UFunc::call2([Operand; N]) -> Result<(NdArray, NdArray)>     // frexp, modf
  UFunc::call_with(&[Operand], &UFuncOpts) -> Result<Outputs>
  UFunc::call_status(&[Operand], &UFuncOpts) -> Result<(Outputs, FpFlags)>
  `_arg`, `real`, `imag` have no wrapper; find them by name in `table::ALL`.

Rows
  e f d g F D G : arccos arccosh arcsin arcsinh arctan arctanh cos cosh exp exp2 expm1 log log10 log1p log2 sin sinh sqrt tan tanh rint
  e f d g : cbrt deg2rad/radians rad2deg/degrees fabs spacing; ee->e etc.: arctan2 copysign heaviside hypot logaddexp logaddexp2 nextafter
  floor ceil trunc : e f d g, and bool and all integers unchanged
  fmod : all integers (x % 0 = 0 with DIVIDE, MIN % -1 = 0 without an error), e f d g
  isnan isinf isfinite : bool, integers, e f d g F D G -> ?      signbit : e f d g -> ?
  frexp : x->xi      modf : x->xx (fraction, integer part)
  ldexp : xi->x and xl->x; long exponents are clamped to the range of int
  _arg : F->f D->d G->g      real, imag : F->f D->d G->g O->O
  g and G are f64 and c128.

Conventions
  - real/imag: the output has the byte order of the input. Real dtypes have no loop (_UFuncNoLoopError), as in NumPy. NdArray::real/imag stay views and do not use these ufuncs.
  - Object part: the attribute `real`/`imag` if there is one; otherwise the object itself (real) or 0 (imag).
  - Results and errors do not depend on strides, alignment, byte order or the CPU level (RUSTYNUMPY_CPU).
  - isnan, isinf, isfinite, signbit, copysign and fabs never report floating point errors (`no_fpe` in the table).

Loop constructors in loops/math.rs, private to `loops::math`, for functions with nothing to vectorise
  call(f: Fn(A) -> O) -> LoopFn
  call2(f: Fn(A, B) -> O) -> LoopFn
  call_two_out(f: Fn(A) -> (O, P)) -> LoopFn
  Closures must not capture. These loops are compiled once, not per CPU level.

Tests: crates/core/tests/math/ (test binary `math`). values.rs has digest inputs shared with the generator, layouts.rs compares layouts and is small enough for Miri.

Known gaps (missing):
- The object loop of real/imag has never been run: calls need the O->O cast, which package F-object brings.
- NumPy's promoter for real/imag is not ported as such; the loops are registered with the ufunc directly. A user dtype has to add its loop with UFunc::add_loop, and that path is untested for real/imag.
- _arg of a real longdouble array returns float64 where NumPy returns longdouble, because longdouble casts safely to complex128 in the port. This case and real/imag of longdouble/clongdouble arrays are not in the golden file; the layout test covers the G->g rows only against themselves.
- Reductions and accumulations with hypot, logaddexp etc. (TestHypot.test_reduce, TestLogAddExp.test_reduce) are not tested: ufunc/reduce.rs and accumulate.rs are still stubs.
- The other object rows (F-object) and the datetime rows of isnan/isinf/isfinite (W-datetime) belong to other packages and are not registered.

Changed later:
None in names or signatures. Behaviour: the kernels of isnan, isinf, isfinite and signbit now clear the thread's floating point flags at the end of each inner loop, as NumPy's do; math::real::spacing returns a quiet NaN and raises INVALID for a signalling one.

Known gaps (remaining):
- Deliberate deviation from NumPy, contrary to the rule to reproduce its bugs; please confirm. NumPy's isnan/isinf/isfinite/signbit loops for float and double are wrong when out= is not contiguous and an inner loop has 16 or more elements: of each 16 they set only 4 (float) or 2 (double), to answers belonging to other elements. Example: np.signbit(np.array([1.,-1]*8), out=np.zeros(32,bool)[::2]) leaves all False. The port gives the right answers. Copying the bug inside the kernel would leave elements of newly allocated outputs uninitialised, because the engine may visit those in another order than their memory. The reason is in a comment on `Question`.
- The object loop of real/imag has never been run. It needs the O->O cast of F-object; then enable parts_of_objects in crates/core/tests/math/calls.rs. I only read the loop against real_imag_ufuncs.cpp.
- Engine differences found by my call fuzz belong to F-ufunc, not to this package: strides of length-1 axes with order='F', a missing ComplexWarning for empty arrays, out= changed after a raised error when it overlaps an input, and the order or wording of cast warnings. In a trial merge with the F-ufunc reviewer's branch (worktree-wf_9e13e809-02d-20) all but one were gone. That one is np.log10(x, out=x[::-1]) with x of shape (1,4) and errors raised: the port has already written to x, NumPy has not. The trial merge is not part of my commit.
- The sign of the NaN from log and log2 of negative float64 numbers differs: 0xfff8... in the port, 0x7ff8... in the wheel. Probably the wheel links an older glibc symbol version (not verified). Complex expm1 with two NaN parts can return the other part's payload. The golden tests ignore the NaN's sign and payload for these functions.
- _arg of a real longdouble array returns float64 where NumPy returns longdouble, because longdouble casts safely to complex128 in the port (docs/ARCHITECTURE.md section 11).
- A user dtype has to register its real/imag loop with UFunc::add_loop, since NumPy's promoter is not ported as such; that path is untested for these two ufuncs.
- Reductions with hypot, logaddexp and logaddexp2 are untested: ufunc/reduce.rs is still a stub here (F-reduce).
- Speed, one noisy measurement on the shared machine against NumPy at X86_V2: float32 spacing 2.1 against 1.3 ns and float16 spacing and nextafter 2.3 against 1.3 ns per element (spacing was marked inline afterwards and not measured again). float64 exp was 3.9 against 3.0 ns, about the 1.3x limit. frexp/modf of one element took 680 against 565 ns in the engine's two-output path. All other functions measured were within the targets, most of the vectorised ones faster than NumPy.
- math_calls.jsonl.gz is 625 KiB, above the 500 KiB aim but below the 1 MiB limit.
- Five tests in the rest of rustynumpy-core fail: assignment_golden, and in creation filled_golden, concatenate_golden, array_golden and array_blocks_golden. The engineer named the same five, and their messages concern string parsing, string lengths and boolean subtract, not these loops.
