# W-compare: notes of its authors

rustynumpy_core::compare
  impl NdArray {
    fn rich_compare(&self, other: &Operand, op: CmpOp) -> Result<NdArray>
        // the operators ==, !=, <, ... of Python for all dtypes. ==/!= of dtypes without a common loop
        // give all False/True in the broadcast shape; void against non-void is a TypeError.
    fn try_rich_compare(&self, other: &Operand, op: CmpOp) -> Result<Option<NdArray>>
        // Ok(None) = ndarray.__eq__ returns NotImplemented (non-void == void). Use this in the Python extension.
    fn clip(&self, min: impl Into<Bound>, max: impl Into<Bound>) -> Result<NdArray>
    fn clip_with(&self, min: impl Into<Bound>, max: impl Into<Bound>, &ClipOpts) -> Result<NdArray>
  }
  impl CmpOp { fn ufunc(self) -> &'static UFunc }     // CmpOp is in rustynumpy_core::object
  enum Bound { Missing (default), None, Value(Operand) }   // From<T: Into<Operand>>
  struct ClipBounds { a_min, a_max, min, max: Bound }      // np.clip's argument rules are checked
  struct ClipOpts { out, where_: Option<NdArray>, casting: Casting (same_kind), order: Order (K),
                    dtype: Option<TypeArg>, signature: DTypeSignature }
  fn clip(a: impl IntoArray, a_min: impl Into<Bound>, a_max: impl Into<Bound>) -> Result<NdArray>
  fn clip_with(a: impl IntoArray, &ClipBounds, &ClipOpts) -> Result<NdArray>
  Python integer bounds at or beyond the end of an integer dtype count as no bound. With one bound clip calls
  minimum or maximum, with none `positive`.
NdArray::eq/ne/lt/le/gt/ge(other: impl Into<Operand>) use rich_compare.

Ufuncs (rustynumpy_core::ufuncs / ufunc::table): EQUAL, NOT_EQUAL, LESS, LESS_EQUAL, GREATER, GREATER_EQUAL,
  LOGICAL_AND, LOGICAL_OR, LOGICAL_XOR, LOGICAL_NOT, MAXIMUM, MINIMUM, FMAX, FMIN, CLIP (_core.umath.clip).
  Comparisons take WeakScalar::Int of any size on either side of integer dtypes; bool out.

Conventions of the kernels (loops::compare, crate-private; called through the ufunc tables)
  * A reduction call has args [acc, x, acc], steps [0, s, 0]; no identity for extrema: start acc with the first
    element. For logical_and/or/xor with input dtype T the reduction loop is chosen by the resolver; acc is bool.
  * logical_and/or return at once if acc is already decisive, so a driver may call them again cheaply, or stop.
  * All quiet loops clear the CPU's floating point flags at the end, also those of casts before them.

Kernel helpers, crate-private, in loops::kernel: Logical<T, OR>, interleaved() (fold in NumPy's order of eight runs),
  conjure::<F>() (value of a closure without captures). Real and float_extremum::<T, MAX, PROPAGATE_NAN>() are public.

Known gaps (missing):
- Rows for object, datetime64/timedelta64 and strings are not here; they belong to F-object, W-datetime and W-strings. rich_compare already routes to them and the late tests are written.
- clip without any effective bound calls the ufunc `positive`, which has no kernel yet (W-arith-a). Until then it fails with NotImplementedError.
- maximum/minimum/fmax/fmin of zeros of both signs: which zero is returned follows NumPy's portable (X86_V2) build on every CPU level. NumPy's own AVX2 and AVX-512 builds can return the other zero.
- f32 fmax/fmin: which zero wins in some multi-dimensional calls depends on how many elements NumPy's iterator buffers at once. This is not reproduced or tested; the order= cases for fmax use np.abs(a) to avoid it.
- clip, add, maximum and others of integers with dtype='m8': NumPy returns an integer result, the port raises an input casting error. This lies in the type resolvers or datetime casts, not in the loops; there is no golden case for it, I replaced these by dtype 'U'.
- any/all across several inner loops: the early exit exists only inside one loop call. Stopping the outer iteration is up to F-reduce's driver.
- Reductions through ufunc.reduce itself (axes, where=, buffering of cast input) are not tested here, because ufunc.reduce is still a stub on `full`.
- NumPy 2.5.3 crashed (segmentation fault) for np.less(uint8 array, 256, where=mask) without out; in the generator, cases with where= on the >u4 arrays are recorded only for the numbers 5 and 256, so where= together with -1 or 2**100 is untested.

Changed later:
None in the public API. Crate-private helpers run_binary and is_reduction were added to loops::kernel.

Known gaps (remaining):
- Object, datetime and string cases stay in ignored late tests until F-object, W-datetime and W-strings are merged. clip without an effective bound needs the kernel of `positive` (W-arith-a).
- ufunc.reduce and ufunc.accumulate themselves are not tested, because they are not on full yet: the tests call the loops by hand on vectors. The early exit of any/all works inside one loop call only; stopping across calls is up to F-reduce's driver.
- Which zero wins (0.0 or -0.0) can differ from NumPy for f32 fmax/fmin and for clip on arrays with more than one axis, because NumPy's iterator sometimes copies operands to a buffer although no cast is needed. Seen in 1 of about 160 multi-case fmax runs and 2 of 19000 clip cases. The random generator removes negative zeros there, so this is not tested.
- Which zero wins in extrema follows NumPy's portable build on every CPU level; NumPy's AVX2 and AVX-512 builds may return the other one.
- Signalling NaNs: NumPy reports 'invalid value' for ==, != and logical_* of complex numbers and for logical_xor/logical_not of f32/f64. From reading the flags the port reports nothing there; I did not run the port on such input. Quiet NaNs agree.
- longdouble is float64 by design: error texts say float64 instead of float128, and casting='equiv' accepts Python floats for it. The generator leaves such cases out.
- NumPy crashes for where= together with a Python integer beyond the range of the array's dtype. The expected values of those random cases are the unmasked NumPy result combined with the mask, not one NumPy call.
- The engineer's gap for integers with dtype='m8' (NumPy returns integers, the port raises a casting error) is unchanged and was not examined; it lies in the resolvers or datetime casts.
- Reductions of 1e6 elements took 1.2 to 2.0 times NumPy's time on the loaded machine (max of f64 about 1.5, logical_and of f64 1.5 and 2.0 in two runs), which is at the edge of the target of 2. At 1000 elements max/fmax of f64 measured 2.2 to 2.3, but that includes the set-up of the test helper.
