# F-reduce: notes of its authors

In `rustynumpy_core::ufunc`:

UFunc::reduce(&self, a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray>
UFunc::reduce_with(&self, a, &ReduceOpts) -> Result<NdArray>
UFunc::reduce_status(&self, a, &ReduceOpts) -> Result<(NdArray, FpFlags)>   // flags returned, errstate not consulted
ReduceOpts { axis: Axis (default One(0)), dtype: Option<TypeArg>, out: Option<NdArray>, keepdims: bool, initial: Initial, where_ }
Initial { Default, None, Value(Operand) }   // From<T: Into<Operand>>; None = first element even if there is an identity
UFunc::accumulate(&self, a, axis) / accumulate_with(&self, a, &AccumulateOpts)
UFunc::reduceat(&self, a, indices: &NdArray, axis) / reduceat_with(&self, a, indices, &AccumulateOpts)
AccumulateOpts { axis, dtype, out }
UFunc::outer(a, b) -> Result<NdArray>; outer_with(a, b, &UFuncOpts) -> Result<outputs>
Results without dimensions are 0-d arrays.

Generalized ufuncs use call / call_with / call_status as usual:
UFuncOpts { axis: Option<isize>, axes: Option<Vec-like of Axis>, keepdims: Option<bool>, out, order, casting, signature, mask, .. }
  keepdims is Option<bool>: NumPy rejects even keepdims=False where it is not supported.
UFunc::with_core_dims(self, hook: CoreDimsHook) -> UFunc
  CoreDimsHook = fn(&UFunc, &mut [Option<usize>]) -> Result<()>; one entry per core dimension, None if no operand gave it.
UFunc::with_in_place_input(self, i) -> UFunc   // the loop may write to input i (NPY_ITER_READWRITE)
Gufunc kernels get dims = [n, core sizes..] and steps = [outer steps.., core steps operand by operand].

frompyfunc(func: ObjectFn, nin, nout) -> Result<UFunc>
frompyfunc_with(func, nin, nout, &FromPyFuncOpts { name: Option<String>, identity: ObjectIdentity }) -> Result<UFunc>
ObjectFn = Arc<dyn Fn(&[ObjectRef]) -> Result<Objects> + Send + Sync>;  Objects = SmallVec<[ObjectRef; 1]>
ObjectIdentity { Missing (not reorderable), None (reorderable, no identity), Value(Arc<dyn Fn() -> ObjectRef + Send + Sync>) }
UFunc::object_identity() -> Option<ObjectRef>
Name is "<name> (vectorized)", "?" without a name. A wrong number of results ends the loop silently, as in NumPy.
Identity::Object is new; match arms on Identity need it.

For kernel authors:
- The initial fill of a reduction leaves floating point status flags set, as NumPy does. maximum/minimum kernels must clear the flags at their end as NumPy's do, else reductions with overflowing `initial=` warn where NumPy does not.
- Reductions call the kernel with args [out, in, out] and steps [0, s, 0] (or [t, s, t]).

Known gaps (missing):
- Object operands (frompyfunc, object reductions) do not work in the committed tree until F-object provides object casts, scalar-to-object conversion and object loops; the code here is finished, its tests are marked late
- Object-dtype generalized ufuncs have no test: none of the test gufuncs has an object loop
- Binding layer: where=True must be passed as no mask, and out=() for a ufunc without outputs cannot be told from an absent out, so the "'where' used without 'out'" warning is also given there; NumPy omits it
- Deliberate difference: 1-d accumulate with a 0-d out crashes NumPy 2.5.3; here it raises an error
- Not recorded: euclidean_pdist with a wrong out (double free in NumPy)
- Not covered here: string reductions, datetime `add` with mixed dtypes (NumPy's answer depended on earlier calls), divmod.outer (no kernel yet)
- test_reductions.py named in the package does not exist in the 2.5.3 test directory, so nothing was mined from it
- General path is slightly slower than NumPy for small arrays with more than two dimensions: 5x2x10 along axis 1 takes 1071 ns against 867 ns

Changed later:
No signatures changed. UFunc::new now returns a ValueError for more than 64 operands (also where the sum would overflow) and for loops whose number of dtypes does not match the number of operands. Changes to shared files of the ufunc package: call.rs, call/run.rs, call/bind.rs, call/fast.rs, user.rs, buffer.rs, builder.rs; and tests/arith_ext/main.rs, where the test of reductions is now active.

Known gaps (remaining):
- Reductions, accumulations and frompyfunc on object operands do not work until F-object is there (4 ignored tests, all of their golden cases fail with NotImplementedError today). Generalized ufuncs with object dtype have no test at all.
- Datetime reductions (346 golden cases, waiting for W-datetime) and matmul/vecdot/matvec/vecmat (320 cases, waiting for W-linear) are recorded but cannot run yet.
- The early stop of any/all is not measured end to end: table::LOGICAL_OR and LOGICAL_AND have no kernels in the integrated tree. Reducing a whole contiguous array makes a single kernel call, so the stop depends on that kernel. Several ufuncs (logical_*, maximum, minimum) are tested here with stand-in kernels from tests/ufunc_methods/kernels.rs, which give way to the real ones as soon as those exist.
- The general path is slower than NumPy for small arrays with more than two axes: shape (5,2,10), axis 1: about 960 ns against 820 ns; axis (0,2): about 940 ns against 765 ns (release build, machine under load).
- An out whose own elements overlap, together with write-back through a copy, can end with another element written last than in NumPy (4 of 320000 random cases); the order is unspecified there.
- initial='x' (a string): the error message shows np.str_('x') where NumPy shows 'x', because Initial has no variant for plain strings.
- Deliberate difference: 1-d accumulate with an out of fewer dimensions raises an error where NumPy crashes. euclidean_pdist with an out of wrong size is not recorded, because NumPy corrupts its heap.
- Not covered by golden cases: reductions of strings, add of mixed datetime types, divmod.outer.
- For the Python layer: where=True has to be passed as no mask, and out=() needs handling for ufuncs without outputs. The section 'late: needs F-reduce' (cumsum) in crates/python/tests/test_array_number.py is still marked; I did not try it.
