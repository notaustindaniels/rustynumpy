# F-ufunc: notes of its authors

CALLING (rustynumpy_core::ufunc)
UFunc::call([Operand; N]) -> Result<NdArray>: one output; consumes the operands, temporaries may take the result. call2: two outputs.
UFunc::call_into([Operand; N], &out) -> Result<()>: cheapest form of out=; used by the += operators.
UFunc::call_with(&[Operand], &UFuncOpts) -> Result<Outputs>; call_status returns (Outputs, FpFlags) without applying errstate.
UFuncOpts { out: [Option<NdArray>], mask, casting, order, signature, axes, axis, keepdims, ..Default::default() }
  An empty `out` means "not given"; the Python layer must itself reject out=().
signature_from_dtype (dtype=), signature_from_tuple, signature_from_str -> DTypeSignature
resolve_dtypes(&[DTypeArg::{Dtype,Number,Missing}], &ResolveOpts { signature, casting, reduction })
resolve_loop(..) -> ResolvedLoop { dtypes, get_strided_loop, requires_pyapi, no_floatingpoint_errors, call }
types() -> Vec<String> (ntypes is its len), name, nin, nout, nargs, identity, signature, type_resolver
Table: ufunc::table::{ADD, ..., ALL}. Own ufunc: UFunc::new(name, nin, nout, Identity, signature, Vec<LoopDef>).

REGISTERING BUILT-IN LOOPS
Every loops module exports `register(ufunc: &str, b: &mut UFuncBuilder)`, listed in loops/mod.rs. Match on the ufunc name:
  b.row("dd->d", func)       fills a row of NumPy's types table
  b.row_def(LoopDef)         the same with data, initial value or flags
  b.method(LoopDef)          new-style loop, found by exact match or through promoters only
  b.promoter(types, func)    types are ClassPattern::{Is(class), Any, AnyInteger, AnyFloat, AnyComplex}
  b.core_dims(hook)          process_core_dims of a gufunc
LoopDef::new(types, func).resolve(ResolveFn).data(LoopData).initial(InitialFn).flags(LoopFlags)
Rows without a kernel still dispatch and resolve dtypes; calling one gives NotImplementedError "ufunc '..' has no kernel for dd->d yet".
row_flags adds FORCE_CAST_INPUTS and NO_FPE to rows as NumPy's legacy wrapper does.

RESOLVERS
ResolveFn = fn(&ResolveArgs) -> Result<Resolved>. Default resolve::fixed: default dtypes of the classes (needed for the fast path). resolve::by_type_resolver: ask the old TypeResolver again (datetimes, structures).
Resolved::new(dtypes); fields level, func (another kernel), data (read in the kernel with ctx.data::<T>()).
Classes PyInt/PyFloat/PyComplex in LoopDef::types make a loop that receives the number itself in ResolveArgs::scalars and no conversion error (comparisons with Python ints).

PROMOTERS
PromoteFn = fn(&UFunc, operands: &[Option<DTypeClass>], signature: &[Option<DTypeClass>]) -> Result<Option<Classes>>
Return the classes to look up instead; None or an unchanged answer means "no answer". Ready: default_promoter, object_only_promoter, logical_promoter (already registered for logical_and/or/xor).

AT RUN TIME
UFunc::register_loop(usertype, LoopDef): old style; replaces a loop with equal classes; found by safe casts; usertype is a legacy user dtype or void.
UFunc::add_loop(LoopDef), add_promoter(types, func): a duplicate is a TypeError. All three are seen by concurrent callers at once.

KERNELS (loops::kernel)
LoopFn = unsafe fn(&LoopCtx, args, dims, steps) -> Result<()>; its docs state the three permitted overlaps (in place, accumulate, reduce).
unary::<A,O,_>(f), binary::<A,B,O,_>(f), reorderable::<T,_>(f) build LoopFns from closures. For more, implement Kernel and call select::<K>(): compiled for four CPU levels, so keep it small.
float_extremum::<T, MAX, PROPAGATE_NAN>(), logical_and::<T>(), logical_or::<T>(), run_masked.

FOR F-REDUCE (crate-private)
bind_reduction, find_loop(query, for_reduction), BufferedNest::new(shape, &[BufferedOp], BufferedOpts).run(|run| ..), Run::is_first_visit(op). ufunc/gufunc.rs is a stub: `call(ufunc, inputs, opts) -> Result<(Outputs, FpFlags)>` returns NotImplemented and has to be filled.

Known gaps (missing):
- Speed targets for tiny calls are not met on the loaded machine: np::add of two 1-element f64 about 108 ns (target 80); out= 73 ns with call_into and 96-114 ns with call_with (target 30). See performance.
- Object calls: add/subtract/multiply have no O kernels and there are no casts from or to objects; both belong to F-object. The engine for them is written, and its test is late.
- longdouble is f64 by design (docs/ARCHITECTURE.md section 11): longdouble with complex64/complex128 gives complex128 instead of clongdouble. The generator skips these cases.
- Conflicting signatures (e.g. (f, d, None), or OO->? for add): NumPy's error text depends on earlier calls because of its cache. The port always gives the answer of a fresh NumPy process.
- String and datetime loops are not here: calls such as 'U3' * int, or m8 + m8, still fail with other errors than NumPy's until W-strings and W-datetime register their loops and casts. The generator leaves those cases out.
- Calls of ufuncs with a core signature return NotImplementedError until F-reduce fills ufunc/gufunc.rs. `outer` also belongs to F-reduce.
- Special integer comparison loops (Python int against an integer array) belong to W-compare; resolve_dtypes((int, int, None)) of comparisons is not covered by my golden cases.
- Miri was run before call_into was added and before the last merges; it was not repeated afterwards.

Changed later:
No signatures changed. UFunc::call and call_into return a TypeError for a wrong number of operands instead of a debug panic. New crate-private helper NdArray::uninit_axis_order.

Known gaps (remaining):
- Not done, waits for other packages: object kernels and casts (test 'objects' is ignored until F-object), generalized ufunc calls (NotImplemented until F-reduce), string and datetime loops and casts, comparison loops for Python ints
- Named speed targets are missed. Measured with fastrel on a machine with load around 7: np::add of two one-element f64 arrays 109 ns (target 80), call_into 75 ns and call_with out= 113 to 117 ns (target 30). NumPy called from Python took 278 ns and 218 ns in the same setting
- Small calls outside the fast path are slower than NumPy: 3x3 + 3 about 0.80 to 0.83 us against 0.58 to 0.63 us, one-element f8 + f4 about 0.61 to 0.64 us against 0.46 us. A callgrind profile of the 3x3 case shows no single hot spot
- Five tests of other packages fail in the merged tree: assignment_golden (126 cases), filled_golden (26), array_golden and array_blocks_golden (21 each), concatenate_golden (1). The counts are the same before and after my merge of full. The cases I looked at are 'invalid literal for int()' messages showing np.str_('abcdef') instead of 'abcdef', arange(False, True, True, dtype=bool) raising the boolean subtract TypeError, and allocations of several EiB. I did not trace the causes
- complex64 products with negative strides over very short inner axes can differ from NumPy in the last bit on AVX2 CPUs, because NumPy buffers there although no cast is needed
- NumPy reports a spurious overflow from SIMD padding for some complex products with huge or infinite scalar operands, e.g. (max+maxj)*(nan+infj); the port does not. Deliberately not ported
- Out-of-range float to uint32 in a strided cast to a byte-swapped target gives 0 where NumPy gives 2147483648 or the reverse (undefined in C; belongs to the cast package)
- resolve_dtypes can differ from NumPy where NumPy's answer depends on earlier calls in the process (13 of 25000 random numeric cases); the port gives the answer of a fresh process
- May_reorder treats loops given to UFunc::new as static, so such a user loop on real numbers with a given output and short inner axes may also be called in tile order; this is visible only if the loop has side effects or fails midway
- Not fuzzed separately: get_strided_loop and dtypes with metadata. longdouble is f64 by design
- crates/core/src/ufunc/table.rs has 2296 lines (generated file), above the 1500 line limit
