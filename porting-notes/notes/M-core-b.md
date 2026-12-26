# M-core-b: notes of its authors

Everything is in rustynumpy_ma::functions. Operands: impl Into<MaArg> (arrays, masked arrays, lists, numbers, MASKED). Results: Result<MaskedValue> = Masked | Value(0-d or plain array) | Array(MaskedArray) | Record; .into_array(), .item(), .is_masked().
CONVENTIONS
- Plain numbers in functions of numpy.ma become int64/float64/complex128 arrays (they promote strongly), as in NumPy. They stay weak in call_ufunc, %, &, |, ^, <<, >>.
- f(..) has the required arguments, f_with(.., &XxxOpts) all of them. Opts are Clone+Debug+Default: use ..Default::default().
- out: MaOut::{Array(NdArray), Masked(MaskedArray)}. Go on with the RETURNED handle: a mask that `out` did not have before belongs to that one only.
ELEMENTWISE
- free functions add subtract multiply divide true_divide floor_divide remainder r#mod fmod sqrt exp log log2 log10 sin cos tan arcsin arccos arctan sinh cosh tanh arcsinh arccosh arctanh abs absolute fabs negative floor ceil around arctan2 hypot equal not_equal less less_equal greater greater_equal logical_and/or/xor/not bitwise_and/or/xor alltrue sometrue maximum minimum
- ufuncs::{ADD, DIVIDE, SQRT, MAXIMUM, ...}: statics of the types MaskedUnary{call, call_with}, MaskedBinary{call, call_with, reduce, reduce_with, accumulate, outer}, MaskedDomainBinary{call, call_with, domain, ufunc}, MaskedExtremum{call, reduce, reduce_axis, outer}
- call_ufunc(&UFunc, &[MaArg], &MaUFuncOpts{out, where_, casting, order, dtype, signature}) -> Result<Vec<MaskedValue>>: np.<ufunc> on masked arrays
- Domain: the intervals and tolerances
- power(a, b); power_mod(..) is always a MaskError
OPERATORS
- + - * / % & | ^ << >> - ! and the assigning forms; left operands may be bool i64 f64 c64 c128 NdArray. They panic where NumPy raises.
- in place with Result: iadd isub imul itruediv ifloordiv ipow imod iand ior ixor ilshift irshift
- x.eq ne lt le gt ge (y), x.rich_compare(y, CmpOp), pow, matmul, dot, conjugate, real, imag, to_f64, to_i64
REDUCTIONS (methods x.sum(axis) and functions sum(x, axis); axis: impl Into<Axis>, None = all)
- sum prod product mean cumsum cumprod: MaSumOpts{dtype, out, keepdims}, MaCumsumOpts
- var std: MaVarOpts{dtype, out, ddof, keepdims, mean}; anom anomalies: MaAnomOpts{dtype}
- min max ptp: MaMinOpts; amin amax: MaAmaxOpts; argmin argmax: MaArgminOpts; all any: MaAnyOpts
- count: MaCountOpts; trace: MaTraceOpts; round round_ around: MaRoundOpts
SORTING: sort argsort (MaSortOpts{axis, kind, endwith, fill_value, stable, descending, ..}), partition argpartition, default_argsort_axis
SELECTION: take(MaTakeOpts) put put_mode putmask compress(MaCompressOpts) compressed nonzero where_ choose(MaChooseOpts) clip(MaClipBounds, MaClipOpts)
JOINING: concatenate append resize diag diff(MaDiffOpts) transpose reshape reshape_order expand_dims ravel ravel_order repeat swapaxes diagonal squeeze ndim shape size
PRODUCTS: dot(MaDotOpts) inner innerproduct outer outerproduct correlate convolve(MaCorrelateOpts) left_shift right_shift allequal allclose(MaAllcloseOpts)
CREATION: zeros ones empty (MaZerosOpts) *_like (MaLikeOpts) arange(MaArangeOpts) identity(MaIdentityOpts) indices(MaIndicesOpts) frombuffer fromfunction(MaWrapOpts) fromfile (always NotImplementedError, as in NumPy) angle
WARNINGS: Category::MaskedArrayFuture (argsort without axis, maximum/minimum.reduce of more than one dimension)
TESTS: crates/ma/tests/operations/mod.rs interprets the golden operations f. m. np. b. r. i.; generators are tools/golden/gen_ma_operations.py and gen_ma_operations_random.py

Known gaps (missing):
- Strings, objects and datetimes: written, but their golden topics cannot pass before W-strings, F-object and W-datetime bring the loops and casts. Tried with --ignored before the merges with full: 105 of 439 text, 182 of 250 object and 241 of 400 time cases failed. I looked at the failures in groups, not one by one; those I saw came from loops or casts that do not exist yet, but differences in the ma code may still be hidden there.
- A default fill value that NumPy stores lazily in an argument (_fill_value) is not stored in the caller's handle, because arguments are cloned handles. The value read later is the same.
- After a call with `out`, only the returned handle has all attributes. An `out` handle without a mask does not see the new mask, and NumPy may give `out` other attributes. The golden generator normalises this.
- A masked 0-d `out` outside of a domain: NumPy fails with an accidental TypeError (invert of masked; 'numpy.bool' object does not support item assignment in var/std with ddof >= n); Rust returns the result. These calls are left out of the goldens.
- MaskedArray::to_i64 is limited to i64, where int(x) of NumPy gives any integer.
- squeeze of a NumPy scalar gives a 0-d array.
- argmin/argmax: `out` is a plain NdArray, not a MaOut.
- choose: choices given as one Python str are not iterated.
- The number of repeated warnings 'converting a masked element to nan' can differ for lists that contain `masked` in raw ufuncs and correlate.
- Whether NumPy raises TypeError or _UFuncNoLoopError for reduce/accumulate of comparisons depends on the calls made before (its dispatch cache); Rust gives the error of a fresh process.
- The Python class for Category::MaskedArrayFuture (crates/python) is only compiled, not tested; I did not run the Python tests.
- NumPy crashes for accumulate with a 0-d `out` and frees memory twice when np.inner fails for times; these calls are not in the goldens.

Changed later:
None in the public API of rustynumpy-ma; Domain::excludes returns a TypeError instead of panicking for a wrong number of arrays. Shared file of the reductions package: rustynumpy_core::reductions::power_of_ten is now a #[doc(hidden)] pub function, so that masked rounding uses the same factor. crates/ma/src/array/arg.rs and array/shape.rs (masked array package) got one small fix each.

Known gaps (remaining):
- Objects, datetimes and StringDType: the golden topics ma_operations_objects and ma_operations_times (and those of the masked_array test binary, including StringDType) stay ignored as 'late: needs F-object / W-datetime / W-vstring'. I ran them after merging 'full'; they still fail, in the cases I looked at because casts to and from these dtypes are missing in core. Run them again when those packages arrive.
- out= that is the very same object as an operand (ma.equal(x, y, out=x), ma.remainder(x, 1e308, out=x)): NumPy replaces the mask of x before it looks at the operand's mask, so mask and sometimes data differ. The Rust handles cannot tell the same object from a view, and behave as NumPy does for a view. Documented at MaUFuncOpts::out; a Python layer has to handle it.
- Only the returned handle of out has the new mask. After an error in the middle (ptp or cumsum(axis=None) with a masked out of several axes) NumPy's out already has a new mask array, the caller's handle here does not. Same for diff(x, n=0), which returns x itself in NumPy.
- ma.dot of complex big-endian or strided matrices full of zeros: sign of a zero can differ (-0.0 in NumPy, 0.0 here), 1 of about 90000 random scenarios. I did not trace it; it looks like the complex product in core/BLAS, not this package.
- ma.argsort without an axis is default_argsort_axis plus argsort_with: with stable=True or descending=True a caller that computes the default first gets the FutureWarning before the ValueError, NumPy only the error.
- ma.choose with a non-contiguous out and mode 'wrap' or 'clip' writes the right elements, NumPy writes to wrong places or crashes (already in section 11 of docs/ARCHITECTURE.md).
- The gaps of the engineer's report that I did not change: argmin/argmax take a plain NdArray as out, squeeze of a NumPy scalar gives a 0-d array, choose with a single Python str, repeated 'converting a masked element to nan' warnings.
- No Miri run: crates/ma/src has no unsafe code. The Python layer of numpy.ma is not in this package, so accept and fuzz were not run.
