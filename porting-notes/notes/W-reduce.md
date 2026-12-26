# W-reduce: notes of its authors

All in rustynumpy_core::reductions. Results are NdArray; NumPy scalars are 0-d arrays. axis: impl Into&lt;Axis&gt; (None, an integer, a tuple). Each function `f(&a, ..)` has `f_with(&a, .., &Opts)`; those marked M are also NdArray methods with the same names.
M sum(axis), prod(axis)            SumOpts { dtype, out, keepdims, initial: Initial, where_ }
M max(axis), min(axis)             MaxOpts { out, keepdims, initial, where_ }   (free aliases amax, amin)
M any(axis), all(axis)             AnyOpts { dtype, out, keepdims, where_ }
M ptp(axis)                        PtpOpts { out, keepdims }
M mean(axis)                       MeanOpts { dtype, out, keepdims, where_ }
M var(axis), std(axis)             VarOpts { dtype, out, ddof: Operand, keepdims, where_, mean: Option&lt;Operand&gt;, correction: Option&lt;Operand&gt; }
M argmax(axis), argmin(axis)       ArgmaxOpts { out, keepdims }   -> int64 positions
M cumsum(axis), cumprod(axis)      CumsumOpts { dtype, out }
  cumulative_sum(x), cumulative_prod(x)   CumulativeSumOpts { axis, dtype, out, include_initial }
M round(decimals: i32)             RoundOpts { out }              (free alias around)
M trace()                          TraceOpts { offset, axis1, axis2, dtype, out }
  isclose(a, b) -> Result&lt;NdArray&gt;; allclose(a, b) -> Result&lt;bool&gt;   IscloseOpts { rtol: Operand, atol: Operand, equal_nan }
  array_equal(a, b) -> Result&lt;bool&gt;   ArrayEqualOpts { equal_nan }
  array_equiv(a, b) -> Result&lt;bool&gt;
Conventions:
- Every option struct implements Default and has a hidden field: write `SumOpts { keepdims: true, ..Default::default() }`.
- dtype is Option&lt;TypeArg&gt;; out and where_ are Option&lt;NdArray&gt;. With `out`, the returned array is `out` itself (same storage).
- Initial is re-exported from crate::ufunc.
- a and b of isclose/allclose, and rtol, atol, ddof, correction and mean, are Operands: a Rust number is a weak Python number, an array is not. `mean = 2.0` keeps float32/float16.
- a and b of array_equal/array_equiv are impl IntoArray; what cannot become an array gives false.
- trace with offset/axis1/axis2 outside of C int is an OverflowError, as in NumPy.
- Results of object and StringDType reductions to one element go through `as_scalar` (crate-private) and become an array of what came out.
- Warnings go through crate::warnings; floating point errors follow crate::errstate.

Known gaps (missing):
- Object, datetime/timedelta, S/U string and StringDType input: the code paths are written, but the casts and loops they need have not landed, so most of their golden cases cannot pass yet. Run with --ignored now: objects 761 of 793 fail, times 1731 of 3056, strings 33 of 346, vstrings 179 of 264. The failures I looked at were missing loops or casts; I did not check every one, so errors in these paths may still show up.
- Speed: argmax/argmin of f32/f64 along the last axis of a 1000x1000 array takes 1.2 to 1.5 times NumPy's time. The whole 1e6 array and axis 0 are at NumPy's speed or better.
- longdouble is f64 in the port, so var/std of g/G input with an explicit dtype can differ from NumPy by 1 ulp. These cases are left out of the golden files.
- Products of complex numbers are compared exactly only at RUSTYNUMPY_CPU=base; at v3/v4 the tolerance is rtol 1e-5, because the golden file comes from a CPU level without fused operations.
- isclose of complex arrays that lie in reverse is tested with a contiguous copy only: whether NumPy reports 'overflow encountered in absolute' there depends on its CPU dispatch level.

Changed later:
None in the reductions API. One behaviour change: an instance of a new-style dtype such as StringDType() as dtype= of cumsum, cumprod and trace is now a TypeError, as in NumPy.

Known gaps (remaining):
- The golden tests `times` and `vstrings` are still ignored until W-datetime and W-vstring land. In trial merges before the last changes from `full`, all 3,056 cases of times passed. For StringDType 2 of 264 failed, only because that branch cannot convert objects to float64 yet. `strings` landed and is enabled
- The Python layer does not call core::reductions as far as I could see, so I did not run bin/accept or bin/fuzz
- Speed: argmax/argmin along the last axis of a 1000x1000 array takes 1.24-1.31 times NumPy's time for float64 and 1.35-1.39 times for float32. This was already known. The targets of the package text are met: mean 0.98-1.04, var/std 0.49-0.85, whole-array argmax 1.03-1.05 (argmin 1.07-1.13) of NumPy's time for 1e6 elements, and faster than NumPy for 10 elements. Measured on a machine with a load of about 10
- `initial=` of times: NumPy treats np.timedelta64/np.datetime64 scalars differently from arrays without dimensions. The core cannot tell them apart, so the Python layer must
- The contents of `out` after an OverflowError in the middle of a reduction of times differ from NumPy
- NumPy's promotion cache depends on earlier calls for S/U.sum(dtype=float). The port behaves like a fresh process
- Products of complex numbers are compared exactly only at RUSTYNUMPY_CPU=base; the golden tests use a tolerance otherwise. longdouble is float64, so its results can differ in the last bit
- isclose of reversed complex arrays is compared only for contiguous input
- Please add a line to section 11 of docs/ARCHITECTURE.md: NumPy crashes for sum/mean/var/std(..., dtype=float, out=<object array>) and any/all(..., dtype=bool, out=<object array>), because it mixes up references. The port converts the result. Only mean with dtype=float64 and an object `out` has a test of this (also run under Miri)
- Tests of other packages that wait for objects can be enabled: index_runtime converted_objects_change_positions and indexing at::at_object pass here with --ignored. The ones in raw.rs and linear/main.rs were not tried
