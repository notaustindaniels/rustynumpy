# W-linear: notes of its authors

rustynumpy_core::linear::products (each argument is `impl Into<Operand>`, results are Result<NdArray>):
  dot(a, b); dot_with(a, b, &DotOpts{ out: Option<NdArray>, .. }); NdArray::dot(b), NdArray::dot_with(b, &opts)
    out must have exactly the dtype, ndim and shape of the result, be C-contiguous and writeable; else ValueError with NumPy's text.
    FP warnings and errors are reported under the name "dot".
  inner(a, b)          FP status is also reported as "dot", like NumPy
  vdot(a, b)           flattens, conjugates a, 0-d result; reports no FP status
  outer(a, b); outer_with(a, b, &OuterOpts{ out: Option<NdArray>, .. })   flattens both
  tensordot(a, b, axes: impl Into<TensordotAxes>)
    enum TensordotAxes { Count(isize), Pairs(Axis, Axis) }; From<integer> and From<(A, B)>: 2, (0, 1), ([1, 2], [0, 1]).
    There is no default: pass 2 for NumPy's default.
  cross(a, b); cross_with(a, b, &CrossOpts{ axisa: isize, axisb: isize, axisc: isize, axis: Option<isize>, .. })
    use CrossOpts::default() for NumPy's defaults (-1, -1, -1, None)
  kron(a, b)
  enum CorrelateMode { Valid, Same, Full }; FromStr ("valid", "same", "full") and TryFrom<i64> (0, 1, 2) with NumPy's messages
  correlate(a, v) (default Valid); correlate_with(a, v, &CorrelateOpts{ mode: Option<CorrelateMode>, .. })
  convolve(a, v) (default Full);  convolve_with(a, v, &CorrelateOpts{..})
  correlate_unconjugated(a, v, mode)
    this is multiarray.correlate (the C function): v is not conjugated, and the result is reversed if v is the longer.
    correlate/correlate_with is multiarray.correlate2. The Python layer needs both.
Option structs end in a hidden field: build them with `..Default::default()`.

Gufuncs, in rustynumpy_core::umath as before (matmul(x1, x2) etc. and their UFunc values with UFuncOpts: out, axes, axis, keepdims, dtype, casting, order):
  matmul  (n?,k),(k,m?)->(n?,m?)
  matvec  (m,n),(n)->(m)
  vecmat  (n),(n,m)->(m)      conjugates x1
  vecdot  (n),(n)->()         conjugates x1
The operators of the Python extension (a @ b, a @= b) work with them.

Threads and CPU level: BLAS follows RUSTYNUMPY_NUM_THREADS and RUSTYNUMPY_CPU=base|v2|v3|v4. Results of the integer and plain loops depend on neither.

For the Python layer: ndarray.dot (crates/python/src/array/calculation.rs) is still a stub; call products::dot_with with out as given.
Speed check: SPEED="d matmul 1000" RUSTYNUMPY_NUM_THREADS=1 cargo test --release -p rustynumpy-core --test linear -- speed --ignored --nocapture
  (SPEED filters the lines; unset for all)

Known gaps (missing):
- Object arrays: the loops are written and the order of their operations is tested with a runtime of the test, but the golden cases do not pass yet. Of 237 records 222 failed when run with --ignored (before the last merge), as casts to and from object and object arithmetic are not in any branch. The cause was read from the errors, so rerun when F-object lands.
- Products with datetime64/timedelta64 (dot and relatives): 75 golden records wait for the casts of W-datetime.
- longdouble is float64 in the port, so a mix of longdouble with complex64/complex128 gives complex128; NumPy on x86-64 gives clongdouble. The golden files leave this mix out.
- BLAS results (float, double, complex) differ from OpenBLAS in the last digits; the tests compare them with a tolerance. Overflow in the middle of a sum, invalid flags of 0*inf and the sign of zero in complex gemm depend on FMA in OpenBLAS; the generator leaves these values out, so they are not compared.
- errstate raise with an out that overlaps an input: the port returns the FloatingPointError and does not copy the temporary to out; NumPy copies it and raises SystemError.
- NumPy bug not reproduced: complex vecmat with a non-contiguous out writes to the wrong elements. The port writes the right ones. Please add a line to ARCHITECTURE section 11.
- NumPy bug not reproduced: matvec with an out of stride 0 (broadcast) is refused by NumPy's BLAS, which leaves garbage in out; the port stores the last value. Please add a line to ARCHITECTURE section 11.
- Slower than 1.3 times NumPy in some secondary cases, see performance: stacks of 10x10 float matrices, small float convolutions, float16 300x300, and possibly complex products and cross.
- Miri ran on the large:: tests of `linear` (7 passed) before the last merge of `full` and before the last edit of call_once in gufunc.rs; it was not repeated, and large::errors_that_raise was added later. The object loops and linear_runtime were not run under Miri.

Changed later:
No signatures changed. TensordotAxes::Count with a negative number means no axes; this is now documented and holds for every isize. New inside the crate: linear::ufuncs::sums::operands.

Known gaps (remaining):
- The tests dates_and_time_spans and objects stay ignored on this branch because casts to and from object and datetime are still stubs in full. I ran them with this package's code on refs/porting/joined, which has the casts: all date cases pass and 236 of 237 object cases pass. The failure is linear_objects #236, inner(np.float64(1.0), struct array): the message says 'float' instead of 'numpy.float64' because object arrays in the core hold Python floats. Whoever enables the test must handle that case, for example with ignore_message; I did not loosen it.
- For the Python layer (crates/python/src/module/products.rs on refs/porting/joined, package Y5, not changed here): (a) np.correlate(None, [[1,2],[3,4]]) must report 'object of too small depth for desired array' for the first operand before it converts the second; (b) np.correlate with a shorter first operand of a subclass must choose the result type after the operands are swapped (NumPy gives ndarray, port gives the subclass); (c) np.dot(np.timedelta64(3,'h'), float array) and np.inner(1e300, np.timedelta64(3,'h')) must keep the timedelta64 scalar, the port raises OverflowError; (d) vdot of str or datetime64 scalars gives AttributeError instead of TypeError 'cannot conjugate non-numeric dtype'; (e) np.dot(float array, masked struct array) reports another TypeError.
- np.kron(uint32 array, StringDType array) takes too long where NumPy raises MemoryError at once ('Failed to allocate string in multiply'). The cause seems to be the string multiply loop, not this package; I did not trace it.
- Speed cases still above 1.33 times NumPy (release, one thread, loaded machine): matmul 1000x10x10 f32 1.96 and f64 1.38; complex64 matvec with n = 16, 32, 100 1.35 to 1.50; complex64 a @ a.T with n = 100 1.42; tensordot f32 1.41 and complex64 1.37. The 1000x1000 targets are met: f64 1.17, f32 1.02. Measure BLAS with --release, since fastrel has debug assertions.
- 'invalid value' warnings of dot/matmul can differ when operands hold inf or NaN: OpenBLAS also warns for inf*0 in its zero padding when no NaN is in the result, for example [[-inf,1000],[1,-7.7]] @ [[1,-1.3],[-1.9,-2.5]]. Not reproduced.
- Last digits (1 to 2 ulp) and signs of complex zeros can differ from OpenBLAS; random_calls therefore allows 4 eps relative to the largest element for f, d, F and D.
- Object products stop at the first exception. NumPy's dot and inner go on calling Python code with an exception set, so there the last error or a SystemError wins. Not reproduced.
- Please add two lines to section 11 of docs/ARCHITECTURE.md: NumPy's complex vecmat writes wrong elements for a non-contiguous out; NumPy's matvec leaves garbage for an out with stride 0, the port stores the last value. The previous point could go there too.
- Smaller differences: longdouble with complex64/complex128 gives complex128; when elements of out coincide and casts are buffered, another of the written values may remain; with errstate(raise) and an out that overlaps an input, the exception type can differ (FloatingPointError against SystemError).
- Housekeeping: commit cfa2fef in the history contains a 4.2 MB golden file that was later replaced by a 490 KiB one. The empty files /np_r and /rs_r in the root directory were left by the engineer; I did not delete them.
