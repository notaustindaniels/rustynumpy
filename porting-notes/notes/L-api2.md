# L-api2: notes of its authors

All functions take &NdArray (matrices in the last two axes) and return Result. `foo_with(.., &FooOpts)` has the options; Opts are Default with NumPy's defaults.
Scalar results are 0-d arrays. float32/complex64 input gives single precision results, integers give float64; float16, longdouble and clongdouble are TypeErrors, except in norm and vector_norm orders that need no SVD.

rustynumpy_linalg::spectral
  eigvals(a) -> NdArray                       // always complex
  eig(a) -> EigResult { eigenvalues, eigenvectors }   // always complex
  #[doc(hidden)] to_real_if_imag_zero(w, &DType) -> NdArray   // _to_real_if_imag_zero, for poly/roots
  enum Triangle { Lower, Upper }              // FromStr: "L" "l" "U" "u", else NumPy's ValueError
  EighOpts { uplo: Triangle }
  eigvalsh(a), eigvalsh_with(a, &EighOpts) -> NdArray
  eigh(a), eigh_with(a, &EighOpts) -> EighResult { eigenvalues, eigenvectors }
  SvdOpts { full_matrices: bool = true, compute_uv: bool = true, hermitian: bool }
  svd(a) -> SVDResult { u, s, vh }
  svd_with(a, &SvdOpts) -> SvdOutput::{Svd(SVDResult), Values(NdArray)}   // Values if !compute_uv
  svdvals(x) -> NdArray
  LstsqOpts { rcond: Option<Operand> }
  lstsq(a, b), lstsq_with(a, b, &LstsqOpts) -> (x, residuals, rank, s)    // rank: 0-d int32
  enum PinvRtol { Default /* rtol=None */, Value(Operand) }               // From<impl Into<Operand>>
  PinvOpts { rcond: Option<Operand>, hermitian: bool, rtol: Option<PinvRtol> }
      // rtol: None = not given (1e-15); rcond and rtol together: ValueError
  pinv(a), pinv_with(a, &PinvOpts) -> NdArray

rustynumpy_linalg::norms
  enum NormOrd { None, Fro, Nuc, Other(String), Value(Operand) }   // non_exhaustive
      // From<&str>, i32, i64, isize, usize, f64, f32, Operand, NdArray, &NdArray
      // "f" is Other("f"): it works like Fro, and keeps its spelling in errors
  NormOpts { ord: NormOrd, axis: Axis, keepdims: bool }
  norm(x), norm_with(x, &NormOpts) -> NdArray
      e.g. norm_with(&a, &NormOpts { ord: 1.into(), axis: 0.into(), ..Default::default() })
  MatrixNormOpts { keepdims, ord = Fro };  matrix_norm(x), matrix_norm_with(x, &opts)
  VectorNormOpts { axis, keepdims, ord = 2 };  vector_norm(x), vector_norm_with(x, &opts)
  CondOpts { p: NormOrd };  cond(x), cond_with(x, &opts)
  MatrixRankOpts { tol: Option<Operand>, hermitian: bool, rtol: Option<Operand> }
  matrix_rank(a), matrix_rank_with(a, &opts) -> int64 NdArray

rustynumpy_linalg::gufuncs::spectral (LazyLock<UFunc>)
  EIGH_LO, EIGH_UP, EIGVALSH_LO, EIGVALSH_UP, EIG, EIGVALS, SVD, SVD_S, SVD_F, LSTSQ; ALL
  gufuncs::all() has these and those of gufuncs::factor.

Failures are ErrorKind::LinAlg with NumPy's messages ("Eigenvalues did not converge", "SVD did not converge",
"SVD did not converge in Linear Least Squares", "Array must not contain infs or NaNs", ...).

crate-private in basic.rs: with_signature also knows 'C' (complex128 always) and 'i'; CommonType::complex_result().
testkit: Case::expected_arrays() gives NumPy's recorded arrays for tests with a comparison of their own;
  Elements::to_array(), Elements::nbytes().

Known gaps (missing):
- Arrays of objects do not work yet in norm, vector_norm, matrix_rank, cond and pinv, except where NumPy raises before any calculation. 748 of the 870 recorded calls fail, because core has no object loops and casts yet. The code for them is written after _linalg.py but has never run to the end.
- Dates and time spans: 15 of 22 recorded calls fail, because core lacks datetime kernels and casts (isfinite, equal).
- cond(x, p) with a 0-d array as p: NumPy raises TypeError (unhashable type), the port treats it as a NumPy scalar, because the two cannot be told apart. Not in ARCHITECTURE section 11.
- Gufuncs called directly on matrices with NaN: NumPy also leaves divide, underflow or other flags from inside its LAPACK; the port sets only `invalid`. numpy.linalg's own functions do not show this. Not in ARCHITECTURE section 11, and the test ignores those flags.
- SVD of matrices with infinities but no NaN gives all NaN (already in ARCHITECTURE section 11); no golden cases for it here.
- Results through BLAS, power, or products and absolute values of complex numbers can differ from NumPy in the last digits; the generator gives each such case a bound. Condition numbers above 1e12 (1e6 in single precision) are only compared as `also huge`.
- The current `full` is not merged. An earlier `full` is in this branch (fc939c4); a second merge conflicted in crates/core/src/index/advanced/mod.rs (mapiter.rs and tests/gaps/mod.rs were also marked unmerged). I did not touch these files, so I aborted that merge.

Changed later:
none

Known gaps (remaining):
- Object arrays: 748 of the 870 recorded object calls fail because core has no object loops yet (needs F-object). The test `objects` is ignored as late.
- datetime64/timedelta64 arguments: the core kernels are missing (needs W-datetime). The test `dates` is ignored as late.
- Failing test outside this package, not caused by this work: `basic` / `mixtures`, linalg_mixed record 610 (gufunc inv of a complex64 matrix with condition number 2e3), fails with RUSTYNUMPY_CPU=base or v3 and passes at v4, which is this machine's default. It fails the same way with the old multiply kernel. The port's value at base (-483.79843-0.00011444092j) is exactly what NumPy gives with its Prescott to Zen kernels; the recorded value comes from the AVX-512 kernel and is further from the exact inverse. The flat tol=1e-5 in gen_linalg_basic.py should follow the condition number. I did not loosen it.
- The defect in `multiply` is only visible in --release builds, so the usual debug and fastrel test runs do not guard against it coming back. Running core's `arith` tests in release with RUSTYNUMPY_CPU=base, v3 and v4 would. Other complex kernels were not searched for the same problem beyond what the `arith` tests cover.
- cond with a 0-d array as p: NumPy raises TypeError; the port cannot tell it from a scalar. Suggest a line in ARCHITECTURE section 11.
- Floating point flags can differ from NumPy for NaN or infinite input where they depend on the BLAS/LAPACK vector lanes (gufuncs called directly, norm through dot). Suggest a line in ARCHITECTURE section 11.
- Order of the eigenvalues of matrices like ones((n,n)) can differ from the recorded NumPy. NumPy's own order changes with the OpenBLAS kernel (known K-eig-gen gap).
- Speed: complex lstsq of small matrices (30x30) takes 1.32 times as long as NumPy, the worst ratio measured; complex norm takes 1.1 to 1.23 times.
- The Python module for linalg is still empty, so NumPy's own linalg tests have not been run against this package.
