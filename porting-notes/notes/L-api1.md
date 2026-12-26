# L-api1: notes of its authors

rustynumpy_linalg::basic (arrays are &NdArray; results are Result<..>; matrices are the last two axes)
  solve(a, b); b is a vector only if b.ndim() == 1
  inv(a)   det(a)
  slogdet(a) -> SlogdetResult { sign, logabsdet }
  cholesky(a)   cholesky_with(a, &CholeskyOpts { upper })
  qr(a) -> QRResult { q, r }
  qr_with(a, &QrOpts { mode }) -> QrOutput::{Qr(QRResult), R(r), Raw { h, tau }, Economic(h)}
  QrMode::{Reduced, Complete, R, Raw, Full, Economic}; "raw".parse::<QrMode>() gives NumPy's error text
  matrix_power(a, n: impl Into<PyInt>)
  multi_dot(&[A: Borrow<NdArray>])   multi_dot_with(.., &MultiDotOpts { out })
  tensorsolve(a, b)   tensorsolve_with(a, b, &TensorsolveOpts { axes: Option<Vec<isize>> })
  tensorinv(a)   tensorinv_with(a, &TensorinvOpts { ind: isize = 2 })
  outer(x1, x2)
  cross(x1, x2)   cross_with(.., &CrossOpts { axis = -1 })
  matmul(x1, x2)
  vecdot(x1, x2)   vecdot_with(.., &VecdotOpts { axis = -1 })
  tensordot(x1, x2, axes: impl Into<TensordotAxes>); NumPy's default is 2
  matrix_transpose(x)
  diagonal(x)   diagonal_with(x, &DiagonalOpts { offset })
  trace(x)   trace_with(x, &TraceOpts { offset, dtype })
  matrix_chain_order(&[NdArray]) -> ChainOrder { len, splits, costs }  (doc hidden, for tests)
  Options structs end with ..Default::default().
  LinAlgError is ErrorKind::LinAlg of rustynumpy_core. float16 and longdouble give NumPy's TypeError.
  The operator.index check of matrix_power's n belongs to the Python layer.

pub(crate) in basic.rs, for L-api2
  CommonType::of(&[&NdArray]) -> { complex, result }; .working(); .real_result()
  require_stacked_2d(a)   require_stacked_square(a)
  as_dtype(a, &dtype)                         astype(copy=False)
  with_signature("DDd", complex) -> UFuncOpts     'D' is the working type, 'd' its real type
  call_or_fail(&UFunc, &[Operand], &UFuncOpts, message) -> Vec<NdArray>; INVALID becomes a LinAlgError

rustynumpy_linalg::gufuncs
  all() -> iterator over &'static UFunc (only factor::ALL now)
  build(name, signature, &[("d->d", kernel as LoopFn), ..]) -> UFunc
  LapackScalar (f32, f64, c64, c128), with NAN
  Work::<T>::new([(rows, cols); N])? and .split(same sizes) -> [Mat<T>; N]
  Matrix::new(rows, cols, &core_steps), ::vector(len, step), .first_cols(k),
    .load(ptr, mat), .store(mat, ptr), .fill(x, ptr), .fill_nan::<T>(ptr)
  each_matrix(args, n, steps, |[ptrs]| -> bool succeeded): INVALID is set if one failed, else flags are cleared
  set_identity(mat)
gufuncs::factor: statics SLOGDET, DET, SOLVE, SOLVE1, INV, CHOLESKY_LO, CHOLESKY_UP, QR_R_RAW,
  QR_REDUCED, QR_COMPLETE, and ALL; pub(super) min_of_m_and_n and min_at(ufunc, dims, p) for svd and lstsq
  QR_R_RAW replaces its operand if that is writeable and has the dtype of the loop.

rustynumpy_core::ufunc::UFunc::with_overwritten_input(i): the loop writes to input i; read-only ones are copied first

Regenerate golden data: OPENBLAS_NUM_THREADS=1 python tools/golden/gen_linalg_basic.py
Test handlers: crates/linalg/tests/basic/calls.rs; `tol` in a case is its error bound.

Known gaps (missing):
- Object arrays: matrix_power, multi_dot, outer, matmul, vecdot, tensordot and trace need object arithmetic, and qr needs casts from object. The code paths are written, but they fail until F-object arrives.
- qr of datetime64 and timedelta64 fails until W-datetime provides the casts to float64.
- Differs from NumPy: complex slogdet([[1, inf], [1, 1]]) gives logabsdet inf, NumPy gives NaN. OpenBLAS multiplies by the complex number -1 where the port's LAPACK layer subtracts. Left out of the golden data, with a comment.
- Differs from NumPy: inv and solve with the complex 1x1 matrix [[-inf]] give zeros with another sign (-0-0j instead of 0-0j). Left out of the golden data, with a comment.
- Differs on purpose: qr_r_raw works on a copy of a read-only operand, where NumPy writes to it.
- Differs on purpose: qr_reduced with k != min(m, n) is a ValueError, where NumPy accesses memory outside of its arrays.
