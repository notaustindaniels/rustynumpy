# K-blas: BLAS kernels  (crates/math/src/blas/, crates/math/src/parallel.rs)

The only matrix kernels in the workspace: `matmul`, `dot`, `einsum` and all of `linalg` are built on them.
Reference: linalg/lapack_lite/f2c_blas.c for semantics; the performance target is OpenBLAS (real NumPy uses it).

Provide, generic over a sealed trait `BlasScalar` (f32, f64, c64, c128; associated `Real` type, conj, abs1, abs, zero,
one, from_real, real, imag, epsilon ... whatever LAPACK code needs: K-lapack, K-svd, K-eig-* are written on top of it):
* Level 1 on strided raw pointers: dot (unconjugated and conjugated), axpy, scal, copy, swap, nrm2 (scaled, no
  overflow or underflow), asum, iamax, rot.
* Level 2: gemv (none/transpose/conjugate transpose), ger (geru, gerc), symv/hemv, syr2/her2, trmv, trsv.
* Level 3: gemm, syrk/herk, syr2k/her2k, symm/hemm, trmm, trsm with every side/uplo/trans/diag combination.
Signature style: raw pointers with separate row and column strides in *elements* (isize), so C order, Fortran order and
transposes are the same call, e.g.
  pub unsafe fn gemm<T: BlasScalar>(m: usize, n: usize, k: usize, alpha: T, a: *const T, rsa: isize, csa: isize,
      conj_a: bool, b: *const T, rsb: isize, csb: isize, conj_b: bool, beta: T, c: *mut T, rsc: isize, csc: isize);
`beta == 0` must not read C (it may hold NaN or uninitialised data). Quick returns for empty dimensions. Pointers are
aligned for T; strides may be negative or zero for inputs. A small `Mat`-like view struct (ptr, rows, cols, rs, cs) that
LAPACK code can index and slice conveniently (debug-checked bounds) is worth having: design it well, others build on it.
NaN and inf must propagate like in OpenBLAS/reference BLAS: do not skip zero multipliers in gemm
(0*nan must give nan), except where the reference trsm/trmm does and NumPy's tests accept it.

Performance (measure with --release or fastrel against $S/pyenv/bin/python with OPENBLAS_NUM_THREADS=1 and =4):
* gemm: packed, cache-blocked (GotoBLAS/BLIS loops), micro-kernels with `#[target_feature]`: AVX-512F, AVX2+FMA, and a
  portable fallback; chosen once per process with `is_x86_feature_detected!`, overridable with the environment
  variable RUSTYNUMPY_CPU=base|v2|v3|v4 (cap, never above what the CPU has). FMA is fine here. aarch64 uses the
  portable kernel (written so LLVM vectorises it) or NEON intrinsics.
  Small matrices (say below 8x8..16x16) must not pay for packing. Target: within 1.5x of single-threaded OpenBLAS for
  f64/f32 at n = 100, 500, 1000 and within 2x for complex.
* gemv, dot, axpy vectorised (dot with FMA lanes is allowed: OpenBLAS does it).
* trsm/trmm/syrk/... blocked on top of gemm.
* parallel.rs: `max_threads()` (std::thread::available_parallelism capped by RUSTYNUMPY_NUM_THREADS, OMP_NUM_THREADS or
  OPENBLAS_NUM_THREADS, first one set wins), `set_max_threads(n)`, and `for_each_range(len, min_chunk, |range| ...)` on
  scoped threads or a lazily created pool, never nested, running inline when one thread suffices. Panics propagate.
  gemm uses it above a work threshold (about 64^3 flops-equivalents); results must not depend on the number of
  threads (partition so that every element of C is computed by the same operations).
Tests: golden records from real NumPy/OpenBLAS cannot be compared bitwise. Compare against a naive triple loop in f64/c128
(or exact integer-valued matrices, where results must be exactly equal) for all shapes around the micro-kernel and
block sizes, all strides (row major, column major, transposed, negative, zero input strides), alpha/beta in
{0, 1, -1, random}, conj flags, every trans/uplo/side/diag; all CPU levels available on this machine (add a hidden way to
force a level per call for tests); 1 and 4 threads give identical bits; NaN/inf propagation; untouched padding between
rows of C. Provide an example `crates/math/examples/bench_blas.rs` that prints GFLOP/s for a few sizes.
