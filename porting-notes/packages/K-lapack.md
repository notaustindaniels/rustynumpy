# K-lapack: shared LAPACK layer and factorisations  (crates/linalg/src/lapack/{util,householder,factor}.rs and lapack/mod.rs)

Port from linalg/lapack_lite/f2c_{s,d,c,z}_lapack.c (f2c output; the original Fortran comments are kept there) on top of
`rustynumpy_math::blas`. Generic over `BlasScalar` with one body for f32/f64/c64/c128 where the real and complex routines
have the same structure (d/z pairs like getrf, potrf, geqrf, larfg, larfb). Column-major storage as in LAPACK
(leading dimension), either through the `Mat` view type of math::blas or raw pointer + ld: choose one convention for all
of lapack/ and document it at the top of lapack/mod.rs, because three more engineers (general eigenvalues, symmetric
eigenvalues, SVD) build on your code. Workspace is allocated inside (Vec) or passed as `&mut Vec`; no LWORK queries.
`info` return values keep LAPACK's meaning (Result-like enum or i32; document it).

Needed routines (names without the type prefix):
* util: lamch constants, lapy2, lapy3, ladiv, lassq, lange (max, one, inf, fro), lansy/lanhe, lanst, lascl (all TYPEs the
  callers use), laset, lacpy, lacgv, lartg, lasr, lasrt, lamrg, las2, lasv2, lae2, laev2, rot, labad, laswp, ila{d,z}l{c,r},
  the block sizes of ilaenv as constants or a small function, larfx.
* householder: larfg, larf, larft (forward/backward, columnwise/rowwise), larfb (all combinations used), geqr2, geqrf,
  gelq2, gelqf, org2r/ung2r, orgqr/ungqr, orgl2/orglq, orm2r/unm2r, ormqr/unmqr, orml2/ormlq, orm2l/ormql, org2l/orgql.
* factor: getf2 (or the recursive variant), getrf (partial pivoting, blocked), getrs, gesv, potf2, potrf (both uplo), potrs,
  potri (with trtri, lauum), trtrs if needed.
Behaviour that must match LAPACK: pivot choice (first maximum of |re|+|im| for complex, izamax), info = index of the first zero
pivot or non positive definite minor (1-based), reflectors with LAPACK's sign conventions (so R has the same signs as
NumPy's), beta/tau exactly as larfg, NaN handling (getrf with NaN input must not loop or panic).
Performance: trailing updates through gemm/trsm (which are threaded); compare getrf/potrf/geqrf at n=1000 with NumPy.
Tests: golden records from real NumPy: `np.linalg.qr(mode='raw')` gives geqrf output, `np.linalg.lstsq/solve/cholesky/inv/slogdet`
give the others; the module `numpy.linalg.lapack_lite` exposes dgeqrf, dorgqr, zgeqrf, zungqr, dgelsd, zgelsd directly.
Compare with tolerances like c * eps * n * norm(A) and check signs/pivots exactly on well conditioned random
matrices; property tests: P*L*U = A, Q^H Q = I, Q*R = A, L L^H = A for all sizes 0..70 and a few around the block size (e.g. 127,
128, 129), m<n, m=n, m>n, all four types, ld > m, badly scaled matrices (1e-300, 1e300), singular matrices.
Every helper gets at least a direct unit or property test, because its users will trust it.
