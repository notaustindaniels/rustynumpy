# K-svd: singular values and least squares  (crates/linalg/src/lapack/svd/)

Port `{s,d,c,z}gesdd` and `{s,d,c,z}gelsd` and everything below them from linalg/lapack_lite/f2c_{s,d,c,z}_lapack.c onto the helpers in
lapack/{util,householder}.rs and math::blas: gebd2, gebrd, labrd, orgbr/ungbr, ormbr/unmbr, bdsqr, bdsdc, lasdq, lasd0-lasd8, lasda, lasdt,
lasq1-lasq6 (dqds for values only), lals0, lalsa, lalsd, laed6 (from the symmetric package's algorithm; own copy in svd/ is acceptable if
the other package is not merged yet, say so in your report), lacp2, lacrm, larcm, and the drivers with all `jobz` modes (N, S, A) and all of
gesdd's paths (m >> n, m >= n, m < n, m << n with the QR/LQ preprocessing thresholds of the original).
Generic over f32/f64; real and complex drivers share the bidiagonal part.
Public entries (safe): `gesdd::<T>(m, n, a: column-major &mut [T], job) -> Result<Svd<T>, info>` (s, u, vt column-major) and
`gelsd::<T>(m, n, nrhs, a, b, rcond) -> Result<(s, rank), info>` with b overwritten as LAPACK does (solution in the first n rows, residuals below).
Tests: against real NumPy `svd` (all of full_matrices/compute_uv; values to a multiple of eps*norm, vectors up to a common phase for separated
values) and `lstsq` (x, residuals, rank, s for full rank, rank deficient, under- and overdetermined, several rcond incl. -1 and 0,
nrhs 0/1/many); U S Vh = A, orthogonality; sizes 0..70 on each side plus shapes around the path thresholds and (150,100), (300,300), (500,20), (20,500);
zero matrix, rank one, identity, repeated and clustered singular values, tiny/huge scaling, all four types.
Performance: compare n = 500, 1000 with NumPy and report the ratio.
