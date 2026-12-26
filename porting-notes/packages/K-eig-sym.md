# K-eig-sym: eigenvalues of symmetric and Hermitian matrices  (crates/linalg/src/lapack/eig_symmetric/)

Port `{s,d}syevd` and `{c,z}heevd` and everything below them from linalg/lapack_lite/f2c_{s,d,c,z}_lapack.c onto the helpers in
lapack/{util,householder}.rs and math::blas: sytd2/hetd2, sytrd/hetrd, latrd, orgtr-family pieces used (ormtr/unmtr, orm2l/ormql via
householder.rs), sterf, steqr, stedc with the divide and conquer chain laed0-laed9, laeda, laed4/5/6 (secular equation),
lamrg, lacrm for the complex case, and the drivers (scaling, `jobz`, `uplo`, info when not converged).
Generic over f32/f64; the tridiagonal part is shared by the real and complex drivers.
Public entry (safe): `syevd::<T>(n, a: column-major &mut [T], uplo, want_vectors) -> Result<Vec<T::Real>, info>` for all four scalar
types, eigenvectors overwriting `a` as in LAPACK.
Tests: against real NumPy `eigh`/`eigvalsh` (eigenvalues to a small multiple of eps * norm; vectors up to a phase/sign for separated
eigenvalues), A V = V D, V^H V = I to a multiple of n*eps, ascending order, both uplo (only the chosen triangle may be read: put
garbage/NaN in the other one), sizes 0..70 (steqr/dc crossover at 25), 100, 200, 400, clustered and repeated eigenvalues (identity, rank one,
Wilkinson matrices, glued matrices), zero matrix, tiny and huge scaling (1e-300, 1e300), diagonal matrices, all four types.
Performance: sytrd uses blocked updates; compare n = 500, 1000 with NumPy and report the ratio.
