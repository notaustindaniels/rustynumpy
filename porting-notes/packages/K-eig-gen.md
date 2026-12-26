# K-eig-gen: eigenvalues of general matrices  (crates/linalg/src/lapack/eig_general/)

Port `{s,d,c,z}geev` and everything below it from linalg/lapack_lite/f2c_{s,d,c,z}_lapack.c onto the helpers in
lapack/{util,householder}.rs and math::blas: gebal, gebak, gehd2, gehrd, lahr2, orghr/unghr, ormhr/unmhr, hseqr, lahqr, laqr0-laqr5,
lanv2, laexc, lasy2, laln2, trexc, trevc, latrs (complex) and geev itself (scaling, balancing, left/right eigenvectors,
normalisation, info > 0 when the QR algorithm does not converge).
Generic over f32/f64 for the real version and c64/c128 for the complex version; real and complex algorithms differ,
so two bodies are expected. iparmq's parameters must be ported (small matrices use lahqr, larger ones aggressive early
deflation).
Public entry (safe): something like `geev::<T>(n, a: column-major &mut [T], want_left, want_right) -> Result<Geev<T>, info>` for real
T returning wr, wi, vl, vr in LAPACK's packed form, plus a complex counterpart; also provide the unpacking of real packed
eigenvectors into complex ones as umath_linalg.cpp's `mk_geev_complex_eigenvectors` does.
Tests: compare with real NumPy's eig/eigvals as multisets with a tolerance scaled by conditioning, check A v = lambda v and |v| = 1,
eigenvalue order for well separated spectra equal to NumPy's where deterministic (diagonal, triangular, companion, small integer
matrices: record NumPy's order), sizes 0..60 plus 75, 150, 300 (this exercises laqr0/laqr2/laqr3/laqr5), defective matrices
(Jordan blocks), repeated eigenvalues, matrices that need balancing (1e-10..1e10 rows), zero matrices, already triangular input,
nearly singular ones; NaN/inf input must terminate (NumPy raises LinAlgError before calling for non-finite input, but do not hang).
