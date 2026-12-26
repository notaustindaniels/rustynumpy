# K-eig-sym: notes of its authors

use rustynumpy_linalg::lapack::eig_symmetric::*;   // T: BlasScalar = f32, f64, c64, c128

// Safe driver. `a` is n*n, column-major. Only the triangle `uplo` and the real parts of the diagonal are read.
// With want_vectors, column j of `a` becomes the eigenvector of eigenvalue j; otherwise the triangle is destroyed.
// Eigenvalues are ascending. Err(info), info != 0: not converged (some NaN inputs; others give Ok with NaN, as NumPy).
// n = 0 gives an empty vector. Panics if a.len() != n*n.
pub fn syevd<T>(n: usize, a: &mut [T], uplo: Uplo, want_vectors: bool) -> Result<Vec<T::Real>, usize>;

// Same on a view with any strides; w.len() == n; returns info.
pub unsafe fn syevd_view<T>(a: Mat<T>, uplo: Uplo, want_vectors: bool, w: &mut [T::Real]) -> usize;

pub enum Compz { None, Vectors, Identity }   // LAPACK 'N', 'V', 'I'

// Tridiagonal problem: d has n elements, e has n-1; d receives ascending eigenvalues, e is destroyed; returns info.
// Vectors: z (any number of rows, n columns) is multiplied by the eigenvectors from the right.
// Identity: z (n x n) receives them. None: z is not used.
pub fn sterf<R>(d: &mut [R], e: &mut [R]) -> usize;
pub unsafe fn steqr<T>(compz: Compz, d: &mut [T::Real], e: &mut [T::Real], z: Mat<T>) -> usize;
pub unsafe fn stedc<T>(compz: Compz, d: &mut [T::Real], e: &mut [T::Real], z: Mat<T>) -> usize;

// Reduction to tridiagonal form. d: n; e, tau: n-1. Reflectors stay in the triangle of a.
pub unsafe fn sytd2<T>(uplo, a: Mat<T>, d: &mut [T::Real], e: &mut [T::Real], tau: &mut [T]);
pub unsafe fn sytrd<T>(uplo, a: Mat<T>, d: &mut [T::Real], e: &mut [T::Real], tau: &mut [T]);
pub unsafe fn latrd<T>(uplo, a: Mat<T>, e: &mut [T::Real], tau: &mut [T], w: Mat<T>);   // nb = w.cols()
// Multiply c by the Q of sytrd or its (conjugate) transpose.
pub unsafe fn ormtr<T>(side: Side, uplo: Uplo, trans: Trans, a: Mat<T>, tau: &[T], c: Mat<T>);

pub unsafe fn lacrm<T>(a: Mat<T>, b: Mat<T::Real>, c: Mat<T>);   // c = a * b with a real b

// Secular equation; indices are 0-based; the last usize is info.
pub fn laed4<R>(i: usize, d: &[R], z: &[R], delta: &mut [R], rho: R) -> (R, usize);
pub fn laed5<R>(i: usize, d: [R; 2], z: [R; 2], rho: R) -> (R, [R; 2]);
pub fn laed6<R>(refine: bool, right: bool, rho: R, d: [R; 3], z: [R; 3], finit: R) -> (R, usize);

// For callers in numpy.linalg:
// * np.linalg.eigh and eigvalsh compute float32/complex64 in double precision and cast back (gufunc signature 'd->dd',
//   'D->dD'). Convert to f64/c128 first to get their results; the f32/c64 versions match the gufunc loops 'f->ff', 'F->fF'.
// * On Err the gufunc fills its outputs with NaN and sets the invalid flag, which np.linalg turns into LinAlgError.

Known gaps (missing):
- steqr with Compz::None and NaN input: the shared helper `lasrt` puts NaN at the end, while LAPACK leaves it anywhere. eigh and eigvalsh never take this path.
- Single precision eigenvector signs are not guaranteed to equal NumPy's kernels: NumPy's own signs change with input changes of one rounding unit there, so the tests compare f32/c64 vectors up to sign.
- stedc with Compz::Vectors and n = 1 leaves z unchanged; the compiled library overwrites z with 1. Neither eigh nor eigvalsh calls it that way.

Changed later:
No signatures changed. Behaviour of the shared function lapack::util::lasrt: with NaN in the input the result is what LAPACK leaves (not sorted, NaN anywhere) instead of NaN at the end. k_lapack's test sorting_with_nan, which asserted the old behaviour, was replaced by golden records from the library. Shared fixes outside the package's own files: crates/linalg/src/lapack/util.rs (lasrt), crates/linalg/tests/k_lapack/{golden_util,properties}.rs, tools/golden/gen_lapack_util.py and its golden file.

Known gaps (remaining):
- Eigenvector signs can still differ from NumPy where an element of the tridiagonal matrix is zero up to rounding (small integer matrices, sparse or strongly graded ones). NumPy itself does this between CPUs. In 1204 random integer matrices per size (lower triangle), signs differed from NumPy on this machine (SkylakeX kernels) as follows, port against NumPy with Haswell kernels: n=3: 108 / 37, n=4: 54 / 102, n=5: 125 / 144, n=8: 88 / 93. At n=3 the port differs more often, because OpenBLAS's SkylakeX symv rounds differently from the one in the math crate. I did not change that shared kernel. In single precision, signs differed in about 1 to 2 % of the well-separated columns of my fuzz matrices.
- stedc called directly with infinities in the tridiagonal matrix, n > 25: in some cases LAPACK fails and the port returns info = 0 with NaN (it depends on how OpenBLAS's idamax treats NaN). eigh did not show it in 27000 random matrices with NaN/inf.
- eigh of complex matrices with NaN and n = 40 (the only size above 32 in that fuzz): the set of NaN elements in the eigenvectors can differ slightly from NumPy (e.g. one row more). The cause is probably 0 * NaN in the blocked back-transformation; I did not track it down. Eigenvalues and Ok/Err agree.
- Inherited from LAPACK: ssterf can lose accuracy. NumPy's complex64 eigvalsh was off by up to 0.019 for two sparse matrices (n = 24 and 26). The port was accurate for these two, but its sterf gives the same values as the library for the same tridiagonal input, so it must be expected to fail the same way for others.
- stedc with Compz::Vectors and n = 1 leaves z unchanged, while the library writes a 1. Neither eigh nor eigvalsh calls it that way.
- Speed was measured while the machine was busy (load about 10), so ratios are rough. Before the sign fix, one thread, port / NumPy in ms: f64 n=500 values 10.7 / 17.4, vectors 41.7 / 23.7; f64 n=1000 values 192 / 148, vectors 404 / 408; c128 n=1000 values 385 / 455, vectors 548 / 2043. f32 n=1000 values were 88 / 44. n = 3 to 30 is equal or faster. With 4 threads NumPy's numbers were too disturbed to compare.
- Branch 'full' advanced again after my last merge (tools/fuzz and docs/TESTING.md differ); I did not merge that.
