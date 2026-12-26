# K-eig-gen: notes of its authors

use rustynumpy_linalg::lapack::eig_general::*;
trait EigScalar: BlasScalar { type Complex; fn root(self) -> Self; .. }   // f32, f64, c64, c128

// Safe entry points
fn geev<T: EigScalar>(n: usize, a: &mut [T], want_left: bool, want_right: bool) -> Result<Geev<T>, GeevError<T::Complex>>
  // a: n*n elements by columns, overwritten. Panics if a.len() != n*n. n == 0 is fine.
struct Geev<T> { w: Vec<T::Complex>, vl: Vec<T>, vr: Vec<T> }
  // w: always complex; wr/wi are its re/im. A conjugate pair of a real matrix is adjacent, positive imaginary part first.
  // vl, vr: by columns in LAPACK's packed form (real T: columns re, im for a pair); empty if not wanted.
  // Each vector has 2-norm 1 and a real component of largest modulus.
  .left_vectors() / .right_vectors() -> Vec<T::Complex>       // unpacked, by columns
struct GeevError<C> { info: isize, w: Vec<C> }
  // info > 0: QR did not converge; w[info..] and the isolated ones at the start are right.
  // info == GeevError::NOT_FINITE (-4): NaN or infinity in a; all w are NaN.
fn unpack_eigenvectors<T: EigScalar>(w: &[T::Complex], v: &[T]) -> Vec<T::Complex>   // v may be empty

numpy.linalg.eig / eigvals: a real matrix gives a real result if all imaginary parts of w are zero; that decision, the check for
finite input and the LinAlgError texts belong to the caller. np.linalg computes float32/complex64 in double precision and rounds.

// Steps: unsafe fn on math::blas::Mat views. Row and column indices are 0-based and half-open: ilo..ihi.
gebal(permute, scale, a) -> Balancing<R> { ilo, ihi, exchanged, scale }
gebak(&balancing, Side, v)
gehd2(a, ilo, ihi, tau, &mut work); lahr2(k, a, tau, t, y)
gehrd(a, ilo, ihi, tau)                      // tau.len() == n - 1
orghr(a, ilo, ihi, &tau)
ormhr(side, trans, ilo, ihi, a, &tau, c)
hseqr(wantt, h, ilo, ihi, &mut w, z: Option<Mat>) -> usize       // 0, or i: w[i..ihi] is right
lahqr(wantt, h, ilo, ihi, &mut w, z) -> usize
laqr0(wantt, h, ilo, ihi, &mut w, z, recursive) -> usize         // recursive = false is laqr4
laqr1(h, s1, s2, &mut v)
laqr3(wantt, h, ktop, kbot, nw, z, &mut w, recursive) -> (ns, nd)   // recursive = false is laqr2
laqr5(wantt, h, ktop, kbot, &mut shifts, z)
trexc(t, q: Option<Mat>, ifst, ilst) -> (ifst, ilst, info)
laexc(t, q, j1, n1, n2) -> usize             // real types only
trevc(Select::{All, BackTransform, Some(&[bool])}, t, left: Option<Mat>, right: Option<Mat>) -> usize   // columns used
latrs(uplo, trans, diag, a, x: Vector, &mut cnorm, have_norms) -> scale

// Safe functions on numbers
lanv2(a, b, c, d) -> Schur2 { t: [[R; 2]; 2] rows, rt1: (re, im), rt2, cs, sn }
laln2(trans, na, complex, smin, a: [R; 4] by columns, b, wr, wi) -> Ln2 { x, scale, xnorm, perturbed }
lasy2(n1, n2, tl, tr, b) -> (x, scale, xnorm, perturbed)
shift_count(nh), window_order(nh); constants NMIN = 75, NIBBLE = 14

Speed: cargo run --release -p rustynumpy-linalg --example bench_geev [threads] [filter] [size]

Known gaps (missing):
- Nothing of the package text is missing. The entries below are differences or limits.
- Signs of real eigenvectors: the golden test demands NumPy's signs for f64 on CPUs with AVX2/FMA (level v3 and up). For f32, and for f64 at level base, it accepts either sign, because one QR step more or less flips them; NumPy's own signs also change with the OpenBLAS kernel.
- Complex eigenvectors, and those of conjugate pairs, are not compared with NumPy when two components are equally large to within 1e-3, since rounding decides which one is made real. Vectors of badly conditioned eigenvalues (sensitivity above 1e3) are not compared either. The definition A v = lambda v is checked by the property tests.
- Eigenvalue order is compared with NumPy only for the matrices where it is deterministic; the others are compared as sets with limits scaled by the condition numbers.
- Input with a NaN or infinity always gives info = -4 (NOT_FINITE). LAPACK may return garbage without an error for infinities; numpy.linalg rejects such input before.
- lasy2 has no transposed or additive variant, laln2 has no ca, d1, d2 factors, and laqr5 has no kacc22 modes: geev does not use them.
- Golden matrices above n = 160 and property matrices above n = 150 run only in optimised builds (--profile fastrel).

Changed later:
No signatures changed. laln2 and lasy2 now panic for orders other than 1 and 2 in release builds too. rustynumpy_math::blas::scal returns at once for alpha == 1 and gives zeros the signs OpenBLAS gives them when one part of a complex alpha is zero. New golden file crates/linalg/tests/golden/lapack_multishift.jsonl.gz (243 KiB), made by tools/golden/gen_lapack_multishift.py.

Known gaps (remaining):
- For small matrices of integers or of 0 and 1, often singular or with multiple eigenvalues, eigenvector signs can still differ from NumPy's, and in rare cases the eigenvalue order: about 11 % of random complex and 2 % of random real 3 by 3 matrices with entries -1, 0, 1. All 625 real 2 by 2 cases agree; 55 of 2401 complex ones differ. The cause seems to be last-bit rounding in the gemv/ger/gemm kernels below gehrd: OpenBLAS's SkylakeX kernel computes complex axpy/ger as y + fms(..), ours as two chained fma. OpenBLAS's own cores also differ from each other here (6 % of the real and 2 % of the complex 3 by 3 cases, Haswell against SkylakeX). Copying the SkylakeX rounding would be work in the K-blas kernels, not in this package. Residuals are as small as LAPACK's.
- scal with alpha exactly zero gives zeros of another sign than OpenBLAS in some cases. I found no use of it in this package and left it alone.
- Elements close to the largest finite number: in a few cases one side returns inf or NaN and the other does not, in both directions. info never differed.
- properties::multishift_algorithm and the golden tests were not run under Miri, only 7 of the property tests.
- full has moved on since my merge. The new commits do not touch crates/linalg or crates/math, and a trial merge has no conflicts, but I did not run the tests on that newer state.
