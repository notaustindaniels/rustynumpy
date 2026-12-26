//! What the QR algorithm does differently for real and for complex matrices.

use rustynumpy_math::blas::{BlasScalar, Mat};
use rustynumpy_math::{c64, c128, cmath};

use super::{qr_complex, qr_real, reorder, vectors_complex, vectors_real};

/// A scalar type with a nonsymmetric eigenvalue solver: `f32`, `f64`, `c64`, `c128`.
///
/// The methods are the steps in which the real algorithm, which keeps pairs of conjugate
/// eigenvalues together in blocks of 2 by 2, differs from the complex one. Matrices
/// passed to them follow the rules of [`crate::lapack`].
pub trait EigScalar: BlasScalar {
    /// The type of the eigenvalues: `c64` or `c128`.
    type Complex: BlasScalar<Real = Self::Real>;

    /// The principal square root, of a number that is not negative for real types.
    fn root(self) -> Self;

    /// [`super::lahqr`]
    #[doc(hidden)]
    unsafe fn lahqr(
        wantt: bool,
        h: Mat<Self>,
        ilo: usize,
        ihi: usize,
        w: &mut [Self::Complex],
        z: Option<Mat<Self>>,
    ) -> usize;

    /// [`super::laqr1`]
    #[doc(hidden)]
    unsafe fn laqr1(h: Mat<Self>, s1: Self::Complex, s2: Self::Complex, v: &mut [Self]);

    /// Bring shifts into an order in which `s[2 * i]` and `s[2 * i + 1]` are both
    /// real or conjugates of each other, starting from the end or from the
    /// beginning. Conjugates must be neighbours already.
    #[doc(hidden)]
    fn pair_shifts(s: &mut [Self::Complex], from_end: bool);

    /// Fill `w[ks..kbot]` with shifts that break a cycle.
    #[doc(hidden)]
    unsafe fn exceptional_shifts(
        h: Mat<Self>,
        ktop: usize,
        ks: usize,
        kbot: usize,
        w: &mut [Self::Complex],
    );

    /// The eigenvalues of a 2 by 2 matrix, for use as shifts.
    #[doc(hidden)]
    unsafe fn pair_eigenvalues(h: Mat<Self>) -> [Self::Complex; 2];

    /// The deflation test of [`super::laqr3`] for the Schur form `t` of the window, of
    /// which the first `infqr` columns are not reduced. Returns how many eigenvalues,
    /// all of them at the beginning, stay.
    #[doc(hidden)]
    unsafe fn deflate(
        t: Mat<Self>,
        v: Mat<Self>,
        spike: Self,
        infqr: usize,
        smlnum: Self::Real,
        w: &mut [Self::Complex],
    ) -> usize;

    /// [`super::trexc`]
    #[doc(hidden)]
    unsafe fn trexc(
        t: Mat<Self>,
        q: Option<Mat<Self>>,
        ifst: usize,
        ilst: usize,
    ) -> (usize, usize, usize);

    /// Order of the diagonal block of a Schur form that begins at `j`.
    #[doc(hidden)]
    unsafe fn block_order(t: Mat<Self>, j: usize) -> usize;

    /// Compute a right eigenvector of the Schur form `t` for the diagonal block at `j`, of any
    /// size. `x` is zero on entry; it has as many columns as the block. `norms` are
    /// those of the columns above the diagonal.
    #[doc(hidden)]
    unsafe fn solve_right(t: Mat<Self>, j: usize, norms: &mut [Self::Real], x: Mat<Self>);

    /// Compute a left eigenvector as [`EigScalar::solve_right`] does a right one.
    #[doc(hidden)]
    unsafe fn solve_left(t: Mat<Self>, j: usize, norms: &mut [Self::Real], x: Mat<Self>);

    /// Give the eigenvectors of a matrix length 1 and make the largest component
    /// of each one real.
    #[doc(hidden)]
    unsafe fn normalize(w: &[Self::Complex], v: Mat<Self>);
}

macro_rules! eig_scalar {
    ($t:ty, $complex:ty, $root:expr, $qr:ident, $vectors:ident, $trexc:ident, $order:expr,
     $normalize:expr) => {
        impl EigScalar for $t {
            type Complex = $complex;

            fn root(self) -> Self {
                $root(self)
            }
            unsafe fn lahqr(
                wantt: bool,
                h: Mat<Self>,
                ilo: usize,
                ihi: usize,
                w: &mut [$complex],
                z: Option<Mat<Self>>,
            ) -> usize {
                $qr::lahqr(wantt, h, ilo, ihi, w, z)
            }
            unsafe fn laqr1(h: Mat<Self>, s1: $complex, s2: $complex, v: &mut [Self]) {
                $qr::laqr1(h, s1, s2, v)
            }
            fn pair_shifts(s: &mut [$complex], from_end: bool) {
                $qr::pair_shifts(s, from_end)
            }
            unsafe fn exceptional_shifts(
                h: Mat<Self>,
                ktop: usize,
                ks: usize,
                kbot: usize,
                w: &mut [$complex],
            ) {
                $qr::exceptional_shifts(h, ktop, ks, kbot, w)
            }
            unsafe fn pair_eigenvalues(h: Mat<Self>) -> [$complex; 2] {
                $qr::pair_eigenvalues(h)
            }
            unsafe fn deflate(
                t: Mat<Self>,
                v: Mat<Self>,
                spike: Self,
                infqr: usize,
                smlnum: Self::Real,
                w: &mut [$complex],
            ) -> usize {
                $qr::deflate(t, v, spike, infqr, smlnum, w)
            }
            unsafe fn trexc(
                t: Mat<Self>,
                q: Option<Mat<Self>>,
                ifst: usize,
                ilst: usize,
            ) -> (usize, usize, usize) {
                reorder::$trexc(t, q, ifst, ilst)
            }
            unsafe fn block_order(t: Mat<Self>, j: usize) -> usize {
                $order(t, j)
            }
            unsafe fn solve_right(t: Mat<Self>, j: usize, norms: &mut [Self::Real], x: Mat<Self>) {
                $vectors::solve_right(t, j, norms, x)
            }
            unsafe fn solve_left(t: Mat<Self>, j: usize, norms: &mut [Self::Real], x: Mat<Self>) {
                $vectors::solve_left(t, j, norms, x)
            }
            unsafe fn normalize(w: &[$complex], v: Mat<Self>) {
                $normalize(w, v)
            }
        }
    };
}

macro_rules! eig_scalars {
    ($($real:ty, $complex:ty;)*) => {$(
        eig_scalar!(
            $real, $complex, <$real>::sqrt, qr_real, vectors_real, trexc_real,
            vectors_real::block_order, vectors_real::normalize
        );
        eig_scalar!(
            $complex, $complex, cmath::csqrt, qr_complex, vectors_complex, trexc_complex,
            |_, _| 1, |_, v| vectors_complex::normalize(v)
        );
    )*};
}

eig_scalars! { f32, c64; f64, c128; }
