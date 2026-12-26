//! Eigenvalues and eigenvectors of general square matrices (`linalg/lapack_lite/
//! f2c_{s,d,c,z}_lapack.c`: `?geev` and everything below it).
//!
//! [`geev`] is what `numpy.linalg.eig` and `eigvals` need; it is safe, and so are the
//! functions that work on numbers instead of matrices. The others are the steps:
//!
//! 1. [`gebal`] isolates eigenvalues and scales, [`gebak`] undoes that for eigenvectors.
//! 2. [`gehrd`] reduces to Hessenberg form, [`orghr`] and [`ormhr`] use its
//!    transformation.
//! 3. [`hseqr`] computes the Schur form with [`lahqr`] or, for more than [`NMIN`] rows,
//!    [`laqr0`], which needs [`laqr3`] and [`laqr5`]. They call [`trexc`].
//! 4. [`trevc`] computes eigenvectors of the Schur form.
//!
//! All functions are generic over [`EigScalar`]. Eigenvalues are always complex numbers;
//! those of a real matrix that are not real come in conjugate pairs, the one with the
//! positive imaginary part first. A real Schur form has blocks of 2 by 2 on the
//! diagonal for them, with equal diagonal elements and off-diagonal elements of opposite
//! sign.
//!
//! NumPy is compiled with a newer LAPACK than the one in `lapack_lite`. Where the two differ in
//! something visible, as the order of the eigenvalues, this is a port of the newer one.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo};

use crate::lapack::util::{lacpy, laset, prec};

mod balance;
mod geev;
mod hessenberg;
mod latrs;
mod multishift;
mod params;
mod qr_complex;
mod qr_real;
mod reflect;
mod reorder;
mod scalar;
mod small;
mod vectors;
mod vectors_complex;
mod vectors_real;

pub use balance::{Balancing, gebak, gebal};
pub use geev::{Geev, GeevError, geev, unpack_eigenvectors};
pub use hessenberg::{gehd2, gehrd, lahr2, orghr, ormhr};
pub use latrs::latrs;
pub use multishift::{laqr0, laqr3, laqr5};
pub use params::{NIBBLE, NMIN, shift_count, window_order};
pub use reorder::laexc;
pub use scalar::EigScalar;
pub use small::{Ln2, Schur2, laln2, lanv2, lasy2};
pub use vectors::{Select, trevc};

/// Compute the eigenvalues of the rows and columns `ilo..ihi` of the upper Hessenberg matrix
/// `h` with the QR algorithm for small matrices.
///
/// `h` is triangular outside of `ilo..ihi`. With `wantt`, `h` becomes the Schur form `T`;
/// otherwise its contents are lost. `z`, which may have any number of rows, is
/// multiplied from the right by the transformation `Q` with `h = Q * T * Q^H`. The eigenvalues
/// go to `w[ilo..ihi]`.
///
/// Returns 0, or `i > ilo` if the algorithm did not converge: `w[i..ihi]` is right then,
/// and `h` is a Hessenberg matrix similar to the original one if `wantt`. With a NaN or an
/// infinity in `h` it stops as well, usually in this way, but some of them end up in `w`.
///
/// As in the LAPACK that NumPy is compiled with, an exceptional shift is tried after
/// each 10 steps without convergence.
pub unsafe fn lahqr<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ilo: usize,
    ihi: usize,
    w: &mut [T::Complex],
    z: Option<Mat<T>>,
) -> usize {
    check(h, ilo, ihi, w, z);
    T::lahqr(wantt, h, ilo, ihi, w, z)
}

/// A multiple of the first column of `(h - s1) * (h - s2)` for a matrix `h` of order 2 or 3,
/// scaled so that nothing overflows. For a real `h`, the shifts are real or conjugates of each
/// other.
pub unsafe fn laqr1<T: EigScalar>(h: Mat<T>, s1: T::Complex, s2: T::Complex, v: &mut [T]) {
    let n = h.order();
    assert!((n == 2 || n == 3) && v.len() == n, "laqr1: the order must be 2 or 3");
    T::laqr1(h, s1, s2, v)
}

/// Move the eigenvalue in row `ifst` of the Schur form `t` to row `ilst` by exchanging
/// neighbours, and multiply `q` from the right by the transformation.
///
/// Returns `(ifst, ilst, info)`: the first rows of the diagonal block that was moved and
/// of the place where it is now. In a real matrix the target is changed by up to one row to
/// fit the blocks. `info` is 1 if two real blocks were too close to be exchanged; then
/// the block has stopped at `ilst`.
pub unsafe fn trexc<T: EigScalar>(
    t: Mat<T>,
    q: Option<Mat<T>>,
    ifst: usize,
    ilst: usize,
) -> (usize, usize, usize) {
    if let Some(q) = q {
        assert_eq!(q.cols(), t.order(), "trexc: columns of q");
    }
    T::trexc(t, q, ifst, ilst)
}

/// Compute the eigenvalues of the upper Hessenberg matrix `h`, all of them: `w` receives
/// also those outside of `ilo..ihi`, where `h` is triangular. See [`lahqr`] for the arguments
/// and the result. Elements below the subdiagonal are not read, but may be
/// overwritten.
///
/// The first `z` is often the `Q` of [`orghr`], or the identity.
pub unsafe fn hseqr<T: EigScalar>(
    wantt: bool,
    h: Mat<T>,
    ilo: usize,
    ihi: usize,
    w: &mut [T::Complex],
    z: Option<Mat<T>>,
) -> usize {
    /// Order of the matrix that [`laqr0`] is given instead of a tiny one.
    const NL: usize = 49;
    check(h, ilo, ihi, w, z);
    let n = h.order();
    if n == 0 {
        return 0;
    }
    for i in (0..ilo).chain(ihi..n) {
        w[i] = to_complex(h.at(i, i));
    }
    if ilo + 1 == ihi {
        w[ilo] = to_complex(h.at(ilo, ilo));
        return 0;
    }
    let mut info;
    if n > NMIN {
        info = laqr0(wantt, h, ilo, ihi, w, z, true);
    } else {
        info = T::lahqr(wantt, h, ilo, ihi, w, z);
        if info > 0 {
            // This is rare, and laqr0 may succeed.
            let kbot = info;
            if n >= NL {
                info = laqr0(wantt, h, ilo, kbot, w, z, true);
            } else {
                // It needs a larger matrix.
                let mut large = vec![T::ZERO; NL * NL];
                let large = Mat::from_slice(&mut large, NL, NL, NL);
                clear_trash(h);
                lacpy(None, h, large.sub(0, 0, n, n));
                let mut wl = [T::Complex::ZERO; NL];
                wl[..n].copy_from_slice(w);
                // Its transformation affects only the first columns.
                let mut zl = Vec::new();
                let zl = z.map(|z| {
                    zl.resize(z.rows() * NL, T::ZERO);
                    let zl = Mat::from_slice(&mut zl, z.rows(), NL, z.rows());
                    zl.sub(0, 0, z.rows(), n).copy_from(z);
                    zl
                });
                info = laqr0(wantt, large, ilo, kbot, &mut wl, zl, true);
                w.copy_from_slice(&wl[..n]);
                if let (Some(z), Some(zl)) = (z, zl) {
                    z.copy_from(zl.sub(0, 0, z.rows(), n));
                }
                if wantt || info != 0 {
                    lacpy(None, large.sub(0, 0, n, n), h);
                }
            }
        }
    }
    if wantt || info != 0 {
        clear_trash(h);
    }
    info
}

fn to_complex<T: EigScalar>(v: T) -> T::Complex {
    T::Complex::from_parts(v.real(), v.imag())
}

/// `by * v` with the signs that zeros get in compiled Fortran: the real number becomes a complex
/// one first. The sign of a zero can decide about that of a reflector, and then about the
/// eigenvectors of a sparse matrix and the order of its eigenvalues.
#[inline(always)]
fn times_real<T: BlasScalar>(v: T, by: T::Real) -> T {
    let (re, im, zero) = (v.real(), v.imag(), T::Real::ZERO);
    T::from_parts(by * re - zero * im, by * im + zero * re)
}

/// `v / by` for a positive number, with the signs of zeros as in [`times_real`]: this is what
/// is left of Smith's algorithm.
#[inline(always)]
fn divide_real<T: BlasScalar>(v: T, by: T::Real) -> T {
    let (re, im, zero) = (v.real(), v.imag(), T::Real::ZERO);
    T::from_parts((re + im * zero) / by, (im - re * zero) / by)
}

fn check<T: EigScalar>(h: Mat<T>, ilo: usize, ihi: usize, w: &[T::Complex], z: Option<Mat<T>>) {
    let n = h.order();
    assert!(ihi <= n && (ilo < ihi || n == 0), "no such rows: {ilo}..{ihi} of {n}");
    assert_eq!(w.len(), n, "number of eigenvalues");
    if let Some(z) = z {
        assert_eq!(z.cols(), n, "columns of z");
    }
}

/// Set everything below the subdiagonal to zero.
unsafe fn clear_trash<T: BlasScalar>(h: Mat<T>) {
    let n = h.order();
    if n > 2 {
        laset(Some(Uplo::Lower), T::ZERO, T::ZERO, h.sub(2, 0, n - 2, n - 2));
    }
}

/// Set the two elements below the subdiagonal to zero in the columns of `ilo..ihi`.
unsafe fn clear_below_subdiagonal<T: BlasScalar>(h: Mat<T>, ilo: usize, ihi: usize) {
    for j in ilo..ihi {
        for i in j + 2..(j + 4).min(ihi) {
            h.set(i, j, T::ZERO);
        }
    }
}

/// Whether `h(k, k - 1)` is negligible in the active block `ilo..ihi`.
unsafe fn subdiagonal_is_small<T: BlasScalar>(
    h: Mat<T>,
    k: usize,
    ilo: usize,
    ihi: usize,
    smlnum: T::Real,
) -> bool {
    let sub = h.at(k, k - 1).abs1();
    if sub <= smlnum {
        return true;
    }
    let mut tst = h.at(k - 1, k - 1).abs1() + h.at(k, k).abs1();
    if tst == T::Real::ZERO {
        if k >= ilo + 2 {
            tst += h.at(k - 1, k - 2).abs1();
        }
        if k + 1 < ihi {
            tst += h.at(k + 1, k).abs1();
        }
    }
    let ulp = prec::<T::Real>();
    sub <= ulp * tst && {
        let (size, bound) = coupling(h, k);
        size <= RealScalar::max(smlnum, ulp * bound)
    }
}

/// The criterion of Ahues and Tisseur looks at the whole 2 by 2 block: `h(k, k - 1)` is
/// negligible if the first number is not larger than the second one times the
/// rounding unit.
unsafe fn coupling<T: BlasScalar>(h: Mat<T>, k: usize) -> (T::Real, T::Real) {
    let (lower, upper) = (h.at(k, k - 1).abs1(), h.at(k - 1, k).abs1());
    let (last, difference) = (h.at(k, k).abs1(), (h.at(k - 1, k - 1) - h.at(k, k)).abs1());
    let (ab, ba) = (RealScalar::max(lower, upper), RealScalar::min(lower, upper));
    let (aa, bb) = (RealScalar::max(last, difference), RealScalar::min(last, difference));
    let s = aa + ab;
    (ba * (ab / s), bb * (aa / s))
}
