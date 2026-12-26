//! The driver (`f2c_{s,d,c,z}_lapack.c`: `?geev`; `linalg/umath_linalg.cpp`:
//! `mk_geev_complex_eigenvectors`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Uplo};

use super::{EigScalar, Select, gebak, gebal, gehrd, hseqr, orghr, trevc};
use crate::lapack::util::{Kind, Norm, lacpy, lange, lascl, prec, safmin};

/// Eigenvalues and eigenvectors of a square matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct Geev<T: EigScalar> {
    /// The eigenvalues. For real matrices, conjugate pairs are next to each other, the
    /// one with the positive imaginary part first; `re` and `im` are LAPACK's `wr` and `wi`.
    pub w: Vec<T::Complex>,
    /// Left eigenvectors `u`, `u^H * a = lambda * u^H`, by columns, in LAPACK's packed form, or
    /// empty if not wanted.
    pub vl: Vec<T>,
    /// Right eigenvectors `v`, `a * v = lambda * v`, by columns, in LAPACK's packed form,
    /// or empty if not wanted.
    pub vr: Vec<T>,
}

impl<T: EigScalar> Geev<T> {
    /// The left eigenvectors as complex numbers, by columns.
    pub fn left_vectors(&self) -> Vec<T::Complex> {
        unpack_eigenvectors(&self.w, &self.vl)
    }
    /// The right eigenvectors as complex numbers, by columns.
    pub fn right_vectors(&self) -> Vec<T::Complex> {
        unpack_eigenvectors(&self.w, &self.vr)
    }
}

/// [`geev`] has found no or not all eigenvalues.
#[derive(Clone, Debug, PartialEq)]
pub struct GeevError<C> {
    /// If positive, the QR algorithm did not converge. [`GeevError::NOT_FINITE`] if the
    /// matrix contains a NaN or an infinity.
    pub info: isize,
    /// The eigenvalues. Those from `info` on are right if `info` is positive, and so are the
    /// first ones as far as they could be isolated by permutations; no others.
    pub w: Vec<C>,
}

impl<C> GeevError<C> {
    /// The `info` of LAPACK for a matrix with a NaN. For one with an infinity LAPACK may also
    /// return NaNs and garbage, without an error; `numpy.linalg` passes neither to it.
    pub const NOT_FINITE: isize = -4;
}

/// Compute the eigenvalues and, if wanted, the left and right eigenvectors of the `n` by `n`
/// matrix `a`, which is stored by columns without gaps and is overwritten.
///
/// Each vector has the Euclidean norm 1 and a real component of largest modulus. The packed
/// form of the eigenvectors of a real matrix is one column for a real eigenvalue, and two
/// for a conjugate pair: the real and the imaginary part of the first one of them. See
/// [`unpack_eigenvectors`].
///
/// # Panics
///
/// If `a` does not have `n * n` elements.
pub fn geev<T: EigScalar>(
    n: usize,
    a: &mut [T],
    want_left: bool,
    want_right: bool,
) -> Result<Geev<T>, GeevError<T::Complex>> {
    assert_eq!(Some(a.len()), n.checked_mul(n), "geev: the matrix must have n * n elements");
    let mut w = vec![T::Complex::ZERO; n];
    let mut vl = vec![T::ZERO; if want_left { a.len() } else { 0 }];
    let mut vr = vec![T::ZERO; if want_right { a.len() } else { 0 }];
    if n == 0 {
        return Ok(Geev { w, vl, vr });
    }
    let view = |v: &mut Vec<T>| (!v.is_empty()).then(|| Mat::from_slice(v, n, n, n));
    let (left, right) = (view(&mut vl), view(&mut vr));
    let a = Mat::from_slice(a, n, n, n);
    // SAFETY: the views belong to different buffers of n * n elements each, which nothing else
    // uses while they do.
    let info = unsafe { compute(a, &mut w, left, right) };
    if info == 0 { Ok(Geev { w, vl, vr }) } else { Err(GeevError { info, w }) }
}

unsafe fn compute<T: EigScalar>(
    a: Mat<T>,
    w: &mut [T::Complex],
    left: Option<Mat<T>>,
    right: Option<Mat<T>>,
) -> isize {
    let n = a.order();
    let zero = T::Real::ZERO;
    let smlnum = safmin::<T::Real>().sqrt() / prec();
    let bignum = T::Real::ONE / smlnum;
    // Scale if the largest element is not in a safe range.
    let mut anrm = lange(Norm::Max, a);
    if !anrm.is_finite() {
        if (0..n).any(|j| (0..n).any(|i| !a.at(i, j).is_finite())) {
            w.fill(T::Complex::from_parts(T::Real::NAN, zero));
            return GeevError::<T::Complex>::NOT_FINITE;
        }
        // The modulus of a complex number can overflow. LAPACK returns NaNs then.
        anrm = T::Real::MAX;
    }
    let cscale = if anrm > zero && anrm < smlnum {
        Some(smlnum)
    } else if anrm > bignum {
        Some(bignum)
    } else {
        None
    };
    if let Some(cscale) = cscale {
        lascl(Kind::General, anrm, cscale, a);
    }
    let balancing = gebal(true, true, a);
    let (ilo, ihi) = (balancing.ilo, balancing.ihi);
    let mut tau = vec![T::ZERO; n - 1];
    gehrd(a, ilo, ihi, &mut tau);
    let vectors = left.or(right);
    if let Some(q) = vectors {
        lacpy(Some(Uplo::Lower), a, q);
        orghr(q, ilo, ihi, &tau);
    }
    let info = hseqr(vectors.is_some(), a, ilo, ihi, w, vectors);
    if info == 0 && vectors.is_some() {
        if let (Some(left), Some(right)) = (left, right) {
            right.copy_from(left);
        }
        trevc(Select::BackTransform, a, left, right);
        for (side, v) in [(Side::Left, left), (Side::Right, right)] {
            if let Some(v) = v {
                gebak(&balancing, side, v);
                T::normalize(w, v);
            }
        }
    }
    if let Some(cscale) = cscale {
        let mut undo = |from: usize, to: usize| {
            let w = &mut w[from..to];
            let (m, ld) = (w.len(), w.len().max(1));
            lascl(Kind::General, cscale, anrm, Mat::from_slice(w, m, 1, ld));
        };
        undo(info, n);
        if info > 0 {
            undo(0, ilo);
        }
    }
    info as isize
}

/// Turn the eigenvectors `v` of [`geev`], stored by columns, into complex numbers. `w` has
/// the eigenvalues: two columns that belong to a conjugate pair of a real matrix become
/// `re + i * im` and `re - i * im`. Vectors of complex matrices are complete already.
///
/// # Panics
///
/// If `v` has another number of elements than 0 or that of a square matrix.
pub fn unpack_eigenvectors<T: EigScalar>(w: &[T::Complex], v: &[T]) -> Vec<T::Complex> {
    let n = w.len();
    assert!(v.is_empty() || Some(v.len()) == n.checked_mul(n), "size of the eigenvectors");
    let convert = |v: &T| T::Complex::from_parts(v.real(), v.imag());
    let mut out: Vec<_> = v.iter().map(convert).collect();
    if T::IS_COMPLEX || v.is_empty() {
        return out;
    }
    let mut i = 0;
    while i < n {
        if w[i].imag() == T::Real::ZERO || i + 1 == n {
            i += 1;
            continue;
        }
        let (first, second) = out[i * n..(i + 2) * n].split_at_mut(n);
        for (x, y) in first.iter_mut().zip(second) {
            let (re, im) = (x.real(), y.real());
            *x = T::Complex::from_parts(re, im);
            *y = T::Complex::from_parts(re, -im);
        }
        i += 2;
    }
    out
}
