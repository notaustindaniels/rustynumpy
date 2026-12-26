//! Eigenvalues and eigenvectors: `eigh`, `eigvalsh`, `eig` and `eigvals`.

use super::layout::Layout;
use super::{elements, for_each, have_memory, signal_failure};
use crate::blas::Uplo;
use crate::lapack::{geev, heevd};
use crate::scalar::{Real, Scalar};
use crate::view::Mat;
use rnp_math::{Complex, Float};

/// `eigh_wrapper`, where `N` is the number of operands: 3 with eigenvectors, else 2.
unsafe fn hermitian<T: Scalar, const N: usize>(
    uplo: Uplo,
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    signal_failure(|| {
        let n = dims[1] as usize;
        let mut ok = true;
        if !have_memory::<T>(elements(n, n, if N == 3 { 3 } else { 1 })) {
            return ok;
        }
        let core = &steps[N..];
        let a_in = Layout::matrix(n, n, core);
        let w_out = Layout::vector(n, core[2]);
        let v_out = (N == 3).then(|| Layout::matrix(n, n, &core[3..]));
        let mut a = vec![T::zero(); n * n];
        let a = Mat::packed(&mut a, n, n);
        let mut w = vec![T::Real::ZERO; n];
        for_each::<N>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                if heevd(v_out.is_some(), uplo, a, &mut w).is_ok() {
                    w_out.write_slice(p[1], &w);
                    if let Some(v_out) = v_out {
                        v_out.write(p[2], a);
                    }
                } else {
                    ok = false;
                    w_out.write_nan::<T::Real>(p[1]);
                    if let Some(v_out) = v_out {
                        v_out.write_nan::<T>(p[2]);
                    }
                }
            }
        });
        ok
    });
}

/// `(m,m)->(m),(m,m)`: eigenvalues and eigenvectors of Hermitian matrices, of which only
/// the lower triangle is used.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eigh_lo<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { hermitian::<T, 3>(Uplo::Lower, args, dims, steps) }
}

/// `(m,m)->(m),(m,m)`: eigenvalues and eigenvectors of Hermitian matrices, of which only
/// the upper triangle is used.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eigh_up<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { hermitian::<T, 3>(Uplo::Upper, args, dims, steps) }
}

/// `(m,m)->(m)`: eigenvalues of Hermitian matrices, of which only the lower triangle is
/// used.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eigvalsh_lo<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { hermitian::<T, 2>(Uplo::Lower, args, dims, steps) }
}

/// `(m,m)->(m)`: eigenvalues of Hermitian matrices, of which only the upper triangle is
/// used.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eigvalsh_up<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { hermitian::<T, 2>(Uplo::Upper, args, dims, steps) }
}

/// `eig_wrapper`, where `N` is the number of operands: 3 with eigenvectors, else 2.
unsafe fn general<T, R, const N: usize>(args: &[*mut u8], dims: &[isize], steps: &[isize])
where
    T: Scalar<Real = R>,
    R: Real,
    Complex<R>: Scalar<Real = R>,
{
    signal_failure(|| {
        let n = dims[1] as usize;
        let mut ok = true;
        if !have_memory::<Complex<R>>(elements(n, n, if N == 3 { 3 } else { 1 })) {
            return ok;
        }
        let core = &steps[N..];
        let a_in = Layout::matrix(n, n, core);
        let w_out = Layout::vector(n, core[2]);
        let v_out = (N == 3).then(|| Layout::matrix(n, n, &core[3..]));
        let zero = Complex {
            re: R::ZERO,
            im: R::ZERO,
        };
        let mut a = vec![T::zero(); n * n];
        let a = Mat::packed(&mut a, n, n);
        let mut w = vec![zero; n];
        let mut v = vec![zero; if N == 3 { n * n } else { 0 }];
        let v = (N == 3).then(|| Mat::packed(&mut v, n, n));
        for_each::<N>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                if geev(a, &mut w, v).is_ok() {
                    w_out.write_slice(p[1], &w);
                    if let (Some(v_out), Some(v)) = (v_out, v) {
                        v_out.write(p[2], v);
                    }
                } else {
                    ok = false;
                    w_out.write_nan::<Complex<R>>(p[1]);
                    if let Some(v_out) = v_out {
                        v_out.write_nan::<Complex<R>>(p[2]);
                    }
                }
            }
        });
        ok
    });
}

/// `(m,m)->(m),(m,m)`: eigenvalues and right eigenvectors, which are always complex.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eig<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize])
where
    Complex<T::Real>: Scalar<Real = T::Real>,
{
    // SAFETY: forwarded.
    unsafe { general::<T, T::Real, 3>(args, dims, steps) }
}

/// `(m,m)->(m)`: eigenvalues, which are always complex.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn eigvals<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize])
where
    Complex<T::Real>: Scalar<Real = T::Real>,
{
    // SAFETY: forwarded.
    unsafe { general::<T, T::Real, 2>(args, dims, steps) }
}
