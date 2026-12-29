//! Singular values and what they are used for: `svd`, `svd_s`, `svd_f` and `lstsq`.

use super::layout::{Layout, identity, sum_of_squares, value};
use super::{elements, for_each, have_memory, signal_failure};
use crate::lapack::gesdd::max_abs;
use crate::lapack::{SvdVectors, gelsd, gesdd};
use crate::scalar::Scalar;
use crate::view::Mat;
use core::ffi::c_int;
use rnp_math::Float;

/// `(m,n)->(p)`: singular values in descending order.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned. `p` must be `min(m, n)`.
pub unsafe fn svd<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let (m, n) = (dims[1] as usize, dims[2] as usize);
        let mut ok = true;
        if !have_memory::<T>(elements(m, n, 1)) {
            return ok;
        }
        let a_in = Layout::matrix(m, n, &steps[2..]);
        let s_out = Layout::vector(m.min(n), steps[4]);
        let mut a = vec![T::zero(); m * n];
        let a = Mat::packed(&mut a, m, n);
        let mut s = vec![T::Real::ZERO; m.min(n)];
        let none = Mat::packed(&mut [], 0, 0);
        for_each::<2>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                if gesdd(SvdVectors::None, a, &mut s, none, none).is_ok() {
                    s_out.write_slice(p[1], &s);
                } else {
                    ok = false;
                    s_out.write_nan::<T::Real>(p[1]);
                }
            }
        });
        ok
    });
}

/// `svd_wrapper` with singular vectors.
unsafe fn vectors<T: Scalar>(kind: SvdVectors, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let (m, n) = (dims[1] as usize, dims[2] as usize);
        let k = m.min(n);
        let (cols, rows) = if kind == SvdVectors::Full {
            (m, n)
        } else {
            (k, k)
        };
        let mut ok = true;
        // The factors, and as much work space.
        let size = |a: usize, b: usize| elements(a, b, 2);
        let count = size(m, cols)
            .zip(size(rows, n))
            .zip(size(m, n))
            .and_then(|((u, v), a)| u.checked_add(v)?.checked_add(a));
        if !have_memory::<T>(count) {
            return ok;
        }
        let core = &steps[4..];
        let a_in = Layout::matrix(m, n, core);
        let u_out = Layout::matrix(m, cols, &core[2..]);
        let s_out = Layout::vector(k, core[4]);
        let v_out = Layout::matrix(rows, n, &core[5..]);
        let mut a = vec![T::zero(); m * n];
        let mut u = vec![T::zero(); m * cols];
        let mut v = vec![T::zero(); rows * n];
        let a = Mat::packed(&mut a, m, n);
        let (u, v) = (Mat::packed(&mut u, m, cols), Mat::packed(&mut v, rows, n));
        let mut s = vec![T::Real::ZERO; k];
        for_each::<4>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                if gesdd(kind, a, &mut s, u, v).is_ok() {
                    if k == 0 {
                        // LAPACK leaves these uninitialized.
                        identity(u);
                        identity(v);
                    }
                    u_out.write(p[1], u);
                    s_out.write_slice(p[2], &s);
                    v_out.write(p[3], v);
                } else {
                    ok = false;
                    u_out.write_nan::<T>(p[1]);
                    s_out.write_nan::<T::Real>(p[2]);
                    v_out.write_nan::<T>(p[3]);
                }
            }
        });
        ok
    });
}

/// `(m,n)->(m,p),(p),(p,n)`: singular value decomposition without superfluous vectors.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned. `p` must be `min(m, n)`.
pub unsafe fn svd_s<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { vectors::<T>(SvdVectors::Thin, args, dims, steps) }
}

/// `(m,n)->(m,m),(p),(n,n)`: singular value decomposition with square unitary factors.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned. `p` must be `min(m, n)`.
pub unsafe fn svd_f<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { vectors::<T>(SvdVectors::Full, args, dims, steps) }
}

/// `(m,n),(m,nrhs),()->(n,nrhs),(nrhs),(),(p)`: least squares solutions of minimum norm,
/// given a relative threshold for singular values. The other outputs are the squared
/// norms of the residuals, which are NaN unless `A` has rank `n`, the rank, and the
/// singular values.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned. `p` must be `min(m, n)`.
pub unsafe fn lstsq<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let (m, n, nrhs) = (dims[1] as usize, dims[2] as usize, dims[3] as usize);
        let (k, ldb) = (m.min(n), m.max(n));
        let mut ok = true;
        let count = elements(m, n, 2)
            .zip(elements(ldb, nrhs, 2))
            .and_then(|(a, b)| a.checked_add(b)?.checked_add(nrhs));
        if !have_memory::<T>(count) {
            return ok;
        }
        let core = &steps[7..];
        let a_in = Layout::matrix(m, n, core);
        let b_in = Layout::matrix(m, nrhs, &core[2..]);
        let x_out = Layout::matrix(n, nrhs, &core[4..]);
        let resid_out = Layout::vector(nrhs, core[6]);
        let s_out = Layout::vector(k, core[7]);
        let mut a = vec![T::zero(); m * n];
        let mut b = vec![T::zero(); ldb * nrhs];
        let (a, b) = (Mat::packed(&mut a, m, n), Mat::packed(&mut b, ldb, nrhs));
        let mut s = vec![T::Real::ZERO; k];
        let mut resid = vec![T::Real::ZERO; nrhs];
        for_each::<7>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                b_in.read(p[1], b);
                let rank = p[5] as *mut c_int;
                // xGELSD returns early for an empty or all-zero matrix. Otherwise
                // xLALSD requires at least one right-hand side. Only a direct call
                // of this gufunc can get here with none. The public Python wrapper
                // supplies a temporary column and removes it from the result.
                let valid = nrhs != 0 || k == 0 || max_abs(a) == T::Real::ZERO;
                if valid && let Ok(r) = gelsd(a, b, &mut s, value(p[2])) {
                    x_out.write(p[3], b);
                    *rank = r as c_int;
                    s_out.write_slice(p[6], &s);
                    if m >= n && r == n {
                        for (j, sum) in resid.iter_mut().enumerate() {
                            *sum = sum_of_squares(b.col_at(n, j, m - n));
                        }
                        resid_out.write_slice(p[4], &resid);
                    } else {
                        resid_out.write_nan::<T::Real>(p[4]);
                    }
                } else {
                    ok = false;
                    x_out.write_nan::<T>(p[3]);
                    resid_out.write_nan::<T::Real>(p[4]);
                    *rank = -1;
                    s_out.write_nan::<T::Real>(p[6]);
                }
            }
        });
        ok
    });
}
