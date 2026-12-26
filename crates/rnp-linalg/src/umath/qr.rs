//! QR decomposition: `qr_r_raw`, `qr_reduced` and `qr_complete`.

use super::layout::Layout;
use super::{elements, for_each, have_memory, signal_failure};
use crate::lapack::{geqrf, orgqr};
use crate::scalar::Scalar;
use crate::view::Mat;

/// `(m,n)->(p)`: replaces the *input* by `R` in the upper triangle and Householder
/// vectors below, and returns the factors of the reflections.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned; this includes writing to the input. `p` must be `min(m, n)`.
pub unsafe fn qr_r_raw<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let (m, n) = (dims[1] as usize, dims[2] as usize);
        if !have_memory::<T>(elements(m, n, 1)) {
            return true;
        }
        let layout = Layout::matrix(m, n, &steps[2..]);
        let tau_out = Layout::vector(m.min(n), steps[4]);
        let mut a = vec![T::zero(); m * n];
        let a = Mat::packed(&mut a, m, n);
        let mut tau = vec![T::zero(); m.min(n)];
        for_each::<2>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                layout.read(p[0], a);
                geqrf(a, &mut tau);
                layout.write(p[0], a);
                tau_out.write_slice(p[1], &tau);
            }
        });
        true
    });
}

/// Computes the first `cols` columns of `Q` from the output of [`qr_r_raw`].
unsafe fn generate<T: Scalar>(cols: usize, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let (m, n) = (dims[1] as usize, dims[2] as usize);
        let k = m.min(n);
        if !have_memory::<T>(elements(m, cols, 1)) {
            return true;
        }
        let core = &steps[3..];
        let v_in = Layout::matrix(m, n, core).columns(k);
        let tau_in = Layout::vector(k, core[2]);
        let q_out = Layout::matrix(m, cols, &core[3..]);
        let mut q = vec![T::zero(); m * cols];
        let q = Mat::packed(&mut q, m, cols);
        let mut tau = vec![T::zero(); k];
        for_each::<3>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                v_in.read(p[0], q);
                tau_in.read_slice(p[1], &mut tau);
                orgqr(q, &tau);
                q_out.write(p[2], q);
            }
        });
        true
    });
}

/// `(m,n),(k)->(m,k)`: the first `min(m, n)` columns of `Q` from the output of
/// [`qr_r_raw`].
///
/// If `k` is not `min(m, n)`, which NumPy does not check, fails without reading or
/// writing out of bounds.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn qr_reduced<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (m, n, k) = (dims[1] as usize, dims[2] as usize, dims[3] as usize);
    if k != m.min(n) {
        let q_out = Layout::matrix(m, k, &steps[6..]);
        return signal_failure(|| {
            // SAFETY: the caller vouches for the operands.
            for_each::<3>(args, dims[0], steps, |p| unsafe {
                q_out.write_nan::<T>(p[2])
            });
            false
        });
    }
    // SAFETY: forwarded.
    unsafe { generate::<T>(k, args, dims, steps) }
}

/// `(m,n),(n)->(m,m)`: all of `Q` from the output of [`qr_r_raw`].
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn qr_complete<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { generate::<T>(dims[1] as usize, args, dims, steps) }
}
