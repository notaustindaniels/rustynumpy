//! Linear systems: `solve`, `solve1`, `inv`, and the Cholesky decomposition.

use super::layout::{Layout, identity};
use super::{elements, for_each, have_memory, signal_failure};
use crate::blas::Uplo;
use crate::lapack::{gesv, potrf};
use crate::scalar::Scalar;
use crate::view::Mat;

/// Solves `A * X = B`, where `B` is an operand with the given layout, or the identity
/// matrix. The solution is the last operand.
unsafe fn solve_systems<T: Scalar, const N: usize>(
    args: &[*mut u8],
    count: isize,
    steps: &[isize],
    a_in: Layout,
    b_in: Option<Layout>,
    x_out: Layout,
    (n, nrhs): (usize, usize),
) {
    signal_failure(|| {
        let mut ok = true;
        if !have_memory::<T>(n.checked_add(nrhs).and_then(|sum| elements(n, sum, 1))) {
            return ok;
        }
        let mut a = vec![T::zero(); n * n];
        let mut b = vec![T::zero(); n * nrhs];
        let (a, b) = (Mat::packed(&mut a, n, n), Mat::packed(&mut b, n, nrhs));
        let mut pivots = vec![0; n];
        for_each::<N>(args, count, steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                match b_in {
                    Some(layout) => layout.read(p[1], b),
                    None => identity(b),
                }
                if gesv(a, &mut pivots, b).is_ok() {
                    x_out.write(p[N - 1], b);
                } else {
                    ok = false;
                    x_out.write_nan::<T>(p[N - 1]);
                }
            }
        });
        ok
    });
}

/// `(m,m),(m,n)->(m,n)`: solution of linear systems with several right-hand sides.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn solve<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (n, nrhs) = (dims[1] as usize, dims[2] as usize);
    let a = Layout::matrix(n, n, &steps[3..]);
    let b = Layout::matrix(n, nrhs, &steps[5..]);
    let x = Layout::matrix(n, nrhs, &steps[7..]);
    // SAFETY: forwarded.
    unsafe { solve_systems::<T, 3>(args, dims[0], steps, a, Some(b), x, (n, nrhs)) }
}

/// `(m,m),(m)->(m)`: solution of linear systems with one right-hand side.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn solve1<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[1] as usize;
    let a = Layout::matrix(n, n, &steps[3..]);
    let (b, x) = (Layout::vector(n, steps[5]), Layout::vector(n, steps[6]));
    // SAFETY: forwarded.
    unsafe { solve_systems::<T, 3>(args, dims[0], steps, a, Some(b), x, (n, 1)) }
}

/// `(m, m)->(m, m)`: inverse.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn inv<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[1] as usize;
    let (a, x) = (
        Layout::matrix(n, n, &steps[2..]),
        Layout::matrix(n, n, &steps[4..]),
    );
    // SAFETY: forwarded.
    unsafe { solve_systems::<T, 2>(args, dims[0], steps, a, None, x, (n, n)) }
}

unsafe fn cholesky<T: Scalar>(uplo: Uplo, args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    signal_failure(|| {
        let n = dims[1] as usize;
        let mut ok = true;
        if !have_memory::<T>(elements(n, n, 1)) {
            return ok;
        }
        let a_in = Layout::matrix(n, n, &steps[2..]);
        let r_out = Layout::matrix(n, n, &steps[4..]);
        let mut a = vec![T::zero(); n * n];
        let a = Mat::packed(&mut a, n, n);
        for_each::<2>(args, dims[0], steps, |p| {
            // SAFETY: the caller vouches for the operands.
            unsafe {
                a_in.read(p[0], a);
                if potrf(uplo, a).is_ok() {
                    // Clear the other triangle.
                    for j in 0..n {
                        match uplo {
                            Uplo::Lower => a.col_at(0, j, j).fill(T::zero()),
                            Uplo::Upper => a.col_at(j + 1, j, n - j - 1).fill(T::zero()),
                        }
                    }
                    r_out.write(p[1], a);
                } else {
                    ok = false;
                    r_out.write_nan::<T>(p[1]);
                }
            }
        });
        ok
    });
}

/// `(m,m)->(m,m)`: Cholesky decomposition using the lower triangle.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn cholesky_lo<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { cholesky::<T>(Uplo::Lower, args, dims, steps) }
}

/// `(m,m)->(m,m)`: Cholesky decomposition using the upper triangle.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn cholesky_up<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded.
    unsafe { cholesky::<T>(Uplo::Upper, args, dims, steps) }
}
