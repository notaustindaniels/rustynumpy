//! Determinants: `slogdet` and `det`.
//!
//! These loops leave the floating point flags of their computations in place, so an
//! overflow of the determinant is reported to the user. Two flags need care:
//!
//! * Invalid is set if there is a NaN, because Rust's comparisons do not have to raise it
//!   for NaN, as C's do. For complex numbers it is set only then, because the compiler is
//!   free to use vector instructions with garbage in unused lanes, which may raise it for
//!   no reason.
//! * Nothing divides by zero, not even for a singular matrix. But the compiler is free to
//!   divide before it is known whether the result is needed, as it does for Apple's
//!   processors.

use super::layout::Layout;
use super::{elements, for_each, have_memory};
use crate::lapack::getrf;
use crate::scalar::Scalar;
use crate::view::Mat;
use rnp_math::Float;
use rnp_math::fpstatus::{self, FpFlags};

/// Sign and logarithm of the magnitude of the determinant of `a`, which is destroyed
/// (`slogdet_single_element`).
fn factor<T: Scalar>(a: Mat<'_, T>, pivots: &mut [usize]) -> (T, T::Real) {
    if getrf(a, pivots).is_some() {
        return (T::zero(), -T::Real::INFINITY);
    }
    let swaps = pivots.iter().enumerate().filter(|&(i, &p)| p != i).count();
    // -1 with the imaginary part +0, which `-T::one()` does not have.
    let mut sign = T::from_real(if swaps % 2 == 1 {
        -T::Real::ONE
    } else {
        T::Real::ONE
    });
    let mut log = T::Real::ZERO;
    for i in 0..pivots.len() {
        let x = a.at(i, i);
        let size;
        if T::COMPLEX {
            size = x.modulus();
            sign *= T::new(x.re() / size, x.im() / size);
        } else if x.re() < T::Real::ZERO {
            size = -x.re();
            sign = -sign;
        } else {
            size = x.re();
        }
        log += Float::ln(size);
    }
    (sign, log)
}

/// Calls `write` with the operands and the result of [`factor`] for each iteration. It
/// returns whether an output is NaN.
unsafe fn determinants<T: Scalar, const N: usize>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    write: impl Fn([*mut u8; N], T, T::Real) -> bool,
) {
    let n = dims[1] as usize;
    if !have_memory::<T>(elements(n, n, 1)) {
        return;
    }
    let layout = Layout::matrix(n, n, &steps[N..]);
    let mut buf = vec![T::zero(); n * n];
    let a = Mat::packed(&mut buf, n, n);
    let mut pivots = vec![0; n];
    let earlier = fpstatus::take();
    let mut nan = false;
    for_each(args, dims[0], steps, |p| {
        // SAFETY: the caller vouches for the operands.
        unsafe { layout.read(p[0], a) };
        let (sign, log) = factor(a, &mut pivots);
        nan |= write(p, sign, log);
        if T::COMPLEX {
            // The determinant of a singular matrix is zero whatever else is in it.
            nan |= (0..n).any(|j| (0..n).any(|i| a.at(i, j).has_nan()));
        }
    });
    let mut raised = FpFlags(fpstatus::take().0 & !FpFlags::DIVIDE_BY_ZERO.0);
    if nan {
        raised |= FpFlags::INVALID;
    } else if T::COMPLEX {
        raised = FpFlags(raised.0 & !FpFlags::INVALID.0);
    }
    fpstatus::raise(earlier | raised);
}

/// `(m,m)->(),()`: sign and logarithm of the determinant.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn slogdet<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded; the outputs are scalars.
    unsafe {
        determinants::<T, 3>(args, dims, steps, |p, sign, log| {
            *(p[1] as *mut T) = sign;
            *(p[2] as *mut T::Real) = log;
            sign.has_nan() || log.is_nan()
        })
    }
}

/// `(m,m)->()`: determinant.
///
/// # Safety
/// See [`Loop`](super::Loop): the operands must be valid for the given dimensions and
/// steps, and aligned.
pub unsafe fn det<T: Scalar>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded; the output is a scalar.
    unsafe {
        determinants::<T, 2>(args, dims, steps, |p, sign: T, log| {
            let result = sign * T::from_real(Float::exp(log));
            *(p[1] as *mut T) = result;
            result.has_nan()
        })
    }
}
