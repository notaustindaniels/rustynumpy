//! Products of real and possibly complex matrices
//! (`f2c_{c,z}_lapack.c`: `?lacp2`, `?lacrm`, `?larcm`).
//!
//! The vectors of a bidiagonal matrix are real for all types.

use rustynumpy_math::blas::{BlasScalar, Mat, Vector};

/// The real part of `a` and, if there is one, its imaginary part.
pub fn components<T: BlasScalar>(a: Mat<T>) -> impl Iterator<Item = Mat<T::Real>> {
    // A complex number is a pair of real ones; a real one is itself.
    let width = if T::IS_COMPLEX { 2 } else { 1 };
    let (step_r, step_c) = (a.rs() * width as isize, a.cs() * width as isize);
    let first = a.ptr().cast::<T::Real>();
    (0..width).map(move |i| {
        // An empty matrix may have any pointer.
        Mat::new(first.wrapping_add(i), a.rows(), a.cols(), step_r, step_c)
    })
}

/// Copy the real matrix `from` to `to`.
pub unsafe fn lacp2<T: BlasScalar>(from: Mat<T::Real>, to: Mat<T>) {
    let (m, n) = (from.rows(), from.cols());
    assert!(m == to.rows() && n == to.cols(), "lacp2: sizes differ");
    for j in 0..n {
        for i in 0..m {
            to.set(i, j, T::from_real(from.at(i, j)));
        }
    }
}

/// `c = a * b` with real `b`.
pub unsafe fn lacrm<T: BlasScalar>(a: Mat<T>, b: Mat<T::Real>, c: Mat<T>) {
    for (a, c) in components(a).zip(components(c)) {
        c.gemm(T::Real::ONE, a, b, T::Real::ZERO);
    }
}

/// `c = a * b` with real `a`.
pub unsafe fn larcm<T: BlasScalar>(a: Mat<T::Real>, b: Mat<T>, c: Mat<T>) {
    for (b, c) in components(b).zip(components(c)) {
        c.gemm(T::Real::ONE, a, b, T::Real::ZERO);
    }
}

/// `sum(w[i] * x[i])` of a column `x` with real weights.
pub(super) unsafe fn weighted<T: BlasScalar>(w: &mut [T::Real], x: Mat<T>) -> T {
    let w = Vector::from_slice(w);
    let mut sums = [T::Real::ZERO; 2];
    for (sum, x) in sums.iter_mut().zip(components(x)) {
        *sum = w.dotu(x.col(0));
    }
    T::from_parts(sums[0], sums[1])
}
