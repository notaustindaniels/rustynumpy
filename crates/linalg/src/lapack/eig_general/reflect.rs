//! Reflectors of two and three elements, written out (parts of `?lahqr` and `?laqr5`
//! in `f2c_{s,d,c,z}_lapack.c`).
//!
//! `H = I - tau * v * v^H` with `v = [1, v2, v3]`.

use rustynumpy_math::blas::{BlasScalar, Mat};

use super::times_real;

/// Call `f` with elements of each row of a matrix with `K` columns and store what it
/// returns.
#[inline(always)]
unsafe fn for_rows<T: BlasScalar, const K: usize>(a: Mat<T>, f: impl Fn([T; K]) -> [T; K]) {
    debug_assert_eq!(a.cols(), K);
    let m = a.rows();
    if m == 0 {
        return;
    }
    let p: [*mut T; K] = std::array::from_fn(|j| a.at_ptr(0, j));
    if a.rs() == 1 {
        for i in 0..m {
            let y = f(std::array::from_fn(|j| *p[j].add(i)));
            for j in 0..K {
                *p[j].add(i) = y[j];
            }
        }
    } else {
        for i in 0..m as isize {
            let i = i * a.rs();
            let y = f(std::array::from_fn(|j| *p[j].offset(i)));
            for j in 0..K {
                *p[j].offset(i) = y[j];
            }
        }
    }
}

/// `a = a * H` for a matrix with 3 columns.
pub(super) unsafe fn right3<T: BlasScalar>(a: Mat<T>, tau: T, v2: T, v3: T) {
    let (t2, t3) = (tau * v2.conj(), tau * v3.conj());
    for_rows(a, |[x, y, z]| {
        let sum = x + v2 * y + v3 * z;
        [x - sum * tau, y - sum * t2, z - sum * t3]
    })
}

/// `a = a * H` for a matrix with 2 columns.
pub(super) unsafe fn right2<T: BlasScalar>(a: Mat<T>, tau: T, v2: T) {
    let t2 = tau * v2.conj();
    for_rows(a, |[x, y]| {
        let sum = x + v2 * y;
        [x - sum * tau, y - sum * t2]
    })
}

/// `a = H^H * a` for a matrix with 3 rows.
pub(super) unsafe fn left3<T: BlasScalar>(a: Mat<T>, tau: T, v2: T, v3: T) {
    // The transpose of the product is a^T * (I - conj(tau) * conj(v) * v^T).
    right3(a.t(), tau.conj(), v2.conj(), v3.conj())
}

/// `a = H^H * a` for a matrix with 2 rows.
pub(super) unsafe fn left2<T: BlasScalar>(a: Mat<T>, tau: T, v2: T) {
    right2(a.t(), tau.conj(), v2.conj())
}

/// [`right2`] if `t2 = tau * v2` is real, which it is whenever the last element of the vector
/// from which the reflector was made was real.
pub(super) unsafe fn right2_real<T: BlasScalar>(a: Mat<T>, tau: T, t2: T::Real, v2: T) {
    let v2 = v2.conj();
    for_rows(a, |[x, y]| {
        let sum = tau * x + times_real(y, t2);
        [x - sum, y - sum * v2]
    })
}

/// [`left2`] under the condition of [`right2_real`].
pub(super) unsafe fn left2_real<T: BlasScalar>(a: Mat<T>, tau: T, t2: T::Real, v2: T) {
    right2_real(a.t(), tau.conj(), t2, v2.conj())
}
