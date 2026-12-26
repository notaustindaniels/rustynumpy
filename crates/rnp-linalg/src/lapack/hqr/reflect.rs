//! Reflections of order 2 and 3, the building blocks of all QR sweeps.

use crate::blas::level1::{factors, nrm2_few};
use crate::blas::simd::{Kernel, Simd, SimdReal};
use crate::lapack::householder::{ladiv, lapy3, larfg};
use crate::scalar::{Real, Scalar, sign};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// A reflection `H = I - tau * v * v^H` with `v = (1, v2, v3)`.
#[derive(Clone, Copy)]
pub(crate) struct Reflection<T> {
    pub v2: T,
    /// Zero for a reflection of order 2.
    pub v3: T,
    pub tau: T,
}

impl<T: Scalar> Reflection<T> {
    pub fn zero() -> Reflection<T> {
        Reflection {
            v2: T::zero(),
            v3: T::zero(),
            tau: T::zero(),
        }
    }

    /// The reflection with `H^H * x = (beta, 0, 0)`, together with `beta`. The last
    /// element of `x` must be zero if the order is only 2.
    #[inline]
    pub fn generate(x: [T; 3]) -> (T::Real, Reflection<T>) {
        let zero = T::Real::ZERO;
        let [alpha, x2, x3] = x;
        let xnorm = if T::COMPLEX {
            nrm2_few(&[x2.re(), x2.im(), x3.re(), x3.im()])
        } else {
            nrm2_few(&[x2.re(), x3.re()])
        };
        if xnorm == zero && alpha.im() == zero {
            return (
                alpha.re(),
                Reflection {
                    v2: x2,
                    v3: x3,
                    tau: T::zero(),
                },
            );
        }
        let beta = -sign(lapy3(alpha.re(), alpha.im(), xnorm), alpha.re());
        // Also false for NaN.
        let sound = Float::abs(beta) >= T::Real::SAFE_MIN / T::Real::EPS;
        if !sound {
            let mut tail = [x2, x3];
            let (beta, tau) = larfg(alpha, Vct::new(&mut tail));
            return (
                beta,
                Reflection {
                    v2: tail[0],
                    v3: tail[1],
                    tau,
                },
            );
        }
        let tau = T::new((beta - alpha.re()) / beta, -alpha.im() / beta);
        let scale = ladiv(T::one(), alpha - T::from_real(beta));
        (
            beta,
            Reflection {
                v2: x2 * scale,
                v3: x3 * scale,
                tau,
            },
        )
    }

    /// `tau * conj(v)`.
    #[inline(always)]
    pub fn factors(&self) -> [T; 3] {
        [
            self.tau,
            self.tau * self.v2.conj(),
            self.tau * self.v3.conj(),
        ]
    }
}

/// A [`Reflection`] of order `N` spread over vector registers.
#[derive(Clone, Copy)]
struct Lanes<S: Simd> {
    v2: (S::V, S::V),
    v3: (S::V, S::V),
    /// `-tau * conj(v)`.
    t: [(S::V, S::V); 3],
}

/// `acc + k * x`. Unless `FUSED`, products are rounded like in code for processors
/// without fused operations, for which LAPACK is usually compiled.
#[inline(always)]
pub(super) unsafe fn add_product<S: Simd, T: Scalar<Real = S::E>, const FUSED: bool>(
    k: (S::V, S::V),
    x: S::V,
    acc: S::V,
) -> S::V {
    // SAFETY: the caller runs on a CPU that supports `S`.
    unsafe {
        if FUSED {
            crate::blas::level1::mul_add::<S, T>(k, x, acc)
        } else if T::COMPLEX {
            S::add(acc, S::add(S::mul(k.0, x), S::mul(k.1, S::swap_pairs(x))))
        } else {
            S::add(acc, S::mul(k.0, x))
        }
    }
}

impl<S: Simd> Lanes<S> {
    /// For application from the right, or from the left if `left`.
    #[inline(always)]
    unsafe fn new<T: Scalar<Real = S::E>>(r: &Reflection<T>, left: bool) -> Lanes<S> {
        let [t1, t2, t3] = r.factors();
        // SAFETY: the caller runs on a CPU that supports `S`.
        unsafe {
            Lanes {
                v2: factors::<S, T>(r.v2.conj_if(left), false),
                v3: factors::<S, T>(r.v3.conj_if(left), false),
                t: [
                    factors::<S, T>(-t1.conj_if(left), false),
                    factors::<S, T>(-t2.conj_if(left), false),
                    factors::<S, T>(-t3.conj_if(left), false),
                ],
            }
        }
    }

    /// Transforms the elements at `p1`, `p2` and, if `N == 3`, `p3`.
    #[inline(always)]
    unsafe fn apply<T: Scalar<Real = S::E>, const N: usize, const FUSED: bool>(
        &self,
        p1: *mut S::E,
        p2: *mut S::E,
        p3: *mut S::E,
    ) {
        // SAFETY: the caller vouches for a vector at each of the first `N` pointers.
        unsafe {
            let (x1, x2) = (S::load(p1), S::load(p2));
            let mut sum = add_product::<S, T, FUSED>(self.v2, x2, x1);
            if N == 3 {
                let x3 = S::load(p3);
                sum = add_product::<S, T, FUSED>(self.v3, x3, sum);
                S::store(p3, add_product::<S, T, FUSED>(self.t[2], sum, x3));
            }
            S::store(p1, add_product::<S, T, FUSED>(self.t[0], sum, x1));
            S::store(p2, add_product::<S, T, FUSED>(self.t[1], sum, x2));
        }
    }
}

/// Multiplies columns `0..N` of `a` by the reflection.
///
/// # Safety
/// The CPU must support `S`.
#[inline(always)]
pub(super) unsafe fn right<S: Simd, T: Scalar<Real = S::E>, const N: usize, const FUSED: bool>(
    r: &Reflection<T>,
    a: Mat<'_, T>,
) {
    assert!(a.cols() == N);
    // SAFETY: the view has `N` columns of `rows` elements.
    unsafe {
        let ld = (a.ld() * T::PARTS) as isize;
        right_lanes::<S, T, N, FUSED>(r, a.rows() * T::PARTS, a.as_ptr() as *mut S::E, ld)
    }
}

#[inline(always)]
unsafe fn right_lanes<S: Simd, T: Scalar<Real = S::E>, const N: usize, const FUSED: bool>(
    r: &Reflection<T>,
    len: usize,
    a: *mut S::E,
    ld: isize,
) {
    // SAFETY: the caller vouches for `len` reals in each of `N` columns.
    unsafe {
        let mut i = 0;
        if len >= S::N {
            let lanes = Lanes::<S>::new(r, false);
            while len - i >= S::N {
                let p = a.add(i);
                lanes.apply::<T, N, FUSED>(p, p.offset(ld), p.wrapping_offset(2 * ld));
                i += S::N;
            }
        }
        if S::N > T::PARTS && i < len {
            right_lanes::<S::Half, T, N, FUSED>(r, len - i, a.add(i), ld)
        }
    }
}

/// Multiplies rows `0..N` of `a` by the adjoint of the reflection.
///
/// # Safety
/// The CPU must support `S`.
#[inline(always)]
pub(super) unsafe fn left<S: Simd, T: Scalar<Real = S::E>, const N: usize, const FUSED: bool>(
    r: &Reflection<T>,
    a: Mat<'_, T>,
) {
    assert!(a.rows() == N);
    let ld = a.ld() * T::PARTS;
    // SAFETY: the view has `cols` columns of `N` elements.
    unsafe {
        left_lanes::<S, T, N, FUSED>(r, a.cols(), a.as_ptr() as *mut S::E, T::PARTS as isize, ld)
    }
}

/// The elements of a column that are combined are `step` reals apart.
#[inline(always)]
unsafe fn left_lanes<S: Simd, T: Scalar<Real = S::E>, const N: usize, const FUSED: bool>(
    r: &Reflection<T>,
    cols: usize,
    a: *mut S::E,
    step: isize,
    ld: usize,
) {
    // SAFETY: the caller vouches for `N` elements in each of `cols` columns.
    unsafe {
        if S::N > T::PARTS {
            // One column at a time: transposing blocks is not worth the shuffles.
            return left_lanes::<S::Half, T, N, FUSED>(r, cols, a, step, ld);
        }
        let lanes = Lanes::<S>::new(r, true);
        for j in 0..cols {
            let p = a.add(j * ld);
            lanes.apply::<T, N, FUSED>(p, p.offset(step), p.wrapping_offset(2 * step));
        }
    }
}

/// Applies a reflection of order 3 to a matrix from the right or from the left.
struct Reflect<'a, T> {
    reflection: &'a Reflection<T>,
    left: bool,
    /// Whether `v` starts from the last row or column.
    reversed: bool,
    a: Mat<'a, T>,
}

impl<T: Scalar> Kernel<T::Real> for Reflect<'_, T> {
    type Out = ();

    #[inline(always)]
    unsafe fn run<S: Simd<E = T::Real>>(self) {
        let Reflect {
            reflection: r,
            left,
            reversed,
            a,
        } = self;
        let (rows, cols) = (a.rows(), a.cols());
        assert!(if left { rows == 3 } else { cols == 3 });
        let ld = a.ld() * T::PARTS;
        let mut p = a.as_ptr() as *mut S::E;
        let mut step = if left { T::PARTS as isize } else { ld as isize };
        // SAFETY: the view has three rows or columns between which `step` moves.
        unsafe {
            if reversed && rows > 0 && cols > 0 {
                p = p.offset(2 * step);
                step = -step;
            }
            if left {
                left_lanes::<S, T, 3, true>(r, cols, p, step, ld)
            } else {
                right_lanes::<S, T, 3, true>(r, rows * T::PARTS, p, step)
            }
        }
    }
}

impl<T: Scalar> Reflection<T> {
    /// `A := A * H` for a matrix with 3 columns, `H^H * A` for one with 3 rows if
    /// `left`. With `reversed`, `v` belongs to the rows or columns in reverse order.
    pub fn apply(&self, left: bool, reversed: bool, a: Mat<'_, T>) {
        // SAFETY: the kernel checks the dimensions.
        unsafe {
            T::Real::dispatch(Reflect {
                reflection: self,
                left,
                reversed,
                a,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::blas::level1::nrm2_v;

    #[test]
    fn short_norms_agree_with_long_ones() {
        let mut x = [3.0f64, -4.0, 0.0];
        assert_eq!(nrm2_few(&x), 5.0);
        assert_eq!(nrm2_v(Vct::new(&mut x)), 5.0);
        assert_eq!(nrm2_few(&[f64::MAX, 0.0]), f64::MAX);
        let (a, b) = (nrm2_few(&[3e-310f64, 4e-310]), 5e-310);
        assert!((a - b).abs() <= 1e-323);
    }

    #[test]
    fn reflections_annihilate() {
        let x = [1.5f64, -2.0, 0.5];
        let (beta, r) = Reflection::generate(x);
        let mut a = x;
        r.apply(true, false, Mat::packed(&mut a, 3, 1));
        assert!((a[0] - beta).abs() < 1e-15 && a[1].abs() < 1e-15 && a[2].abs() < 1e-15);
        let mut a = [0.5, -2.0, 1.5];
        r.apply(false, true, Mat::packed(&mut a, 1, 3));
        assert!((a[2] - beta).abs() < 1e-15 && a[1].abs() < 1e-15 && a[0].abs() < 1e-15);
    }
}
