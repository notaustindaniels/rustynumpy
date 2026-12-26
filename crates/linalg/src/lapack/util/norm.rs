//! Norms (`f2c_{s,d,c,z}_lapack.c`: `?lassq`, `?lange`, `?lansy`, `?lanhe`,
//! `?lanst`).
//!
//! All of them are NaN if an element is, as in the LAPACK that NumPy is
//! compiled with; the maxima of `lapack_lite` may lose a NaN.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Uplo, Vector};

use super::real;

/// Which norm to compute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Norm {
    /// Largest modulus of an element, which is no matrix norm (`'M'`).
    Max,
    /// Largest sum of the moduli in a column (`'O'` or `'1'`).
    One,
    /// Largest sum of the moduli in a row (`'I'`).
    Inf,
    /// Square root of the sum of squares (`'F'`).
    Fro,
}

/// Maximum that keeps a NaN from either side.
#[inline(always)]
fn larger<R: RealScalar>(value: R, x: R) -> R {
    if value < x || x.is_nan() { x } else { value }
}

/// Add the squares of `x` to a sum in scaled form: returns `(scale, sumsq)` with
/// `scale^2 * sumsq` larger by the sum of `|x[i]|^2`. An empty sum is `(0, 1)`.
///
/// This is the algorithm of LAPACK 3.10, which NumPy is compiled with. The one in
/// `lapack_lite` divides by the largest element so far, and the errors of that
/// add up: thousands of units in the last place for `f32` and a million elements.
pub unsafe fn lassq<T: BlasScalar>(
    x: Vector<T>,
    scale: T::Real,
    sumsq: T::Real,
) -> (T::Real, T::Real) {
    let mut sums = Squares::new();
    for i in 0..x.len() {
        sums.add(x.at(i));
    }
    sums.finish(scale, sumsq)
}

/// Blue's three sums of squares: of elements so large that they are scaled down, of those
/// so small that they are scaled up, and of the others.
struct Squares<R> {
    big: R,
    medium: R,
    small: R,
    limits: Limits<R>,
}

/// Bounds of the medium numbers, and factors for the others.
#[derive(Clone, Copy)]
struct Limits<R> {
    small: R,
    big: R,
    scale_small: R,
    scale_big: R,
}

impl<R: RealScalar> Squares<R> {
    fn new() -> Self {
        let power = |e: i32| real::<R>(2.0).powi(e);
        // Halves rounded up or down.
        let (min, max, digits) = (R::MIN_EXP, R::MAX_EXP, R::DIGITS);
        let limits = Limits {
            small: power(-((1 - min).div_euclid(2))),
            big: power((max - digits + 1).div_euclid(2)),
            scale_small: power(-((min - digits).div_euclid(2))),
            scale_big: power(-((max + digits).div_euclid(2))),
        };
        Squares { big: R::ZERO, medium: R::ZERO, small: R::ZERO, limits }
    }

    /// Add the squares of the real and the imaginary part.
    #[inline(always)]
    fn add<T: BlasScalar<Real = R>>(&mut self, v: T) {
        self.add_real(v.real());
        if T::IS_COMPLEX {
            self.add_real(v.imag());
        }
    }

    #[inline(always)]
    fn add_real(&mut self, v: R) {
        let v = v.abs();
        if v > self.limits.big {
            let v = v * self.limits.scale_big;
            self.big += v * v;
        } else if v < self.limits.small {
            let v = v * self.limits.scale_small;
            self.small += v * v;
        } else {
            // Also a NaN.
            self.medium += v * v;
        }
    }

    /// The scaled sum of everything, with `scale^2 * sumsq` added.
    fn finish(mut self, mut scale: R, mut sumsq: R) -> (R, R) {
        let (zero, one) = (R::ZERO, R::ONE);
        if scale.is_nan() || sumsq.is_nan() {
            return (scale, sumsq);
        }
        if sumsq == zero {
            scale = one;
        }
        if scale == zero {
            (scale, sumsq) = (one, zero);
        }
        let limits = self.limits;
        if sumsq > zero {
            let v = scale * sumsq.sqrt();
            // The order of the products avoids overflow and underflow.
            let scaled = |by: R, first: bool| {
                if first {
                    let scale = scale * by;
                    scale * (scale * sumsq)
                } else {
                    scale * (scale * (by * (by * sumsq)))
                }
            };
            if v > limits.big {
                self.big += scaled(limits.scale_big, scale > one);
            } else if v < limits.small {
                self.small += scaled(limits.scale_small, scale < one);
            } else {
                self.medium += scale * (scale * sumsq);
            }
        }
        let medium = self.medium > zero || self.medium.is_nan();
        if self.big > zero {
            if medium {
                self.big += (self.medium * limits.scale_big) * limits.scale_big;
            }
            return (one / limits.scale_big, self.big);
        }
        if self.small > zero {
            if !medium {
                return (one / limits.scale_small, self.small);
            }
            let medium = self.medium.sqrt();
            let small = self.small.sqrt() / limits.scale_small;
            let (min, max) = if small > medium { (medium, small) } else { (small, medium) };
            let q = min / max;
            return (one, max * max * (one + q * q));
        }
        (one, self.medium)
    }
}

/// A norm of a general matrix, 0 if it is empty.
pub unsafe fn lange<T: BlasScalar>(norm: Norm, a: Mat<T>) -> T::Real {
    let zero = T::Real::ZERO;
    if a.is_empty() {
        return zero;
    }
    let mut value = zero;
    match norm {
        Norm::Max => {
            for j in 0..a.cols() {
                let col = a.col(j);
                for i in 0..a.rows() {
                    value = larger(value, col.at(i).abs());
                }
            }
        }
        Norm::One => {
            for j in 0..a.cols() {
                let col = a.col(j);
                let mut sum = zero;
                for i in 0..a.rows() {
                    sum += col.at(i).abs();
                }
                value = larger(value, sum);
            }
        }
        Norm::Inf => {
            let mut sums = vec![zero; a.rows()];
            for j in 0..a.cols() {
                let col = a.col(j);
                for (i, sum) in sums.iter_mut().enumerate() {
                    *sum += col.at(i).abs();
                }
            }
            value = sums.into_iter().fold(value, larger);
        }
        Norm::Fro => {
            let mut sum = (zero, T::Real::ONE);
            for j in 0..a.cols() {
                sum = lassq(a.col(j), sum.0, sum.1);
            }
            value = sum.0 * sum.1.sqrt();
        }
    }
    value
}

/// A norm of a symmetric matrix of which the triangle `uplo` is read.
pub unsafe fn lansy<T: BlasScalar>(norm: Norm, uplo: Uplo, a: Mat<T>) -> T::Real {
    symmetric(norm, uplo, a, |d| d)
}

/// A norm of a Hermitian matrix of which the triangle `uplo` is read. The
/// imaginary parts of the diagonal are taken as zero.
///
/// `Norm::Fro` adds up the diagonal like [`lansy`]. LAPACK loses the smallest numbers
/// there; `numpy.linalg` does not use this norm.
pub unsafe fn lanhe<T: BlasScalar>(norm: Norm, uplo: Uplo, a: Mat<T>) -> T::Real {
    symmetric(norm, uplo, a, |d| T::from_real(d.real()))
}

unsafe fn symmetric<T: BlasScalar>(
    norm: Norm,
    uplo: Uplo,
    a: Mat<T>,
    diagonal: impl Fn(T) -> T,
) -> T::Real {
    let n = a.order();
    let zero = T::Real::ZERO;
    // The part of column `j` off the diagonal.
    let strict = |j: usize| match uplo {
        Uplo::Upper => 0..j,
        Uplo::Lower => j + 1..n,
    };
    let mut value = zero;
    match norm {
        Norm::Max => {
            for j in 0..n {
                value = larger(value, diagonal(a.at(j, j)).abs());
                for i in strict(j) {
                    value = larger(value, a.at(i, j).abs());
                }
            }
        }
        // The same for a symmetric matrix.
        Norm::One | Norm::Inf => {
            let mut sums = vec![zero; n];
            for j in 0..n {
                let mut sum = diagonal(a.at(j, j)).abs();
                for i in strict(j) {
                    let v = a.at(i, j).abs();
                    sum += v;
                    sums[i] += v;
                }
                sums[j] += sum;
            }
            value = sums.into_iter().fold(value, larger);
        }
        Norm::Fro => {
            let (mut scale, mut sumsq) = (zero, T::Real::ONE);
            for j in 0..n {
                let rows = strict(j);
                (scale, sumsq) = lassq(a.col(j).sub(rows.start, rows.len()), scale, sumsq);
            }
            // Every element off the diagonal stands for two.
            sumsq *= real(2.0);
            let mut sums = Squares::new();
            for j in 0..n {
                sums.add(diagonal(a.at(j, j)));
            }
            (scale, sumsq) = sums.finish(scale, sumsq);
            value = scale * sumsq.sqrt();
        }
    }
    value
}

/// A norm of the symmetric tridiagonal matrix with the diagonal `d` and the
/// off-diagonal `e`.
pub fn lanst<R: RealScalar>(norm: Norm, d: &[R], e: &[R]) -> R {
    let n = d.len();
    if n == 0 {
        return R::ZERO;
    }
    let e = &e[..n - 1];
    match norm {
        Norm::Max => d.iter().chain(e).fold(R::ZERO, |value, v| larger(value, v.abs())),
        Norm::One | Norm::Inf => {
            let mut value = R::ZERO;
            for i in 0..n {
                let mut sum = d[i].abs();
                if i < n - 1 {
                    sum += e[i].abs();
                }
                if i > 0 {
                    sum += e[i - 1].abs();
                }
                value = larger(value, sum);
            }
            value
        }
        Norm::Fro => {
            let mut sum = (R::ZERO, R::ONE);
            for (x, twice) in [(e, true), (d, false)] {
                let mut sums = Squares::new();
                x.iter().for_each(|&v| sums.add(v));
                sum = sums.finish(sum.0, sum.1);
                if twice {
                    sum.1 *= real(2.0);
                }
            }
            sum.0 * sum.1.sqrt()
        }
    }
}
