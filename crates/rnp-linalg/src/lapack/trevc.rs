//! Eigenvectors of Schur forms by back-substitution: `xTREVC3` with the parts of
//! `xLALN2` and `xLATRS` it needs.
//!
//! The matrix has been scaled by the caller such that sums of its elements cannot
//! overflow, which is why the scaling `xLATRS` does in that case is left out.

use super::householder::{ladiv, ladiv_parts};
use crate::blas::level1::{axpy_v, iamax_v, scal_real};
use crate::blas::level2::{Diag, Op, Uplo};
use crate::blas::level3::{gemm_v, trsv_v};
use crate::scalar::{Real, Scalar, fmax, fmin};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// How many vectors are transformed by the Schur vectors together.
const NB: usize = 64;

/// Vectors in the basis of the Schur vectors, waiting to be transformed.
struct Pending<'a, T> {
    /// The last columns hold the vectors.
    x: Mat<'a, T>,
    y: Mat<'a, T>,
    /// The first column in use.
    first: usize,
}

impl<T: Scalar> Pending<'_, T> {
    /// Replaces columns `start..` of `vr`, as many as there are vectors, by `vr * x`.
    /// They are divided by the number that `largest` finds for a column of the product.
    fn flush(
        &mut self,
        start: usize,
        vr: Mat<'_, T>,
        largest: impl Fn(Mat<'_, T>, usize) -> T::Real,
    ) {
        let (n, count) = (vr.rows(), self.x.cols() - self.first);
        let inner = start + count;
        let y = self.y.sub(0, 0, n, count);
        let x = self.x.sub(0, self.first, inner, count);
        gemm_v(
            Op::N,
            Op::N,
            T::one(),
            vr.sub(0, 0, n, inner),
            x,
            T::zero(),
            y,
        );
        for j in 0..count {
            vr.col(start + j).copy_from(y.col(j));
        }
        for j in 0..count {
            scal_real(T::Real::ONE / largest(y, j), vr.col(start + j));
        }
        self.first = self.x.cols();
    }
}

/// Replaces the unitary matrix `Q` in `vr` by `Q * X`, where the columns of `X` are the
/// eigenvectors of the complex upper triangular matrix `T`, each scaled to a largest
/// element of size 1. The diagonal of `T` serves as work space, but is restored.
pub(crate) fn trevc_complex<T: Scalar>(t: Mat<'_, T>, vr: Mat<'_, T>) {
    let n = t.cols();
    if n == 0 {
        return;
    }
    let ulp = T::Real::PREC;
    let small = T::Real::SAFE_MIN * (T::Real::from_usize(n) / ulp);
    let diag: Vec<T> = (0..n).map(|i| t.at(i, i)).collect();
    let norms = norms_above(t);
    let nb = NB.min(n);
    let mut buf = vec![T::zero(); 2 * n * nb];
    let (x, y) = buf.split_at_mut(n * nb);
    let mut pending = Pending {
        x: Mat::packed(x, n, nb),
        y: Mat::packed(y, n, nb),
        first: nb,
    };
    for k in (0..n).rev() {
        let value = diag[k];
        let smin = fmax(ulp * value.abs1(), small);
        pending.first -= 1;
        let x = pending.x.col(pending.first);
        // Solve (T11 - value * I) * x = -scale * T12.
        for i in 0..k {
            x.set(i, -t.at(i, k));
            let d = diag[i] - value;
            t.set(
                i,
                i,
                if d.abs1() < smin {
                    T::from_real(smin)
                } else {
                    d
                },
            );
        }
        let scale = latrs(t.sub(0, 0, k, k), x.sub(0, k), &norms);
        x.set(k, T::from_real(scale));
        x.sub(k + 1, (nb - 1).min(n - k - 1)).fill(T::zero());
        if pending.first == 0 || k == 0 {
            pending.flush(k, vr, |y, j| {
                let y = y.col(j);
                y.at(iamax_v(y)).abs1()
            });
        }
    }
    for i in 0..n {
        t.set(i, i, diag[i]);
    }
}

/// Sums of the magnitudes of the elements above the diagonal in each column.
pub(crate) fn norms_above<T: Scalar>(t: Mat<'_, T>) -> Vec<T::Real> {
    let sum = |j: usize| (0..j).fold(T::Real::ZERO, |sum, i| sum + t.at(i, j).abs1());
    (0..t.cols()).map(sum).collect()
}

/// Solves `A * x = scale * b` for an upper triangular matrix, where `scale` is chosen
/// so that `x` does not overflow, and returned (`xLATRS`). If `A` is singular, `x` is a
/// solution of `A * x = 0` and `scale` zero.
pub(crate) fn latrs<T: Scalar>(a: Mat<'_, T>, x: Vct<'_, T>, norms: &[T::Real]) -> T::Real {
    let n = a.cols();
    let (zero, one, half) = (T::Real::ZERO, T::Real::ONE, T::Real::HALF);
    let small = T::Real::SAFE_MIN / T::Real::PREC;
    let big = one / small;
    let mut xmax = zero;
    for j in 0..n {
        let v = x.at(j);
        xmax = fmax(xmax, Float::abs(v.re() * half) + Float::abs(v.im() * half));
    }
    // Bound the growth of the solution to see whether it can overflow at all.
    let mut grow = half / fmax(xmax, small);
    let mut bound = grow;
    let mut j = n;
    while j > 0 && grow > small {
        j -= 1;
        let tjj = a.at(j, j).abs1();
        bound = if tjj >= small {
            fmin(bound, fmin(one, tjj) * grow)
        } else {
            zero
        };
        grow = if tjj + norms[j] >= small {
            grow * (tjj / (tjj + norms[j]))
        } else {
            zero
        };
    }
    if j == 0 {
        grow = bound;
    }
    if grow > small {
        trsv_v(Uplo::Upper, Op::N, Diag::NonUnit, a, x);
        return one;
    }

    let mut scale = one;
    if xmax > big * half {
        scale = (big * half) / xmax;
        scal_real(scale, x);
        xmax = big;
    } else {
        xmax *= T::Real::TWO;
    }
    let rescale = |by: T::Real, scale: &mut T::Real| {
        scal_real(by, x);
        *scale *= by;
    };
    for j in (0..n).rev() {
        let mut xj = x.at(j).abs1();
        let tjjs = a.at(j, j);
        let tjj = tjjs.abs1();
        if tjj > zero {
            if tjj < one && xj > tjj * big {
                let rec = if tjj > small {
                    one / xj
                } else {
                    let rec = (tjj * big) / xj;
                    if norms[j] > one { rec / norms[j] } else { rec }
                };
                rescale(rec, &mut scale);
                xmax *= rec;
            }
            x.set(j, ladiv(x.at(j), tjjs));
            xj = x.at(j).abs1();
        } else {
            x.fill(T::zero());
            x.set(j, T::one());
            (xj, scale, xmax) = (one, zero, zero);
        }
        // Make room for the multiple of column j that is subtracted.
        if xj > one {
            let rec = one / xj;
            if norms[j] > (big - xmax) * rec {
                rescale(rec * half, &mut scale);
            }
        } else if xj * norms[j] > big - xmax {
            rescale(half, &mut scale);
        }
        if j > 0 {
            let rest = x.sub(0, j);
            axpy_v(-x.at(j), a.col_at(0, j, j), rest);
            xmax = rest.at(iamax_v(rest)).abs1();
        }
    }
    scale
}

/// The same as [`trevc_complex`] for a real quasi-triangular matrix in standard form.
///
/// The eigenvectors of a conjugate pair of eigenvalues occupy two columns, the real and
/// the imaginary part of the one that belongs to the positive imaginary part.
pub(crate) fn trevc_real<R: Real>(t: Mat<'_, R>, vr: Mat<'_, R>) {
    let n = t.cols();
    if n == 0 {
        return;
    }
    let (zero, one) = (R::ZERO, R::ONE);
    let abs = |x: R| Float::abs(x);
    let ulp = R::PREC;
    let small = R::SAFE_MIN * (R::from_usize(n) / ulp);
    let big = (one - ulp) / small;
    let norms = norms_above(t);
    let nb = NB.min(n).max(2);
    let mut buf = vec![zero; 2 * n * nb];
    let (x, y) = buf.split_at_mut(n * nb);
    let mut pending = Pending {
        x: Mat::packed(x, n, nb),
        y: Mat::packed(y, n, nb),
        first: nb,
    };
    // Which of the pending vectors is part of a pair: 1 for the first, 2 for the second.
    let mut parts = vec![0u8; nb];
    let mut end = n;
    while end > 0 {
        let last = end - 1;
        let pair = last > 0 && t.at(last, last - 1) != zero;
        let count = 1 + usize::from(pair);
        // First row of the diagonal block.
        let k = end - count;
        let re = t.at(last, last);
        let im = if pair {
            abs(t.at(last, k)).sqrt() * abs(t.at(k, last)).sqrt()
        } else {
            zero
        };
        let smin = Float::max(ulp * (abs(re) + abs(im)), small);
        pending.first -= count;
        let first = pending.first;
        let x = pending.x.sub(0, first, n, count);
        if pair {
            parts[first] = 1;
            parts[first + 1] = 2;
            let (b, c) = (t.at(k, last), t.at(last, k));
            let (p, q) = if abs(b) >= abs(c) {
                (one, im / b)
            } else {
                (-im / c, one)
            };
            x.set(k, 0, p);
            x.set(last, 1, q);
            x.set(last, 0, zero);
            x.set(k, 1, zero);
            for i in 0..k {
                x.set(i, 0, -p * t.at(i, k));
                x.set(i, 1, -q * t.at(i, last));
            }
        } else {
            parts[first] = 0;
            x.set(k, 0, one);
            for i in 0..k {
                x.set(i, 0, -t.at(i, k));
            }
        }
        // Solve the upper quasi-triangular system
        // (T11 - (re + i * im) * I) * x = scale * rhs.
        let mut stop = k;
        while stop > 0 {
            let size = 1 + usize::from(stop > 1 && t.at(stop - 1, stop - 2) != zero);
            let j = stop - size;
            let mut rhs = [[zero; 2]; 2];
            for r in 0..size {
                for c in 0..count {
                    rhs[r][c] = x.at(j + r, c);
                }
            }
            let (mut v, mut scale, xnorm) = laln2(
                t.sub(j, j, size, size),
                rhs,
                count == 2,
                smin,
                re,
                im,
                &mut false,
            );
            // Scale to avoid overflow when the rest of the right-hand side is updated.
            if xnorm > one {
                let beta = norms[j..stop].iter().fold(zero, |m, &x| Float::max(m, x));
                if beta > big / xnorm {
                    v = v.map(|row| row.map(|x| x / xnorm));
                    scale /= xnorm;
                }
            }
            for c in 0..count {
                let x = x.col(c);
                if scale != one {
                    scal_real(scale, x.sub(0, end));
                }
                for r in 0..size {
                    x.set(j + r, v[r][c]);
                    axpy_v(-v[r][c], t.col_at(0, j + r, j), x.sub(0, j));
                }
            }
            stop = j;
        }
        for c in 0..count {
            x.col(c).sub(end, (nb - 1).min(n - end)).fill(zero);
        }

        if first < 2 || k == 0 {
            let parts = &parts[first..];
            pending.flush(k, vr, |y, j| {
                if parts[j] == 0 {
                    let y = y.col(j);
                    return abs(y.at(iamax_v(y)));
                }
                let (re, im) = (
                    y.col(j + 1 - parts[j] as usize),
                    y.col(j + 2 - parts[j] as usize),
                );
                (0..n).fold(zero, |m, i| Float::max(m, abs(re.at(i)) + abs(im.at(i))))
            });
        }
        end = k;
    }
}

/// Solves `(A - (re + i * im) * I) * X = scale * B` for a matrix of order 1 or 2, where
/// the columns of `X` and `B` are real and imaginary parts, the latter only if `complex`
/// (`xLALN2` with `LTRANS = .FALSE.` and unit factors).
///
/// Pivots smaller than `smin` are perturbed. Returns `X`, `scale` and the largest size
/// of a row of `X`.
pub(crate) fn laln2<R: Real>(
    a: Mat<'_, R>,
    b: [[R; 2]; 2],
    complex: bool,
    smin: R,
    re: R,
    im: R,
    perturbed: &mut bool,
) -> ([[R; 2]; 2], R, R) {
    let (zero, one) = (R::ZERO, R::ONE);
    let abs = |x: R| Float::abs(x);
    let max = |a: R, b: R| Float::max(a, b);
    let small = R::TWO * R::SAFE_MIN;
    let big = one / small;
    let smini = max(smin, small);
    let mut scale = one;
    let size = |row: [R; 2]| {
        if complex {
            abs(row[0]) + abs(row[1])
        } else {
            abs(row[0])
        }
    };

    if a.rows() == 1 {
        // A 1 x 1 system c * x = b.
        let (mut csr, mut csi) = (a.at(0, 0) - re, if complex { -im } else { zero });
        let mut cnorm = abs(csr) + abs(csi);
        if cnorm < smini {
            *perturbed = true;
            (csr, csi, cnorm) = (smini, zero, smini);
        }
        let bnorm = size(b[0]);
        if cnorm < one && bnorm > one && bnorm > big * cnorm {
            scale = one / bnorm;
        }
        let x = if complex {
            let (p, q) = ladiv_parts(scale * b[0][0], scale * b[0][1], csr, csi);
            [p, q]
        } else {
            [(b[0][0] * scale) / csr, zero]
        };
        return ([x, [zero; 2]], scale, size(x));
    }

    // A 2 x 2 system, solved by elimination with complete pivoting. Coefficients are
    // numbered by columns: bit 0 of the index is the row.
    let cr = [a.at(0, 0) - re, a.at(1, 0), a.at(0, 1), a.at(1, 1) - re];
    let ci = if complex {
        [-im, zero, zero, -im]
    } else {
        [zero; 4]
    };
    let (mut cmax, mut pivot) = (zero, 0);
    for j in 0..4 {
        let c = abs(cr[j]) + abs(ci[j]);
        if c > cmax {
            (cmax, pivot) = (c, j);
        }
    }
    let finish = |x: [[R; 2]; 2], scale: R, xnorm: R| {
        // Further scaling if A * X would overflow.
        if xnorm > one && cmax > one && xnorm > big / cmax {
            let temp = cmax / big;
            return (
                x.map(|row| row.map(|v| temp * v)),
                temp * scale,
                temp * xnorm,
            );
        }
        (x, scale, xnorm)
    };
    if cmax < smini {
        *perturbed = true;
        // The matrix is negligible: use smini * I instead.
        let bnorm = max(size(b[0]), size(b[1]));
        if smini < one && bnorm > one && bnorm > big * smini {
            scale = one / bnorm;
        }
        let temp = scale / smini;
        return (b.map(|row| row.map(|v| temp * v)), scale, temp * bnorm);
    }
    let [ur11, cr21, ur12, cr22] = [pivot, pivot ^ 1, pivot ^ 2, pivot ^ 3].map(|j| cr[j]);
    let [ui11, ci21, ui12, ci22] = [pivot, pivot ^ 1, pivot ^ 2, pivot ^ 3].map(|j| ci[j]);
    let (row_swapped, column_swapped) = (pivot & 1 == 1, pivot & 2 == 2);
    let [mut b1, mut b2] = if row_swapped { [b[1], b[0]] } else { b };

    if !complex {
        let ur11r = one / ur11;
        let lr21 = ur11r * cr21;
        let mut ur22 = cr22 - ur12 * lr21;
        if abs(ur22) < smini {
            *perturbed = true;
            ur22 = smini;
        }
        let (br1, br2) = (b1[0], b2[0] - lr21 * b1[0]);
        let bbnd = max(abs(br1 * (ur22 * ur11r)), abs(br2));
        if bbnd > one && abs(ur22) < one && bbnd >= big * abs(ur22) {
            scale = one / bbnd;
        }
        let xr2 = (br2 * scale) / ur22;
        let xr1 = (scale * br1) * ur11r - xr2 * (ur11r * ur12);
        let x = if column_swapped {
            [[xr2, zero], [xr1, zero]]
        } else {
            [[xr1, zero], [xr2, zero]]
        };
        return finish(x, scale, max(abs(xr1), abs(xr2)));
    }

    // The reciprocal of the pivot, and the elimination.
    let (ur11r, ui11r, lr21, li21, ur12s, ui12s, mut ur22, mut ui22);
    if pivot == 0 || pivot == 3 {
        // The pivot is complex, the elements off the diagonal are real.
        if abs(ur11) > abs(ui11) {
            let temp = ui11 / ur11;
            ur11r = one / (ur11 * (one + temp * temp));
            ui11r = -temp * ur11r;
        } else {
            let temp = ur11 / ui11;
            ui11r = -one / (ui11 * (one + temp * temp));
            ur11r = -temp * ui11r;
        }
        lr21 = cr21 * ur11r;
        li21 = cr21 * ui11r;
        ur12s = ur12 * ur11r;
        ui12s = ur12 * ui11r;
        ur22 = cr22 - ur12 * lr21;
        ui22 = ci22 - ur12 * li21;
    } else {
        ur11r = one / ur11;
        ui11r = zero;
        lr21 = cr21 * ur11r;
        li21 = ci21 * ur11r;
        ur12s = ur12 * ur11r;
        ui12s = ui12 * ur11r;
        ur22 = cr22 - ur12 * lr21 + ui12 * li21;
        ui22 = -ur12 * li21 - ui12 * lr21;
    }
    let u22 = abs(ur22) + abs(ui22);
    if u22 < smini {
        *perturbed = true;
        (ur22, ui22) = (smini, zero);
    }
    b2 = [
        b2[0] - lr21 * b1[0] + li21 * b1[1],
        b2[1] - li21 * b1[0] - lr21 * b1[1],
    ];
    let bbnd = max(size(b1) * (u22 * (abs(ur11r) + abs(ui11r))), size(b2));
    if bbnd > one && u22 < one && bbnd >= big * u22 {
        scale = one / bbnd;
        b1 = b1.map(|v| scale * v);
        b2 = b2.map(|v| scale * v);
    }
    let (xr2, xi2) = ladiv_parts(b2[0], b2[1], ur22, ui22);
    let x2 = [xr2, xi2];
    let x1 = [
        ur11r * b1[0] - ui11r * b1[1] - ur12s * xr2 + ui12s * xi2,
        ui11r * b1[0] + ur11r * b1[1] - ui12s * xr2 - ur12s * xi2,
    ];
    let x = if column_swapped { [x2, x1] } else { [x1, x2] };
    finish(x, scale, max(size(x1), size(x2)))
}
