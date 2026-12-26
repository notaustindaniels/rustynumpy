//! Triangular systems without overflow (`f2c_{c,z}_lapack.c`: `?latrs`).

use rustynumpy_math::blas::{BlasScalar, Diag, Mat, RealScalar, Trans, Uplo, Vector};

use crate::lapack::util::{ladiv, prec, real, safmin};

fn max<R: RealScalar>(a: R, b: R) -> R {
    RealScalar::max(a, b)
}
fn min<R: RealScalar>(a: R, b: R) -> R {
    RealScalar::min(a, b)
}

/// The solution so far, and what [`latrs`] knows about it.
struct Solution<T: BlasScalar> {
    x: Vector<T>,
    scale: T::Real,
    /// Bound of the elements of `x`.
    xmax: T::Real,
}

impl<T: BlasScalar> Solution<T> {
    unsafe fn rescale(&mut self, by: T::Real) {
        self.x.scal_real(by);
        self.scale *= by;
        self.xmax *= by;
    }

    /// Divide element `j` by `pivot`, after scaling where necessary, by another factor of
    /// `growth` if the pivot is tiny. If the pivot is zero, `x` becomes the unit vector
    /// `j`, from which a solution of the homogeneous system follows.
    unsafe fn divide(&mut self, j: usize, pivot: T, growth: T::Real, smlnum: T::Real) {
        let (zero, one) = (T::Real::ZERO, T::Real::ONE);
        let bignum = one / smlnum;
        let xj = self.x.at(j).abs1();
        let size = pivot.abs1();
        if size > smlnum {
            if size < one && xj > size * bignum {
                self.rescale(one / xj);
            }
        } else if size > zero {
            if xj > size * bignum {
                // `x` and the pivot are both far from normal: scale so that the
                // quotient has the largest safe size.
                let mut factor = size * bignum / xj;
                if growth > one {
                    factor /= growth;
                }
                self.rescale(factor);
            }
        } else {
            self.x.fill(T::ZERO);
            self.x.set(j, T::ONE);
            (self.scale, self.xmax) = (zero, zero);
            return;
        }
        self.x.set(j, ladiv(self.x.at(j), pivot));
    }
}

/// Solve `op(a) * x = scale * b` for a triangular matrix `a`, where `x` holds `b` on entry.
/// The factor `scale <= 1`, which is returned, is chosen so that `x` does not overflow. It is
/// zero if `a` is exactly singular; then `x` is a nontrivial solution of `op(a) * x = 0`.
///
/// `cnorm[j]` is the sum of `|re| + |im|` over the elements of column `j` off the diagonal.
/// It is computed here unless `have_norms`.
pub unsafe fn latrs<T: BlasScalar>(
    uplo: Uplo,
    trans: Trans,
    diag: Diag,
    a: Mat<T>,
    x: Vector<T>,
    cnorm: &mut [T::Real],
    have_norms: bool,
) -> T::Real {
    let n = a.order();
    assert!(x.len() == n && cnorm.len() == n, "latrs: sizes do not fit together");
    let (zero, one, half) = (T::Real::ZERO, T::Real::ONE, real::<T::Real>(0.5));
    if n == 0 {
        return one;
    }
    let upper = uplo == Uplo::Upper;
    let nounit = diag == Diag::NonUnit;
    let smlnum = safmin::<T::Real>() / prec();
    let bignum = one / smlnum;
    // The part of a line off the diagonal.
    let off = |v: Vector<T>, j: usize| if upper { v.sub(0, j) } else { v.from(j + 1) };
    if !have_norms {
        for (j, norm) in cnorm.iter_mut().enumerate() {
            *norm = off(a.col(j), j).asum();
        }
    }
    // Scale the matrix if its norms are too large.
    let mut tmax = cnorm.iter().fold(zero, |m, &v| max(m, v));
    let mut tscal = one;
    if tmax > bignum * half {
        if tmax.is_infinite() {
            // The sums overflow, but the elements need not.
            tmax = zero;
            for j in 0..n {
                let v = off(a.col(j), j);
                (0..v.len()).for_each(|i| {
                    tmax = max(tmax, max(v.at(i).real().abs(), v.at(i).imag().abs()));
                });
            }
            tscal = half / (smlnum * tmax) / T::Real::from_usize(2 * n);
            for (j, norm) in cnorm.iter_mut().enumerate() {
                let v = off(a.col(j), j);
                *norm = (0..v.len()).fold(zero, |s, i| s + v.at(i).scale(tscal).abs1());
            }
        } else {
            tscal = half / (smlnum * tmax);
            cnorm.iter_mut().for_each(|v| *v *= tscal);
        }
    }
    // Bound the growth of x.
    let mut xmax = (0..n).fold(zero, |m, i| max(m, x.at(i).scale(half).abs1()));
    let transposed = trans.is_transposed();
    let backward = upper != transposed;
    let position = |i: usize| if backward { n - 1 - i } else { i };
    let grow = if tscal != one {
        zero
    } else {
        let pivot = |j: usize| nounit.then(|| a.at(j, j).abs1());
        growth_bound((0..n).map(position).map(|j| (cnorm[j], pivot(j))), xmax, transposed)
    };
    if grow * tscal > smlnum {
        // No element can overflow.
        x.trsv(uplo, trans, diag, a);
        return one;
    }
    let mut scale = one;
    if xmax > bignum * half {
        scale = bignum * half / xmax;
        x.scal_real(scale);
        xmax = bignum;
    } else {
        xmax *= real(2.0);
    }
    let mut s = Solution { x, scale, xmax };
    let conj = trans.is_conj();
    let pivot = |j: usize| {
        if nounit { a.at(j, j).conj_if(conj).scale(tscal) } else { T::from_real(tscal) }
    };
    for j in (0..n).map(position) {
        if !transposed {
            if nounit || tscal != one {
                s.divide(j, pivot(j), cnorm[j], smlnum);
            }
            // Scale if adding a multiple of column j could overflow.
            let xj = x.at(j).abs1();
            if xj > one {
                let factor = one / xj;
                if cnorm[j] > (bignum - s.xmax) * factor {
                    x.scal_real(factor * half);
                    s.scale *= factor * half;
                }
            } else if xj * cnorm[j] > bignum - s.xmax {
                x.scal_real(half);
                s.scale *= half;
            }
            let rest = off(x, j);
            if !rest.is_empty() {
                let factor = -x.at(j).scale(tscal);
                let column = off(a.col(j), j);
                if conj {
                    (0..rest.len()).for_each(|i| {
                        rest.set(i, rest.at(i) + factor * column.at(i).conj());
                    });
                } else {
                    rest.axpy(factor, column);
                }
                s.xmax = rest.at(rest.iamax()).abs1();
            }
            continue;
        }
        // x[j] = b[j] - sum of a[k, j] * x[k]
        let xj = x.at(j).abs1();
        let mut uscal = T::from_real(tscal);
        let mut factor = one / max(s.xmax, one);
        let mut divided = false;
        if cnorm[j] > (bignum - xj) * factor {
            // x[j] could overflow.
            factor *= half;
            let pivot = pivot(j);
            let size = pivot.abs1();
            if size > one {
                // Divide by the pivot while adding up.
                factor = min(one, factor * size);
                uscal = ladiv(uscal, pivot);
                divided = true;
            }
            if factor < one {
                s.rescale(factor);
            }
        }
        let (column, rest) = (off(a.col(j), j), off(x, j));
        let sum = if uscal == T::ONE {
            if conj { column.dotc(rest) } else { column.dotu(rest) }
        } else {
            (0..rest.len())
                .fold(T::ZERO, |sum, i| sum + column.at(i).conj_if(conj) * uscal * rest.at(i))
        };
        if !divided {
            x.set(j, x.at(j) - sum);
            if nounit || tscal != one {
                s.divide(j, pivot(j), zero, smlnum);
            }
        } else {
            x.set(j, ladiv(x.at(j), pivot(j)) - sum);
        }
        s.xmax = max(s.xmax, x.at(j).abs1());
    }
    if tscal != one {
        cnorm.iter_mut().for_each(|v| *v *= one / tscal);
    }
    s.scale / tscal
}

/// The reciprocal of a bound of the elements that appear when a triangular system is
/// solved. `lines` has the norms off the diagonal and the diagonal elements, unless these are
/// all 1, in the order of the elimination; `xmax` is the largest element of the right-hand
/// side.
fn growth_bound<R: RealScalar>(
    lines: impl Iterator<Item = (R, Option<R>)>,
    xmax: R,
    transposed: bool,
) -> R {
    let (zero, one) = (R::ZERO, R::ONE);
    let smlnum = safmin::<R>() / prec();
    let mut grow = real::<R>(0.5) / max(xmax, smlnum);
    let mut xbnd = grow;
    let mut unit = false;
    for (norm, pivot) in lines {
        let Some(pivot) = pivot else {
            if !unit {
                grow = min(one, grow);
                unit = true;
            }
            if grow <= smlnum {
                return grow;
            }
            grow = if transposed { grow / (norm + one) } else { grow * (one / (norm + one)) };
            continue;
        };
        if grow <= smlnum {
            return grow;
        }
        if transposed {
            let xj = norm + one;
            grow = min(grow, xbnd / xj);
            if pivot < smlnum {
                xbnd = zero;
            } else if xj > pivot {
                xbnd *= pivot / xj;
            }
        } else {
            xbnd = if pivot >= smlnum { min(xbnd, min(one, pivot) * grow) } else { zero };
            grow = if pivot + norm >= smlnum { grow * (pivot / (pivot + norm)) } else { zero };
        }
    }
    match (unit, transposed) {
        (true, _) => grow,
        (false, true) => min(grow, xbnd),
        (false, false) => xbnd,
    }
}
