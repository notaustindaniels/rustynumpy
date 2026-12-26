//! Balancing (`f2c_{s,d,c,z}_lapack.c`: `?gebal`, `?gebak`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side};

use crate::lapack::util::{prec, real, safmin};

/// The similarity transformation [`gebal`] has applied.
#[derive(Clone, Debug, PartialEq)]
pub struct Balancing<R> {
    /// First row and column that is not isolated.
    pub ilo: usize,
    /// End of the rows and columns that are not isolated: LAPACK's 1-based `ihi`.
    /// The matrix is upper triangular outside of `ilo..ihi`.
    pub ihi: usize,
    /// Row and column `i` was exchanged with this one: for `i >= ihi` from the last
    /// one down, then for `i < ilo` from the first one up. `i` itself in between.
    pub exchanged: Vec<usize>,
    /// Column `i` was multiplied and row `i` divided by this power of two.
    pub scale: Vec<R>,
}

/// Balance a square matrix: with `permute`, move the eigenvalues that can be read off
/// to the beginning and the end of the diagonal; with `scale`, make the norms of the
/// rows and columns in between similar. The eigenvalues stay the same.
///
/// This is the algorithm of the LAPACK that NumPy is compiled with. It compares
/// Euclidean norms, where `lapack_lite` adds up moduli, and searches for isolated
/// eigenvalues in another order, which decides about the order of the results of
/// `numpy.linalg.eigvals` for matrices that are triangular up to a permutation.
///
/// Scaling stops at the first row or column with a NaN.
pub unsafe fn gebal<T: BlasScalar>(permute: bool, scale: bool, a: Mat<T>) -> Balancing<T::Real> {
    let n = a.order();
    let one = T::Real::ONE;
    let mut out = Balancing { ilo: 0, ihi: n, exchanged: (0..n).collect(), scale: vec![one; n] };
    if n == 0 {
        return out;
    }
    if permute && isolate(a, &mut out) {
        return out;
    }
    if scale {
        equilibrate(a, &mut out);
    }
    out
}

/// Look for rows and columns that isolate an eigenvalue. True if nothing is left.
unsafe fn isolate<T: BlasScalar>(a: Mat<T>, out: &mut Balancing<T::Real>) -> bool {
    let n = a.order();
    // Columns are complete down to the last active row, rows from the first
    // active column on: elsewhere there are zeros.
    let exchange = |i: usize, to: usize, k: usize, l: usize| {
        if i != to {
            a.col(i).sub(0, l).swap(a.col(to).sub(0, l));
            a.row(i).from(k).swap(a.row(to).from(k));
        }
    };
    let (mut k, mut l) = (0, n);
    let mut again = true;
    while again {
        again = false;
        for i in (0..l).rev() {
            if (0..l).any(|j| i != j && a.at(i, j) != T::ZERO) {
                continue;
            }
            out.exchanged[l - 1] = i;
            exchange(i, l - 1, k, l);
            again = true;
            if l == 1 {
                (out.ilo, out.ihi) = (0, 1);
                return true;
            }
            l -= 1;
        }
    }
    again = true;
    while again {
        again = false;
        let first = k;
        for j in first..l {
            if (k..l).any(|i| i != j && a.at(i, j) != T::ZERO) {
                continue;
            }
            out.exchanged[k] = j;
            exchange(j, k, k, l);
            again = true;
            k += 1;
        }
    }
    (out.ilo, out.ihi) = (k, l);
    false
}

/// Scale the rows and columns `ilo..ihi`.
unsafe fn equilibrate<T: BlasScalar>(a: Mat<T>, out: &mut Balancing<T::Real>) {
    let (zero, one) = (T::Real::ZERO, T::Real::ONE);
    let max = |x: T::Real, y: T::Real| RealScalar::max(x, y);
    let min = |x: T::Real, y: T::Real| RealScalar::min(x, y);
    let radix = real::<T::Real>(2.0);
    let sfmin1 = safmin::<T::Real>() / prec();
    let sfmax1 = one / sfmin1;
    let sfmin2 = sfmin1 * radix;
    let sfmax2 = one / sfmin2;
    let (k, l) = (out.ilo, out.ihi);
    let mut again = true;
    while again {
        again = false;
        for i in k..l {
            let column = a.col(i).sub(0, l);
            let row = a.row(i).from(k);
            let mut c = column.from(k).nrm2();
            let mut r = row.sub(0, l - k).nrm2();
            let mut ca = column.at(column.iamax()).abs();
            let mut ra = row.at(row.iamax()).abs();
            if c == zero || r == zero {
                continue;
            }
            if (c + ca + r + ra).is_nan() {
                return;
            }
            let mut g = r / radix;
            let mut f = one;
            let s = c + r;
            while c < g && max(f, max(c, ca)) < sfmax2 && min(r, min(g, ra)) > sfmin2 {
                f *= radix;
                c *= radix;
                ca *= radix;
                r /= radix;
                g /= radix;
                ra /= radix;
            }
            g = c / radix;
            while g >= r && max(r, ra) < sfmax2 && min(min(f, c), min(g, ca)) > sfmin2 {
                f /= radix;
                c /= radix;
                g /= radix;
                ca /= radix;
                r *= radix;
                ra *= radix;
            }
            let old = out.scale[i];
            if c + r >= real::<T::Real>(0.95) * s
                || (f < one && old < one && f * old <= sfmin1)
                || (f > one && old > one && old >= sfmax1 / f)
            {
                continue;
            }
            out.scale[i] *= f;
            again = true;
            row.scal_real(one / f);
            column.scal_real(f);
        }
    }
}

/// Turn eigenvectors of the balanced matrix, the columns of `v`, into those of the
/// original one: right ones for [`Side::Right`], left ones for [`Side::Left`].
pub unsafe fn gebak<T: BlasScalar>(balancing: &Balancing<T::Real>, side: Side, v: Mat<T>) {
    let Balancing { ilo, ihi, exchanged, scale } = balancing;
    assert_eq!(scale.len(), v.rows(), "gebak: the matrix does not fit");
    if v.is_empty() {
        return;
    }
    for (i, &s) in scale.iter().enumerate().take(*ihi).skip(*ilo) {
        if s != T::Real::ONE {
            v.row(i).scal_real(if side == Side::Right { s } else { T::Real::ONE / s });
        }
    }
    for i in (0..*ilo).rev().chain(*ihi..scale.len()) {
        if exchanged[i] != i {
            v.row(i).swap(v.row(exchanged[i]));
        }
    }
}
