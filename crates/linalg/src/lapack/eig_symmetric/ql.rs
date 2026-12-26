//! Eigenvalues of symmetric tridiagonal matrices by QL iteration
//! (`f2c_{s,d,c,z}_lapack.c`: `?sterf`, `?steqr`).
//!
//! LAPACK chooses between QL and QR iteration for each part of the matrix, according
//! to which end has the smaller diagonal element. QR iteration is QL iteration on
//! the matrix with rows and columns in the opposite order, so here the arrays are
//! turned around instead of having a second copy of the algorithm.

use std::ops::Range;

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Vector};

use super::Compz;
use crate::lapack::util::{
    Direct, Kind, Norm, Pivot, eps, lae2, laev2, lanst, lapy2, lartg, lascl, lasr, lasrt, real,
    safmin,
};

/// Iterations allowed per eigenvalue, on average.
const MAX_ITERATIONS: usize = 30;

/// Multiply all numbers by `to / from`.
pub(super) fn rescale<R: RealScalar>(from: R, to: R, x: &mut [R]) {
    let len = x.len();
    // SAFETY: the view covers the slice.
    unsafe { lascl(Kind::General, from, to, Mat::from_slice(x, len, 1, len)) }
}

/// What both algorithms have around the iteration: they cut the matrix where the
/// off-diagonal is negligible and scale each part.
struct Parts<R> {
    /// The largest and smallest norm that needs no scaling.
    ssfmax: R,
    ssfmin: R,
    /// Iterations left.
    budget: usize,
    /// Whether the iteration works with the squares of `e`, as in `sterf`. That routine also
    /// does not look for zeros in `e` (so that one next to a NaN in `d` cuts nothing), and does
    /// not undo the scaling of `e`.
    squares: bool,
    /// The norm that decides about scaling. For most matrices the choice shows only in signs of
    /// eigenvectors.
    norm: Norm,
}

impl<R: RealScalar> Parts<R> {
    fn new(n: usize, squares: bool, norm: Norm) -> Self {
        let (eps, safmin) = (eps::<R>(), safmin::<R>());
        Parts {
            ssfmax: (R::ONE / safmin).sqrt() / real(3.0),
            ssfmin: safmin.sqrt() / (eps * eps),
            budget: n.saturating_mul(MAX_ITERATIONS),
            squares,
            norm,
        }
    }

    /// Call `solve` for each part of more than one row, with its scaled diagonals, the
    /// position of its first row, and whether they were turned around. Returns the number
    /// of elements of `e` that are not zero if the iterations did not suffice.
    fn run(
        mut self,
        d: &mut [R],
        e: &mut [R],
        mut solve: impl FnMut(&mut [R], &mut [R], usize, bool, &mut usize),
    ) -> usize {
        let n = d.len();
        let mut start = 0;
        while start < n {
            let Range { start: first, end } = self.next_part(d, e, start);
            start = end;
            if end < n {
                e[end - 1] = R::ZERO;
            }
            if end - first < 2 {
                continue;
            }
            let (d, off) = (&mut d[first..end], &mut e[first..end - 1]);
            let anorm = lanst(self.norm, d, off);
            if anorm == R::ZERO {
                continue;
            }
            let scaled = if anorm > self.ssfmax {
                Some(self.ssfmax)
            } else if anorm < self.ssfmin {
                Some(self.ssfmin)
            } else {
                None
            };
            if let Some(to) = scaled {
                rescale(anorm, to, d);
                rescale(anorm, to, off);
            }
            let turned = d[d.len() - 1].abs() < d[0].abs();
            if turned {
                d.reverse();
                off.reverse();
            }
            solve(d, off, first, turned, &mut self.budget);
            if turned {
                d.reverse();
                off.reverse();
            }
            if let Some(from) = scaled {
                rescale(from, anorm, d);
                if !self.squares {
                    rescale(from, anorm, off);
                }
            }
            if self.budget == 0 {
                return e.iter().filter(|&&v| v != R::ZERO).count();
            }
        }
        0
    }

    /// The rows from `start` up to the next negligible element of `e`.
    fn next_part(&self, d: &[R], e: &[R], start: usize) -> Range<usize> {
        let n = d.len();
        let small = |m: &usize| {
            let m = *m;
            let v = e[m].abs();
            (!self.squares && v == R::ZERO)
                || v <= d[m].abs().sqrt() * d[m + 1].abs().sqrt() * eps::<R>()
        };
        start..(start..n - 1).find(small).map_or(n, |m| m + 1)
    }
}

/// Eigenvalues in increasing order of the symmetric tridiagonal matrix with the
/// diagonal `d` and the off-diagonal `e`, by the variant of the QL algorithm without
/// square roots of Pal, Walker and Kahan.
///
/// `d` is overwritten with the eigenvalues, `e` is destroyed. Returns 0, or how many
/// elements of `e` have not converged to zero after 30 `n` iterations; `d` is of no use
/// then.
pub fn sterf<R: RealScalar>(d: &mut [R], e: &mut [R]) -> usize {
    let n = d.len();
    assert_eq!(e.len(), n.max(1) - 1, "sterf: lengths");
    let info = Parts::new(n, true, Norm::Max).run(d, e, |d, e, _, _, budget| {
        e.iter_mut().for_each(|v| *v = *v * *v);
        ql_values(d, e, budget)
    });
    if info == 0 {
        lasrt(false, d);
    }
    info
}

/// QL iteration on a part of the matrix, with the squares of the off-diagonal in `e`.
fn ql_values<R: RealScalar>(d: &mut [R], e: &mut [R], budget: &mut usize) {
    let eps2 = eps::<R>() * eps::<R>();
    let two = real::<R>(2.0);
    let last = d.len() - 1;
    let mut l = 0;
    while l <= last {
        // Look for a small subdiagonal element.
        let small = |m: &usize| e[*m].abs() <= eps2 * (d[*m] * d[*m + 1]).abs();
        let m = (l..last).find(small).unwrap_or(last);
        if m < last {
            e[m] = R::ZERO;
        }
        if m == l {
            // An eigenvalue.
            l += 1;
            continue;
        }
        if m == l + 1 {
            (d[l], d[l + 1]) = lae2(d[l], e[l].sqrt(), d[l + 1]);
            e[l] = R::ZERO;
            l += 2;
            continue;
        }
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        // Form the shift.
        let p = d[l];
        let rte = e[l].sqrt();
        let sigma = (d[l + 1] - p) / (rte * two);
        let r = lapy2(sigma, R::ONE);
        let sigma = p - rte / (sigma + r.copysign(sigma));
        let (mut c, mut s) = (R::ONE, R::ZERO);
        let mut gamma = d[m] - sigma;
        let mut p = gamma * gamma;
        for i in (l..m).rev() {
            let bb = e[i];
            let r = p + bb;
            if i != m - 1 {
                e[i + 1] = s * r;
            }
            let oldc = c;
            c = p / r;
            s = bb / r;
            let oldgam = gamma;
            let alpha = d[i];
            gamma = c * (alpha - sigma) - s * oldgam;
            d[i + 1] = oldgam + (alpha - gamma);
            p = if c != R::ZERO { gamma * gamma / c } else { oldc * bb };
        }
        e[l] = s * p;
        d[l] = sigma + gamma;
    }
}

/// Eigenvalues in increasing order and, depending on `compz`, eigenvectors of the
/// symmetric tridiagonal matrix `T` with the diagonal `d` and the off-diagonal `e`,
/// by QL iteration.
///
/// With [`Compz::Identity`] the `n` by `n` matrix `z` is overwritten with the
/// eigenvectors of `T`. With [`Compz::Vectors`] it is multiplied by them from the
/// right (it may have any number of rows then): if it was the `Q` of
/// [`sytrd`](super::sytrd), it becomes the eigenvectors of the original matrix. For
/// [`Compz::None`] it is not used.
///
/// `d` is overwritten with the eigenvalues, `e` is destroyed. Returns 0, or how many
/// elements of `e` have not converged to zero after 30 `n` iterations. In that case `d`
/// and `e` are a tridiagonal matrix that is similar to `T`, and `z` holds the
/// transformation.
pub unsafe fn steqr<T: BlasScalar>(
    compz: Compz,
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Mat<T>,
) -> usize {
    let n = d.len();
    assert_eq!(e.len(), n.max(1) - 1, "steqr: lengths");
    let vectors = compz != Compz::None;
    assert!(!vectors || z.cols() == n, "steqr: size of z");
    if compz == Compz::Identity {
        assert_eq!(z.rows(), n, "steqr: size of z");
        z.fill(T::ZERO, T::ONE);
    }
    let z = vectors.then_some(z);
    let mut rotations = (vec![T::Real::ONE; e.len()], vec![T::Real::ZERO; e.len()]);
    // Current versions of LAPACK differ here between real and complex types.
    let norm = if T::IS_COMPLEX { Norm::Inf } else { Norm::Max };
    let info = Parts::new(n, false, norm).run(d, e, |d, e, first, turned, budget| {
        let z = z.map(|z| {
            let z = z.sub(0, first, z.rows(), d.len());
            if turned { turn_columns(z) } else { z }
        });
        ql_vectors(d, e, z, turned, &mut rotations, budget)
    });
    if info != 0 {
        return info;
    }
    match z {
        None => lasrt(false, d),
        Some(z) => sort_with_vectors(d, z),
    }
    0
}

/// The columns in the opposite order.
fn turn_columns<T: Copy>(z: Mat<T>) -> Mat<T> {
    if z.is_empty() {
        return z;
    }
    Mat::new(z.at_ptr(0, z.cols() - 1), z.rows(), z.cols(), z.rs(), -z.cs())
}

/// QL iteration on a part of the matrix and the columns `z` that belong to it.
unsafe fn ql_vectors<T: BlasScalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Option<Mat<T>>,
    turned: bool,
    (cs, sn): &mut (Vec<T::Real>, Vec<T::Real>),
    budget: &mut usize,
) {
    let (zero, one, two) = (T::Real::ZERO, T::Real::ONE, real::<T::Real>(2.0));
    let eps2 = eps::<T::Real>() * eps::<T::Real>();
    let safmin = safmin::<T::Real>();
    let last = d.len() - 1;
    let mut l = 0;
    while l <= last {
        // Look for a small subdiagonal element.
        let small = |m: &usize| e[*m] * e[*m] <= eps2 * d[*m].abs() * d[*m + 1].abs() + safmin;
        let m = (l..last).find(small).unwrap_or(last);
        if m < last {
            e[m] = zero;
        }
        if m == l {
            // An eigenvalue.
            l += 1;
            continue;
        }
        // Apply the rotations `l..m` to the columns `l..=m`.
        let rotate = |cs: &[T::Real], sn: &[T::Real]| {
            if let Some(z) = z {
                let z = z.sub(0, l, z.rows(), m - l + 1);
                lasr(Side::Right, Pivot::Variable, Direct::Backward, &cs[l..m], &sn[l..m], z);
            }
        };
        if m == l + 1 {
            // Seen from the upper left, whatever the direction, for the sake of signs.
            let (i, j) = if turned { (l + 1, l) } else { (l, l + 1) };
            let (rt1, rt2, c, s) = laev2(d[i], e[l], d[j]);
            (d[i], d[j]) = (rt1, rt2);
            e[l] = zero;
            (cs[l], sn[l]) = (c, if turned { -s } else { s });
            rotate(cs, sn);
            l += 2;
            continue;
        }
        if *budget == 0 {
            return;
        }
        *budget -= 1;
        // Form the shift.
        let p = d[l];
        let g = (d[l + 1] - p) / (e[l] * two);
        let r = lapy2(g, one);
        let mut g = d[m] - p + e[l] / (g + r.copysign(g));
        let (mut s, mut c, mut p) = (one, one, zero);
        for i in (l..m).rev() {
            let f = s * e[i];
            let b = c * e[i];
            let r;
            (c, s, r) = lartg(g, f);
            if i != m - 1 {
                e[i + 1] = r;
            }
            g = d[i + 1] - p;
            let r = (d[i] - g) * s + c * two * b;
            p = s * r;
            d[i + 1] = g + p;
            g = c * r - b;
            (cs[i], sn[i]) = (c, -s);
        }
        rotate(cs, sn);
        d[l] -= p;
        e[l] = g;
    }
}

/// Sort eigenvalues into increasing order together with the columns of `z`, by
/// selection, which needs the fewest exchanges of columns.
pub(super) unsafe fn sort_with_vectors<T: BlasScalar>(d: &mut [T::Real], z: Mat<T>) {
    for i in 0..d.len() {
        let mut k = i;
        for j in i + 1..d.len() {
            if d[j] < d[k] {
                k = j;
            }
        }
        if k != i {
            d.swap(i, k);
            let (x, y): (Vector<T>, Vector<T>) = (z.col(i), z.col(k));
            x.swap(y);
        }
    }
}
