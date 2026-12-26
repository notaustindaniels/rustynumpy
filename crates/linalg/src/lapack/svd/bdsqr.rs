//! Singular values of small bidiagonal matrices by implicit QR sweeps
//! (`f2c_{s,d,c,z}_lapack.c`: `?bdsqr`, `?lasdq`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Uplo};

use super::dqds::lasq1;
use crate::lapack::util::{Direct, Pivot, eps, lartg, las2, lasr, lasv2, real, safmin};

/// An empty matrix, for vectors that are not wanted.
pub fn unused<T: BlasScalar>() -> Mat<T> {
    Mat::new(std::ptr::NonNull::dangling().as_ptr(), 0, 0, 1, 1)
}

/// The rotations of one sweep for one side.
struct Rotations<R> {
    c: Vec<R>,
    s: Vec<R>,
}

impl<R: RealScalar> Rotations<R> {
    fn new(n: usize) -> Self {
        Rotations { c: vec![R::ONE; n], s: vec![R::ZERO; n] }
    }
    fn set(&mut self, i: usize, c: R, s: R) {
        (self.c[i], self.s[i]) = (c, s);
    }
    /// Combine neighbouring rows of `a`, which has one more than there are rotations.
    unsafe fn rows<T: BlasScalar<Real = R>>(&self, direct: Direct, a: Mat<T>) {
        if a.cols() > 0 {
            lasr(Side::Left, Pivot::Variable, direct, &self.c, &self.s, a)
        }
    }
    /// Combine neighbouring columns of `a`.
    unsafe fn columns<T: BlasScalar<Real = R>>(&self, direct: Direct, a: Mat<T>) {
        if a.rows() > 0 {
            lasr(Side::Right, Pivot::Variable, direct, &self.c, &self.s, a)
        }
    }
}

/// Turn a lower bidiagonal matrix into an upper one by rotations of its rows, which
/// are passed to `keep`.
pub(super) fn lower_to_upper<R: RealScalar>(
    d: &mut [R],
    e: &mut [R],
    mut keep: impl FnMut(usize, R, R),
) {
    for i in 0..d.len().saturating_sub(1) {
        let (c, s, r) = lartg(d[i], e[i]);
        d[i] = r;
        e[i] = s * d[i + 1];
        d[i + 1] = c * d[i + 1];
        keep(i, c, s);
    }
}

/// The singular values of the bidiagonal matrix `B` with the diagonal `d` and `e`
/// next to it, in decreasing order in `d`. If `B = Q * S * P^T`, `vt` becomes
/// `P^T * vt`, `u` becomes `u * Q` and `c` becomes `Q^T * c`. `e` is destroyed.
///
/// Matrices without elements are left alone, see [`unused`]; without any, this is
/// the faster dqds algorithm. Returns 0, or the number of elements of `e` that did
/// not converge to zero.
pub unsafe fn bdsqr<V, C>(
    uplo: Uplo,
    d: &mut [V::Real],
    e: &mut [V::Real],
    vt: Mat<V>,
    u: Mat<V>,
    c: Mat<C>,
) -> usize
where
    V: BlasScalar,
    C: BlasScalar<Real = V::Real>,
{
    let n = d.len();
    if n == 0 {
        return 0;
    }
    let e = &mut e[..n - 1];
    let fits = |empty: bool, len: usize| empty || len == n;
    assert!(
        fits(vt.is_empty(), vt.rows()) && fits(u.is_empty(), u.cols()),
        "bdsqr: vectors do not fit"
    );
    assert!(fits(c.is_empty(), c.rows()), "bdsqr: matrix does not fit");
    if n > 1 {
        let vectors = !(vt.is_empty() && u.is_empty() && c.is_empty());
        // The QR algorithm does what dqds could not.
        if !vectors && lasq1(d, e) == 0 {
            return 0;
        }
        let info = sweeps(uplo, d, e, vt, u, c);
        if info != 0 {
            return info;
        }
    }
    for (i, d) in d.iter_mut().enumerate() {
        if *d < V::Real::ZERO {
            *d = -*d;
            if vt.cols() > 0 {
                vt.row(i).scal_real(-V::Real::ONE);
            }
        } else if *d == V::Real::ZERO {
            // No negative zeros.
            *d = V::Real::ZERO;
        }
    }
    // Every exchange moves the smallest value to its final place.
    for last in (1..n).rev() {
        let mut smallest = 0;
        for j in 1..=last {
            if d[j] <= d[smallest] {
                smallest = j;
            }
        }
        if smallest != last {
            d.swap(smallest, last);
            exchange(vt, u, c, smallest, last);
        }
    }
    0
}

/// Reduce `e` to zero.
unsafe fn sweeps<V, C>(
    uplo: Uplo,
    d: &mut [V::Real],
    e: &mut [V::Real],
    vt: Mat<V>,
    u: Mat<V>,
    c: Mat<C>,
) -> usize
where
    V: BlasScalar,
    C: BlasScalar<Real = V::Real>,
{
    let (zero, one) = (V::Real::ZERO, V::Real::ONE);
    let n = d.len();
    let size = V::Real::from_usize(n);
    let eps = eps::<V::Real>();
    // Rotations of the last sweep for `vt`, and for `u` and `c`.
    let (mut right, mut left) = (Rotations::new(n - 1), Rotations::new(n - 1));
    if uplo == Uplo::Lower {
        lower_to_upper(d, e, |i, c, s| left.set(i, c, s));
        left.columns(Direct::Forward, u);
        left.rows(Direct::Forward, c);
    }

    // Singular values are computed to this relative accuracy.
    let limit = RealScalar::min(real(100.0), eps.powf(real(-0.125)));
    let tol = RealScalar::max(real(10.0), limit) * eps;
    // A lower bound of the smallest singular value.
    let mut mu = d[0].abs();
    let mut sminoa = mu;
    for i in 1..n {
        if sminoa == zero {
            break;
        }
        mu = d[i].abs() * (mu / (mu + e[i - 1].abs()));
        sminoa = RealScalar::min(sminoa, mu);
    }
    sminoa /= size.sqrt();
    let six = real::<V::Real>(6.0);
    let thresh = RealScalar::max(tol * sminoa, six * (size * (size * safmin::<V::Real>())));

    // Each sweep costs as many steps as its block is long. The limit is `6 * n * n`.
    let mut left_over = 6 * n as u128 * n as u128;
    // The block of the last sweep, and whether bulges are chased downwards.
    let mut old = None;
    let mut down = true;
    // The part from `m` on is diagonal.
    let mut m = n;
    'sweeps: while m > 1 {
        // The last block without zeros next to the diagonal: `ll..m`.
        let mut ll = 0;
        let mut smax = d[m - 1].abs();
        for i in (0..m - 1).rev() {
            let (abss, abse) = (d[i].abs(), e[i].abs());
            if abse <= thresh {
                e[i] = zero;
                ll = i + 1;
                break;
            }
            smax = RealScalar::max(RealScalar::max(smax, abss), abse);
        }
        if ll == m - 1 {
            m -= 1;
            continue;
        }
        if ll == m - 2 {
            let r = lasv2(d[ll], e[ll], d[ll + 1]);
            (d[ll], e[ll], d[ll + 1]) = (r.ssmax, zero, r.ssmin);
            if vt.cols() > 0 {
                vt.row(ll).rot(vt.row(ll + 1), r.csr, r.snr);
            }
            if u.rows() > 0 {
                u.col(ll).rot(u.col(ll + 1), r.csl, r.snl);
            }
            if c.cols() > 0 {
                c.row(ll).rot(c.row(ll + 1), r.csl, r.snl);
            }
            m -= 2;
            continue;
        }

        // For a new block, chase the bulge from its large end to the small one.
        if old.is_none_or(|(oldll, oldm)| ll >= oldm || m <= oldll) {
            down = d[ll].abs() >= d[m - 1].abs();
        }
        // Convergence tests, which also give a lower bound of the smallest singular
        // value of the block.
        let mut sminl;
        if down {
            if e[m - 2].abs() <= tol * d[m - 1].abs() {
                e[m - 2] = zero;
                continue;
            }
            let mut mu = d[ll].abs();
            sminl = mu;
            for i in ll..m - 1 {
                if e[i].abs() <= tol * mu {
                    e[i] = zero;
                    continue 'sweeps;
                }
                mu = d[i + 1].abs() * (mu / (mu + e[i].abs()));
                sminl = RealScalar::min(sminl, mu);
            }
        } else {
            if e[ll].abs() <= tol * d[ll].abs() {
                e[ll] = zero;
                continue;
            }
            let mut mu = d[m - 1].abs();
            sminl = mu;
            for i in (ll..m - 1).rev() {
                if e[i].abs() <= tol * mu {
                    e[i] = zero;
                    continue 'sweeps;
                }
                mu = d[i].abs() * (mu / (mu + e[i].abs()));
                sminl = RealScalar::min(sminl, mu);
            }
        }
        old = Some((ll, m));

        // Do not shift if that would ruin the relative accuracy.
        let mut shift = zero;
        let bound = RealScalar::max(eps, tol * real(0.01));
        let ruined = size * tol * (sminl / smax) <= bound;
        if !ruined {
            let first;
            (first, shift) = if down {
                (d[ll].abs(), las2(d[m - 2], e[m - 2], d[m - 1]).0)
            } else {
                (d[m - 1].abs(), las2(d[ll], e[ll], d[ll + 1]).0)
            };
            if first > zero && (shift / first) * (shift / first) < eps {
                shift = zero;
            }
        }
        let steps = (m - 1 - ll) as u128;
        if left_over < steps {
            return e.iter().filter(|e| **e != zero).count();
        }
        left_over -= steps;

        let small = |v: V::Real| if v.abs() <= thresh { zero } else { v };
        let pull = |v: V::Real| (v.abs() - shift) * (one.copysign(v) + shift / v);
        match (down, shift == zero) {
            (true, true) => {
                let (mut cs, mut oldcs, mut oldsn) = (one, one, zero);
                for i in ll..m - 1 {
                    let (c, sn, r) = lartg(d[i] * cs, e[i]);
                    cs = c;
                    if i > ll {
                        e[i - 1] = oldsn * r;
                    }
                    (oldcs, oldsn, d[i]) = lartg(oldcs * r, d[i + 1] * sn);
                    right.set(i - ll, cs, sn);
                    left.set(i - ll, oldcs, oldsn);
                }
                let h = d[m - 1] * cs;
                d[m - 1] = h * oldcs;
                e[m - 2] = small(h * oldsn);
            }
            (false, true) => {
                let (mut cs, mut oldcs, mut oldsn) = (one, one, zero);
                for i in (ll + 1..m).rev() {
                    let (c, sn, r) = lartg(d[i] * cs, e[i - 1]);
                    cs = c;
                    if i < m - 1 {
                        e[i] = oldsn * r;
                    }
                    (oldcs, oldsn, d[i]) = lartg(oldcs * r, d[i - 1] * sn);
                    left.set(i - ll - 1, cs, -sn);
                    right.set(i - ll - 1, oldcs, -oldsn);
                }
                let h = d[ll] * cs;
                d[ll] = h * oldcs;
                e[ll] = small(h * oldsn);
            }
            (true, false) => {
                let (mut f, mut g) = (pull(d[ll]), e[ll]);
                for i in ll..m - 1 {
                    let (cosr, sinr, r) = lartg(f, g);
                    if i > ll {
                        e[i - 1] = r;
                    }
                    f = cosr * d[i] + sinr * e[i];
                    e[i] = cosr * e[i] - sinr * d[i];
                    g = sinr * d[i + 1];
                    d[i + 1] *= cosr;
                    let (cosl, sinl, r) = lartg(f, g);
                    d[i] = r;
                    f = cosl * e[i] + sinl * d[i + 1];
                    d[i + 1] = cosl * d[i + 1] - sinl * e[i];
                    if i < m - 2 {
                        g = sinl * e[i + 1];
                        e[i + 1] *= cosl;
                    }
                    right.set(i - ll, cosr, sinr);
                    left.set(i - ll, cosl, sinl);
                }
                e[m - 2] = small(f);
            }
            (false, false) => {
                let (mut f, mut g) = (pull(d[m - 1]), e[m - 2]);
                for i in (ll + 1..m).rev() {
                    let (cosr, sinr, r) = lartg(f, g);
                    if i < m - 1 {
                        e[i] = r;
                    }
                    f = cosr * d[i] + sinr * e[i - 1];
                    e[i - 1] = cosr * e[i - 1] - sinr * d[i];
                    g = sinr * d[i - 1];
                    d[i - 1] *= cosr;
                    let (cosl, sinl, r) = lartg(f, g);
                    d[i] = r;
                    f = cosl * e[i - 1] + sinl * d[i - 1];
                    d[i - 1] = cosl * d[i - 1] - sinl * e[i - 1];
                    if i > ll + 1 {
                        g = sinl * e[i - 2];
                        e[i - 2] *= cosl;
                    }
                    left.set(i - ll - 1, cosr, -sinr);
                    right.set(i - ll - 1, cosl, -sinl);
                }
                e[ll] = small(f);
            }
        }
        let direct = if down { Direct::Forward } else { Direct::Backward };
        let len = m - ll;
        if vt.cols() > 0 {
            right.rows(direct, vt.sub(ll, 0, len, vt.cols()));
        }
        if u.rows() > 0 {
            left.columns(direct, u.sub(0, ll, u.rows(), len));
        }
        if c.cols() > 0 {
            left.rows(direct, c.sub(ll, 0, len, c.cols()));
        }
    }
    0
}

/// [`bdsqr`] for an upper bidiagonal matrix that may have one column more than
/// rows, with the values in increasing order. `d` has `n` elements; `e` has `n` then,
/// and at least `n - 1` otherwise.
///
/// `vt` has as many rows as the matrix has columns. Its last row then belongs to the
/// null space. All elements of `e` are destroyed.
pub unsafe fn lasdq<V, C>(
    extra_column: bool,
    d: &mut [V::Real],
    e: &mut [V::Real],
    vt: Mat<V>,
    u: Mat<V>,
    c: Mat<C>,
) -> usize
where
    V: BlasScalar,
    C: BlasScalar<Real = V::Real>,
{
    let n = d.len();
    if n == 0 {
        return 0;
    }
    let mut uplo = Uplo::Upper;
    let mut rows = vt;
    if extra_column {
        // Rotations of columns make the matrix lower bidiagonal and the additional
        // column zero.
        uplo = Uplo::Lower;
        let mut rotations = Rotations::new(n);
        lower_to_upper(d, e, |i, c, s| rotations.set(i, c, s));
        let (cs, sn, r) = lartg(d[n - 1], e[n - 1]);
        (d[n - 1], e[n - 1]) = (r, V::Real::ZERO);
        rotations.set(n - 1, cs, sn);
        rotations.rows(Direct::Forward, vt);
        if !vt.is_empty() {
            rows = vt.sub(0, 0, n, vt.cols());
        }
    }
    let info = bdsqr(uplo, d, e, rows, u, c);
    for i in 0..n {
        let mut smallest = i;
        for j in i + 1..n {
            if d[j] < d[smallest] {
                smallest = j;
            }
        }
        if smallest != i {
            d.swap(smallest, i);
            exchange(rows, u, c, smallest, i);
        }
    }
    info
}

/// Exchange two singular values: rows of `vt` and `c`, and columns of `u`.
unsafe fn exchange<V, C>(vt: Mat<V>, u: Mat<V>, c: Mat<C>, i: usize, j: usize)
where
    V: BlasScalar,
    C: BlasScalar,
{
    if vt.cols() > 0 {
        vt.row(i).swap(vt.row(j));
    }
    if u.rows() > 0 {
        u.col(i).swap(u.col(j));
    }
    if c.cols() > 0 {
        c.row(i).swap(c.row(j));
    }
}
