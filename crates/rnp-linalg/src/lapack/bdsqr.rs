//! Singular values and vectors of real bidiagonal matrices by the implicit
//! zero-shift QR algorithm: `xBDSQR`, `xLASDQ`.
//!
//! LAPACK keeps the right singular vectors as rows of `VT` and applies rotations
//! to pairs of rows. Here they are the columns of `V`, which is easier on the
//! cache and lets both sides share [`rotate_columns`]; the arithmetic is the same.

use super::Error;
use super::lasq::lasq1;
use super::rotations::{lartg, las2, lasv2, rotate_columns};
use crate::blas::level1::{rot_v, scal_v, swap_v};
use crate::scalar::{Real, fmax, fmin, lit, sign};
use crate::view::Mat;
use rnp_math::Float;

/// Limits the number of sweeps to `MAXITR * n^2`.
const MAXITR: usize = 6;

/// Computes the singular values, in descending order, of the bidiagonal matrix `B`
/// with diagonal `d` and off-diagonal `e` (`xBDSQR`), and for `B = Q * S * P^T`
/// replaces `v` by `v * P` and `u` by `u * Q`. `B` is lower bidiagonal if `lower`
/// is set. Pass matrices without rows if the vectors are not needed. `e` is
/// destroyed.
///
/// LAPACK's third matrix, `C := Q^T * C`, is not needed: handing over `C^T` as `u`
/// does the same.
pub(crate) fn bdsqr<R: Real>(
    lower: bool,
    d: &mut [R],
    e: &mut [R],
    v: Mat<'_, R>,
    u: Mat<'_, R>,
) -> Result<(), Error> {
    let n = d.len();
    assert!(e.len() + 1 >= n && (v.rows() == 0 || v.cols() == n));
    assert!(u.rows() == 0 || u.cols() == n);
    if n == 0 {
        return Ok(());
    }
    if n > 1 {
        let e = &mut e[..n - 1];
        if v.rows() == 0 && u.rows() == 0 && lasq1(d, e) {
            // Otherwise the QR iteration carries on from where dqds gave up.
            return Ok(());
        }
        if lower {
            make_upper(d, e, u);
        }
        iterate(d, e, v, u)?;
    }
    for i in 0..n {
        if d[i] == R::ZERO {
            // Avoids -0.
            d[i] = R::ZERO;
        }
        if d[i] < R::ZERO {
            d[i] = -d[i];
            if v.rows() > 0 {
                scal_v(-R::ONE, v.col(i));
            }
        }
    }
    // Sort into descending order: insertion sort, but with only one swap per
    // singular vector.
    for i in 0..n - 1 {
        let last = n - 1 - i;
        let (mut at, mut smin) = (0, d[0]);
        for (j, &x) in d.iter().enumerate().take(last + 1).skip(1) {
            if x <= smin {
                (at, smin) = (j, x);
            }
        }
        if at != last {
            d[at] = d[last];
            d[last] = smin;
            swap_columns(v, at, last);
            swap_columns(u, at, last);
        }
    }
    Ok(())
}

fn swap_columns<R: Real>(a: Mat<'_, R>, i: usize, j: usize) {
    if a.rows() > 0 {
        swap_v(a.col(i), a.col(j));
    }
}

/// Rotates columns `i` and `i + 1` with a routine of the BLAS, which rounds products less often
/// than [`rotate_columns`] does.
fn rotate_pair<R: Real>(a: Mat<'_, R>, i: usize, c: R, s: R) {
    if a.rows() > 0 {
        rot_v(a.col(i), a.col(i + 1), c, s);
    }
}

/// `rotate_columns` for columns `first..=last`, if there are any rows.
fn rotate<R: Real>(forward: bool, c: &[R], s: &[R], a: Mat<'_, R>, first: usize) {
    if a.rows() > 0 {
        rotate_columns(forward, c, s, a.sub(0, first, a.rows(), c.len() + 1));
    }
}

/// Turns a lower bidiagonal matrix into an upper bidiagonal one by rotations from
/// the left, which are applied to the columns of `u`.
fn make_upper<R: Real>(d: &mut [R], e: &mut [R], u: Mat<'_, R>) {
    let n = d.len();
    let (mut c, mut s) = (vec![R::ZERO; n - 1], vec![R::ZERO; n - 1]);
    lower_to_upper(d, e, &mut c, &mut s);
    rotate(true, &c, &s, u, 0);
}

/// The rotations that turn a lower bidiagonal matrix into an upper bidiagonal one.
pub(super) fn lower_to_upper<R: Real>(d: &mut [R], e: &mut [R], c: &mut [R], s: &mut [R]) {
    for i in 0..d.len() - 1 {
        let (cs, sn, r) = lartg(d[i], e[i]);
        d[i] = r;
        e[i] = sn * d[i + 1];
        d[i + 1] = cs * d[i + 1];
        c[i] = cs;
        s[i] = sn;
    }
}

/// Rotations of one sweep, for both sides.
struct Sweep<R> {
    cr: Vec<R>,
    sr: Vec<R>,
    cl: Vec<R>,
    sl: Vec<R>,
}

impl<R: Real> Sweep<R> {
    fn put(&mut self, i: usize, cr: R, sr: R, cl: R, sl: R) {
        self.cr[i] = cr;
        self.sr[i] = sr;
        self.cl[i] = cl;
        self.sl[i] = sl;
    }
}

/// Runs QR sweeps until all off-diagonal elements are negligible.
fn iterate<R: Real>(d: &mut [R], e: &mut [R], v: Mat<'_, R>, u: Mat<'_, R>) -> Result<(), Error> {
    let n = d.len();
    let zero = R::ZERO;
    let eps = R::EPS;
    let abs = |x: R| Float::abs(x);
    let tolmul = Float::max(
        lit::<R>(10.0),
        Float::min(lit(100.0), eps.powf(lit(-0.125))),
    );
    let tol = tolmul * eps;
    let size = R::from_usize(n);

    // Lower bound for the smallest singular value, for the convergence test.
    let mut sminoa = abs(d[0]);
    let mut mu = sminoa;
    for i in 1..n {
        if sminoa == zero {
            break;
        }
        mu = abs(d[i]) * (mu / (mu + abs(e[i - 1])));
        sminoa = fmin(sminoa, mu);
    }
    let sminoa = sminoa / size.sqrt();
    // This is never NaN, so that a block always splits where `e` is zero.
    let floor = R::from_usize(MAXITR) * (size * (size * R::SAFE_MIN));
    let thresh = fmax(tol * sminoa, floor);

    let mut sweep = Sweep {
        cr: vec![zero; n - 1],
        sr: vec![zero; n - 1],
        cl: vec![zero; n - 1],
        sl: vec![zero; n - 1],
    };
    let (mut iter, mut rounds) = (-1, 0);
    // The block of the previous sweep, `old_first..old_end`.
    let mut old: Option<(usize, usize)> = None;
    let failed = |e: &[R]| Error::NoConvergence(e.iter().filter(|&&x| x != zero).count());
    let mut downwards = true;
    // Everything from `m` on has converged.
    let mut m = n;
    while m > 1 {
        if iter >= n as isize {
            iter -= n as isize;
            rounds += 1;
            if rounds >= MAXITR * n {
                return Err(failed(e));
            }
        }
        // Find the diagonal block `ll..m` to work on.
        let mut smax = abs(d[m - 1]);
        let mut ll = 0;
        for l in (0..m - 1).rev() {
            let (abss, abse) = (abs(d[l]), abs(e[l]));
            if abse <= thresh {
                e[l] = zero;
                ll = l + 1;
                break;
            }
            smax = fmax(fmax(smax, abss), abse);
        }
        if ll == m - 1 {
            m -= 1;
            continue;
        }
        if ll == m - 2 {
            let r = lasv2(d[ll], e[ll], d[ll + 1]);
            d[ll] = r.ssmax;
            e[ll] = zero;
            d[ll + 1] = r.ssmin;
            rotate_pair(v, ll, r.csr, r.snr);
            rotate_pair(u, ll, r.csl, r.snl);
            m -= 2;
            continue;
        }
        // For a new block, chase the bulge from the larger end to the smaller.
        if old.is_none_or(|(first, end)| ll >= end || m <= first) {
            downwards = abs(d[ll]) >= abs(d[m - 1]);
        }
        // Convergence tests, which also bound the smallest singular value.
        let mut smin;
        let mut negligible = None;
        if downwards {
            if abs(e[m - 2]) <= tol * abs(d[m - 1]) {
                e[m - 2] = zero;
                continue;
            }
            let mut mu = abs(d[ll]);
            smin = mu;
            for l in ll..m - 1 {
                if abs(e[l]) <= tol * mu {
                    negligible = Some(l);
                    break;
                }
                mu = abs(d[l + 1]) * (mu / (mu + abs(e[l])));
                smin = fmin(smin, mu);
            }
        } else {
            if abs(e[ll]) <= tol * abs(d[ll]) {
                e[ll] = zero;
                continue;
            }
            let mut mu = abs(d[m - 1]);
            smin = mu;
            for l in (ll..m - 1).rev() {
                if abs(e[l]) <= tol * mu {
                    negligible = Some(l);
                    break;
                }
                mu = abs(d[l]) * (mu / (mu + abs(e[l])));
                smin = fmin(smin, mu);
            }
        }
        if let Some(l) = negligible {
            e[l] = zero;
            continue;
        }
        old = Some((ll, m));
        if e[ll..m - 1].iter().chain(&d[ll..m]).all(|x| x.is_nan()) {
            // LAPACK carries on until the limit is reached, to no avail.
            return Err(failed(e));
        }

        // The shift, unless it would ruin relative accuracy.
        let shift = if size * tol * (smin / smax) <= fmax(eps, lit::<R>(0.01) * tol) {
            zero
        } else {
            let (sll, corner) = if downwards {
                (abs(d[ll]), m - 2)
            } else {
                (abs(d[m - 1]), ll)
            };
            let shift = las2(d[corner], e[corner], d[corner + 1]).0;
            let ratio = shift / sll;
            if sll > zero && ratio * ratio < eps {
                zero
            } else {
                shift
            }
        };
        iter += (m - 1 - ll) as isize;

        // One sweep.
        let len = m - 1 - ll;
        let block = (&mut d[ll..m], &mut e[ll..m - 1]);
        match (shift == zero, downwards) {
            (true, true) => zero_shift_down(block.0, block.1, &mut sweep),
            (true, false) => zero_shift_up(block.0, block.1, &mut sweep),
            (false, true) => shifted_down(block.0, block.1, shift, &mut sweep),
            (false, false) => shifted_up(block.0, block.1, shift, &mut sweep),
        }
        if downwards {
            rotate(true, &sweep.cr[..len], &sweep.sr[..len], v, ll);
            rotate(true, &sweep.cl[..len], &sweep.sl[..len], u, ll);
            if abs(e[m - 2]) <= thresh {
                e[m - 2] = zero;
            }
        } else {
            rotate(false, &sweep.cl[..len], &sweep.sl[..len], v, ll);
            rotate(false, &sweep.cr[..len], &sweep.sr[..len], u, ll);
            if abs(e[ll]) <= thresh {
                e[ll] = zero;
            }
        }
    }
    Ok(())
}

fn zero_shift_down<R: Real>(d: &mut [R], e: &mut [R], sweep: &mut Sweep<R>) {
    let last = d.len() - 1;
    let (mut cs, mut oldcs, mut oldsn) = (R::ONE, R::ONE, R::ZERO);
    for i in 0..last {
        let (c, sn, r) = lartg(d[i] * cs, e[i]);
        cs = c;
        if i > 0 {
            e[i - 1] = oldsn * r;
        }
        (oldcs, oldsn, d[i]) = lartg(oldcs * r, d[i + 1] * sn);
        sweep.put(i, cs, sn, oldcs, oldsn);
    }
    let h = d[last] * cs;
    d[last] = h * oldcs;
    e[last - 1] = h * oldsn;
}

fn zero_shift_up<R: Real>(d: &mut [R], e: &mut [R], sweep: &mut Sweep<R>) {
    let last = d.len() - 1;
    let (mut cs, mut oldcs, mut oldsn) = (R::ONE, R::ONE, R::ZERO);
    for i in (1..=last).rev() {
        let (c, sn, r) = lartg(d[i] * cs, e[i - 1]);
        cs = c;
        if i < last {
            e[i] = oldsn * r;
        }
        (oldcs, oldsn, d[i]) = lartg(oldcs * r, d[i - 1] * sn);
        sweep.put(i - 1, cs, -sn, oldcs, -oldsn);
    }
    let h = d[0] * cs;
    d[0] = h * oldcs;
    e[0] = h * oldsn;
}

fn shifted_down<R: Real>(d: &mut [R], e: &mut [R], shift: R, sweep: &mut Sweep<R>) {
    let last = d.len() - 1;
    let mut f = (Float::abs(d[0]) - shift) * (sign(R::ONE, d[0]) + shift / d[0]);
    let mut g = e[0];
    for i in 0..last {
        let (cosr, sinr, r) = lartg(f, g);
        if i > 0 {
            e[i - 1] = r;
        }
        f = cosr * d[i] + sinr * e[i];
        e[i] = cosr * e[i] - sinr * d[i];
        g = sinr * d[i + 1];
        d[i + 1] = cosr * d[i + 1];
        let (cosl, sinl, r) = lartg(f, g);
        d[i] = r;
        f = cosl * e[i] + sinl * d[i + 1];
        d[i + 1] = cosl * d[i + 1] - sinl * e[i];
        if i + 1 < last {
            g = sinl * e[i + 1];
            e[i + 1] = cosl * e[i + 1];
        }
        sweep.put(i, cosr, sinr, cosl, sinl);
    }
    e[last - 1] = f;
}

fn shifted_up<R: Real>(d: &mut [R], e: &mut [R], shift: R, sweep: &mut Sweep<R>) {
    let last = d.len() - 1;
    let mut f = (Float::abs(d[last]) - shift) * (sign(R::ONE, d[last]) + shift / d[last]);
    let mut g = e[last - 1];
    for i in (1..=last).rev() {
        let (cosr, sinr, r) = lartg(f, g);
        if i < last {
            e[i] = r;
        }
        f = cosr * d[i] + sinr * e[i - 1];
        e[i - 1] = cosr * e[i - 1] - sinr * d[i];
        g = sinr * d[i - 1];
        d[i - 1] = cosr * d[i - 1];
        let (cosl, sinl, r) = lartg(f, g);
        d[i] = r;
        f = cosl * e[i - 1] + sinl * d[i - 1];
        d[i - 1] = cosl * d[i - 1] - sinl * e[i - 1];
        if i > 1 {
            g = sinl * e[i - 2];
            e[i - 2] = cosl * e[i - 2];
        }
        sweep.put(i - 1, cosr, -sinr, cosl, -sinl);
    }
    e[0] = f;
}

/// Like [`bdsqr`] for an upper bidiagonal matrix that may have one more column than
/// rows, in which case `e` has as many elements as `d` and `v` one more column. The
/// singular values come out in *ascending* order (`xLASDQ`).
pub(crate) fn lasdq<R: Real>(
    extra_column: bool,
    d: &mut [R],
    e: &mut [R],
    v: Mat<'_, R>,
    u: Mat<'_, R>,
) -> Result<(), Error> {
    let n = d.len();
    if n == 0 {
        return Ok(());
    }
    let mut square = v;
    if extra_column {
        // Rotate from the right to get a square lower bidiagonal matrix, then from
        // the left to make that an upper bidiagonal one.
        let (mut c, mut s) = (vec![R::ZERO; n], vec![R::ZERO; n]);
        lower_to_upper(d, e, &mut c, &mut s);
        let (cs, sn, r) = lartg(d[n - 1], e[n - 1]);
        d[n - 1] = r;
        e[n - 1] = R::ZERO;
        (c[n - 1], s[n - 1]) = (cs, sn);
        rotate(true, &c, &s, v, 0);
        if n > 1 {
            make_upper(d, e, u);
        }
        if v.rows() > 0 {
            square = v.sub(0, 0, v.rows(), n);
        }
    }
    bdsqr(false, d, e, square, u)?;
    // Selection sort, to minimise swaps.
    for i in 0..n {
        let (mut at, mut smin) = (i, d[i]);
        for (j, &x) in d.iter().enumerate().skip(i + 1) {
            if x < smin {
                (at, smin) = (j, x);
            }
        }
        if at != i {
            d[at] = d[i];
            d[i] = smin;
            swap_columns(v, at, i);
            swap_columns(u, at, i);
        }
    }
    Ok(())
}
