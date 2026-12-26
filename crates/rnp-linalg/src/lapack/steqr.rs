//! Eigenvalues and eigenvectors of real symmetric tridiagonal matrices by the
//! implicit QL and QR methods: `xSTEQR`, `xSTERF`.

use super::Error;
use super::householder::lapy2;
use super::rotations::{lae2, laev2, lartg, lascl_slice, max_abs, rotate_columns};
use crate::blas::level1::swap_v;
use crate::scalar::{Real, Scalar, lit, sign};
use crate::view::Mat;
use rnp_math::Float;

/// Sweeps allowed per eigenvalue.
const MAXIT: usize = 30;

/// Thresholds for rescaling a diagonal block, `(SSFMAX, SSFMIN)`.
fn scale_limits<R: Real>() -> (R, R) {
    let safmax = R::ONE / R::SAFE_MIN;
    (
        safmax.sqrt() / lit(3.0),
        R::SAFE_MIN.sqrt() / (R::EPS * R::EPS),
    )
}

/// Computes all eigenvalues of the symmetric tridiagonal matrix with diagonal `d`
/// and off-diagonal `e`, in ascending order, and multiplies `z` by the matrix of
/// eigenvectors (`xSTEQR` with `COMPZ = 'V'`; pass the identity for `'I'`).
/// `e` is destroyed.
pub(crate) fn steqr<T: Scalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Mat<'_, T>,
) -> Result<(), Error> {
    let n = d.len();
    if n <= 1 {
        return Ok(());
    }
    let (zero, one, two) = (T::Real::ZERO, T::Real::ONE, T::Real::TWO);
    let eps = T::Real::EPS;
    let eps2 = eps * eps;
    let safmin = T::Real::SAFE_MIN;
    let (ssfmax, ssfmin) = scale_limits::<T::Real>();
    let rows = z.rows();
    let mut c = vec![zero; n];
    let mut s = vec![zero; n];
    let max_sweeps = n * MAXIT;
    let mut sweeps = 0;

    // Find where the matrix splits into blocks, and treat each on its own.
    let mut l1 = 0;
    while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = zero;
        }
        let mut m = l1;
        while m < n - 1 {
            let tst = Float::abs(e[m]);
            if tst == zero {
                break;
            }
            if tst <= Float::abs(d[m]).sqrt() * Float::abs(d[m + 1]).sqrt() * eps {
                e[m] = zero;
                break;
            }
            m += 1;
        }
        let (start, end) = (l1, m);
        l1 = m + 1;
        if start == end {
            continue;
        }
        let anorm = max_abs([&d[start..=end], &e[start..end]]);
        if anorm == zero {
            continue;
        }
        let target = if anorm > ssfmax {
            ssfmax
        } else if anorm < ssfmin {
            ssfmin
        } else {
            anorm
        };
        if target != anorm {
            lascl_slice(anorm, target, &mut d[start..=end]);
            lascl_slice(anorm, target, &mut e[start..end]);
        }

        // QL if the matrix grows downwards, QR otherwise.
        if Float::abs(d[end]) >= Float::abs(d[start]) || d[end].is_nan() || d[start].is_nan() {
            let lend = end;
            let mut l = start;
            while l <= lend {
                let mut m = l;
                while m < lend {
                    let tst = Float::abs(e[m]) * Float::abs(e[m]);
                    if tst <= (eps2 * Float::abs(d[m])) * Float::abs(d[m + 1]) + safmin {
                        break;
                    }
                    m += 1;
                }
                if m < lend {
                    e[m] = zero;
                }
                let mut p = d[l];
                if m == l {
                    l += 1;
                    continue;
                }
                if m == l + 1 {
                    let (rt1, rt2, cs, sn) = laev2(d[l], e[l], d[l + 1]);
                    rotate_columns(false, &[cs], &[sn], z.sub(0, l, rows, 2));
                    (d[l], d[l + 1], e[l]) = (rt1, rt2, zero);
                    l += 2;
                    continue;
                }
                if sweeps == max_sweeps {
                    break;
                }
                sweeps += 1;
                // Form the shift, then chase the bulge.
                let mut g = (d[l + 1] - p) / (two * e[l]);
                let mut r = lapy2(g, one);
                g = d[m] - p + (e[l] / (g + sign(r, g)));
                let (mut sn, mut cs) = (one, one);
                p = zero;
                for i in (l..m).rev() {
                    let f = sn * e[i];
                    let b = cs * e[i];
                    (cs, sn, r) = lartg(g, f);
                    if i != m - 1 {
                        e[i + 1] = r;
                    }
                    g = d[i + 1] - p;
                    r = (d[i] - g) * sn + two * cs * b;
                    p = sn * r;
                    d[i + 1] = g + p;
                    g = cs * r - b;
                    c[i] = cs;
                    s[i] = -sn;
                }
                rotate_columns(false, &c[l..m], &s[l..m], z.sub(0, l, rows, m - l + 1));
                d[l] -= p;
                e[l] = g;
            }
        } else {
            let lend = start as isize;
            let mut l = end as isize;
            while l >= lend {
                let lu = l as usize;
                let mut m = lu;
                while m > start {
                    let tst = Float::abs(e[m - 1]) * Float::abs(e[m - 1]);
                    if tst <= (eps2 * Float::abs(d[m])) * Float::abs(d[m - 1]) + safmin {
                        break;
                    }
                    m -= 1;
                }
                if m > start {
                    e[m - 1] = zero;
                }
                let mut p = d[lu];
                if m == lu {
                    l -= 1;
                    continue;
                }
                if m + 1 == lu {
                    let (rt1, rt2, cs, sn) = laev2(d[lu - 1], e[lu - 1], d[lu]);
                    rotate_columns(true, &[cs], &[sn], z.sub(0, lu - 1, rows, 2));
                    (d[lu - 1], d[lu], e[lu - 1]) = (rt1, rt2, zero);
                    l -= 2;
                    continue;
                }
                if sweeps == max_sweeps {
                    break;
                }
                sweeps += 1;
                let mut g = (d[lu - 1] - p) / (two * e[lu - 1]);
                let mut r = lapy2(g, one);
                g = d[m] - p + (e[lu - 1] / (g + sign(r, g)));
                let (mut sn, mut cs) = (one, one);
                p = zero;
                for i in m..lu {
                    let f = sn * e[i];
                    let b = cs * e[i];
                    (cs, sn, r) = lartg(g, f);
                    if i != m {
                        e[i - 1] = r;
                    }
                    g = d[i] - p;
                    r = (d[i + 1] - g) * sn + two * cs * b;
                    p = sn * r;
                    d[i] = g + p;
                    g = cs * r - b;
                    c[i] = cs;
                    s[i] = sn;
                }
                rotate_columns(true, &c[m..lu], &s[m..lu], z.sub(0, m, rows, lu - m + 1));
                d[lu] -= p;
                e[lu - 1] = g;
            }
        }
        if target != anorm {
            lascl_slice(target, anorm, &mut d[start..=end]);
            lascl_slice(target, anorm, &mut e[start..end]);
        }
        if sweeps >= max_sweeps {
            return not_converged(&e[..n - 1]);
        }
    }

    // Selection sort, to minimise swaps.
    for i in 0..n - 1 {
        let (mut k, mut p) = (i, d[i]);
        for (j, &x) in d.iter().enumerate().skip(i + 1) {
            if x < p {
                (k, p) = (j, x);
            }
        }
        if k != i {
            d.swap(i, k);
            swap_v(z.col(i), z.col(k));
        }
    }
    Ok(())
}

/// The iteration limit was reached: report how many off-diagonal elements are
/// not zero. All of them may have vanished in the very last sweep; the
/// eigenvalues are left unsorted then, as in LAPACK.
fn not_converged<R: Real>(e: &[R]) -> Result<(), Error> {
    match e.iter().filter(|&&x| x != R::ZERO).count() {
        0 => Ok(()),
        left => Err(Error::NoConvergence(left)),
    }
}

/// Computes all eigenvalues of a symmetric tridiagonal matrix, in ascending
/// order, by the square root free Pal-Walker-Kahan variant of the QL or QR
/// algorithm (`xSTERF`). `e` is destroyed.
pub(crate) fn sterf<R: Real>(d: &mut [R], e: &mut [R]) -> Result<(), Error> {
    let n = d.len();
    if n <= 1 {
        return Ok(());
    }
    let (zero, one, two) = (R::ZERO, R::ONE, R::TWO);
    let eps = R::EPS;
    let eps2 = eps * eps;
    let (ssfmax, ssfmin) = scale_limits::<R>();
    let max_sweeps = n * MAXIT;
    let mut sweeps = 0;

    let mut l1 = 0;
    while l1 < n {
        if l1 > 0 {
            e[l1 - 1] = zero;
        }
        let mut m = l1;
        while m < n - 1 {
            if Float::abs(e[m]) <= Float::abs(d[m]).sqrt() * Float::abs(d[m + 1]).sqrt() * eps {
                e[m] = zero;
                break;
            }
            m += 1;
        }
        let (start, end) = (l1, m);
        l1 = m + 1;
        if start == end {
            continue;
        }
        let anorm = max_abs([&d[start..=end], &e[start..end]]);
        if anorm == zero {
            continue;
        }
        let target = if anorm > ssfmax {
            ssfmax
        } else if anorm < ssfmin {
            ssfmin
        } else {
            anorm
        };
        if target != anorm {
            lascl_slice(anorm, target, &mut d[start..=end]);
            lascl_slice(anorm, target, &mut e[start..end]);
        }
        for x in &mut e[start..end] {
            *x *= *x;
        }

        if Float::abs(d[end]) >= Float::abs(d[start]) || d[end].is_nan() || d[start].is_nan() {
            let lend = end;
            let mut l = start;
            while l <= lend {
                let mut m = l;
                while m < lend {
                    if Float::abs(e[m]) <= eps2 * Float::abs(d[m] * d[m + 1]) {
                        break;
                    }
                    m += 1;
                }
                if m < lend {
                    e[m] = zero;
                }
                let mut p = d[l];
                if m == l {
                    l += 1;
                    continue;
                }
                if m == l + 1 {
                    (d[l], d[l + 1]) = lae2(d[l], e[l].sqrt(), d[l + 1]);
                    e[l] = zero;
                    l += 2;
                    continue;
                }
                if sweeps == max_sweeps {
                    break;
                }
                sweeps += 1;
                let rte = e[l].sqrt();
                let mut sigma = (d[l + 1] - p) / (two * rte);
                let r = lapy2(sigma, one);
                sigma = p - (rte / (sigma + sign(r, sigma)));
                let (mut c, mut s) = (one, zero);
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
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
                    p = if c != zero {
                        (gamma * gamma) / c
                    } else {
                        oldc * bb
                    };
                }
                e[l] = s * p;
                d[l] = sigma + gamma;
            }
        } else {
            let lend = start as isize;
            let mut l = end as isize;
            while l >= lend {
                let lu = l as usize;
                let mut m = lu;
                while m > start {
                    if Float::abs(e[m - 1]) <= eps2 * Float::abs(d[m] * d[m - 1]) {
                        break;
                    }
                    m -= 1;
                }
                if m > start {
                    e[m - 1] = zero;
                }
                let mut p = d[lu];
                if m == lu {
                    l -= 1;
                    continue;
                }
                if m + 1 == lu {
                    (d[lu], d[lu - 1]) = lae2(d[lu], e[lu - 1].sqrt(), d[lu - 1]);
                    e[lu - 1] = zero;
                    l -= 2;
                    continue;
                }
                if sweeps == max_sweeps {
                    break;
                }
                sweeps += 1;
                let rte = e[lu - 1].sqrt();
                let mut sigma = (d[lu - 1] - p) / (two * rte);
                let r = lapy2(sigma, one);
                sigma = p - (rte / (sigma + sign(r, sigma)));
                let (mut c, mut s) = (one, zero);
                let mut gamma = d[m] - sigma;
                p = gamma * gamma;
                for i in m..lu {
                    let bb = e[i];
                    let r = p + bb;
                    if i != m {
                        e[i - 1] = s * r;
                    }
                    let oldc = c;
                    c = p / r;
                    s = bb / r;
                    let oldgam = gamma;
                    let alpha = d[i + 1];
                    gamma = c * (alpha - sigma) - s * oldgam;
                    d[i] = oldgam + (alpha - gamma);
                    p = if c != zero {
                        (gamma * gamma) / c
                    } else {
                        oldc * bb
                    };
                }
                e[lu - 1] = s * p;
                d[lu] = sigma + gamma;
            }
        }
        if target != anorm {
            lascl_slice(target, anorm, &mut d[start..=end]);
        }
        if sweeps >= max_sweeps {
            return not_converged(&e[..n - 1]);
        }
    }
    sort(false, d);
    Ok(())
}

/// Sorts numbers in ascending or descending order (`xLASRT`): quicksort down to 21
/// elements, then insertion sort. Where NaN ends up depends on these details.
pub(crate) fn sort<R: Real>(descending: bool, mut d: &mut [R]) {
    let before = |a: R, b: R| if descending { a > b } else { a < b };
    while d.len() > 21 {
        let last = d.len() - 1;
        let (d1, d2, d3) = (d[0], d[last], d[last / 2]);
        let pivot = if d1 < d2 {
            if d3 < d1 {
                d1
            } else if d3 < d2 {
                d3
            } else {
                d2
            }
        } else if d3 < d2 {
            d2
        } else if d3 < d1 {
            d3
        } else {
            d1
        };
        let (mut i, mut j) = (0, last);
        loop {
            while before(pivot, d[j]) {
                j -= 1;
            }
            while before(d[i], pivot) {
                i += 1;
            }
            if i >= j {
                break;
            }
            d.swap(i, j);
            i += 1;
            j -= 1;
        }
        // The larger part is handled by the loop, so the recursion stays shallow.
        let (left, right) = d.split_at_mut(j + 1);
        d = if left.len() > right.len() {
            sort(descending, right);
            left
        } else {
            sort(descending, left);
            right
        };
    }
    for i in 1..d.len() {
        let mut j = i;
        while j > 0 && before(d[j], d[j - 1]) {
            d.swap(j, j - 1);
            j -= 1;
        }
    }
}
