//! Reordering of real Schur forms: `xTREXC`, `xLAEXC`, `xLASY2`.

use super::real::lanv2;
use super::reflect::Reflection;
use crate::blas::level1::rot_v;
use crate::lapack::rotations::lartg;
use crate::scalar::{Real, lit};
use crate::view::Mat;
use rnp_math::Float;

/// Moves the diagonal block of the quasi-triangular matrix `T` that contains row
/// `first` to row `last` by orthogonal similarity transformations, which are also
/// applied to the columns of `Q` (`xTREXC`).
///
/// Returns the row where the block ended up, and `false` if two blocks were too
/// close to swap, which leaves the matrix partially reordered.
pub(crate) fn trexc<R: Real>(
    t: Mat<'_, R>,
    q: Mat<'_, R>,
    first: usize,
    last: usize,
) -> (usize, bool) {
    let n = t.cols();
    let (mut first, mut last) = (first, last);
    if n <= 1 {
        return (last, true);
    }
    // Whether rows `i - 1` and `i` belong to the same 2 x 2 block.
    let joined = |i: usize| i < n && t.at(i, i - 1) != R::ZERO;
    // Start of the blocks and their sizes.
    if first > 0 && joined(first) {
        first -= 1;
    }
    let mut size = 1 + usize::from(joined(first + 1));
    if last > 0 && joined(last) {
        last -= 1;
    }
    let size_last = 1 + usize::from(joined(last + 1));
    if first == last {
        return (last, true);
    }
    let mut here = first;
    // If the 2 x 2 block splits on the way, its parts are moved together, which is
    // recorded as size 3.
    if first < last {
        if size == 2 && size_last == 1 {
            last -= 1;
        } else if size == 1 && size_last == 2 {
            last += 1;
        }
        while here < last {
            if size <= 2 {
                let next = 1 + usize::from(joined(here + size + 1));
                if !laexc(t, q, here, size, next) {
                    return (here, false);
                }
                here += next;
                if size == 2 && t.at(here + 1, here) == R::ZERO {
                    size = 3;
                }
                continue;
            }
            let next = 1 + usize::from(joined(here + 3));
            if !laexc(t, q, here + 1, 1, next) {
                return (here, false);
            }
            if next == 1 {
                laexc(t, q, here, 1, 1);
                here += 1;
            } else if t.at(here + 2, here + 1) != R::ZERO {
                if !laexc(t, q, here, 1, 2) {
                    return (here, false);
                }
                here += 2;
            } else {
                // The other block has been split.
                laexc(t, q, here, 1, 1);
                laexc(t, q, here + 1, 1, 1);
                here += 2;
            }
        }
    } else {
        while here > last {
            let next = 1 + usize::from(here >= 2 && joined(here - 1));
            if size <= 2 {
                if !laexc(t, q, here - next, next, size) {
                    return (here, false);
                }
                here -= next;
                if size == 2 && t.at(here + 1, here) == R::ZERO {
                    size = 3;
                }
                continue;
            }
            if !laexc(t, q, here - next, next, 1) {
                return (here, false);
            }
            if next == 1 {
                laexc(t, q, here, 1, 1);
                here -= 1;
            } else if t.at(here, here - 1) != R::ZERO {
                if !laexc(t, q, here - 1, 2, 1) {
                    return (here, false);
                }
                here -= 2;
            } else {
                laexc(t, q, here, 1, 1);
                laexc(t, q, here - 1, 1, 1);
                here -= 2;
            }
        }
    }
    (here, true)
}

/// Swaps adjacent diagonal blocks of order `n1` and `n2`, 1 or 2, the first of which
/// starts at row `j1` (`xLAEXC`). Returns `false`, leaving the matrix alone, if that
/// would not be backward stable.
pub(crate) fn laexc<R: Real>(
    t: Mat<'_, R>,
    q: Mat<'_, R>,
    j1: usize,
    n1: usize,
    n2: usize,
) -> bool {
    let n = t.cols();
    if j1 + n1 >= n {
        return true;
    }
    let zero = R::ZERO;
    let (j2, j3) = (j1 + 1, j1 + 2);
    // Applies a rotation in the plane of row and column i and i + 1.
    let rotate = |i: usize, cs: R, sn: R| {
        let rest = n - i - 2;
        rot_v(
            t.row_at(i, i + 2, rest),
            t.row_at(i + 1, i + 2, rest),
            cs,
            sn,
        );
        rot_v(t.col_at(0, i, i), t.col_at(0, i + 1, i), cs, sn);
        rot_v(q.col(i), q.col(i + 1), cs, sn);
    };
    if n1 == 1 && n2 == 1 {
        let (t11, t22) = (t.at(j1, j1), t.at(j2, j2));
        let (cs, sn, _) = lartg(t.at(j1, j2), t22 - t11);
        rotate(j1, cs, sn);
        t.set(j1, j1, t22);
        t.set(j2, j2, t11);
        return true;
    }

    // Swap in a copy first and see whether the elements that ought to vanish are
    // small.
    let size = n1 + n2;
    let mut buf = [zero; 16];
    let d = Mat::packed(&mut buf[..size * size], size, size);
    d.copy_from(t.sub(j1, j1, size, size));
    let mut norm = zero;
    for j in 0..size {
        for i in 0..size {
            norm = Float::max(norm, Float::abs(d.at(i, j)));
        }
    }
    let threshold = Float::max(lit::<R>(10.0) * R::PREC * norm, R::SAFE_MIN / R::PREC);
    let too_large = |parts: &[R]| parts.iter().any(|&x| Float::abs(x) > threshold);
    // Solve T11 * X - X * T22 = scale * T12.
    let (scale, x) = lasy2(
        d.sub(0, 0, n1, n1),
        d.sub(n1, n1, n2, n2),
        d.sub(0, n1, n1, n2),
        &mut false,
    );
    if n1 == 1 {
        // The reflection maps (scale, X11, X12) to a multiple of e3.
        let (_, u) = Reflection::generate([x[0][1], x[0][0], scale]);
        let t11 = t.at(j1, j1);
        u.apply(true, true, d);
        u.apply(false, true, d);
        if too_large(&[d.at(2, 0), d.at(2, 1), d.at(2, 2) - t11]) {
            return false;
        }
        u.apply(true, true, t.sub(j1, j1, 3, n - j1));
        u.apply(false, true, t.sub(0, j1, j2 + 1, 3));
        t.set(j3, j1, zero);
        t.set(j3, j2, zero);
        t.set(j3, j3, t11);
        u.apply(false, true, q.sub(0, j1, q.rows(), 3));
    } else if n2 == 1 {
        let (_, u) = Reflection::generate([-x[0][0], -x[1][0], scale]);
        let t33 = t.at(j3, j3);
        u.apply(true, false, d);
        u.apply(false, false, d);
        if too_large(&[d.at(1, 0), d.at(2, 0), d.at(0, 0) - t33]) {
            return false;
        }
        u.apply(false, false, t.sub(0, j1, j3 + 1, 3));
        u.apply(true, false, t.sub(j1, j2, 3, n - j2));
        t.set(j1, j1, t33);
        t.set(j2, j1, zero);
        t.set(j3, j1, zero);
        u.apply(false, false, q.sub(0, j1, q.rows(), 3));
    } else {
        let j4 = j1 + 3;
        let (_, u1) = Reflection::generate([-x[0][0], -x[1][0], scale]);
        let temp = -u1.tau * (x[0][1] + u1.v2 * x[1][1]);
        let (_, u2) = Reflection::generate([-temp * u1.v2 - x[1][1], -temp * u1.v3, scale]);
        u1.apply(true, false, d.sub(0, 0, 3, 4));
        u1.apply(false, false, d.sub(0, 0, 4, 3));
        u2.apply(true, false, d.sub(1, 0, 3, 4));
        u2.apply(false, false, d.sub(0, 1, 4, 3));
        if too_large(&[d.at(2, 0), d.at(2, 1), d.at(3, 0), d.at(3, 1)]) {
            return false;
        }
        u1.apply(true, false, t.sub(j1, j1, 3, n - j1));
        u1.apply(false, false, t.sub(0, j1, j4 + 1, 3));
        u2.apply(true, false, t.sub(j2, j1, 3, n - j1));
        u2.apply(false, false, t.sub(0, j2, j4 + 1, 3));
        for i in [j3, j4] {
            t.set(i, j1, zero);
            t.set(i, j2, zero);
        }
        u1.apply(false, false, q.sub(0, j1, q.rows(), 3));
        u2.apply(false, false, q.sub(0, j2, q.rows(), 3));
    }
    // Bring new 2 x 2 blocks into standard form.
    for (i, size) in [(j1, n2), (j1 + n2, n1)] {
        if size == 2 {
            let s = lanv2(
                t.at(i, i),
                t.at(i, i + 1),
                t.at(i + 1, i),
                t.at(i + 1, i + 1),
            );
            t.set(i, i, s.a);
            t.set(i, i + 1, s.b);
            t.set(i + 1, i, s.c);
            t.set(i + 1, i + 1, s.d);
            rotate(i, s.cs, s.sn);
        }
    }
    true
}
/// Solves `TL * X - X * TR = scale * B` for `X` of up to 2 x 2 elements, where
/// `scale <= 1` prevents overflow (`xLASY2` with `LTRANL = LTRANR = .FALSE.` and
/// `ISGN = -1`). Pivots that are too small are perturbed.
pub(crate) fn lasy2<R: Real>(
    tl: Mat<'_, R>,
    tr: Mat<'_, R>,
    b: Mat<'_, R>,
    perturbed: &mut bool,
) -> (R, [[R; 2]; 2]) {
    let (n1, n2) = (tl.rows(), tr.rows());
    let (zero, one) = (R::ZERO, R::ONE);
    let abs = |x: R| Float::abs(x);
    let small = R::SAFE_MIN / R::PREC;
    let mut x = [[zero; 2]; 2];
    let mut largest = zero;
    for m in [tr, tl] {
        for i in 0..m.rows() {
            for j in 0..m.cols() {
                largest = Float::max(largest, abs(m.at(i, j)));
            }
        }
    }
    let min = Float::max(R::PREC * largest, small);
    if n1 + n2 == 3 {
        // Two unknowns: LU factorisation with complete pivoting.
        let (tmp, mut rhs) = if n1 == 1 {
            let (l, r) = (tl.at(0, 0), tr);
            let m = [l - r.at(0, 0), -r.at(0, 1), -r.at(1, 0), l - r.at(1, 1)];
            (m, [b.at(0, 0), b.at(0, 1)])
        } else {
            let (l, r) = (tl, tr.at(0, 0));
            let m = [l.at(0, 0) - r, l.at(1, 0), l.at(0, 1), l.at(1, 1) - r];
            (m, [b.at(0, 0), b.at(1, 0)])
        };
        let mut pivot = 0;
        for i in 1..4 {
            if abs(tmp[i]) > abs(tmp[pivot]) {
                pivot = i;
            }
        }
        let mut u11 = tmp[pivot];
        if abs(u11) <= min {
            *perturbed = true;
            u11 = min;
        }
        // The matrix is stored by columns: bit 0 of the index is the row.
        let u12 = tmp[pivot ^ 2];
        let l21 = tmp[pivot ^ 1] / u11;
        let mut u22 = tmp[pivot ^ 3] - u12 * l21;
        if abs(u22) <= min {
            *perturbed = true;
            u22 = min;
        }
        if pivot & 1 == 1 {
            let temp = rhs[1];
            rhs = [temp, rhs[0] - l21 * temp];
        } else {
            rhs[1] -= l21 * rhs[0];
        }
        let mut scale = one;
        let two_small = R::TWO * small;
        if two_small * abs(rhs[1]) > abs(u22) || two_small * abs(rhs[0]) > abs(u11) {
            scale = R::HALF / Float::max(abs(rhs[0]), abs(rhs[1]));
            rhs = rhs.map(|v| v * scale);
        }
        let mut s = [zero; 2];
        s[1] = rhs[1] / u22;
        s[0] = rhs[0] / u11 - (u12 / u11) * s[1];
        if pivot & 2 == 2 {
            s.swap(0, 1);
        }
        x[0][0] = s[0];
        if n1 == 1 {
            x[0][1] = s[1];
        } else {
            x[1][0] = s[1];
        }
        return (scale, x);
    }

    debug_assert!(n1 == 2 && n2 == 2);
    // Four unknowns, in the order x11, x21, x12, x22.
    let mut m = [[zero; 4]; 4];
    m[0][0] = tl.at(0, 0) - tr.at(0, 0);
    m[1][1] = tl.at(1, 1) - tr.at(0, 0);
    m[2][2] = tl.at(0, 0) - tr.at(1, 1);
    m[3][3] = tl.at(1, 1) - tr.at(1, 1);
    m[0][1] = tl.at(0, 1);
    m[1][0] = tl.at(1, 0);
    m[2][3] = tl.at(0, 1);
    m[3][2] = tl.at(1, 0);
    m[0][2] = -tr.at(1, 0);
    m[1][3] = -tr.at(1, 0);
    m[2][0] = -tr.at(0, 1);
    m[3][1] = -tr.at(0, 1);
    let mut rhs = [b.at(0, 0), b.at(1, 0), b.at(0, 1), b.at(1, 1)];
    let mut order = [0; 3];
    for i in 0..3 {
        let (mut ip, mut jp, mut max) = (i, i, zero);
        for p in i..4 {
            for q in i..4 {
                if abs(m[p][q]) >= max {
                    (max, ip, jp) = (abs(m[p][q]), p, q);
                }
            }
        }
        m.swap(i, ip);
        rhs.swap(i, ip);
        if jp != i {
            m.iter_mut().for_each(|row| row.swap(i, jp));
        }
        order[i] = jp;
        if abs(m[i][i]) < min {
            *perturbed = true;
            m[i][i] = min;
        }
        for j in i + 1..4 {
            m[j][i] /= m[i][i];
            rhs[j] -= m[j][i] * rhs[i];
            for k in i + 1..4 {
                m[j][k] -= m[j][i] * m[i][k];
            }
        }
    }
    if abs(m[3][3]) < min {
        *perturbed = true;
        m[3][3] = min;
    }
    let mut scale = one;
    let eight = lit::<R>(8.0);
    if (0..4).any(|i| (eight * small) * abs(rhs[i]) > abs(m[i][i])) {
        let max = rhs.iter().fold(zero, |max, &v| Float::max(max, abs(v)));
        scale = (one / eight) / max;
        rhs = rhs.map(|v| v * scale);
    }
    let mut s = [zero; 4];
    for k in (0..4).rev() {
        let inv = one / m[k][k];
        s[k] = rhs[k] * inv;
        for j in k + 1..4 {
            s[k] -= (inv * m[k][j]) * s[j];
        }
    }
    for i in (0..3).rev() {
        s.swap(i, order[i]);
    }
    (scale, [[s[0], s[2]], [s[1], s[3]]])
}
