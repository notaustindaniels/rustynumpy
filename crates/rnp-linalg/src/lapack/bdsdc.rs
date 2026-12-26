//! Divide and conquer for the singular value decomposition of real bidiagonal
//! matrices: `xBDSDC`, `xLASD0`, `xLASD1`, `xLASD2`, `xLASD3`, `xLASDT`.
//!
//! Taking out a row in the middle of an upper bidiagonal matrix leaves two smaller
//! ones. Once these have been solved, the singular values of the whole are roots of
//! a secular equation, and the singular vectors follow by matrix products; compare
//! [`super::stedc`].
//!
//! As in [`super::bdsqr`], right singular vectors are the columns of `V` rather
//! than the rows of `VT`.

use super::Error;
use super::bdsqr::{lasdq, lower_to_upper};
use super::householder::lapy2;
use super::rotations::{lascl_slice, max_abs, rotate_columns};
use super::secular::lasd4;
use super::stedc::{SMLSIZ, column, lamrg};
use crate::blas::level1::{nrm2_v, rot_v, scal_v, swap_v};
use crate::blas::level2::Op;
use crate::blas::level3::gemm_v;
use crate::blas::simd::{Kernel, Simd};
use crate::scalar::{Real, lit, sign};
use crate::view::{Mat, Vct};
use rnp_math::Float;

/// Computes the singular values, in descending order, of the bidiagonal matrix `B`
/// with diagonal `d` and off-diagonal `e` (`xBDSDC` with `COMPQ = 'N'`). `e` is
/// destroyed. Whether `B` is upper or lower bidiagonal makes no difference for
/// them.
pub(crate) fn singular_values<R: Real>(d: &mut [R], e: &mut [R]) -> Result<(), Error> {
    let empty = Mat::new(&mut [], 0, 0, 0);
    if d.len() == 1 {
        d[0] = Float::abs(d[0]);
        return Ok(());
    }
    lasdq(false, d, e, empty, empty)?;
    sort_descending(d, empty, empty);
    Ok(())
}

/// Computes the decomposition `B = U * S * V^T` of the bidiagonal matrix with
/// diagonal `d` and off-diagonal `e`, which is lower bidiagonal if `lower` is set
/// (`xBDSDC` with `COMPQ = 'I'`). The singular values, in descending order, replace
/// `d`; `e` is destroyed.
pub(crate) fn bdsdc<R: Real>(
    lower: bool,
    d: &mut [R],
    e: &mut [R],
    u: Mat<'_, R>,
    v: Mat<'_, R>,
) -> Result<(), Error> {
    let n = d.len();
    assert!(u.rows() == n && u.cols() == n && v.rows() == n && v.cols() == n);
    if n == 0 {
        return Ok(());
    }
    let (zero, one) = (R::ZERO, R::ONE);
    if n == 1 {
        u.set(0, 0, sign(one, d[0]));
        v.set(0, 0, one);
        d[0] = Float::abs(d[0]);
        return Ok(());
    }
    let e = &mut e[..n - 1];
    let (mut c, mut s) = (Vec::new(), Vec::new());
    if lower {
        c = vec![zero; n - 1];
        s = vec![zero; n - 1];
        lower_to_upper(d, e, &mut c, &mut s);
    }
    u.fill(zero, one);
    v.fill(zero, one);
    if n <= SMLSIZ {
        lasdq(false, d, e, v, u)?;
    } else {
        let norm = max_abs([&*d, &*e]);
        if norm == zero {
            return Ok(());
        }
        lascl_slice(norm, one, d);
        lascl_slice(norm, one, e);
        solve_blocks(d, e, u, v)?;
        lascl_slice(one, norm, d);
    }
    sort_descending(d, u, v);
    if lower {
        // Undo the rotations: U := G^T * U, which acts on rows, so transpose.
        let mut buf = vec![zero; n * n];
        let t = Mat::packed(&mut buf, n, n);
        super::householder::copy_adjoint(u, t);
        s.iter_mut().for_each(|x| *x = -*x);
        rotate_columns(false, &c, &s, t);
        super::householder::copy_adjoint(t, u);
    }
    Ok(())
}

/// Selection sort, to minimise swaps of singular vectors.
fn sort_descending<R: Real>(d: &mut [R], u: Mat<'_, R>, v: Mat<'_, R>) {
    let n = d.len();
    for i in 0..n.saturating_sub(1) {
        let (mut k, mut p) = (i, d[i]);
        for (j, &x) in d.iter().enumerate().skip(i + 1) {
            if x > p {
                (k, p) = (j, x);
            }
        }
        if k != i {
            d.swap(i, k);
            for a in [u, v] {
                if a.rows() > 0 {
                    swap_v(a.col(i), a.col(k));
                }
            }
        }
    }
}

/// Splits the matrix where off-diagonal elements are negligible and solves the
/// parts.
fn solve_blocks<R: Real>(
    d: &mut [R],
    e: &mut [R],
    u: Mat<'_, R>,
    v: Mat<'_, R>,
) -> Result<(), Error> {
    let n = d.len();
    let eps = lit::<R>(0.9) * R::EPS;
    for x in d.iter_mut() {
        if Float::abs(*x) < eps {
            *x = sign(eps, *x);
        }
    }
    let mut start = 0;
    for i in 0..n - 1 {
        let last = i == n - 2;
        if !(Float::abs(e[i]) < eps || last) {
            continue;
        }
        let end = if !last {
            i + 1
        } else if Float::abs(e[i]) >= eps {
            n
        } else {
            // The last diagonal element is on its own.
            u.set(n - 1, n - 1, sign(R::ONE, d[n - 1]));
            v.set(n - 1, n - 1, R::ONE);
            d[n - 1] = Float::abs(d[n - 1]);
            n - 1
        };
        let size = end - start;
        let (u, v) = (
            u.sub(start, start, size, size),
            v.sub(start, start, size, size),
        );
        lasd0(&mut d[start..end], &mut e[start..end - 1], u, v)?;
        start = i + 1;
    }
    Ok(())
}

/// A node of the tree of subproblems: the row that is taken out, and the sizes of
/// the parts before and after it.
#[derive(Clone, Copy)]
pub(super) struct Node {
    pub center: usize,
    pub left: usize,
    pub right: usize,
}

/// Divides a problem of order `n` until the parts have at most `SMLSIZ` rows
/// (`xLASDT`). The nodes are listed level by level, the root first.
pub(super) fn lasdt<R: Real>(n: usize) -> Vec<Node> {
    let ratio = R::from_usize(n.max(1)) / R::from_usize(SMLSIZ + 1);
    let levels = (ratio.ln() / R::TWO.ln()).to_f64() as usize + 1;
    let mut nodes = Vec::with_capacity((1 << levels) - 1);
    let half = n / 2;
    nodes.push(Node {
        center: half,
        left: half,
        right: n - half - 1,
    });
    let mut first = 0;
    for _ in 1..levels {
        let end = nodes.len();
        for i in first..end {
            let Node {
                center,
                left,
                right,
            } = nodes[i];
            let l = Node {
                center: 0,
                left: left / 2,
                right: left - left / 2 - 1,
            };
            let r = Node {
                center: 0,
                left: right / 2,
                right: right - right / 2 - 1,
            };
            nodes.push(Node {
                center: center - l.right - 1,
                ..l
            });
            nodes.push(Node {
                center: center + r.left + 1,
                ..r
            });
        }
        first = end;
    }
    nodes
}

/// Buffers shared by all merge steps.
struct Workspace<R> {
    z: Vec<R>,
    dsigma: Vec<R>,
    zk: Vec<R>,
    /// Singular vectors of the halves without deflated ones.
    vectors: Vec<R>,
    /// The factor they are multiplied by.
    factor: Vec<R>,
    idx: Vec<usize>,
    idxc: Vec<usize>,
    idxp: Vec<usize>,
    coltyp: Vec<u8>,
}

/// Solves a square block with largest element about 1 (`xLASD0`); `u` and `v` must
/// be identity matrices. The singular values are not sorted.
pub(super) fn lasd0<R: Real>(
    d: &mut [R],
    e: &mut [R],
    u: Mat<'_, R>,
    v: Mat<'_, R>,
) -> Result<(), Error> {
    let n = d.len();
    if n <= SMLSIZ {
        return lasdq(false, d, e, v, u);
    }
    let nodes = lasdt::<R>(n);
    // For each part, the permutation that sorts its singular values.
    let mut idxq = vec![0; n];
    for node in &nodes[nodes.len() / 2..] {
        let start = node.center - node.left;
        for (first, size) in [(start, node.left), (node.center + 1, node.right)] {
            let end = first + size;
            // All parts but the very last one have an additional column.
            let extra = usize::from(end < n);
            let part = v.sub(first, first, size + extra, size + extra);
            let (d, e) = (&mut d[first..end], &mut e[first..end - 1 + extra]);
            lasdq(extra == 1, d, e, part, u.sub(first, first, size, size))?;
            for (k, index) in idxq[first..end].iter_mut().enumerate() {
                *index = k;
            }
        }
    }
    let mut ws = Workspace {
        z: vec![R::ZERO; n + 1],
        dsigma: vec![R::ZERO; n + 1],
        zk: vec![R::ZERO; n + 1],
        vectors: vec![R::ZERO; 2 * n * n],
        factor: vec![R::ZERO; n * n],
        idx: vec![0; n + 1],
        idxc: vec![0; n + 1],
        idxp: vec![0; n + 1],
        coltyp: vec![0; n + 1],
    };
    let mut level_end = nodes.len();
    while level_end > 0 {
        let level = level_end / 2..level_end;
        for node in &nodes[level.clone()] {
            let start = node.center - node.left;
            let size = node.left + node.right + 1;
            let end = start + size;
            let m = size + usize::from(end < n);
            let (alpha, beta) = (d[node.center], e[node.center]);
            lasd1(
                node.left,
                &mut d[start..end],
                alpha,
                beta,
                u.sub(start, start, size, size),
                v.sub(start, start, m, m),
                &mut idxq[start..end],
                &mut ws,
            )?;
        }
        level_end = level.start;
    }
    Ok(())
}

/// Merges the decompositions of two halves (`xLASD1`).
///
/// The matrix is block upper bidiagonal: `nl` rows, the row `alpha * e_l^T, beta *
/// f^T`, and the remaining rows. `d`, `u` and `v` hold the decompositions of the
/// upper and lower part with a gap in the middle; `v` has one more row and column
/// than `u` unless this is the last part of the matrix. `idxq` sorts the singular
/// values of both parts on entry, those of the whole on return.
fn lasd1<R: Real>(
    nl: usize,
    d: &mut [R],
    alpha: R,
    beta: R,
    u: Mat<'_, R>,
    v: Mat<'_, R>,
    idxq: &mut [usize],
    ws: &mut Workspace<R>,
) -> Result<(), Error> {
    let (n, m) = (u.rows(), v.rows());
    let nr = n - nl - 1;
    let (zero, one) = (R::ZERO, R::ONE);
    let abs = |x: R| Float::abs(x);

    // Scale.
    let mut norm = Float::max(abs(alpha), abs(beta));
    d[nl] = zero;
    for &x in d.iter() {
        if abs(x) > norm {
            norm = abs(x);
        }
    }
    lascl_slice(norm, one, d);
    let (alpha, beta) = (alpha / norm, beta / norm);

    // Deflation (xLASD2). First form the new row z, and make room for its first
    // element.
    let (z, dsigma, zk) = (&mut ws.z[..m], &mut ws.dsigma[..n], &mut ws.zk[..n]);
    let (idx, idxc) = (&mut ws.idx[..n], &mut ws.idxc[..n]);
    let (idxp, coltyp) = (&mut ws.idxp[..n], &mut ws.coltyp[..n]);
    let z1 = alpha * v.at(nl, nl);
    z[0] = z1;
    for i in (0..nl).rev() {
        z[i + 1] = alpha * v.at(nl, i);
        d[i + 1] = d[i];
        idxq[i + 1] = idxq[i] + 1;
    }
    for i in nl + 1..m {
        z[i] = beta * v.at(nl + 1, i);
    }
    for index in &mut idxq[nl + 1..] {
        *index += nl + 1;
    }
    let zm = z[m - 1];
    // Column of `u` and `v` that belongs to element `i` of the shifted arrays.
    let home = |i: usize| if i <= nl { i - 1 } else { i };

    // Sort the singular values into ascending order. Column types: 0 has zeros in
    // the lower half, 1 in the upper half, 2 is dense, 3 has been deflated.
    for i in 1..n {
        dsigma[i] = d[idxq[i]];
        zk[i] = z[idxq[i]];
        idxc[i] = idxq[i];
    }
    lamrg(nl, &dsigma[1..], false, &mut idx[1..]);
    for i in 1..n {
        let from = 1 + idx[i];
        d[i] = dsigma[from];
        z[i] = zk[from];
        // From here on, `idx` leads directly to the shifted arrays.
        idx[i] = idxc[from];
        coltyp[i] = u8::from(idx[i] > nl);
    }

    let tol = Float::max(abs(alpha), abs(beta));
    let tol = lit::<R>(64.0) * R::EPS * Float::max(abs(d[n - 1]), tol);
    let mut k = 1;
    // Deflated columns are collected at the end.
    let mut k2 = n;
    let mut pending: Option<usize> = None;
    for j in 1..n {
        if abs(z[j]) <= tol {
            // Deflate due to a small z component.
            k2 -= 1;
            idxp[k2] = j;
            coltyp[j] = 3;
            continue;
        }
        let Some(jprev) = pending.replace(j) else {
            continue;
        };
        if d[j] - d[jprev] <= tol {
            // Two close singular values: a rotation makes one component of z
            // vanish.
            let (s, c) = (z[jprev], z[j]);
            let tau = lapy2(c, s);
            let (c, s) = (c / tau, -s / tau);
            z[j] = tau;
            z[jprev] = zero;
            let (from, to) = (home(idx[jprev]), home(idx[j]));
            rot_v(u.col(from), u.col(to), c, s);
            rot_v(v.col(from), v.col(to), c, s);
            if coltyp[j] != coltyp[jprev] {
                coltyp[j] = 2;
            }
            coltyp[jprev] = 3;
            k2 -= 1;
            for jp in jprev..j {
                idxp[k2 + j - 1 - jp] = jp;
            }
        } else {
            zk[k] = z[jprev];
            dsigma[k] = d[jprev];
            idxp[k] = jprev;
            k += 1;
        }
    }
    if let Some(jprev) = pending {
        zk[k] = z[jprev];
        dsigma[k] = d[jprev];
        idxp[k] = jprev;
        k += 1;
    }

    // Group the columns by type: `idxc` lists the positions in `dsigma`.
    let mut count = [0; 4];
    for &t in &coltyp[1..] {
        count[t as usize] += 1;
    }
    let [c1, c2, c3, deflated] = count;
    let mut at = [1, 1 + c1, 1 + c1 + c2, 1 + c1 + c2 + c3];
    for j in 1..n {
        let slot = &mut at[coltyp[idxp[j]] as usize];
        idxc[*slot] = j;
        *slot += 1;
    }
    debug_assert_eq!(k, n - deflated);
    for j in k..n {
        dsigma[j] = d[idxp[j]];
    }
    // Where the column for position `j` of `dsigma` is found.
    let source = |j: usize| home(idx[idxp[j]]);

    // Copy the columns, but only the halves that are not zero. If the dense ones are
    // put between the upper and the lower ones, both halves are contiguous. V has
    // one more column, for the middle row; it is dense and comes between the upper
    // and the other dense ones.
    let (upper, dense) = (&idxc[1..1 + c1], &idxc[1 + c1 + c2..k]);
    let lower = &idxc[1 + c1..1 + c1 + c2];
    let (c13, c32) = (c1 + c3, c3 + c2);
    let (rows_u, rows_v) = (nl + 1, m - nl - 1);
    let (upper_u, rest) = ws.vectors.split_at_mut(nl * c13);
    let (lower_u, rest) = rest.split_at_mut(nr * c32);
    let (upper_v, rest) = rest.split_at_mut(rows_u * (c13 + 1));
    let upper_u = Mat::packed(upper_u, nl, c13);
    let lower_u = Mat::packed(lower_u, nr, c32);
    let upper_v = Mat::packed(upper_v, rows_u, c13 + 1);
    let lower_v = Mat::packed(rest, rows_v, c32 + 1);
    let copy = |src: Mat<'_, R>, list: &[usize], dst: Mat<'_, R>, first: usize| {
        for (i, &j) in list.iter().enumerate() {
            dst.col(first + i).copy_from(src.col(source(j)));
        }
    };
    let (u_top, u_bottom) = (u.sub(0, 0, nl, n), u.sub(nl + 1, 0, nr, n));
    copy(u_top, upper, upper_u, 0);
    copy(u_top, dense, upper_u, c1);
    copy(u_bottom, dense, lower_u, 0);
    copy(u_bottom, lower, lower_u, c3);
    let (v_top, v_bottom) = (v.sub(0, 0, rows_u, m), v.sub(rows_u, 0, rows_v, m));
    copy(v_top, upper, upper_v, 0);
    copy(v_top, dense, upper_v, c1 + 1);
    copy(v_bottom, dense, lower_v, 1);
    copy(v_bottom, lower, lower_v, c3 + 1);

    // The first component of z combines the middle column, which is zero in the
    // lower half, with the additional one, which is zero in the upper half.
    dsigma[0] = zero;
    let half_tol = tol / R::TWO;
    if abs(dsigma[1]) <= half_tol {
        dsigma[1] = half_tol;
    }
    let (top, bottom) = (upper_v.col(c1), lower_v.col(0));
    top.copy_from(v_top.col(nl));
    if m > n {
        let mut r = lapy2(z1, zm);
        let (mut c, mut s) = (one, zero);
        if r <= tol {
            r = tol;
        } else {
            (c, s) = (z1 / r, zm / r);
        }
        zk[0] = r;
        let extra = v.col(m - 1);
        bottom.copy_from(extra.sub(rows_u, rows_v));
        extra.sub(0, rows_u).copy_from(top);
        scal_v(-s, extra.sub(0, rows_u));
        scal_v(c, extra.sub(rows_u, rows_v));
        scal_v(c, top);
        scal_v(s, bottom);
    } else {
        bottom.copy_from(v_bottom.col(nl));
        zk[0] = if abs(z1) <= tol { tol } else { z1 };
    }

    // Deflated singular values and vectors go to the end.
    for a in [u, v] {
        let rest = Mat::packed(&mut ws.factor[..a.rows() * deflated], a.rows(), deflated);
        for j in k..n {
            rest.col(j - k).copy_from(a.col(source(j)));
        }
        a.sub(0, k, a.rows(), deflated).copy_from(rest);
    }
    d[k..].copy_from_slice(&dsigma[k..]);

    // Singular values and vectors of the modified diagonal matrix (xLASD3).
    let (dsigma, zk) = (&dsigma[..k], &mut zk[..k]);
    let (middle, right) = (u.row_at(nl, 0, k), v.sub(0, 0, m, k));
    if k == 1 {
        d[0] = abs(zk[0]);
        right
            .sub(0, 0, rows_u, 1)
            .copy_from(upper_v.sub(0, 0, rows_u, 1));
        right
            .sub(rows_u, 0, rows_v, 1)
            .copy_from(lower_v.sub(0, 0, rows_v, 1));
        u.col(0).fill(zero);
        middle.set(0, if zk[0] > zero { one } else { -one });
    } else {
        // The leading parts of U and V serve as scratch space.
        let (delta, work) = (u.sub(0, 0, k, k), v.sub(0, 0, k, k));
        // SAFETY: the matrices are different, and nothing else refers to their
        // elements while the slices for one column are in use.
        let columns = |j: usize| unsafe { (column(delta, j), column(work, j)) };
        let signs = &mut z[..k];
        signs.copy_from_slice(zk);
        let rho = nrm2_v(Vct::new(zk));
        lascl_slice(rho, one, zk);
        let rho = rho * rho;
        for (j, sigma) in d[..k].iter_mut().enumerate() {
            let (minus, plus) = columns(j);
            *sigma = lasd4(j, dsigma, zk, minus, rho, plus).ok_or(Error::NoConvergence(1))?;
        }
        // Recompute z so that the computed singular values are exact for it.
        let (minus, plus) = columns(k - 1);
        for i in 0..k {
            zk[i] = minus[i] * plus[i];
        }
        for j in 0..k - 1 {
            let (minus, plus) = columns(j);
            // The poles without the one closest to this singular value.
            for (range, pole) in [(0..j + 1, dsigma[j + 1]), (j + 1..k, dsigma[j])] {
                let r = || range.clone();
                multiply_ratios(&mut zk[r()], &minus[r()], &plus[r()], &dsigma[r()], pole);
            }
        }
        for (x, &old) in zk.iter_mut().zip(&*signs) {
            *x = sign(abs(*x).sqrt(), old);
        }
        // Singular vectors, not normalised.
        for j in 0..k {
            let (left, right) = columns(j);
            singular_vectors(zk, dsigma, left, right);
            left[0] = -one;
        }
        let factor = Mat::packed(&mut ws.factor[..(k - 1) * k], k - 1, k);
        for j in 0..k {
            let left = columns(j).0;
            let norm = nrm2_v(Vct::new(left));
            let order = upper.iter().chain(dense).chain(lower);
            // SAFETY: as above.
            let out = unsafe { column(factor, j) };
            for (x, &i) in out.iter_mut().zip(order) {
                *x = left[i] / norm;
            }
            signs[j] = left[0] / norm;
        }
        let product = |a: Mat<'_, R>, b: Mat<'_, R>, c: Mat<'_, R>| {
            gemm_v(Op::N, Op::N, one, a, b, zero, c);
        };
        product(upper_u, factor.sub(0, 0, c13, k), u.sub(0, 0, nl, k));
        product(lower_u, factor.sub(c1, 0, c32, k), u.sub(nl + 1, 0, nr, k));
        middle.copy_from(Vct::new(signs));
        let factor = Mat::packed(&mut ws.factor[..k * k], k, k);
        for j in 0..k {
            let vector = columns(j).1;
            let norm = nrm2_v(Vct::new(vector));
            let order = upper.iter().chain(&[0]).chain(dense).chain(lower);
            // SAFETY: as above.
            let out = unsafe { column(factor, j) };
            for (x, &i) in out.iter_mut().zip(order) {
                *x = vector[i] / norm;
            }
        }
        product(
            upper_v,
            factor.sub(0, 0, c13 + 1, k),
            right.sub(0, 0, rows_u, k),
        );
        product(
            lower_v,
            factor.sub(c1, 0, c32 + 1, k),
            right.sub(rows_u, 0, rows_v, k),
        );
    }
    lascl_slice(one, norm, d);
    lamrg(k, d, true, idxq);
    Ok(())
}

/// `z[i] *= minus[i] * plus[i] / (d[i] - pole) / (d[i] + pole)`.
pub(super) fn multiply_ratios<R: Real>(z: &mut [R], minus: &[R], plus: &[R], d: &[R], pole: R) {
    struct Ratios<'a, R> {
        z: &'a mut [R],
        minus: &'a [R],
        plus: &'a [R],
        d: &'a [R],
        pole: R,
    }
    impl<R: Real> Kernel<R> for Ratios<'_, R> {
        type Out = ();

        #[inline(always)]
        unsafe fn run<S: Simd<E = R>>(self) {
            let n = self.z.len();
            let mut i = 0;
            // SAFETY: all slices have the same length.
            unsafe {
                let pole = S::splat(self.pole);
                while n - i >= S::N {
                    let p = self.z.as_mut_ptr().add(i);
                    let d = S::load(self.d.as_ptr().add(i));
                    let minus = S::load(self.minus.as_ptr().add(i));
                    let x = S::mul(minus, S::load(self.plus.as_ptr().add(i)));
                    let x = S::div(S::div(x, S::sub(d, pole)), S::add(d, pole));
                    S::store(p, S::mul(S::load(p), x));
                    i += S::N;
                }
            }
            while i < n {
                let d = self.d[i];
                self.z[i] *= self.minus[i] * self.plus[i] / (d - self.pole) / (d + self.pole);
                i += 1;
            }
        }
    }
    let n = z.len();
    assert!(minus.len() == n && plus.len() == n && d.len() == n);
    // SAFETY: the lengths match.
    unsafe {
        R::dispatch(Ratios {
            z,
            minus,
            plus,
            d,
            pole,
        })
    }
}

/// `v[i] = z[i] / u[i] / v[i]`, then `u[i] = d[i] * v[i]`.
fn singular_vectors<R: Real>(z: &[R], d: &[R], u: &mut [R], v: &mut [R]) {
    struct Vectors<'a, R> {
        z: &'a [R],
        d: &'a [R],
        u: &'a mut [R],
        v: &'a mut [R],
    }
    impl<R: Real> Kernel<R> for Vectors<'_, R> {
        type Out = ();

        #[inline(always)]
        unsafe fn run<S: Simd<E = R>>(self) {
            let n = self.z.len();
            let mut i = 0;
            // SAFETY: all slices have the same length.
            unsafe {
                while n - i >= S::N {
                    let (u, v) = (self.u.as_mut_ptr().add(i), self.v.as_mut_ptr().add(i));
                    let x = S::div(S::load(self.z.as_ptr().add(i)), S::load(u));
                    let x = S::div(x, S::load(v));
                    S::store(v, x);
                    S::store(u, S::mul(S::load(self.d.as_ptr().add(i)), x));
                    i += S::N;
                }
            }
            while i < n {
                self.v[i] = self.z[i] / self.u[i] / self.v[i];
                self.u[i] = self.d[i] * self.v[i];
                i += 1;
            }
        }
    }
    let n = z.len();
    assert!(d.len() == n && u.len() == n && v.len() == n);
    // SAFETY: the lengths match.
    unsafe { R::dispatch(Vectors { z, d, u, v }) }
}
