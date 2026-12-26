//! Divide and conquer that multiplies a given matrix by the eigenvectors
//! (`f2c_{s,d,c,z}_lapack.c`: `?laed0` for `icompq = 1`, `?laed7`, `?laed8`, `?laed9`,
//! `?laeda`, `?lacrm`).
//!
//! The eigenvectors of the tridiagonal matrix itself are never formed. They are kept as the
//! factors of all merges, from which `laeda` computes the two rows that a merge needs.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};

use super::divide::{
    Rotation, TOLERANCE, cut, deflate, failed, largest, normalise, secular_vectors,
};
use super::{Compz, as_real, steqr};
use crate::lapack::util::{eps, lamrg, real};

/// `c = a * b` with a real `b`.
pub unsafe fn lacrm<T: BlasScalar>(a: Mat<T>, b: Mat<T::Real>, c: Mat<T>) {
    let (one, zero) = (T::Real::ONE, T::Real::ZERO);
    if !T::IS_COMPLEX {
        return as_real(c).gemm(one, as_real(a), b, zero);
    }
    let (a_re, a_im) = parts(a);
    let (c_re, c_im) = parts(c);
    c_re.gemm(one, a_re, b, zero);
    c_im.gemm(one, a_im, b, zero);
}

/// The real and imaginary parts of a complex matrix.
fn parts<T: BlasScalar>(a: Mat<T>) -> (Mat<T::Real>, Mat<T::Real>) {
    debug_assert!(T::IS_COMPLEX);
    // A complex number consists of two reals without padding.
    let re = a.ptr().cast::<T::Real>();
    let view = |p| Mat::new(p, a.rows(), a.cols(), 2 * a.rs(), 2 * a.cs());
    (view(re), view(re.wrapping_add(1)))
}

/// The factors of a merge of two parts into one of `n` rows. The eigenvectors are
/// `Q * G * P * S`: `Q` is that of the parts, `G` rotates columns, `P` permutes them, and
/// `S` multiplies the first `k`.
struct Merge<R> {
    rotations: Vec<Rotation<R>>,
    /// Column `j` of `Q * G * P` is column `permutation[j]` of `Q * G`.
    permutation: Vec<usize>,
    k: usize,
    /// `S`, by columns.
    vectors: Vec<R>,
}

impl<R: RealScalar> Merge<R> {
    /// `row = row * G * P * S`
    unsafe fn apply(&mut self, row: &mut [R]) {
        for r in &self.rotations {
            let (x, y) = (row[r.x], row[r.y]);
            row[r.x] = r.c * x + r.s * y;
            row[r.y] = r.c * y - r.s * x;
        }
        let mut permuted: Vec<R> = self.permutation.iter().map(|&p| row[p]).collect();
        let k = self.k;
        row[k..].copy_from_slice(&permuted[k..]);
        let s = Mat::from_slice(&mut self.vectors, k, k, k);
        let to = Vector::from_slice(&mut row[..k]);
        to.gemv(R::ONE, s.t(), Vector::from_slice(&mut permuted[..k]), R::ZERO);
    }
}

/// The eigenvectors of all parts so far.
struct Tree<R> {
    /// Order and eigenvectors (by columns) of the parts at the bottom.
    leaves: Vec<(usize, Vec<R>)>,
    /// The merges, by levels.
    levels: Vec<Vec<Merge<R>>>,
}

impl<R: RealScalar> Tree<R> {
    /// The last row of the eigenvectors of one part and the first row of those of the next,
    /// for the merge number `problem` of the current level: `?laeda`.
    unsafe fn middle_rows(&mut self, problem: usize, n1: usize, n: usize) -> Vec<R> {
        let mut z = vec![R::ZERO; n];
        // The parts at the bottom that contain these rows.
        let level = self.levels.len();
        let last = (problem << (level + 1)) + (1 << level) - 1;
        let (m, v) = &self.leaves[last];
        for i in 0..*m {
            z[n1 - m + i] = v[m - 1 + i * m];
        }
        let (m, v) = &self.leaves[last + 1];
        for i in 0..*m {
            z[n1 + i] = v[i * m];
        }
        for (i, merges) in self.levels.iter_mut().enumerate() {
            let last = (problem << (level - i)) + (1 << (level - i - 1)) - 1;
            let merge = &mut merges[last];
            let m = merge.permutation.len();
            merge.apply(&mut z[n1 - m..n1]);
            let merge = &mut merges[last + 1];
            let m = merge.permutation.len();
            merge.apply(&mut z[n1..n1 + m]);
        }
        z
    }
}

/// Eigenvalues in increasing order of a tridiagonal matrix whose off-diagonal has no
/// negligible elements. `q`, which has one column per row of that matrix, is multiplied by the
/// eigenvectors from the right. Returns LAPACK's `info`.
pub(super) unsafe fn accumulate<T: BlasScalar>(
    d: &mut [T::Real],
    e: &mut [T::Real],
    q: Mat<T>,
) -> usize {
    let (n, rows) = (d.len(), q.rows());
    let mut bounds = cut(d, e);
    let mut order = vec![0; n];
    let mut tree = Tree { leaves: Vec::new(), levels: Vec::new() };
    let mut store = vec![T::ZERO; rows * n];
    // Holds the result of the last step, while `q` is work space.
    let store = Mat::from_slice(&mut store, rows, n, rows);
    for part in bounds.windows(2) {
        let (start, end) = (part[0], part[1]);
        let m = end - start;
        let mut vectors = vec![T::Real::ZERO; m * m];
        let v = Mat::from_slice(&mut vectors, m, m, m);
        if steqr(Compz::Identity, &mut d[start..end], &mut e[start..end - 1], v) != 0 {
            return failed(n, start, end);
        }
        lacrm(q.sub(0, start, rows, m), v, store.sub(0, start, rows, m));
        tree.leaves.push((m, vectors));
        order[start..end].iter_mut().enumerate().for_each(|(i, o)| *o = i);
    }
    while bounds.len() > 2 {
        let mut merges = Vec::new();
        for (problem, part) in bounds.windows(3).step_by(2).enumerate() {
            let (start, middle, end) = (part[0], part[1], part[2]);
            let (m, n1) = (end - start, middle - start);
            let mut z = tree.middle_rows(problem, n1, m);
            let (d, order) = (&mut d[start..end], &mut order[start..end]);
            let (store, work) = (store.sub(0, start, rows, m), q.sub(0, start, rows, m));
            match laed7(n1, e[middle - 1], &mut z, d, order, store, work) {
                Some(merge) => merges.push(merge),
                None => return failed(n, start, end),
            }
        }
        tree.levels.push(merges);
        bounds = bounds.into_iter().step_by(2).collect();
    }
    let unsorted = d.to_vec();
    for (i, &j) in order.iter().enumerate() {
        d[i] = unsorted[j];
        q.col(i).copy_from(store.col(j));
    }
    0
}

/// Merge the eigenvalues `d` of two neighbouring parts, of which the first has `n1` rows,
/// and update the columns `q`. `order` holds the permutations that sort the eigenvalues of
/// each part and receives that of the result. `rho` is the element of the off-diagonal that
/// was cut, `z` the result of [`Tree::middle_rows`]. `work` has the size of `q`.
///
/// Returns `None` if a root of the secular equation was not found.
unsafe fn laed7<T: BlasScalar>(
    n1: usize,
    rho: T::Real,
    z: &mut [T::Real],
    d: &mut [T::Real],
    order: &mut [usize],
    q: Mat<T>,
    work: Mat<T>,
) -> Option<Merge<T::Real>> {
    let Deflated { mut merge, dlamda, mut w, rho } = laed8(n1, rho, z, d, order, q, work);
    let k = merge.k;
    if k == 0 {
        order.iter_mut().enumerate().for_each(|(i, o)| *o = i);
        return Some(merge);
    }
    let mut vectors = vec![T::Real::ZERO; k * k];
    let s = Mat::from_slice(&mut vectors, k, k, k);
    if secular_vectors(&dlamda[..k], &mut w[..k], rho, &mut d[..k], s, None) != 0 {
        return None;
    }
    lacrm(work.sub(0, 0, q.rows(), k), s, q.sub(0, 0, q.rows(), k));
    lamrg(k, d, true, false, order);
    merge.vectors = vectors;
    Some(merge)
}

/// A merge without its last factor, and the secular equation for that.
struct Deflated<R> {
    merge: Merge<R>,
    dlamda: Vec<R>,
    w: Vec<R>,
    rho: R,
}

/// The first half of [`laed7`]: sort the eigenvalues, deflate, and store the columns of `q` that
/// are to be multiplied in `work`.
unsafe fn laed8<T: BlasScalar>(
    n1: usize,
    rho: T::Real,
    z: &mut [T::Real],
    d: &mut [T::Real],
    order: &mut [usize],
    q: Mat<T>,
    work: Mat<T>,
) -> Deflated<T::Real> {
    let n = d.len();
    let rho = normalise(n1, rho, z);
    // Sort the eigenvalues of both parts together.
    order[n1..].iter_mut().for_each(|o| *o += n1);
    let mut dlamda: Vec<T::Real> = order.iter().map(|&o| d[o]).collect();
    let mut indx = vec![0; n];
    lamrg(n1, &dlamda, true, true, &mut indx);
    let sorted: Vec<usize> = indx.iter().map(|&i| order[i]).collect();
    let mut w: Vec<T::Real> = sorted.iter().map(|&i| z[i]).collect();
    z.copy_from_slice(&w);
    for (w, &i) in w.iter_mut().zip(&sorted) {
        *w = d[i];
    }
    d.copy_from_slice(&w);

    let tolerance = if T::IS_COMPLEX { 8.0 } else { TOLERANCE };
    let tol = real::<T::Real>(tolerance) * eps::<T::Real>() * largest(d);
    let mut rotations = Vec::new();
    let mut indxp: Vec<usize> = (0..n).collect();
    let k = if rho * largest(z) <= tol {
        0
    } else {
        deflate(d, z, rho, tol, |i| i, &mut dlamda, &mut w, &mut indxp, &mut rotations)
    };
    for r in &mut rotations {
        (r.x, r.y) = (sorted[r.x], sorted[r.y]);
        q.col(r.x).rot(q.col(r.y), r.c, r.s);
    }
    let permutation: Vec<usize> = indxp.iter().map(|&p| sorted[p]).collect();
    for (j, &p) in permutation.iter().enumerate() {
        work.col(j).copy_from(q.col(p));
    }
    // The deflated eigenvalues and their vectors go to the end.
    let done: Vec<T::Real> = indxp[k..].iter().map(|&p| d[p]).collect();
    d[k..].copy_from_slice(&done);
    q.from(0, k).copy_from(work.from(0, k));
    let merge = Merge { rotations, permutation, k, vectors: Vec::new() };
    Deflated { merge, dlamda, w, rho }
}
