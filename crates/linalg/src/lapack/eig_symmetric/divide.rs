//! Divide and conquer for symmetric tridiagonal matrices
//! (`f2c_{s,d,c,z}_lapack.c`: `?stedc`, `?laed0`, `?laed1`, `?laed2`, `?laed3`).
//!
//! The matrix is cut into parts of at most 25 rows by subtracting matrices of rank one.
//! Going back, two parts at a time are merged: with the eigenvectors `Q1` and `Q2` of
//! both the merged matrix is `Q * (diag(d) + rho * z * z^T) * Q^T`, where `Q` has `Q1`
//! and `Q2` on its diagonal and `z` consists of the last row of `Q1` and the first
//! row of `Q2`. Eigenvalues that are equal, or whose element of `z` is zero, up to rounding
//! errors, are done ("deflated"); the others are roots of the secular equation.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Vector};
use rustynumpy_math::parallel::{self, SyncPtr};

use super::accumulate::{accumulate, lacrm};
use super::ql::{rescale, sort_with_vectors, steqr, sterf};
use super::secular::laed4;
use super::{Compz, as_real};
use crate::lapack::util::{Norm, block, eps, lamrg, lanst, lapy2, real};

/// Eigenvalues in increasing order and, depending on `compz`, eigenvectors of the
/// symmetric tridiagonal matrix `T` with the diagonal `d` and the off-diagonal `e`, by
/// divide and conquer. See [`steqr`] for the arguments.
///
/// Returns 0, or `i * (n + 1) + j` if the algorithm failed for the rows and columns `i` to
/// `j` (1-based) of a part of the matrix. `d` and `z` are of no use then. For
/// [`Compz::None`] this is [`sterf`].
///
/// If `e` contains NaN, the matrix falls apart there, and the result is 0.
pub unsafe fn stedc<T: BlasScalar>(
    compz: Compz,
    d: &mut [T::Real],
    e: &mut [T::Real],
    z: Mat<T>,
) -> usize {
    let n = d.len();
    assert_eq!(e.len(), n.max(1) - 1, "stedc: lengths");
    if compz == Compz::None {
        return sterf(d, e);
    }
    assert!(
        z.cols() == n && (compz == Compz::Vectors || z.rows() == n),
        "stedc: size of the eigenvectors"
    );
    if n <= block::SMALL_PROBLEM {
        return steqr(compz, d, e, z);
    }
    if compz == Compz::Identity && (T::IS_COMPLEX || z.rs() != 1) {
        // The eigenvectors are real; compute them in memory with contiguous columns.
        let mut vectors = vec![T::Real::ZERO; n * n];
        let vectors = Mat::from_slice(&mut vectors, n, n, n);
        let info = stedc(compz, d, e, vectors);
        for j in 0..n {
            for i in 0..n {
                z.set(i, j, T::from_real(vectors.at(i, j)));
            }
        }
        return info;
    }

    // The view as real numbers if the parts fill a unit matrix.
    let blocks = (compz == Compz::Identity).then(|| as_real(z));
    if compz == Compz::Identity {
        z.fill(T::ZERO, T::ONE);
    }
    if lanst(Norm::Max, d, e) == T::Real::ZERO {
        return 0;
    }
    let mut start = 0;
    while start < n {
        // The rows up to the next negligible element of `e` are a problem of their own.
        let negligible = |i: &usize| {
            let tiny = eps::<T::Real>() * d[*i].abs().sqrt() * d[*i + 1].abs().sqrt();
            let v = e[*i].abs();
            v <= tiny || v.is_nan() || tiny.is_nan()
        };
        let end = (start..n - 1).find(negligible).map_or(n, |i| i + 1);
        let m = end - start;
        if m == 1 {
            start = end;
            continue;
        }
        let (d, e) = (&mut d[start..end], &mut e[start..end - 1]);
        let mut info;
        if m > block::SMALL_PROBLEM {
            let norm = lanst(Norm::Max, d, e);
            rescale(norm, T::Real::ONE, d);
            rescale(norm, T::Real::ONE, e);
            info = match blocks {
                Some(z) => laed0(d, e, z.sub(start, start, m, m)),
                None => accumulate(d, e, z.sub(0, start, z.rows(), m)),
            };
            if info != 0 {
                info = (info / (m + 1) + start) * (n + 1) + info % (m + 1) + start;
            }
            rescale(T::Real::ONE, norm, d);
        } else {
            info = match blocks {
                Some(z) => steqr(Compz::Identity, d, e, z.sub(start, start, m, m)),
                None => {
                    // One product is faster than many rotations of long columns.
                    let mut vectors = vec![T::Real::ZERO; m * m];
                    let vectors = Mat::from_slice(&mut vectors, m, m, m);
                    let info = steqr(Compz::Identity, d, e, vectors);
                    let z = z.sub(0, start, z.rows(), m);
                    let mut copy = vec![T::ZERO; z.rows() * m];
                    let copy = Mat::from_slice(&mut copy, z.rows(), m, z.rows());
                    copy.copy_from(z);
                    lacrm(copy, vectors, z);
                    info
                }
            };
            if info != 0 {
                info = failed(n, start, end);
            }
        }
        if info != 0 {
            return info;
        }
        start = end;
    }
    // Even if there was only one part, deflation may have changed the order of eigenvalues that are
    // very close.
    sort_with_vectors(d, z);
    0
}

/// Cut the matrix into parts of about the same size, at most 25 rows. Returns the first
/// row of each and the number of rows; the number of parts is a power of two.
pub(super) fn cut<R: RealScalar>(d: &mut [R], e: &[R]) -> Vec<usize> {
    let mut sizes = vec![d.len()];
    while sizes[sizes.len() - 1] > block::SMALL_PROBLEM {
        sizes = sizes.iter().flat_map(|n| [n / 2, n.div_ceil(2)]).collect();
    }
    let mut bounds = vec![0];
    for size in sizes {
        bounds.push(bounds[bounds.len() - 1] + size);
    }
    for &b in &bounds[1..bounds.len() - 1] {
        d[b - 1] -= e[b - 1].abs();
        d[b] -= e[b - 1].abs();
    }
    bounds
}

/// LAPACK's `info` for a failure in the rows `start..end` of a matrix of order `n`.
pub(super) fn failed(n: usize, start: usize, end: usize) -> usize {
    (start + 1) * (n + 1) + end
}

/// Work space of the merges.
struct Workspace<R> {
    z: Vec<R>,
    dlamda: Vec<R>,
    w: Vec<R>,
    /// Columns of `q` that are about to be multiplied, and the other factor.
    q2: Vec<R>,
    indx: Vec<usize>,
    indxc: Vec<usize>,
    indxp: Vec<usize>,
    kinds: Vec<usize>,
    rotations: Vec<Rotation<R>>,
}

impl<R: RealScalar> Workspace<R> {
    fn new(n: usize) -> Self {
        Workspace {
            z: vec![R::ZERO; n],
            dlamda: vec![R::ZERO; n],
            w: vec![R::ZERO; n],
            q2: vec![R::ZERO; n * n + n],
            indx: vec![0; n],
            indxc: vec![0; n],
            indxp: vec![0; n],
            kinds: vec![0; n],
            rotations: Vec::new(),
        }
    }
}

/// All eigenvalues and eigenvectors of a tridiagonal matrix whose off-diagonal has no
/// negligible elements, in increasing order. `q` must be a unit matrix with contiguous
/// columns and receives the eigenvectors. Returns LAPACK's `info`.
unsafe fn laed0<R: RealScalar>(d: &mut [R], e: &mut [R], q: Mat<R>) -> usize {
    let n = d.len();
    let mut bounds = cut(d, e);
    // For each part the permutation that sorts its eigenvalues.
    let mut order = vec![0; n];
    for part in bounds.windows(2) {
        let (start, end) = (part[0], part[1]);
        let m = end - start;
        let q = q.sub(start, start, m, m);
        if steqr(Compz::Identity, &mut d[start..end], &mut e[start..end - 1], q) != 0 {
            return failed(n, start, end);
        }
        order[start..end].iter_mut().enumerate().for_each(|(i, o)| *o = i);
    }
    let mut work = Workspace::new(n);
    while bounds.len() > 2 {
        for part in bounds.windows(3).step_by(2) {
            let (start, middle, end) = (part[0], part[1], part[2]);
            let m = end - start;
            let q = q.sub(start, start, m, m);
            let (d, order) = (&mut d[start..end], &mut order[start..end]);
            if laed1(middle - start, d, q, order, e[middle - 1], &mut work) != 0 {
                return failed(n, start, end);
            }
        }
        bounds = bounds.into_iter().step_by(2).collect();
    }
    // The last merge has left the deflated eigenvalues at the end.
    let q2 = Mat::from_slice(&mut work.q2, n, n, n);
    for (i, &j) in order.iter().enumerate() {
        work.z[i] = d[j];
        q2.col(i).copy_from(q.col(j));
    }
    d.copy_from_slice(&work.z);
    q.copy_from(q2);
    0
}

/// Merge the eigenvalues and eigenvectors of two neighbouring parts, of which the first
/// has `n1` rows.
///
/// `order` holds the permutations that sort the eigenvalues of each part and receives
/// that of the result. `rho` is the element of the off-diagonal that was cut.
unsafe fn laed1<R: RealScalar>(
    n1: usize,
    d: &mut [R],
    q: Mat<R>,
    order: &mut [usize],
    rho: R,
    work: &mut Workspace<R>,
) -> usize {
    let n = d.len();
    let z = &mut work.z[..n];
    for (j, z) in z.iter_mut().enumerate() {
        *z = q.at(if j < n1 { n1 - 1 } else { n1 }, j);
    }
    let rho = normalise(n1, rho, z);
    let Some((k, kinds)) = laed2(n1, d, q, order, rho, work) else {
        order.iter_mut().enumerate().for_each(|(i, o)| *o = i);
        return 0;
    };
    let info = laed3(n1, k, kinds, d, q, rho, work);
    if info == 0 {
        lamrg(k, d, true, false, order);
    }
    info
}

/// Scale `z`, which consists of two vectors of norm 1, to the norm 1 and make `rho`
/// positive. Returns the new `rho`.
pub(super) fn normalise<R: RealScalar>(n1: usize, rho: R, z: &mut [R]) -> R {
    if rho < R::ZERO {
        z[n1..].iter_mut().for_each(|v| *v = -*v);
    }
    let t = R::ONE / real::<R>(2.0).sqrt();
    z.iter_mut().for_each(|v| *v *= t);
    (rho * real(2.0)).abs()
}

/// Largest modulus of the numbers that are not NaN.
pub(super) fn largest<R: RealScalar>(x: &[R]) -> R {
    x.iter().fold(R::ZERO, |max, v| if v.abs() > max { v.abs() } else { max })
}

/// A rotation of the columns `x` and `y`: `(c * x + s * y, c * y - s * x)`.
#[derive(Clone, Copy)]
pub(super) struct Rotation<R> {
    pub x: usize,
    pub y: usize,
    pub c: R,
    pub s: R,
}

/// Rounding errors, relative to the norm, below which a merge neglects an element. Current versions
/// of LAPACK have this number for real matrices and 8 for complex ones.
pub(super) const TOLERANCE: f64 = 64.0;

/// Find the eigenvalues of `diag(d) + rho * z * z^T` that are known already, and make
/// rotations that produce more of them where elements of `d` are close to each other.
/// `sorted(i)` is the position of the `i`th smallest element of `d`. There must be an
/// element of `z` that is not negligible.
///
/// Returns the number `k` of eigenvalues that are left; `dlamda[..k]` and `w[..k]` are
/// the elements of `d` and `z` for the secular equation. `indxp` receives the positions of
/// the eigenvalues that are left in increasing order, and behind them those of the others in
/// decreasing order.
pub(super) fn deflate<R: RealScalar>(
    d: &mut [R],
    z: &mut [R],
    rho: R,
    tol: R,
    sorted: impl Fn(usize) -> usize,
    dlamda: &mut [R],
    w: &mut [R],
    indxp: &mut [usize],
    rotations: &mut Vec<Rotation<R>>,
) -> usize {
    let n = d.len();
    rotations.clear();
    let (mut k, mut k2) = (0, n);
    // The last one that is not deflated so far; it may be rotated away.
    let mut pending = None;
    let mut keep = |p: usize, d: &[R], z: &[R], indxp: &mut [usize]| {
        (dlamda[k], w[k], indxp[k]) = (d[p], z[p], p);
        k += 1;
    };
    for j in (0..n).map(sorted) {
        if rho * z[j].abs() <= tol {
            // The element of z is negligible.
            k2 -= 1;
            indxp[k2] = j;
            continue;
        }
        let Some(p) = pending.replace(j) else { continue };
        let tau = lapy2(z[j], z[p]);
        let t = d[j] - d[p];
        let (c, s) = (z[j] / tau, -z[p] / tau);
        if (t * c * s).abs() <= tol {
            // The eigenvalues are close enough to make z[p] zero.
            (z[p], z[j]) = (R::ZERO, tau);
            rotations.push(Rotation { x: p, y: j, c, s });
            let (cc, ss) = (c * c, s * s);
            (d[p], d[j]) = (d[p] * cc + d[j] * ss, d[p] * ss + d[j] * cc);
            // Insert it among the others that are deflated.
            k2 -= 1;
            let mut i = k2;
            while i + 1 < n && d[p] < d[indxp[i + 1]] {
                indxp[i] = indxp[i + 1];
                i += 1;
            }
            indxp[i] = p;
        } else {
            keep(p, d, z, indxp);
        }
    }
    if let Some(p) = pending {
        keep(p, d, z, indxp);
    }
    k
}

// Where the elements of an eigenvector that are not zero are, before the merge.
/// In the first part.
const FIRST: usize = 0;
/// In both, because of a rotation.
const BOTH: usize = 1;
/// In the second part.
const SECOND: usize = 2;
/// The eigenvector is done.
const DEFLATED: usize = 3;

/// Deflate, and sort the columns of `q` by their structure into `work.q2`.
///
/// Returns the size of the secular equation, whose data are in `work.dlamda` and
/// `work.w`, and the numbers of columns with each structure, or `None` if there is
/// nothing to solve. The deflated eigenvalues and eigenvectors are at the end of `d` and `q`
/// then.
unsafe fn laed2<R: RealScalar>(
    n1: usize,
    d: &mut [R],
    q: Mat<R>,
    order: &mut [usize],
    rho: R,
    work: &mut Workspace<R>,
) -> Option<(usize, [usize; 4])> {
    let n = d.len();
    let n2 = n - n1;
    let z = &mut work.z[..n];
    let (dlamda, w) = (&mut work.dlamda[..n], &mut work.w[..n]);
    let (indx, indxc) = (&mut work.indx[..n], &mut work.indxc[..n]);
    let (indxp, kinds) = (&mut work.indxp[..n], &mut work.kinds[..n]);
    // Sort the eigenvalues of both parts together.
    order[n1..].iter_mut().for_each(|o| *o += n1);
    for (v, &o) in dlamda.iter_mut().zip(&*order) {
        *v = d[o];
    }
    lamrg(n1, dlamda, true, true, indxc);
    for (i, &c) in indx.iter_mut().zip(&*indxc) {
        *i = order[c];
    }

    let zmax = largest(z);
    let tol = real::<R>(TOLERANCE) * eps::<R>() * RealScalar::max(largest(d), zmax);
    if rho * zmax <= tol {
        // The change is negligible: only sort.
        let q2 = Mat::from_slice(&mut work.q2, n, n, n);
        for (j, &i) in indx.iter().enumerate() {
            q2.col(j).copy_from(q.col(i));
            dlamda[j] = d[i];
        }
        q.copy_from(q2);
        d.copy_from_slice(dlamda);
        return None;
    }

    let k = deflate(d, z, rho, tol, |i| indx[i], dlamda, w, indxp, &mut work.rotations);
    kinds[..n1].fill(FIRST);
    kinds[n1..].fill(SECOND);
    for r in &work.rotations {
        if kinds[r.x] != kinds[r.y] {
            kinds[r.y] = BOTH;
        }
        q.col(r.x).rot(q.col(r.y), r.c, r.s);
    }
    for &p in &indxp[k..] {
        kinds[p] = DEFLATED;
    }
    let mut counts = [0; 4];
    kinds.iter().for_each(|&kind| counts[kind] += 1);
    // The columns grouped by structure: `indx` has their positions in `q`, `indxc` those
    // among the sorted eigenvalues.
    let mut next = [0, counts[0], counts[0] + counts[1], counts[0] + counts[1] + counts[2]];
    for (j, &p) in indxp.iter().enumerate() {
        let to = &mut next[kinds[p]];
        (indx[*to], indxc[*to]) = (p, j);
        *to += 1;
    }

    // Copy the parts of the columns that are not zero: the first rows, the second rows, and
    // whole columns.
    let n12 = counts[FIRST] + counts[BOTH];
    let n23 = counts[BOTH] + counts[SECOND];
    let (top, rest) = work.q2.split_at_mut(n12 * n1);
    let (bottom, done) = rest.split_at_mut(n23 * n2);
    let top = Mat::from_slice(top, n1, n12, n1);
    let bottom = Mat::from_slice(bottom, n2, n23, n2);
    let done = Mat::from_slice(done, n, n - k, n);
    for (i, &p) in indx.iter().enumerate() {
        let col = q.col(p);
        if i < n12 {
            top.col(i).copy_from(col.sub(0, n1));
        }
        if i >= counts[FIRST] && i < k {
            bottom.col(i - counts[FIRST]).copy_from(col.from(n1));
        }
        if i >= k {
            done.col(i - k).copy_from(col);
        }
        z[i] = d[p];
    }
    q.from(0, k).copy_from(done);
    d[k..].copy_from_slice(&z[k..]);
    Some((k, counts))
}

/// Solve the secular equation that [`laed2`] has prepared and compute the first `k`
/// eigenvalues and eigenvectors, which are not sorted. Returns 1 if a root was not found.
unsafe fn laed3<R: RealScalar>(
    n1: usize,
    k: usize,
    counts: [usize; 4],
    d: &mut [R],
    q: Mat<R>,
    rho: R,
    work: &mut Workspace<R>,
) -> usize {
    let n2 = d.len() - n1;
    let vectors = q.sub(0, 0, k, k);
    let order = Some(&work.indxc[..k]);
    let (dlamda, w) = (&work.dlamda[..k], &mut work.w[..k]);
    let info = secular_vectors(dlamda, w, rho, &mut d[..k], vectors, order);
    if info != 0 {
        return info;
    }
    let n12 = counts[FIRST] + counts[BOTH];
    let n23 = counts[BOTH] + counts[SECOND];
    let used = n12 * n1 + n23 * n2;
    let needed = used + n12.max(n23) * k;
    if work.q2.len() < needed {
        work.q2.resize(needed, R::ZERO);
    }
    let (columns, factor) = work.q2.split_at_mut(used);
    let (top, bottom) = columns.split_at_mut(n12 * n1);
    let top = Mat::from_slice(top, n1, n12, n1);
    let bottom = Mat::from_slice(bottom, n2, n23, n2);
    // The rows of the product come from the vectors in the same place, so these are copied.
    // The second product goes first, as n12 <= n1.
    let mut multiply = |to: Mat<R>, a: Mat<R>, b: Mat<R>| {
        if a.cols() == 0 {
            return to.fill(R::ZERO, R::ZERO);
        }
        let copy = Mat::from_slice(factor, b.rows(), k, b.rows());
        copy.copy_from(b);
        to.gemm(R::ONE, a, copy, R::ZERO);
    };
    multiply(q.sub(n1, 0, n2, k), bottom, q.sub(counts[FIRST], 0, n23, k));
    multiply(q.sub(0, 0, n1, k), top, q.sub(0, 0, n12, k));
    0
}

/// Elements of the secular equations worth a thread.
const ELEMENTS_PER_CHUNK: usize = 1 << 13;

/// Eigenvalues `d` and normalised eigenvectors `q` of `diag(dlamda) + rho * w * w^T`.
/// Row `i` of `q` is that of the row `order[i]` of the matrix, `q` is `k` by `k` with
/// contiguous columns. `w` is destroyed. Returns 1 if a root was not found.
///
/// This is the first half of `?laed3`, and with the usual order `?laed9`.
pub(super) unsafe fn secular_vectors<R: RealScalar>(
    dlamda: &[R],
    w: &mut [R],
    rho: R,
    d: &mut [R],
    q: Mat<R>,
    order: Option<&[usize]>,
) -> usize {
    let k = dlamda.len();
    assert!(w.len() == k && d.len() == k && q.order() == k && q.rs() == 1, "laed3: sizes");
    let row = |i: usize| order.map_or(i, |order| order[i]);
    let chunk = ELEMENTS_PER_CHUNK.div_ceil(k.max(1));
    let shared_q = SyncPtr::new(q.ptr());
    let step = q.cs();
    // SAFETY (for all uses): threads use different columns, or only read them.
    let column = |j: usize| shared_q.get().wrapping_offset(j as isize * step);

    let roots = SyncPtr::new(d.as_mut_ptr());
    let failed = std::sync::atomic::AtomicBool::new(false);
    let relaxed = std::sync::atomic::Ordering::Relaxed;
    {
        let w = &*w;
        parallel::for_each_range(k, chunk, |range| {
            for j in range {
                let delta = std::slice::from_raw_parts_mut(column(j), k);
                let (root, info) = laed4(j, dlamda, w, delta, rho);
                *roots.get().add(j) = root;
                if info != 0 {
                    failed.store(true, relaxed);
                }
            }
        });
    }
    if failed.load(relaxed) {
        return 1;
    }
    if k == 2 {
        for j in 0..2 {
            let v = [q.at(0, j), q.at(1, j)];
            q.set(0, j, v[row(0)]);
            q.set(1, j, v[row(1)]);
        }
    }
    if k <= 2 {
        return 0;
    }

    // Replace `w` by the vector for which the computed eigenvalues are the exact ones
    // (Gu and Eisenstat). Only this makes the eigenvectors orthogonal.
    let new = SyncPtr::new(w.as_mut_ptr());
    parallel::for_each_range(k, chunk, |rows| {
        let mut products: Vec<R> = rows.clone().map(|i| *column(i).add(i)).collect();
        for j in 0..k {
            let delta = column(j).cast_const();
            let mut multiply = |part: std::ops::Range<usize>| {
                for i in part {
                    products[i - rows.start] *= *delta.add(i) / (dlamda[i] - dlamda[j]);
                }
            };
            multiply(rows.start..rows.end.min(j).max(rows.start));
            multiply(rows.start.max(j + 1).min(rows.end)..rows.end);
        }
        for (i, product) in rows.zip(products) {
            let w = new.get().add(i);
            *w = (-product).sqrt().copysign(*w);
        }
    });
    let w = &*w;
    parallel::for_each_range(k, chunk, |range| {
        let mut s = vec![R::ZERO; k];
        for j in range {
            let q = std::slice::from_raw_parts_mut(column(j), k);
            for i in 0..k {
                s[i] = w[i] / q[i];
            }
            let length = Vector::from_slice(&mut s).nrm2();
            for i in 0..k {
                q[i] = s[row(i)] / length;
            }
        }
    });
    0
}
