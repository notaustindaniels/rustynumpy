//! Singular values and vectors of bidiagonal matrices by divide and conquer
//! (`f2c_{s,d}_lapack.c`: `?bdsdc`, `?lasd0`, `?lasd1`, `?lasd2`, `?lasd3`, `?lasdt`).

use std::ops::Range;

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Uplo};

use super::bdsqr::{lasdq, lower_to_upper, unused};
use super::secular::lasd4;
use crate::lapack::util::{
    Direct, Kind, Norm, Pivot, block, eps, lamrg, lanst, lapy2, lascl, laset, lasr, real, space,
};

/// Multiply all elements by `to / from`.
pub(super) fn rescale<R: RealScalar>(from: R, to: R, x: &mut [R]) {
    let n = x.len();
    let x = Mat::from_slice(x, n, 1, n.max(1));
    // SAFETY: the view is that of a slice.
    unsafe { lascl(Kind::General, from, to, x) };
}

/// A row that separates two subproblems.
#[derive(Clone, Copy, Debug)]
pub(super) struct Node {
    /// The index of the row.
    pub center: usize,
    /// The number of rows before and after it that belong to this node.
    pub nl: usize,
    pub nr: usize,
}

impl Node {
    /// The first row of the subproblem.
    pub fn start(&self) -> usize {
        self.center - self.nl
    }
    /// The number of rows of the subproblem.
    pub fn len(&self) -> usize {
        self.nl + self.nr + 1
    }
}

/// How the problem is divided: the nodes of level `l` are `2^l - 1 .. 2^(l + 1) - 1`.
/// The rows between those of the last level are the small problems, two per node.
pub(super) struct Tree {
    nodes: Vec<Node>,
    levels: usize,
}

impl Tree {
    /// Divide `n` rows, more than [`block::SMALL_PROBLEM`].
    pub fn new(n: usize) -> Self {
        let mut levels = 1;
        while (block::SMALL_PROBLEM + 1) << levels <= n {
            levels += 1;
        }
        let mut nodes = vec![Node { center: n / 2, nl: n / 2, nr: n - n / 2 - 1 }];
        for i in 0..(1 << (levels - 1)) - 1 {
            let Node { center, nl, nr } = nodes[i];
            let (ll, lr) = (nl / 2, nl - nl / 2 - 1);
            nodes.push(Node { center: center - lr - 1, nl: ll, nr: lr });
            let (rl, rr) = (nr / 2, nr - nr / 2 - 1);
            nodes.push(Node { center: center + rl + 1, nl: rl, nr: rr });
        }
        Tree { nodes, levels }
    }

    pub fn levels(&self) -> usize {
        self.levels
    }

    pub fn nodes(&self) -> &[Node] {
        &self.nodes
    }

    /// The indices of the nodes of a level.
    pub fn level(&self, level: usize) -> Range<usize> {
        (1 << level) - 1..(2 << level) - 1
    }

    /// The small problems: their rows, and whether there is a column beyond the last
    /// row, as for all but the last problem.
    pub fn leaves(&self) -> impl Iterator<Item = (Range<usize>, bool)> + '_ {
        let last = self.nodes.len() - 1;
        self.level(self.levels - 1).flat_map(move |i| {
            let node = self.nodes[i];
            let end = node.start() + node.len();
            [(node.start()..node.center, true), (node.center + 1..end, i != last)]
        })
    }
}

/// Split a bidiagonal matrix, scaled to norm 1, where elements next to the diagonal are
/// negligible, and call `solve` for the rows of every part. Diagonal elements that are
/// too small are enlarged before.
pub(super) fn for_each_part<R: RealScalar>(
    d: &mut [R],
    e: &[R],
    mut solve: impl FnMut(&mut [R], Range<usize>) -> usize,
) -> usize {
    let eps = eps::<R>();
    for d in d.iter_mut() {
        if d.abs() < eps {
            *d = eps.copysign(*d);
        }
    }
    let mut start = 0;
    for i in 0..d.len() {
        if i + 1 == d.len() || e[i].abs() < eps {
            let info = solve(d, start..i + 1);
            if info != 0 {
                return info;
            }
            start = i + 1;
        }
    }
    0
}

/// The singular values of the bidiagonal matrix `B` with the diagonal `d` and `e`
/// next to it, in decreasing order in `d`, and with `vectors = Some((u, vt))` the
/// singular vectors: `B = u * diag(d) * vt`, all `n` by `n`. `e` is destroyed.
///
/// Returns 0, or a positive number if the algorithm failed.
pub unsafe fn bdsdc<R: RealScalar>(
    uplo: Uplo,
    d: &mut [R],
    e: &mut [R],
    vectors: Option<(Mat<R>, Mat<R>)>,
) -> usize {
    let n = d.len();
    if n == 0 {
        return 0;
    }
    let e = &mut e[..n - 1];
    if n == 1 {
        if let Some((u, vt)) = vectors {
            u.set(0, 0, R::ONE.copysign(d[0]));
            vt.set(0, 0, R::ONE);
        }
        d[0] = d[0].abs();
        return 0;
    }
    // Rotations that make the matrix upper bidiagonal.
    let mut turn = (Vec::new(), Vec::new());
    if uplo == Uplo::Lower {
        lower_to_upper(d, e, |_, c, s| {
            turn.0.push(c);
            turn.1.push(-s);
        });
    }
    let mut info = 0;
    match vectors {
        None => info = lasdq(false, d, e, unused::<R>(), unused(), unused::<R>()),
        Some((u, vt)) => {
            laset(None, R::ZERO, R::ONE, u);
            laset(None, R::ZERO, R::ONE, vt);
            if n <= block::SMALL_PROBLEM {
                info = lasdq(false, d, e, vt, u, unused::<R>());
            } else {
                let norm = lanst(Norm::Max, d, e);
                if norm == R::ZERO {
                    return 0;
                }
                rescale(norm, R::ONE, d);
                rescale(norm, R::ONE, e);
                let e_ref = &mut *e;
                let mut work = Work::default();
                // The parts do not overlap, but `e` is needed to find them.
                let copy = e_ref.to_vec();
                let failed = for_each_part(d, &copy, |d, part| {
                    let (start, len) = (part.start, part.len());
                    let u = u.sub(start, start, len, len);
                    let vt = vt.sub(start, start, len, len);
                    if start + 1 == n {
                        u.set(0, 0, R::ONE.copysign(d[start]));
                        d[start] = d[start].abs();
                        return 0;
                    }
                    lasd0(&mut d[part], &mut e_ref[start..start + len - 1], u, vt, &mut work)
                });
                if failed != 0 {
                    return failed;
                }
                rescale(R::ONE, norm, d);
            }
        }
    }
    // Selection sort, which moves the vectors as little as possible.
    for i in 0..n - 1 {
        let mut largest = i;
        for j in i + 1..n {
            if d[j] > d[largest] {
                largest = j;
            }
        }
        if largest != i {
            d.swap(i, largest);
            if let Some((u, vt)) = vectors {
                u.col(i).swap(u.col(largest));
                vt.row(i).swap(vt.row(largest));
            }
        }
    }
    if let Some((u, _)) = vectors
        && uplo == Uplo::Lower
    {
        lasr(Side::Left, Pivot::Variable, Direct::Backward, &turn.0, &turn.1, u);
    }
    info
}

/// Work space of [`lasd1`].
#[derive(Default)]
struct Work<R> {
    /// Copies of the vectors.
    u2: Vec<R>,
    vt2: Vec<R>,
    /// Distances to the poles, and vectors of the merged problem.
    p: Vec<R>,
    q: Vec<R>,
}

/// Singular values and vectors of an upper bidiagonal matrix, whose elements are not
/// negligible, by dividing it into small ones. `u` and `vt` are unit matrices at first.
unsafe fn lasd0<R: RealScalar>(
    d: &mut [R],
    e: &mut [R],
    u: Mat<R>,
    vt: Mat<R>,
    work: &mut Work<R>,
) -> usize {
    let n = d.len();
    if n <= block::SMALL_PROBLEM {
        return lasdq(false, d, e, vt, u, unused::<R>());
    }
    let tree = Tree::new(n);
    // Where the values of a solved problem are, in increasing order.
    let mut order = vec![0; n];
    for (rows, extra) in tree.leaves() {
        let (start, len) = (rows.start, rows.len());
        let cols = len + usize::from(extra);
        let vt = vt.sub(start, start, cols, cols);
        let u = u.sub(start, start, len, len);
        let e = &mut e[start..start + cols - 1];
        let info = lasdq(extra, &mut d[rows.clone()], e, vt, u, unused::<R>());
        if info != 0 {
            return info;
        }
        for (i, order) in order[rows].iter_mut().enumerate() {
            *order = i;
        }
    }
    for level in (0..tree.levels()).rev() {
        let last = tree.level(level).end - 1;
        for i in tree.level(level) {
            let node = tree.nodes()[i];
            let (start, len) = (node.start(), node.len());
            let cols = len + usize::from(i != last);
            let (alpha, beta) = (d[node.center], e[node.center]);
            let done = lasd1(
                node.nl,
                &mut d[start..start + len],
                alpha,
                beta,
                u.sub(start, start, len, len),
                vt.sub(start, start, cols, cols),
                &mut order[start..start + len],
                work,
            );
            if !done {
                return 1;
            }
        }
    }
    0
}

/// Scale a merged problem to norm 1 before [`deflate`]: `d`, `alpha` and `beta`.
pub(super) fn scale_node<R: RealScalar>(nl: usize, d: &mut [R], alpha: &mut R, beta: &mut R) -> R {
    d[nl] = R::ZERO;
    let mut norm = RealScalar::max(alpha.abs(), beta.abs());
    for d in d.iter() {
        if d.abs() > norm {
            norm = d.abs();
        }
    }
    rescale(norm, R::ONE, d);
    *alpha /= norm;
    *beta /= norm;
    norm
}

/// What remains of a merged problem after deflation.
///
/// Except in the first element, which belongs to the row between the two problems, `z`
/// and `sigma` first have the elements that take part in the secular equation in
/// increasing order of `sigma`. All others follow and are final.
pub(super) struct Deflated<R> {
    /// The size of the secular equation.
    pub k: usize,
    pub sigma: Vec<R>,
    /// Has `k` elements.
    pub z: Vec<R>,
    /// The row or column of each value.
    pub source: Vec<usize>,
    /// The rotation of the row between the problems with the additional column.
    pub c: R,
    pub s: R,
}

/// Merge two solved problems and remove the values that need no further treatment: those
/// with a negligible element in `z`, and one of two values that are nearly equal.
///
/// `d` has the values of the first problem in `0..nl` and those of the second from
/// `nl + 1` on, and `order` where to find them in increasing order, relative to the
/// start of the problem. `z` is the row between the problems in terms of the singular
/// vectors, with one element more if there is an additional column. `rotate` is
/// called with `(i, j, c, s)` to combine the vectors of the values `i` and `j`.
///
/// Values are negligible below 64 units. The `lasd2` in NumPy's sources has 8 units, but
/// that in compiled NumPy does not; with 8 units large clusters sometimes fail to
/// converge.
pub(super) fn deflate<R: RealScalar>(
    nl: usize,
    d: &[R],
    mut z: Vec<R>,
    order: &[usize],
    scale: R,
    mut rotate: impl FnMut(usize, usize, R, R),
) -> Deflated<R> {
    let n = d.len();
    // Merge the two sorted lists. Values that were found to be equal before may be in the
    // wrong order by a few units, but the secular equation needs its poles in order.
    let mut separate: Vec<usize> = order[..nl].to_vec();
    separate.extend(order[nl + 1..].iter().map(|&i| i + nl + 1));
    let (first, second) = separate.split_at_mut(nl);
    for list in [first, second] {
        list.sort_by(|&i, &j| d[i].to_f64().total_cmp(&d[j].to_f64()));
    }
    let values: Vec<R> = separate.iter().map(|&i| d[i]).collect();
    let mut merged = vec![0; n - 1];
    lamrg(nl, &values, true, true, &mut merged);
    merged.iter_mut().for_each(|i| *i = separate[*i]);

    let largest = merged.last().map_or(R::ZERO, |&i| d[i].abs());
    let tol = eps::<R>() * real(64.0) * RealScalar::max(largest, scale);
    let mut source = Vec::with_capacity(n);
    source.push(nl);
    let mut removed = Vec::new();
    // The last value that was not removed. It may still be if the next is equal.
    let mut open: Option<usize> = None;
    for &j in &merged {
        if z[j].abs() <= tol {
            removed.push(j);
            continue;
        }
        if let Some(i) = open {
            if (d[j] - d[i]).abs() <= tol {
                let (s, c) = (z[i], z[j]);
                let tau = lapy2(c, s);
                (z[i], z[j]) = (R::ZERO, tau);
                rotate(i, j, c / tau, -s / tau);
                removed.push(i);
            } else {
                source.push(i);
            }
        }
        open = Some(j);
    }
    source.extend(open);
    let k = source.len();
    source.extend(removed.iter().rev());

    let mut sigma: Vec<R> = source.iter().map(|&i| d[i]).collect();
    sigma[0] = R::ZERO;
    let half = tol / real(2.0);
    if sigma[1].abs() <= half {
        sigma[1] = half;
    }
    let z1 = z[nl];
    let (mut c, mut s) = (R::ONE, R::ZERO);
    let mut first = z1;
    if z.len() > n {
        first = lapy2(z1, z[n]);
        if first <= tol {
            first = tol;
        } else {
            c = z1 / first;
            s = z[n] / first;
        }
    } else if z1.abs() <= tol {
        first = tol;
    }
    let mut kept: Vec<R> = source[..k].iter().map(|&i| z[i]).collect();
    kept[0] = first;
    Deflated { k, sigma, z: kept, source, c, s }
}

/// Replace `z` by the vector whose secular equation has exactly the roots that were
/// found, which makes the singular vectors orthogonal. `product` has the products of
/// distances; signs stay.
pub(super) fn refine_z<R: RealScalar>(z: &mut [R], product: &[R]) {
    for (z, p) in z.iter_mut().zip(product) {
        *z = p.abs().sqrt().copysign(*z);
    }
}

/// Merge two solved problems. `nl` is the size of the first, `d` has the values of both
/// with a gap between them, and `alpha` and `beta` are the elements of the row in the gap.
/// `order` tells how to sort `d`, before and after.
///
/// `false` if the secular equation could not be solved.
unsafe fn lasd1<R: RealScalar>(
    nl: usize,
    d: &mut [R],
    mut alpha: R,
    mut beta: R,
    u: Mat<R>,
    vt: Mat<R>,
    order: &mut [usize],
    work: &mut Work<R>,
) -> bool {
    let (n, m) = (d.len(), vt.rows());
    let norm = scale_node(nl, d, &mut alpha, &mut beta);
    let mut z = vec![R::ZERO; m];
    for (i, z) in z.iter_mut().enumerate() {
        *z = if i <= nl { alpha * vt.at(i, nl) } else { beta * vt.at(i, nl + 1) };
    }

    // Vectors of the first problem have zeros in the rows of the second and vice versa,
    // unless they were combined.
    let mut kind: Vec<Shape> =
        (0..n).map(|i| if i < nl { Shape::Upper } else { Shape::Lower }).collect();
    let scale = RealScalar::max(alpha.abs(), beta.abs());
    let deflated = deflate(nl, d, z, order, scale, |i, j, c, s| {
        u.col(i).rot(u.col(j), c, s);
        vt.row(i).rot(vt.row(j), c, s);
        if kind[i] != kind[j] {
            kind[j] = Shape::Dense;
        }
    });
    let Deflated { k, sigma, mut z, source, c, s } = deflated;

    // Group the vectors that take part by their shape.
    let mut group: Vec<usize> = (1..k).collect();
    group.sort_by_key(|&i| kind[source[i]]);
    let count = |shape| group.iter().filter(|&&i| kind[source[i]] == shape).count();
    let (upper, lower) = (count(Shape::Upper), count(Shape::Lower));

    // Copies of the vectors in this order, and those that are final at the end.
    let u2 = Mat::col_major(space(&mut work.u2, n * n), n, n, n);
    let vt2 = Mat::col_major(space(&mut work.vt2, n * m), n, m, n);
    let from: Vec<usize> =
        group.iter().map(|&i| source[i]).chain(source[k..].iter().copied()).collect();
    u2.col(0).fill(R::ZERO);
    u2.set(nl, 0, R::ONE);
    for (j, &i) in from.iter().enumerate() {
        u2.col(j + 1).copy_from(u.col(i));
    }
    for j in 0..m {
        let (old, new) = (vt.col(j), vt2.col(j).from(1));
        for (i, &from) in from.iter().enumerate() {
            new.set(i, old.at(from));
        }
    }
    if m > n {
        // Rotate the null vectors of both problems.
        let (middle, last) = (vt.row(nl), vt.row(n));
        for j in 0..=nl {
            let x = middle.at(j);
            last.set(j, -s * x);
            vt2.set(0, j, c * x);
        }
        for j in nl + 1..m {
            let x = last.at(j);
            vt2.set(0, j, s * x);
            last.set(j, c * x);
        }
    } else {
        vt2.row(0).copy_from(vt.row(nl));
    }
    d[k..].copy_from_slice(&sigma[k..]);
    u.sub(0, k, n, n - k).copy_from(u2.sub(0, k, n, n - k));
    vt.sub(k, 0, n - k, m).copy_from(vt2.sub(k, 0, n - k, m));

    let basis = Basis { nl, upper, lower, u: u2, vt: vt2 };
    if !lasd3(&mut d[..k], &sigma[..k], &mut z, &group, basis, u, vt, work) {
        return false;
    }
    rescale(R::ONE, norm, d);
    lamrg(k, d, true, false, order);
    true
}

/// Which elements of a singular vector are not zero.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Shape {
    Upper,
    Lower,
    Dense,
}

/// The vectors of the two problems. After the first, there are `upper` ones that are zero
/// from row `nl` on, `lower` ones that are zero up to it and then the others.
struct Basis<R: BlasScalar> {
    nl: usize,
    upper: usize,
    lower: usize,
    u: Mat<R>,
    vt: Mat<R>,
}

/// Solve the secular equation for the values `d`, and compute the first singular vectors in
/// `u` and `vt` from those of the two problems. `group` tells which element of `sigma`
/// belongs to each vector of `basis` after the first.
unsafe fn lasd3<R: RealScalar>(
    d: &mut [R],
    sigma: &[R],
    z: &mut [R],
    group: &[usize],
    basis: Basis<R>,
    u: Mat<R>,
    vt: Mat<R>,
    work: &mut Work<R>,
) -> bool {
    let k = d.len();
    let (n, m) = (u.rows(), vt.rows());
    let Basis { nl, upper, lower, u: u2, vt: vt2 } = basis;
    if k == 1 {
        d[0] = z[0].abs();
        vt.row(0).copy_from(vt2.row(0));
        u.col(0).copy_from(u2.col(0));
        let positive = z[0] > R::ZERO;
        if !positive {
            u.col(0).scal(-R::ONE);
        }
        return true;
    }
    let norm = Mat::from_slice(z, k, 1, k).col(0).nrm2();
    rescale(norm, R::ONE, z);
    let rho = norm * norm;
    // Column i has the differences and the sums of all poles and value i.
    space(&mut work.p, 2 * k * k);
    let (minus, plus) = work.p[..2 * k * k].split_at_mut(k * k);
    for (i, (minus, plus)) in minus.chunks_exact_mut(k).zip(plus.chunks_exact_mut(k)).enumerate() {
        let Some(value) = lasd4(i, sigma, z, minus, rho, plus) else {
            return false;
        };
        d[i] = value;
    }
    let mut product: Vec<R> =
        (0..k).map(|i| minus[i + k * (k - 1)] * plus[i + k * (k - 1)]).collect();
    for (j, (minus, plus)) in
        minus.chunks_exact(k).zip(plus.chunks_exact(k)).enumerate().take(k - 1)
    {
        for (i, p) in product.iter_mut().enumerate() {
            let other = if i > j { sigma[j] } else { sigma[j + 1] };
            *p *= minus[i] * plus[i] / (sigma[i] - other) / (sigma[i] + other);
        }
    }
    refine_z(z, &product);

    // Vectors of the merged problem: left ones in `minus`, right ones in `plus`.
    for (minus, plus) in minus.chunks_exact_mut(k).zip(plus.chunks_exact_mut(k)) {
        for i in 0..k {
            plus[i] = z[i] / minus[i] / plus[i];
            minus[i] = sigma[i] * plus[i];
        }
        minus[0] = -R::ONE;
    }
    let q = Mat::col_major(space(&mut work.q, k * k), k, k, k);
    let normalise = |x: &mut [R], k: usize| {
        for (i, x) in x.chunks_exact_mut(k).enumerate() {
            let norm = Mat::from_slice(x, k, 1, k).col(0).nrm2();
            let q = q.col(i);
            q.set(0, x[0] / norm);
            for (j, &from) in group.iter().enumerate() {
                q.set(j + 1, x[from] / norm);
            }
        }
    };
    let (zero, one) = (R::ZERO, R::ONE);
    let dense = k - 1 - upper - lower;
    let first = 1 + upper + lower;

    normalise(minus, k);
    let top = u.sub(0, 0, nl, k);
    top.gemm(one, u2.sub(0, 1, nl, upper), q.sub(1, 0, upper, k), zero);
    top.gemm(one, u2.sub(0, first, nl, dense), q.sub(first, 0, dense, k), one);
    u.sub(nl, 0, 1, k).copy_from(q.sub(0, 0, 1, k));
    let (rows, count) = (n - nl - 1, lower + dense);
    u.sub(nl + 1, 0, rows, k).gemm(
        one,
        u2.sub(nl + 1, 1 + upper, rows, count),
        q.sub(1 + upper, 0, count, k),
        zero,
    );

    normalise(plus, k);
    let left = vt.sub(0, 0, k, nl + 1);
    left.gemm(one, q.sub(0, 0, 1 + upper, k).t(), vt2.sub(0, 0, 1 + upper, nl + 1), zero);
    left.gemm(one, q.sub(first, 0, dense, k).t(), vt2.sub(first, 0, dense, nl + 1), one);
    // Move the first vector next to the others that are needed.
    let (cols, count) = (m - nl - 1, 1 + lower + dense);
    if upper > 0 {
        q.row(upper).copy_from(q.row(0));
        vt2.sub(upper, nl + 1, 1, cols).copy_from(vt2.sub(0, nl + 1, 1, cols));
    }
    vt.sub(0, nl + 1, k, cols).gemm(
        one,
        q.sub(upper, 0, count, k).t(),
        vt2.sub(upper, nl + 1, count, cols),
        zero,
    );
    true
}
