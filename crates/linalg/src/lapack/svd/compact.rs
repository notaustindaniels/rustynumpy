//! Singular vectors of bidiagonal matrices in compact form: as the numbers from which
//! they are computed by divide and conquer
//! (`f2c_{s,d,c,z}_lapack.c`: `?lasda`, `?lasd6`, `?lasd7`, `?lasd8`, `?lals0`, `?lalsa`).
//!
//! Applying the vectors to a few right-hand sides is cheaper this way.

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar};

use super::bdsqr::{lasdq, unused};
use super::complex::{larcm, weighted};
use super::divide::{Deflated, Node, Tree, deflate, refine_z, rescale, scale_node};
use super::secular::lasd4;
use crate::lapack::util::{block, lamrg, laset, space};

/// The singular vectors of a bidiagonal matrix, see [`Compact::new`].
pub struct Compact<R: BlasScalar> {
    n: usize,
    tree: Tree,
    leaves: Vec<Leaf<R>>,
    /// In the order of the nodes of the tree.
    merges: Vec<Option<Merge<R>>>,
}

/// The vectors of a small problem.
struct Leaf<R> {
    start: usize,
    /// The order of `u` and `vt`.
    rows: usize,
    cols: usize,
    u: Vec<R>,
    vt: Vec<R>,
}

/// How the vectors of two problems were combined.
struct Merge<R> {
    node: Node,
    /// Whether the problem has one column more than rows.
    extra: bool,
    /// Rotations of pairs of vectors, then where the vectors come from.
    rotations: Vec<(usize, usize, R, R)>,
    source: Vec<usize>,
    /// Rotation of the row between the problems with the additional column.
    c: R,
    s: R,
    equation: Equation<R>,
}

/// The secular equation with its solution.
struct Equation<R> {
    /// The vector, whose length is that of the equation.
    z: Vec<R>,
    /// The poles and the solutions.
    sigma: Vec<R>,
    values: Vec<R>,
    /// `sigma[j] - values[j]` and `values[j] - sigma[j + 1]`, both with the opposite
    /// sign and more accurate.
    left: Vec<R>,
    right: Vec<R>,
    /// The norms of the right vectors before they were scaled.
    norms: Vec<R>,
}

impl<R: RealScalar> Compact<R> {
    /// Singular values and vectors of the upper bidiagonal matrix with the diagonal
    /// `d` and `e` next to it, which has more than
    /// [`SMALL_PROBLEM`](crate::lapack::util::block::SMALL_PROBLEM) rows and no negligible
    /// elements.
    ///
    /// The values are left in `d` in no particular order. The error is a positive
    /// number if there is no convergence.
    pub fn new(d: &mut [R], e: &mut [R]) -> Result<Self, usize> {
        let n = d.len();
        assert!(n > block::SMALL_PROBLEM, "lasda: the matrix is too small");
        assert!(e.len() + 1 >= n, "lasda: too few elements next to the diagonal");
        let tree = Tree::new(n);
        let mut order = vec![0; n];
        // The first and the last column of `vt` of all solved problems.
        let (mut first, mut last) = (vec![R::ZERO; n], vec![R::ZERO; n]);
        let mut leaves = Vec::new();
        for (part, extra) in tree.leaves() {
            let (start, rows) = (part.start, part.len());
            let cols = rows + usize::from(extra);
            let (mut u, mut vt) = (vec![R::ZERO; rows * rows], vec![R::ZERO; cols * cols]);
            // SAFETY: the views are those of vectors of that size.
            let info = unsafe {
                let u = Mat::from_slice(&mut u, rows, rows, rows);
                let vt = Mat::from_slice(&mut vt, cols, cols, cols);
                laset(None, R::ZERO, R::ONE, u);
                laset(None, R::ZERO, R::ONE, vt);
                let e = &mut e[start..start + cols - 1];
                lasdq(extra, &mut d[part.clone()], e, vt, u, unused::<R>())
            };
            if info != 0 {
                return Err(info);
            }
            first[start..start + cols].copy_from_slice(&vt[..cols]);
            last[start..start + cols].copy_from_slice(&vt[cols * (cols - 1)..]);
            for (i, order) in order[part].iter_mut().enumerate() {
                *order = i;
            }
            leaves.push(Leaf { start, rows, cols, u, vt });
        }
        let mut merges: Vec<_> = tree.nodes().iter().map(|_| None).collect();
        for level in (0..tree.levels()).rev() {
            let end = tree.level(level).end - 1;
            for i in tree.level(level) {
                let node = tree.nodes()[i];
                let (start, len) = (node.start(), node.len());
                let extra = i != end;
                let cols = len + usize::from(extra);
                let merge = lasd6(
                    node,
                    extra,
                    &mut d[start..start + len],
                    e[node.center],
                    &mut first[start..start + cols],
                    &mut last[start..start + cols],
                    &mut order[start..start + len],
                );
                let Some(merge) = merge else { return Err(1) };
                merges[i] = Some(merge);
            }
        }
        Ok(Compact { n, tree, leaves, merges })
    }

    /// `b = u^T * b`, where the columns of `u` are the left singular vectors.
    pub unsafe fn left<T: BlasScalar<Real = R>>(&self, b: Mat<T>) {
        assert_eq!(b.rows(), self.n, "lalsa: matrix does not fit");
        let mut work = Vec::new();
        for leaf in &self.leaves {
            leaf.multiply(&leaf.u, leaf.rows, b, &mut work);
        }
        for merge in self.merges.iter().rev().flatten() {
            merge.left(b.sub(merge.node.start(), 0, merge.node.len(), b.cols()), &mut work);
        }
    }

    /// `b = vt^T * b`, where the rows of `vt` are the right singular vectors.
    pub unsafe fn right<T: BlasScalar<Real = R>>(&self, b: Mat<T>) {
        assert_eq!(b.rows(), self.n, "lalsa: matrix does not fit");
        let mut work = Vec::new();
        for level in 0..self.tree.levels() {
            for merge in self.merges[self.tree.level(level)].iter().rev().flatten() {
                let rows = merge.node.len() + usize::from(merge.extra);
                merge.right(b.sub(merge.node.start(), 0, rows, b.cols()), &mut work);
            }
        }
        for leaf in &self.leaves {
            leaf.multiply(&leaf.vt, leaf.cols, b, &mut work);
        }
    }
}

impl<R: RealScalar> Leaf<R> {
    /// Multiply the rows of `b` that belong to this problem by the transposed of `a`.
    unsafe fn multiply<T: BlasScalar<Real = R>>(
        &self,
        a: &[R],
        order: usize,
        b: Mat<T>,
        work: &mut Vec<T>,
    ) {
        let b = b.sub(self.start, 0, order, b.cols());
        let a = Mat::new(a.as_ptr().cast_mut(), order, order, 1, order as isize);
        let product = Mat::col_major(space(work, order * b.cols()), order, b.cols(), order);
        larcm(a.t(), b, product);
        b.copy_from(product);
    }
}

/// Merge two solved problems (`lasd6` and `lasd7`), like
/// [`lasd1`](super::divide) but with only the first and the last elements of the right
/// vectors.
fn lasd6<R: RealScalar>(
    node: Node,
    extra: bool,
    d: &mut [R],
    mut beta: R,
    first: &mut [R],
    last: &mut [R],
    order: &mut [usize],
) -> Option<Merge<R>> {
    let nl = node.nl;
    let (n, m) = (d.len(), first.len());
    let mut alpha = d[nl];
    let norm = scale_node(nl, d, &mut alpha, &mut beta);
    let z: Vec<R> =
        (0..m).map(|i| if i <= nl { alpha * last[i] } else { beta * first[i] }).collect();
    // The rows of the first problem end before the last column, those of the second start
    // after the first.
    last[..=nl].fill(R::ZERO);
    first[nl + 1..].fill(R::ZERO);

    let mut rotations = Vec::new();
    let scale = RealScalar::max(alpha.abs(), beta.abs());
    let deflated = deflate(nl, d, z, order, scale, |i, j, c, s| {
        rotations.push((i, j, c, s));
        for v in [&mut *first, &mut *last] {
            (v[i], v[j]) = (c * v[i] + s * v[j], c * v[j] - s * v[i]);
        }
    });
    let Deflated { k, sigma, z, source, c, s } = deflated;
    for v in [&mut *first, &mut *last] {
        let mut moved: Vec<R> = source.iter().map(|&i| v[i]).collect();
        if m > n {
            let (x, y) = (v[n], moved[0]);
            v[n] = c * x - s * y;
            moved[0] = c * y + s * x;
        }
        v[..n].copy_from_slice(&moved);
    }
    d[k..].copy_from_slice(&sigma[k..]);

    let equation = lasd8(sigma[..k].to_vec(), z, &mut first[..k], &mut last[..k])?;
    d[..k].copy_from_slice(&equation.values);
    rescale(R::ONE, norm, d);
    lamrg(k, d, true, false, order);
    Some(Merge { node, extra, rotations, source, c, s: -s, equation })
}

/// Solve the secular equation and update the first and last elements of the right
/// vectors.
fn lasd8<R: RealScalar>(
    sigma: Vec<R>,
    mut z: Vec<R>,
    first: &mut [R],
    last: &mut [R],
) -> Option<Equation<R>> {
    let k = z.len();
    let one = R::ONE;
    if k == 1 {
        let value = z[0].abs();
        let (values, left) = (vec![value], vec![value]);
        return Some(Equation { z, sigma, values, left, right: vec![one], norms: vec![one] });
    }
    // SAFETY: the vectors are those of slices.
    let norm = |x: &mut [R]| unsafe { Mat::from_slice(x, k, 1, k).col(0).nrm2() };
    let length = norm(&mut z);
    rescale(length, one, &mut z);
    let rho = length * length;
    let (mut minus, mut plus) = (vec![R::ZERO; k], vec![R::ZERO; k]);
    let mut product = vec![one; k];
    let (mut values, mut left, mut right) = (vec![], vec![], vec![]);
    for j in 0..k {
        values.push(lasd4(j, &sigma, &z, &mut minus, rho, &mut plus)?);
        left.push(-minus[j]);
        right.push(minus.get(j + 1).map_or(R::ZERO, |x| -*x));
        for (i, p) in product.iter_mut().enumerate() {
            *p = *p * minus[i] * plus[i];
            if i != j {
                *p = *p / (sigma[i] - sigma[j]) / (sigma[i] + sigma[j]);
            }
        }
    }
    refine_z(&mut z, &product);

    let mut norms = Vec::with_capacity(k);
    let mut x = minus;
    let (mut new_first, mut new_last) = (Vec::with_capacity(k), Vec::with_capacity(k));
    for j in 0..k {
        let value = values[j];
        for i in 0..k {
            let distance = match i.cmp(&j) {
                std::cmp::Ordering::Less => (sigma[i] - sigma[j]) - left[j],
                std::cmp::Ordering::Equal => -left[j],
                std::cmp::Ordering::Greater => (sigma[i] - sigma[j + 1]) - right[j],
            };
            x[i] = z[i] / distance / (sigma[i] + value);
        }
        let length = norm(&mut x);
        let dot = |v: &[R]| x.iter().zip(v).fold(R::ZERO, |sum, (&x, &v)| sum + x * v);
        new_first.push(dot(first) / length);
        new_last.push(dot(last) / length);
        norms.push(length);
    }
    first.copy_from_slice(&new_first);
    last.copy_from_slice(&new_last);
    Some(Equation { z, sigma, values, left, right, norms })
}

impl<R: RealScalar> Merge<R> {
    /// Multiply `b` by the transposed left vectors of this step.
    unsafe fn left<T: BlasScalar<Real = R>>(&self, b: Mat<T>, work: &mut Vec<T>) {
        let (n, nrhs) = (b.rows(), b.cols());
        for &(i, j, c, s) in &self.rotations {
            b.row(i).rot(b.row(j), c, s);
        }
        let Equation { z, sigma, values, left, right, .. } = &self.equation;
        let k = z.len();
        let old = Mat::col_major(space(work, n * nrhs), n, nrhs, n);
        for c in 0..nrhs {
            for (i, &from) in self.source.iter().enumerate() {
                old.set(i, c, b.at(from, c));
            }
        }
        b.sub(k, 0, n - k, nrhs).copy_from(old.sub(k, 0, n - k, nrhs));
        if k == 1 {
            b.row(0).copy_from(old.row(0));
            if z[0] < R::ZERO {
                b.row(0).scal(-T::ONE);
            }
            return;
        }
        let mut w = vec![R::ZERO; k];
        for j in 0..k {
            w[0] = -R::ONE;
            for i in 1..k {
                w[i] = if z[i] == R::ZERO || sigma[i] == R::ZERO {
                    R::ZERO
                } else {
                    let distance = match i.cmp(&j) {
                        std::cmp::Ordering::Less => (sigma[i] - sigma[j]) - left[j],
                        std::cmp::Ordering::Equal => -left[j],
                        std::cmp::Ordering::Greater => (sigma[i] - sigma[j + 1]) - right[j],
                    };
                    sigma[i] * z[i] / distance / (sigma[i] + values[j])
                };
            }
            let scale = R::ONE / Mat::from_slice(&mut w, k, 1, k).col(0).nrm2();
            for c in 0..nrhs {
                b.set(j, c, weighted(&mut w, old.sub(0, c, k, 1)).scale(scale));
            }
        }
    }

    /// Multiply `b` by the transposed right vectors of this step.
    unsafe fn right<T: BlasScalar<Real = R>>(&self, b: Mat<T>, work: &mut Vec<T>) {
        let (n, nrhs) = (self.node.len(), b.cols());
        let Equation { z, sigma, values, left, right, norms } = &self.equation;
        let k = z.len();
        let new = Mat::col_major(space(work, n * nrhs), n, nrhs, n);
        new.copy_from(b.sub(0, 0, n, nrhs));
        if k > 1 {
            let mut w = vec![R::ZERO; k];
            for j in 0..k {
                for i in 0..k {
                    w[i] = if z[j] == R::ZERO {
                        R::ZERO
                    } else {
                        let distance = match i.cmp(&j) {
                            std::cmp::Ordering::Less => (sigma[j] - sigma[i + 1]) - right[i],
                            std::cmp::Ordering::Equal => -left[j],
                            std::cmp::Ordering::Greater => (sigma[j] - sigma[i]) - left[i],
                        };
                        z[j] / distance / (sigma[j] + values[i]) / norms[i]
                    };
                }
                for c in 0..nrhs {
                    new.set(j, c, weighted(&mut w, b.sub(0, c, k, 1)));
                }
            }
        }
        if self.extra {
            // The additional row is not part of `new`.
            new.row(0).rot(b.row(n), self.c, self.s);
        }
        for c in 0..nrhs {
            for (i, &to) in self.source.iter().enumerate() {
                b.set(to, c, new.at(i, c));
            }
        }
        for &(i, j, c, s) in self.rotations.iter().rev() {
            b.row(i).rot(b.row(j), c, -s);
        }
    }
}
