//! Eigenvectors of a Schur form (`f2c_{s,d,c,z}_lapack.c`: `?trevc`).

use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar};

use super::EigScalar;

/// Which eigenvectors [`trevc`] computes, and in which basis.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Select<'a> {
    /// All eigenvectors of `t` (`'A'`).
    All,
    /// All of them, multiplied by the matrices given (`'B'`): with those of the Schur
    /// factorisation `a = Q * t * Q^H`, the results are eigenvectors of `a`.
    BackTransform,
    /// Those for which the element is true (`'S'`), next to each other. One of the
    /// two elements of a conjugate pair is enough to select both.
    Some(&'a [bool]),
}

/// Columns that are transformed together.
const NB: usize = 64;

/// Compute right eigenvectors `x` of the Schur form `t`, `t * x = lambda * x`, in the columns of
/// `right`, and left ones, `y^H * t = lambda * y^H`, in those of `left`.
///
/// They are in the order of the eigenvalues in `t`. Two real columns for a conjugate pair are the
/// real and the imaginary part of the vector that belongs to the eigenvalue with the
/// positive imaginary part. The largest component of each vector has `|re| + |im| = 1`.
/// Returns the number of columns used. `t` is changed during the computation, but restored.
///
/// The transformation multiplies blocks of vectors, as LAPACK's newer `?trevc3` does.
pub unsafe fn trevc<T: EigScalar>(
    select: Select,
    t: Mat<T>,
    left: Option<Mat<T>>,
    right: Option<Mat<T>>,
) -> usize {
    let n = t.order();
    let back = select == Select::BackTransform;
    // The diagonal blocks of the vectors wanted: first row and order.
    let mut blocks = Vec::with_capacity(n);
    let mut j = 0;
    while j < n {
        let order = T::block_order(t, j);
        let wanted = match select {
            Select::Some(s) => {
                assert_eq!(s.len(), n, "trevc: length of the selection");
                s[j..j + order].contains(&true)
            }
            _ => true,
        };
        if wanted {
            blocks.push((j, order));
        }
        j += order;
    }
    let count = blocks.iter().map(|b| b.1).sum();
    for v in [left, right].into_iter().flatten() {
        assert!(v.rows() == n && v.cols() >= count, "trevc: no room for the vectors");
        assert!(!back || v.cols() == n, "trevc: columns of the matrix to multiply");
    }
    if blocks.is_empty() {
        return 0;
    }
    // Norms of the columns above the diagonal, which tell about overflow.
    let mut norms: Vec<T::Real> = (0..n).map(|j| t.col(j).sub(0, j).asum()).collect();
    // Runs of blocks with the number of the first column of their results.
    let mut runs: Vec<(usize, usize, &[(usize, usize)])> = Vec::new();
    let (mut start, mut column, mut width) = (0, 0, 0);
    for i in 0..blocks.len() {
        width += blocks[i].1;
        if width >= NB || i + 1 == blocks.len() {
            runs.push((column, width, &blocks[start..=i]));
            (start, column, width) = (i + 1, column + width, 0);
        }
    }
    let mut buffer = vec![T::ZERO; n * (NB + 1) * (1 + usize::from(back))];
    let (x, product) = buffer.split_at_mut(n * (NB + 1));
    let mut compute = |v: Mat<T>, is_left: bool, &(column, width, run): &(usize, usize, &[_])| {
        let mut x = Mat::from_slice(x, n, width, n);
        x.fill(T::ZERO, T::ZERO);
        let mut p = 0;
        for &(j, order) in run {
            let x = x.sub(0, p, n, order);
            if is_left {
                T::solve_left(t, j, &mut norms, x);
            } else {
                T::solve_right(t, j, &mut norms, x);
            }
            p += order;
        }
        if back {
            // The vectors are zero after or before the rows of their blocks, so that
            // the columns of `v` needed here have not been overwritten.
            let c = Mat::from_slice(product, n, width, n);
            let used = if is_left { column..n } else { 0..column + width };
            let v = v.sub(0, used.start, n, used.len());
            c.gemm(T::ONE, v, x.sub(used.start, 0, used.len(), width), T::ZERO);
            x = c;
        }
        let mut p = 0;
        for &(_, order) in run {
            let x = x.sub(0, p, n, order);
            let size = |i| (0..order).fold(T::Real::ZERO, |s, j| s + x.at(i, j).abs1());
            let largest = (0..n).fold(T::Real::ZERO, |m, i| RealScalar::max(m, size(i)));
            for j in 0..order {
                x.col(j).scal_real(T::Real::ONE / largest);
            }
            p += order;
        }
        v.sub(0, column, n, width).copy_from(x);
    };
    if let Some(v) = right {
        runs.iter().rev().for_each(|run| compute(v, false, run));
    }
    if let Some(v) = left {
        runs.iter().for_each(|run| compute(v, true, run));
    }
    count
}
