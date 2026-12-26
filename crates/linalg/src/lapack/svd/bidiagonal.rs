//! Reduction to bidiagonal form and its orthogonal factors
//! (`f2c_{s,d,c,z}_lapack.c`: `?gebd2`, `?labrd`, `?gebrd`, `?orgbr`/`?ungbr`,
//! `?ormbr`/`?unmbr`).
//!
//! `A = Q * B * P^H`, where `B` is real and upper bidiagonal if `A` has at least as
//! many rows as columns, and lower bidiagonal otherwise.

use rustynumpy_math::blas::{self, BlasScalar, Mat, Op, Side, Trans, Vector};

use crate::lapack::householder::{larf, larfg, orglq, orgqr, ormlq, ormqr};
use crate::lapack::util::block;

/// Which of the two orthogonal factors of [`gebrd`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Factor {
    /// `Q`, the product of the reflectors in the columns.
    Q,
    /// `P`, the product of the reflectors in the rows.
    P,
}

/// Reduce `a` to bidiagonal form. `d` gets the diagonal and `e` the elements next to
/// it. The reflectors of `Q` stay in the columns of `a` and those of `P` in its
/// rows, as LAPACK stores them, with their factors in `tauq` and `taup`.
///
/// With `k = min(m, n)`, `d`, `tauq` and `taup` have `k` elements and `e` at least
/// `k - 1`.
pub unsafe fn gebrd<T: BlasScalar>(
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
) {
    reduce(a, d, e, tauq, taup, true)
}

/// [`gebrd`] without blocks.
pub unsafe fn gebd2<T: BlasScalar>(
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
) {
    reduce(a, d, e, tauq, taup, false)
}

unsafe fn reduce<T: BlasScalar>(
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
    blocked: bool,
) {
    let k = a.rows().min(a.cols());
    assert!(
        d.len() == k && e.len() + 1 >= k && tauq.len() == k && taup.len() == k,
        "gebrd: lengths do not fit the matrix"
    );
    if a.rows() >= a.cols() {
        return reduce_tall(a, d, e, tauq, taup, blocked);
    }
    // A^T = conj(P) * B^T * Q^T. The reflectors of the tall matrix are the conjugates of
    // those wanted, which is just how the rows and columns store them; only the
    // factors have to be conjugated. Every operation is the same as in LAPACK's
    // separate code for this case.
    reduce_tall(a.t(), d, e, taup, tauq, blocked);
    for tau in tauq.iter_mut().chain(taup) {
        *tau = tau.conj();
    }
}

unsafe fn reduce_tall<T: BlasScalar>(
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
    blocked: bool,
) {
    let (m, n) = (a.rows(), a.cols());
    let nb = block::BRD;
    let mut i = 0;
    if blocked && n > block::BRD_CROSSOVER {
        let (mut x, mut y) = (vec![T::ZERO; m * nb], vec![T::ZERO; n * nb]);
        while i + block::BRD_CROSSOVER < n {
            let (rows, cols) = (m - i, n - i);
            let x = Mat::from_slice(&mut x, rows, nb, m);
            let y = Mat::from_slice(&mut y, cols, nb, n);
            let part = a.from(i, i);
            labrd(part, &mut d[i..], &mut e[i..], &mut tauq[i..], &mut taup[i..], x, y);
            let rest = part.from(nb, nb);
            let columns = part.sub(nb, 0, rows - nb, nb);
            rest.gemm(-T::ONE, columns, y.from(nb, 0).h(), T::ONE);
            rest.gemm(-T::ONE, x.from(nb, 0), part.sub(0, nb, nb, cols - nb), T::ONE);
            for j in i..i + nb {
                a.set(j, j, T::from_real(d[j]));
                a.set(j, j + 1, T::from_real(e[j]));
            }
            i += nb;
        }
    }
    let mut work = Vec::new();
    for i in i..n {
        let v = a.col(i).from(i);
        let (beta, tau) = larfg(v.at(0), v.from(1));
        (d[i], tauq[i]) = (beta.real(), tau);
        if i + 1 == n {
            v.set(0, beta);
            taup[i] = T::ZERO;
            break;
        }
        v.set(0, T::ONE);
        larf(Side::Left, v, tau.conj(), a.from(i, i + 1), &mut work);
        v.set(0, beta);

        let v = a.row(i).from(i + 1);
        v.conjugate();
        let (beta, tau) = larfg(v.at(0), v.from(1));
        (e[i], taup[i]) = (beta.real(), tau);
        v.set(0, T::ONE);
        larf(Side::Right, v, tau, a.from(i + 1, i + 1), &mut work);
        v.conjugate();
        v.set(0, beta);
    }
}

/// `y = alpha * a * op(x) + beta * y`, where `op` conjugates if the flag is set.
unsafe fn gemv<T: BlasScalar>(
    alpha: T,
    a: impl Into<Op<T>>,
    (x, conj): (Vector<T>, bool),
    beta: T,
    y: Vector<T>,
) {
    let (a, conj_a) = a.into().parts();
    let (m, n) = (a.rows(), a.cols());
    debug_assert!(x.len() == n && y.len() == m);
    let (x, incx, y, incy) = (x.ptr(), x.inc(), y.ptr(), y.inc());
    blas::gemv_conj(conj_a, m, n, alpha, a.ptr(), a.rs(), a.cs(), conj, x, incx, beta, y, incy)
}

/// Reduce the first columns and rows of a tall `a`, as many as `x` and `y` have
/// columns, and compute `x` and `y` such that the rest has to be updated with
/// `- V * y^H - x * U^H`, where `V` and `U^H` are the reflectors left in `a`. The
/// diagonals in `a` are not restored.
unsafe fn labrd<T: BlasScalar>(
    a: Mat<T>,
    d: &mut [T::Real],
    e: &mut [T::Real],
    tauq: &mut [T],
    taup: &mut [T],
    x: Mat<T>,
    y: Mat<T>,
) {
    let (m, n) = (a.rows(), a.cols());
    let (one, minus, zero) = (T::ONE, -T::ONE, T::ZERO);
    debug_assert!(m >= n && n > x.cols());
    for i in 0..x.cols() {
        // Parts of `a`, `x` and `y`: "left" is known already, "above" is above row i.
        let (rows, below) = (m - i, m - i - 1);
        let right = n - i - 1;
        let a_left = a.sub(i, 0, rows, i);
        let x_left = x.sub(i, 0, rows, i);
        let above = a.sub(0, i + 1, i, right);

        // Bring column i up to date and reduce it.
        let v = a.col(i).from(i);
        gemv(minus, a_left, (y.row(i).sub(0, i), true), one, v);
        gemv(minus, x_left, (a.col(i).sub(0, i), false), one, v);
        let (beta, tau) = larfg(v.at(0), v.from(1));
        (d[i], tauq[i]) = (beta.real(), tau);
        v.set(0, one);

        let yi = y.col(i).from(i + 1);
        let t = y.col(i).sub(0, i);
        gemv(one, a.from(i, i + 1).h(), (v, false), zero, yi);
        gemv(one, a_left.h(), (v, false), zero, t);
        gemv(minus, y.sub(i + 1, 0, right, i), (t, false), one, yi);
        gemv(one, x_left.h(), (v, false), zero, t);
        gemv(minus, above.h(), (t, false), one, yi);
        yi.scal(tau);

        // The same for row i.
        let u = a.row(i).from(i + 1);
        let y_left = y.sub(i + 1, 0, right, i + 1);
        u.conjugate();
        gemv(minus, y_left, (a.row(i).sub(0, i + 1), true), one, u);
        gemv(minus, above.h(), (x.row(i).sub(0, i), true), one, u);
        let (beta, tau) = larfg(u.at(0), u.from(1));
        (e[i], taup[i]) = (beta.real(), tau);
        u.set(0, one);

        let xi = x.col(i).from(i + 1);
        let t = x.col(i).sub(0, i + 1);
        gemv(one, a.from(i + 1, i + 1), (u, false), zero, xi);
        gemv(one, y_left.h(), (u, false), zero, t);
        gemv(minus, a.sub(i + 1, 0, below, i + 1), (t, false), one, xi);
        let t = t.sub(0, i);
        gemv(one, above, (u, false), zero, t);
        gemv(minus, x.sub(i + 1, 0, below, i), (t, false), one, xi);
        xi.scal(tau);
        u.conjugate();
    }
}

/// Overwrite the reflectors that [`gebrd`] left in `a` with the factor itself: with
/// the first columns of `Q`, or with the first rows of `P^H`.
///
/// `k` is the other dimension of the reduced matrix: its number of columns for `Q`,
/// its number of rows for `P`. `a` starts with the reduced matrix and may be larger
/// to get the whole factor. `tau` is that from [`gebrd`].
pub unsafe fn orgbr<T: BlasScalar>(factor: Factor, k: usize, a: Mat<T>, tau: &[T]) {
    // Seen from the other side, the rows of `P^H` are columns.
    let b = if factor == Factor::Q { a } else { a.t() };
    let generate = if factor == Factor::Q { orgqr::<T> } else { orglq };
    let (m, n) = (b.rows(), b.cols());
    if m == 0 || n == 0 {
        return;
    }
    let whole = if factor == Factor::Q { m >= k } else { m > k };
    if whole {
        assert!(m >= n && n >= k, "orgbr: wrong dimensions");
        return generate(a, &tau[..k]);
    }
    assert!(m == n, "orgbr: matrix is not square");
    // The first reflector starts one element further down. Move all by one column.
    for j in (1..m).rev() {
        b.set(0, j, T::ZERO);
        for i in j + 1..m {
            b.set(i, j, b.at(i, j - 1));
        }
    }
    b.set(0, 0, T::ONE);
    b.col(0).from(1).fill(T::ZERO);
    if m > 1 {
        generate(a.from(1, 1), &tau[..m - 1]);
    }
}

/// Multiply `c` by a factor of the matrix `a` that [`gebrd`] has reduced: `Q * c`,
/// `Q^H * c`, `c * Q`, .., or the same with `P`.
///
/// `a` is the whole reduced matrix and `tau` belongs to the factor.
pub unsafe fn ormbr<T: BlasScalar>(
    factor: Factor,
    side: Side,
    trans: Trans,
    a: Mat<T>,
    tau: &[T],
    c: Mat<T>,
) {
    if c.is_empty() {
        return;
    }
    let nq = if side == Side::Left { c.rows() } else { c.cols() };
    // Without the part of `c` that no reflector touches.
    let shifted = if side == Side::Left { c.from(1, 0) } else { c.from(0, 1) };
    match factor {
        Factor::Q => {
            assert_eq!(nq, a.rows(), "ormbr: wrong dimensions");
            let k = a.cols();
            if nq >= k {
                ormqr(side, trans, a, &tau[..k], c)
            } else if nq > 1 {
                ormqr(side, trans, a.sub(1, 0, nq - 1, nq - 1), &tau[..nq - 1], shifted)
            }
        }
        Factor::P => {
            assert_eq!(nq, a.cols(), "ormbr: wrong dimensions");
            let k = a.rows();
            // The Q of an LQ factorisation is P^H.
            let turned = match trans {
                Trans::No => Trans::ConjTrans,
                Trans::ConjTrans => Trans::No,
                Trans::Trans if !T::IS_COMPLEX => Trans::No,
                _ => panic!("ormbr: neither the factor nor its inverse"),
            };
            if nq > k {
                ormlq(side, turned, a, &tau[..k], c)
            } else if nq > 1 {
                ormlq(side, turned, a.sub(0, 1, nq - 1, nq - 1), &tau[..nq - 1], shifted)
            }
        }
    }
}
