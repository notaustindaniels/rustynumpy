//! Nonsymmetric eigenvalue drivers. Convert split real and imaginary
//! outputs, paired real eigenvector columns and one-based active windows.
use super::*;
use crate::lapack::{self, householder::lapy2, hqr};

fn zeros<R: crate::Real>(n: usize) -> Vec<Complex<R>> {
    vec![Complex::new(R::ZERO, R::ZERO); n]
}
fn values<T: Native + Scalar<Real: Native>>(a: &Args, index: usize, w: &[Complex<T::Real>]) {
    if T::COMPLEX {
        a.buf::<Complex<T::Real>>(index)[..w.len()].copy_from_slice(w);
    } else {
        let (mut re, mut im) = (a.buf::<T::Real>(index), a.buf::<T::Real>(index + 1));
        for (j, v) in w.iter().enumerate() {
            re[j] = v.re;
            im[j] = v.im;
        }
    }
}

fn vectors<T: Scalar>(
    w: &[Complex<T::Real>],
    src: Mat<'_, Complex<T::Real>>,
    order: &[usize],
    out: Mat<'_, T>,
) {
    for (j, &k) in order.iter().enumerate() {
        for i in 0..w.len() {
            let z = src.at(i, k);
            let x = if T::COMPLEX {
                T::new(z.re, z.im)
            } else if w[j].im < T::Real::ZERO && j > 0 {
                T::from_real(src.at(i, order[j - 1]).im)
            } else {
                T::from_real(z.re)
            };
            out.set(i, j, x);
        }
    }
}

fn geev<T: Native + Scalar<Real: Native>>(a: &Args) -> Result<(), lapack::Error> {
    let (left, right, n) = (a.flag(0) == b'V', a.flag(1) == b'V', a.n(2));
    let mut matrix = a.buf::<T>(3);
    let mat = matrix.mat(n, n, a.n(4));
    let mut transposed = vec![T::zero(); if left { n * n } else { 0 }];
    if left {
        factor::orient(mat, Mat::packed(&mut transposed, n, n), true, false);
    }
    let mut w = zeros::<T::Real>(n);
    let mut data = zeros::<T::Real>(if left || right { n * n } else { 0 });
    let pos = if T::COMPLEX { 6 } else { 7 };
    let mut order: Vec<_> = (0..n).collect();
    if left || right {
        let v = Mat::packed(&mut data, n, n);
        lapack::geev(mat, &mut w, Some(v))?;
        if right {
            vectors(&w, v, &order, a.buf::<T>(pos + 2).mat(n, n, a.n(pos + 3)));
        }
        if left {
            // GEEV in the Rust library returns right eigenvectors. A left
            // eigenvector for lambda is a right eigenvector of A^H for
            // conj(lambda). Match distinct columns even at repeated roots.
            let mut conjugates = zeros::<T::Real>(n);
            lapack::geev(Mat::packed(&mut transposed, n, n), &mut conjugates, Some(v))?;
            for (j, e) in w.iter().enumerate() {
                let mut best = j;
                let mut distance = T::Real::INFINITY;
                for (k, &index) in order.iter().enumerate().skip(j) {
                    let other = conjugates[index];
                    let d = lapy2(e.re - other.re, e.im + other.im);
                    if d < distance {
                        best = k;
                        distance = d;
                    }
                }
                order.swap(j, best);
            }
            vectors(&w, v, &order, a.buf::<T>(pos).mat(n, n, a.n(pos + 1)));
        }
    } else {
        lapack::geev(mat, &mut w, None)?;
    }
    values::<T>(a, 5, &w);
    Ok(())
}

fn schur<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) {
    let (n, lo, hi) = (a.n(2), a.n(3) - 1, a.n(4));
    let hseqr = name == "hseqr";
    let (want_t, want_z) = if hseqr {
        (a.flag(0) == b'S', a.flag(1) != b'N')
    } else {
        (a.n(0) != 0, a.n(1) != 0)
    };
    let pos = 7 + if T::COMPLEX { 1 } else { 2 } + if hseqr { 0 } else { 2 };
    let mut matrix = a.buf::<T>(5);
    let h = matrix.mat(n, n, a.n(6));
    let mut vectors = a.buf::<T>(pos);
    let z = vectors.mat(if want_z { n } else { 0 }, n, a.n(pos + 1));
    let mut w = zeros::<T::Real>(n);
    let failure = match name {
        "hseqr" => hqr::hseqr(want_t, h, lo, hi, &mut w, z),
        "lahqr" => hqr::lahqr(want_t, h, lo, hi, &mut w, z),
        _ => hqr::laqr0(false, want_t, h, lo, hi, &mut w, z),
    };
    values::<T>(a, 7, &w);
    a.set(a.0.len() - 1, failure as i64);
}

pub(super) fn apply<T: Native + Scalar<Real: Native>>(name: &str, a: &Args) -> Option<f64> {
    let n = |i| a.n(i);
    let buf = |i| a.buf::<T>(i);
    match name {
        "geev" => a.info(13, geev::<T>(a)),
        "hseqr" | "lahqr" | "laqr0" => schur::<T>(name, a),
        "laqr5" => {
            let (q, lo, hi, ns) = (n(3), n(4) - 1, n(5), n(6));
            let mut shifts = zeros::<T::Real>(ns);
            let pos = if T::COMPLEX {
                shifts.copy_from_slice(&a.buf::<Complex<T::Real>>(7)[..ns]);
                8
            } else {
                let (re, im) = (buf(7), buf(8));
                for (i, s) in shifts.iter_mut().enumerate() {
                    *s = Complex::new(re[i].re(), im[i].re());
                }
                9
            };
            hqr::laqr5(
                n(0) != 0,
                n(2) != 0,
                buf(pos).mat(q, q, n(pos + 1)),
                lo,
                hi,
                &mut shifts,
                buf(pos + 4).mat(q, q, n(pos + 5)),
                &mut hqr::Work::default(),
            );
        }
        "laqr3" => {
            let q = n(2);
            let mut w = zeros::<T::Real>(q);
            let (ns, nd) = hqr::laqr3(
                false,
                n(0) != 0,
                buf(6).mat(q, q, n(7)),
                n(3) - 1,
                n(4),
                n(5),
                &mut w,
                buf(10).mat(q, q, n(11)),
                &mut hqr::Work::default(),
            );
            a.set(12, ns as i64);
            a.set(13, nd as i64);
            values::<T>(a, 14, &w);
        }
        _ => return None,
    }
    Some(0.0)
}
