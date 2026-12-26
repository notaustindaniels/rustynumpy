//! `lapack::svd` against real NumPy and its LAPACK (`tools/golden/gen_lapack_svd.py`).
//! NumPy itself uses double precision only, so numbers of other types are from its LAPACK.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use rustynumpy_linalg::lapack::svd::bdsqr::bdsqr;
use rustynumpy_linalg::lapack::svd::bidiagonal::{Factor, gebd2, gebrd, orgbr, ormbr};
use rustynumpy_linalg::lapack::svd::divide::bdsdc;
use rustynumpy_linalg::lapack::svd::dqds::lasq1;
use rustynumpy_linalg::lapack::svd::secular::{laed6, lasd4};
use rustynumpy_linalg::lapack::svd::{Job, gelsd, gesdd};
use rustynumpy_math::blas::{BlasScalar, RealScalar, Side, Trans, Uplo};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::matrices::{elements, matrix};
use crate::support::*;

/// The record without the numbers.
fn describe(rec: &Value) -> String {
    let mut rec = rec.clone();
    rec.as_object_mut()
        .unwrap()
        .retain(|_, v| !v.is_array() && v.as_str().is_none_or(|v| v.len() < 30));
    rec.to_string()
}

fn column<T: BlasScalar>(v: &[T]) -> Dense<T> {
    Dense::from_columns(v.len(), 1, v)
}

/// Fail unless the elements differ by at most `limit` times the largest one.
#[track_caller]
fn near<T: BlasScalar>(got: &[T], want: &[T], limit: f64, rec: &Value, what: &str) {
    assert_eq!(got.len(), want.len(), "{}: length of {what}", describe(rec));
    // Tiny and huge numbers would lose accuracy in the differences otherwise.
    let scale = column(want).max();
    let scale = if scale == 0.0 { 1.0 } else { scale };
    let by = T::Real::from_f64_real(1.0 / scale);
    let divide = |v: &[T]| column(v).map(|_, _, v| v.scale(by));
    assert_near(&divide(got), &divide(want), limit, || format!("{} {what}", describe(rec)));
}

/// How many vectors had another phase than NumPy's, and how many there were.
static TURNED: AtomicUsize = AtomicUsize::new(0);
static TOTAL: AtomicUsize = AtomicUsize::new(0);

fn svd<T: BlasScalar + Raw>(rec: &Value)
where
    T::Real: Raw,
{
    let (m, n) = (size(&rec["m"]), size(&rec["n"]));
    let a = elements(&matrix::<T>(text(&rec["kind"]), rec["seed"].as_u64().unwrap(), m, n));
    let want = raw::vec::<T::Real>(&rec["s"]);
    let limit = units::<T>(2 * (m + n) + 10);
    for job in [Job::Values, Job::Reduced, Job::Full] {
        let got = gesdd(m, n, &mut a.clone(), job).unwrap();
        near(&got.s, &want, limit, rec, "s");
        let Some(vectors) = rec["vectors"].as_u64() else { continue };
        if job == Job::Values {
            continue;
        }
        // The matrices are random, so the values are separated: the smallest gap limits
        // the accuracy of the vectors.
        let count = vectors as usize;
        let gap = |i: usize| {
            let near = |j: usize| (want[i] - want[j]).to_f64().abs();
            let gap = (0..want.len()).filter(|&j| j != i).map(near).fold(f64::INFINITY, f64::min);
            let next = if m == n { f64::INFINITY } else { want[i].to_f64() };
            gap.min(next) / want[0].to_f64()
        };
        let rows = got.vt.len() / n;
        let (u, vt) = (raw::vec::<T>(&rec["u"]), raw::vec::<T>(&rec["vt"]));
        for i in 0..count {
            let limit = limit / gap(i).min(1.0);
            let row = |v: &[T], rows: usize| (0..n).map(|j| v[i + j * rows]).collect::<Vec<T>>();
            let (left, right) = (&got.u[i * m..][..m], row(&got.vt, rows));
            let u = &u[i * m..][..m];
            // Rounding may change the sign of a pair, or its phase.
            let product: T = left.iter().zip(u).fold(T::ZERO, |sum, (x, y)| sum + x.conj() * *y);
            let phase = product.unscale(product.abs());
            TURNED.fetch_add(usize::from((phase - T::ONE).abs().to_f64() > 0.1), Relaxed);
            TOTAL.fetch_add(1, Relaxed);
            let turn = |v: &[T], by: T| v.iter().map(|x| *x * by).collect::<Vec<T>>();
            near(&turn(left, phase), u, limit, rec, &format!("u {i} {job:?}"));
            let right = turn(&right, phase.conj());
            near(&right, &row(&vt, count), limit, rec, &format!("vt {i} {job:?}"));
        }
    }
}

fn lstsq<T: BlasScalar + Raw>(rec: &Value)
where
    T::Real: Raw,
{
    let (m, n, nrhs) = (size(&rec["m"]), size(&rec["n"]), size(&rec["nrhs"]));
    let seed = rec["seed"].as_u64().unwrap();
    let mut a = elements(&matrix::<T>(text(&rec["kind"]), seed, m, n));
    let right = matrix::<T>(&format!("scaled:{}", rec["scale"]), seed + 1, m, nrhs);
    let rows = m.max(n);
    let mut b = vec![T::ZERO; rows * nrhs];
    for (i, b) in b.iter_mut().enumerate() {
        if i % rows < m {
            *b = right.at(i % rows, i / rows);
        }
    }
    // The default of `lstsq`.
    let rcond = rec["rcond"]
        .as_f64()
        .map_or(T::Real::EPSILON * T::Real::from_usize(rows), T::Real::from_f64_real);
    let (s, rank) = gelsd(m, n, nrhs, &mut a, &mut b, rcond).unwrap();
    let want = raw::vec::<T::Real>(&rec["s"]);
    let limit = units::<T>(2 * (m + n) + 10);
    near(&s, &want, limit, rec, "s");
    assert_eq!(rank, size(&rec["rank"]), "{}", describe(rec));

    // Solutions are as accurate as the values that are not zero allow: errors of the
    // residual count with the square of the condition.
    let condition = if rank == 0 { 1.0 } else { want[0].to_f64() / want[rank - 1].to_f64() };
    let limit = limit * 4.0 * condition;
    let x: Vec<T> = (0..n * nrhs).map(|p| b[p % n + p / n * rows]).collect();
    near(&x, &raw::vec::<T>(&rec["x"]), limit * condition.max(1.0), rec, "x");
    let residual = raw::vec::<T::Real>(&rec["residual"]);
    if !residual.is_empty() && nrhs > 0 {
        let square = |x: &T| x.real() * x.real() + x.imag() * x.imag();
        let got: Vec<T::Real> =
            (0..nrhs).map(|j| b[j * rows + n..(j + 1) * rows].iter().map(square).sum()).collect();
        // Residuals of huge right-hand sides overflow here as well.
        if residual.iter().all(|r| r.is_finite()) {
            near(&got, &residual, limit, rec, "residual");
        } else {
            assert_eq!(got, residual, "{}", describe(rec));
        }
    }
}

fn reduction<T: BlasScalar + Raw>(rec: &Value)
where
    T::Real: Raw,
{
    let (m, n) = (size(&rec["m"]), size(&rec["n"]));
    let k = m.min(n);
    let a = matrix::<T>("random", rec["seed"].as_u64().unwrap(), m, n);
    let limit = units::<T>(4 * (m + n));
    for unblocked in [false, true] {
        let mut f = a.clone();
        let (mut d, mut e) = (vec![T::Real::ZERO; k], vec![T::Real::ZERO; k - 1]);
        let (mut tauq, mut taup) = (vec![T::ZERO; k], vec![T::ZERO; k]);
        let reduce = if unblocked { gebd2::<T> } else { gebrd };
        // SAFETY: all views belong to different matrices of this function.
        unsafe { reduce(f.mat(), &mut d, &mut e, &mut tauq, &mut taup) };
        f.check_padding();
        // Rounding errors grow over the columns of large matrices.
        let limit = if k > 100 { 1e4 * limit } else { limit };
        near(&d, &raw::vec::<T::Real>(&rec["d"]), limit, rec, "d");
        near(&e, &raw::vec::<T::Real>(&rec["e"]), limit, rec, "e");
        near(&tauq, &raw::vec::<T>(&rec["tauq"]), limit, rec, "tauq");
        near(&taup, &raw::vec::<T>(&rec["taup"]), limit, rec, "taup");
        if k > 100 {
            continue;
        }
        assert_near(&f, &Dense::golden(m, n, &rec["out"]), 4.0 * limit, || describe(rec));
        for (factor, name, size, other, tau) in
            [(Factor::Q, "Q", m, n, &tauq), (Factor::P, "P", n, m, &taup)]
        {
            let mut full = Dense::<T>::zeros(size, size);
            for j in 0..n {
                for i in 0..m {
                    if if factor == Factor::Q { j < k } else { i < k } {
                        full.set(i, j, f.at(i, j));
                    }
                }
            }
            // SAFETY: as above.
            unsafe { orgbr(factor, other, full.mat(), tau) };
            assert_near(&full, &Dense::golden(size, size, &rec[name]), limit, || describe(rec));
            for (side, side_name) in [(Side::Left, "L"), (Side::Right, "R")] {
                for (trans, trans_name) in [(Trans::No, "N"), (Trans::ConjTrans, "C")] {
                    let (rows, cols) = if side == Side::Left { (size, 2) } else { (2, size) };
                    let mut c = matrix::<T>("random", 5, rows, cols);
                    // SAFETY: as above.
                    unsafe { ormbr(factor, side, trans, f.mat(), tau, c.mat()) };
                    let want = &rec[&format!("{name}{side_name}{trans_name}")];
                    let what = || format!("{} {name}{side_name}{trans_name}", describe(rec));
                    assert_near(&c, &Dense::golden(rows, cols, want), limit, what);
                }
            }
        }
    }
}

fn bidiagonal<R: RealScalar<Real = R> + Raw>(rec: &Value) {
    let n = size(&rec["n"]);
    let (d, e) = (raw::vec::<R>(&rec["d"]), raw::vec::<R>(&rec["e"]));
    let limit = units::<R>(2 * n + 10);
    let mut s = d.clone();
    assert_eq!(lasq1(&mut s, &e), 0);
    // Values of small problems have no sums whose order could differ, so all bits are the
    // same.
    let exact = |got: &[R], want: &[R], what: &str| {
        assert!(got == want, "{} {what}: {got:?} {want:?}", describe(rec));
    };
    exact(&s, &raw::vec::<R>(&rec["lasq1"]), "lasq1");
    // Rounding may change the signs of a pair of vectors.
    let same = |u: &[R], vt: &[R], want: (&[R], &[R]), limit: f64, what: &str| {
        let abs = |v: &[R]| v.iter().map(|x| x.abs()).collect::<Vec<R>>();
        let products =
            |u: &[R], vt: &[R]| u.iter().zip(vt).map(|(x, y)| *x * *y).collect::<Vec<R>>();
        near(&abs(u), &abs(want.0), limit, rec, &format!("{what} u"));
        near(&abs(vt), &abs(want.1), limit, rec, &format!("{what} vt"));
        near(&products(u, vt), &products(want.0, want.1), limit, rec, &format!("{what} u * vt"));
    };
    let row = |a: &Dense<R>| -> Vec<R> { (0..n).map(|i| a.at(0, i)).collect() };
    let first = |a: &Dense<R>| -> Vec<R> { (0..n).map(|i| a.at(i, 0)).collect() };
    for (uplo, letter) in [(Uplo::Upper, "U"), (Uplo::Lower, "L")] {
        let want = |name: &str, i: usize| raw::vec::<R>(&rec[&format!("{name}{letter}")][i]);
        // Vectors are as accurate as the values are separated.
        let values = want("bdsqr", 0);
        let gap = values.windows(2).map(|w| (w[0] - w[1]).to_f64()).fold(1.0, f64::min);
        let vectors = limit * values[0].to_f64() / gap;

        let (mut s, mut u, mut vt) = (d.clone(), Dense::zeros(n, n), Dense::zeros(n, n));
        // SAFETY: the views belong to different matrices.
        let info = unsafe { bdsdc(uplo, &mut s, &mut e.clone(), Some((u.mat(), vt.mat()))) };
        assert_eq!(info, 0);
        if n <= 25 {
            exact(&s, &want("bdsdc", 0), "bdsdc");
        }
        near(&s, &want("bdsdc", 0), limit, rec, "bdsdc");
        let vectors_want = (&*want("bdsdc", 1), &*want("bdsdc", 2));
        same(&row(&u), &first(&vt), vectors_want, vectors, "bdsdc");

        let (mut s, mut u, mut vt) = (d.clone(), Dense::eye(n, n), Dense::eye(n, n));
        let mut c = matrix::<R>("random", n as u64, n, 1);
        // SAFETY: the views belong to different matrices.
        let info = unsafe { bdsqr(uplo, &mut s, &mut e.clone(), vt.mat(), u.mat(), c.mat()) };
        assert_eq!(info, 0);
        exact(&s, &want("bdsqr", 0), "bdsqr");
        let vectors_want = (&*want("bdsqr", 1), &*want("bdsqr", 2));
        same(&row(&u), &first(&vt), vectors_want, vectors, "bdsqr");
        same(&row(&u), &elements(&c), (&want("bdsqr", 1), &want("bdsqr", 3)), vectors, "bdsqr c");
    }
}

/// These have no sums whose order could differ, so all bits are the same.
fn roots<R: RealScalar<Real = R> + Raw>(rec: &Value) {
    let one = |name: &str| raw::vec::<R>(&rec[name])[0];
    if text(&rec["op"]) == "laed6" {
        let three = |name: &str| <[R; 3]>::try_from(raw::vec::<R>(&rec[name])).unwrap();
        let flag = |name: &str| rec[name].as_bool().unwrap();
        let got = laed6(flag("guess"), flag("upper"), one("rho"), three("d"), three("z"), one("f"));
        assert_eq!(size(&rec["info"]) != 0, got.is_none(), "{}", describe(rec));
        if let Some(got) = got {
            assert_eq!(got.to_f64(), one("tau").to_f64(), "{}", describe(rec));
        }
        return;
    }
    let n = size(&rec["n"]);
    let vec = |name: &str| raw::vec::<R>(&rec[name]);
    let (sigma, delta, work) = (vec("sigma"), vec("delta"), vec("work"));
    for i in 0..n {
        let (mut minus, mut plus) = (vec![R::ZERO; n], vec![R::ZERO; n]);
        let got = lasd4(i, &vec("d"), &vec("z"), &mut minus, one("rho"), &mut plus).unwrap();
        let what = || format!("{} root {i}", describe(rec));
        assert_eq!(got.to_f64(), sigma[i].to_f64(), "{}", what());
        assert!(minus == delta[i * n..][..n], "{}: {minus:?}", what());
        assert!(plus == work[i * n..][..n], "{}: {plus:?}", what());
    }
}

#[test]
fn matches_numpy() {
    let mut counts = BTreeMap::<String, usize>::new();
    for rec in golden_records!("lapack_svd") {
        let op = text(&rec["op"]).to_owned();
        macro_rules! dispatch {
            ($f:ident) => {
                match text(&rec["type"]) {
                    "s" => $f::<f32>(&rec),
                    "d" => $f::<f64>(&rec),
                    "c" => $f::<rustynumpy_math::c64>(&rec),
                    _ => $f::<rustynumpy_math::c128>(&rec),
                }
            };
        }
        let single = text(&rec["type"]) == "s";
        match &*op {
            "svd" => dispatch!(svd),
            "lstsq" => dispatch!(lstsq),
            "gebrd" => dispatch!(reduction),
            "bidiagonal" if single => bidiagonal::<f32>(&rec),
            "bidiagonal" => bidiagonal::<f64>(&rec),
            "lasd4" | "laed6" if single => roots::<f32>(&rec),
            "lasd4" | "laed6" => roots::<f64>(&rec),
            _ => panic!("unknown record {op}"),
        }
        *counts.entry(op).or_default() += 1;
    }
    assert_eq!(counts.len(), 6, "{counts:?}");
    // Nearly all vectors have the signs of the original. With another algorithm at any
    // step, or in another precision, it would be some per cent less.
    let (turned, total) = (TURNED.load(Relaxed), TOTAL.load(Relaxed));
    assert!(turned * 300 < total, "{turned} of {total} vectors have another phase");
}
