//! `lapack::householder` and `lapack::factor` against the LAPACK inside of real
//! NumPy (`tools/golden/gen_lapack_factor.py`).
//!
//! Both sides round differently, so elements may differ by a few units of the
//! largest one. Signs, pivots and `info` have to be the same.

use std::collections::BTreeMap;

use rustynumpy_linalg::lapack::factor::*;
use rustynumpy_linalg::lapack::householder::*;
use rustynumpy_math::blas::{BlasScalar, RealScalar, Trans, Uplo, Vector};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::support::*;

/// Replay one record. Everything in it is well conditioned, with elements of
/// order one or a common scale, unless a comment says otherwise.
///
/// # Safety
/// None needed: all views belong to matrices of this function, and outputs do
/// not overlap inputs.
unsafe fn replay<T: BlasScalar + Raw>(rec: &Value)
where
    T::Real: Raw,
{
    let op = text(&rec["op"]);
    let (m, n) = (rec["m"].as_u64().unwrap_or(0) as usize, size(&rec["n"]));
    let vector = |name: &str| raw::vec::<T>(&rec[name]);
    let dense = |name: &str, m: usize, n: usize| Dense::<T>::golden(m, n, &rec[name]);
    let limit = units::<T>(8 * (m + n));
    let describe = || {
        let mut rec = rec.clone();
        // Leave out the numbers.
        rec.as_object_mut().unwrap().retain(|_, v| v.as_str().is_none_or(|v| v.len() < 30));
        rec.to_string()
    };
    let near = |got: &Dense<T>, want: &Dense<T>| {
        assert_near(got, want, limit * want.max().max(1.0), describe);
    };
    let near_vector = |got: &[T], want: &[T], limit: f64| {
        let (got, want) =
            (Dense::from_columns(got.len(), 1, got), Dense::from_columns(want.len(), 1, want));
        assert_near(&got, &want, limit * want.max().max(1.0), describe);
    };
    let mut work = Vec::new();
    match op {
        "geqrf" | "gelqf" => {
            for unblocked in [false, true] {
                let mut a = dense("a", m, n);
                let mut tau = vec![T::ZERO; m.min(n)];
                match (op, unblocked) {
                    ("geqrf", false) => geqrf(a.mat(), &mut tau),
                    ("geqrf", true) => geqr2(a.mat(), &mut tau, &mut work),
                    (_, false) => gelqf(a.mat(), &mut tau),
                    (_, true) => gelq2(a.mat(), &mut tau, &mut work),
                }
                near(&a, &dense("out", m, n));
                near_vector(&tau, &vector("tau"), limit);
            }
        }
        "lapack_lite" => {
            let mut a = dense("a", m, n);
            let mut tau = vec![T::ZERO; n];
            geqrf(a.mat(), &mut tau);
            near(&a, &dense("h", m, n));
            near_vector(&tau, &vector("tau"), limit);
            orgqr(a.mat(), &tau);
            near(&a, &dense("q", m, n));
        }
        "orgqr" | "orglq" | "orgql" => {
            let tau = vector("tau");
            for unblocked in [false, true] {
                let mut a = dense("a", m, n);
                match (op, unblocked) {
                    ("orgqr", false) => orgqr(a.mat(), &tau),
                    ("orgqr", true) => org2r(a.mat(), &tau, &mut work),
                    ("orglq", false) => orglq(a.mat(), &tau),
                    ("orglq", true) => orgl2(a.mat(), &tau, &mut work),
                    (_, false) => orgql(a.mat(), &tau),
                    (_, true) => org2l(a.mat(), &tau, &mut work),
                }
                near(&a, &dense("out", m, n));
            }
        }
        "ormqr" | "ormlq" | "ormql" => {
            let (side, trans) = (side(&rec["side"]), trans(&rec["trans"]));
            let tau = vector("tau");
            let q = if text(&rec["side"]) == "L" { m } else { n };
            let a = if op == "ormlq" { dense("a", tau.len(), q) } else { dense("a", q, tau.len()) };
            for unblocked in [false, true] {
                let f = match (op, unblocked) {
                    ("ormqr", false) => ormqr,
                    ("ormqr", true) => orm2r,
                    ("ormlq", false) => ormlq,
                    ("ormlq", true) => orml2,
                    (_, false) => ormql,
                    (_, true) => orm2l,
                };
                let mut c = dense("c", m, n);
                f(side, trans, a.view(), &tau, c.mat());
                near(&c, &dense("out", m, n));
            }
        }
        "larfg" => {
            let mut x = vector("x");
            let (beta, tau) = larfg(x[0], Vector::from_slice(&mut x[1..]));
            let (want, want_tau) = (raw::one::<T>(&rec["beta"]), raw::one::<T>(&rec["tau"]));
            // `beta` has the scale of the input. Subnormal results have fewer
            // digits.
            let scale = want.abs().to_f64();
            let tiny = T::Real::MIN_POSITIVE.to_f64() * units::<T>(1);
            assert!((beta - want).abs().to_f64() <= limit * scale + tiny, "{beta} {want} {rec}");
            assert!((tau - want_tau).abs().to_f64() <= limit, "{tau} {want_tau} {rec}");
            // The library keeps `v` for a zero `tau`, where it does not matter.
            near_vector(&x[1..], &vector("v"), limit);
        }
        "larf" | "larfx" => {
            let mut v = vector("v");
            let mut c = dense("c", m, n);
            let f = if op == "larf" { larf } else { larfx };
            f(
                side(&rec["side"]),
                Vector::from_slice(&mut v),
                raw::one(&rec["tau"]),
                c.mat(),
                &mut work,
            );
            near(&c, &dense("out", m, n));
        }
        "larft" => {
            let (v, tau) = (dense("v", m, n), vector("tau"));
            let k = tau.len();
            let mut t = Dense::zeros(k, k);
            larft(direct(&rec["direct"]), storev(&rec["storev"]), v.view(), &tau, t.mat());
            near(&t, &dense("out", k, k));
        }
        "larfb" => {
            let (side, storev) = (side(&rec["side"]), storev(&rec["storev"]));
            let q = if text(&rec["side"]) == "L" { m } else { n };
            let k = vector("v").len() / q;
            let (rows, cols) = if storev == StoreV::Columnwise { (q, k) } else { (k, q) };
            let (v, t, mut c) = (dense("v", rows, cols), dense("t", k, k), dense("c", m, n));
            let (trans, direct) = (trans(&rec["trans"]), direct(&rec["direct"]));
            larfb(side, trans, direct, storev, v.view(), t.view(), c.mat(), &mut work);
            near(&c, &dense("out", m, n));
        }
        "getrf" => {
            for f in [getrf, getf2] {
                let mut a = dense("a", m, n);
                let mut ipiv = vec![usize::MAX; m.min(n)];
                let info = f(a.mat(), &mut ipiv);
                assert_eq!(
                    (info, &ipiv),
                    (size(&rec["info"]), &sizes(&rec["ipiv"])),
                    "{}",
                    describe()
                );
                near(&a, &dense("out", m, n));
            }
        }
        "solve" => {
            let (mut a, b) = (dense("a", n, n), dense("b", n, 3));
            let mut ipiv = vec![0; n];
            let (mut x, mut inverse) = (b.clone(), Dense::eye(n, n));
            assert_eq!(gesv(a.mat(), &mut ipiv, x.mat()), 0);
            // The condition number is not much larger than 10.
            let limit = units::<T>(200 * n);
            assert_near(&x, &dense("x", n, 3), limit, describe);
            let mut x1 = b.sub(0, 0, n, 1);
            getrs(Trans::No, a.view(), &ipiv, x1.mat());
            assert_near(&x1, &dense("x1", n, 1), limit, describe);
            getrs(Trans::No, a.view(), &ipiv, inverse.mat());
            assert_near(&inverse, &dense("inv", n, n), limit, describe);
            // As `slogdet` does it.
            let (mut sign, mut log) = (T::ONE, T::Real::ZERO);
            for i in 0..n {
                let d = a.at(i, i);
                sign *= d.unscale(d.abs());
                if ipiv[i] != i {
                    sign = -sign;
                }
                log += d.abs().ln();
            }
            let want = raw::one::<T>(&rec["sign"]);
            assert!((sign - want).abs().to_f64() <= limit, "{sign} instead of {want}");
            let want = raw::one::<T::Real>(&rec["logdet"]);
            assert!((log - want).abs().to_f64() <= limit, "{log} instead of {want}");
        }
        "getrs" => {
            let mut b = dense("b", n, 3);
            getrs(trans(&rec["trans"]), dense("lu", n, n).view(), &sizes(&rec["ipiv"]), b.mat());
            assert_near(&b, &dense("out", n, 3), units::<T>(200 * n), describe);
        }
        "potrf" => {
            let part = uplo(&rec["uplo"]);
            let want = dense("out", n, n);
            // The condition number is about 100.
            let limit = units::<T>(1000 * n) * want.max();
            for f in [potrf, potf2] {
                let mut a = dense("a", n, n);
                assert_eq!(f(part, a.mat()), 0);
                assert_near(&a, &want, limit, describe);
            }
            let mut a = want.clone();
            assert_eq!(potri(part, a.mat()), 0);
            assert_near(&a, &dense("potri", n, n), limit, describe);
            let mut a = want.clone();
            lauum(part, a.mat());
            assert_near(&a, &dense("lauum", n, n), limit * want.max(), describe);
            let mut b = dense("b", n, 3);
            potrs(part, want.view(), b.mat());
            assert_near(&b, &dense("potrs", n, 3), limit, describe);
        }
        "trtri" => {
            let mut a = dense("a", n, n);
            assert_eq!(trtri(uplo(&rec["uplo"]), diag(&rec["diag"]), a.mat()), 0);
            let want = dense("out", n, n);
            assert_near(&a, &want, units::<T>(100 * n) * want.max(), describe);
        }
        "trtrs" => {
            let (a, mut b) = (dense("a", n, n), dense("b", n, 3));
            let options = (uplo(&rec["uplo"]), trans(&rec["trans"]), diag(&rec["diag"]));
            assert_eq!(trtrs(options.0, options.1, options.2, a.view(), b.mat()), 0);
            // With a unit diagonal the matrix is not well conditioned.
            let want = dense("out", n, 3);
            assert_near(&b, &want, units::<T>(1000 * n) * want.max().max(1.0), describe);
        }
        "not positive definite" | "zero diagonal" => {
            let row = size(&rec["row"]);
            let matrix = || {
                let mut a = Dense::<T>::eye(n, n);
                a.set(row, row, T::from_f64(rec["value"].as_f64().unwrap()));
                a
            };
            let (part, want) = (uplo(&rec["uplo"]), size(&rec["info"]));
            if op == "zero diagonal" {
                let nonunit = rustynumpy_math::blas::Diag::NonUnit;
                let mut a = matrix();
                assert_eq!(trtri(part, nonunit, a.mat()), want);
                let mut b = Dense::eye(n, 2);
                assert_eq!(trtrs(part, Trans::No, nonunit, matrix().view(), b.mat()), want);
                if want != 0 {
                    near(&a, &matrix());
                    near(&b, &Dense::eye(n, 2));
                    assert_eq!(potri(part, a.mat()), want);
                }
            } else {
                assert_eq!(potrf(part, matrix().mat()), want);
                assert_eq!(potf2(part, matrix().mat()), want);
            }
        }
        "large" => {
            let mut rng = Rng(rec["seed"].as_u64().unwrap());
            let a = Dense::<T>::random(m, n, &mut rng);
            // Random matrices of this size have condition numbers around 1000.
            let limit = units::<T>(1000 * (m + n));
            let k = m.min(n);
            let mut tau = vec![T::ZERO; k];
            let mut r = a.clone();
            geqrf(r.mat(), &mut tau);
            near_vector(&r.mat().diag().to_vec(), &vector("qr"), limit);
            near_vector(&tau, &vector("qr_tau"), limit);
            let mut l = a.clone();
            gelqf(l.mat(), &mut tau);
            near_vector(&l.mat().diag().to_vec(), &vector("lq"), limit);
            near_vector(&tau, &vector("lq_tau"), limit);
            let mut lu = a.clone();
            let mut ipiv = vec![0; k];
            assert_eq!(getrf(lu.mat(), &mut ipiv), 0);
            assert_eq!(ipiv, sizes(&rec["ipiv"]), "{}", describe());
            near_vector(&lu.mat().diag().to_vec(), &vector("lu"), limit);
            if m == n {
                let mut spd = a.times(&a.h());
                for i in 0..n {
                    spd.set(i, i, spd.at(i, i) + T::ONE);
                }
                for part in [Uplo::Lower, Uplo::Upper] {
                    let mut c = spd.clone();
                    assert_eq!(potrf(part, c.mat()), 0);
                    near_vector(&c.mat().diag().to_vec(), &vector("cholesky"), limit);
                }
            }
        }
        other => panic!("unknown record {other}"),
    }
}

fn replay_all<T: BlasScalar + Raw>(
    letter: &str,
    records: &[Value],
    count: &mut BTreeMap<String, usize>,
) where
    T::Real: Raw,
{
    for rec in records.iter().filter(|r| r["type"] == letter) {
        *count.entry(text(&rec["op"]).to_string()).or_default() += 1;
        // SAFETY: nothing to guarantee, see there.
        unsafe { replay::<T>(rec) };
    }
}

#[test]
fn factorisations() {
    let records = golden_records!("lapack_factor");
    let mut count = BTreeMap::new();
    for_each_letter!(replay_all, &records, &mut count);
    println!("{count:?}");
    assert_eq!(count.values().sum::<usize>(), records.len());
    assert_eq!(count.len(), 23, "a kind of record is missing");
}
