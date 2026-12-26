//! Comparison with real NumPy (`tools/golden/gen_lapack_eig_symmetric.py`).
//!
//! Signs of eigenvectors have to be the same as in NumPy, except where its own signs change with
//! rounding errors of the input, and in single precision, where that is common.

use std::collections::BTreeMap;

use rustynumpy_linalg::lapack::eig_symmetric::*;
use rustynumpy_math::blas::{BlasScalar, RealScalar, Uplo};
use rustynumpy_math::{c64, c128};
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::matrices::{matrix, seeded, triangle};
use crate::support::*;

/// Largest errors in units of what is allowed, by operation.
#[derive(Default)]
struct Worst(BTreeMap<String, f64>);

impl Worst {
    #[track_caller]
    fn check(&mut self, what: &str, error: f64, limit: f64, rec: &Value) {
        let ratio = error / limit;
        let ratio = if error == 0.0 { 0.0 } else { ratio };
        let worst = self.0.entry(what.to_owned()).or_default();
        *worst = worst.max(if ratio.is_nan() { f64::INFINITY } else { ratio });
        assert!(ratio <= 1.0, "{what}: off by {error:e}, allowed is {limit:e}: {}", describe(rec));
    }
}

impl Drop for Worst {
    fn drop(&mut self) {
        println!("largest errors, in units of the limit: {:.3?}", self.0);
    }
}

/// The record without its numbers.
fn describe(rec: &Value) -> String {
    let mut rec = rec.clone();
    rec.as_object_mut().unwrap().retain(|_, v| v.as_str().is_none_or(|v| v.len() < 30));
    rec.to_string()
}

/// Largest difference relative to the largest number of `want`, NaN if there is one. Differences
/// of the smallest number do not count, because that is how results near it are rounded.
fn relative<T: BlasScalar>(got: &[T], want: &[T]) -> f64 {
    assert_eq!(got.len(), want.len());
    let size = want.iter().fold(0.0, |max: f64, v| max.max(v.abs().to_f64()));
    let mut error = 0.0;
    for (&g, &w) in got.iter().zip(want) {
        let e = (g - w).abs().to_f64();
        if e > error.max((T::Real::MIN_POSITIVE * T::Real::EPSILON).to_f64()) || e.is_nan() {
            error = e;
        }
    }
    if error == 0.0 { 0.0 } else { error / size }
}

/// Compare one row of eigenvectors, `rec[name]`. An eigenvector is known only as well as its
/// eigenvalue is separated from the others.
fn check_row<T: BlasScalar + Raw>(
    worst: &mut Worst,
    what: &str,
    got: &[T],
    name: &str,
    w: &[T::Real],
    limit: f64,
    rec: &Value,
) {
    let want = raw::vec::<T>(&rec[name]);
    let stable = rec.get(format!("{name}_stable")).map(raw::vec::<bool>);
    let norm = w.iter().fold(0.0, |max: f64, v| max.max(v.abs().to_f64()));
    for j in 0..w.len() {
        let distance = |i: usize| (w[i] - w[j]).abs().to_f64();
        let gap = (0..w.len()).filter(|&i| i != j).map(distance).fold(f64::INFINITY, f64::min);
        let limit = if gap.is_infinite() { limit } else { limit * (norm / gap).max(1.0) };
        if limit < 0.05 {
            let mut error = (got[j] - want[j]).abs().to_f64();
            if !stable.as_ref().is_some_and(|stable| stable[j]) {
                error = error.min((got[j] + want[j]).abs().to_f64());
            }
            worst.check(what, error, limit, rec);
        }
    }
}

fn eigh<T: BlasScalar + Raw>(rec: &Value, worst: &mut Worst)
where
    T::Real: Raw,
{
    let (n, kind) = (size(&rec["n"]), text(&rec["kind"]));
    let a = matrix::<T>(kind, n, raw::one(&rec["scale"]));
    let want = raw::vec::<T::Real>(&rec["w"]);
    let root = (n as f64).sqrt();
    for uplo in [Uplo::Lower, Uplo::Upper] {
        for vectors in [true, false] {
            let mut x = triangle(&a, uplo);
            let w = syevd(n, &mut x, uplo, vectors).unwrap();
            assert!(w.is_sorted());
            let what = format!("{kind} {} w", if vectors { "eigh" } else { "eigvalsh" });
            worst.check(&what, relative(&w, &want), units::<T>(1) * 8.0 * root, rec);
            if !vectors {
                if let Some(only) = rec.get("only") {
                    let only = raw::vec::<T::Real>(only);
                    worst.check(&what, relative(&w, &only), units::<T>(1) * 8.0 * root, rec);
                }
                continue;
            }
            let (name, row) =
                if uplo == Uplo::Lower { ("last", n.max(1) - 1) } else { ("first_upper", 0) };
            if rec.get(name).is_some() {
                let got: Vec<T> = (0..n).map(|j| x[row + j * n]).collect();
                let what = format!("{kind} v {name}");
                check_row(worst, &what, &got, name, &w, units::<T>(1) * 8.0 * root, rec);
            }
        }
    }
}

/// `true` for NaN.
fn nans<T: BlasScalar>(x: &[T]) -> Vec<bool> {
    x.iter().map(|v| v.is_nan()).collect()
}

fn not_finite<T: BlasScalar + Raw>(rec: &Value)
where
    T::Real: Raw,
{
    let n = size(&rec["n"]);
    let mut a = matrix::<T>("random", n, 1.0);
    let (i, j) = (size(&rec["i"]), size(&rec["j"]));
    let value = T::from_real(raw::one(&rec["value"]));
    a.set(i, j, value);
    let mut x = triangle(&a, Uplo::Lower);
    let got = syevd(n, &mut x, Uplo::Lower, false);
    let want = (!rec["only"].is_null()).then(|| raw::vec::<bool>(&rec["only"]));
    assert_eq!(got.ok().map(|w| nans(&w)), want, "eigvalsh {rec}");
    let mut x = triangle(&a, Uplo::Lower);
    let got = syevd(n, &mut x, Uplo::Lower, true);
    let want =
        (!rec["w"].is_null()).then(|| (raw::vec::<bool>(&rec["w"]), raw::vec::<bool>(&rec["v"])));
    let got = got.ok().map(|w| {
        let columns = x.chunks(n).map(|v| v.iter().any(|v| v.is_nan())).collect();
        (nans(&w), columns)
    });
    assert_eq!(got, want, "eigh {rec}");
}

/// Eigenvectors with the signs of NumPy, for eigenvalues that are not repeated.
fn small_integers(rec: &Value, worst: &mut Worst) {
    let mut x = raw::vec::<f64>(&rec["a"]);
    let w = syevd(3, &mut x, uplo(&rec["uplo"]), true).unwrap();
    worst.check("small w", relative(&w, &raw::vec(&rec["w"])), units::<f64>(8), rec);
    for (j, want) in raw::vec::<f64>(&rec["v"]).chunks(3).enumerate() {
        if (0..3).all(|i| i == j || (w[i] - w[j]).abs() > 0.1) {
            let error = relative(&x[3 * j..3 * j + 3], want);
            worst.check("small v", error, units::<f64>(8), rec);
        }
    }
}

/// Which eigenvalues are NaN if the matrix falls apart.
fn not_finite_sparse<T: BlasScalar + Raw>(rec: &Value) {
    let (n, a) = (size(&rec["n"]), raw::vec::<T>(&rec["a"]));
    for (name, vectors) in [("only", false), ("w", true)] {
        let got = syevd(n, &mut a.clone(), Uplo::Lower, vectors).ok().map(|w| nans(&w));
        let want = (!rec[name].is_null()).then(|| raw::vec::<bool>(&rec[name]));
        assert_eq!(got, want, "{name} {rec}");
    }
}

unsafe fn iteration<T: BlasScalar + Raw>(rec: &Value, worst: &mut Worst)
where
    T::Real: Raw,
{
    let (op, n) = (text(&rec["op"]), size(&rec["n"]));
    let (mut d, mut e) = (raw::vec::<T::Real>(&rec["d"]), raw::vec::<T::Real>(&rec["e"]));
    let mut z = seeded::<T>(1000 + n as u64, n, n, 1.0);
    let info = if op == "sterf" {
        sterf(&mut d, &mut e)
    } else {
        let compz = match text(&rec["compz"]) {
            "N" => Compz::None,
            "V" => Compz::Vectors,
            _ => Compz::Identity,
        };
        let f = if op == "steqr" { steqr::<T> } else { stedc::<T> };
        f(compz, &mut d, &mut e, z.mat())
    };
    assert_eq!(info, size(&rec["info"]), "{}", describe(rec));
    z.check_padding();
    if info != 0 {
        return;
    }
    let want = raw::vec::<T::Real>(&rec["w"]);
    if want.iter().any(|v| !v.is_finite()) {
        // Only what is not finite can be compared: as text, so that NaN is equal to NaN.
        let special = |x: &[T::Real]| -> Vec<String> {
            x.iter().map(|v| if v.is_finite() { String::new() } else { format!("{v:?}") }).collect()
        };
        assert_eq!(special(&d), special(&want), "{}", describe(rec));
        return;
    }
    let limit = units::<T>(1) * 4.0 * (n as f64).sqrt();
    worst.check(&format!("{op} w"), relative(&d, &want), limit, rec);
    // For a single row, `stedc` of LAPACK replaces the 1 by 1 matrix by a one, which is an
    // eigenvector, too.
    if rec.get("last").is_some() && !(n == 1 && op == "stedc" && text(&rec["compz"]) == "V") {
        let got: Vec<T> = (0..n).map(|j| z.at(n - 1, j)).collect();
        check_row(worst, &format!("{op} z"), &got, "last", &d, 2.0 * limit, rec);
    }
}

fn secular<R: RealScalar + Raw>(rec: &Value, worst: &mut Worst) {
    let eps = units::<R>(1);
    let vector = |name: &str| raw::vec::<R>(&rec[name]);
    let (d, z, rho) = (vector("d"), vector("z"), raw::one::<R>(&rec["rho"]));
    if text(&rec["op"]) == "laed6" {
        let (refine, right) = (rec["refine"].as_bool().unwrap(), rec["right"].as_bool().unwrap());
        let (d, z) = ([d[0], d[1], d[2]], [z[0], z[1], z[2]]);
        let (tau, info) = laed6(refine, right, rho, d, z, raw::one(&rec["finit"]));
        assert_eq!(info, size(&rec["info"]));
        let want = raw::one::<R>(&rec["tau"]);
        worst.check("laed6", relative(&[tau], &[want]), 4.0 * eps, rec);
        return;
    }
    let n = d.len();
    let (roots, deltas) = (vector("lambda"), vector("delta"));
    for i in 0..n {
        let mut delta = vec![R::NAN; n];
        let (root, info) = laed4(i, &d, &z, &mut delta, rho);
        assert_eq!(info, 0);
        let scale = d.iter().fold(rho.to_f64(), |max, v| max.max(v.abs().to_f64()));
        let error = (root - roots[i]).abs().to_f64();
        worst.check("laed4 root", error / scale, 4.0 * eps, rec);
        for j in 0..n {
            // Each distance from a pole has a small relative error.
            let want = deltas[i * n + j];
            let error = relative(&[delta[j]], &[want]);
            worst.check("laed4 delta", error, 4.0 * eps, rec);
        }
        if n == 2 {
            let (lambda, v) = laed5(i, [d[0], d[1]], [z[0], z[1]], rho);
            assert_eq!((lambda, &v[..]), (root, &delta[..]));
        }
    }
}

unsafe fn reduction<T: BlasScalar + Raw>(rec: &Value, worst: &mut Worst)
where
    T::Real: Raw,
{
    let (op, n) = (text(&rec["op"]), size(&rec["n"]));
    let uplo = uplo(&rec["uplo"]);
    let limit = units::<T>(16 * n);
    if op == "ormtr" {
        let (side, trans) = (side(&rec["side"]), trans(&rec["trans"]));
        let (m, k) = if text(&rec["side"]) == "L" { (n, 4) } else { (4, n) };
        let a = Dense::<T>::golden(n, n, &rec["a"]);
        let mut c = seeded::<T>(3000 + n as u64, m, k, 1.0);
        ormtr(side, uplo, trans, a.view(), &raw::vec::<T>(&rec["tau"]), c.mat());
        c.check_padding();
        let error = c.distance(&Dense::golden(m, k, &rec["out"]));
        return worst.check(op, error, limit, rec);
    }
    let mut a = seeded::<T>(2000 + n as u64, n, n, 1.0);
    let (mut d, mut e) = (vec![T::Real::ZERO; n], vec![T::Real::ZERO; n - 1]);
    let mut tau = vec![T::ZERO; n - 1];
    match op {
        "sytd2" => sytd2(uplo, a.mat(), &mut d, &mut e, &mut tau),
        "sytrd" => sytrd(uplo, a.mat(), &mut d, &mut e, &mut tau),
        _ => {
            let nb = size(&rec["nb"]);
            let mut w = Dense::zeros(n, nb);
            latrd(uplo, a.mat(), &mut e, &mut tau, w.mat());
            w.check_padding();
            // The library leaves products in the rows of `w` that the update does not need.
            let used = |i: usize, j: usize| {
                if uplo == Uplo::Lower { i > j } else { i + nb < n + j }
            };
            let want = Dense::<T>::golden(n, nb, &rec["w"]);
            let mask = |i: usize, j: usize, v: T| if used(i, j) { v } else { T::ZERO };
            worst.check("latrd w", w.map(mask).distance(&want.map(mask)), limit, rec);
        }
    }
    a.check_padding();
    if op != "latrd" {
        worst.check(op, relative(&d, &raw::vec(&rec["d"])), limit, rec);
    }
    if n > 1 {
        worst.check(op, relative(&e, &raw::vec(&rec["e"])), limit, rec);
        worst.check(op, relative(&tau, &raw::vec(&rec["tau"])), limit, rec);
    }
    let want = raw::vec::<T>(&rec["out"]);
    let step = if n <= 6 { 1 } else { 13 };
    let cols = n.div_ceil(step);
    let got = Dense::new(n, cols, |i, j| a.at(i, j * step));
    worst.check(op, got.distance(&Dense::from_columns(n, cols, &want)), limit, rec);
}

fn replay<T: BlasScalar + Raw>(rec: &Value, worst: &mut Worst)
where
    T::Real: Raw,
{
    // SAFETY: all views belong to matrices of these functions, and outputs do not overlap
    // inputs.
    unsafe {
        match text(&rec["op"]) {
            "small integers" => small_integers(rec, worst),
            "not finite" => not_finite::<T>(rec),
            "not finite sparse" => not_finite_sparse::<T>(rec),
            "sterf" | "steqr" | "stedc" => iteration::<T>(rec, worst),
            "laed4" | "laed6" => secular::<T::Real>(rec, worst),
            "sytd2" | "sytrd" | "latrd" | "ormtr" => reduction::<T>(rec, worst),
            op => panic!("unknown operation {op}"),
        }
    }
}

#[test]
fn numpy_eigh() {
    run("lapack_eigh", |rec, worst| match text(&rec["type"]) {
        "s" => eigh::<f32>(rec, worst),
        "d" => eigh::<f64>(rec, worst),
        "c" => eigh::<c64>(rec, worst),
        _ => eigh::<c128>(rec, worst),
    });
}

#[test]
fn lapack_routines() {
    run("lapack_eig_symmetric", |rec, worst| match text(&rec["type"]) {
        "s" => replay::<f32>(rec, worst),
        "d" => replay::<f64>(rec, worst),
        "c" => replay::<c64>(rec, worst),
        _ => replay::<c128>(rec, worst),
    });
}

fn run(topic: &str, f: impl Fn(&Value, &mut Worst)) {
    let mut worst = Worst::default();
    for rec in raw::records(env!("CARGO_MANIFEST_DIR"), topic) {
        f(&rec, &mut worst);
    }
}
