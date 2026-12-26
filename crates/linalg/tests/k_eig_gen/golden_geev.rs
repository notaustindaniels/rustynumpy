//! `geev` against the gufuncs behind `numpy.linalg.eig` and `eigvals`
//! (`tools/golden/gen_lapack_geev.py`).

use rustynumpy_linalg::lapack::eig_general::*;
use rustynumpy_math::blas::{BlasScalar, RealScalar, cpu};
use rustynumpy_math::{c64, c128};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::support::*;
use crate::unoptimised;

/// Fail unless the numbers are the same up to the order; `limits` are for those of
/// `want`. Each number is matched with the closest one that is left, sensitive ones
/// last.
#[track_caller]
pub fn assert_same_set<C: BlasScalar>(got: &[C], want: &[C], limits: &[f64], what: &str) {
    assert_eq!(got.len(), want.len());
    let mut rest = got.to_vec();
    let mut order: Vec<usize> = (0..want.len()).collect();
    order.sort_by(|&i, &j| limits[i].total_cmp(&limits[j]));
    for i in order {
        let distance = |v: &C| (*v - want[i]).abs().to_f64();
        let (k, d) = rest
            .iter()
            .map(distance)
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("as many numbers on both sides");
        assert!(
            d <= limits[i],
            "{what}: {:?} is missing; off by {d:e}, allowed is {:e}",
            want[i],
            limits[i]
        );
        rest.swap_remove(k);
    }
}

/// How much rounding errors may change each eigenvalue: a multiple of the norm
/// divided by the cosine between its left and right eigenvectors.
fn limits<T: BlasScalar>(rec: &Value, norm: f64, factor: usize) -> Vec<f64> {
    let cosines = raw::vec::<f32>(&rec["s"]);
    cosines.into_iter().map(|s| units::<T>(factor) * norm / f64::from(s).max(1e-30)).collect()
}

fn both<T: EigScalar>(n: usize, a: &[T]) -> (Geev<T>, Vec<T::Complex>) {
    let full = geev(n, &mut a.to_vec(), true, true).expect("it converges");
    let only = geev(n, &mut a.to_vec(), false, false).expect("it converges");
    assert!(only.vl.is_empty() && only.vr.is_empty());
    (full, only.w)
}

fn largest<T: BlasScalar>(a: &[T]) -> f64 {
    a.iter().fold(0.0, |m, v| m.max(v.abs().to_f64()))
}

/// The eigenvectors of one eigenvalue: unique only if the others are far away.
#[track_caller]
fn compare_vectors<T: EigScalar>(
    rec: &Value,
    w: &[T::Complex],
    got: &[T::Complex],
    want: &[T::Complex],
    norm: f64,
    what: &str,
) {
    let n = w.len();
    let cosines = raw::vec::<f32>(&rec["s"]);
    for i in 0..n {
        let gap =
            (0..n).filter(|&j| j != i).map(|j| (w[i] - w[j]).abs().to_f64()).fold(norm, f64::min);
        let sensitivity = norm / gap / f64::from(cosines[i]);
        if sensitivity.is_nan() || sensitivity > 1e3 {
            continue;
        }
        let (got, want) = (&got[i * n..][..n], &want[i * n..][..n]);
        let limit = units::<T>(40 * n) * sensitivity;
        let distance = |sign: f64| {
            let sign = T::Complex::from_f64(sign);
            let d = got.iter().zip(want).map(|(&a, &b)| (a - b * sign).abs().to_f64());
            d.fold(0.0, f64::max)
        };
        // If two components are equally large, rounding decides which one is made real.
        let sizes: Vec<f64> = want.iter().map(|v| v.abs().to_f64()).collect();
        let max = sizes.iter().fold(0.0f64, |a, &b| a.max(b));
        let ties = sizes.iter().filter(|&&v| v > max * (1.0 - 1e-3)).count() > 1;
        if ties && (T::IS_COMPLEX || w[i].imag() != T::Real::ZERO) {
            continue;
        }
        // The signs depend on whether the QR algorithm sees convergence a step earlier or
        // later. Those of NumPy change with the kernels that OpenBLAS selects for the
        // CPU, for a few of these matrices. The file was made on a machine with fused
        // multiply-add; with it, all signs are the same in double precision.
        let mut d = distance(1.0);
        let same_signs = size_of::<T::Real>() == 8 && cpu::current() >= cpu::Level::V3;
        if !T::IS_COMPLEX && !same_signs {
            d = d.min(distance(-1.0));
        }
        assert!(d <= limit, "{what}: vector {i} is off by {d:e}, allowed is {limit:e}");
    }
}

fn listed<T: EigScalar + Raw>(rec: &Value)
where
    T::Complex: Raw,
{
    let n = size(&rec["n"]);
    let a = raw::vec::<T>(&rec["a"]);
    let what = format!("{} of order {n}, type {}", rec["name"], rec["type"]);
    let (full, only) = both(n, &a);
    let want = raw::vec::<T::Complex>(&rec["w"]);
    let norm = largest(&a);
    let limits = limits::<T>(rec, norm, 40 * n);
    let numpy_only =
        rec["only"].as_str().map_or_else(|| want.clone(), |_| raw::vec::<T::Complex>(&rec["only"]));
    match text(&rec["expect"]) {
        "bits" => {
            // Zeros may have another sign.
            assert_eq!(full.w, want, "{what}");
            assert_eq!(only, numpy_only, "{what}");
        }
        "order" => {
            for (got, want) in [(&full.w, &want), (&only, &numpy_only)] {
                for i in 0..n {
                    let d = (got[i] - want[i]).abs().to_f64();
                    assert!(d <= limits[i], "{what}: {got:?} instead of {want:?}");
                }
            }
        }
        _ => {
            assert_same_set(&full.w, &want, &limits, &what);
            assert_same_set(&only, &numpy_only, &limits, &what);
        }
    }
    if rec["vr"].is_string() && rec["expect"] != "set" {
        for (got, want) in [(full.left_vectors(), "vl"), (full.right_vectors(), "vr")] {
            let want = raw::vec::<T::Complex>(&rec[want]);
            compare_vectors::<T>(rec, &full.w, &got, &want, norm, &what);
        }
    }
}

fn generated<T: EigScalar>(op: &str, name: &str, n: usize) -> Vec<T> {
    let a = Dense::<T>::random(n, n, &mut Rng(n as u64));
    let r = |v: f64| T::from_f64(v);
    let a = match (op, name) {
        ("random", _) => a,
        (_, "hessenberg") => a.map(|i, j, v| {
            // As NumPy computes it: double precision, then rounded to the type.
            let part = |v: T::Real, d: f64| T::Real::from_f64_real(v.to_f64() / n as f64 + d);
            match () {
                _ if i > j + 1 => T::ZERO,
                _ if i == j + 1 => r(1.0),
                _ => T::from_parts(
                    part(v.real(), if i == j { (i % 7) as f64 } else { 0.0 }),
                    part(v.imag(), 0.0),
                ),
            }
        }),
        _ => a.map(|_, j, v| v * r(2f64.powi(-((j / 8) as i32)))),
    };
    (0..n * n).map(|p| a.at(p % n, p / n)).collect()
}

fn replay<T: EigScalar + Raw>(rec: &Value)
where
    T::Complex: Raw,
{
    let op = text(&rec["op"]);
    if op == "listed" {
        return listed::<T>(rec);
    }
    let n = size(&rec["n"]);
    if unoptimised() && n > 160 {
        // Left to the optimised test run: `cargo test --profile fastrel`.
        return;
    }
    let what = format!("{op} {} of order {n}, type {}", rec["name"], rec["type"]);
    let a = generated::<T>(op, rec["name"].as_str().unwrap_or(""), n);
    let (full, only) = both(n, &a);
    let limits =
        limits::<T>(rec, largest(&a) * (n as f64).sqrt(), 20 * (n as f64).sqrt() as usize + 40);
    let want = raw::vec::<T::Complex>(&rec["w"]);
    assert_same_set(&full.w, &want, &limits, &what);
    assert_same_set(&only, &want, &limits, &what);
}

fn run(ty: &str) {
    let mut count = 0;
    for rec in golden_records!("lapack_geev").iter().filter(|r| r["type"] == ty) {
        match ty {
            "s" => replay::<f32>(rec),
            "d" => replay::<f64>(rec),
            "c" => replay::<c64>(rec),
            _ => replay::<c128>(rec),
        }
        count += 1;
    }
    assert!(count > 200, "{count} records");
}

#[test]
fn single() {
    run("s");
}
#[test]
fn double() {
    run("d");
}
#[test]
fn complex_single() {
    run("c");
}
#[test]
fn complex_double() {
    run("z");
}
