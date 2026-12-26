//! Every routine against OpenBLAS, the BLAS inside of real NumPy
//! (`tools/golden/gen_blas.py`).

use std::collections::HashMap;

use rustynumpy_math::blas::cpu;
use rustynumpy_math::blas::{self, BlasScalar, Diag, RealScalar, Side, Trans, Uplo};
use rustynumpy_math::{c64, c128};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Ulp, Value};

use crate::support::*;

/// The operands shared by all records of a type.
struct Inputs<T> {
    m: usize,
    n: usize,
    k: usize,
    ld: usize,
    a: Vec<T>,
    b: Vec<T>,
    c: Vec<T>,
    t: Vec<T>,
    alpha: T,
    beta: T,
    x: Vec<T>,
    y: Vec<T>,
}

impl<T: Raw> Inputs<T> {
    fn new(v: &Value) -> Self {
        let size = |name: &str| v[name].as_u64().unwrap() as usize;
        Inputs {
            m: size("m"),
            n: size("n"),
            k: size("k"),
            ld: size("ld"),
            a: raw::vec(&v["a"]),
            b: raw::vec(&v["b"]),
            c: raw::vec(&v["c"]),
            t: raw::vec(&v["t"]),
            alpha: raw::one(&v["alpha"]),
            beta: raw::one(&v["beta"]),
            x: raw::vec(&v["x"]),
            y: raw::vec(&v["y"]),
        }
    }
}

fn trans(v: &Value) -> Trans {
    match v.as_str() {
        Some("N") => Trans::No,
        Some("T") => Trans::Trans,
        Some("C") => Trans::ConjTrans,
        _ => panic!("no transposition: {v}"),
    }
}
fn uplo(v: &Value) -> Uplo {
    match v.as_str() {
        Some("U") => Uplo::Upper,
        Some("L") => Uplo::Lower,
        _ => panic!("no triangle: {v}"),
    }
}
fn side(v: &Value) -> Side {
    match v.as_str() {
        Some("L") => Side::Left,
        Some("R") => Side::Right,
        _ => panic!("no side: {v}"),
    }
}
fn diag(v: &Value) -> Diag {
    match v.as_str() {
        Some("U") => Diag::Unit,
        Some("N") => Diag::NonUnit,
        _ => panic!("no kind of diagonal: {v}"),
    }
}

/// Replay one record. Returns the result, or `None` for another kind of record.
unsafe fn replay<T: BlasScalar>(rec: &Value, i: &Inputs<T>) -> Option<Vec<T>> {
    let (m, n, k) = (i.m, i.n, i.k);
    let ld = i.ld as isize;
    let (a, b, t) = (i.a.as_ptr(), i.b.as_ptr(), i.t.as_ptr());
    let (x, y) = (i.x.as_ptr(), i.y.as_ptr());
    let (alpha, beta) = (i.alpha, i.beta);
    let (ralpha, rbeta) = (alpha.real(), beta.real());
    // The routines work on copies of these; the leading part is the result.
    let (mut ra, mut rb, mut rc) = (i.a.clone(), i.b.clone(), i.c.clone());
    let (mut rx, mut ry) = (i.x.clone(), i.y.clone());
    let block = |v: &[T], rows: usize, cols: usize| -> Option<Vec<T>> {
        Some((0..rows * cols).map(|p| v[p % rows + p / rows * i.ld]).collect())
    };
    let start = |v: &[T], len: usize| Some(v[..len].to_vec());
    let op = rec["op"].as_str().unwrap();
    match op {
        "gemm" => {
            // Transposing exchanges the strides.
            let (ta, tb) = (trans(&rec["ta"]), trans(&rec["tb"]));
            let (rsa, csa) = if ta.is_transposed() { (ld, 1) } else { (1, ld) };
            let (rsb, csb) = if tb.is_transposed() { (ld, 1) } else { (1, ld) };
            let c = rc.as_mut_ptr();
            let (ca, cb) = (ta.is_conj(), tb.is_conj());
            blas::gemm(m, n, k, alpha, a, rsa, csa, ca, b, rsb, csb, cb, beta, c, 1, ld);
            block(&rc, m, n)
        }
        "gemv" => {
            let ta = trans(&rec["ta"]);
            blas::gemv(ta, m, n, alpha, a, 1, ld, x, 1, beta, ry.as_mut_ptr(), 1);
            start(&ry, if ta == Trans::No { m } else { n })
        }
        "ger" => {
            let conj = rec["conj"].as_bool().unwrap();
            blas::ger(m, n, alpha, x, 1, y, 1, conj, ra.as_mut_ptr(), 1, ld);
            block(&ra, m, n)
        }
        "hemv" | "symv" => {
            let f = if op == "hemv" { blas::hemv } else { blas::symv };
            f(uplo(&rec["uplo"]), m, alpha, a, 1, ld, x, 1, beta, ry.as_mut_ptr(), 1);
            start(&ry, m)
        }
        "her2" => {
            blas::her2(uplo(&rec["uplo"]), m, alpha, x, 1, y, 1, ra.as_mut_ptr(), 1, ld);
            block(&ra, m, m)
        }
        "herk" | "syrk" | "her2k" | "syr2k" => {
            let (uplo, ta, c) = (uplo(&rec["uplo"]), trans(&rec["ta"]), rc.as_mut_ptr());
            match op {
                // The real routines take any beta; ours of that name are generic.
                "herk" => blas::herk(uplo, ta, m, k, ralpha, a, 1, ld, rbeta, c, 1, ld),
                "syrk" => blas::syrk(uplo, ta, m, k, alpha, a, 1, ld, beta, c, 1, ld),
                "her2k" => blas::her2k(uplo, ta, m, k, alpha, a, 1, ld, b, 1, ld, rbeta, c, 1, ld),
                _ => blas::syr2k(uplo, ta, m, k, alpha, a, 1, ld, b, 1, ld, beta, c, 1, ld),
            }
            block(&rc, m, m)
        }
        "hemm" | "symm" => {
            let f = if op == "hemm" { blas::hemm } else { blas::symm };
            let (side, uplo, c) = (side(&rec["side"]), uplo(&rec["uplo"]), rc.as_mut_ptr());
            f(side, uplo, m, n, alpha, a, 1, ld, b, 1, ld, beta, c, 1, ld);
            block(&rc, m, n)
        }
        "trmv" | "trsv" => {
            let f = if op == "trmv" { blas::trmv } else { blas::trsv };
            let (uplo, ta, diag) = (uplo(&rec["uplo"]), trans(&rec["ta"]), diag(&rec["diag"]));
            f(uplo, ta, diag, m, t, 1, ld, rx.as_mut_ptr(), 1);
            start(&rx, m)
        }
        "trmm" | "trsm" => {
            let f = if op == "trmm" { blas::trmm } else { blas::trsm };
            let (uplo, ta, diag) = (uplo(&rec["uplo"]), trans(&rec["ta"]), diag(&rec["diag"]));
            f(side(&rec["side"]), uplo, ta, diag, m, n, alpha, t, 1, ld, rb.as_mut_ptr(), 1, ld);
            block(&rb, m, n)
        }
        "dot" => Some(vec![blas::dot(4, x, 2, rec["conj"].as_bool().unwrap(), y, 1)]),
        "axpy" => {
            blas::axpy(4, alpha, x, 2, ry.as_mut_ptr(), 1);
            start(&ry, 4)
        }
        "scal" => {
            blas::scal(i.ld, alpha, rx.as_mut_ptr(), 1);
            Some(rx)
        }
        "scal_real" => {
            blas::scal_real(i.ld, ralpha, rx.as_mut_ptr(), 1);
            Some(rx)
        }
        "rot" => {
            let r = T::Real::from_f64_real;
            blas::rot(i.ld, rx.as_mut_ptr(), 1, ry.as_mut_ptr(), 1, r(0.6), r(0.8));
            rx.append(&mut ry);
            Some(rx)
        }
        _ => None,
    }
}

fn check_type<T: BlasScalar + Raw>(code: &str, records: &[Value])
where
    T::Real: Raw,
{
    let mut checker = Checker::new(format!("blas {code}"));
    let mut inputs = None;
    let mut seen: HashMap<String, usize> = HashMap::new();
    for rec in records.iter().filter(|r| r["type"] == code && r["op"] != "special") {
        let op = rec["op"].as_str().unwrap();
        *seen.entry(op.to_string()).or_default() += 1;
        if op == "inputs" {
            inputs = Some(Inputs::<T>::new(rec));
            continue;
        }
        let i = inputs.as_ref().expect("inputs come first");
        let options = format!(
            "{op} side {} uplo {} trans {} {} diag {} conj {}",
            rec["side"], rec["uplo"], rec["ta"], rec["tb"], rec["diag"], rec["conj"]
        );
        // All numbers are of order one and sums have at most 8 terms.
        let limit = 40.0 * T::Real::EPSILON.to_f64();
        for level in levels() {
            cpu::with_level(level, || unsafe {
                if op == "iamax" {
                    let got = blas::iamax(i.ld, i.x.as_ptr(), 1) as i64;
                    checker.check(Some(got) == rec["out"].as_i64(), || format!("{options}: {got}"));
                    return;
                }
                if op == "asum" {
                    let got = blas::asum(i.ld, i.x.as_ptr(), 1);
                    let want: T::Real = raw::one(&rec["out"]);
                    let error = (got - want).abs().to_f64();
                    checker.check(error <= limit, || format!("{options}: {got} {want}"));
                    return;
                }
                let got = replay(rec, i).unwrap_or_else(|| panic!("unknown record {op}"));
                let want: Vec<T> = raw::vec(&rec["out"]);
                assert_eq!(got.len(), want.len(), "{options}");
                for (p, (&g, &w)) in got.iter().zip(&want).enumerate() {
                    let error = (g - w).abs().to_f64();
                    checker.check(error <= limit, || {
                        format!("{level:?} {options}: element {p} is {g:?} instead of {w:?}")
                    });
                }
            });
        }
    }
    let combinations = if T::IS_COMPLEX { 24 } else { 16 };
    assert_eq!((seen["trsm"], seen["trmm"]), (combinations, combinations));
    checker.finish();
}

#[test]
fn every_routine_agrees_with_openblas() {
    let records = golden_records!("blas");
    check_type::<f32>("s", &records);
    check_type::<f64>("d", &records);
    check_type::<c64>("c", &records);
    check_type::<c128>("z", &records);
}

/// `numpy.matmul`, `dot` and `vdot` with inf and NaN, for every memory layout.
fn check_special<T: BlasScalar + Raw>(code: &str, records: &[Value]) {
    let mut count = 0;
    for rec in records.iter().filter(|r| r["op"] == "special" && r["type"] == code) {
        count += 1;
        let [m, n, k] = ["m", "n", "k"].map(|name| rec[name].as_u64().unwrap() as usize);
        // The records are in C order.
        let grid = |name: &str, rows: usize, cols: usize| {
            let v: Vec<T> = raw::vec(&rec[name]);
            assert_eq!(v.len(), rows * cols);
            Grid::new(rows, cols, |i, j| v[i * cols + j])
        };
        let (a, b, x, y) = (grid("a", m, k), grid("b", k, n), grid("x", k, 1), grid("y", k, 1));
        let (ab, ax) = (grid("ab", m, n), grid("ax", m, 1));
        let products = [(false, grid("dot", 1, 1)), (true, grid("vdot", 1, 1))];
        let (sx, sy) = (stored_vector(&x, 1), stored_vector(&y, 1));
        let what = |name: &str, layout| format!("{name} {code} {m}x{n}x{k} {layout:?}");
        for level in levels() {
            cpu::with_level(level, || unsafe {
                for (conj, want) in &products {
                    let got = blas::dot(k, sx.ptr(), 1, *conj, sy.ptr(), 1);
                    let got = Grid::new(1, 1, |_, _| got);
                    assert_same(&got, want, || what("dot", Layout::Columns(0)));
                }
                for layout in LAYOUTS {
                    let (sa, sb) = (Stored::new(&a, layout), Stored::new(&b, layout));
                    let (pa, rsa, csa) = (sa.ptr(), sa.rs, sa.cs);
                    let mut out = stored_vector(&Grid::nan(m, 1), 1);
                    let (one, zero, p) = (T::ONE, T::ZERO, out.ptr_mut());
                    blas::gemv(Trans::No, m, k, one, pa, rsa, csa, sx.ptr(), 1, zero, p, 1);
                    assert_same(&out.load(), &ax, || what("gemv", layout));
                    let mut out = Stored::new(&Grid::nan(m, n), layout);
                    let (rsc, csc, p) = (out.rs, out.cs, out.ptr_mut());
                    let (pb, rsb, csb) = (sb.ptr(), sb.rs, sb.cs);
                    blas::gemm(
                        m, n, k, one, pa, rsa, csa, false, pb, rsb, csb, false, zero, p, rsc, csc,
                    );
                    assert_same(&out.load(), &ab, || what("gemm", layout));
                }
            });
        }
    }
    assert!(count > 0);
}

#[test]
fn inf_and_nan_as_in_numpy() {
    let records = golden_records!("blas");
    check_special::<f32>("s", &records);
    check_special::<f64>("d", &records);
    check_special::<c64>("c", &records);
    check_special::<c128>("z", &records);
}

fn check_norms<T: RealScalar + Raw + Ulp>(records: &[Value], limit: u64) {
    let mut checker = Checker::new(format!("nrm2 {}", T::CODE));
    let mine = records.iter().filter(|r| r["op"] == "nrm2" && r["type"] == T::CODE);
    for rec in mine {
        let x: Vec<T> = raw::vec(&rec["x"]);
        let want: T = raw::one(&rec["out"]);
        let spread: Vec<T> = x.iter().flat_map(|&v| [v, T::NAN]).collect();
        for level in levels() {
            cpu::with_level(level, || unsafe {
                for (p, inc) in [(x.as_ptr(), 1), (spread.as_ptr(), 2)] {
                    let got = blas::nrm2(x.len(), p, inc);
                    checker.check(got.ulps(want) <= limit, || {
                        format!("{level:?} n {}: {got:?} instead of {want:?}", x.len())
                    });
                }
            });
        }
    }
    checker.finish();
}

/// Against `math.hypot`, from the smallest to the largest numbers. The rounding
/// errors of up to 65 squares stay within one unit in the last place.
#[test]
fn norms_over_the_whole_range() {
    let records = golden_records!("blas");
    check_norms::<f32>(&records, 1);
    check_norms::<f64>(&records, 1);
}
