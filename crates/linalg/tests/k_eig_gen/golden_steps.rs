//! The steps of the solver against the LAPACK inside of real NumPy
//! (`tools/golden/gen_lapack_eig_steps.py`).

use std::collections::BTreeMap;

use rustynumpy_linalg::lapack::eig_general::*;
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Trans};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::support::*;

fn records(op: &str) -> Vec<Value> {
    let mut records = golden_records!("lapack_eig_steps");
    records.retain(|r| text(&r["op"]) == op);
    assert!(!records.is_empty(), "no records of {op}");
    records
}

fn letter<T: BlasScalar>() -> &'static str {
    match (T::IS_COMPLEX, size_of::<T::Real>()) {
        (false, 4) => "s",
        (false, _) => "d",
        (true, 4) => "c",
        (true, _) => "z",
    }
}

/// Call the function for each record of `op` with the type of the record.
macro_rules! replay {
    ($op:expr, $f:ident: $($t:ty),*) => {
        for rec in records($op) {
            let mut done = false;
            $(if text(&rec["type"]) == letter::<$t>() {
                $f::<$t>(&rec);
                done = true;
            })*
            assert!(done, "{}", describe(&rec));
        }
    };
    ($op:expr, $f:ident) => {
        replay!($op, $f: f32, f64, rustynumpy_math::c64, rustynumpy_math::c128)
    };
}

/// The options of a record without the numbers.
fn describe(rec: &Value) -> String {
    let mut rec = rec.clone();
    rec.as_object_mut().unwrap().retain(|_, v| {
        v.as_str().is_none_or(|v| v.len() < 20) && v.as_array().is_none_or(|v| v.len() < 5)
    });
    rec.to_string()
}

fn dense<T: BlasScalar + Raw>(rec: &Value, name: &str, m: usize, n: usize) -> Dense<T> {
    Dense::golden(m, n, &rec[name])
}

/// Equal up to `n` rounding errors of the largest element.
#[track_caller]
fn near<T: BlasScalar>(got: &Dense<T>, want: &Dense<T>, n: usize, rec: &Value) {
    let limit = units::<T>(n) * want.max();
    assert_near(got, want, limit, || describe(rec));
}

#[track_caller]
fn near_slice<T: BlasScalar>(got: &[T], want: &[T], n: usize, rec: &Value) {
    let dense = |v: &[T]| Dense::from_columns(v.len(), 1, v);
    near(&dense(got), &dense(want), n, rec);
}

/// Equal numbers; zeros of either sign and all NaNs are the same.
#[track_caller]
fn same<R: RealScalar>(got: &[R], want: &[R], what: impl Fn() -> String) {
    let equal = |a: &R, b: &R| a == b || (a.is_nan() && b.is_nan());
    assert!(
        got.len() == want.len() && got.iter().zip(want).all(|(a, b)| equal(a, b)),
        "{}: {got:?} instead of {want:?}",
        what()
    );
}

#[test]
fn lanv2_bits() {
    fn check<R: RealScalar + Raw>(rec: &Value) {
        let (input, out) = (raw::vec::<R>(&rec["in"]), raw::vec::<R>(&rec["out"]));
        for (v, want) in input.chunks(4).zip(out.chunks(10)) {
            let s = lanv2(v[0], v[1], v[2], v[3]);
            let [[a, b], [c, d]] = s.t;
            let got = [a, b, c, d, s.rt1.0, s.rt1.1, s.rt2.0, s.rt2.1, s.cs, s.sn];
            same(&got, want, || format!("lanv2 of {v:?}"));
        }
    }
    replay!("lanv2", check: f32, f64);
}

#[test]
fn laln2_bits() {
    fn check<R: RealScalar + Raw>(rec: &Value) {
        let (input, out) = (raw::vec::<R>(&rec["in"]), raw::vec::<R>(&rec["out"]));
        let info = raw::vec::<u8>(&rec["info"]);
        let (trans, complex) = (rec["trans"] == true, rec["complex"] == true);
        let na = size(&rec["na"]);
        for ((v, want), info) in input.chunks(11).zip(out.chunks(6)).zip(info) {
            let smin = v[0].abs() * R::EPSILON;
            let a = [v[1], v[2], v[3], v[4]];
            let mut b = [[v[5], v[6]], [v[7], v[8]]];
            let s = laln2(trans, na, complex, smin, a, b, v[9], v[10]);
            let what = || format!("{} of {v:?}", describe(rec));
            let columns = 1 + usize::from(complex);
            for p in 0..columns {
                same(&s.x[p][..na], &want[2 * p..2 * p + na], what);
            }
            same(&[s.scale, s.xnorm], &want[4..], what);
            assert_eq!(s.perturbed, info != 0, "{}", what());
            // What is not used does not matter.
            if na == 1 {
                (b[0][1], b[1][1]) = (R::NAN, R::NAN);
            }
            if !complex {
                b[1] = [R::NAN; 2];
            }
            let wi = if complex { v[10] } else { R::NAN };
            assert_eq!(s, laln2(trans, na, complex, smin, a, b, v[9], wi), "{}", what());
        }
    }
    replay!("laln2", check: f32, f64);
}

#[test]
fn lasy2_bits() {
    fn check<R: RealScalar + Raw>(rec: &Value) {
        let (input, out) = (raw::vec::<R>(&rec["in"]), raw::vec::<R>(&rec["out"]));
        let info = raw::vec::<u8>(&rec["info"]);
        let (n1, n2) = (size(&rec["n1"]), size(&rec["n2"]));
        for ((v, want), info) in input.chunks(12).zip(out.chunks(6)).zip(info) {
            // From columns to rows.
            let matrix = |p: usize| [[v[p], v[p + 2]], [v[p + 1], v[p + 3]]];
            let (x, scale, xnorm, perturbed) = lasy2(n1, n2, matrix(0), matrix(4), matrix(8));
            let what = || format!("{} of {v:?}", describe(rec));
            for i in 0..n1 {
                for j in 0..n2 {
                    same(&[x[i][j]], &[want[i + 2 * j]], what);
                }
            }
            same(&[scale, xnorm], &want[4..], what);
            assert_eq!(perturbed, info != 0, "{}", what());
        }
    }
    replay!("lasy2", check: f32, f64);
}

fn parts<T: BlasScalar>(v: &[T]) -> Vec<T::Real> {
    v.iter().flat_map(|v| [v.real(), v.imag()]).collect()
}

#[test]
fn laqr1_bits() {
    fn check<T: EigScalar + Raw>(rec: &Value)
    where
        T::Complex: Raw,
    {
        let n = size(&rec["n"]);
        let (mut h, s) = (raw::vec::<T>(&rec["h"]), raw::vec::<T::Complex>(&rec["s"]));
        let want = raw::vec::<T>(&rec["v"]);
        for ((h, s), want) in h.chunks_mut(n * n).zip(s.chunks(2)).zip(want.chunks(n)) {
            let mut v = vec![T::ONE; n];
            // SAFETY: the view belongs to a buffer of n * n elements.
            unsafe { laqr1(Mat::from_slice(h, n, n, n), s[0], s[1], &mut v) };
            same(&parts(&v), &parts(want), || format!("{} of {h:?} {s:?}", describe(rec)));
        }
    }
    replay!("laqr1", check);
}

#[test]
fn tuning_parameters() {
    for rec in records("iparmq") {
        let values = sizes(&rec["values"]);
        for (n, value) in sizes(&rec["n"]).into_iter().zip(values) {
            let got = match size(&rec["spec"]) {
                12 => NMIN,
                13 => window_order(n),
                14 => NIBBLE,
                15 => shift_count(n),
                // Reflectors are accumulated, in whichever way, for all sizes that get here.
                _ if n < 150 => continue,
                _ => {
                    assert!(value > 0);
                    continue;
                }
            };
            assert_eq!(got, value, "{} for {n}", rec["spec"]);
        }
    }
}

/// Both the matrix and the transformation have to be those of LAPACK: which eigenvalues are
/// isolated first decides about their order in `numpy.linalg.eigvals`.
#[test]
fn balancing() {
    fn check<T: EigScalar + Raw>(rec: &Value)
    where
        T::Real: Raw,
    {
        let n = size(&rec["n"]);
        let job = text(&rec["job"]);
        let mut a = dense::<T>(rec, "a", n, n);
        let (permute, scale) = ("PB".contains(job), "SB".contains(job));
        // SAFETY: the views belong to different live matrices.
        unsafe {
            let b = gebal(permute, scale, a.mat());
            assert_eq!(
                (b.ilo + 1, b.ihi),
                (size(&rec["ilo"]), size(&rec["ihi"])),
                "{}",
                describe(rec)
            );
            a.check_padding();
            assert_eq!(a.distance(&dense(rec, "out", n, n)), 0.0, "{}", describe(rec));
            // LAPACK stores the numbers of rows and the factors in the same array.
            let combined: Vec<T::Real> = (0..n)
                .map(|i| {
                    if (b.ilo..b.ihi).contains(&i) {
                        assert_eq!(b.exchanged[i], i);
                        b.scale[i]
                    } else {
                        assert_eq!(b.scale[i], T::Real::ONE);
                        T::Real::from_usize(b.exchanged[i] + 1)
                    }
                })
                .collect();
            same(&combined, &raw::vec(&rec["scale"]), || describe(rec));
            for (side, v, x) in [(Side::Left, "vL", "xL"), (Side::Right, "vR", "xR")] {
                let mut v = dense::<T>(rec, v, n, 1);
                gebak(&b, side, v.mat());
                near(&v, &dense(rec, x, n, 1), 1, rec);
            }
        }
    }
    replay!("gebal", check);
}

#[test]
fn hessenberg_form() {
    fn check<T: EigScalar + Raw>(rec: &Value) {
        let n = size(&rec["n"]);
        let (ilo, ihi) = (size(&rec["ilo"]) - 1, size(&rec["ihi"]));
        // SAFETY: the views belong to different live matrices.
        unsafe {
            for unblocked in [false, true] {
                let mut a = dense::<T>(rec, "a", n, n);
                let mut tau = vec![T::ZERO; n - 1];
                if unblocked {
                    gehd2(a.mat(), ilo, ihi, &mut tau, &mut Vec::new());
                } else {
                    gehrd(a.mat(), ilo, ihi, &mut tau);
                }
                near(&a, &dense(rec, "h", n, n), 8 * n, rec);
                near_slice(&tau, &raw::vec(&rec["tau"]), 8 * n, rec);
                for p in rec["products"].as_array().unwrap() {
                    let side = side(&p["side"]);
                    let (rows, cols) = if side == Side::Left { (n, 2) } else { (2, n) };
                    let mut c = dense::<T>(p, "c", rows, cols);
                    ormhr(side, trans(&p["trans"]), ilo, ihi, a.mat(), &tau, c.mat());
                    near(&c, &dense(p, "out", rows, cols), 8 * n, rec);
                }
                orghr(a.mat(), ilo, ihi, &tau);
                near(&a, &dense(rec, "q", n, n), 8 * n, rec);
            }
        }
    }
    replay!("gehrd", check);
}

#[test]
#[cfg_attr(miri, ignore = "large matrices")]
fn hessenberg_form_with_blocks() {
    fn check<T: EigScalar + Raw>(rec: &Value) {
        let n = size(&rec["n"]);
        let (ilo, ihi) = (size(&rec["ilo"]) - 1, size(&rec["ihi"]));
        let zero = |i: usize, j: usize| i > j && (j < ilo || i >= ihi);
        let mut a = Dense::<T>::random(n, n, &mut Rng(n as u64));
        a = a.map(|i, j, v| if zero(i, j) { T::ZERO } else { v });
        let mut tau = vec![T::ZERO; n - 1];
        // SAFETY: the view belongs to a live matrix.
        unsafe { gehrd(a.mat(), ilo, ihi, &mut tau) };
        a.check_padding();
        // Errors grow with each reflector.
        let limit = 40 * n;
        let diagonal: Vec<T> = (0..n).map(|i| a.at(i, i)).collect();
        let sub: Vec<T> = (1..n).map(|i| a.at(i, i - 1)).collect();
        near_slice(&diagonal, &raw::vec(&rec["diagonal"]), limit, rec);
        near_slice(&sub, &raw::vec(&rec["sub"]), limit, rec);
        near_slice(&tau, &raw::vec(&rec["tau"]), limit, rec);
    }
    replay!("gehrd large", check);
}

#[test]
fn hessenberg_panel() {
    fn check<T: EigScalar + Raw>(rec: &Value) {
        let (n, k, nb) = (size(&rec["n"]), size(&rec["k"]), size(&rec["nb"]));
        let mut a = dense::<T>(rec, "a", n, n - k + 1);
        let mut tau = vec![T::ZERO; nb];
        let (mut t, mut y) = (Dense::zeros(nb, nb), Dense::zeros(n, nb));
        // SAFETY: the views belong to different live matrices.
        unsafe { lahr2(k, a.mat(), &mut tau, t.mat(), y.mat()) };
        near(&a, &dense(rec, "out", n, n - k + 1), 8 * n, rec);
        near_slice(&tau, &raw::vec(&rec["tau"]), 8 * n, rec);
        near(&t.upper(), &dense(rec, "t", nb, nb), 8 * n, rec);
        near(&y, &dense(rec, "y", n, nb), 8 * n, rec);
    }
    replay!("lahr2", check);
}

#[test]
fn reordering() {
    fn check<T: EigScalar + Raw>(rec: &Value) {
        let n = size(&rec["n"]);
        let (ifst, ilst) = (size(&rec["ifst"]) - 1, size(&rec["ilst"]) - 1);
        let (mut t, mut q) = (dense::<T>(rec, "t", n, n), Dense::eye(n, n));
        // SAFETY: the views belong to different live matrices.
        let got = unsafe { trexc(t.mat(), Some(q.mat()), ifst, ilst) };
        let want = (size(&rec["first"]), size(&rec["last"]), size(&rec["info"]));
        assert_eq!((got.0 + 1, got.1 + 1, got.2), want, "{}", describe(rec));
        // The blocks are not far apart, which amplifies rounding errors.
        near(&t, &dense(rec, "out", n, n), 100 * n, rec);
        near(&q, &dense(rec, "q", n, n), 100 * n, rec);
        let mut t = dense::<T>(rec, "t", n, n);
        // SAFETY: as above.
        assert_eq!(got, unsafe { trexc(t.mat(), None, ifst, ilst) });
        near(&t, &dense(rec, "out", n, n), 100 * n, rec);
    }
    replay!("trexc", check);
}

#[test]
fn exchange_of_blocks() {
    fn check<R: RealScalar + Raw + EigScalar>(rec: &Value) {
        let (n, n1, n2) = (size(&rec["n"]), size(&rec["n1"]), size(&rec["n2"]));
        let (mut t, mut q) = (dense::<R>(rec, "t", n, n), Dense::eye(n, n));
        // SAFETY: the views belong to different live matrices.
        let info = unsafe { laexc(t.mat(), Some(q.mat()), 1, n1, n2) };
        assert_eq!(info, size(&rec["info"]), "{}", describe(rec));
        let (want_t, want_q) = (dense(rec, "out", n, n), dense(rec, "q", n, n));
        near(&t, &want_t, 200, rec);
        near(&q, &want_q, 200, rec);
    }
    replay!("laexc", check: f32, f64);
}

#[test]
fn schur_form() {
    fn check<T: EigScalar + Raw>(rec: &Value)
    where
        T::Complex: Raw,
    {
        let n = size(&rec["n"]);
        let (ilo, ihi) = (size(&rec["ilo"]) - 1, size(&rec["ihi"]));
        let wantt = rec["schur"] == true;
        let a = dense::<T>(rec, "h", n, n);
        let mut h = a.clone();
        let mut z = Dense::eye(n, n);
        let mut w = vec![T::Complex::ZERO; n];
        // SAFETY: the views belong to different live matrices.
        let info = unsafe {
            let zview = wantt.then(|| z.mat());
            if text(&rec["op"]) == "hseqr" {
                hseqr(wantt, h.mat(), ilo, ihi, &mut w, zview)
            } else {
                lahqr(wantt, h.mat(), ilo, ihi, &mut w, zview)
            }
        };
        assert_eq!(info, 0, "{}", describe(rec));
        h.check_padding();
        // The eigenvalues of these matrices are not very sensitive.
        let limit = 20 * n;
        near_slice(&w, &raw::vec(&rec["w"]), limit, rec);
        if wantt {
            near(&h, &dense(rec, "t", n, n), limit, rec);
            near(&z, &dense(rec, "z", n, n), limit, rec);
            near(&z.times(&h).times(&z.h()), &a, 10 * n, rec);
        }
    }
    replay!("hseqr", check);
    replay!("lahqr", check);
}

#[test]
fn eigenvectors_of_triangular_matrices() {
    fn check<T: EigScalar + Raw>(rec: &Value) {
        let (n, m) = (size(&rec["n"]), size(&rec["m"]));
        let selected: Vec<bool> =
            raw::vec::<u8>(&rec["select"]).into_iter().map(|v| v != 0).collect();
        let select = match text(&rec["how"]) {
            "A" => Select::All,
            "B" => Select::BackTransform,
            _ => Select::Some(&selected),
        };
        let start = || {
            if select == Select::BackTransform {
                dense::<T>(rec, "q", n, n)
            } else {
                Dense::zeros(n, n)
            }
        };
        let (mut left, mut right) = (start(), start());
        let mut t = dense::<T>(rec, "t", n, n);
        let wants = |side: &str| (text(&rec["side"]) == side) || rec["side"] == "B";
        // SAFETY: the views belong to different live matrices.
        let count = unsafe {
            let (l, r) = (wants("L").then(|| left.mat()), wants("R").then(|| right.mat()));
            trevc(select, t.mat(), l, r)
        };
        assert_eq!(count, m, "{}", describe(rec));
        assert_eq!(t.distance(&dense(rec, "t", n, n)), 0.0);
        for (side, v, name) in [("L", &left, "vl"), ("R", &right, "vr")] {
            v.check_padding();
            if wants(side) {
                near(&v.sub(0, 0, n, m), &dense(rec, name, n, m), 100 * n, rec);
            }
        }
    }
    replay!("trevc", check);
}

#[test]
fn triangular_systems_without_overflow() {
    fn check<T: EigScalar + Raw>(rec: &Value)
    where
        T::Real: Raw,
    {
        let n = size(&rec["n"]);
        let a = dense::<T>(rec, "a", n, n);
        let (uplo, trans, diag) = (uplo(&rec["uplo"]), trans(&rec["trans"]), diag(&rec["diag"]));
        let want = raw::vec::<T>(&rec["x"]);
        let want_scale = raw::one::<T::Real>(&rec["scale"]);
        let norms = raw::vec::<T::Real>(&rec["cnorm"]);
        let mut cnorm = vec![T::Real::ZERO; n];
        for have_norms in [false, true] {
            let mut x = dense::<T>(rec, "b", n, 1);
            // SAFETY: the views belong to different live matrices.
            let scale = unsafe {
                latrs(uplo, trans, diag, a.view(), x.mat().col(0), &mut cnorm, have_norms)
            };
            let x: Vec<T> = (0..n).map(|i| x.at(i, 0)).collect();
            near_slice(&cnorm, &norms, 8, rec);
            near_slice(&[scale], &[want_scale], 100, rec);
            assert!(x.iter().all(|v| v.is_finite()), "{}: {x:?}", describe(rec));
            near_slice(&x, &want, 1000, rec);
        }
        // With conjugation only, which Fortran lacks: the transposed matrix has the
        // triangle on the other side.
        if trans == Trans::ConjTrans {
            let mut x = dense::<T>(rec, "b", n, 1);
            let (t, mut cnorm) = (a.t(), vec![T::Real::ZERO; n]);
            // SAFETY: as above.
            let scale = unsafe {
                let x = x.mat().col(0);
                latrs(uplo.flipped(), Trans::Conj, diag, t.view(), x, &mut cnorm, false)
            };
            let x: Vec<T> = (0..n).map(|i| x.at(i, 0)).collect();
            assert!(x.iter().all(|v| v.is_finite()), "{}: {x:?}", describe(rec));
            // Of a singular system any solution will do.
            if scale == want_scale && scale != T::Real::ZERO {
                near_slice(&x, &want, 1000, rec);
            }
        }
    }
    replay!("latrs", check: rustynumpy_math::c64, rustynumpy_math::c128);
}

/// Nothing in the file is left out.
#[test]
fn all_records_are_used() {
    let mut counts = BTreeMap::new();
    for rec in golden_records!("lapack_eig_steps") {
        *counts.entry(text(&rec["op"]).to_string()).or_insert(0) += 1;
    }
    let known = [
        "gebal",
        "gehrd",
        "gehrd large",
        "hseqr",
        "iparmq",
        "laexc",
        "lahqr",
        "lahr2",
        "laln2",
        "lanv2",
        "laqr1",
        "lasy2",
        "latrs",
        "trevc",
        "trexc",
    ];
    assert_eq!(counts.keys().map(String::as_str).collect::<Vec<_>>(), known);
}
