//! `lapack::util` against the LAPACK inside of real NumPy
//! (`tools/golden/gen_lapack_util.py`).

use rustynumpy_linalg::lapack::util::*;
use rustynumpy_math::blas::{BlasScalar, RealScalar, Uplo, Vector};
use rustynumpy_math::{c64, c128};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Ulp, Value};

use crate::support::*;

fn records(op: &str, letter: &str) -> Vec<Value> {
    let mut all = golden_records!("lapack_util");
    all.retain(|r| r["op"] == op && r["type"] == letter);
    assert!(!all.is_empty(), "no records of {op} for {letter}");
    all
}

/// Replay a function of real numbers: `f` maps `N` arguments to `M` results.
///
/// The functions do the same operations as the library, so that the results are
/// exact, except where compilers may have used fused operations.
fn numbers<R: RealScalar + Raw + Ulp, const N: usize, const M: usize>(
    letter: &str,
    op: &str,
    limit: u64,
    f: impl Fn([R; N]) -> [R; M],
) {
    let mut checker = Checker::new(format!("{op} {letter}"));
    for rec in records(op, letter) {
        let (args, want): (Vec<R>, Vec<R>) = (raw::vec(&rec["x"]), raw::vec(&rec["out"]));
        assert_eq!(args.len() / N, want.len() / M);
        for (args, want) in args.as_chunks::<N>().0.iter().zip(want.as_chunks::<M>().0) {
            let got = f(*args);
            for i in 0..M {
                let ulps = if got[i] == want[i] { 0 } else { got[i].ulps(want[i]) };
                checker.check(ulps <= limit, || {
                    format!("{op}{args:?}: result {i} is {got:?} instead of {want:?}")
                });
            }
        }
    }
    checker.finish();
}

fn scalar_functions<R: RealScalar + Raw + Ulp>(letter: &str) {
    numbers::<R, 2, 1>(letter, "lapy2", 0, |[x, y]| [lapy2(x, y)]);
    numbers::<R, 3, 1>(letter, "lapy3", 0, |[x, y, z]| [lapy3(x, y, z)]);
    numbers::<R, 4, 2>(letter, "ladiv", 0, |[a, b, c, d]| ladiv_parts(a, b, c, d).into());
    numbers::<R, 2, 3>(letter, "lartg", 0, |[f, g]| lartg(f, g).into());
    numbers::<R, 3, 2>(letter, "las2", 0, |[f, g, h]| las2(f, g, h).into());
    numbers::<R, 3, 6>(letter, "lasv2", 0, |[f, g, h]| {
        let s = lasv2(f, g, h);
        [s.ssmin, s.ssmax, s.snr, s.csr, s.snl, s.csl]
    });
    numbers::<R, 3, 2>(letter, "lae2", 0, |[a, b, c]| lae2(a, b, c).into());
    numbers::<R, 3, 4>(letter, "laev2", 0, |[a, b, c]| laev2(a, b, c).into());
    for rec in records("lamch", letter) {
        let want = |name: &str| raw::one::<R>(&rec[name]);
        let n = |v: i32| R::from_f64_real(v as f64);
        assert_eq!(eps::<R>(), want("eps"));
        assert_eq!(prec::<R>(), want("prec"));
        assert_eq!(safmin::<R>(), want("safmin"));
        assert_eq!(base::<R>(), want("base"));
        assert_eq!(R::MAX, want("max"));
        let ints = [(R::DIGITS, "digits"), (R::MIN_EXP, "min_exp"), (R::MAX_EXP, "max_exp")];
        for (v, name) in ints {
            assert_eq!(n(v), want(name), "{name}");
        }
    }
    let (mut small, mut large) = (safmin::<R>(), R::ONE / safmin::<R>());
    labad(&mut small, &mut large);
    assert_eq!((small, large), (safmin(), R::ONE / safmin()));
}

#[test]
fn functions_of_numbers() {
    scalar_functions::<f32>("s");
    scalar_functions::<f64>("d");
}

fn complex_rotations<T: BlasScalar + Raw>(letter: &str)
where
    T::Real: Raw + Ulp,
{
    let mut checker = Checker::new(format!("lartg {letter}"));
    for rec in records("lartg", letter) {
        let x: Vec<T> = raw::vec(&rec["x"]);
        let c: Vec<T::Real> = raw::vec(&rec["c"]);
        let (s, r): (Vec<T>, Vec<T>) = (raw::vec(&rec["s"]), raw::vec(&rec["r"]));
        for i in 0..c.len() {
            let (f, g) = (x[2 * i], x[2 * i + 1]);
            let (gc, gs, gr) = lartg(f, g);
            let pairs = [
                (gc, c[i]),
                (gs.real(), s[i].real()),
                (gs.imag(), s[i].imag()),
                (gr.real(), r[i].real()),
                (gr.imag(), r[i].imag()),
            ];
            let same = pairs.iter().all(|&(a, b)| a == b || a.ulps(b) == 0);
            checker.check(same, || {
                format!("lartg({f}, {g}) = {:?}, not {:?}", (gc, gs, gr), (c[i], s[i], r[i]))
            });
        }
    }
    checker.finish();
}

#[test]
fn rotations_of_complex_numbers() {
    complex_rotations::<c64>("c");
    complex_rotations::<c128>("z");
}

#[test]
fn block_sizes_are_those_of_the_library() {
    let rec = golden_records!("lapack_util").into_iter().find(|r| r["op"] == "ilaenv").unwrap();
    let mine = [
        ("QRF", block::QRF),
        ("QRF_CROSSOVER", block::QRF_CROSSOVER),
        ("ORG", block::ORG),
        ("ORG_CROSSOVER", block::ORG_CROSSOVER),
        ("ORM", block::ORM),
        ("HRD", block::HRD),
        ("HRD_CROSSOVER", block::HRD_CROSSOVER),
        ("BRD", block::BRD),
        ("BRD_CROSSOVER", block::BRD_CROSSOVER),
        ("TRD", block::TRD),
        ("TRD_CROSSOVER", block::TRD_CROSSOVER),
        ("QRF_MIN", block::MIN),
        ("SMALL_PROBLEM", block::SMALL_PROBLEM),
    ];
    for (name, value) in mine {
        assert_eq!(size(&rec[name]), value, "{name}");
    }
    assert_eq!([1, 10, 25].map(block::svd_crossover), [1, 16, 40]);
}

fn norm_kind(v: &Value) -> Norm {
    match text(v) {
        "M" => Norm::Max,
        "O" => Norm::One,
        "I" => Norm::Inf,
        "F" => Norm::Fro,
        other => panic!("no norm: {other}"),
    }
}

/// Equal, or finite and close.
fn near<R: RealScalar>(got: R, want: R, limit: f64) -> bool {
    let (g, w) = (got.to_f64(), want.to_f64());
    g == w || (g.is_nan() && w.is_nan()) || (g - w).abs() <= limit * w.abs()
}

fn norms<T: BlasScalar + Raw>(letter: &str)
where
    T::Real: Raw,
{
    let names: &[&str] =
        if T::IS_COMPLEX { &["lange", "lansy", "lanhe"] } else { &["lange", "lansy"] };
    for &name in names {
        let mut checker = Checker::new(format!("{name} {letter}"));
        for rec in records(name, letter) {
            let a = Dense::<T>::golden(size(&rec["m"]), size(&rec["n"]), &rec["a"]);
            let (kind, want) = (norm_kind(&rec["kind"]), raw::one::<T::Real>(&rec["out"]));
            // SAFETY: the views belong to `a`.
            let got = |a: &Dense<T>, flip: bool| unsafe {
                let part = || if flip { uplo(&rec["uplo"]).flipped() } else { uplo(&rec["uplo"]) };
                match name {
                    "lange" => lange(kind, a.view()),
                    "lansy" => lansy(kind, part(), a.view()),
                    _ => lanhe(kind, part(), a.view()),
                }
            };
            // The library adds in another order.
            let limit = units::<T>(4);
            checker.check(near(got(&a, false), want, limit), || {
                format!("{name} {kind:?} {}: {} instead of {want}", rec["uplo"], got(&a, false))
            });
            if name != "lange" {
                // The other triangle is not read: this would give a NaN.
                let nan = T::from_real(T::Real::NAN);
                let upper = uplo(&rec["uplo"]) == Uplo::Upper;
                let half = a.map(|i, j, v| if i == j || (i < j) == upper { v } else { nan });
                checker.check(near(got(&half, false), want, limit), || format!("{name} reads all"));
                checker.check(near(got(&a.t(), true), want, limit), || format!("{name} flipped"));
            }
        }
        checker.finish();
    }
    let mut checker = Checker::new(format!("lassq {letter}"));
    for rec in records("lassq", letter) {
        let mut a: Vec<T> = raw::vec(&rec["a"]);
        let start: Vec<T::Real> = raw::vec(&rec["start"]);
        // SAFETY: the vector covers the slice.
        let (scale, sumsq) = unsafe { lassq(Vector::from_slice(&mut a), start[0], start[1]) };
        let (got, want) = (scale * sumsq.sqrt(), raw::one::<T::Real>(&rec["out"]));
        checker.check(near(got, want, units::<T>(4)), || format!("{got} instead of {want}"));
    }
    checker.finish();
}

#[test]
fn norms_of_matrices() {
    for_each_letter!(norms);
}

/// Bitwise, but NaNs and zeros are equal.
#[track_caller]
fn assert_equal<T: BlasScalar>(got: &Dense<T>, want: &Dense<T>, what: &Value) {
    got.check_padding();
    for j in 0..got.cols {
        for i in 0..got.rows {
            let (g, w) = (got.at(i, j), want.at(i, j));
            let same = |a: T::Real, b: T::Real| a == b || (a.is_nan() && b.is_nan());
            assert!(
                same(g.real(), w.real()) && same(g.imag(), w.imag()),
                "({i}, {j}) is {g:?} instead of {w:?}: {what}"
            );
        }
    }
}

/// The changed matrix and the expected one.
fn replay<T: BlasScalar + Raw>(rec: &Value, f: impl FnOnce(&mut Dense<T>)) -> (Dense<T>, Dense<T>) {
    let (m, n) = (size(&rec["m"]), size(&rec["n"]));
    let mut a = Dense::golden(m, n, &rec["a"]);
    f(&mut a);
    (a, Dense::golden(m, n, &rec["out"]))
}

fn moving<T: BlasScalar + Raw>(letter: &str)
where
    T::Real: Raw,
{
    let part = |v: &Value| if text(v) == "A" { None } else { Some(uplo(v)) };
    // SAFETY, for all blocks below: the views belong to matrices that are alive
    // and different.
    for rec in records("lascl", letter) {
        let kind = match text(&rec["kind"]) {
            "G" => Kind::General,
            "L" => Kind::Lower,
            "U" => Kind::Upper,
            _ => Kind::Hessenberg,
        };
        let (cfrom, cto) = (raw::one(&rec["cfrom"]), raw::one(&rec["cto"]));
        let (got, want) = replay::<T>(&rec, |a| unsafe { lascl(kind, cfrom, cto, a.mat()) });
        assert_equal(&got, &want, &rec);
    }
    for rec in records("laset", letter) {
        let (off, diag) = (raw::one(&rec["off"]), raw::one(&rec["diag"]));
        let (got, want) =
            replay::<T>(&rec, |a| unsafe { laset(part(&rec["uplo"]), off, diag, a.mat()) });
        assert_equal(&got, &want, &rec);
    }
    for rec in records("lacpy", letter) {
        let (got, want) = replay::<T>(&rec, |a| {
            let mut b = Dense::golden(a.rows, a.cols, &rec["b"]);
            unsafe { lacpy(part(&rec["uplo"]), a.mat(), b.mat()) };
            *a = b;
        });
        assert_equal(&got, &want, &rec);
    }
    for rec in records("laswp", letter) {
        let (first, ipiv) = (size(&rec["first"]), sizes(&rec["ipiv"]));
        let (got, want) =
            replay::<T>(&rec, |a| unsafe { laswp(a.mat(), first, &ipiv, direct(&rec["direct"])) });
        assert_equal(&got, &want, &rec);
    }
    for rec in records("ila", letter) {
        let a = Dense::<T>::golden(size(&rec["m"]), size(&rec["n"]), &rec["a"]);
        let (rows, cols) = (size(&rec["rows"]), size(&rec["cols"]));
        unsafe {
            assert_eq!((ilalr(a.view()), ilalc(a.view())), (rows, cols), "{rec}");
            assert_eq!((ilalc(a.view().t()), ilalr(a.view().t())), (rows, cols), "{rec}");
        }
    }
    for rec in records("lasr", letter) {
        let pivot = match text(&rec["pivot"]) {
            "V" => Pivot::Variable,
            "T" => Pivot::Top,
            _ => Pivot::Bottom,
        };
        let (c, s): (Vec<T::Real>, Vec<T::Real>) = (raw::vec(&rec["c"]), raw::vec(&rec["s"]));
        let (side, direct) = (side(&rec["side"]), direct(&rec["direct"]));
        let (got, want) =
            replay::<T>(&rec, |a| unsafe { lasr(side, pivot, direct, &c, &s, a.mat()) });
        // Our BLAS has fused operations.
        assert_near(&got, &want, units::<T>(8), || rec.to_string());
    }
    if T::IS_COMPLEX {
        for rec in records("rot", letter) {
            let (c, s): (T::Real, T) = (raw::one(&rec["c"]), raw::one(&rec["s"]));
            let (got, want) = replay::<T>(&rec, |a| unsafe {
                let a = a.mat();
                rot(a.col(0), a.col(1), c, s)
            });
            assert_near(&got, &want, units::<T>(4), || rec.to_string());
        }
        for rec in records("lacgv", letter) {
            let (got, want) = replay::<T>(&rec, |a| unsafe { lacgv(a.mat().col(0)) });
            assert_equal(&got, &want, &rec);
        }
    }
}

#[test]
fn copying_scaling_and_exchanging() {
    for_each_letter!(moving);
}

fn lists<R: RealScalar + Raw>(letter: &str) {
    let mut checker = Checker::new(format!("lanst {letter}"));
    for rec in records("lanst", letter) {
        let (d, e): (Vec<R>, Vec<R>) = (raw::vec(&rec["d"]), raw::vec(&rec["e"]));
        let (got, want): (R, R) = (lanst(norm_kind(&rec["kind"]), &d, &e), raw::one(&rec["out"]));
        checker.check(near(got, want, units::<R>(4)), || format!("{got} instead of {want}: {rec}"));
    }
    checker.finish();
    for rec in records("lasrt", letter) {
        let mut x: Vec<R> = raw::vec(&rec["x"]);
        lasrt(text(&rec["order"]) == "D", &mut x);
        // As text, so that NaN and the sign of zero count.
        assert_eq!(format!("{x:?}"), format!("{:?}", raw::vec::<R>(&rec["out"])));
    }
    for rec in records("lamrg", letter) {
        let x: Vec<R> = raw::vec(&rec["x"]);
        let mut index = vec![usize::MAX; x.len()];
        let [up1, up2] = ["up1", "up2"].map(|k| rec[k].as_bool().unwrap());
        lamrg(size(&rec["n1"]), &x, up1, up2, &mut index);
        assert_eq!(index, sizes(&rec["index"]), "{rec}");
    }
}

#[test]
fn sorting_and_merging() {
    lists::<f32>("s");
    lists::<f64>("d");
}
