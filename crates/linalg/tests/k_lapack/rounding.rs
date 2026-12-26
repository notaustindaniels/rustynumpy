//! Results that agree with the LAPACK inside of real NumPy to the last bit, also for
//! numbers that are not finite (`tools/golden/gen_lapack_rounding.py`).

use rustynumpy_linalg::lapack::factor::{getrf, potrf};
use rustynumpy_linalg::lapack::util::*;
use rustynumpy_math::blas::cpu::{self, Level};
use rustynumpy_math::blas::{BlasScalar, RealScalar, Uplo, Vector};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Value};

use crate::support::*;

fn records(op: &str, letter: &str) -> Vec<Value> {
    let mut all = golden_records!("lapack_rounding");
    all.retain(|r| r["op"] == op && r["type"] == letter);
    assert!(!all.is_empty(), "no records of {op} for {letter}");
    all
}

/// Equal, or both NaN.
fn same_real<R: RealScalar>(a: R, b: R) -> bool {
    a == b || (a.is_nan() && b.is_nan())
}

fn same<T: BlasScalar>(a: &[T], b: &[T]) -> bool {
    let equal = |(a, b): (&T, &T)| same_real(a.real(), b.real()) && same_real(a.imag(), b.imag());
    a.len() == b.len() && a.iter().zip(b).all(equal)
}

fn function<R: RealScalar + Raw, const N: usize, const M: usize>(
    letter: &str,
    op: &str,
    f: impl Fn([R; N]) -> [R; M],
) {
    let mut checker = Checker::new(format!("{op} {letter}"));
    for rec in records(op, letter) {
        let (args, want): (Vec<R>, Vec<R>) = (raw::vec(&rec["x"]), raw::vec(&rec["out"]));
        assert_eq!(args.len() / N, want.len() / M);
        for (args, want) in args.as_chunks::<N>().0.iter().zip(want.as_chunks::<M>().0) {
            let got = f(*args);
            checker.check(same(&got, want), || format!("{args:?}: {got:?} instead of {want:?}"));
        }
    }
    checker.finish();
}

fn functions<R: RealScalar + Raw>(letter: &str) {
    function::<R, 4, 2>(letter, "ladiv", |[a, b, c, d]| ladiv_parts(a, b, c, d).into());
    function::<R, 2, 3>(letter, "lartg", |[f, g]| lartg(f, g).into());
    function::<R, 3, 2>(letter, "las2", |[f, g, h]| las2(f, g, h).into());
    function::<R, 3, 6>(letter, "lasv2", |[f, g, h]| {
        let s = lasv2(f, g, h);
        [s.ssmin, s.ssmax, s.snr, s.csr, s.snl, s.csl]
    });
    function::<R, 3, 2>(letter, "lae2", |[a, b, c]| lae2(a, b, c).into());
    function::<R, 3, 4>(letter, "laev2", |[a, b, c]| laev2(a, b, c).into());
}

#[test]
fn functions_of_numbers_that_are_not_finite() {
    functions::<f32>("s");
    functions::<f64>("d");
}

fn scaling<T: BlasScalar + Raw>(letter: &str)
where
    T::Real: Raw,
{
    let mut checker = Checker::new(format!("lascl {letter}"));
    for rec in records("lascl", letter) {
        let a: Vec<T> = raw::vec(&rec["a"]);
        let (cfrom, cto): (T::Real, T::Real) = (raw::one(&rec["cfrom"]), raw::one(&rec["cto"]));
        let mut got = Dense::from_columns(a.len(), 1, &a);
        // SAFETY: the view belongs to `got`.
        unsafe { lascl(Kind::General, cfrom, cto, got.mat()) };
        let want = raw::vec::<T>(&rec["out"]);
        for (i, want) in want.into_iter().enumerate() {
            let (a, got) = (a[i], got.at(i, 0));
            checker.check(same(&[got], &[want]), || {
                format!("{a:?} * {cto:?} / {cfrom:?} is {got:?} instead of {want:?}")
            });
        }
    }
    checker.finish();
}

#[test]
fn scaling_of_numbers_that_are_not_finite() {
    for_each_letter!(scaling);
}

fn squares<T: BlasScalar + Raw>(letter: &str)
where
    T::Real: Raw,
{
    let mut checker = Checker::new(format!("lassq {letter}"));
    for rec in records("lassq", letter) {
        let mut a: Vec<T> = raw::vec(&rec["a"]);
        let (start, want): (Vec<T::Real>, Vec<T::Real>) =
            (raw::vec(&rec["start"]), raw::vec(&rec["out"]));
        // SAFETY: the vector covers the slice.
        let got = unsafe { lassq(Vector::from_slice(&mut a), start[0], start[1]) };
        checker.check(same(&[got.0, got.1], &want), || {
            format!("{a:?} from {start:?}: {got:?} instead of {want:?}")
        });
    }
    for rec in records("lange", letter) {
        let a = Dense::<T>::golden(size(&rec["m"]), size(&rec["n"]), &rec["a"]);
        // SAFETY: the view belongs to `a`.
        let got = unsafe { lange(Norm::Fro, a.view()) };
        let want: T::Real = raw::one(&rec["out"]);
        checker.check(got == want, || format!("norm {got} instead of {want}"));
    }
    checker.finish();
}

#[test]
fn sums_of_squares() {
    for_each_letter!(squares);
}

/// The records for the instruction set in use: OpenBLAS rounds differently for each.
fn level() -> &'static str {
    match cpu::current() {
        Level::V4 => "v4",
        Level::V3 => "v3",
        _ => "base",
    }
}

fn factors<T: BlasScalar + Raw>(letter: &str) {
    let mut checker = Checker::new(format!("factors {letter}"));
    for op in ["getrf", "potrf"] {
        for rec in records(op, letter).iter().filter(|r| r["level"] == level()) {
            let n = size(&rec["n"]);
            let mut a = Dense::<T>::golden(n, n, &rec["a"]);
            let want = Dense::<T>::golden(n, n, &rec["out"]);
            let mut ipiv = vec![0; n];
            // SAFETY: the view belongs to `a`.
            let info = unsafe {
                match op {
                    "getrf" => getrf(a.mat(), &mut ipiv),
                    _ => potrf(Uplo::Lower, a.mat()),
                }
            };
            a.check_padding();
            let row = |a: &Dense<T>, i: usize| (0..n).map(|j| a.at(i, j)).collect::<Vec<_>>();
            let equal = (0..n).all(|i| same(&row(&a, i), &row(&want, i)));
            let pivots = op == "potrf" || ipiv == sizes(&rec["ipiv"]);
            checker.check(equal && pivots && info == size(&rec["info"]), || {
                format!("{op}: info {info}, {ipiv:?}, {a:?} instead of {want:?}: {rec}")
            });
        }
    }
    checker.finish();
}

/// Whether a matrix is singular or not positive definite depends on each rounding error,
/// and NumPy raises LinAlgError accordingly.
#[test]
fn small_factors_are_exact() {
    for_each_letter!(factors);
}
