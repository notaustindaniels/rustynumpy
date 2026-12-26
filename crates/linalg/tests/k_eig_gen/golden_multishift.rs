//! The QR algorithm for large matrices, and the signs of zeros, against the LAPACK inside of
//! real NumPy (`tools/golden/gen_lapack_multishift.py`).

use rustynumpy_linalg::lapack::eig_general::*;
use rustynumpy_math::blas::{BlasScalar, RealScalar, scal};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Raw, Value};

use crate::support::*;

/// Call the function with each record of `op` of the type.
fn each(op: &str, letter: &str, mut f: impl FnMut(&Value, &str)) {
    let mut count = 0;
    for rec in golden_records!("lapack_multishift") {
        if text(&rec["op"]) == op && text(&rec["type"]) == letter {
            let numbers = ["n", "nw", "ktop", "kbot", "seed", "kind", "routine", "wantt"];
            let options = numbers.map(|k| rec[k].to_string()).join(" ");
            f(&rec, &format!("{op} {letter} {options}"));
            count += 1;
        }
    }
    assert!(count > 0, "no records of {op} {letter}");
}

/// The matrix `seeded` of the generator makes.
fn seeded<T: BlasScalar>(rec: &Value, seed: u64, kind: &str) -> Dense<T> {
    let n = size(&rec["n"]);
    let power = |k: isize| T::Real::from_f64_real(2f64.powi(k as i32));
    Dense::random(n, n, &mut Rng(seed)).map(|i, j, v: T| match kind {
        "plain" => v,
        "diagonal" if i == j => v + T::from_real(T::Real::from_f64_real(i as f64)),
        "diagonal" => v,
        "falling" => v.scale(power(-(j as isize / 4))),
        "rising" => v.scale(power((j as isize - n as isize).div_euclid(4))),
        _ => panic!("no such kind: {kind}"),
    })
}

fn hessenberg<T: BlasScalar>(a: &Dense<T>) -> Dense<T> {
    a.map(|i, j, v| if i > j + 1 { T::ZERO } else { v })
}

#[test]
fn sweeps() {
    fn run<T: EigScalar + Raw>(letter: &str)
    where
        T::Complex: Raw,
    {
        each("laqr5", letter, |rec, what| {
            let [n, ktop, kbot] = ["n", "ktop", "kbot"].map(|k| size(&rec[k]));
            let mut h = hessenberg(&seeded::<T>(rec, n as u64, "plain"));
            for i in [ktop, kbot] {
                if 0 < i && i < n {
                    h.set(i, i - 1, T::ZERO);
                }
            }
            let mut z = Dense::eye(n, n);
            let mut s = raw::vec::<T::Complex>(&rec["s"]);
            unsafe { laqr5(rec["wantt"] == true, h.mat(), ktop, kbot, &mut s, Some(z.mat())) };
            for (got, name) in [(&h, "h"), (&z, "z")] {
                let want = Dense::golden(n, n, &rec[name]);
                assert_near(got, &want, units::<T>(20000) * want.max(), || {
                    format!("{what} {name}")
                });
            }
        });
    }
    for_each_letter!(run);
}

#[test]
fn deflations() {
    fn run<T: EigScalar>(letter: &str) {
        each("laqr3", letter, |rec, what| {
            let n = size(&rec["n"]);
            let mut h = hessenberg(&seeded::<T>(rec, n as u64, text(&rec["kind"])));
            let (mut z, mut w) = (Dense::eye(n, n), vec![T::Complex::ZERO; n]);
            let nw = size(&rec["nw"]);
            let got = unsafe { laqr3(true, h.mat(), 0, n, nw, Some(z.mat()), &mut w, true) };
            assert_eq!(got, (size(&rec["shifts"]), size(&rec["deflated"])), "{what}");
        });
    }
    for_each_letter!(run);
}

/// The matrices are such that rounding does not change the order.
#[test]
fn order_of_eigenvalues() {
    fn run<T: EigScalar>(letter: &str)
    where
        T::Complex: Raw,
    {
        each("order", letter, |rec, what| {
            let n = size(&rec["n"]);
            let a = seeded::<T>(rec, size(&rec["seed"]) as u64, text(&rec["kind"]));
            let (mut h, mut z) = (hessenberg(&a), Dense::eye(n, n));
            let mut w = vec![T::Complex::ZERO; n];
            match text(&rec["routine"]) {
                "laqr0" => {
                    let info = unsafe { laqr0(true, h.mat(), 0, n, &mut w, Some(z.mat()), true) };
                    assert_eq!(info, 0, "{what}");
                }
                "hseqr" => {
                    let info = unsafe { hseqr(true, h.mat(), 0, n, &mut w, Some(z.mat())) };
                    assert_eq!(info, 0, "{what}");
                }
                "geev" => {
                    let mut a: Vec<T> = (0..n * n).map(|k| a.at(k % n, k / n)).collect();
                    w = geev(n, &mut a, false, false).expect("converges").w;
                }
                other => panic!("no such routine: {other}"),
            }
            let want = Dense::<T::Complex>::golden(n, 1, &rec["w"]);
            let limit = T::Real::EPSILON.to_f64().powf(0.4) * want.max();
            assert_near(&Dense::from_columns(n, 1, &w), &want, limit, || what.into());
        });
    }
    for_each_letter!(run);
}

/// A zero of the wrong sign makes a reflector, and then a column of `z`, change its sign.
#[test]
fn sparse_complex_matrices() {
    fn run<T: EigScalar + Raw>(letter: &str) {
        each("sparse", letter, |rec, what| {
            let n = size(&rec["n"]);
            let [h, t, z] = ["h", "t", "z"].map(|k| raw::vec::<T>(&rec[k]));
            for ((h, t), z) in h.chunks(n * n).zip(t.chunks(n * n)).zip(z.chunks(n * n)) {
                let input = Dense::from_columns(n, n, h);
                let (mut form, mut vectors) = (input.clone(), Dense::eye(n, n));
                let mut w = vec![T::Complex::ZERO; n];
                unsafe { lahqr(true, form.mat(), 0, n, &mut w, Some(vectors.mat())) };
                for (got, want) in [(form.upper(), t), (vectors, z)] {
                    let want = Dense::from_columns(n, n, want);
                    let limit = T::Real::EPSILON.to_f64().sqrt() * 4.0;
                    assert_near(&got, &want, limit, || format!("{what} {input:?}"));
                }
            }
        });
    }
    run::<rustynumpy_math::c64>("c");
    run::<rustynumpy_math::c128>("z");
}

#[test]
fn signs_of_scaled_zeros() {
    fn run<T: BlasScalar + Raw>(letter: &str) {
        each("scal", letter, |rec, what| {
            let (n, inc) = (size(&rec["n"]), size(&rec["inc"]) as isize);
            let alpha = raw::vec::<T>(&rec["alpha"])[0];
            let input = raw::vec::<T>(&rec["x"]);
            let mut x = input.clone();
            unsafe { scal(n, alpha, x.as_mut_ptr(), inc) };
            // `Debug` shows the signs.
            let want = raw::vec::<T>(&rec["y"]);
            assert_eq!(format!("{x:?}"), format!("{want:?}"), "{what} {alpha:?} * {input:?}");
        });
    }
    run::<rustynumpy_math::c64>("c");
    run::<rustynumpy_math::c128>("z");
}
