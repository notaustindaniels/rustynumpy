//! NumPy's own complex functions, which take the place of those a C library lacks. On the
//! machines where the tests usually run nothing else calls them.

use num_complex::Complex;
use rustynumpy_math::cmath::fallback;
use rustynumpy_math::fpe::FpFlags;
use rustynumpy_math::real::Float;
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use super::common::*;

type Unary<F> = fn(Complex<F>) -> Complex<F>;

fn unary<F: Float>(op: &str) -> Unary<F> {
    match op {
        "cexp" => fallback::cexp,
        "clog" => fallback::clog,
        "csqrt" => fallback::csqrt,
        "ccos" => fallback::ccos,
        "csin" => fallback::csin,
        "ctan" => fallback::ctan,
        "ccosh" => fallback::ccosh,
        "csinh" => fallback::csinh,
        "ctanh" => fallback::ctanh,
        "cacos" => fallback::cacos,
        "casin" => fallback::casin,
        "catan" => fallback::catan,
        "cacosh" => fallback::cacosh,
        "casinh" => fallback::casinh,
        "catanh" => fallback::catanh,
        _ => panic!("unknown function {op}"),
    }
}

/// How far the functions here may be from those of another C library, for finite numbers.
enum Bound {
    /// Units in the last place of each part.
    Ulps(u64),
    /// Multiples of the precision, relative to the magnitude of the result.
    Relative(f64),
}

/// The largest differences to glibc among two million random arguments, half of each type, are at
/// most the given ones.
fn bound<F: Float>(op: &str, a: Complex<F>, b: Option<Complex<F>>) -> Option<Bound> {
    Some(match op {
        "exp" | "exp2" | "sqrt" => Bound::Ulps(2),
        "sin" | "cos" | "sinh" | "cosh" => Bound::Ulps(3),
        // Other formulas are used for these.
        "tan" | "tanh" => Bound::Ulps(7),
        "asin" | "acos" | "atan" | "asinh" | "acosh" | "atanh" => Bound::Ulps(6),
        // Less accurate where one part is close to 0, that is for numbers around the unit circle.
        // For the other bases both parts are multiplied by a constant afterwards.
        "log" => Bound::Relative(2.0),
        "log2" | "log10" => Bound::Relative(3.0),
        // The errors of the logarithm are multiplied by the exponent.
        "pow" => {
            let wide = |z: Complex<F>| Complex::new(z.re.to_f64(), z.im.to_f64());
            Bound::Relative(16.0 * (1.0 + (wide(a).ln() * wide(b.unwrap())).norm()))
        }
        _ => return None,
    })
}

/// True if NumPy's own functions differ from a good C library for these finite arguments by more
/// than rounding.
fn is_inaccurate<F: Float>(op: &str, z: Complex<F>) -> bool {
    let zero = F::from(0.0);
    // For `c128` the limit from which on the exponential is scaled is too large by log(2).
    let overflows = |x: F| {
        let x = x.fabs();
        F::MANT_DIG == 53 && x > F::c_log(F::MAX) && x.to_f64() < 710.4758600739439
    };
    match op {
        "exp" if overflows(z.re) => true,
        "exp2" if overflows(z.re * F::LN_2) => true,
        "sinh" | "cosh" => overflows(z.re),
        "sin" | "cos" => overflows(z.im),
        // Infinity times 0 where the angle is 0.
        "exp" => z.re > F::c_log(F::MAX) * F::from(2.0) && z.im == zero,
        "exp2" => z.re * F::LN_2 > F::c_log(F::MAX) * F::from(2.0) && z.im == zero,
        // Half of the imaginary part, or the root of a subnormal number that lost its digits.
        "sqrt" => {
            let larger = if z.re.fabs() > z.im.fabs() { z.re.fabs() } else { z.im.fabs() };
            larger > F::MAX / F::from(2.5) || larger < F::MIN_POSITIVE
        }
        _ => false,
    }
}

/// Compares the results of functions that are not from NumPy's C library with the record of NumPy.
/// Returns false if `record` is about a function that is computed in the same way everywhere.
///
/// What the standard leaves open is not compared: for arguments that are not finite the sign of
/// zeros and infinities next to a NaN, whether a part is NaN at all if the other one is, and all
/// errors; UNDERFLOW, which some libraries report for exact subnormal results as well.
pub fn check_other_library<F: Generated + Float>(
    c: &mut Checker,
    record: &Value,
    args: &[(Complex<F>, Option<Complex<F>>)],
    (results, flags): &(Vec<Complex<F>>, Vec<FpFlags>),
) -> bool
where
    Complex<F>: Number,
{
    let op = record["op"].as_str().unwrap();
    let expected = raw::vec::<Complex<F>>(&record["r"]);
    let expected_flags = raw::vec::<u8>(&record["flags"]);
    for (i, &(a, b)) in args.iter().enumerate() {
        let Some(bound) = bound(op, a, b) else { return false };
        let (r, e) = (results[i], expected[i]);
        let finite = |z: Complex<F>| F::isfinite(z.re) && F::isfinite(z.im);
        if !finite(a) || b.is_some_and(|b| !finite(b)) {
            let has_nan = |z: Complex<F>| F::isnan(z.re) || F::isnan(z.im);
            let same = r.distance(e) <= libm_ulps() || has_nan(r) && has_nan(e);
            // C99 allows zeros of any sign for the exponential of -inf with an angle that is not
            // finite, and any result for such powers.
            let open = op == "pow" || op == "exp" && r == e;
            c.check(same || open, || format!("{op}({a:?}) = {r:?}, NumPy {e:?}"));
            continue;
        }
        if is_inaccurate(op, a) {
            continue;
        }
        let same = r.distance(e) == 0
            || match bound {
                Bound::Ulps(n) => r.distance(e) <= n + libm_ulps(),
                Bound::Relative(n) => {
                    let n = (n + libm_ulps() as f64) * F::EPSILON.to_f64();
                    let part = |r: F, e: F| r.to_f64() - e.to_f64();
                    let difference = part(r.re, e.re).hypot(part(r.im, e.im));
                    difference <= n * e.re.to_f64().hypot(e.im.to_f64())
                }
            };
        c.check(same, || {
            format!("{op}({a:?}, {b:?}) = {r:?}, NumPy {e:?} ({} ULP)", r.distance(e))
        });
        let mask = FpFlags::ALL.difference(FpFlags::UNDERFLOW).bits();
        let (f, e) = (flags[i].bits() & mask, expected_flags[i] & mask);
        c.check(f == e || !HARDWARE_FLAGS, || {
            format!("{op}({a:?}, {b:?}) raised {f}, NumPy {e}: {r:?}")
        });
    }
    true
}

/// Compares with what NumPy computed by means of glibc.
fn check_roughly<F: Generated + Float>(topic: &str)
where
    Complex<F>: Number,
{
    let mut c = Checker::new(topic);
    let mut args = Vec::new();
    for record in &golden_records!(topic) {
        let op = record["op"].as_str().unwrap();
        if op == "input" {
            args = raw::vec(&record["x"]).into_iter().map(|z| (z, None)).collect();
        } else if op == "input2" {
            let y = raw::vec(&record["y"]).into_iter().map(Some);
            args = raw::vec(&record["x"]).into_iter().zip(y).collect();
        } else if op == "pow" {
            let r = run(args.iter().copied(), |(a, b)| fallback::npy_cpow(a, b.unwrap()));
            check_other_library::<F>(&mut c, record, &args, &r);
        } else if record["kind"].is_null() && UNARY.contains(&op) {
            let f = unary::<F>(&format!("c{op}"));
            let r = run(args.iter().copied(), |(z, _)| f(z));
            assert!(check_other_library(&mut c, record, &args, &r));
        }
    }
    c.finish();
}

const UNARY: [&str; 15] = [
    "exp", "log", "sqrt", "cos", "sin", "tan", "cosh", "sinh", "tanh", "acos", "asin", "atan",
    "acosh", "asinh", "atanh",
];

#[test]
fn close_to_glibc_c64() {
    check_roughly::<f32>("math_complex_c8");
}

#[test]
fn close_to_glibc_c128() {
    check_roughly::<f64>("math_complex_c16");
}

/// Compares bits and errors with NumPy's C code, compiled with the same C library.
fn check_exactly<F: Generated + Float>(topic: &str, numpy_topic: &str)
where
    Complex<F>: Number,
{
    if libm_ulps() > 0 {
        return;
    }
    let numpy = golden_records!(numpy_topic);
    let input = |op: &str, key: &str| -> Vec<Complex<F>> {
        raw::vec(&numpy.iter().find(|r| r["op"].as_str() == Some(op)).unwrap()[key])
    };
    let mut c = Checker::new(topic);
    let mut edges = Vec::new();
    for record in &golden_records!(topic) {
        if record["op"].as_str() == Some("input") {
            edges = raw::vec::<Complex<F>>(&record["x"]);
            continue;
        }
        let (op, kind) = (record["op"].as_str().unwrap(), record["kind"].as_str().unwrap());
        let args: Vec<(Complex<F>, Complex<F>)> = if kind == "numpy" {
            let (x, y) = if op == "cpow" {
                (input("input2", "x"), input("input2", "y"))
            } else {
                (input("input", "x"), input("input", "x"))
            };
            x.into_iter().zip(y).collect()
        } else if kind == "edges" {
            edges.iter().copied().zip(edges.iter().rev().copied()).collect()
        } else {
            let part = |i: u64| bulk::<F>(kind, 61 + i, 4096);
            let (a, b, x, y) = (part(0), part(1), part(2), part(3));
            (0..4096).map(|i| (Complex::new(a[i], b[i]), Complex::new(x[i], y[i]))).collect()
        };
        if op == "cpow" {
            check_exact(&mut c, record, args, |(a, b)| fallback::npy_cpow(a, b));
        } else {
            let f = unary::<F>(op);
            check_exact(&mut c, record, args, |(z, _)| f(z));
        }
    }
    c.finish();
}

#[test]
fn same_bits_as_c_code_c64() {
    check_exactly::<f32>("cmath_fallback_c8", "math_complex_c8");
}

#[test]
fn same_bits_as_c_code_c128() {
    check_exactly::<f64>("cmath_fallback_c16", "math_complex_c16");
}
