use std::hint::black_box;

use num_complex::Complex;
use rustynumpy_math::cmath;
use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::real::{self, Float};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use super::common::*;

type Unary<F> = fn(Complex<F>) -> Complex<F>;

fn unary<F: Float>(op: &str) -> Option<Unary<F>> {
    Some(match op {
        "exp" => cmath::cexp,
        "exp2" => cmath::cexp2,
        "expm1" => cmath::cexpm1,
        "log" => cmath::clog,
        "log2" => cmath::clog2,
        "log10" => cmath::clog10,
        "log1p" => cmath::clog1p,
        "sqrt" => cmath::csqrt,
        "sin" => cmath::csin,
        "cos" => cmath::ccos,
        "tan" => cmath::ctan,
        "sinh" => cmath::csinh,
        "cosh" => cmath::ccosh,
        "tanh" => cmath::ctanh,
        "asin" => cmath::casin,
        "acos" => cmath::cacos,
        "atan" => cmath::catan,
        "asinh" => cmath::casinh,
        "acosh" => cmath::cacosh,
        "atanh" => cmath::catanh,
        "sign" => cmath::sign,
        "rint" => cmath::rint,
        "square" => cmath::square,
        "reciprocal" => cmath::reciprocal,
        "conjugate" => cmath::conjugate,
        "negative" => cmath::negative,
        _ => return None,
    })
}

/// The functions are the same formulas as in glibc, but for the inverse ones: those are
/// from msun, NumPy's own fallback, and differ from glibc in the last bits.
fn ulps(op: &str) -> u64 {
    match op {
        "asin" | "acos" | "atan" | "asinh" | "acosh" | "atanh" => 4 + libm_ulps(),
        _ => libm_ulps(),
    }
}

fn check_all<F: Generated + Float>(topic: &str)
where
    Complex<F>: Number,
{
    let mut c = Checker::new(topic);
    let (mut z, mut ab, mut loops) = (Vec::new(), Vec::new(), (Vec::new(), Vec::new()));
    for record in &golden_records!(topic) {
        let op = record["op"].as_str().unwrap();
        if op == "input" {
            z = raw::vec::<Complex<F>>(&record["x"]);
        } else if op == "input2" {
            let (x, y) = (raw::vec(&record["x"]), raw::vec(&record["y"]));
            ab = x.into_iter().zip(y).collect::<Vec<(Complex<F>, Complex<F>)>>();
        } else if op == "loop input" {
            let (x, y) = (raw::vec(&record["x"]), raw::vec(&record["y"]));
            loops = (x, y);
        } else if op == "loop" {
            check_loop(&mut c, record, &loops.0, &loops.1);
        } else if let Some(kind) = record["kind"].as_str() {
            check_arithmetic::<F>(&mut c, record, op, kind);
        } else if op == "abs" || op == "arg" {
            let f = if op == "abs" { cmath::cabs } else { cmath::carg };
            let r = run(z.iter().copied(), f);
            check_close(&mut c, record, "r", &z, &r, libm_ulps(), FpFlags::ALL);
        } else {
            let (args, r): (Vec<Vec<Complex<F>>>, _) = if op == "pow" {
                let r = run(ab.iter().copied(), |(a, b)| cmath::cpow(a, b));
                (ab.iter().map(|&(a, b)| vec![a, b]).collect(), r)
            } else {
                let r = run(z.iter().copied(), unary::<F>(op).expect(op));
                (z.iter().map(|&z| vec![z]).collect(), r)
            };
            let args: Vec<_> = args.iter().map(|a| (a[0], a.get(1).copied())).collect();
            check_close(&mut c, record, "r", &args, &r, ulps(op), FpFlags::ALL);
        }
    }
    c.finish();
}

/// Loops raise the errors of their elements and no others. In optimised builds this shows whether
/// the compiler may use vector instructions, whose unused lanes can raise errors.
fn check_loop<F: Float>(c: &mut Checker, record: &Value, x: &[Complex<F>], y: &[Complex<F>]) {
    if !HARDWARE_FLAGS {
        return;
    }
    let expected = raw::vec::<u8>(&record["flags"]);
    let name = record["name"].as_str().unwrap();
    let zero = Complex::new(F::from(0.0), F::from(0.0));
    for len in [1, 2, 3, 5, 8, 11] {
        let mut out = vec![zero; len];
        for ((x, y), e) in x.chunks(len).zip(y.chunks(len)).zip(expected.chunks(len)) {
            let (x, y, out) = (black_box(x), black_box(y), black_box(&mut out[..x.len()]));
            // The functions are named here so that they are inlined into the loops.
            macro_rules! raised {
                ($f:path) => {
                    fpe::with(|| x.iter().zip(y).zip(out).for_each(|((x, y), o)| *o = $f(*x, *y))).1
                };
            }
            let flags = match name {
                "add" => raised!(cmath::add),
                "subtract" => raised!(cmath::subtract),
                "multiply" => raised!(cmath::multiply),
                _ => panic!("unknown operation {name}"),
            };
            let e = FpFlags::from_bits_truncate(e.iter().fold(0, |a, b| a | b));
            c.check(flags == e, || format!("{name}({x:?}, {y:?}) raised {flags:?}, NumPy {e:?}"));
        }
    }
}

fn check_arithmetic<F: Generated + Float>(c: &mut Checker, record: &Value, op: &str, kind: &str)
where
    Complex<F>: Number,
{
    let args: Vec<(Complex<F>, Complex<F>)> = if kind == "special" {
        let v = special::<F>();
        let grid: Vec<_> =
            v.iter().flat_map(|&a| v.iter().map(move |&b| Complex::new(a, b))).collect();
        grid.iter().flat_map(|&a| grid.iter().map(move |&b| (a, b))).collect()
    } else {
        let part = |i: u64| bulk::<F>(kind, 51 + i, 8192);
        let (a, b, x, y) = (part(0), part(1), part(2), part(3));
        (0..8192).map(|i| (Complex::new(a[i], b[i]), Complex::new(x[i], y[i]))).collect()
    };
    let first = args.iter().take(8192).map(|a| a.0);
    if op == "absolute" {
        return check_exact(c, record, first, cmath::absolute);
    }
    if let Some(f) = unary::<F>(op) {
        return check_exact(c, record, first, f);
    }
    let f: fn(Complex<F>, Complex<F>) -> Complex<F> = match op {
        "add" => cmath::add,
        "subtract" => cmath::subtract,
        "multiply" => cmath::multiply,
        "divide" => cmath::divide,
        "maximum" => cmath::maximum,
        "minimum" => cmath::minimum,
        "fmax" => cmath::fmax,
        "fmin" => cmath::fmin,
        _ => {
            let f: fn(Complex<F>, Complex<F>) -> bool = match op {
                "eq" => cmath::eq,
                "ne" => cmath::ne,
                "lt" => cmath::lt,
                "le" => cmath::le,
                "gt" => cmath::gt,
                "ge" => cmath::ge,
                _ => panic!("unknown operation {op}"),
            };
            return check_exact(c, record, args, |(a, b)| f(a, b));
        }
    };
    check_exact(c, record, args, |(a, b)| f(a, b));
}

/// Same list as `complex_special` in Python.
fn special<F: Generated + Float>() -> Vec<F> {
    let f = |x: f32| F::from(x);
    vec![
        f(0.0),
        f(-0.0),
        f(1.0),
        f(-1.0),
        F::INFINITY,
        -F::INFINITY,
        F::NAN,
        F::INFO.smallest_subnormal,
        -F::MIN_POSITIVE,
        F::EPSILON / f(8.0),
        f(0.75),
        f(-2.0),
        f(20.0),
        F::MAX / f(3.0),
        -F::MAX,
    ]
}

#[test]
fn complex_functions_c64() {
    check_all::<f32>("math_complex_c8");
}

#[test]
fn complex_functions_c128() {
    check_all::<f64>("math_complex_c16");
}

#[test]
fn predicates() {
    let z = Complex::<f64>::new;
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    for (z, is_nan, is_inf) in [
        (z(1.0, 2.0), false, false),
        (z(nan, 2.0), true, false),
        (z(1.0, nan), true, false),
        (z(1.0, -inf), false, true),
        (z(inf, nan), true, true),
    ] {
        assert_eq!((cmath::isnan(z), cmath::isinf(z)), (is_nan, is_inf));
        assert_eq!(cmath::isfinite(z), !is_nan && !is_inf);
        assert!(cmath::is_true(z));
    }
    assert!(!cmath::is_true(z(0.0, -0.0)));
    assert!(real::signbit(cmath::conjugate(z(0.0, 0.0)).im));
}
