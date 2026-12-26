use std::hint::black_box;

use num_complex::Complex;
use rustynumpy_math::cmath;
use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::real::{self, Float};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Value};

use super::common::*;
use super::fallback::check_other_library;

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
            if libm_ulps() > 0 && check_other_library(&mut c, record, &args, &r) {
                continue;
            }
            // NumPy calls the same functions of the C library.
            check_close(&mut c, record, "r", &args, &r, libm_ulps(), FpFlags::ALL);
            if libm_ulps() == 0 {
                check_function_loops(&mut c, record, &args);
            }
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

/// Loops over a function give the same results and errors as single calls: nothing is lost
/// or added when the compiler inlines the functions and reorders what surrounds the calls.
fn check_function_loops<F: Generated + Float>(
    c: &mut Checker,
    record: &Value,
    args: &[(Complex<F>, Option<Complex<F>>)],
) where
    Complex<F>: Number,
{
    let op = record["op"].as_str().unwrap();
    let results = raw::vec::<Complex<F>>(&record["r"]);
    let flags = raw::vec::<u8>(&record["flags"]);
    let zero = Complex::new(F::from(0.0), F::from(0.0));
    let args: Vec<_> = args.iter().map(|&(a, b)| (a, b.unwrap_or(zero))).collect();
    for len in [1, 2, 3, 5, 8, 11] {
        let mut out = vec![zero; len];
        let expected = results.chunks(len).zip(flags.chunks(len));
        for (args, (results, flags)) in args.chunks(len).zip(expected) {
            let (x, out) = (black_box(args), black_box(&mut out[..args.len()]));
            // The functions are named here so that they are inlined into the loops.
            macro_rules! raised {
                ($($name:literal => $f:ident)*) => {
                    match op {
                        $($name => fpe::with(|| {
                            x.iter().zip(&mut *out).for_each(|((a, _), o)| *o = cmath::$f(*a))
                        }).1,)*
                        "pow" => fpe::with(|| {
                            x.iter().zip(&mut *out).for_each(|((a, b), o)| *o = cmath::cpow(*a, *b))
                        }).1,
                        _ => panic!("unknown operation {op}"),
                    }
                };
            }
            let raised = raised! {
                "exp" => cexp "exp2" => cexp2 "expm1" => cexpm1 "log" => clog "log2" => clog2
                "log10" => clog10 "log1p" => clog1p "sqrt" => csqrt "sin" => csin "cos" => ccos
                "tan" => ctan "sinh" => csinh "cosh" => ccosh "tanh" => ctanh "asin" => casin
                "acos" => cacos "atan" => catan "asinh" => casinh "acosh" => cacosh
                "atanh" => catanh "sign" => sign "rint" => rint
            };
            let expected = FpFlags::from_bits_truncate(flags.iter().fold(0, |a, b| a | b));
            let same = out.iter().zip(results).all(|(o, r)| o.distance(*r) == 0);
            c.check(same && (raised == expected || !HARDWARE_FLAGS), || {
                format!("loop of {op} over {x:?} raised {raised:?}, NumPy {expected:?}; {out:?}")
            });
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

/// One call of every function with different numbers in all parts of arguments and result: if
/// complex numbers were passed in other registers than the C library expects, nothing would fit.
#[test]
fn calling_convention() {
    let (z, w) = (Complex::new(0.75, 1.25), Complex::new(2.5, -0.5));
    // From NumPy and, but for the last one, Python's `cmath`.
    let expected = [
        ("exp", 0.6675374464291316, 2.009000454940949),
        ("log", 0.3768859011881901, 1.0303768265243125),
        ("sqrt", 1.050651696260784, 0.594868882070379),
        ("cos", 1.381738730634259, -1.0919301355539746),
        ("sin", 1.2872229100264918, 1.1721063598927026),
        ("tan", 0.16080778591620642, 0.9753632850312357),
        ("cosh", 0.40824259187796885, 0.7803659308458533),
        ("sinh", 0.2592948545511628, 1.2286345240950955),
        ("tanh", 1.3726075705337835, 0.3857959526097507),
        ("acos", 1.1175201491561026, -1.1323936316053083),
        ("asin", 0.45327617763879385, 1.1323936316053083),
        ("atan", 1.1071487177940904, 0.5493061443340549),
        ("acosh", 1.1323936316053083, 1.1175201491561026),
        ("asinh", 1.0317185344477802, 0.9117382909684876),
        ("atanh", 0.2614921387956719, 0.9968251264639186),
        ("pow", -3.1304415127230563, 2.9403359923839925),
    ];
    for (op, re, im) in expected {
        let expected = Complex::new(re, im);
        let (double, single) = if op == "pow" {
            (cmath::cpow(z, w), cmath::cpow(narrow(z), narrow(w)))
        } else {
            (unary(op).unwrap()(z), unary(op).unwrap()(narrow(z)))
        };
        assert!((double - expected).norm() < 1e-14, "{op}: {double} instead of {expected}");
        assert!((single - narrow(expected)).norm() < 1e-5, "{op}: {single} instead of {expected}");
    }
}

fn narrow(z: Complex<f64>) -> Complex<f32> {
    Complex::new(z.re as f32, z.im as f32)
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
