use rustynumpy_math::fpe::FpFlags;
use rustynumpy_math::real::{self, Float, FloatInfo, Real};
use rustynumpy_math::{f16, half};
use rustynumpy_testkit::golden_records;
use rustynumpy_testkit::raw::{self, Checker, Raw, Value};

use super::common::*;

/// The function of one variable with this name.
pub fn unary<T: Real>(op: &str) -> Option<fn(T) -> T> {
    Some(match op {
        "sin" => real::sin,
        "cos" => real::cos,
        "tan" => real::tan,
        "asin" => real::asin,
        "acos" => real::acos,
        "atan" => real::atan,
        "sinh" => real::sinh,
        "cosh" => real::cosh,
        "tanh" => real::tanh,
        "asinh" => real::asinh,
        "acosh" => real::acosh,
        "atanh" => real::atanh,
        "exp" => real::exp,
        "exp2" => real::exp2,
        "expm1" => real::expm1,
        "log" => real::log,
        "log2" => real::log2,
        "log10" => real::log10,
        "log1p" => real::log1p,
        "cbrt" => real::cbrt,
        "sqrt" => real::sqrt,
        "floor" => real::floor,
        "ceil" => real::ceil,
        "trunc" => real::trunc,
        "rint" => real::rint,
        "square" => real::square,
        "reciprocal" => real::reciprocal,
        "deg2rad" => real::deg2rad,
        "rad2deg" => real::rad2deg,
        "spacing" => real::spacing,
        "sign" => real::sign,
        "absolute" => real::absolute,
        "negative" => real::negative,
        "exp2_1m" => real::exp2_1m,
        "log2_1p" => real::log2_1p,
        _ => return None,
    })
}

pub fn binary<T: Real>(op: &str) -> Option<fn(T, T) -> T> {
    Some(match op {
        "add" => real::add,
        "subtract" => real::subtract,
        "multiply" => real::multiply,
        "divide" => real::divide,
        "fmod" => real::fmod,
        "remainder" => real::remainder,
        "floor_divide" => real::floor_divide,
        "heaviside" => real::heaviside,
        "copysign" => real::copysign,
        "nextafter" => real::nextafter,
        "maximum" => real::maximum,
        "minimum" => real::minimum,
        "fmax" => real::fmax,
        "fmin" => real::fmin,
        "atan2" => real::atan2,
        "hypot" => real::hypot,
        "pow" => real::pow,
        "logaddexp" => real::logaddexp,
        "logaddexp2" => real::logaddexp2,
        _ => return None,
    })
}

/// Same list as `special` in Python.
fn special<T: Generated>() -> Vec<T> {
    let i = T::INFO;
    let f = |x: f64| T::from_eighths((x * 8.0) as i64);
    let step = |x: T, towards: f64| real::nextafter(x, f(towards));
    let positive = [
        f(0.0),
        i.smallest_subnormal,
        real::multiply(f(3.0), i.smallest_subnormal),
        step(i.smallest_normal, 0.0),
        i.smallest_normal,
        real::multiply(f(1.5), i.smallest_normal),
        i.eps,
        step(f(1.0), 0.0),
        f(1.0),
        step(f(1.0), 2.0),
        f(0.5),
        f(2.0),
        f(1.5),
        f(2.5),
        f(3.0),
        real::divide(i.max, f(4.0)),
        real::divide(i.max, f(2.0)),
        i.max,
        real::divide(f(1.0), f(0.0)),
    ];
    let negative = positive.map(|x| real::negative(x));
    let nan = [T::narrow(Float::NAN)];
    positive.into_iter().chain(negative).chain(nan).collect()
}

fn pairs<T: Copy>(values: &[T]) -> Vec<(T, T)> {
    values.iter().flat_map(|&a| values.iter().map(move |&b| (a, b))).collect()
}

/// The arguments of `binary_records`.
pub fn arguments<T: Generated>(kind: &str) -> Vec<(T, T)> {
    match kind {
        "special" => pairs(&special::<T>()),
        _ => bulk::<T>(kind, 11, 8192).into_iter().zip(bulk::<T>(kind, 12, 8192)).collect(),
    }
}

/// Checks one record of `binary_records`; false if the operation is unknown.
pub fn check_binary<T: Generated>(c: &mut Checker, record: &Value) -> bool {
    let op = record["op"].as_str().unwrap();
    let Some(kind) = record["kind"].as_str() else { return false };
    let args = arguments::<T>(kind);
    let exps = splitmix(13, args.len()).into_iter().map(|z| (z % 4096) as i64 - 2048);
    match op {
        "divmod" => check_exact2(c, record, args, |(x, y)| real::divmod(x, y)),
        "ldexp" => check_exact(c, record, args.iter().zip(exps), |(a, e)| {
            real::ldexp(a.0, e.div_euclid(16) as i32)
        }),
        "ldexp_i64" => {
            let f = |(a, e): (&(T, T), i64)| real::ldexp_i64(a.0, e << 24);
            check_exact(c, record, args.iter().zip(exps), f)
        }
        _ => match binary::<T>(op) {
            Some(f) => check_exact(c, record, args, |(x, y)| f(x, y)),
            None => return false,
        },
    }
    true
}

fn check_all<T: Generated>(topic: &str) {
    let mut c = Checker::new(topic);
    let ulps = libm_ulps();
    let (mut x, mut xy) = (Vec::new(), Vec::new());
    for record in &golden_records!(topic) {
        let op = record["op"].as_str().unwrap();
        if op == "input" {
            x = raw::vec::<T>(&record["x"]);
        } else if op == "input2" {
            xy = raw::vec::<T>(&record["x"]).into_iter().zip(raw::vec::<T>(&record["y"])).collect();
        } else if check_binary::<T>(&mut c, record) {
        } else if let Some(f) = unary::<T>(op) {
            let r = run(x.iter().copied(), f);
            check_close(&mut c, record, "r", &x, &r, ulps, FpFlags::ALL);
        } else if let Some(f) = binary::<T>(op) {
            let r = run(xy.iter().copied(), |(a, b)| f(a, b));
            check_close(&mut c, record, "r", &xy, &r, ulps, FpFlags::ALL);
        } else {
            let (first, second): (Vec<_>, Vec<_>) = match op {
                "modf" => run(x.iter().copied(), real::modf),
                "frexp" => {
                    let (r, flags) = run(x.iter().copied(), real::frexp);
                    let exps = raw::vec::<i32>(&record["r2"]);
                    for ((x, r), e) in x.iter().zip(&r).zip(exps) {
                        c.check(r.1 == e, || format!("frexp({x:?}) = {r:?}, NumPy exponent {e}"));
                    }
                    let r = (r.iter().map(|r| r.0).collect(), flags);
                    check_close(&mut c, record, "r", &x, &r, 0, FpFlags::ALL);
                    continue;
                }
                _ => panic!("unknown operation {op}"),
            };
            let (a, b): (Vec<T>, Vec<T>) = first.into_iter().unzip();
            check_close(&mut c, record, "r", &x, &(a, second.clone()), 0, FpFlags::ALL);
            check_close(&mut c, record, "r2", &x, &(b, second), 0, FpFlags::ALL);
        }
    }
    c.finish();
}

#[test]
fn real_functions_f32() {
    check_all::<f32>("math_real_f4");
}

#[test]
fn real_functions_f64() {
    check_all::<f64>("math_real_f8");
}

#[test]
fn limits() {
    fn check<T: Generated + Raw>(c: &mut Checker, record: &Value) {
        let i: FloatInfo<T> = T::INFO;
        let ints = [
            ("bits", i.bits as i32),
            ("nmant", i.nmant),
            ("nexp", i.nexp),
            ("iexp", i.iexp),
            ("minexp", i.minexp),
            ("maxexp", i.maxexp),
            ("machep", i.machep),
            ("negep", i.negep),
            ("precision", i.precision),
        ];
        for (name, value) in ints {
            let e = &record[name];
            c.check(e.as_i64() == Some(value as i64), || format!("{name}: {value}, NumPy {e}"));
        }
        let reals = [
            ("resolution", i.resolution),
            ("eps", i.eps),
            ("epsneg", i.epsneg),
            ("smallest_normal", i.smallest_normal),
            ("smallest_subnormal", i.smallest_subnormal),
            ("max", i.max),
            ("min", i.min),
        ];
        for (name, value) in reals {
            let e = raw::one::<T>(&record[name]);
            c.check(value.ulps(e) == 0, || format!("{name}: {value:?}, NumPy {e:?}"));
        }
    }
    let mut c = Checker::new("finfo");
    for record in &golden_records!("math_limits")[1..] {
        match record["t"].as_str().unwrap() {
            "f2" => check::<f16>(&mut c, record),
            "f4" => check::<f32>(&mut c, record),
            _ => check::<f64>(&mut c, record),
        }
    }
    c.finish();
}

#[test]
fn signalling_nans_survive_bit_operations() {
    let x = f16::from_bits(0x7c01);
    assert_eq!(real::negative(x).to_bits(), 0xfc01);
    assert_eq!(real::absolute(f16::from_bits(0xfc01)).to_bits(), 0x7c01);
    assert_eq!(real::maximum(x, f16::ONE).to_bits(), 0x7c01);
    assert_eq!(real::sign(x).to_bits(), 0x7c01);
    assert_eq!(half::copysign(x, -f16::ONE).to_bits(), 0xfc01);
}
