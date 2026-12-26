//! Replays `tools/golden/gen_lib_poly.py` and `gen_lib_legacy_random.py`.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rustynumpy_core::printing::{Legacy, PrintOpts, printoptions};
use rustynumpy_core::{NdArray, Operand, Result};
use rustynumpy_lib::poly::*;
use rustynumpy_testkit::{Arg, Case, Report, Tol, Value, golden, unknown};

use crate::late::now;
use crate::nested::operand;
use crate::{any, precision, scalar};

fn number(v: Operand) -> Value {
    match v {
        Operand::Array(a) => Value::NpScalar(a),
        Operand::Weak(v) => match Operand::from(v).to_array().unwrap() {
            a if a.dtype().num().is_float() => a.item::<f64>().unwrap().into(),
            a => a.item::<i64>().unwrap().into(),
        },
    }
}

fn pair((q, r): (Poly1d, Poly1d)) -> Value {
    (q.coeffs().clone(), r.coeffs().clone()).into()
}

fn describe(p: &Poly1d) -> Result<Value> {
    Ok(Value::Tuple(vec![
        p.coeffs().clone().into(),
        Value::str(p.variable()),
        Value::str(&p.to_text()?),
        Value::str(&p.repr()?),
    ]))
}

fn polyint_opts(case: &Case, first: usize) -> PolyintOpts {
    let m = match case.opt_arg(first) {
        Some(m) => m.isize(),
        None => case.kwarg_or("m", 1, Arg::isize),
    };
    let k = case.opt_arg(first + 1).or_else(|| case.opt_kwarg("k"));
    PolyintOpts { m, k: k.and_then(|k| k.opt(operand)), ..Default::default() }
}

fn polyder_opts(case: &Case) -> PolyderOpts {
    let m = match case.opt_arg(1) {
        Some(m) => m.isize(),
        None => case.kwarg_or("m", 1, Arg::isize),
    };
    PolyderOpts { m, ..Default::default() }
}

fn fit(case: &Case) -> Result<Value> {
    let cov = |arg: Arg| match arg.value() {
        Value::Str(_) => PolyfitCov::from(arg.str().as_str()),
        Value::Int(_) => (arg.isize() != 0).into(),
        _ => arg.bool().into(),
    };
    let opts = PolyfitOpts {
        rcond: case.kwarg_or("rcond", None, |v| v.opt(operand)),
        full: case.kwarg_or("full", false, Arg::bool),
        w: match case.opt_kwarg("w").and_then(|w| w.opt(any)) {
            Some(w) => Some(rustynumpy_core::create::asarray(w)?),
            None => None,
        },
        cov: case.kwarg_or("cov", PolyfitCov::No, cov),
        ..Default::default()
    };
    let r = polyfit_with(any(case.arg(0)), any(case.arg(1)), case.arg(2).isize(), &opts)?;
    let mut parts: Vec<Value> = vec![r.p.into()];
    parts.extend(r.residuals.map(Value::from));
    parts.extend(r.rank.map(Value::NpScalar));
    parts.extend(r.singular_values.map(Value::from));
    parts.extend(r.rcond.map(number));
    parts.extend(r.cov.map(Value::from));
    Ok(if parts.len() == 1 { parts.remove(0) } else { Value::Tuple(parts) })
}

fn call(case: &Case) -> Result<Value> {
    let op = case.op().trim_end_matches('~');
    if let Some(name) = op.strip_prefix("poly1d.") {
        return method(name, case);
    }
    let a = || any(case.arg(0));
    let b = || any(case.arg(1));
    let array = |a: Result<NdArray>| a.map(Value::from);
    match op {
        "poly1d" => {
            let given = |i: usize, name: &str| case.opt_arg(i).or_else(|| case.opt_kwarg(name));
            let opts = Poly1dOpts {
                r: given(1, "r").is_some_and(Arg::bool),
                variable: given(2, "variable").and_then(Arg::opt_str),
                ..Default::default()
            };
            describe(&poly1d_with(a(), &opts)?)
        }
        "poly" => poly(a()).map(scalar),
        "roots" => array(roots(a())),
        "polyint" => array(polyint_with(a(), &polyint_opts(case, 1))),
        "polyder" => array(polyder_with(a(), &polyder_opts(case))),
        "polyadd" => array(polyadd(a(), b())),
        "polysub" => array(polysub(a(), b())),
        "polymul" => array(polymul(a(), b())),
        "polydiv" => polydiv(a(), b()).map(Value::from),
        "polyval" => polyval(a(), operand(case.arg(1))).map(|y| {
            // Without coefficients the result is an array in NumPy, too.
            if case.arg(0).array_like().size() == 0 { y.into() } else { scalar(y) }
        }),
        "polyval.compose" => {
            let p = rustynumpy_core::create::asarray(a())?;
            let y = Poly1d::new(b())?;
            if p.size() == 0 {
                return Ok(0.into());
            }
            Ok(Poly1d::new(p)?.compose(&y)?.coeffs().clone().into())
        }
        "polyfit" => fit(case),
        op => unknown(op),
    }
}

fn method(name: &str, case: &Case) -> Result<Value> {
    if name == "options" {
        return with_options(case);
    }
    let p = Poly1d::new(any(case.arg(0)))?;
    let other = || any(case.arg(1));
    let coeffs = |p: Result<Poly1d>| p.map(|p| p.coeffs().clone().into());
    match name {
        "add" => coeffs(p.try_add(other())),
        "sub" => coeffs(p.try_sub(other())),
        "rsub" => coeffs(p.try_rsub(other())),
        "mul" => coeffs(p.try_mul(other())),
        "rmul" => coeffs(p.try_rmul(other())),
        "div" => coeffs(p.try_div(operand(case.arg(1)))),
        "rdiv" => coeffs(p.try_rdiv(operand(case.arg(1)))),
        "divmod" => p.try_divmod(other()).map(pair),
        "rdivmod" => p.try_rdivmod(other()).map(pair),
        "neg" => coeffs(p.try_neg()),
        "pow" => coeffs(p.pow(operand(case.arg(1)))),
        "call" => p.call(operand(case.arg(1))).map(scalar),
        "compose" => coeffs(p.compose(&Poly1d::new(other())?)),
        "integ" => coeffs(p.integ_with(&polyint_opts(case, 1))),
        "deriv" => coeffs(p.deriv_with(&polyder_opts(case))),
        "roots" => p.r().map(Value::from),
        "get" => p.get(case.arg(1).isize()).map(Value::NpScalar),
        "str" => p.to_text().map(|s| Value::str(&s)),
        "repr" => p.repr().map(|s| Value::str(&s)),
        "order" => {
            let n = p.order() as i64;
            Ok(Value::Tuple(vec![n.into(), (p.o() as i64).into(), n.into()]))
        }
        "list" => {
            let items = p.iter().map(|c| c.map(Value::NpScalar));
            Ok(Value::List(items.collect::<Result<_>>()?))
        }
        "set" => {
            let mut p = p;
            p.set(case.arg(1).isize(), any(case.arg(2)))?;
            Ok(p.coeffs().clone().into())
        }
        "shared" => {
            let mut q = p.with_variable("y");
            q.set(0, 77)?;
            let of = |p: &Poly1d| [p.coeffs().clone().into(), Value::str(p.variable())];
            Ok(Value::Tuple(of(&p).into_iter().chain(of(&q)).collect()))
        }
        "eq" => {
            let q = Poly1d::new(other())?;
            Ok((p == q, p != q).into())
        }
        op => unknown(op),
    }
}

fn with_options(case: &Case) -> Result<Value> {
    let options = PrintOpts {
        precision: case.opt_kwarg("precision").map(Arg::isize),
        threshold: case.opt_kwarg("threshold").map(Arg::f64),
        edgeitems: case.opt_kwarg("edgeitems").map(Arg::isize),
        linewidth: case.opt_kwarg("linewidth").map(Arg::isize),
        legacy: case.opt_kwarg("legacy").map(|v| match v.str().as_str() {
            "1.13" => Legacy::V1_13,
            other => panic!("{other}"),
        }),
        ..Default::default()
    };
    let p = Poly1d::new(any(case.arg(0)))?;
    let texts = printoptions(&options, |_| (p.to_text(), p.repr()))?;
    Ok(Value::Tuple(vec![Value::str(&texts.0?), Value::str(&texts.1?)]))
}

fn tolerance(case: &Case) -> Tol {
    match case.op() {
        // Least squares and eigenvalues, where the order of sums depends on the CPU.
        // The covariance has the square of the condition number.
        "polyfit" if case.opt_kwarg("cov").is_some() => Tol::Norm(1024.0 * precision(case)),
        "polyfit" => Tol::Norm(64.0 * precision(case)),
        "poly" => Tol::Norm(8.0 * precision(case)),
        op if op.ends_with('~') => Tol::Norm(8.0 * precision(case)),
        _ => Tol::Exact,
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    for topic in ["poly", "poly_random"] {
        judge(golden!(topic).layout().tolerance(tolerance).report(call));
    }
}

#[test]
fn golden_polynomials() {
    all(&now);
}

/// The operators do the same as the methods, also with numbers and arrays on the other side.
#[test]
fn operators() -> Result<()> {
    let p = poly1d([1.0, 2.0, 4.0])?;
    let q = poly1d([4.0, 2.0, 1.0])?;
    let is = |p: Poly1d, v: &[f64]| assert_eq!(p.coeffs().to_vec::<f64>().unwrap(), v);
    is(&p + &q, &[5.0, 4.0, 5.0]);
    is(p.clone() - q.clone(), &[-3.0, 0.0, 3.0]);
    is(&p * &q, &[4.0, 10.0, 21.0, 10.0, 4.0]);
    is(&p * [1.0, 0.0], &[1.0, 2.0, 4.0, 0.0]);
    is(&p + 1, &[1.0, 2.0, 5.0]);
    is(1i64 - &p, &[-1.0, -2.0, -3.0]);
    is(2.0 * p.clone(), &[2.0, 4.0, 8.0]);
    is(&p / 2, &[0.5, 1.0, 2.0]);
    is(-&p, &[-1.0, -2.0, -4.0]);
    is(&p - &p, &[0.0]);
    let (quotient, remainder) = &p / &q;
    is(quotient.clone(), &[0.25]);
    is(remainder.clone(), &[1.5, 3.75]);
    assert_eq!(quotient * &q + remainder, p);
    assert_ne!(p, q);
    is(p.compose(&poly1d([1.0, 1.0])?)?, &[1.0, 4.0, 7.0]);

    // Functions for coefficients take polynomials.
    let (s, t) = polydiv([1.0, 2.0, 3.0], &q)?;
    assert_eq!((s.shape(), t.shape()), (&[1][..], &[2][..]));
    assert_eq!(polyval(&p, 2.0)?.item::<f64>()?, 12.0);

    let message = catch_unwind(AssertUnwindSafe(|| &p / "a")).unwrap_err();
    assert!(message.downcast_ref::<String>().unwrap().starts_with("ufunc 'divide'"));
    Ok(())
}

/// Coefficients can be changed, also through the array.
#[test]
fn changes() -> Result<()> {
    let mut p = poly1d([4i64, 3, 2, 1])?;
    p.set(3, 0)?;
    assert_eq!(p.to_string(), "   2\n3 x + 2 x + 1");
    p.set(1, 0)?;
    p.set(2, 0)?;
    p.set(0, 0)?;
    assert_eq!(p.to_string(), " \n0");
    p.coeffs().set_i(-1, 14)?;
    assert_eq!(format!("{p:?}"), "poly1d([ 0,  0,  0, 14])");
    assert_eq!((p.order(), p.get(0)?.item::<i64>()?), (3, 14));

    // Zeros that were set at the front do not count when a polynomial divides.
    let mut q = poly1d([1.0, 2.0])?;
    q.set(1, 0.0)?;
    let (quotient, remainder) = poly1d([4.0, 2.0])? / &q;
    assert_eq!(quotient.coeffs().to_vec::<f64>()?, [2.0, 1.0]);
    assert_eq!(remainder.coeffs().to_vec::<f64>()?, [0.0]);

    let q = poly1d([1, 2])?.with_variable("lambda");
    assert_eq!(q.to_string(), " \n1 lambda + 2");
    Ok(())
}
