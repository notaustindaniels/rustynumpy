//! Replays the cases of `tools/golden/polynomial_cases.py` for any basis.
//!
//! The test of a basis calls [`replay_functions!`] with the names of its functions, and
//! [`Series`]' methods through [`series`].

use std::process::Command;

use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{DType, Error, NdArray, Operand, Result, TypeNum, c128, umath};
use rustynumpy_polynomial::functions::{MaxPower, PowOpts, ValOpts};
use rustynumpy_polynomial::generic::{DerOpts, FitOpts, FitStatus, IntOpts};
use rustynumpy_polynomial::ops::Other;
use rustynumpy_polynomial::polyutils::TrimcoefOpts;
use rustynumpy_polynomial::series::{
    Basis, ConvertOpts, FromrootsOpts, IntegOpts, Series, SeriesFitOpts, SeriesLinspaceOpts,
    SeriesOpts,
};
use rustynumpy_testkit::{Arg, Case, Outcome, Tol, Value, unknown};

/// Run a test in a process that uses no fused operations. NumPy multiplies complex numbers with
/// them if the CPU can, and so do the loops here, but the golden results are those of a CPU without
/// them.
pub fn without_fma(test: &str, run: impl FnOnce()) {
    const NAME: &str = "RUSTYNUMPY_CPU";
    if std::env::var_os(NAME).is_some_and(|v| v == "v2") {
        return run();
    }
    let output = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", test, "--nocapture"])
        .env(NAME, "v2")
        .output()
        .unwrap();
    let text = |bytes: &[u8]| String::from_utf8_lossy(bytes).into_owned();
    assert!(output.status.success(), "{}{}", text(&output.stdout), text(&output.stderr));
}

// ---- arguments ----

/// A number as Python's arithmetic sees it, or an array. Python's `bool` is an integer.
pub fn number(arg: Arg) -> Operand {
    match arg.value() {
        Value::Bool(v) => i32::from(v).into(),
        Value::List(_) | Value::Tuple(_) | Value::Str(_) | Value::Bytes(_) => {
            arg.array_like().into()
        }
        _ => arg.operand(),
    }
}

fn is_list(arg: &Arg) -> bool {
    matches!(arg.value(), Value::List(_) | Value::Tuple(_))
}

/// A list of numbers, which keep their types, or an array.
pub fn sequence(arg: Arg) -> Sequence {
    if is_list(&arg) {
        Sequence::List(arg.items().into_iter().map(number).collect())
    } else {
        Sequence::Array(arg.array_like())
    }
}

/// The argument at a position, or else with that name.
pub fn given<'a>(case: &'a Case, i: usize, name: &str) -> Option<Arg<'a>> {
    case.opt_arg(i).or_else(|| case.opt_kwarg(name))
}

fn interval(arg: Option<Arg>) -> Option<Sequence> {
    arg.filter(|a| !a.is_none()).map(sequence)
}

/// `k`: the constants of integration, a list or a single number.
fn constants(arg: Option<Arg>) -> Vec<Operand> {
    let Some(arg) = arg else { return Vec::new() };
    match sequence(arg) {
        Sequence::Array(a) if a.ndim() == 0 => vec![],
        s => s.items().expect("a list"),
    }
}

fn constants_of(arg: Option<Arg>) -> Vec<Operand> {
    match arg {
        Some(a) if !is_list(&a) && number(a.clone()).shape().is_empty() => vec![number(a)],
        arg => constants(arg),
    }
}

pub fn der_opts(case: &Case) -> DerOpts {
    let mut opts = DerOpts::default();
    if let Some(m) = given(case, 1, "m") {
        opts.m = number(m);
    }
    if let Some(scl) = given(case, 2, "scl") {
        opts.scl = number(scl);
    }
    if let Some(axis) = given(case, 3, "axis") {
        opts.axis = number(axis);
    }
    opts
}

pub fn int_opts(case: &Case) -> IntOpts {
    let mut opts = IntOpts { k: constants_of(given(case, 2, "k")), ..Default::default() };
    if let Some(m) = given(case, 1, "m") {
        opts.m = number(m);
    }
    if let Some(lbnd) = given(case, 3, "lbnd") {
        opts.lbnd = number(lbnd);
    }
    if let Some(scl) = given(case, 4, "scl") {
        opts.scl = number(scl);
    }
    if let Some(axis) = given(case, 5, "axis") {
        opts.axis = number(axis);
    }
    opts
}

pub fn val_opts(case: &Case) -> ValOpts {
    ValOpts { tensor: case.kwarg_or("tensor", true, Arg::bool), ..Default::default() }
}

pub fn pow_opts(case: &Case) -> PowOpts {
    let maxpower = match case.opt_kwarg("maxpower") {
        None => MaxPower::Default,
        Some(a) if a.is_none() => MaxPower::Unlimited,
        Some(a) => MaxPower::AtMost(a.i64()),
    };
    PowOpts { maxpower, ..Default::default() }
}

pub fn trim_opts(case: &Case) -> TrimcoefOpts {
    let mut opts = TrimcoefOpts::default();
    if let Some(tol) = given(case, 1, "tol") {
        opts.tol = number(tol);
    }
    opts
}

pub fn fit_opts(case: &Case) -> FitOpts {
    FitOpts {
        rcond: given(case, 3, "rcond").and_then(|a| a.opt(number)),
        full: given(case, 4, "full").is_some_and(Arg::bool),
        w: case.opt_kwarg("w").map(Arg::array_like),
        ..Default::default()
    }
}

// ---- results ----

/// A number or an array, as NumPy returns it.
pub fn value(v: Operand) -> Value {
    match v {
        Operand::Array(a) => a.into(),
        Operand::Weak(WeakScalar::Int(v)) => Value::Int(v.to_bigint()),
        Operand::Weak(WeakScalar::Float(v)) => v.into(),
        Operand::Weak(WeakScalar::Complex(v)) => v.into(),
    }
}

pub fn plain<B: Basis>(p: &Series<B>) -> Value {
    Value::Tuple(vec![
        B::CLASS_NAME.into(),
        (&p.coef).into(),
        (&p.domain).into(),
        (&p.window).into(),
        p.symbol().into(),
    ])
}

fn pair<B: Basis>((a, b): (Series<B>, Series<B>)) -> Value {
    Value::Tuple(vec![plain(&a), plain(&b)])
}

/// The expected array instead of the actual one, if no element differs by more than `atol` and the
/// rounding to the type of the result.
pub fn within(actual: &NdArray, expected: Option<&NdArray>, atol: f64) -> Result<NdArray> {
    let Some(expected) = expected else { return Ok(actual.clone()) };
    if actual.dtype() != expected.dtype() || actual.shape() != expected.shape() {
        return Ok(actual.clone());
    }
    if magnitudes(expected).is_some_and(|v| v.iter().any(|v| !v.is_finite())) {
        return Ok(actual.clone());
    }
    let wide = |a: &NdArray| a.astype(DType::C128);
    let distance = umath::absolute(umath::subtract(wide(actual)?, wide(expected)?)?)?;
    let single = matches!(actual.dtype().num(), TypeNum::Float | TypeNum::CFloat);
    let rounding = if single { f64::from(f32::EPSILON) } else { f64::EPSILON };
    let limit = umath::add(umath::multiply(umath::absolute(wide(expected)?)?, rounding)?, atol)?;
    let close = truth_value(&distance.le(limit)?.all(None)?)?;
    Ok(if close { expected.clone() } else { actual.clone() })
}

/// The bounds that the generator found.
pub fn bounds(case: &Case) -> Vec<f64> {
    case.kwarg("atol_").items().into_iter().map(Arg::f64).collect()
}

/// The status of a fit, compared with the expected arrays from the second one on.
pub fn status(case: &Case, status: FitStatus) -> Result<Vec<Value>> {
    let (expected, bounds) = (case.expected_arrays(), bounds(case));
    let from = expected.len().saturating_sub(4);
    // The rank is a Python-like integer in between, and `rcond` need not be an array.
    let residuals =
        expected.iter().skip(1).find(|a| a.ndim() == 1 && a.size() == status.residuals.size());
    let s = expected.iter().skip(from).rev().find(|a| a.ndim() == 1 && a.size() == status.s.size());
    Ok(vec![
        within(&status.residuals, residuals, bounds[1])?.into(),
        status.rank.into(),
        within(&status.s, s, bounds[2])?.into(),
        value(status.rcond),
    ])
}

/// `len()` of a number: in Rust that is an array without axes, for which NumPy has another message.
pub fn without_length(e: Error, case: &Case) -> Error {
    let degrees = case.arg(case.num_args() - 1);
    let name = match degrees.value() {
        Value::Int(_) => "int".to_owned(),
        Value::Float(_) => "float".to_owned(),
        Value::Bool(_) => "bool".to_owned(),
        Value::NpScalar(a) => format!("numpy.{}", a.dtype().name()),
        _ => return e,
    };
    if e.message() != "len() of unsized object" {
        return e;
    }
    Error::type_(format!("object of type '{name}' has no len()"))
}

/// Replay the functions of a module. The names are those of `basis_functions!`.
macro_rules! replay_functions {
    (
        $replay:ident in $module:path;
        arithmetic: $line:ident, $fromroots:ident, $add:ident, $sub:ident, $mulx:ident,
            $mul:ident, $div:ident, $pow:ident, $pow_with:ident, $trim:ident, $trim_with:ident;
        values: $val:ident, $val_with:ident, $val2d:ident, $val3d:ident, $valnd:ident,
            $grid2d:ident, $grid3d:ident;
        calculus: $der:ident, $der_with:ident, $int:ident, $int_with:ident;
        fits: $vander:ident, $vander2d:ident, $vander3d:ident, $fit:ident, $fit_with:ident,
            $companion:ident, $roots:ident;
    ) => {
        pub fn $replay(
            case: &rustynumpy_testkit::Case,
        ) -> rustynumpy_core::Result<rustynumpy_testkit::Outcome> {
            use rustynumpy_testkit::Value;
            use $crate::common::*;
            use $module as m;
            let array = |i: usize| case.arg(i).array_like();
            let number = |i: usize| number(case.arg(i));
            let plain = case.num_args() + case.kwarg_names().len();
            Ok(match case.op() {
                "line" => m::$line(number(0), number(1))?.into(),
                "fromroots" => m::$fromroots(array(0))?.into(),
                "add" => m::$add(array(0), array(1))?.into(),
                "sub" => m::$sub(array(0), array(1))?.into(),
                "mul" => m::$mul(array(0), array(1))?.into(),
                "div" => m::$div(array(0), array(1))?.into(),
                "mulx" => m::$mulx(array(0))?.into(),
                "pow" if plain == 2 => m::$pow(array(0), number(1))?.into(),
                "pow" => m::$pow_with(array(0), number(1), &pow_opts(case))?.into(),
                "trim" if plain == 1 => m::$trim(array(0))?.into(),
                "trim" => m::$trim_with(array(0), &trim_opts(case))?.into(),
                "val" if plain == 2 => m::$val(number(0), array(1))?.into(),
                "val" => m::$val_with(number(0), array(1), &val_opts(case))?.into(),
                "val2d" => m::$val2d(number(0), number(1), array(2))?.into(),
                "val3d" => m::$val3d(number(0), number(1), number(2), array(3))?.into(),
                "valnd" => m::$valnd(sequence(case.arg(0)), array(1))?.into(),
                "grid2d" => m::$grid2d(number(0), number(1), array(2))?.into(),
                "grid3d" => m::$grid3d(number(0), number(1), number(2), array(3))?.into(),
                "der" if plain == 1 => m::$der(array(0))?.into(),
                "der" => m::$der_with(array(0), &der_opts(case))?.into(),
                "int" if plain == 1 => m::$int(array(0))?.into(),
                "int" => m::$int_with(array(0), &int_opts(case))?.into(),
                "vander" => m::$vander(array(0), number(1))?.into(),
                "vander2d" => m::$vander2d(number(0), number(1), sequence(case.arg(2)))
                    .map_err(|e| without_length(e, case))?
                    .into(),
                "vander3d" => m::$vander3d(number(0), number(1), number(2), sequence(case.arg(3)))
                    .map_err(|e| without_length(e, case))?
                    .into(),
                "fit" => {
                    let (x, y, deg) = (array(0), array(1), array(2));
                    let (expected, bounds) = (case.expected_arrays(), bounds(case));
                    if plain == 4 {
                        // Only the bound is a keyword argument.
                        return Ok(
                            within(&m::$fit(x, y, deg)?, expected.first(), bounds[0])?.into()
                        );
                    }
                    let fit = m::$fit_with(x, y, deg, &fit_opts(case))?;
                    let coef = within(&fit.coef, expected.first(), bounds[0])?;
                    match fit.status {
                        None => coef.into(),
                        Some(s) => Value::Tuple(vec![coef.into(), Value::List(status(case, s)?)]),
                    }
                }
                "companion" => {
                    case.kwarg("atol_").value();
                    m::$companion(array(0))?.into()
                }
                "roots" => {
                    let expected = case.expected_arrays();
                    let bound = bounds(case)[0];
                    within(&m::$roots(array(0))?, expected.first(), bound)?.into()
                }
                other => return rustynumpy_testkit::unknown(other),
            })
        }
    };
}
pub(crate) use replay_functions;

// ---- series ----

/// The class name, if the argument is a recorded series.
fn class_name(arg: &Arg) -> Option<String> {
    match arg.value() {
        Value::Tuple(items) if items.len() == 5 => match &items[0] {
            Value::Str(s) => s.iter().map(|&c| char::from_u32(c)).collect(),
            _ => None,
        },
        _ => None,
    }
}

fn series_of<B: Basis>(arg: Arg) -> Series<B> {
    assert_eq!(class_name(&arg).as_deref(), Some(B::CLASS_NAME));
    let items = arg.items();
    let opts = SeriesOpts {
        domain: Some(items[2].clone().array().into()),
        window: Some(items[3].clone().array().into()),
        symbol: items[4].clone().str(),
        ..Default::default()
    };
    Series::new_with(items[1].clone().array(), &opts).expect("a valid series")
}

/// The other operand: a series of one of two bases, or coefficients.
fn other<B: Basis, K: Basis>(arg: Arg) -> Other {
    match class_name(&arg) {
        Some(name) if name == B::CLASS_NAME => series_of::<B>(arg).into(),
        Some(_) => series_of::<K>(arg).into(),
        None if is_list(&arg) || arg.is_array() => arg.array_like().into(),
        None => number(arg).into(),
    }
}

/// Rust has no lists of Python: an error message that names the type of the operand.
fn renamed(e: Error, case: &Case) -> Error {
    let name = |i: usize| match case.arg(i).value() {
        Value::List(_) => Some("list"),
        Value::Tuple(items) if items.len() != 5 => Some("tuple"),
        Value::Str(_) => Some("str"),
        _ => None,
    };
    let Some(at) = (0..case.num_args()).find(|&i| name(i).is_some()) else { return e };
    let (name, class) = (name(at).unwrap(), class_name(&case.arg(1 - at)).unwrap());
    let message = e.message();
    if case.op() == "/" {
        return Error::type_(message.replace("numpy.str_", name));
    }
    if ["operand '", "unsupported operand", "Concatenation"].iter().all(|s| !message.starts_with(s))
    {
        return e;
    }
    Error::type_(match (case.op(), at) {
        ("*", _) => format!("can't multiply sequence by non-int of type '{class}'"),
        ("+", 0) => format!("can only concatenate {name} (not \"{class}\") to {name}"),
        (op, _) => {
            let op = if op == "divmod" { "divmod()" } else { op };
            let (a, b) = if at == 0 { (name, &class[..]) } else { (&class[..], name) };
            format!("unsupported operand type(s) for {op}: '{a}' and '{b}'")
        }
    })
}

// ---- rounding ----

fn magnitudes(a: &NdArray) -> Option<Vec<f64>> {
    let wide = a.dtype().num().is_number().then(|| a.astype(DType::C128))?.ok()?;
    Some(wide.to_vec::<c128>().ok()?.into_iter().map(|z| z.norm()).collect())
}

/// `|offset|, |scale|` of the map from one interval to another.
fn map(from: &NdArray, to: &NdArray) -> Option<(f64, f64)> {
    let ends = |a: &NdArray| a.astype(DType::F64).ok()?.to_vec::<f64>().ok();
    let (a, b) = (ends(from)?, ends(to)?);
    let length = a[1] - a[0];
    Some((((a[1] * b[0] - a[0] * b[1]) / length).abs(), ((b[1] - b[0]) / length).abs()))
}

/// The allowed error of products of series.
///
/// They are sums of products from BLAS, which rounds in an order that depends on the CPU. The error
/// is at most the precision times the number of operations of a coefficient, times the products of
/// the sums of all magnitudes. That bound also holds for powers and for compositions. The
/// recurrences of other bases than the powers of `x` add up to twice as much per degree.
pub fn rounding<B: Basis>(case: &Case) -> Tol {
    let bound = || {
        let expected = case.expected_arrays();
        let coef = expected.first()?;
        let sum = |a: &NdArray| magnitudes(a).map(|v| v.iter().sum::<f64>());
        let array = |arg: Arg| match class_name(&arg) {
            Some(_) => Some(arg.items()[1].clone().array()),
            None if matches!(arg.value(), Value::Str(_)) => None,
            None => Some(arg.array_like()),
        };
        // The value of a series with positive coefficients.
        let growth = if B::CLASS_NAME == "Polynomial" { 1.0 } else { 2.0 };
        let compose = |c: &NdArray, x: f64| -> Option<f64> {
            let c = magnitudes(c)?;
            Some(c.iter().rev().fold(0.0, |y, c| y * growth * x + c))
        };
        let size = match case.op() {
            "mul" | "*" => sum(&array(case.arg(0))?)? * sum(&array(case.arg(1))?)?,
            "pow" | "**" => {
                let power = number(case.arg(1)).to_array().ok()?.astype(DType::F64).ok()?;
                sum(&array(case.arg(0))?)?.powf(power.item().ok()?)
            }
            "fromroots" => {
                magnitudes(&array(case.arg(0))?)?.iter().map(|r| 1.0 + r).product::<f64>()
            }
            "cls.fromroots" => {
                let (off, scl) = map(&expected[1], &expected[2])?;
                let roots = magnitudes(&array(case.arg(0))?)?;
                roots.iter().map(|r| (1.0 + off + scl * r) / scl).product::<f64>()
            }
            "p.__call__" | "p.convert" | "convert" | "cast" => {
                let series = case.arg(0).items();
                let array = |i: usize| series[i].clone().array();
                let (off, scl) = map(&array(2), &array(3))?;
                let inner = if case.op() == "p.__call__" {
                    class_name(&case.arg(1))?;
                    sum(&case.arg(1).items()[1].clone().array())?
                } else {
                    let (off, scl) = map(&expected[2], &expected[1])?;
                    off + scl
                };
                compose(&array(1), off + scl * inner)?
            }
            _ => return None,
        };
        let single = matches!(coef.dtype().num(), TypeNum::Float | TypeNum::CFloat);
        let precision = if single { f64::from(f32::EPSILON) } else { f64::EPSILON };
        let bound = 4.0 * coef.size() as f64 * precision * size;
        bound.is_finite().then_some(bound)
    };
    bound().map_or(Tol::Exact, |atol| Tol::Close { rtol: 0.0, atol })
}

/// The operators that are not Rust's, and Rust's own for those that can fail as well.
fn operator<B: Basis, K: Basis>(case: &Case, op: &str) -> Result<Outcome> {
    let (left, right) = (case.arg(0), case.arg(1));
    let same = |arg: &Arg| class_name(arg).as_deref() == Some(B::CLASS_NAME);
    if matches!(op, "==" | "!=") {
        let equal = same(&left)
            && same(&right)
            && series_of::<B>(left.clone()) == series_of::<B>(right.clone());
        left.value();
        right.value();
        return Ok((equal == (op == "==")).into());
    }
    if same(&left) {
        let p = series_of::<B>(left);
        if op == "/" {
            return match class_name(&right) {
                Some(name) => {
                    let class = |name: &str| {
                        let module = if name == B::CLASS_NAME { B::MODULE } else { K::MODULE };
                        format!("<class 'numpy.polynomial.{module}.{name}'>")
                    };
                    let (a, b) = (class(B::CLASS_NAME), class(&name));
                    Err(Error::type_(format!("unsupported types for true division: '{a}', '{b}'")))
                }
                None => Ok(plain(&p.truediv(number(right))?)),
            };
        }
        if op == "**" {
            return Ok(plain(&p.pow(number(right))?));
        }
        let q = other::<B, K>(right);
        return Ok(match op {
            "+" => plain(&p.add(q)?),
            "-" => plain(&p.sub(q)?),
            "*" => plain(&p.mul(q)?),
            "//" => plain(&p.floordiv(q)?),
            "%" => plain(&p.mod_(q)?),
            "divmod" => pair(p.divmod(q)?),
            op => return unknown(op),
        });
    }
    let (q, p) = (other::<B, K>(left), series_of::<B>(right));
    Ok(match op {
        "+" => plain(&p.radd(q)?),
        "-" => plain(&p.rsub(q)?),
        "*" => plain(&p.rmul(q)?),
        "//" => plain(&p.rfloordiv(q)?),
        "%" => plain(&p.rmod(q)?),
        "divmod" => pair(p.rdivmod(q)?),
        op => return unknown(op),
    })
}

fn converted<B: Basis, K: Basis>(p: &Series<B>, case: &Case) -> Result<Value> {
    if case.opt_arg(2).is_some() {
        case.ignore_arg("2", "without a kind the class stays the same");
    }
    let opts = ConvertOpts {
        domain: interval(given(case, 1, "domain")),
        window: interval(given(case, 3, "window")),
        ..Default::default()
    };
    let kind = case.opt_kwarg("kind").map_or(B::CLASS_NAME.to_owned(), Arg::str);
    let is_cast = case.op() == "cast";
    Ok(if kind == B::CLASS_NAME {
        plain(&if is_cast { Series::<B>::cast_with(p, &opts)? } else { p.convert_with(&opts)? })
    } else {
        assert_eq!(kind, K::CLASS_NAME);
        plain(&if is_cast { Series::<K>::cast_with(p, &opts)? } else { p.convert_with(&opts)? })
    })
}

fn method<B: Basis, K: Basis>(case: &Case, name: &str) -> Result<Outcome> {
    let p = series_of::<B>(case.arg(0));
    let number_at = |i: usize| number(case.arg(i));
    Ok(match name {
        "__call__" => match class_name(&case.arg(1)) {
            Some(_) => plain(&p.compose(&series_of::<B>(case.arg(1)))?),
            None => p.call(number_at(1))?.into(),
        },
        "mapparms" => {
            let (off, scl) = p.mapparms()?;
            Value::Tuple(vec![value(off), value(scl)])
        }
        "__len__" => p.len().into(),
        "degree" => p.degree().into(),
        "copy" => plain(&p.copy()?),
        "__neg__" => plain(&p.negative()?),
        "__pos__" => plain(&p),
        "trim" if case.num_args() + case.kwarg_names().len() == 1 => plain(&p.trim()?),
        "trim" => plain(&p.trim_with(&trim_opts(case))?),
        "truncate" => plain(&p.truncate(number_at(1))?),
        "cutdeg" => plain(&p.cutdeg(number_at(1))?),
        "deriv" => match case.opt_arg(1) {
            None => plain(&p.deriv()?),
            Some(m) => plain(&p.deriv_with(number(m))?),
        },
        "integ" if case.num_args() + case.kwarg_names().len() == 1 => plain(&p.integ()?),
        "integ" => {
            let mut opts = IntegOpts {
                k: constants_of(given(case, 2, "k")),
                lbnd: case.opt_kwarg("lbnd").map(number),
                ..Default::default()
            };
            if let Some(m) = given(case, 1, "m") {
                opts.m = number(m);
            }
            plain(&p.integ_with(&opts)?)
        }
        "linspace" => {
            let mut opts = SeriesLinspaceOpts {
                domain: interval(given(case, 2, "domain")),
                ..Default::default()
            };
            if let Some(n) = given(case, 1, "n") {
                opts.n = n.isize();
            }
            p.linspace_with(&opts)?.into()
        }
        "convert" => converted::<B, K>(&p, case)?,
        "roots" => {
            let expected = case.expected_arrays();
            within(&p.roots()?, expected.first(), bounds(case)[0])?.into()
        }
        "has_samecoef" => p.has_samecoef(&series_of::<B>(case.arg(1)))?.into(),
        "has_samedomain" | "has_samewindow" | "has_sametype" => {
            fn has<B: Basis, C: Basis>(p: &Series<B>, q: &Series<C>, name: &str) -> Result<bool> {
                match name {
                    "has_samedomain" => p.has_samedomain(q),
                    "has_samewindow" => p.has_samewindow(q),
                    _ => Ok(p.has_sametype(q)),
                }
            }
            let is_bool = name == "has_sametype";
            let same = if class_name(&case.arg(1)).as_deref() == Some(B::CLASS_NAME) {
                has(&p, &series_of::<B>(case.arg(1)), name)?
            } else {
                has(&p, &series_of::<K>(case.arg(1)), name)?
            };
            // `np.all` returns a NumPy scalar.
            if is_bool { same.into() } else { Value::NpScalar(NdArray::from_elem(same)) }
        }
        other => return unknown(other),
    })
}

fn series_opts(case: &Case, first: usize) -> SeriesOpts {
    SeriesOpts {
        domain: interval(given(case, first, "domain")),
        window: interval(given(case, first + 1, "window")),
        symbol: given(case, first + 2, "symbol").map_or("x".to_owned(), Arg::str),
        ..Default::default()
    }
}

fn constructor<B: Basis>(case: &Case, name: &str) -> Result<Outcome> {
    let alone = case.num_args() + case.kwarg_names().len() == 1;
    Ok(plain(&match name {
        "new" if alone => Series::<B>::new(case.arg(0).array_like())?,
        "new" => Series::<B>::new_with(case.arg(0).array_like(), &series_opts(case, 1))?,
        "identity" => Series::<B>::identity_with(&series_opts(case, 0))?,
        "basis" if alone => Series::<B>::basis(number(case.arg(0)))?,
        "basis" => Series::<B>::basis_with(number(case.arg(0)), &series_opts(case, 1))?,
        "fromroots" if alone => Series::<B>::fromroots(case.arg(0).array_like())?,
        "fromroots" => {
            let mut opts = FromrootsOpts {
                window: interval(given(case, 2, "window")),
                symbol: given(case, 3, "symbol").map_or("x".to_owned(), Arg::str),
                ..Default::default()
            };
            if let Some(domain) = given(case, 1, "domain") {
                opts.domain = interval(Some(domain));
            }
            Series::<B>::fromroots_with(case.arg(0).array_like(), &opts)?
        }
        other => return unknown(other),
    }))
}

/// Replay the methods, operators and constructors of the series of the basis `B`. `K` is the other
/// basis that appears in the cases.
pub fn series<B: Basis, K: Basis>(case: &Case) -> Result<Outcome> {
    let op = case.op();
    if let Some(name) = op.strip_prefix("p.") {
        return method::<B, K>(case, name);
    }
    if let Some(name) = op.strip_prefix("cls.") {
        return constructor::<B>(case, name);
    }
    match op {
        "new" => constructor::<B>(case, op),
        "convert" | "cast" => converted::<B, K>(&series_of(case.arg(0)), case),
        "list" => {
            let items = series_of::<B>(case.arg(0)).iter().collect::<Result<Vec<_>>>()?;
            Ok(Value::List(items.into_iter().map(Value::from).collect()))
        }
        op => operator::<B, K>(case, op).map_err(|e| renamed(e, case)),
    }
}

/// Replay the fits and the roots of series.
pub fn series_fits<B: Basis>(case: &Case) -> Result<Outcome> {
    if case.op() != "fit" {
        return series::<B, B>(case);
    }
    let (x, y, deg) = (case.arg(0), case.arg(1), case.arg(2));
    let (x, y, deg) = (x.array_like(), y.array_like(), deg.array_like());
    let (expected, bounds) = (case.expected_arrays(), bounds(case));
    let snapped = |mut p: Series<B>| -> Result<Value> {
        p.coef = within(&p.coef, expected.first(), bounds[0])?;
        Ok(plain(&p))
    };
    if case.num_args() + case.kwarg_names().len() == 4 {
        return snapped(Series::<B>::fit(x, y, deg)?);
    }
    let opts = SeriesFitOpts {
        domain: interval(given(case, 3, "domain")),
        rcond: case.opt_kwarg("rcond").map(number),
        full: case.opt_kwarg("full").is_some_and(Arg::bool),
        w: case.opt_kwarg("w").map(Arg::array_like),
        window: interval(case.opt_kwarg("window")),
        symbol: case.opt_kwarg("symbol").map_or("x".to_owned(), Arg::str),
        ..Default::default()
    };
    let fit = Series::<B>::fit_with(x, y, deg, &opts)?;
    let p = snapped(fit.series)?;
    Ok(match fit.status {
        None => p,
        Some(s) => Value::Tuple(vec![p, Value::Tuple(status(case, s)?)]),
    })
}
