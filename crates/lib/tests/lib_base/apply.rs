//! `apply_along_axis`, `apply_over_axes` and `vectorize`.

use std::cell::{Cell, RefCell};

use rustynumpy_core::args::Axis;
use rustynumpy_core::create::{IntoArray, Nested, arange, asfortranarray};
use rustynumpy_core::errstate;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::sorting::sort;
use rustynumpy_core::{DType, Index, NdArray, Operand, Result, Scalar, bail, c128, s, umath};
use rustynumpy_lib::apply::*;
use rustynumpy_math::fpe::FpFlags;
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{now, operand, tuple, value};

/// `x[:, None] * y`
fn outer(x: &NdArray, y: &NdArray) -> Result<NdArray> {
    umath::multiply(x.i(s![.., Index::NewAxis])?, y)
}

/// The functions of the generator for `apply_along_axis`.
fn along(name: &str, x: &NdArray, call: usize) -> Result<Nested> {
    Ok(match name {
        "sum" => x.sum(None)?.into_nested(),
        "same" => x.into_nested(),
        "sort" => sort(x, -1)?.into_nested(),
        "ends" => x.i([0i64, -1])?.into_nested(),
        "outer" => outer(x, x)?.into_nested(),
        "one" => 1i64.into_nested(),
        "half" => 0.5f64.into_nested(),
        "list" => [1i64, 2, 3].into_nested(),
        "empty" => x.i(s![..0])?.into_nested(),
        "fortran" => asfortranarray(outer(x, x)?)?.into_nested(),
        "growing" => arange(0, call, 1)?.into_nested(),
        "fails" => bail!(Value, "no"),
        other => panic!("unknown function {other}"),
    })
}

fn over(name: &str, x: &NdArray, axis: isize) -> Result<NdArray> {
    let keep = rustynumpy_core::reductions::SumOpts { keepdims: true, ..Default::default() };
    match name {
        "sum" => x.sum(axis),
        "keep" => rustynumpy_core::reductions::sum_with(x, axis, &keep),
        "max" => x.max(axis),
        "all" => x.sum(None),
        "more" => x.i(Index::NewAxis),
        other => panic!("unknown function {other}"),
    }
}

/// `_Py_c_quot`, which rounds in other places than NumPy's ufunc.
fn quotient(a: c128, b: c128) -> c128 {
    if b.re.abs() >= b.im.abs() {
        let ratio = b.im / b.re;
        let denominator = b.re + b.im * ratio;
        c128::new((a.re + a.im * ratio) / denominator, (a.im - a.re * ratio) / denominator)
    } else {
        let ratio = b.re / b.im;
        let denominator = b.re * ratio + b.im;
        c128::new((a.re * ratio + a.im) / denominator, (a.im * ratio - a.re) / denominator)
    }
}

/// What Python's operators do with elements: numbers without a dtype follow Python's rules.
fn compute(op: char, a: &Operand, b: &Operand) -> Result<Operand> {
    use WeakScalar::*;
    if let (Operand::Weak(x), Operand::Weak(y)) = (a, b) {
        if let (Int(x), Int(y)) = (x, y) {
            let (x, y) = (x.to_bigint(), y.to_bigint());
            match op {
                '+' => return Ok(PyInt::from(x + y).into()),
                '-' => return Ok(PyInt::from(x - y).into()),
                '*' => return Ok(PyInt::from(x * y).into()),
                _ => {}
            }
        }
        let float = |v: &WeakScalar| match v {
            Int(v) => v.to_f64().map(Some),
            Float(v) => Ok(Some(*v)),
            Complex(_) => Ok(None),
        };
        if let (Some(x), Some(y)) = (float(x)?, float(y)?) {
            return Ok(match op {
                '+' => x + y,
                '-' => x - y,
                '*' => x * y,
                _ if y == 0.0 => {
                    let both = matches!((a, b), (Operand::Weak(Int(_)), Operand::Weak(Int(_))));
                    let text = if both { "division by zero" } else { "float division by zero" };
                    bail!(ZeroDivision, "{text}")
                }
                _ => x / y,
            }
            .into());
        }
        let complex = |v: &WeakScalar| match v {
            Complex(v) => Ok(*v),
            v => float(v).map(|v| c128::new(v.unwrap(), 0.0)),
        };
        let (x, y) = (complex(x)?, complex(y)?);
        if op != '/' {
            return Ok(match op {
                '+' => x + y,
                '-' => x - y,
                _ => c128::new(x.re * y.re - x.im * y.im, x.re * y.im + x.im * y.re),
            }
            .into());
        }
        if y.re == 0.0 && y.im == 0.0 {
            bail!(ZeroDivision, "complex division by zero");
        }
        return Ok(quotient(x, y).into());
    }
    Ok(match op {
        '+' => umath::add(a, b)?,
        '-' => {
            let difference = umath::subtract(a, b)?;
            if difference.dtype().kind() == 'u' && !is_bool(a) && umath::greater(b, a)?.item()? {
                errstate::report("scalar subtract", FpFlags::OVERFLOW)?;
            }
            difference
        }
        '*' => umath::multiply(a, b)?,
        _ => umath::divide(a, b)?,
    }
    .into())
}

fn is_bool(v: &Operand) -> bool {
    matches!(v, Operand::Array(a) if a.dtype().num().is_bool())
}

/// `bool` counts as an integer in Python's arithmetic, but not in NumPy's.
fn plain(v: &Operand, probing: bool) -> Operand {
    match v {
        Operand::Array(a) if a.dtype().num().is_bool() && !probing => {
            (a.item::<bool>().unwrap() as i64).into()
        }
        v => v.clone(),
    }
}

/// `str(a)` for integers and strings
fn text(v: &Operand) -> Result<Nested> {
    Ok(match v {
        Operand::Weak(WeakScalar::Int(v)) => v.to_string().into_nested(),
        Operand::Array(a) if a.dtype().kind() == 'U' => Nested::Values(a.clone()),
        Operand::Array(a) if a.dtype().kind() == 'S' => {
            let Scalar::Bytes(text) = a.to_scalar()? else { unreachable!() };
            format!("b'{}'", String::from_utf8(text).unwrap()).into_nested()
        }
        Operand::Array(a) => format!("{a}").into_nested(),
        other => panic!("{other:?}"),
    })
}

fn first_array(args: &[Operand]) -> Result<NdArray> {
    args[0].to_array()
}

/// The functions of the generator for `vectorize`.
///
/// Elements come as NumPy's scalars when `vectorize` is `probing` for the dtypes.
fn element(name: &str, args: &[Operand], probing: bool) -> Result<Nested> {
    let binary = |op| compute(op, &plain(&args[0], probing), &plain(&args[1], probing));
    let one = |op, v: Operand| compute(op, &plain(&args[0], probing), &v);
    Ok(match name {
        "add" => binary('+')?.into_nested(),
        "sub" => binary('-')?.into_nested(),
        "div" => binary('/')?.into_nested(),
        "same" => args[0].clone().into_nested(),
        "double" => one('*', 2.into())?.into_nested(),
        "half" => one('/', 2.into())?.into_nested(),
        "addsub" => Nested::Tuple(vec![binary('+')?.into_nested(), binary('-')?.into_nested()]),
        "pair" => (args[0].clone(), 2.5).into_nested(),
        "one" => 1i64.into_nested(),
        "text" => text(&args[0])?,
        "greater" => {
            let number = |v: &Operand| match v {
                Operand::Weak(WeakScalar::Int(v)) => v.to_f64(),
                Operand::Weak(WeakScalar::Float(v)) => Ok(*v),
                other => other.to_array()?.astype(DType::F64)?.item(),
            };
            let greater = number(&args[0])? > number(&args[1])?;
            if probing { NdArray::from_elem(greater).into_nested() } else { greater.into_nested() }
        }
        "list" => [1i64, 2].into_nested(),
        "vector" => NdArray::from([1.0, 2.0]).into_nested(),
        "scalar" => first_array(args)?.astype(DType::F32)?.into_nested(),
        "nan" => f64::NAN.into_nested(),
        "big" => PyInt::from(1i128 << 70).into_nested(),
        "nothing" => 7i64.into_nested(),
        "single" => Nested::Tuple(vec![args[0].clone().into_nested()]),
        "fails" => bail!(Value, "no"),
        "sum" => first_array(args)?.sum(None)?.into_nested(),
        "sum0" => first_array(args)?.sum(0)?.into_nested(),
        "inner" => umath::multiply(&args[0], &args[1])?.sum(None)?.into_nested(),
        "reverse" => first_array(args)?.i(s![..;-1])?.into_nested(),
        "outer" => outer(&args[0].to_array()?, &args[1].to_array()?)?.into_nested(),
        "minmax" => {
            let a = first_array(args)?;
            (a.min(None)?, a.max(None)?).into_nested()
        }
        "arange" => arange(0, 3, 1)?.into_nested(),
        other => panic!("unknown function {other}"),
    })
}

fn keywords(name: &str, args: &[Operand], kwargs: &Kwargs) -> Result<Nested> {
    let get = |i: usize, name: &str, default: Option<i64>| -> Operand {
        let named = kwargs.iter().find(|(k, _)| k == name).map(|(_, v)| v.clone());
        args.get(i).cloned().or(named).or(default.map(Operand::from)).expect("given")
    };
    Ok(match name {
        "power" => {
            let (a, b) = (get(0, "a", None), get(1, "b", Some(2)));
            let two = matches!(&b, Operand::Weak(WeakScalar::Int(b)) if b.as_i64() == Some(2));
            compute('*', &a, if two { &a } else { &b })?
        }
        "polyval" => {
            let (p, x) = (get(0, "p", None).to_array()?, get(1, "x", None));
            // The coefficients are a Python list.
            let entry = |i: i64| -> Result<Operand> {
                let p = p.i(i)?;
                Ok(if p.dtype().kind() == 'f' {
                    p.item::<f64>()?.into()
                } else {
                    p.item::<i64>()?.into()
                })
            };
            compute('+', &compute('*', &entry(0)?, &x)?, &entry(1)?)?
        }
        "combine" => {
            let product = compute('*', &get(1, "b", Some(1)), &get(2, "c", Some(10)))?;
            compute('+', &get(0, "a", None), &product)?
        }
        other => panic!("unknown function {other}"),
    }
    .into_nested())
}

fn options(case: &Case) -> VectorizeOpts {
    let otypes = case.opt_kwarg("otypes").map(|o| match o.value() {
        Value::Str(_) => Otypes::from(&o.str()[..]),
        _ => Otypes::DTypes(o.items().into_iter().map(Arg::dtype).collect()),
    });
    let excluded = case.kwarg_or("excluded", Vec::new(), |list| {
        list.items()
            .into_iter()
            .map(|e| match e.value() {
                Value::Str(_) => Excluded::from(&e.str()[..]),
                _ => Excluded::Position(e.usize()),
            })
            .collect()
    });
    VectorizeOpts {
        otypes,
        excluded,
        cache: case.kwarg_or("cache", false, Arg::bool),
        signature: case.opt_kwarg("signature").map(Arg::str),
        ..Default::default()
    }
}

/// One result, or a tuple.
fn results(case: &Case, mut arrays: Vec<NdArray>) -> Value {
    // With fewer dtypes than results, there are only results for these.
    let several = case.opt_kwarg("signature").is_some_and(|s| {
        let (_, outputs) = s.str().split_once("->").map(|x| (x.0.len(), x.1.to_owned())).unwrap();
        outputs.contains("),")
    });
    if arrays.len() == 1 && !several { arrays.remove(0).into() } else { tuple(arrays) }
}

/// Is the next call the one that finds out the dtypes?
fn is_probe(case: &Case, calls: &Cell<i64>) -> bool {
    calls.set(calls.get() + 1);
    calls.get() == 1 && case.opt_kwarg("otypes").is_none() && case.opt_kwarg("signature").is_none()
}

fn case(case: &Case) -> Result<Value> {
    let operands =
        |i: usize| -> Vec<Operand> { case.arg(i).items().into_iter().map(operand).collect() };
    match case.op() {
        "apply_along_axis" => {
            let name = case.arg(0).str();
            let mut call = 0;
            let f = |x: &NdArray| {
                call += 1;
                along(&name, x, call)
            };
            apply_along_axis(f, case.arg(1).isize(), value(case.arg(2))).map(Value::from)
        }
        "apply_over_axes" => {
            let name = case.arg(0).str();
            let axes: Axis = case.arg(2).axis();
            apply_over_axes(|x, axis| over(&name, x, axis), case.arg(1).array(), axes)
                .map(Value::from)
        }
        "vectorize" => {
            let name = case.arg(0).str();
            let calls = Cell::new(0);
            let function = |a: &[Operand]| element(&name, a, is_probe(case, &calls));
            let function = Vectorize::with_opts(function, &options(case));
            let args = operands(1);
            function?.call_with(&args, &[]).map(|out| results(case, out))
        }
        "vectorize_kwargs" => {
            let name = case.arg(0).str();
            let function =
                Vectorize::with_kwargs(|a, kwargs| keywords(&name, a, kwargs), &options(case))?;
            let kwargs: Vec<(String, Operand)> =
                case.arg(2).entries().into_iter().map(|(k, v)| (k, operand(v))).collect();
            function.call_with(&operands(1), &kwargs).map(|out| results(case, out))
        }
        "vectorize_calls" => {
            let (name, count) = (case.arg(0).str(), Cell::new(0i64));
            let function = |a: &[Operand]| element(&name, a, is_probe(case, &count));
            let out = Vectorize::with_opts(function, &options(case))?.call(&operands(1))?;
            Ok(Value::Tuple(vec![out.into(), count.get().into()]))
        }
        "vectorize_trace" => {
            let seen = RefCell::new(Vec::<Vec<i64>>::new());
            let function = |a: &[Operand]| {
                let numbers = a.iter().map(|v| v.to_array()?.item::<i64>());
                seen.borrow_mut().push(numbers.collect::<Result<_>>()?);
                Ok(1i64)
            };
            Vectorize::with_opts(function, &options(case))?.call(&operands(0))?;
            let seen = seen.into_inner();
            if seen.is_empty() {
                return Ok(NdArray::from(Vec::<f64>::new()).into());
            }
            rustynumpy_core::create::array(seen).map(Value::from)
        }
        other => unknown(other),
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(golden!("apply").layout().report(case));
}

#[test]
fn golden_apply() {
    now(golden!("apply").layout().report(case));
}
