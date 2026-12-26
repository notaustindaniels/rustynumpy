//! The functions of `tools/golden/gen_iterators.py`.

use rustynumpy_core::create::{self, IntoArray, Nested};
use rustynumpy_core::iter::{Arrayterator, Broadcast, BroadcastArgs, FlatIter};
use rustynumpy_core::iter::{NeighborhoodIter, Padding};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::scalar::Scalar;
use rustynumpy_core::{DType, Index, NdArray, Result, bail};
use rustynumpy_testkit::{Arg, Case, Outcome, Value};

/// The value, or the error as a tuple.
fn attempt<T: Into<Value>>(result: Result<T>) -> Value {
    match result {
        Ok(v) => v.into(),
        Err(e) => ("Err", e.kind().python_name(), e.message().to_string()).into(),
    }
}

/// An argument that NumPy converts to an array.
fn nested(arg: Arg<'_>) -> Nested {
    match arg.value() {
        Value::Array(a) => Nested::Array(a),
        Value::NpScalar(a) => Nested::Scalars(a),
        Value::Int(v) => PyInt::from(v).into_nested(),
        Value::List(_) => Nested::List(arg.items().into_iter().map(nested).collect()),
        Value::None => Nested::Values(NdArray::zeros((), DType::OBJECT).unwrap()),
        _ => Nested::Values(arg.array_like()),
    }
}

/// An index as the Python layer builds it: lists and the like are converted first.
fn index(arg: Arg<'_>) -> Result<Vec<Index>> {
    let entry = |arg: Arg<'_>| match arg.value() {
        Value::List(_) | Value::Float(_) | Value::Str(_) => {
            FlatIter::index_from_list(create::array(nested(arg))?)
        }
        Value::NpScalar(a) => FlatIter::index_from_list(a),
        _ => Ok(arg.index().remove(0)),
    };
    match arg.value() {
        Value::Tuple(v) if matches!(v[..], [Value::Ellipsis]) => Ok(vec![]),
        Value::Tuple(_) => {
            let items = arg.items().into_iter();
            let truth = |arg: Arg<'_>| FlatIter::index_from_list(create::array(arg.bool())?);
            items
                .map(|a| if let Value::Bool(_) = a.value() { truth(a) } else { entry(a) })
                .collect()
        }
        _ => Ok(vec![entry(arg)?]),
    }
}

fn moved(case: &Case) -> Result<FlatIter> {
    let it = case.arg(0).array().flat()?;
    for _ in 0..case.kwarg_or("steps", 0, Arg::usize) {
        it.next_value().unwrap()?;
    }
    Ok(it)
}

fn position(it: &FlatIter) -> (Value, Value) {
    (it.index().into(), Value::from(&it.coords()[..]))
}

pub fn flat_get(case: &Case) -> Result<Outcome> {
    let it = moved(case)?;
    let result = attempt(index(case.arg(1)).and_then(|index| it.get(index)));
    let (at, coords) = position(&it);
    Ok((result, at, coords).into())
}

pub fn flat_set(case: &Case) -> Result<Outcome> {
    let it = moved(case)?;
    let value = nested(case.arg(2));
    let index = || {
        // Python's part comes after this check.
        if !it.base().is_writeable() {
            case.arg(1).value();
            bail!(Value, "underlying array is read-only");
        }
        index(case.arg(1))
    };
    let result = attempt(index().and_then(|index| it.set(index, value)).map(|()| Value::None));
    Ok((result, it.index()).into())
}

pub fn flat_assign(case: &Case) -> Result<Outcome> {
    case.arg(0).array().set_flat(nested(case.arg(1)))?;
    Ok(().into())
}

pub fn flat_walk(case: &Case) -> Result<Outcome> {
    let a = case.arg(0).array();
    let it = a.flat()?;
    let mut places = vec![position(&it).into()];
    let out = NdArray::zeros(a.size(), a.dtype())?;
    let mut n = 0;
    while let Some(v) = it.next_value() {
        out.set_i(n, v?)?;
        n += 1;
        places.push(Value::from(position(&it)));
    }
    let same = it.base().data_ptr() == a.data_ptr() && it.base().shape() == a.shape();
    Ok((out, places, it.len(), same).into())
}

pub fn flat_array(case: &Case) -> Result<Outcome> {
    let it = case.arg(0).array().flat()?;
    Ok((it.to_array()?, it.copy()?).into())
}

fn scalars(values: Vec<Scalar>, b: &Broadcast) -> Result<Value> {
    let item = |(v, it): (Scalar, &FlatIter)| {
        let out = NdArray::zeros((), it.base().dtype())?;
        out.set(&[], v).map(|()| out)
    };
    Ok(values.into_iter().zip(b.iters()).map(item).collect::<Result<Vec<_>>>()?.into())
}

pub fn broadcast(case: &Case) -> Result<Outcome> {
    let mut args: Vec<Nested> = case.arg(0).items().into_iter().map(nested).collect();
    let b = match case.opt_arg(1) {
        None => Broadcast::new(args)?,
        Some(groups) => {
            let mut cuts = groups.items().into_iter().map(Arg::usize).collect::<Vec<_>>();
            cuts.push(args.len());
            let mut groups = vec![];
            for i in 0..cuts.len() {
                let rest = args.split_off(cuts[i] - if i > 0 { cuts[i - 1] } else { 0 });
                groups.push(Broadcast::new(std::mem::replace(&mut args, rest))?);
            }
            let all = groups.iter().try_fold(BroadcastArgs::new(), |a, b| a.broadcast(b))?;
            Broadcast::from_args(all)?
        }
    };
    let mut seen: Vec<Value> = vec![];
    while seen.len() <= 30
        && let Some(values) = b.next_values()
    {
        let places: Vec<Value> = b.iters().iter().map(|it| position(it).into()).collect();
        seen.push((scalars(values?, &b)?, b.index(), places).into());
    }
    b.reset();
    let shapes: Vec<Value> = b.iters().iter().map(|it| it.base().shape().into()).collect();
    let (ndim, index) = (b.ndim(), b.index());
    Ok(Value::Tuple(vec![
        b.shape().into(),
        ndim.into(),
        ndim.into(),
        b.size().into(),
        b.numiter().into(),
        seen.into(),
        index.into(),
        shapes.into(),
    ]))
}

pub fn two_iterators(case: &Case) -> Result<Outcome> {
    let b = Broadcast::new([case.arg(0).array(), case.arg(1).array()])?;
    b.next_values().unwrap()?;
    let it = b.iters()[0].clone_handle();
    let out = vec![
        Value::from(it.len()),
        it.get(..)?.into(),
        it.get(-1)?.into(),
        it.index().into(),
        attempt(it.get(b.size() as isize)),
        it.copy()?.into(),
        it.to_array()?.into(),
    ];
    // Size one: the iterator of the object is back at the start, the object is not.
    let _ = b.next_values();
    let next = NdArray::from_scalar(&it.next_value().unwrap()?);
    Ok((out, next, it.index(), b.index()).into())
}

pub fn arrayterator(case: &Case) -> Result<Outcome> {
    let mut it = Arrayterator::new(&case.arg(0).array(), case.arg(1).opt_isize());
    for index in case.opt_arg(2).map(Arg::items).unwrap_or_default() {
        it = it.slice(index.index())?;
    }
    let mut blocks = vec![];
    let mut result = Ok(Value::None);
    for block in it.blocks() {
        match block {
            Ok(b) => blocks.push(b),
            Err(e) => {
                result = Err(e);
                break;
            }
        }
        if blocks.len() > 60 {
            break;
        }
    }
    let elements = || {
        let values = it.flat().collect::<Result<Vec<_>>>()?;
        let out = NdArray::zeros(values.len(), it.var().dtype())?;
        for (i, v) in values.into_iter().enumerate() {
            out.set_i(i, v)?;
        }
        Ok(out)
    };
    let wanted = case.opt_arg(3).is_none_or(Arg::bool);
    Ok(Value::Tuple(vec![
        it.shape().into(),
        it.start().into(),
        it.stop().into(),
        it.step().into(),
        blocks.into(),
        attempt(result),
        attempt(it.to_array()),
        if wanted { attempt(elements()) } else { Value::None },
    ]))
}

fn bounds(arg: Arg<'_>) -> Vec<(isize, isize)> {
    arg.isizes().chunks(2).map(|b| (b[0], b[1])).collect()
}

fn padding(mode: usize, fill: Option<NdArray>) -> Padding {
    match mode {
        0 => Padding::Zero,
        1 => Padding::One,
        2 => Padding::Constant(fill.expect("a value")),
        3 => Padding::Circular,
        4 => Padding::Mirror,
        _ => panic!("no such mode"),
    }
}

pub fn neighborhood(case: &Case) -> Result<Outcome> {
    let (fill, mode) = (case.arg(2).array(), case.arg(3).usize());
    let start = case.arg(4).isize();
    let (a, bounds) = (case.arg(0).array(), bounds(case.arg(1)));
    if bounds.len() == a.ndim() && start >= a.size() as isize {
        bail!(Value, "start index not compatible with x input");
    }
    let it = a.flat()?;
    let around = NeighborhoodIter::new(&it, &bounds, &padding(mode, Some(fill)))?;
    it.goto(start)?;
    let mut out = vec![];
    while it.index() < it.len() as isize {
        out.push(around.to_array()?);
        it.next_value();
    }
    Ok(out.into())
}

pub fn stacked(case: &Case) -> Result<Outcome> {
    let it = case.arg(0).array().flat()?;
    let mode = |i: usize| padding(case.arg(i).usize(), None);
    let inner = NeighborhoodIter::new(&it, &bounds(case.arg(1)), &mode(2))?;
    let outer = NeighborhoodIter::stacked(&inner, &bounds(case.arg(3)), &mode(4))?;
    let mut out = vec![];
    for _ in 0..inner.size() {
        out.push(outer.to_array()?);
        inner.advance();
    }
    Ok(out.into())
}
