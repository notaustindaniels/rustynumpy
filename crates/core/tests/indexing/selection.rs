//! `take`, `put`, `choose`, `repeat`, `nonzero`, `where` and their relatives.

use rustynumpy_core::args::{Axis, Order};
use rustynumpy_core::create::{Nested, asarray};
use rustynumpy_core::index::funcs::*;
use rustynumpy_core::{NdArray, Operand, Result};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::gaps::now;
use crate::nested::{nested, operand};

fn mode(case: &Case) -> Result<ClipMode> {
    case.kwarg_or("mode", Ok(ClipMode::Raise), |m| m.str().parse())
}
fn out(case: &Case) -> Option<NdArray> {
    case.kwarg_or("out", None, |a| a.opt_array())
}
fn axis(case: &Case) -> Axis {
    case.kwarg_or("axis", Axis::None, Arg::axis)
}
fn value(case: &Case, i: usize) -> Nested {
    nested(case.arg(i).value())
}
fn like(case: &Case, i: usize) -> Result<NdArray> {
    asarray(value(case, i))
}
/// NumPy returns arrays without axes as scalars.
fn scalar(a: NdArray) -> Value {
    if a.ndim() == 0 { Value::NpScalar(a) } else { a.into() }
}

pub fn take_case(case: &Case) -> Result<Value> {
    let (axis, out) = (axis(case), out(case));
    let keeps_out = out.is_some();
    let result = match case.op() {
        "take" => {
            let (a, indices) = (like(case, 0)?, value(case, 1));
            let opts = TakeOpts { out, mode: mode(case)?, ..Default::default() };
            take_with(&a, indices, axis, &opts)?
        }
        "compress" => {
            let opts = CompressOpts { out, ..Default::default() };
            compress_with(value(case, 0), &like(case, 1)?, axis, &opts)?
        }
        "extract" => extract(value(case, 0), &like(case, 1)?)?,
        other => return unknown(other),
    };
    Ok(if keeps_out { result.into() } else { scalar(result) })
}

pub fn put_case(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    match case.op() {
        "put" => {
            let (indices, values) = (value(case, 1), value(case, 2));
            put_with(&a, indices, values, &PutOpts { mode: mode(case)?, ..Default::default() })?;
        }
        "putmask" => putmask(&a, value(case, 1), value(case, 2))?,
        "place" => place(&a, value(case, 1), value(case, 2))?,
        other => return unknown(other),
    }
    Ok(Value::None)
}

pub fn choose_case(case: &Case) -> Result<Value> {
    let choices = case.arg(1);
    let choices = if choices.is_array() {
        Sequence::Array(choices.array())
    } else {
        choices.items().into_iter().map(operand).collect::<Vec<Operand>>().into()
    };
    let out = out(case);
    let keeps_out = out.is_some();
    let a = value(case, 0);
    let opts = ChooseOpts { out, mode: mode(case)?, ..Default::default() };
    let result = choose_with(a, choices, &opts)?;
    Ok(if keeps_out { result.into() } else { scalar(result) })
}

pub fn repeat_case(case: &Case) -> Result<Value> {
    repeat(&like(case, 0)?, value(case, 1), axis(case)).map(Value::from)
}

/// Positions along each axis, as a tuple.
fn tuple(arrays: Vec<NdArray>) -> Value {
    Value::Tuple(arrays.into_iter().map(Value::from).collect())
}

pub fn nonzero_case(case: &Case) -> Result<Value> {
    let a = like(case, 0)?;
    Ok(match case.op() {
        "nonzero" => tuple(nonzero(&a)?),
        "where" => match where_with(&a, &WhereOpts::default())? {
            Where::Positions(positions) => tuple(positions),
            Where::Array(a) => a.into(),
        },
        "flatnonzero" => flatnonzero(&a)?.into(),
        "argwhere" => argwhere(&a)?.into(),
        "count_nonzero" => {
            let keepdims = case.kwarg_or("keepdims", false, Arg::bool);
            let opts = CountNonzeroOpts { axis: axis(case), keepdims, ..Default::default() };
            scalar(count_nonzero_with(&a, &opts)?)
        }
        other => return unknown(other),
    })
}

pub fn where_case(case: &Case) -> Result<Value> {
    let condition = value(case, 0);
    match case.op() {
        "where" => where_(condition, operand(case.arg(1)), operand(case.arg(2))).map(Value::from),
        "where one" => {
            let opts = WhereOpts { x: Some(operand(case.arg(1))), ..Default::default() };
            where_with(condition, &opts).map(|_| Value::None)
        }
        other => unknown(other),
    }
}

pub fn diagonal_case(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    let number = |i, default| case.arg_or(i, default, Arg::isize);
    let opts = DiagonalOpts {
        offset: number(1, 0),
        axis1: number(2, 0),
        axis2: number(3, 1),
        ..Default::default()
    };
    diagonal_with(&a, &opts).map(Value::from)
}

pub fn multi_index_case(case: &Case) -> Result<Value> {
    let order = case.kwarg_or("order", Order::C, Arg::order);
    match case.op() {
        "ravel_multi_index" => {
            let (index, dims) = (case.arg(0), case.arg(1).shape());
            let index = if index.is_array() {
                Sequence::Array(index.array())
            } else {
                Sequence::List(index.items().into_iter().map(operand).collect())
            };
            let mode = case.kwarg_or("mode", Ok(ClipModes::default()), |m| match m.value() {
                Value::Str(_) => m.str().parse().map(ClipModes::All),
                _ => {
                    let modes = m.items().into_iter().map(|m| m.str().parse());
                    modes.collect::<Result<_>>().map(ClipModes::Each)
                }
            })?;
            let opts = RavelMultiIndexOpts { mode, order, ..Default::default() };
            ravel_multi_index_with(index, dims, &opts).map(scalar)
        }
        "unravel_index" => {
            let arrays = unravel_index_order(value(case, 0), case.arg(1).shape(), order)?;
            Ok(Value::Tuple(arrays.into_iter().map(scalar).collect()))
        }
        other => unknown(other),
    }
}

macro_rules! topics {
    ($($test:ident $report:ident $topic:literal $replay:ident;)*) => {
        $(fn $report() -> Report {
            golden!($topic).layout().report($replay)
        }
        #[test]
        fn $test() {
            now($report());
        })*

        pub fn all(judge: &dyn Fn(Report)) {
            $(judge($report());)*
        }
    };
}

topics! {
    take_golden take_report "take" take_case;
    put_golden put_report "put" put_case;
    choose_golden choose_report "choose" choose_case;
    repeat_golden repeat_report "repeat" repeat_case;
    nonzero_golden nonzero_report "nonzero" nonzero_case;
    where_golden where_report "where" where_case;
    diagonal_golden diagonal_report "diagonal" diagonal_case;
    multi_index_golden multi_index_report "multi_index" multi_index_case;
}
