//! `stack` and its relatives, `block`, `split`, `tile`, `append`.

use rustynumpy_core::args::Axis;
use rustynumpy_core::manip::*;
use rustynumpy_core::{Casting, NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{list, now, tuple, value};

pub fn stack_case(case: &Case) -> Result<Value> {
    if case.op() == "unstack" {
        let axis = case.kwarg_or("axis", 0.into(), Arg::axis);
        return unstack(&case.arg(0).array(), axis).map(tuple);
    }
    let arrays = case.arg(0).arrays();
    let dtype = case.kwarg_or("dtype", None, Arg::opt_dtype);
    let casting = case.kwarg_or("casting", Casting::SameKind, Arg::casting);
    let opts = JoinOpts { dtype: dtype.clone(), casting, ..Default::default() };
    match case.op() {
        "stack" => {
            let axis = crate::either(case, 1, "axis", 0.into(), Arg::axis);
            let out = case.kwarg_or("out", None, Arg::opt_array);
            stack_with(&arrays, axis, &StackOpts { out, dtype, casting, ..Default::default() })
        }
        "vstack" => vstack_with(&arrays, &opts),
        "hstack" => hstack_with(&arrays, &opts),
        "dstack" => dstack(&arrays),
        "column_stack" => column_stack(&arrays),
        other => return unknown(other),
    }
    .map(Value::from)
}

fn blocks(value: Value) -> Result<Block> {
    Ok(match value {
        Value::List(items) => {
            Block::List(items.into_iter().map(blocks).collect::<Result<Vec<Block>>>()?)
        }
        item => rustynumpy_core::create::asarray(crate::nested(item))?.into(),
    })
}

pub fn block_case(case: &Case) -> Result<Value> {
    let arrays = blocks(case.arg(0).value())?;
    match case.op() {
        "block" => block(arrays).map(Value::from),
        "block_slicing" => block_slicing(arrays).map(Value::from),
        "block_concatenate" => block_concatenate(arrays).map(Value::from),
        "block shape" => {
            let shape = block(arrays)?.shape().to_vec();
            Ok(Value::Tuple(shape.into_iter().map(Value::from).collect()))
        }
        other => unknown(other),
    }
}

fn sections(arg: Arg) -> Result<Sections> {
    Ok(match arg.value() {
        Value::Int(_) => arg.isize().into(),
        Value::List(_) | Value::Tuple(_) => arg.isizes().into(),
        Value::Array(a) | Value::NpScalar(a) => Sections::try_from(&a)?,
        _ => panic!("not a number of sections"),
    })
}

fn repeats(arg: Arg) -> Vec<isize> {
    match arg.value() {
        Value::Array(a) => a.to_vec::<i64>().unwrap().into_iter().map(|n| n as isize).collect(),
        _ => arg.isizes(),
    }
}

pub fn split_case(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    match case.op() {
        "tile" => return tile(&a, repeats(case.arg(1))).map(Value::from),
        "append" => {
            let axis = case.kwarg_or("axis", Axis::None, Arg::axis);
            return append(&a, value(case.arg(1)), axis).map(Value::from);
        }
        _ => {}
    }
    let parts = |sections: Sections| -> Result<Vec<NdArray>> {
        let axis = case.kwarg_or("axis", 0.into(), Arg::axis);
        match case.op() {
            "split" => split(&a, sections, axis),
            "array_split" => array_split(&a, sections, axis),
            "hsplit" => hsplit(&a, sections),
            "vsplit" => vsplit(&a, sections),
            "dsplit" => dsplit(&a, sections),
            other => unknown(other).map(|_| vec![]),
        }
    };
    parts(sections(case.arg(1))?).map(list)
}

fn stacks() -> Report {
    golden!("manip_stack").layout().report(stack_case)
}
fn block_report() -> Report {
    golden!("manip_block").layout().report(block_case)
}
fn splits() -> Report {
    golden!("manip_split").layout().report(split_case)
}

#[test]
fn stack_golden() {
    now(stacks());
}
#[test]
fn block_golden() {
    now(block_report());
}
#[test]
fn split_golden() {
    now(splits());
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(stacks());
    judge(block_report());
    judge(splits());
}
