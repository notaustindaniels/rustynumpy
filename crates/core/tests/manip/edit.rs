//! `insert`, `delete`, `flip`, `rot90`, `roll`, `trim_zeros` and the functions along an axis.

use rustynumpy_core::Result;
use rustynumpy_core::args::Axis;
use rustynumpy_core::manip::*;
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{either, now, position, value};

pub fn insert_case(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    let axis = || case.kwarg_or("axis", Axis::None, Arg::axis);
    match case.op() {
        "insert" => insert(&a, position(case.arg(1))?, value(case.arg(2)), axis()),
        "delete" => delete(&a, position(case.arg(1))?, axis()),
        other => return unknown(other),
    }
    .map(Value::from)
}

pub fn flip_case(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    match case.op() {
        "flip" => flip(&a, case.arg_or(1, Axis::None, Arg::axis)),
        "fliplr" => fliplr(&a),
        "flipud" => flipud(&a),
        "rot90" => {
            let default = Rot90Opts::default();
            let opts = Rot90Opts {
                k: case.kwarg_or("k", default.k, Arg::isize),
                axes: case.kwarg_or("axes", default.axes.clone(), Arg::axis),
                ..default
            };
            rot90_with(&a, &opts)
        }
        "roll" => roll(&a, value(case.arg(1)), case.kwarg_or("axis", Axis::None, Arg::axis)),
        "trim_zeros" => {
            let trim = case.kwarg_or("trim", Ok(TrimZeros::Both), |t| t.str().parse());
            let axis = case.kwarg_or("axis", Axis::None, Arg::axis);
            trim_zeros_with(&a, &TrimZerosOpts { trim: trim?, axis, ..Default::default() })
        }
        other => return unknown(other),
    }
    .map(Value::from)
}

pub fn along_axis_case(case: &Case) -> Result<Value> {
    let (a, indices) = (case.arg(0).array(), case.arg(1).array());
    match case.op() {
        "take_along_axis" => {
            let axis = either(case, 2, "axis", (-1).into(), Arg::axis);
            take_along_axis(&a, &indices, axis).map(Value::from)
        }
        "put_along_axis" => {
            put_along_axis(&a, &indices, value(case.arg(2)), case.arg(3).axis())?;
            Ok(Value::None)
        }
        other => unknown(other),
    }
}

fn inserts() -> Report {
    golden!("manip_insert").layout().report(insert_case)
}
fn flips() -> Report {
    golden!("manip_flip").layout().report(flip_case)
}
fn along_axis() -> Report {
    golden!("manip_along_axis").layout().report(along_axis_case)
}

#[test]
fn insert_golden() {
    now(inserts());
}
#[test]
fn flip_golden() {
    now(flips());
}
#[test]
fn along_axis_golden() {
    now(along_axis());
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(inserts());
    judge(flips());
    judge(along_axis());
}
