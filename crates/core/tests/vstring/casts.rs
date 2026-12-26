//! Conversions between `StringDType` and all other dtypes, and storing single values.

use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::create::{
    ArrayOpts, CopytoOpts, FullOpts, array_with, copyto_with, full_with,
};
use rustynumpy_core::dtype::can_cast;
use rustynumpy_core::error::Result;
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use crate::nested::{nested, operand};

fn convert(case: &Case) -> Result<Value> {
    let array = || case.arg(0).array();
    match case.op() {
        "astype" => {
            let defaults = AstypeOpts::default();
            let casting = case.kwarg_or("casting", defaults.casting, Arg::casting);
            let opts = AstypeOpts { casting, ..defaults };
            array().astype_with(case.arg(1).dtype(), &opts).map(Value::from)
        }
        "copyto" => {
            let defaults = CopytoOpts::default();
            let opts = CopytoOpts {
                casting: case.kwarg_or("casting", defaults.casting, Arg::casting),
                where_: case.opt_kwarg("where").map(Arg::array),
                ..defaults
            };
            copyto_with(&array(), operand(case.arg(1)), &opts).map(Value::from)
        }
        "can_cast" => {
            let (from, to) = (case.arg(0).dtype(), case.arg(1).dtype());
            can_cast(&from, &to, case.arg(2).casting()).map(Value::from)
        }
        other => unknown(other),
    }
}

fn store(case: &Case) -> Result<Value> {
    match case.op() {
        "setitem" => {
            let a = case.arg(0).array();
            a.set_i(&case.arg(1).index()[..], nested(case.arg(2).value())).map(Value::from)
        }
        "fill" => case.arg(0).array().fill(nested(case.arg(1).value())).map(Value::from),
        "array" => {
            let opts = ArrayOpts { dtype: Some(case.kwarg("dtype").dtype()), ..Default::default() };
            array_with(nested(case.arg(0).value()), &opts).map(Value::from)
        }
        "full" => {
            let opts = FullOpts { dtype: Some(case.kwarg("dtype").dtype()), ..Default::default() };
            full_with(&case.arg(0).shape()[..], operand(case.arg(1)), &opts).map(Value::from)
        }
        other => unknown(other),
    }
}

#[test]
fn conversions() {
    golden!("vstring_casts").run(convert);
}

#[test]
#[ignore = "late: needs F-object"]
fn conversions_of_objects() {
    golden!("vstring_casts_object").run(convert);
}

#[test]
fn single_values_and_lists() {
    golden!("vstring_items").run(store);
}
