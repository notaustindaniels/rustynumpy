//! Loops over objects on whole arrays: `tools/golden/gen_object_loops.py`.

use rustynumpy_core::args::Axis;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::object::{ObjectRef, runtime};
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFunc};
use rustynumpy_core::{NdArray, Result, Scalar};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::{call, ufunc};

fn object_array(object: ObjectRef) -> NdArray {
    NdArray::from_scalar(&Scalar::Object(object))
}

fn method(ufunc: &UFunc, name: &str, case: &Case) -> Result<Value> {
    let a = case.arg(0);
    let axis = case.kwarg_or("axis", Axis::One(0), Arg::axis);
    let dtype = case.opt_kwarg("dtype").map(|d| TypeArg::Instance(d.dtype()));
    let out = case.opt_kwarg("out").map(Arg::array);
    if name == "reduce" {
        let initial = match case.opt_kwarg("initial") {
            None => Initial::Default,
            Some(arg) => match arg.value() {
                Value::None => Initial::None,
                // Reductions of objects start from the array itself.
                Value::Array(a) => Initial::Value(object_array(runtime().from_array(&a)?).into()),
                _ => Initial::Value(arg.operand()),
            },
        };
        let opts = ReduceOpts {
            axis,
            dtype,
            out,
            where_: case.opt_kwarg("where").map(Arg::array),
            keepdims: case.kwarg_or("keepdims", false, Arg::bool),
            initial,
            ..Default::default()
        };
        return ufunc.reduce_with(&a.array(), &opts).map(Value::from);
    }
    let opts = AccumulateOpts { axis, dtype, out, ..Default::default() };
    match name {
        "accumulate" => ufunc.accumulate_with(&a.array(), &opts),
        "reduceat" => ufunc.reduceat_with(&a.array(), &case.arg(1).array(), &opts),
        "outer" => ufunc.outer(a.operand(), case.arg(1).operand()),
        other => return unknown(other),
    }
    .map(Value::from)
}

pub fn answer(case: &Case) -> Result<Value> {
    let (name, method_name) = case.op().split_once('.').unwrap_or((case.op(), ""));
    let Some(ufunc) = ufunc(name) else { return unknown(name) };
    if method_name.is_empty() { call(ufunc, case) } else { method(ufunc, method_name, case) }
}

#[test]
fn loops() {
    golden!("object_loops").run(answer);
}
