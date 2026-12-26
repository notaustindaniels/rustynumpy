//! Ufuncs, their reductions and `dtype=` with units.

use rustynumpy_core::Casting;
use rustynumpy_core::args::Axis;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFunc, UFuncOpts, table};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

pub fn ufunc(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|u| u.name() == name).expect("a ufunc of the table")
}

pub fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        mask: case.opt_kwarg("where").map(Arg::array),
        out: case.opt_kwarg("out").map(|out| Some(out.array())).into_iter().collect(),
        ..Default::default()
    };
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.pop().unwrap().into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

pub fn method(ufunc: &UFunc, name: &str, case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    let result = match name {
        "reduce" => {
            let opts = ReduceOpts {
                axis: case.kwarg_or("axis", Axis::One(0), Arg::axis),
                keepdims: case.kwarg_or("keepdims", false, Arg::bool),
                initial: case.opt_kwarg("initial").map_or(Initial::Default, |v| match v.value() {
                    Value::NpScalar(value) => Initial::Scalar(value.clone()),
                    _ => Initial::Value(v.operand()),
                }),
                where_: case.opt_kwarg("where").map(Arg::array),
                ..Default::default()
            };
            ufunc.reduce_with(&a, &opts)?
        }
        "accumulate" => ufunc.accumulate_with(&a, &AccumulateOpts::default())?,
        "reduceat" => ufunc.reduceat_with(&a, &case.arg(1).array(), &AccumulateOpts::default())?,
        other => return unknown(other).map(|_| Value::None),
    };
    Ok(result.into())
}

#[test]
#[cfg_attr(miri, ignore)]
fn ufuncs() {
    golden!("times_loops").layout().run(|case| match case.op().split_once('.') {
        Some((name, how)) => method(ufunc(name), how, case),
        None => call(ufunc(case.op()), case),
    });
}
