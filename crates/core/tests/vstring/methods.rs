//! `reduce`, `accumulate`, `reduceat` and `outer` of `StringDType` arrays.

use rustynumpy_core::args::Axis;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate;
use rustynumpy_core::ufunc::{AccumulateOpts, Initial, ReduceOpts, UFuncOpts};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use crate::nested::operand;
use crate::ufunc;

fn call(name: &str, case: &Case) -> Result<Value> {
    let (name, method) = name.split_once('.').expect("ufunc.method");
    let ufunc = ufunc(name);
    let axis = case.kwarg_or("axis", Axis::One(0), Arg::axis);
    let dtype = case.opt_kwarg("dtype").map(|d| TypeArg::Instance(d.dtype()));
    let out = case.opt_kwarg("out").map(Arg::array);
    let options = AccumulateOpts {
        axis: axis.clone(),
        dtype: dtype.clone(),
        out: out.clone(),
        ..Default::default()
    };
    match method {
        "reduce" => {
            let opts = ReduceOpts {
                axis,
                dtype,
                out,
                where_: case.opt_kwarg("where").map(Arg::array),
                keepdims: case.kwarg_or("keepdims", false, Arg::bool),
                initial: match case.opt_kwarg("initial") {
                    None => Initial::Default,
                    Some(arg) if arg.is_none() => Initial::None,
                    Some(arg) => operand(arg).into(),
                },
                ..Default::default()
            };
            ufunc.reduce_with(&case.arg(0).array(), &opts).map(Value::from)
        }
        "accumulate" => ufunc.accumulate_with(&case.arg(0).array(), &options).map(Value::from),
        "reduceat" => ufunc
            .reduceat_with(&case.arg(0).array(), &case.arg(1).array(), &options)
            .map(Value::from),
        "outer" => {
            let (a, b) = (operand(case.arg(0)), operand(case.arg(1)));
            Ok(ufunc.outer_with(a, b, &UFuncOpts::default())?.swap_remove(0).into())
        }
        other => unknown(other),
    }
}

#[test]
fn methods() {
    golden!("vstring_methods").run(|case| {
        let mut state = errstate::current()?;
        if case.op().ends_with(" small buffer") {
            state.bufsize = 16;
        }
        let name = case.op().trim_end_matches(" small buffer");
        errstate::with(state, || call(name, case))
    });
}
