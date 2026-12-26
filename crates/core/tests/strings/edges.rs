//! Unusual arguments of the ufuncs and functions, and their errors.

use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts, table};
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::calls;

#[test]
fn edges() {
    golden!("strings_edges").layout().run(|case| match case.op() {
        "ufunc" => ufunc(case),
        "reduction" => {
            let (ufunc, a) = (named(&case.arg(0).str()), case.arg(2).array());
            match &case.arg(1).str()[..] {
                "reduce" => ufunc.reduce(&a, 0),
                _ => ufunc.accumulate(&a, 0),
            }
            .map(Value::from)
        }
        _ => calls::strings(case),
    });
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("strings_edges_times").layout().run(ufunc);
}

#[test]
#[ignore = "late: needs F-object"]
fn huge_integers() {
    golden!("strings_edges_objects").layout().run(calls::strings);
}

pub fn named(name: &str) -> &'static UFunc {
    table::ALL.iter().find(|ufunc| ufunc.name() == name).unwrap()
}

/// A call of the ufunc whose name comes first. Arrays behind the inputs are outputs.
pub fn ufunc(case: &Case) -> Result<Value> {
    let ufunc = named(&case.arg(0).str());
    let mut args = case.args().into_iter().skip(1);
    let inputs: Vec<Operand> = args.by_ref().take(ufunc.nin()).map(operand).collect();
    let mut out: Vec<Option<NdArray>> = args.map(Arg::opt_array).collect();
    out.extend(case.opt_kwarg("out").map(Arg::opt_array));
    let mask = case.opt_kwarg("where").map(Arg::array);
    let opts = UFuncOpts { out: out.into(), mask, ..Default::default() };
    let mut results = ufunc.call_with(&inputs, &opts)?;
    if results.len() == 1 {
        return Ok(results.swap_remove(0).into());
    }
    Ok(results.to_vec().into())
}

fn operand(arg: Arg) -> Operand {
    match arg.value() {
        Value::Str(_) | Value::Bytes(_) => arg.array_like().into(),
        Value::NpScalar(a) => a.to_scalar().unwrap().into(),
        _ => arg.operand(),
    }
}
