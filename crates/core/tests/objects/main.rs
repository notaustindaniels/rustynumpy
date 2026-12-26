//! Arrays of objects with the default runtime: `tools/golden/gen_object_*.py`.

mod arrays;
mod casts;
mod loops;
mod random;
mod values;

use rustynumpy_core::Result;
use rustynumpy_core::args::Casting;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts, table};
use rustynumpy_testkit::{Arg, Case, Value};

/// The ufunc of the table with this name.
fn ufunc(name: &str) -> Option<&'static UFunc> {
    table::ALL.iter().find(|u| u.name() == name).map(|u| &***u)
}

/// `ufunc(*args, dtype=..., casting=..., out=..., where=...)`
fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let operand = |arg: Arg| match arg.value() {
        Value::Str(_) => arg.array_like().into(),
        _ => arg.operand(),
    };
    let inputs: Vec<_> = case.args().into_iter().map(operand).collect();
    let signature = match case.opt_kwarg("dtype") {
        Some(dtype) => ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?,
        None => Default::default(),
    };
    let opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        out: case.opt_kwarg("out").map(|out| Some(out.array())).into_iter().collect(),
        mask: case.opt_kwarg("where").map(Arg::array),
        signature,
        ..Default::default()
    };
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.pop().expect("one output").into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}
