//! Comparisons, logical functions, minimum, maximum and clip, against
//! `tools/golden/gen_compare_*.py`.

#[path = "compare/api.rs"]
mod api;
#[path = "compare/loops.rs"]
mod loops;
#[path = "compare/reductions.rs"]
mod reductions;

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::{DTypeSignature, UFunc, UFuncOpts, table};
use rustynumpy_testkit::{Arg, Case, Value};

fn ufunc(name: &str) -> Option<&'static UFunc> {
    table::ALL.iter().find(|u| u.name() == name).map(|u| &***u)
}

/// The keyword arguments of a ufunc.
fn options(ufunc: &UFunc, case: &Case) -> Result<UFuncOpts> {
    // All arguments have to be read, even if the signature turns out to be wrong.
    let mut opts = UFuncOpts {
        out: case.opt_kwarg("out").and_then(Arg::opt_array).map(Some).into_iter().collect(),
        mask: case.opt_kwarg("where").map(Arg::array),
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        ..Default::default()
    };
    opts.signature = signature(ufunc, case)?;
    Ok(opts)
}

fn signature(ufunc: &UFunc, case: &Case) -> Result<DTypeSignature> {
    if let Some(dtype) = case.opt_kwarg("dtype") {
        return ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()));
    }
    let Some(arg) = case.opt_kwarg("signature") else { return Ok(DTypeSignature::new()) };
    let items: Vec<Option<TypeArg>> =
        arg.items().into_iter().map(|a| a.opt_dtype().map(TypeArg::Instance)).collect();
    ufunc.signature_from_tuple(&items)
}

fn call(ufunc: &UFunc, case: &Case) -> Result<Value> {
    let inputs: Vec<_> = case.args().into_iter().map(Arg::operand).collect();
    let mut out = ufunc.call_with(&inputs, &options(ufunc, case)?)?;
    Ok(out.pop().expect("one output").into())
}
