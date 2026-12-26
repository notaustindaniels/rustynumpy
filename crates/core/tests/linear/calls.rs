//! Calls of the recorded functions.

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::linear::products::*;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::Value as Object;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{UFunc, UFuncOpts};
use rustynumpy_core::{NdArray, Scalar, ufuncs};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, unknown};

/// A mode given as a string or number.
fn mode(arg: Arg) -> Result<CorrelateMode> {
    match arg.type_name() {
        "str" => arg.str().parse(),
        _ => arg.i64().try_into(),
    }
}

fn axes(arg: Arg) -> TensordotAxes {
    match arg.type_name() {
        "int" => arg.isize().into(),
        _ => {
            let [a, b] = arg.items().try_into().ok().expect("a pair");
            (a.axis(), b.axis()).into()
        }
    }
}

fn ufunc(f: &UFunc, case: &Case) -> Result<NdArray> {
    let mut opts = UFuncOpts {
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: case.kwarg_or("order", Order::K, Arg::order),
        out: case.opt_kwarg("out").map(|out| Some(out.array())).into_iter().collect(),
        axes: case.opt_kwarg("axes").map(|axes| axes.items().into_iter().map(Arg::axis).collect()),
        axis: case.opt_kwarg("axis").map(Arg::isize),
        keepdims: case.opt_kwarg("keepdims").map(Arg::bool),
        ..Default::default()
    };
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = f.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = f.call_with(&[case.arg(0).operand(), case.arg(1).operand()], &opts)?;
    Ok(out.pop().expect("one output"))
}

/// The type of a NumPy scalar shows in the errors of loops over objects, which structures lead to.
/// Only an object has it.
fn operand(arg: Arg, other: Arg) -> Operand {
    let structure = |v: &Value| matches!(v, Value::Array(v) if v.dtype().is_structured());
    match arg.value() {
        Value::NpScalar(v) if !v.dtype().is_structured() && structure(&other.value()) => {
            let object = ObjectRef::from(Object::Scalar(v.to_scalar().expect("a scalar")));
            NdArray::from_scalar(&Scalar::Object(object)).into()
        }
        _ => arg.operand(),
    }
}

/// Replay one case of `gen_linear.py` or `gen_linear_fuzz.py`.
pub fn call(case: &Case) -> Result<Outcome> {
    let (a, b) = (operand(case.arg(0), case.arg(1)), operand(case.arg(1), case.arg(0)));
    let out = || case.opt_kwarg("out").map(Arg::array);
    let axis = |name: &str| case.opt_kwarg(name).map(Arg::isize);
    let correlate_opts = || -> Result<CorrelateOpts> {
        let mode = case.opt_arg(2).map(mode).transpose();
        Ok(CorrelateOpts { mode: mode?, ..Default::default() })
    };
    let result = match case.op().trim_end_matches(['~', '!']) {
        "matmul" => ufunc(&ufuncs::MATMUL, case)?,
        "matvec" => ufunc(&ufuncs::MATVEC, case)?,
        "vecmat" => ufunc(&ufuncs::VECMAT, case)?,
        "vecdot" => ufunc(&ufuncs::VECDOT, case)?,
        "dot" => dot_with(a, b, &DotOpts { out: out(), ..Default::default() })?,
        "inner" => inner(a, b)?,
        "vdot" => vdot(a, b)?,
        "outer" => outer_with(a, b, &OuterOpts { out: out(), ..Default::default() })?,
        "kron" => kron(a, b)?,
        "tensordot" => tensordot(a, b, axes(case.kwarg("axes")))?,
        "cross" => {
            let opts = CrossOpts {
                axisa: axis("axisa").unwrap_or(-1),
                axisb: axis("axisb").unwrap_or(-1),
                axisc: axis("axisc").unwrap_or(-1),
                axis: axis("axis"),
                ..Default::default()
            };
            cross_with(a, b, &opts)?
        }
        "correlate" => correlate_with(a, b, &correlate_opts()?)?,
        // NumPy looks at the mode last.
        "convolve" => match correlate_opts() {
            Ok(opts) => convolve_with(a, b, &opts)?,
            Err(e) => {
                convolve(a, b)?;
                return Err(e);
            }
        },
        "correlate_old" => correlate_unconjugated(a, b, mode(case.arg(2))?)?,
        op => return unknown(op),
    };
    Ok(result.into())
}
