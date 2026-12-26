//! Calls of ufuncs with `StringDType` operands.

use rustynumpy_core::DType;
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::create::copyto;
use rustynumpy_core::dtype::{DTypeClass, TypeArg};
use rustynumpy_core::error::Result;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::nested::operand;
use crate::ufunc;

fn call(case: &Case) -> Result<Value> {
    call_named(case.op(), case)
}

fn call_named(name: &str, case: &Case) -> Result<Value> {
    let ufunc = ufunc(name);
    let mut opts = UFuncOpts {
        out: case.opt_kwarg("out").and_then(Arg::opt_array).map(Some).into_iter().collect(),
        mask: case.opt_kwarg("where").map(Arg::array),
        casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
        order: Order::K,
        ..Default::default()
    };
    let inputs: Vec<_> = case.args().into_iter().map(operand).collect();
    if let Some(dtype) = case.opt_kwarg("dtype") {
        opts.signature = ufunc.signature_from_dtype(TypeArg::Instance(dtype.dtype()))?;
    }
    let mut out = ufunc.call_with(&inputs, &opts)?;
    Ok(match out.len() {
        1 => out.remove(0).into(),
        _ => Value::Tuple(out.into_iter().map(Value::from).collect()),
    })
}

/// A call with classes of dtypes in `signature=` or `dtype=`.
fn signed(case: &Case) -> Result<Value> {
    let ufunc = ufunc(&case.arg(0).str());
    let class = |code: char| -> Option<DTypeClass> {
        (code != '-').then(|| code.to_string().parse::<DType>().unwrap().class())
    };
    let signature = case.arg(1).str();
    let inputs = [operand(case.arg(2)), operand(case.arg(3))];
    let casting = case.kwarg("casting").casting();
    let signature = match signature.strip_prefix("dtype=") {
        Some(code) => {
            let class = class(code.chars().next().unwrap()).unwrap();
            ufunc.signature_from_dtype(TypeArg::Class(class))?
        }
        None => {
            let classes: Vec<_> = signature.chars().map(|c| class(c).map(TypeArg::Class)).collect();
            ufunc.signature_from_tuple(&classes)?
        }
    };
    let opts = UFuncOpts { signature, casting, ..Default::default() };
    Ok(ufunc.call_with(&inputs, &opts)?.remove(0).into())
}

#[test]
fn loops() {
    golden!("vstring_ufuncs").run(call);
}

#[test]
fn mixed_operands_and_outputs() {
    golden!("vstring_mixed").run(call);
}

fn late(part: &str) {
    let name = |case: &Case| case.op().trim_start_matches(part).to_owned();
    golden!("vstring_late").filter(part).run(|case| call_named(&name(case), case));
}

#[test]
#[ignore = "late: needs F-object"]
fn object_outputs() {
    late("objects ");
}

#[test]
#[ignore = "late: needs W-strings"]
fn bytes_to_fill_with() {
    late("strings ");
    golden!("vstring_calls_late").run(|case| match case.op().trim_start_matches("strings ") {
        "signature" => signed(case),
        name => call_named(name, case),
    });
}

/// What NumPy's own tests call.
#[test]
fn numpy_tests() {
    golden!("vstring_numpy_tests").run(call);
}

#[test]
fn random_texts() {
    golden!("vstring_random").run(call);
}

#[test]
fn extreme_arguments_and_signatures() {
    golden!("vstring_calls").run(|case| match case.op() {
        "signature" => signed(case),
        _ => call(case),
    });
}

#[test]
fn conversions_and_many_texts() {
    golden!("vstring_values").run(|case| match case.op() {
        "astype" => case.arg(0).array().astype(case.arg(1).dtype()).map(Value::from),
        "copyto" => copyto(&case.arg(0).array(), case.arg(1).array()).map(Value::from),
        _ => call(case),
    });
}
