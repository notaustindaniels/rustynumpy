//! Calls of the recorded functions.

use rustynumpy_core::args::Order;
use rustynumpy_core::error::Result;
use rustynumpy_core::linear::einsum::*;
use rustynumpy_core::operand::Operand;
use rustynumpy_testkit::{Arg, Case, Outcome, Value, unknown};

fn operand(arg: Arg) -> Operand {
    match arg.type_name() {
        "list" | "tuple" => arg.array_like().into(),
        _ => arg.operand(),
    }
}

fn labels(arg: Arg) -> Vec<Subscript> {
    let label = |arg: Arg| match arg.value() {
        Value::Ellipsis => Subscript::Ellipsis,
        _ => arg.i64().into(),
    };
    arg.items().into_iter().map(label).collect()
}

/// Subscripts come first, or after each operand.
fn arguments(case: &Case) -> (Subscripts, Vec<Operand>) {
    let mut args = case.args().into_iter();
    match args.len().checked_sub(1).map(|_| case.arg(0).type_name()) {
        Some("str") => (case.arg(0).str().into(), args.skip(1).map(operand).collect()),
        Some("bytes") => (case.arg(0).bytes()[..].into(), args.skip(1).map(operand).collect()),
        _ => {
            let (mut inputs, mut operands, mut output) = (vec![], vec![], None);
            while let Some(first) = args.next() {
                match args.next() {
                    Some(list) => {
                        operands.push(operand(first));
                        inputs.push(labels(list));
                    }
                    None => output = Some(labels(first)),
                }
            }
            (Subscripts::lists(inputs, output), operands)
        }
    }
}

fn optimize(arg: Arg, operands: usize) -> Optimize {
    match arg.value() {
        Value::Bool(b) => b.into(),
        // All at once, but by way of `matmul` and `multiply` if there are two operands.
        Value::None => vec![(0..operands as isize).collect::<Vec<_>>()].into(),
        Value::Str(_) => arg.str()[..].into(),
        Value::Tuple(_) => {
            let [name, limit] = arg.items().try_into().ok().expect("a name and a limit");
            match limit.type_name() {
                "int" => (&name.str()[..], limit.i64()).into(),
                _ => (&name.str()[..], limit.f64()).into(),
            }
        }
        Value::List(_) => {
            let steps = arg.items().into_iter().skip(1);
            steps
                .map(|step| step.items().into_iter().map(Arg::isize).collect())
                .collect::<Vec<_>>()
                .into()
        }
        _ => panic!("optimize={}", arg.type_name()),
    }
}

/// Replay one case of `gen_einsum.py`.
pub fn call(case: &Case) -> Result<Outcome> {
    let (subscripts, operands) = arguments(case);
    let optimize = |default: bool| match case.opt_kwarg("optimize") {
        Some(arg) => optimize(arg, operands.len()),
        None => default.into(),
    };
    if case.op() == "einsum_path" {
        let found = einsum_path_with(subscripts, operands.clone(), optimize(true))?;
        let int = |i: &isize| Value::Int((*i).into());
        let steps = found.path.iter().map(|step| Value::Tuple(step.iter().map(int).collect()));
        let name = std::iter::once(Value::from("einsum_path"));
        let path = Value::List(name.chain(steps).collect());
        return Ok(Value::Tuple(vec![path, Value::from(&found.report[..])]));
    }
    let opts = EinsumOpts {
        out: case.opt_kwarg("out").map(Arg::array),
        dtype: case.opt_kwarg("dtype").map(Arg::dtype),
        order: case.kwarg_or("order", Order::K, Arg::order),
        casting: case.opt_kwarg("casting").map(Arg::casting),
        optimize: optimize(false),
        ..Default::default()
    };
    let result = match case.op().trim_end_matches('~') {
        "einsum" => einsum_with(subscripts, operands, &opts)?,
        "c_einsum" => c_einsum_with(subscripts, operands, &opts)?,
        op => return unknown(op),
    };
    Ok(result.into())
}
