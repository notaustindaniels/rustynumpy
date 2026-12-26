//! `piecewise` and `select`.

use rustynumpy_core::index::funcs::Sequence;
use rustynumpy_core::{NdArray, Operand, Result, s, umath};
use rustynumpy_lib::functions::*;
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{now, operand, scalar, value};

/// The function of that name in the generator.
fn function(name: &str) -> impl Fn(&NdArray) -> Result<Operand> + use<> {
    let name = name.to_owned();
    move |x| {
        Ok(match &name[..] {
            "negative" => umath::negative(x)?.into(),
            "double" => umath::multiply(x, 2)?.into(),
            "square" => umath::multiply(x, x)?.into(),
            "sum" => x.sum(None)?.into(),
            "first" => x.i(s![..1])?.into(),
            "two" => NdArray::from([0i64, 1]).into(),
            "half" => umath::divide(x, 2)?.into(),
            other => panic!("unknown function {other}"),
        })
    }
}

/// Lists of arrays and numbers.
fn sequence(arg: Arg) -> Sequence {
    if matches!(arg.value(), Value::List(_) | Value::Tuple(_)) {
        Sequence::List(arg.items().into_iter().map(operand).collect())
    } else {
        Sequence::from(arg.array())
    }
}

pub fn case(case: &Case) -> Result<Value> {
    match case.op() {
        "piecewise" => {
            let pieces: Vec<Piece> = (case.arg(2).items().into_iter())
                .map(|piece| match piece.value() {
                    Value::Str(name) if name.first() == Some(&u32::from('@')) => {
                        let name: String =
                            name[1..].iter().filter_map(|&c| char::from_u32(c)).collect();
                        Piece::func(function(&name))
                    }
                    _ => Piece::value(operand(piece)),
                })
                .collect();
            piecewise(value(case.arg(0)), value(case.arg(1)), &pieces).map(Value::from)
        }
        "select" => {
            let (conditions, choices) = (sequence(case.arg(0)), sequence(case.arg(1)));
            match case.opt_arg(2) {
                None => select(conditions, choices),
                Some(default) => {
                    let opts = SelectOpts { default: operand(default), ..Default::default() };
                    select_with(conditions, choices, &opts)
                }
            }
            .map(scalar)
        }
        other => unknown(other),
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(golden!("pieces").layout().report(case));
}

#[test]
fn golden_pieces() {
    now(golden!("pieces").layout().report(case));
}
