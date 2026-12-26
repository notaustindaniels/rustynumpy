//! `polyutils` against `tools/golden/gen_polynomial_utils.py`.

use rustynumpy_core::printing::{PrintOpts, printoptions};
use rustynumpy_core::{NdArray, Operand, Result};
use rustynumpy_polynomial::polyutils::{
    AsSeriesOpts, FormatFloatOpts, as_series, as_series_with, format_float, format_float_with,
    getdomain, mapdomain, mapparms, trimcoef, trimcoef_with, trimseq,
};
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, run_golden, unknown};

use crate::common::{number, sequence, trim_opts, value};
use crate::without_fma;

/// The items of a list, or the rows of an array.
fn rows(arg: Arg) -> Vec<NdArray> {
    if arg.is_array() {
        let a = arg.array();
        return (0..a.shape()[0]).map(|i| a.i(i).unwrap()).collect();
    }
    arg.items().into_iter().map(Arg::array_like).collect()
}

pub fn call(case: &Case) -> Result<Outcome> {
    let arg = |i: usize| case.arg(i);
    let alone = case.num_args() + case.kwarg_names().len() == 1;
    Ok(match case.op() {
        "as_series" => {
            let series = if alone {
                as_series(rows(arg(0)))?
            } else {
                let trim = case.kwarg("trim").bool();
                as_series_with(rows(arg(0)), &AsSeriesOpts { trim, ..Default::default() })?
            };
            Value::List(series.into_iter().map(Value::from).collect())
        }
        "trimseq" if arg(0).is_array() => trimseq(arg(0).array())?.into(),
        "trimseq" => {
            let numbers: Vec<Operand> = arg(0).items().into_iter().map(number).collect();
            Value::List(trimseq(numbers)?.into_iter().map(value).collect())
        }
        "trimcoef" if alone => trimcoef(arg(0).array_like())?.into(),
        "trimcoef" => trimcoef_with(arg(0).array_like(), &trim_opts(case))?.into(),
        "getdomain" => getdomain(arg(0).array_like())?.into(),
        "mapparms" => {
            let (off, scl) = mapparms(sequence(arg(0)), sequence(arg(1)))?;
            Value::Tuple(vec![value(off), value(scl)])
        }
        "mapdomain" => value(mapdomain(number(arg(0)), sequence(arg(1)), sequence(arg(2)))?),
        other => return unknown(other),
    })
}

#[test]
fn tools() {
    without_fma("utils::tools", || {
        run_golden!("polynomial_utils", call);
    });
}

#[test]
fn tools_for_objects() {
    golden!("polynomial_utils_objects").run(call);
}

/// All types, under different print options.
#[test]
fn text_of_numbers() {
    run_golden!("polynomial_format_float", |case| {
        let mut opts = PrintOpts::default();
        for name in case.kwarg_names() {
            let arg = case.kwarg(name);
            match name {
                "precision" => opts.precision = Some(arg.isize()),
                "floatmode" => opts.floatmode = Some(arg.str().parse()?),
                "sign" => opts.sign = Some(arg.str().parse()?),
                "legacy" => opts.legacy = Some(arg.str().parse()?),
                "nanstr" => opts.nanstr = Some(arg.str()),
                "infstr" => opts.infstr = Some(arg.str()),
                other => panic!("unknown option {other}"),
            }
        }
        let x = match case.arg(0).value() {
            Value::Bool(_) | Value::Str(_) => case.arg(0).array_like().into(),
            _ => number(case.arg(0)),
        };
        let text = printoptions(&opts, |_| match case.opt_arg(1) {
            None => format_float(x),
            Some(parens) => {
                let parens = parens.bool();
                format_float_with(x, &FormatFloatOpts { parens, ..Default::default() })
            }
        })?;
        Ok(text?.into())
    });
}
