//! Calls of the functions with the arguments of recorded cases.

use rustynumpy_core::args::Axis;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::reductions::{
    ArgmaxOpts, CumsumOpts, Initial, MaxOpts, MeanOpts, SumOpts, VarOpts,
};
use rustynumpy_core::{DType, NdArray};
use rustynumpy_lib::histograms::*;
use rustynumpy_lib::nanfunctions::*;
use rustynumpy_lib::pad::*;
use rustynumpy_lib::statistics::*;
use rustynumpy_testkit::{Arg, Case, Value, unknown};

fn axis(case: &Case) -> Axis {
    case.kwarg_or("axis", Axis::None, Arg::axis)
}
fn dtype(case: &Case) -> Option<DType> {
    case.opt_kwarg("dtype").and_then(Arg::opt_dtype)
}
fn type_arg(case: &Case) -> Option<TypeArg> {
    dtype(case).map(TypeArg::Instance)
}
fn flag(case: &Case, name: &str) -> bool {
    case.kwarg_or(name, false, |arg| arg.opt(Arg::bool).unwrap_or(false))
}
/// An optional array, or anything that is converted to one.
fn array(case: &Case, name: &str) -> Option<NdArray> {
    case.opt_kwarg(name).filter(|arg| !arg.is_no_value()).and_then(|arg| arg.opt(Arg::array_like))
}
/// `where=`, for which `True` means that there is no mask.
fn mask(case: &Case) -> Option<NdArray> {
    match case.opt_kwarg("where").map(|arg| arg.value().clone()) {
        Some(Value::Bool(true)) => None,
        _ => array(case, "where"),
    }
}
/// A Python number is weak, and everything else an array.
fn operand(arg: Arg) -> Operand {
    match arg.value() {
        Value::Int(_) | Value::Float(_) | Value::Complex(_) => arg.operand(),
        _ => arg.array_like().into(),
    }
}
fn initial(case: &Case) -> Initial {
    let Some(arg) = case.opt_kwarg("initial") else { return Initial::Default };
    match arg.value() {
        Value::NoValue => Initial::Default,
        Value::None => Initial::None,
        _ => operand(arg).into(),
    }
}

fn sum_opts(case: &Case) -> SumOpts {
    SumOpts {
        dtype: type_arg(case),
        out: array(case, "out"),
        keepdims: flag(case, "keepdims"),
        initial: initial(case),
        where_: mask(case),
        ..Default::default()
    }
}
fn max_opts(case: &Case) -> MaxOpts {
    MaxOpts {
        out: array(case, "out"),
        keepdims: flag(case, "keepdims"),
        initial: initial(case),
        where_: mask(case),
        ..Default::default()
    }
}
fn mean_opts(case: &Case) -> MeanOpts {
    MeanOpts {
        dtype: type_arg(case),
        out: array(case, "out"),
        keepdims: flag(case, "keepdims"),
        where_: mask(case),
        ..Default::default()
    }
}
fn var_opts(case: &Case) -> VarOpts {
    VarOpts {
        dtype: type_arg(case),
        out: array(case, "out"),
        ddof: case.kwarg_or("ddof", 0.into(), operand),
        keepdims: flag(case, "keepdims"),
        where_: mask(case),
        mean: case.opt_kwarg("mean").map(operand),
        correction: case.opt_kwarg("correction").map(operand),
        ..Default::default()
    }
}
fn argmax_opts(case: &Case) -> ArgmaxOpts {
    ArgmaxOpts { out: array(case, "out"), keepdims: flag(case, "keepdims"), ..Default::default() }
}
fn cumsum_opts(case: &Case) -> CumsumOpts {
    CumsumOpts { dtype: type_arg(case), out: array(case, "out"), ..Default::default() }
}
fn median_opts(case: &Case) -> MedianOpts {
    MedianOpts {
        out: array(case, "out"),
        overwrite_input: flag(case, "overwrite_input"),
        keepdims: flag(case, "keepdims"),
        ..Default::default()
    }
}
fn quantile_opts(case: &Case) -> Result<QuantileOpts> {
    Ok(QuantileOpts {
        out: array(case, "out"),
        overwrite_input: flag(case, "overwrite_input"),
        method: case.kwarg_or("method", "linear".to_owned(), Arg::str).parse()?,
        keepdims: flag(case, "keepdims"),
        weights: array(case, "weights"),
        ..Default::default()
    })
}
fn cov_opts(case: &Case) -> CovOpts {
    CovOpts {
        y: array(case, "y"),
        rowvar: case.kwarg_or("rowvar", true, Arg::bool),
        bias: flag(case, "bias"),
        ddof: case.opt_kwarg("ddof").and_then(|arg| arg.opt(Arg::f64)),
        fweights: array(case, "fweights"),
        aweights: array(case, "aweights"),
        dtype: dtype(case),
        ..Default::default()
    }
}

fn bin_range(arg: Arg) -> Option<BinRange> {
    arg.opt(|arg| {
        let mut ends = arg.items().into_iter().map(operand);
        (ends.next().expect("two items"), ends.next().expect("two items"))
    })
}
fn bins(arg: Arg) -> Result<Bins> {
    Ok(match arg.value() {
        Value::Str(_) => Bins::Method(arg.str().parse()?),
        Value::Int(_) => match isize::try_from(arg.clone().bigint()) {
            Ok(n) => n.into(),
            Err(_) => arg.array_like().into(),
        },
        Value::Bool(n) => isize::from(n).into(),
        _ => arg.array_like().into(),
    })
}
fn dimensions(case: &Case) -> Result<Dimensions> {
    let Some(arg) = case.opt_kwarg("bins") else { return Ok(10.into()) };
    Ok(match arg.value() {
        Value::List(_) | Value::Tuple(_) => {
            arg.items().into_iter().map(bins).collect::<Result<Vec<_>>>()?.into()
        }
        _ => Dimensions::Same(bins(arg)?),
    })
}
fn dd_opts(case: &Case) -> HistogramddOpts {
    HistogramddOpts {
        range: case
            .opt_kwarg("range")
            .and_then(|arg| arg.opt(|arg| arg.items().into_iter().map(bin_range).collect())),
        density: flag(case, "density"),
        weights: array(case, "weights"),
        ..Default::default()
    }
}

fn pad_opts(case: &Case) -> Result<PadOpts> {
    Ok(PadOpts {
        mode: case.kwarg_or("mode", "constant".to_owned(), Arg::str).parse()?,
        constant_values: array(case, "constant_values"),
        end_values: array(case, "end_values"),
        stat_length: array(case, "stat_length"),
        reflect_type: case.opt_kwarg("reflect_type").map(|arg| arg.str().as_str().into()),
        ..Default::default()
    })
}
fn pad_width(arg: Arg) -> PadWidth {
    let Value::Dict(entries) = arg.value() else { return arg.array_like().into() };
    let int = |v: &Value| match v {
        Value::Int(v) => isize::try_from(v).expect("a small number"),
        _ => panic!("no integer"),
    };
    let width = |v: &Value| match v {
        Value::Tuple(pair) => (int(&pair[0]), int(&pair[1])),
        both => (int(both), int(both)),
    };
    PadWidth::Axes(entries.iter().map(|(axis, v)| (int(axis), width(v))).collect())
}

/// Call the function `case.op()`. A word after its name is the mode for all errors.
pub fn replay(case: &Case) -> Result<Value> {
    let (name, mode) = case.op().split_once(' ').unwrap_or((case.op(), ""));
    let mode = match mode {
        "" => return call(name, case),
        "raise" => ErrMode::Raise,
        "ignore" => ErrMode::Ignore,
        other => panic!("no error state {other}"),
    };
    let state =
        ErrState { divide: mode, over: mode, under: mode, invalid: mode, ..ErrState::default() };
    errstate::with(state, || call(name, case))
}

fn call(name: &str, case: &Case) -> Result<Value> {
    if name == "histogramdd" {
        let sample = case.arg(0);
        let sample = match sample.value() {
            Value::List(_) | Value::Tuple(_) => {
                Sample::Coordinates(sample.items().into_iter().map(Arg::array_like).collect())
            }
            _ => sample.array_like().into(),
        };
        let (counts, edges) = histogramdd_with(sample, dimensions(case)?, &dd_opts(case))?;
        return Ok((counts, edges).into());
    }
    let a = &case.arg(0).array_like();
    let result = match name {
        "average" => {
            let opts = AverageOpts {
                weights: array(case, "weights"),
                returned: flag(case, "returned"),
                keepdims: flag(case, "keepdims"),
                ..Default::default()
            };
            let result = average_with(a, axis(case), &opts)?;
            return Ok(match result.sum_of_weights {
                Some(sum) => (result.average, sum).into(),
                None => result.average.into(),
            });
        }
        "cov" => cov_with(a, &cov_opts(case)),
        "corrcoef" => {
            let CovOpts { y, rowvar, dtype, .. } = cov_opts(case);
            corrcoef_with(a, &CorrcoefOpts { y, rowvar, dtype, ..Default::default() })
        }
        "median" => median_with(a, axis(case), &median_opts(case)),
        "quantile" => quantile_with(a, operand(case.arg(1)), axis(case), &quantile_opts(case)?),
        "percentile" => percentile_with(a, operand(case.arg(1)), axis(case), &quantile_opts(case)?),
        "nanquantile" => {
            nanquantile_with(a, operand(case.arg(1)), axis(case), &quantile_opts(case)?)
        }
        "nanpercentile" => {
            nanpercentile_with(a, operand(case.arg(1)), axis(case), &quantile_opts(case)?)
        }
        "nanmedian" => nanmedian_with(a, axis(case), &median_opts(case)),
        "nanmin" => nanmin_with(a, axis(case), &max_opts(case)),
        "nanmax" => nanmax_with(a, axis(case), &max_opts(case)),
        "nanargmin" => nanargmin_with(a, axis(case), &argmax_opts(case)),
        "nanargmax" => nanargmax_with(a, axis(case), &argmax_opts(case)),
        "nansum" => nansum_with(a, axis(case), &sum_opts(case)),
        "nanprod" => nanprod_with(a, axis(case), &sum_opts(case)),
        "nancumsum" => nancumsum_with(a, axis(case), &cumsum_opts(case)),
        "nancumprod" => nancumprod_with(a, axis(case), &cumsum_opts(case)),
        "nanmean" => nanmean_with(a, axis(case), &mean_opts(case)),
        "nanvar" => nanvar_with(a, axis(case), &var_opts(case)),
        "nanstd" => nanstd_with(a, axis(case), &var_opts(case)),
        "histogram" => {
            let opts = HistogramOpts {
                range: case.opt_kwarg("range").and_then(bin_range),
                density: flag(case, "density"),
                weights: array(case, "weights"),
                ..Default::default()
            };
            let bins = case.opt_kwarg("bins").map_or(Ok(10.into()), bins)?;
            return histogram_with(a, bins, &opts).map(Value::from);
        }
        "histogram_bin_edges" => {
            let opts = BinEdgesOpts {
                range: case.opt_kwarg("range").and_then(bin_range),
                weights: array(case, "weights"),
                ..Default::default()
            };
            let bins = case.opt_kwarg("bins").map_or(Ok(10.into()), bins)?;
            histogram_bin_edges_with(a, bins, &opts)
        }
        "histogram2d" => {
            let y = &case.arg(1).array_like();
            let (counts, x_edges, y_edges) =
                histogram2d_with(a, y, dimensions(case)?, &dd_opts(case))?;
            return Ok((counts, x_edges, y_edges).into());
        }
        "pad" => pad_with(a, pad_width(case.arg(1)), &pad_opts(case)?),
        "pad_by" => {
            let (before, after) = (operand(case.kwarg("before")), operand(case.kwarg("after")));
            pad_by(a, pad_width(case.arg(1)), |lane, width, axis| {
                let end = lane.size() - width.1;
                lane.set_i(..width.0, rustynumpy_core::umath::add(&before, axis)?)?;
                lane.set_i(end.., rustynumpy_core::umath::subtract(&after, axis)?)
            })
        }
        other => return unknown(other),
    };
    result.map(Value::from)
}
