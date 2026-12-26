//! Calls of the functions with the arguments of recorded cases.

use rustynumpy_core::NdArray;
use rustynumpy_core::args::Axis;
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::error::Result;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::reductions as np;
use rustynumpy_core::reductions::*;
use rustynumpy_testkit::{Arg, Case, Value};

fn axis(case: &Case) -> Axis {
    case.kwarg_or("axis", Axis::None, Arg::axis)
}
fn dtype(case: &Case) -> Option<TypeArg> {
    case.opt_kwarg("dtype").and_then(Arg::opt_dtype).map(TypeArg::Instance)
}
fn out(case: &Case) -> Option<NdArray> {
    case.opt_kwarg("out").and_then(Arg::opt_array)
}
fn where_(case: &Case) -> Option<NdArray> {
    case.opt_kwarg("where").map(Arg::array_like)
}
fn keepdims(case: &Case) -> bool {
    case.kwarg_or("keepdims", false, Arg::bool)
}
fn initial(case: &Case) -> Initial {
    let Some(arg) = case.opt_kwarg("initial") else { return Initial::Default };
    match arg.value() {
        Value::None => Initial::None,
        Value::Str(_) => arg.array_like().into(),
        _ => arg.operand().into(),
    }
}

fn sum_opts(case: &Case) -> SumOpts {
    SumOpts {
        dtype: dtype(case),
        out: out(case),
        keepdims: keepdims(case),
        initial: initial(case),
        where_: where_(case),
        ..Default::default()
    }
}
fn max_opts(case: &Case) -> MaxOpts {
    MaxOpts {
        out: out(case),
        keepdims: keepdims(case),
        initial: initial(case),
        where_: where_(case),
        ..Default::default()
    }
}
fn any_opts(case: &Case) -> AnyOpts {
    AnyOpts {
        dtype: dtype(case),
        out: out(case),
        keepdims: keepdims(case),
        where_: where_(case),
        ..Default::default()
    }
}
fn mean_opts(case: &Case) -> MeanOpts {
    MeanOpts {
        dtype: dtype(case),
        out: out(case),
        keepdims: keepdims(case),
        where_: where_(case),
        ..Default::default()
    }
}
fn var_opts(case: &Case) -> VarOpts {
    VarOpts {
        dtype: dtype(case),
        out: out(case),
        ddof: case.kwarg_or("ddof", 0.into(), Arg::operand),
        keepdims: keepdims(case),
        where_: where_(case),
        mean: case.opt_kwarg("mean").map(operand),
        correction: case.opt_kwarg("correction").map(Arg::operand),
        ..Default::default()
    }
}
fn argmax_opts(case: &Case) -> ArgmaxOpts {
    ArgmaxOpts { out: out(case), keepdims: keepdims(case), ..Default::default() }
}
fn cumsum_opts(case: &Case) -> CumsumOpts {
    CumsumOpts { dtype: dtype(case), out: out(case), ..Default::default() }
}
fn cumulative_opts(case: &Case) -> CumulativeSumOpts {
    CumulativeSumOpts {
        axis: axis(case),
        dtype: dtype(case),
        out: out(case),
        include_initial: case.kwarg_or("include_initial", false, Arg::bool),
        ..Default::default()
    }
}
fn trace_opts(case: &Case) -> TraceOpts {
    TraceOpts {
        offset: case.kwarg_or("offset", 0, Arg::isize),
        axis1: case.kwarg_or("axis1", 0, Arg::isize),
        axis2: case.kwarg_or("axis2", 1, Arg::isize),
        dtype: dtype(case),
        out: out(case),
        ..Default::default()
    }
}

/// A Python number is weak, and everything else an array.
fn operand(arg: Arg) -> Operand {
    match arg.value() {
        Value::Bool(_) | Value::Int(_) | Value::Float(_) | Value::Complex(_) => arg.operand(),
        _ => arg.array_like().into(),
    }
}
fn isclose_opts(case: &Case) -> IscloseOpts {
    let default = IscloseOpts::default();
    IscloseOpts {
        rtol: case.kwarg_or("rtol", default.rtol, operand),
        atol: case.kwarg_or("atol", default.atol, operand),
        equal_nan: case.kwarg_or("equal_nan", false, Arg::bool),
        ..Default::default()
    }
}

/// Call the function `case.op()`. What follows a space sets the error state: a mode for all
/// errors, `buffer` for a small buffer.
pub fn replay(case: &Case) -> Result<Value> {
    let mut words = case.op().split(' ');
    let name = words.next().expect("a name");
    let mut state = errstate::current()?;
    for word in words {
        match word {
            "ignore" => state = ErrState { bufsize: state.bufsize, ..all(ErrMode::Ignore) },
            "raise" => state = ErrState { bufsize: state.bufsize, ..all(ErrMode::Raise) },
            "warn" => state = ErrState { bufsize: state.bufsize, ..all(ErrMode::Warn) },
            "buffer" => state.bufsize = 16,
            other => panic!("no error state {other}"),
        }
    }
    errstate::with(state, || call(name, case))
}

fn all(mode: ErrMode) -> ErrState {
    ErrState { divide: mode, over: mode, under: mode, invalid: mode, ..ErrState::default() }
}

fn call(name: &str, case: &Case) -> Result<Value> {
    // Functions that return a bool or take more than one array.
    let first = case.arg(0);
    match name {
        "isclose" => {
            let (a, b) = (operand(first), operand(case.arg(1)));
            return np::isclose_with(a, b, &isclose_opts(case)).map(Value::from);
        }
        "allclose" => {
            let (a, b) = (operand(first), operand(case.arg(1)));
            return np::allclose_with(a, b, &isclose_opts(case)).map(Value::from);
        }
        "array_equal" => {
            let equal_nan = case.kwarg_or("equal_nan", false, Arg::bool);
            let opts = ArrayEqualOpts { equal_nan, ..Default::default() };
            let (a, b) = (first.array_like(), case.arg(1).array_like());
            return np::array_equal_with(a, b, &opts).map(Value::from);
        }
        "array_equiv" => {
            let (a, b) = (first.array_like(), case.arg(1).array_like());
            return np::array_equiv(a, b).map(Value::from);
        }
        _ => {}
    }

    let a = &first.array_like();
    let result = match name {
        "sum" => np::sum_with(a, axis(case), &sum_opts(case)),
        "prod" => np::prod_with(a, axis(case), &sum_opts(case)),
        "max" => np::max_with(a, axis(case), &max_opts(case)),
        "min" => np::min_with(a, axis(case), &max_opts(case)),
        "any" => np::any_with(a, axis(case), &any_opts(case)),
        "all" => np::all_with(a, axis(case), &any_opts(case)),
        "ptp" => {
            let opts = PtpOpts { out: out(case), keepdims: keepdims(case), ..Default::default() };
            np::ptp_with(a, axis(case), &opts)
        }
        "mean" => np::mean_with(a, axis(case), &mean_opts(case)),
        "var" => np::var_with(a, axis(case), &var_opts(case)),
        "std" => np::std_with(a, axis(case), &var_opts(case)),
        "argmax" => np::argmax_with(a, axis(case), &argmax_opts(case)),
        "argmin" => np::argmin_with(a, axis(case), &argmax_opts(case)),
        "cumsum" => np::cumsum_with(a, axis(case), &cumsum_opts(case)),
        "cumprod" => np::cumprod_with(a, axis(case), &cumsum_opts(case)),
        "cumulative_sum" => np::cumulative_sum_with(a, &cumulative_opts(case)),
        "cumulative_prod" => np::cumulative_prod_with(a, &cumulative_opts(case)),
        "round" | "around" => {
            let opts = RoundOpts { out: out(case), ..Default::default() };
            np::round_with(a, case.kwarg_or("decimals", 0, Arg::i32), &opts)
        }
        "trace" => np::trace_with(a, &trace_opts(case)),
        other => panic!("no function {other}"),
    };
    result.map(Value::from)
}
