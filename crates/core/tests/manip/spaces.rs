//! `linspace`, `logspace` and `geomspace`.

use rustynumpy_core::manip::*;
use rustynumpy_core::{NdArray, Operand, Result};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{array, either, now, operand, scalar, without_fma};

/// Lists are arrays here.
fn end(arg: Arg) -> Result<Operand> {
    match arg.value() {
        Value::List(_) => array(arg).map(Operand::from),
        _ => Ok(operand(arg)),
    }
}

pub fn space_case(case: &Case) -> Result<Value> {
    let (start, stop) = (end(case.arg(0))?, end(case.arg(1))?);
    let num = either(case, 2, "num", 50, Arg::isize);
    let endpoint = case.kwarg_or("endpoint", true, Arg::bool);
    let dtype = case.kwarg_or("dtype", None, Arg::opt_dtype);
    let axis = case.kwarg_or("axis", 0.into(), Arg::axis);
    match case.op() {
        "linspace" => {
            let retstep = case.kwarg_or("retstep", false, Arg::bool);
            let opts = LinspaceOpts { endpoint, retstep, dtype, axis, ..Default::default() };
            let Linspace { samples, step } = linspace_with(start, stop, num, &opts)?;
            let Some(step) = step else { return Ok(samples.into()) };
            // Without a step, it is a Python number.
            let has_step = num - endpoint as isize > 0;
            let step = if has_step { scalar(step) } else { step.item::<f64>()?.into() };
            Ok(Value::Tuple(vec![samples.into(), step]))
        }
        "logspace" => {
            let base = case.kwarg_or("base", Ok(10.0.into()), end)?;
            let opts = LogspaceOpts { endpoint, base, dtype, axis, ..Default::default() };
            logspace_with(start, stop, num, &opts).map(Value::from)
        }
        "geomspace" => {
            let opts = GeomspaceOpts { endpoint, dtype, axis, ..Default::default() };
            geomspace_with(start, stop, num, &opts).map(Value::from)
        }
        other => unknown(other),
    }
}

fn linear() -> Report {
    golden!("manip_linspace").layout().report(space_case)
}
fn powers() -> Report {
    golden!("manip_logspace").layout().report(space_case)
}

#[test]
fn linspace_golden() {
    now(linear());
}
#[test]
fn logspace_golden() {
    without_fma("spaces::logspace_golden", || now(powers()));
}

/// The last sample is exactly the end, even where the sum of the steps is not.
#[test]
fn ends_are_exact() -> Result<()> {
    for n in 2..200 {
        let a: NdArray = linspace(0.1, 0.7, n)?;
        assert_eq!(a.i(-1)?.item::<f64>()?, 0.7);
        let a = geomspace(3.0, 1e5, n)?;
        assert_eq!((a.i(0)?.item::<f64>()?, a.i(-1)?.item::<f64>()?), (3.0, 1e5));
    }
    Ok(())
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(linear());
    judge(powers());
}
