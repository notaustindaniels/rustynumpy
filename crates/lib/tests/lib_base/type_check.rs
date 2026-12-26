//! `nan_to_num`, `real_if_close`, `iscomplex`, `isreal`, `asarray_chkfinite` and `emath`.

use rustynumpy_core::Result;
use rustynumpy_core::args::Order;
use rustynumpy_lib::{scimath, type_check::*};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{either, now, operand, scalar, value};

pub fn case(case: &Case) -> Result<Value> {
    let x = value(case.arg(0));
    match case.op() {
        "iscomplex" => iscomplex(x),
        "isreal" => isreal(x),
        "nan_to_num" => {
            let number = |name| case.opt_kwarg(name).filter(|v| !v.is_none()).map(operand);
            for name in ["posinf", "neginf"] {
                if case.opt_kwarg(name).is_some_and(|v| v.is_none()) {
                    case.ignore_arg(name, "None is the default");
                }
            }
            let opts = NanToNumOpts {
                copy: either(case, 1, "copy", Some(true), |c| c.opt(Arg::bool)),
                nan: number("nan").unwrap_or_else(|| 0.0.into()),
                posinf: number("posinf"),
                neginf: number("neginf"),
                ..Default::default()
            };
            nan_to_num_with(x, &opts)
        }
        "real_if_close" => {
            let tol = either(case, 1, "tol", 100.into(), operand);
            real_if_close_with(x, &RealIfCloseOpts { tol, ..Default::default() })
        }
        "asarray_chkfinite" => {
            let opts = AsarrayChkfiniteOpts {
                dtype: either(case, 1, "dtype", None, Arg::opt_dtype),
                order: case.kwarg_or("order", Order::K, Arg::order),
                ..Default::default()
            };
            asarray_chkfinite_with(x, &opts)
        }
        "sqrt" => scimath::sqrt(x),
        "log" => scimath::log(x),
        "log10" => scimath::log10(x),
        "log2" => scimath::log2(x),
        "logn" => scimath::logn(x, value(case.arg(1))),
        "power" => scimath::power(x, value(case.arg(1))),
        "arccos" => scimath::arccos(x),
        "arcsin" => scimath::arcsin(x),
        "arctanh" => scimath::arctanh(x),
        other => return unknown(other),
    }
    .map(scalar)
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(golden!("type_check").layout().report(case));
}

#[test]
fn golden_type_check() {
    now(golden!("type_check").layout().report(case));
}
