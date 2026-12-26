//! `eye`, `tri`, `diag`, `vander`, `fill_diagonal` and their relatives.

use rustynumpy_core::args::Order;
use rustynumpy_core::manip::*;
use rustynumpy_core::{NdArray, Result, umath};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

use crate::{either, now, tuple, value};

pub fn twodim_case(case: &Case) -> Result<Value> {
    let k = |i| either(case, i, "k", 0, Arg::isize);
    let m = |i| either(case, i, "m", None, Arg::opt_isize);
    let dtype = |default| case.kwarg_or("dtype", default, Arg::dtype);
    let float = rustynumpy_core::DType::F64;
    match case.op() {
        "eye" => {
            let (m, dtype) = (case.arg_or(1, None, Arg::opt_isize), dtype(float));
            let order = case.kwarg_or("order", Order::C, Arg::order);
            let opts = EyeOpts { m, k: k(2), dtype, order, ..Default::default() };
            return eye_with(case.arg(0).isize(), &opts).map(Value::from);
        }
        "identity" => {
            let opts = IdentityOpts { dtype: dtype(float), ..Default::default() };
            return identity_with(case.arg(0).isize(), &opts).map(Value::from);
        }
        "tri" => {
            let (m, dtype) = (case.arg_or(1, None, Arg::opt_isize), dtype(float));
            let opts = TriOpts { m, k: k(2), dtype, ..Default::default() };
            return tri_with(case.arg(0).isize(), &opts).map(Value::from);
        }
        "tril_indices" => return tril_indices(case.arg(0).isize(), k(1), m(2)).map(tuple),
        "triu_indices" => return triu_indices(case.arg(0).isize(), k(1), m(2)).map(tuple),
        "diag_indices" => {
            let ndim = case.arg_or(1, 2, Arg::usize);
            return diag_indices(case.arg(0).isize(), ndim).map(tuple);
        }
        "mask_indices tril" => return mask_indices(case.arg(0).isize(), tril, k(1)).map(tuple),
        "mask_indices triu" => return mask_indices(case.arg(0).isize(), triu, k(1)).map(tuple),
        "mask_indices half" => {
            let n = case.arg(0).isize();
            let half = |m: &NdArray, k: isize| umath::multiply(&m.i(..n / 2)?, k as f64 + 0.5);
            return mask_indices(n, half, k(1)).map(tuple);
        }
        _ => {}
    }
    let a = case.arg(0).array();
    match case.op() {
        "tril" => tril(&a, k(1)),
        "triu" => triu(&a, k(1)),
        "diag" => diag(&a, k(1)),
        "diagflat" => diagflat(&a, k(1)),
        "tril_indices_from" => return tril_indices_from(&a, k(1)).map(tuple),
        "triu_indices_from" => return triu_indices_from(&a, k(1)).map(tuple),
        "diag_indices_from" => return diag_indices_from(&a).map(tuple),
        "vander" => {
            let n = case.arg_or(1, None, Arg::opt_isize);
            let increasing = case.kwarg_or("increasing", false, Arg::bool);
            vander_with(&a, &VanderOpts { n, increasing, ..Default::default() })
        }
        "fill_diagonal" => {
            let wrap = case.kwarg_or("wrap", false, Arg::bool);
            let opts = FillDiagonalOpts { wrap, ..Default::default() };
            fill_diagonal_with(&a, value(case.arg(1)), &opts)?;
            return Ok(Value::None);
        }
        other => return unknown(other),
    }
    .map(Value::from)
}

fn matrices() -> Report {
    golden!("manip_twodim").layout().report(twodim_case)
}

#[test]
fn twodim_golden() {
    now(matrices());
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(matrices());
}
