//! The calls in NumPy's own tests of these functions, and random ones.

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Report, Value, golden};

use crate::{functions, now, pieces, setops, type_check};

fn case(case: &Case) -> Result<Value> {
    match case.op() {
        op if op.starts_with("unique") => setops::unique_case(case),
        "isin" | "union1d" | "intersect1d" | "setdiff1d" | "setxor1d" | "ediff1d" => {
            setops::set_case(case)
        }
        "select" | "piecewise" => pieces::case(case),
        "iscomplex" | "isreal" | "nan_to_num" | "real_if_close" | "asarray_chkfinite" | "sqrt"
        | "log" | "log10" | "log2" | "logn" | "power" | "arccos" | "arcsin" | "arctanh" => {
            type_check::case(case)
        }
        _ => functions::case(case),
    }
}

pub fn all(judge: &dyn Fn(Report)) {
    judge(golden!("lib_numpy_tests").layout().report(case));
    judge(golden!("random").layout().report(case));
}

#[test]
fn golden_lib_numpy_tests() {
    now(golden!("lib_numpy_tests").layout().report(case));
}
#[test]
fn golden_random() {
    now(golden!("random").layout().report(case));
}
