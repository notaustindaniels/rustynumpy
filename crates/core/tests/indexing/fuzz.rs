//! Random calls of all functions with positions or masks (`gen_index_fuzz.py`).

use rustynumpy_core::Result;
use rustynumpy_testkit::{Case, Report, Value, golden, unknown};

use crate::{at, gaps, index, selection};

fn call(case: &Case) -> Result<Value> {
    match case.op() {
        "getitem" | "setitem" => index(case),
        "take" | "compress" => selection::take_case(case),
        "put" | "putmask" | "place" => selection::put_case(case),
        "choose" => selection::choose_case(case),
        "repeat" => selection::repeat_case(case),
        "nonzero" | "count_nonzero" => selection::nonzero_case(case),
        "where" => selection::where_case(case),
        "diagonal" => selection::diagonal_case(case),
        "ravel_multi_index" | "unravel_index" => selection::multi_index_case(case),
        op => match op.strip_prefix("at ") {
            Some(ufunc) => at::call(case, ufunc),
            None => unknown(op),
        },
    }
}

pub fn report() -> Report {
    golden!("index_fuzz").layout().report(call)
}

#[test]
fn index_fuzz_golden() {
    gaps::now(report());
}
