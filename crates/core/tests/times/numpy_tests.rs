//! The calls that NumPy's `test_datetime.py` makes.

use rustynumpy_core::create::{ArrayOpts, array_with};
use rustynumpy_core::error::Result;
use rustynumpy_testkit::{Arg, Case, Outcome, golden};

use crate::{functions, loops};

#[path = "../creation/nested.rs"]
#[allow(dead_code)]
mod nested;

pub fn array(case: &Case) -> Result<Outcome> {
    let value = nested::nested(case.arg(0).value());
    let dtype = case.opt_arg(1).or_else(|| case.opt_kwarg("dtype")).and_then(Arg::opt_dtype);
    Ok(array_with(value, &ArrayOpts { dtype, ..Default::default() })?.into())
}

fn replay(case: &Case) -> Result<Outcome> {
    match case.op() {
        "array" => array(case),
        "arange" => functions::range(case),
        "datetime_as_string" => functions::as_string(case),
        "busday_offset" | "busday_count" | "is_busday" => functions::business_day(case.op(), case),
        name => loops::call(loops::ufunc(name), case),
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn numpy_tests() {
    golden!("times_numpy_tests").layout().run(replay);
}
