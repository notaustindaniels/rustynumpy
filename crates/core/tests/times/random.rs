//! Random calls of everything about dates and durations.

use rustynumpy_core::error::Result;
use rustynumpy_testkit::{Case, Outcome, golden};

use crate::{casts, functions, loops, numpy_tests};

fn replay(case: &Case) -> Result<Outcome> {
    match case.op().split_once(' ') {
        Some(("ufunc", name)) => Ok(loops::call(loops::ufunc(name), case)?),
        Some(("method", name)) => {
            let (name, how) = name.split_once('.').expect("the name of a method");
            Ok(loops::method(loops::ufunc(name), how, case)?)
        }
        Some(("busday", op)) => functions::business_day(op, case),
        _ => match case.op() {
            "array" => numpy_tests::array(case),
            "arange" => functions::range(case),
            "busdaycalendar" => functions::calendar(case),
            "datetime_as_string" => functions::as_string(case),
            _ => casts::replay(case),
        },
    }
}

#[test]
#[cfg_attr(miri, ignore)]
fn random_calls() {
    golden!("times_random").layout().run(replay);
}
