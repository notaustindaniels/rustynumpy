//! Methods of the string ufuncs, and calls that fail for more than one reason.

use rustynumpy_core::Result;
use rustynumpy_testkit::{Arg, Case, Value, golden};

use crate::edges::named;
use crate::methods;

#[test]
fn corners() {
    golden!("strings_corners").layout().run(call);
}

fn call(case: &Case) -> Result<Value> {
    let a = || case.arg(0).array();
    let ufunc = || named(&case.arg(1).str());
    let out = match case.op() {
        "at" => {
            let b = case.opt_arg(3).map(Arg::array);
            return ufunc().at_with(&a(), &case.arg(2).index(), b.as_ref()).map(Value::from);
        }
        "accumulate" => ufunc().accumulate(&a(), 0),
        "reduceat" => ufunc().reduceat(&a(), &case.arg(2).array(), 0),
        "outer" => ufunc().outer(a(), case.arg(2).array()),
        _ => return methods::call(case),
    };
    out.map(Value::from)
}
