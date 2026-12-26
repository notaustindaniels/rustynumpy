//! Functions that call methods of `str` and `bytes` in NumPy.

use rustynumpy_core::strings::fixed::{
    self, Replacement, TranslateOpts, Translation, translate_with,
};
use rustynumpy_core::{NdArray, Result, Scalar};
use rustynumpy_testkit::{Case, Value, golden};

use crate::calls::{self, argument, string_arg};

#[test]
fn methods() {
    golden!("strings_methods").layout().run(call);
}

pub fn call(case: &Case) -> Result<Value> {
    let out = match case.op() {
        "translate" => {
            let table = match argument(case, 1, "table") {
                None => Translation::None,
                Some(arg) => Translation::Table(match arg.value() {
                    Value::Str(s) => NdArray::from_scalar(&Scalar::Str(s)),
                    Value::Bytes(b) => NdArray::from_scalar(&Scalar::Bytes(b)),
                    _ => arg.array_like(),
                }),
            };
            let deletechars = argument(case, 2, "deletechars").map(string_arg);
            let opts = TranslateOpts { deletechars, ..Default::default() };
            translate_with(string_arg(case.arg(0)), table, &opts)?
        }
        "translate_map" => {
            let pairs = case.arg(1).items().into_iter().map(|pair| {
                let [c, to] = <[_; 2]>::try_from(pair.items()).ok().unwrap();
                let to = match to.value() {
                    Value::None => Replacement::Delete,
                    Value::Int(_) => Replacement::Char(char::from_u32(to.u64() as u32).unwrap()),
                    _ => Replacement::Text(to.str()),
                };
                (char::from_u32(c.u64() as u32).unwrap(), to)
            });
            let table: std::collections::HashMap<_, _> = pairs.collect();
            fixed::translate(case.arg(0).array(), table)?
        }
        _ => return calls::strings(case),
    };
    Ok(out.into())
}
