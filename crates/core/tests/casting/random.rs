//! Random dtypes, values and layouts, and what an error leaves behind.

use rustynumpy_core::cast::{self, CastLevel, CastOpts};
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Case, Outcome, Value, run_golden, unknown};

use crate::common::{astype, copy, raising};

fn replay(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "cast_info" => {
            let Some(cast) = cast::cast_info(&case.arg(0).dtype(), &case.arg(1).dtype())? else {
                return Ok(Value::None);
            };
            let level = match cast.level {
                CastLevel::No => "no",
                CastLevel::Equiv => "equiv",
                CastLevel::Safe => "safe",
                CastLevel::SameKind => "same_kind",
                CastLevel::Unsafe => "unsafe",
            };
            (Value::from(level), Value::from(cast.view_offset.map(Value::int))).into()
        }
        "copyto" => copy(&case.arg(1).array(), &case.arg(0).array(), CastOpts::default())?.into(),
        "astype" => astype(&case.arg(0).array(), &case.arg(1).dtype())?.into(),
        "raising" => raising(|| astype(&case.arg(0).array(), &case.arg(1).dtype()))?.into(),
        "same_value" => {
            let src = case.arg(0).array();
            let dst = NdArray::zeros(src.shape(), case.arg(1).dtype())?;
            copy(&src, &dst, CastOpts { same_value: true })?;
            dst.into()
        }
        other => return unknown(other),
    })
}

#[test]
fn dtypes_values_and_errors() {
    run_golden!("casting_random", replay);
}
