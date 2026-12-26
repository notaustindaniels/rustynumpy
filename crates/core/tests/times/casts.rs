//! Conversions from, to and between dates and durations.

use rustynumpy_core::Casting;
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::create::{CopytoOpts, copyto_with};
use rustynumpy_core::dtype::can_cast;
use rustynumpy_core::error::Result;
use rustynumpy_testkit::{Arg, Case, Outcome, Value, golden, unknown};

const RULES: [Casting; 5] =
    [Casting::No, Casting::Equiv, Casting::Safe, Casting::SameKind, Casting::Unsafe];

fn replay(case: &Case) -> Result<Outcome> {
    Ok(match case.op() {
        "astype" => {
            let casting = case.kwarg_or("casting", Casting::Unsafe, Arg::casting);
            let opts = AstypeOpts { casting, ..Default::default() };
            case.arg(0).array().astype_with(case.arg(1).dtype(), &opts)?.into()
        }
        "copyto" => {
            let opts =
                CopytoOpts { casting: case.kwarg("casting").casting(), ..Default::default() };
            copyto_with(&case.arg(0).array(), case.arg(1).array(), &opts)?;
            Value::None.into()
        }
        "can_cast" => {
            let (from, to) = (case.arg(0).dtype(), case.arg(1).dtype());
            let answers: Result<Vec<bool>> =
                RULES.iter().map(|&rule| can_cast(&from, &to, rule)).collect();
            answers?.into()
        }
        other => return unknown(other),
    })
}

#[test]
#[cfg_attr(miri, ignore)]
fn casts() {
    golden!("times_casts").layout().run(replay);
}
