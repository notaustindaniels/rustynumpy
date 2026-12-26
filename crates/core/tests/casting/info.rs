//! Which conversions exist, how safe they are, and which need no copy.

use rustynumpy_core::cast::{self, CastFlags, CastInfo, CastLevel, CastOpts};
use rustynumpy_core::{Casting, Result};
use rustynumpy_testkit::{Case, Outcome, Value, run_golden, unknown};

fn rule(cast: &CastInfo) -> Value {
    match cast.level {
        CastLevel::No => "no",
        CastLevel::Equiv => "equiv",
        CastLevel::Safe => "safe",
        CastLevel::SameKind => "same_kind",
        CastLevel::Unsafe => "unsafe",
    }
    .into()
}

fn view(cast: &CastInfo) -> Value {
    cast.view_offset.map(Value::int).into()
}

fn replay(case: &Case) -> Result<Outcome> {
    let (from, to) = (case.arg(0).dtype(), case.arg(1).dtype());
    Ok(match case.op() {
        "cast_info" => match cast::cast_info(&from, &to)? {
            Some(cast) => (rule(&cast), cast.same_value, view(&cast)).into(),
            None => Value::None,
        },
        "cast_info_to_class" => match cast::cast_info_to_class(&from, to.class())? {
            Some(cast) => (rule(&cast), cast.to.clone(), view(&cast)).into(),
            None => Value::None,
        },
        // Rows of `get_all_cast_information`.
        "exists" => cast::cast_info(&from, &to)?.is_some().into(),
        "declared" => {
            let cast = cast::cast_info(&from, &to)?.unwrap();
            (rule(&cast), cast.same_value).into()
        }
        "no_floatingpoint_errors" => {
            let kernel = cast::get_cast(&from, &to, CastOpts::default())?;
            kernel.flags.contains(CastFlags::NO_FPE).into()
        }
        other => return unknown(other),
    })
}

#[test]
fn numbers_strings_and_structures() {
    run_golden!("casting_info", replay);
    run_golden!("casting_table", replay);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    run_golden!("casting_info_object", replay);
    run_golden!("casting_table_object", replay);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn datetimes() {
    run_golden!("casting_info_datetime", replay);
    run_golden!("casting_table_datetime", replay);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn string_dtype() {
    run_golden!("casting_table_vstring", replay);
}

/// Conversions that a rule does not allow.
fn refused(case: &Case) -> Result<Outcome> {
    let rule: Casting = case.arg(2).str().parse()?;
    let (from, to, is_scalar) = match case.op() {
        "astype" => (case.arg(0).array().dtype().clone(), case.arg(1).dtype(), false),
        "copyto" => {
            (case.arg(1).array().dtype().clone(), case.arg(0).array().dtype().clone(), true)
        }
        other => return unknown(other),
    };
    match cast::cast_info(&from, &to)? {
        Some(cast) if rule.allows(&cast) => Ok(Value::None),
        _ => Err(cast::cast_error(&from, &to, rule, is_scalar)),
    }
}

#[test]
fn messages() {
    run_golden!("casting_errors", refused);
}

#[test]
fn messages_with_all_dtypes() {
    run_golden!("casting_errors_dtypes", refused);
}
