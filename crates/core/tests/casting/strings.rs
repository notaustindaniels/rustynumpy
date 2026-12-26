//! `S`, `U` and numbers.

use rustynumpy_core::cast::CastOpts;
use rustynumpy_core::{DType, ErrorKind, Result};
use rustynumpy_testkit::{Case, Outcome, Value, run_golden, unknown};

use crate::common::{astype, astype_sized, copy, raising};

fn replay(case: &Case) -> Result<Outcome> {
    if case.op() == "copyto" {
        let (dst, src) = (case.arg(0).array(), case.arg(1).array());
        return Ok(copy(&src, &dst, CastOpts::default())?.into());
    }
    let (src, to) = (case.arg(0).array(), case.arg(1).dtype());
    Ok(match case.op() {
        "astype" => astype_sized(&src, &to)?.into(),
        "narrowed" => {
            let recorded = if to.num().is_complex() { DType::C128 } else { DType::F64 };
            astype(&astype(&src, &to)?, &recorded)?.into()
        }
        "raising" => raising(|| astype(&src, &to))?.into(),
        "system_error" => match astype(&src, &to) {
            Ok(_) => Value::None,
            Err(e) => {
                assert_eq!(e.kind(), ErrorKind::System);
                Value::from(e.message().into_owned())
            }
        },
        other => return unknown(other),
    })
}

#[test]
fn text_and_numbers() {
    run_golden!("casting_strings", replay);
}
