//! Conversions from NumPy's own tests.

use rustynumpy_core::{Casting, Result, cast};
use rustynumpy_testkit::adapt;
use rustynumpy_testkit::{Case, Outcome, run_golden, unknown};

use crate::common::{astype_sized, raising};

fn replay(case: &Case) -> Result<Outcome> {
    let (src, to) = (case.arg(0).array(), case.arg(1).dtype());
    match case.op() {
        "astype" => {
            let rule: Casting = case.arg(2).str().parse()?;
            let sized = if to.is_unsized() { cast::adapt_dtype(&src, to.class())? } else { to };
            let cast = cast::cast_info(src.dtype(), &sized)?.expect("a conversion");
            if !rule.allows(&cast) {
                return Err(cast::cast_error(src.dtype(), &sized, rule, src.ndim() == 0));
            }
            Ok(astype_sized(&src, &sized)?.into())
        }
        "raising" => {
            let result = raising(|| astype_sized(&src, &to));
            // The recorded function ignores the ComplexWarning.
            adapt::begin_warnings();
            Ok(result?.into())
        }
        other => unknown(other),
    }
}

#[test]
fn conversions() {
    run_golden!("casting_numpy_tests", replay);
}
