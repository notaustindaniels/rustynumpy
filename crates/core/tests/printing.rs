//! Text of arrays, scalars and dtypes against NumPy.

mod printing {
    pub mod replay;
}

use printing::replay::answer;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_testkit::golden;

/// What NumPy's own tests print.
#[test]
#[cfg_attr(miri, ignore)]
fn numpy_tests() {
    golden!("printing_numpy_tests").run(answer);
}

/// Every option, dtype and legacy mode.
#[test]
#[cfg_attr(miri, ignore)]
fn options_and_dtypes() {
    golden!("printing").run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn random_arrays_and_options() {
    golden!("printing_random").run(answer);
}

/// Numbers with random bits, wide structures and extreme options.
#[test]
#[cfg_attr(miri, ignore)]
fn random_bits() {
    golden!("printing_bits").run(answer);
}

/// Casts of floats to `StringDType` follow the legacy modes, too.
#[test]
fn casts_to_variable_width_strings() {
    // The cases were recorded with `np.errstate(all="ignore")`.
    golden!("printing_vstring").run(|case| {
        let ignore = ErrState { invalid: ErrMode::Ignore, ..errstate::current()? };
        errstate::with(ignore, || answer(case))
    });
}

#[test]
#[cfg_attr(miri, ignore)]
fn objects() {
    golden!("printing_object").run(answer);
}

#[test]
#[ignore = "late: needs F-object"]
fn formatted_objects() {
    golden!("printing_object_format").run(answer);
}
