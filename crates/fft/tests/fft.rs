//! `numpy.fft` against NumPy 2.5.3, bit for bit: see `gen_fft_api.py`,
//! `gen_fft_extremes.py` and `gen_fft_helper.py` in `tools/golden`.
//!
//! The golden data was recorded with glibc 2.39. The twiddle factors come from the `sin` and
//! `cos` of the C library, so another one could change last bits.

#[path = "fft/calls.rs"]
mod calls;
#[path = "fft/numpy_tests.rs"]
mod numpy_tests;

use calls::{call, seeded};
use rustynumpy_testkit::golden;

#[test]
fn lengths() {
    golden!("fft_lengths").layout_if(|case| !case.op().contains(' ')).run(|case| {
        match case.op().strip_suffix(" of a long array") {
            Some(name) => seeded(name, case),
            None => call(case),
        }
    });
}

#[test]
fn one_axis() {
    golden!("fft_api").layout_if(|case| !case.op().contains(' ')).run(call);
}

#[test]
fn several_axes() {
    golden!("fft_axes").layout().run(call);
}

#[test]
fn gufuncs() {
    golden!("fft_gufuncs").layout().run(call);
}

#[test]
fn extremes() {
    golden!("fft_extremes").layout().run(call);
}

#[test]
fn helpers() {
    golden!("fft_helper").layout().run(call);
}

#[test]
#[ignore = "late: needs F-object"]
fn objects() {
    golden!("fft_objects").layout().run(call);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("fft_times").layout().run(call);
}
