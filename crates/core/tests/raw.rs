//! `raw`: bits, counting, interpolation, and reading and writing raw data, against NumPy.

mod raw {
    pub mod api;
    pub mod replay;
}

use raw::replay::answer;
use rustynumpy_testkit::golden;

#[test]
#[cfg_attr(miri, ignore)]
fn bits() {
    golden!("raw_bits").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn counts() {
    golden!("raw_count").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn interpolation() {
    golden!("raw_interp").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn buffers() {
    golden!("raw_buffer").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn reading() {
    golden!("raw_text").layout().run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn writing() {
    golden!("raw_tofile").filter("tofile (plain)").run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn writing_objects() {
    golden!("raw_tofile").filter("tofile (objects)").run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn writing_swapped_dates() {
    golden!("raw_tofile").filter("tofile (swapped dates)").run(answer);
}

#[test]
#[ignore = "late: needs F-object"]
fn interpolation_of_objects() {
    golden!("raw_interp_objects").run(answer);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn interpolation_of_dates() {
    golden!("raw_interp_dates").run(answer);
}

#[test]
#[ignore = "late: needs F-object"]
fn counts_of_objects() {
    golden!("raw_count_objects").run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn writing_arrays_in_structures() {
    golden!("raw_tofile").filter("tofile (arrays)").run(answer);
}

#[test]
#[cfg_attr(miri, ignore)]
fn random_calls() {
    golden!("raw_random").layout().run(answer);
}
