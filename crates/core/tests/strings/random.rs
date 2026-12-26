//! Random arrays.

use rustynumpy_testkit::golden;

use crate::calls;

#[test]
fn functions() {
    golden!("strings_random").layout().run(calls::strings);
}
