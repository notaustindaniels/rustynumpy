//! Order, truth, argmax and argmin of the elements of every dtype against NumPy.

mod dtype_ops {
    pub mod memory;
    pub mod replay;
    pub mod user;
    pub mod vector;
}

use dtype_ops::replay::answer;
use rustynumpy_testkit::golden;

#[test]
#[cfg_attr(miri, ignore)]
fn element_operations() {
    golden!("dtype_ops").run(answer);
}

/// Random structured dtypes and random memory.
#[test]
#[cfg_attr(miri, ignore)]
fn random_elements() {
    golden!("dtype_ops_random").run(answer);
}

#[test]
#[ignore = "late: needs F-object"]
fn element_operations_on_objects() {
    golden!("dtype_ops_object").run(answer);
}
