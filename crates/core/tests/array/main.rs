//! Shapes, layouts, views and overlap of arrays against NumPy.

mod chains;
mod overlap;
mod shape;
mod views;

use rustynumpy_core::{ArrayFlags, NdArray, Result};
use rustynumpy_testkit::Value;

/// An array together with the flags that are recorded for it.
fn with_flags(a: NdArray) -> Value {
    let recorded = ArrayFlags::C_CONTIGUOUS
        | ArrayFlags::F_CONTIGUOUS
        | ArrayFlags::OWNDATA
        | ArrayFlags::ALIGNED
        | ArrayFlags::WRITEABLE;
    let num = i64::from((a.flags() & recorded).num());
    Value::from((a, num))
}

fn flagged(a: Result<NdArray>) -> Result<Value> {
    a.map(with_flags)
}
