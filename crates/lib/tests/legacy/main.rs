//! `poly1d` and the functions for polynomials, `matrix`, `matlib` and `container` against
//! recorded NumPy results.

mod container;
mod late;
mod matrix;
#[path = "../../../core/tests/creation/nested.rs"]
mod nested;
mod poly;

use nested::{nested, operand};
use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::{NdArray, Operand};
use rustynumpy_testkit::{Arg, Case, Report, Value};

/// A recorded argument for functions that treat plain numbers apart.
pub struct Any {
    weak: Option<WeakScalar>,
    nested: Nested,
}

impl IntoArray for Any {
    fn into_nested(self) -> Nested {
        self.nested
    }
    fn as_weak(&self) -> Option<WeakScalar> {
        self.weak.clone()
    }
}

fn any(arg: Arg) -> Any {
    let nested = nested(arg.value());
    let is_plain = match &nested {
        Nested::Values(a) => a.ndim() == 0 && a.dtype().num().is_number(),
        Nested::Int(_) => true,
        _ => false,
    };
    let weak = is_plain.then(|| operand(arg)).and_then(|v| match v {
        Operand::Weak(v) => Some(v),
        Operand::Array(_) => None,
    });
    Any { weak, nested }
}

/// NumPy returns arrays without axes as scalars.
fn scalar(a: NdArray) -> Value {
    if a.ndim() == 0 { Value::NpScalar(a) } else { a.into() }
}

/// Distance of the numbers next to 1 in the least precise dtype of the arguments.
fn precision(case: &Case) -> f64 {
    let is_single = |a: Arg| a.is_array() && "efF".contains(a.array().dtype().char());
    if case.args().into_iter().any(is_single) { f32::EPSILON.into() } else { f64::EPSILON }
}

fn all(judge: &dyn Fn(Report)) {
    poly::all(judge);
    matrix::all(judge);
    container::all(judge);
}
