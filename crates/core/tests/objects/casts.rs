//! Conversions between objects and the elements of other dtypes.

use rustynumpy_core::Result;
use rustynumpy_core::array::{AstypeOpts, NdArray, NestedList};
use rustynumpy_core::create::{self, ArrayOpts, FullOpts, Nested};
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::object::{ObjectRef, runtime};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::values::object;

/// A value as the only element of an array of objects.
pub fn boxed(value: ObjectRef) -> Result<Value> {
    let out = NdArray::zeros(1, DType::OBJECT)?;
    out.set(&[0], value)?;
    Ok(out.into())
}

pub fn list(value: NestedList) -> Result<ObjectRef> {
    match value {
        NestedList::List(items) => {
            let items = items.into_iter().map(list).collect::<Result<_>>()?;
            runtime().sequence(items, false)
        }
        NestedList::Item(value) => runtime().from_scalar(&value),
    }
}

pub fn answer(case: &Case) -> Result<Value> {
    let a = case.arg(0);
    let content = |i: usize| Nested::from_object(&object(case.arg(i)));
    match case.op() {
        "astype" => {
            let opts = AstypeOpts {
                casting: case.kwarg_or("casting", AstypeOpts::default().casting, Arg::casting),
                ..Default::default()
            };
            return a.array().astype_with(case.arg(1).dtype(), &opts).map(Value::from);
        }
        "astype and back" => {
            let a = a.array();
            return a.astype(DType::OBJECT)?.astype(a.dtype()).map(Value::from);
        }
        "tolist" => {
            let a = a.array();
            // A missing text of a list does not know the object that stands for it.
            let is_text = a.dtype().num() == TypeNum::VString;
            let a = if is_text { a.astype(DType::OBJECT)? } else { a };
            return boxed(list(a.tolist()?)?);
        }
        "item" => return boxed(runtime().from_scalar(&a.array().item_at(&[0])?)?),
        "setitem" => match a.array() {
            a if a.ndim() == 1 => a.set(&[0], content(1)?)?,
            a => a.set_i(0, content(1)?)?,
        },
        "assign" => a.array().set_i(Ellipsis, content(1)?)?,
        "fill" => a.array().fill(content(1)?)?,
        "copyto" => create::copyto(&a.array(), case.arg(1).array())?,
        "array" => {
            let defaults = ArrayOpts::default();
            let opts = ArrayOpts {
                dtype: case.kwarg_or("dtype", None, Arg::opt_dtype),
                ndmin: case.kwarg_or("ndmin", defaults.ndmin, Arg::isize),
                ndmax: case.kwarg_or("ndmax", defaults.ndmax, Arg::isize),
                ..defaults
            };
            return create::array_with(content(0)?, &opts).map(Value::from);
        }
        "full" => {
            let opts = FullOpts { dtype: Some(case.kwarg("dtype").dtype()), ..Default::default() };
            return create::full_with(a.shape(), create::array(content(1)?)?, &opts)
                .map(Value::from);
        }
        other => return unknown(other),
    }
    Ok(Value::None)
}

#[test]
fn casts() {
    golden!("object_casts").run(answer);
}

/// Times as elements, or as the other dtype.
#[test]
#[ignore = "late: needs W-datetime"]
fn casts_of_times() {
    golden!("object_casts_times").run(answer);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn casts_of_variable_strings() {
    golden!("object_casts_vstring").run(answer);
}
