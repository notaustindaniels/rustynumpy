//! Arrays of objects as wholes: `tools/golden/gen_object_arrays.py`.

use rustynumpy_core::Result;
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::AstypeOpts;
use rustynumpy_core::compare::Bound;
use rustynumpy_core::create::{self, ArrayOpts, CopytoOpts, FullOpts, Nested};
use rustynumpy_core::index::Ellipsis;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::printing::{array_repr, array_str};
use rustynumpy_testkit::{Arg, Case, Value, golden, unknown};

use super::casts::{boxed, list};
use super::values::object;

/// What an array makes of the object in the argument, an array with one element.
fn nested(arg: Arg) -> Result<Nested> {
    Nested::from_object(&object(arg))
}

fn opts(case: &Case) -> ArrayOpts {
    let mut opts =
        ArrayOpts { dtype: case.kwarg_or("dtype", None, Arg::opt_dtype), ..Default::default() };
    opts.ndmin = case.kwarg_or("ndmin", opts.ndmin, Arg::isize);
    opts.ndmax = case.kwarg_or("ndmax", opts.ndmax, Arg::isize);
    opts
}

pub fn answer(case: &Case) -> Result<Value> {
    let a = case.arg(0);
    let changed = |result: Result<()>| result.map(|()| Value::None);
    match case.op() {
        "array" => create::array_with(nested(a)?, &opts(case)),
        "fill" => return changed(a.array().fill(nested(case.arg(1))?)),
        "assign" => return changed(a.array().set_i(Ellipsis, nested(case.arg(1))?)),
        "set item" => return changed(a.array().set_i(0, nested(case.arg(1))?)),
        "move" => return changed(a.array().set_i(Ellipsis, case.arg(1).array())),
        "copyto" => {
            let a = a.array();
            let opts = CopytoOpts {
                casting: case.kwarg_or("casting", Casting::SameKind, Arg::casting),
                where_: case.opt_kwarg("where").map(Arg::array),
                ..Default::default()
            };
            let source = create::array(nested(case.arg(1))?)?;
            return changed(create::copyto_with(&a, &source, &opts));
        }
        "full" => {
            let dtype = case.kwarg_or("dtype", None, Arg::opt_dtype);
            // Not `np.array(value, dtype)`: a list is a row of elements, also of objects.
            let (shape, value) = (a.shape(), nested(case.arg(1)));
            let value = create::array(value?)?;
            create::full_with(shape, &value, &FullOpts { dtype, ..Default::default() })
        }
        "resize" => {
            let mut a = a.array().copy()?;
            a.resize_in_place(case.arg(1).shape(), false)?;
            Ok(a)
        }
        "zeros" => create::zeros(a.shape(), case.arg(1).dtype()),
        "ones" => create::ones(a.shape(), case.arg(1).dtype()),
        "array_repr" => return Ok(Value::str(&array_repr(&a.array())?)),
        "array_str" => return Ok(Value::str(&array_str(&a.array())?)),
        "copy" => a.array().copy_order(Order::K),
        "tolist" => return boxed(list(a.array().tolist()?)?),
        "astype" => {
            let opts = AstypeOpts {
                order: case.kwarg_or("order", Order::K, Arg::order),
                casting: case.kwarg_or("casting", Casting::Unsafe, Arg::casting),
                ..Default::default()
            };
            a.array().astype_with(case.arg(1).dtype(), &opts)
        }
        "bool" => return rustynumpy_core::dtype_ops::truth_value(&a.array()).map(Value::Bool),
        "clip" => {
            let bound = |i| case.arg(i).opt(Arg::operand).map_or(Bound::None, Bound::from);
            a.array().clip(bound(1), bound(2))
        }
        op => {
            let op = match op {
                "==" => CmpOp::Eq,
                "!=" => CmpOp::Ne,
                "<" => CmpOp::Lt,
                "<=" => CmpOp::Le,
                ">" => CmpOp::Gt,
                ">=" => CmpOp::Ge,
                other => return unknown(other),
            };
            a.array().rich_compare(&case.arg(1).operand(), op)
        }
    }
    .map(Value::from)
}

#[test]
fn arrays() {
    golden!("object_arrays").run(answer);
}
