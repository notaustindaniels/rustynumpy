//! `np.copyto`, item assignment, `fill`, `astype`, copies and basic indexing against
//! recorded NumPy results.

#[path = "../gaps/mod.rs"]
mod gaps;
mod memory;
#[path = "../creation/nested.rs"]
mod nested;

use gaps::{late_tests, now};
use nested::{nested, operand};
use rustynumpy_core::array::{AstypeOpts, NestedList};
use rustynumpy_core::create::{CopytoOpts, copyto_with};
use rustynumpy_core::datetime::calendar::{
    DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item,
};
use rustynumpy_core::dtype::Field;
use rustynumpy_core::{NdArray, Order, Result, Scalar, c128};
use rustynumpy_testkit::{Arg, Case, Report, Value, golden, unknown};

fn assignment(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    match case.op() {
        "copyto" => {
            let defaults = CopytoOpts::default();
            let opts = CopytoOpts {
                casting: case.kwarg_or("casting", defaults.casting, Arg::casting),
                where_: case.kwarg_or("where", None, |m| Some(m.array_like())),
                ..defaults
            };
            copyto_with(&a, operand(case.arg(1)), &opts)
        }
        "setitem" => a.set_i(&case.arg(1).index()[..], nested(case.arg(2).value())),
        "fill" => a.fill(nested(case.arg(1).value())),
        other => return unknown(other),
    }
    .map(Value::from)
}

/// The Python object for a scalar, as `tolist` and `item` give it.
fn python(value: &Scalar) -> Result<Value> {
    Ok(match value {
        Scalar::Bool(v) => (*v).into(),
        Scalar::F16(v) => v.to_f64().into(),
        Scalar::F32(v) => (*v as f64).into(),
        Scalar::F64(v) => (*v).into(),
        Scalar::C64(v) => c128::new(v.re as f64, v.im as f64).into(),
        Scalar::C128(v) => (*v).into(),
        Scalar::I8(v) => (*v as i64).into(),
        Scalar::U8(v) => (*v as i64).into(),
        Scalar::I16(v) => (*v as i64).into(),
        Scalar::U16(v) => (*v as i64).into(),
        Scalar::I32(v) => (*v as i64).into(),
        Scalar::U32(v) => (*v as i64).into(),
        Scalar::I64(v) | Scalar::LongLong(v) => (*v).into(),
        Scalar::U64(v) | Scalar::ULongLong(v) => Value::Int((*v).into()),
        Scalar::Str(v) => Value::Str(v.clone()),
        Scalar::Bytes(v) => Value::Bytes(v.clone()),
        Scalar::VString(Some(v)) => v.as_str().into(),
        Scalar::DateTime(v, meta) => match datetime_item(*v, *meta)? {
            DateTimeItem::None => Value::None,
            DateTimeItem::Int(v) => v.into(),
            DateTimeItem::Date(d) => Value::Date([d.year, d.month as i64, d.day as i64]),
            DateTimeItem::DateTime(d) => {
                let time = [d.hour, d.min, d.sec, d.us].map(i64::from);
                let [h, m, s, us] = time;
                Value::DateTime([d.year, d.month as i64, d.day as i64, h, m, s, us])
            }
        },
        Scalar::TimeDelta(v, meta) => match timedelta_item(*v, *meta)? {
            TimeDeltaItem::None => Value::None,
            TimeDeltaItem::Int(v) => v.into(),
            TimeDeltaItem::Delta(d) => Value::TimeDelta([d.day, d.sec as i64, d.us as i64]),
        },
        Scalar::Void(a) => match a.dtype().fields() {
            Some(fields) => {
                let field = |f: &Field| match a.i(&*f.name)? {
                    part if part.ndim() > 0 => Ok(part.into()),
                    part => python(&part.to_scalar()?),
                };
                Value::Tuple(fields.iter().map(field).collect::<Result<_>>()?)
            }
            None => Value::Bytes(a.tobytes(Order::C)?),
        },
        value => NdArray::from_scalar(value).into(),
    })
}

fn list(value: NestedList) -> Result<Value> {
    Ok(match value {
        NestedList::List(items) => Value::List(items.into_iter().map(list).collect::<Result<_>>()?),
        NestedList::Item(value) => python(&value)?,
    })
}

fn access(case: &Case) -> Result<Value> {
    let a = case.arg(0).array();
    match case.op() {
        "getitem" => a.i(&case.arg(1).index()[..]).map(Value::from),
        "copy" => a.copy_order(case.arg(1).order()).map(Value::from),
        "tobytes" => a.tobytes(case.arg(1).order()).map(Value::Bytes),
        "astype" => {
            let defaults = AstypeOpts::default();
            let opts = AstypeOpts {
                order: case.kwarg_or("order", Order::K, Arg::order),
                casting: case.kwarg_or("casting", defaults.casting, Arg::casting),
                copy: case.kwarg_or("copy", true, Arg::bool),
                ..defaults
            };
            a.astype_with(case.arg(1).dtype(), &opts).map(Value::from)
        }
        "tolist" => a.tolist().and_then(list),
        "item" => a.item_at(&case.arg(1).isizes()).and_then(|v| python(&v)),
        other => unknown(other),
    }
}

fn assignments() -> Report {
    golden!("assignment").report(assignment)
}
fn random_assignments() -> Report {
    golden!("assignment_random").report(assignment)
}
fn random_accesses() -> Report {
    golden!("access_random").layout().report(access)
}
fn accesses() -> Report {
    golden!("access").layout().report(access)
}

#[test]
fn assignment_golden() {
    now(assignments());
}

#[test]
fn access_golden() {
    now(accesses());
}

#[test]
fn random_golden() {
    now(random_assignments());
    now(random_accesses());
}

fn all(judge: &dyn Fn(Report)) {
    judge(assignments());
    judge(accesses());
    judge(random_assignments());
    judge(random_accesses());
}
late_tests!(all);
