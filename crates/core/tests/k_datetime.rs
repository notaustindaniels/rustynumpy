//! Datetime kernels against records of real NumPy (`tools/golden/gen_datetime_*.py`).

#[path = "k_datetime/busday.rs"]
mod busday;
#[path = "k_datetime/calendar.rs"]
mod calendar;
#[path = "k_datetime/iso.rs"]
mod iso;
#[path = "k_datetime/limits.rs"]
mod limits;

use rustynumpy_core::Casting;
use rustynumpy_core::datetime::calendar::DateTimeFields;
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit};
use rustynumpy_core::error::Result;
use rustynumpy_testkit::raw::Value;

/// The casting rules in the order of `datetime_internals.CASTING`.
const CASTINGS: [Casting; 6] = [
    Casting::No,
    Casting::Equiv,
    Casting::Safe,
    Casting::SameKind,
    Casting::Unsafe,
    Casting::SameValue,
];

/// Does `got` equal the `{"r": ..}` or `{"e": [type, message]}` part of `record`?
fn agrees(record: &Value, got: &Result<Value>) -> bool {
    match got {
        Ok(v) => record.get("r") == Some(v),
        Err(e) => {
            let expected = &record["e"];
            expected[0] == e.kind().python_name() && expected[1] == *e.message()
        }
    }
}

fn text(v: &Value) -> &str {
    v.as_str().unwrap_or_else(|| panic!("expected a string, got {v}"))
}

fn int(v: &Value) -> i64 {
    v.as_i64().unwrap_or_else(|| panic!("expected an integer, got {v}"))
}

fn ints(v: &Value) -> Vec<i64> {
    v.as_array().unwrap().iter().map(int).collect()
}

fn unit(v: &Value) -> Option<DateTimeUnit> {
    v.as_str().map(|name| DateTimeUnit::from_name(name.as_bytes()).unwrap())
}

fn meta(v: &Value) -> DateTimeMeta {
    DateTimeMeta::new(unit(&v[0]).unwrap(), int(&v[1]) as i32)
}

fn optional_meta(v: &Value) -> Option<DateTimeMeta> {
    (!v.is_null()).then(|| meta(v))
}

fn casting(v: &Value) -> Casting {
    text(v).parse().unwrap()
}

fn list<const N: usize>(items: [Value; N]) -> Value {
    Value::Array(items.into())
}

fn meta_value(m: DateTimeMeta) -> Value {
    list([m.base.as_str().into(), m.num.into()])
}

/// A value together with its metadata, as `[value, unit, num]`.
fn typed_value((value, m): (i64, DateTimeMeta)) -> Value {
    list([value.into(), m.base.as_str().into(), m.num.into()])
}

fn to_fields(v: &[i64]) -> DateTimeFields {
    let part = |i: usize| i32::try_from(v[i]).unwrap();
    DateTimeFields {
        year: v[0],
        month: part(1),
        day: part(2),
        hour: part(3),
        min: part(4),
        sec: part(5),
        us: part(6),
        ps: part(7),
        as_: part(8),
    }
}

fn field_values(f: &DateTimeFields) -> [i64; 9] {
    let small = [f.month, f.day, f.hour, f.min, f.sec, f.us, f.ps, f.as_].map(i64::from);
    std::array::from_fn(|i| if i == 0 { f.year } else { small[i - 1] })
}
