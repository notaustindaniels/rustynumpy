//! Python's `datetime.date`, `datetime.datetime` and `datetime.timedelta`
//! (`Modules/_datetimemodule.c`), as far as arrays make such objects.

use std::cmp::Ordering;

use num_bigint::BigInt;
use num_traits::{Signed, ToPrimitive, Zero};

use super::Value;
use super::number::{big_divmod, divide_nearest, integer_ratio, ratio};
use crate::datetime::calendar::{DateTimeFields, TimeDeltaFields, civil_from_days};
use crate::error::Result;
use crate::object::{BinOp, UnOp};
use crate::operand::WeakScalar;
use crate::{bail, err};

const DAY: i64 = 86_400_000_000;

/// Microseconds since 1970.
fn moment(t: &DateTimeFields) -> i128 {
    i128::from(t.minutes()) * 60_000_000 + i128::from(t.sec) * 1_000_000 + i128::from(t.us)
}

/// Length in microseconds.
fn length(t: &TimeDeltaFields) -> i128 {
    i128::from(t.day) * i128::from(DAY) + i128::from(t.sec) * 1_000_000 + i128::from(t.us)
}

fn delta(us: i128) -> Result<Value> {
    big_delta(&us.into())
}

fn big_delta(us: &BigInt) -> Result<Value> {
    let (days, rest) = big_divmod(us, &DAY.into());
    let Some(days) = days.to_i32() else {
        bail!(Overflow, "Python int too large to convert to C int");
    };
    if days.abs() > 999_999_999 {
        bail!(Overflow, "days={days}; must have magnitude <= 999999999");
    }
    let rest = rest.to_i64().expect("less than a day");
    Ok(Value::TimeDelta(TimeDeltaFields {
        day: days.into(),
        sec: (rest / 1_000_000) as i32,
        us: (rest % 1_000_000) as i32,
        ..Default::default()
    }))
}

/// The day this many days after 1970.
fn date(days: i64) -> Result<DateTimeFields> {
    match civil_from_days(days) {
        (year @ 1..=9999, month, day) => Ok(DateTimeFields::date(year, month, day)),
        _ => bail!(Overflow, "date value out of range"),
    }
}

/// `t + d` or `t - d`
fn shifted(t: &Value, d: &TimeDeltaFields, sign: i64) -> Result<Value> {
    Ok(match t {
        Value::Date(t) => Value::Date(date(t.days() + sign * d.day)?),
        Value::DateTime(t) => {
            let us = moment(t) + i128::from(sign) * length(d);
            let day = i128::from(DAY);
            let rest = us.rem_euclid(day) as i64;
            let mut fields = date(us.div_euclid(day) as i64)?;
            fields.hour = (rest / 3_600_000_000) as i32;
            fields.min = (rest / 60_000_000 % 60) as i32;
            fields.sec = (rest / 1_000_000 % 60) as i32;
            fields.us = (rest % 1_000_000) as i32;
            Value::DateTime(fields)
        }
        _ => unreachable!("not a point in time"),
    })
}

/// `a op b` if one of them is a time and Python supports the operation.
pub(super) fn binary(op: BinOp, a: &Value, b: &Value) -> Result<Option<Value>> {
    use Value::{Date, DateTime, TimeDelta};
    match (op, a, b) {
        (BinOp::Add, t @ (Date(_) | DateTime(_)), TimeDelta(d))
        | (BinOp::Add, TimeDelta(d), t @ (Date(_) | DateTime(_))) => shifted(t, d, 1).map(Some),
        (BinOp::Sub, t @ (Date(_) | DateTime(_)), TimeDelta(d)) => shifted(t, d, -1).map(Some),
        (BinOp::Sub, Date(a), Date(b)) => {
            delta(i128::from(a.days() - b.days()) * i128::from(DAY)).map(Some)
        }
        (BinOp::Sub, DateTime(a), DateTime(b)) => delta(moment(a) - moment(b)).map(Some),
        (_, TimeDelta(a), TimeDelta(b)) => between_deltas(op, length(a), length(b)),
        (_, TimeDelta(d), other) => match other.number() {
            Some(number) => scaled(op, d, &number),
            None => Ok(None),
        },
        (BinOp::Mul, other, TimeDelta(d)) => match other.number() {
            Some(number) => scaled(op, d, &number),
            None => Ok(None),
        },
        _ => Ok(None),
    }
}

fn between_deltas(op: BinOp, a: i128, b: i128) -> Result<Option<Value>> {
    if b == 0 {
        match op {
            BinOp::TrueDiv => bail!(ZeroDivision, "division by zero"),
            BinOp::FloorDiv | BinOp::DivMod => {
                bail!(ZeroDivision, "integer division or modulo by zero")
            }
            BinOp::Mod => bail!(ZeroDivision, "integer modulo by zero"),
            _ => {}
        }
    }
    let divmod = || big_divmod(&a.into(), &b.into());
    Ok(Some(match op {
        BinOp::Add => delta(a + b)?,
        BinOp::Sub => delta(a - b)?,
        BinOp::TrueDiv => Value::Float(ratio(&a.into(), &b.into()).expect("a moderate number")),
        BinOp::FloorDiv => Value::Int(divmod().0.into()),
        BinOp::Mod => big_delta(&divmod().1)?,
        BinOp::DivMod => {
            let (quotient, remainder) = divmod();
            Value::Tuple(vec![Value::Int(quotient.into()), big_delta(&remainder)?])
        }
        _ => return Ok(None),
    }))
}

/// A duration times or divided by a number.
fn scaled(op: BinOp, d: &TimeDeltaFields, number: &WeakScalar) -> Result<Option<Value>> {
    let us = BigInt::from(length(d));
    let (numerator, denominator) = match number {
        WeakScalar::Int(v) => (v.to_bigint(), 1.into()),
        WeakScalar::Float(_) if !matches!(op, BinOp::Mul | BinOp::TrueDiv) => return Ok(None),
        WeakScalar::Float(v) if v.is_nan() => {
            bail!(Value, "cannot convert NaN to integer ratio")
        }
        WeakScalar::Float(v) if v.is_infinite() => {
            bail!(Overflow, "cannot convert Infinity to integer ratio")
        }
        WeakScalar::Float(v) => integer_ratio(*v),
        WeakScalar::Complex(_) => return Ok(None),
    };
    if matches!(op, BinOp::TrueDiv | BinOp::FloorDiv) && numerator.is_zero() {
        return Err(err!(ZeroDivision, "integer division or modulo by zero"));
    }
    match op {
        BinOp::Mul => big_delta(&divide_nearest(&(us * numerator), &denominator)),
        BinOp::TrueDiv => big_delta(&divide_nearest(&(us * denominator), &numerator)),
        BinOp::FloorDiv => big_delta(&big_divmod(&us, &numerator).0),
        _ => return Ok(None),
    }
    .map(Some)
}

pub(super) fn unary(op: UnOp, a: &Value) -> Result<Option<Value>> {
    let Value::TimeDelta(d) = a else { return Ok(None) };
    let us = BigInt::from(length(d));
    match op {
        UnOp::Pos => Ok(Some(a.clone())),
        UnOp::Neg => big_delta(&-us).map(Some),
        UnOp::Abs => big_delta(&us.abs()).map(Some),
        UnOp::Invert => Ok(None),
    }
}

/// The order of two times of the same type; `None` for other values.
pub(super) fn compare(a: &Value, b: &Value) -> Option<Ordering> {
    match (a, b) {
        (Value::Date(a), Value::Date(b)) => Some(a.days().cmp(&b.days())),
        (Value::DateTime(a), Value::DateTime(b)) => Some(moment(a).cmp(&moment(b))),
        (Value::TimeDelta(a), Value::TimeDelta(b)) => Some(length(a).cmp(&length(b))),
        _ => None,
    }
}

/// Attributes that hold a number.
pub(super) fn get_attr(a: &Value, name: &str) -> Option<Value> {
    let number = match (a, name) {
        (Value::Date(t) | Value::DateTime(t), "year") => t.year,
        (Value::Date(t) | Value::DateTime(t), "month") => t.month.into(),
        (Value::Date(t) | Value::DateTime(t), "day") => t.day.into(),
        (Value::DateTime(t), "hour") => t.hour.into(),
        (Value::DateTime(t), "minute") => t.min.into(),
        (Value::DateTime(t), "second") => t.sec.into(),
        (Value::DateTime(t), "microsecond") => t.us.into(),
        (Value::TimeDelta(t), "days") => t.day,
        (Value::TimeDelta(t), "seconds") => t.sec.into(),
        (Value::TimeDelta(t), "microseconds") => t.us.into(),
        _ => return None,
    };
    Some(Value::Int(number.into()))
}
