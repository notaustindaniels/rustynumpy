//! Comparison, truth and hashes of values (`Objects/object.c`, `tupleobject.c`,
//! `Python/pyhash.c` of CPython 3.13).

use std::cmp::Ordering;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::number::{cmp_int_float, hash_complex, hash_float, hash_int, valid_hash};
use super::{Value, arrays, convert, nested, times};
use crate::args::Casting;
use crate::bail;
use crate::dtype::{DType, can_cast_dtypes};
use crate::error::Result;
use crate::object::CmpOp;
use crate::operand::WeakScalar;

impl CmpOp {
    /// The operator as text.
    pub fn symbol(self) -> &'static str {
        match self {
            CmpOp::Lt => "<",
            CmpOp::Le => "<=",
            CmpOp::Eq => "==",
            CmpOp::Ne => "!=",
            CmpOp::Gt => ">",
            CmpOp::Ge => ">=",
        }
    }

    /// `b <op> a` is the same as `a <op.reflected()> b`.
    pub fn reflected(self) -> CmpOp {
        match self {
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
            same => same,
        }
    }

    /// Is this neither `==` nor `!=`?
    pub(super) fn is_ordering(self) -> bool {
        !matches!(self, CmpOp::Eq | CmpOp::Ne)
    }

    /// Does the comparison hold for this order? `None` is that of NaN.
    pub(super) fn holds(self, order: Option<Ordering>) -> bool {
        match self {
            CmpOp::Lt => order == Some(Ordering::Less),
            CmpOp::Le => matches!(order, Some(Ordering::Less | Ordering::Equal)),
            CmpOp::Eq => order == Some(Ordering::Equal),
            CmpOp::Ne => order != Some(Ordering::Equal),
            CmpOp::Gt => order == Some(Ordering::Greater),
            CmpOp::Ge => matches!(order, Some(Ordering::Greater | Ordering::Equal)),
        }
    }
}

/// `a op b` (`PyObject_RichCompare`). `same` tells that both are one object, so that the
/// elements of lists are, too.
pub(super) fn compare(op: CmpOp, a: &Value, b: &Value, same: bool) -> Result<Value> {
    let types = (a, b);
    let (a, b) = (&*a.without_text_type(), &*super::for_operator(!op.is_ordering(), a, b));
    if let Some(holds) = compare_dtypes(op, a, b)? {
        return Ok(Value::Bool(holds));
    }
    if a.is_numpy() || b.is_numpy() {
        return nested(" in comparison", 10, || arrays::compare(op, types.0, types.1));
    }
    let order = match (a, b) {
        (Value::Tuple(x), Value::Tuple(y)) | (Value::List(x), Value::List(y)) => {
            return nested(" in comparison", 1, || compare_items(op, x, y, same));
        }
        (Value::Str(x), Value::Str(y)) => Some(Some(x.cmp(y))),
        (Value::Str(_) | Value::WideStr(_), Value::Str(_) | Value::WideStr(_)) => {
            Some(Some(a.code_points().cmp(&b.code_points())))
        }
        (Value::Bytes(x), Value::Bytes(y)) => Some(Some(x.cmp(y))),
        _ => match (a.number(), b.number()) {
            (Some(x), Some(y)) => number_order(op, &x, &y),
            _ => times::compare(a, b).map(Some),
        },
    };
    Ok(Value::Bool(match (order, op) {
        (Some(order), _) => op.holds(order),
        // Objects without an order are equal if they are the same.
        (None, CmpOp::Eq) => same || is_none(a) && is_none(b),
        (None, CmpOp::Ne) => !(same || is_none(a) && is_none(b)),
        (None, _) => return Err(unsupported(op, types.0, types.1)),
    }))
}

/// The comparison of a dtype with another object, which becomes a dtype, too
/// (`arraydescr_richcompare`). `None` if there is no dtype, or if the other object has a
/// comparison of its own or does not stand for one.
fn compare_dtypes(op: CmpOp, a: &Value, b: &Value) -> Result<Option<bool>> {
    let (own, other, op) = match (a, b) {
        (Value::DType(a), b) => (a, b, op),
        (a, Value::DType(b)) if !a.is_numpy() => (b, a, op.reflected()),
        _ => return Ok(None),
    };
    let Some(other) = convert::to_dtype(other) else { return Ok(None) };
    let casts = |a: &DType, b: &DType| can_cast_dtypes(a, b, Casting::Safe);
    let equal = own.is_equivalent(&other);
    // This is no order: dtypes that differ in their byte order are both less and greater.
    Ok(Some(match op {
        CmpOp::Eq => equal,
        CmpOp::Ne => !equal,
        CmpOp::Lt => !equal && casts(own, &other),
        CmpOp::Le => casts(own, &other),
        CmpOp::Gt => !equal && casts(&other, own),
        CmpOp::Ge => casts(&other, own),
    }))
}

fn is_none(a: &Value) -> bool {
    matches!(a, Value::None)
}

#[cold]
pub(super) fn unsupported(op: CmpOp, a: &Value, b: &Value) -> crate::Error {
    crate::err!(
        Type,
        "'{}' not supported between instances of '{}' and '{}'",
        op.symbol(),
        a.type_name(),
        b.type_name()
    )
}

/// The order of two numbers. Complex numbers are only equal or not.
fn number_order(op: CmpOp, a: &WeakScalar, b: &WeakScalar) -> Option<Option<Ordering>> {
    use WeakScalar::*;
    Some(match (a, b) {
        (Int(x), Int(y)) => Some(match (x.as_i64(), y.as_i64()) {
            (Some(x), Some(y)) => x.cmp(&y),
            _ => x.to_bigint().cmp(&y.to_bigint()),
        }),
        (Float(x), Float(y)) => x.partial_cmp(y),
        (Int(x), Float(y)) => cmp_int_float(x, *y),
        (Float(x), Int(y)) => cmp_int_float(y, *x).map(Ordering::reverse),
        _ if !matches!(op, CmpOp::Eq | CmpOp::Ne) => return None,
        (Complex(x), Complex(y)) => (x == y).then_some(Ordering::Equal),
        (Complex(x), y) | (y, Complex(x)) => match y {
            _ if x.im != 0.0 => None,
            Int(y) => cmp_int_float(y, x.re),
            Float(y) => y.partial_cmp(&x.re),
            Complex(_) => unreachable!("matched above"),
        },
    })
}

/// The first elements that differ decide, else the lengths.
fn compare_items(op: CmpOp, a: &[Value], b: &[Value], same: bool) -> Result<Value> {
    let equality = matches!(op, CmpOp::Eq | CmpOp::Ne);
    if equality && a.len() != b.len() {
        return Ok(Value::Bool(op == CmpOp::Ne));
    }
    for (x, y) in a.iter().zip(b) {
        let same = same || arrays::are_same(x, y);
        if !same && !is_true(&compare(CmpOp::Eq, x, y, false)?)? {
            return match equality {
                true => Ok(Value::Bool(op == CmpOp::Ne)),
                false => compare(op, x, y, false),
            };
        }
    }
    Ok(Value::Bool(op.holds(Some(a.len().cmp(&b.len())))))
}

/// `bool(a == b)`
pub(super) fn equal(a: &Value, b: &Value) -> Result<bool> {
    is_true(&compare(CmpOp::Eq, a, b, false)?)
}

/// `bool(a)`
pub(super) fn is_true(a: &Value) -> Result<bool> {
    Ok(match a {
        Value::None => false,
        Value::Bool(v) => *v,
        Value::Int(v) => !v.is_zero(),
        Value::Float(v) => *v != 0.0,
        Value::Complex(v) => v.re != 0.0 || v.im != 0.0,
        Value::Str(v) => !v.is_empty(),
        Value::WideStr(v) => !v.is_empty(),
        Value::Bytes(v) => !v.is_empty(),
        Value::Tuple(v) | Value::List(v) => !v.is_empty(),
        Value::Date(_) | Value::DateTime(_) | Value::DType(_) => true,
        Value::TimeDelta(v) => v.day != 0 || v.sec != 0 || v.us != 0,
        Value::Scalar(_) | Value::Array(_) => return nested("", 10, || arrays::is_true(a)),
    })
}

/// Any hash that is the same for equal values. Python's own hashes of texts and dates change
/// from one start of the interpreter to the next.
fn any_hash(v: impl Hash) -> i64 {
    let mut hasher = DefaultHasher::new();
    v.hash(&mut hasher);
    valid_hash(hasher.finish() as i64)
}

/// `hash(a)`. Those of numbers, `None` and tuples of them are Python's, except for NaN.
pub(super) fn hash(a: &Value) -> Result<i64> {
    Ok(match a {
        Value::None => 0xfca8_6420,
        Value::Bool(v) => *v as i64,
        Value::Int(v) => hash_int(v),
        Value::Float(v) => hash_float(*v),
        Value::Complex(v) => hash_complex(*v),
        Value::Str(_) | Value::WideStr(_) => any_hash(a.code_points()),
        Value::Bytes(v) => any_hash(v),
        Value::Tuple(v) => {
            let items = nested("", 1, || v.iter().map(hash).collect::<Result<Vec<_>>>())?;
            hash_tuple(&items)
        }
        Value::Date(v) => any_hash(("date", v)),
        Value::DateTime(v) => any_hash(("datetime", v)),
        Value::TimeDelta(v) => {
            hash_tuple(&[hash_int(&v.day.into()), hash_int(&v.sec.into()), hash_int(&v.us.into())])
        }
        Value::DType(v) => any_hash(format!("{v:?}")),
        Value::Scalar(v) => return arrays::hash_scalar(v),
        Value::List(_) | Value::Array(_) => {
            bail!(Type, "unhashable type: '{}'", a.type_name())
        }
    })
}

/// `tuplehash`
pub(super) fn hash_tuple(items: &[i64]) -> i64 {
    const P1: u64 = 11400714785074694791;
    const P2: u64 = 14029467366897019727;
    const P5: u64 = 2870177450012600261;
    let mut acc = P5;
    for &item in items {
        acc = acc.wrapping_add((item as u64).wrapping_mul(P2));
        acc = acc.rotate_left(31).wrapping_mul(P1);
    }
    acc = acc.wrapping_add(items.len() as u64 ^ (P5 ^ 3527539));
    if acc == u64::MAX { 1546275796 } else { acc as i64 }
}
