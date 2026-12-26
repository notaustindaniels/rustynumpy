//! `repr` and `str` of values.

use std::borrow::Cow;
use std::cell::Cell;

use num_bigint::BigInt;

use super::{Value, arrays, nested, ops};
use crate::dtype::DTypeClass;
use crate::error::Result;
use crate::printing::{self, TextKind, date_text, datetime_text, timedelta_text};
use crate::pytext::{self, FormatArg, FormatObject};
use crate::scalar::Scalar;

impl Value {
    /// Python's `repr`.
    pub fn repr(&self) -> Result<String> {
        Ok(match self {
            Value::None => "None".to_owned(),
            Value::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
            // Python refuses to write integers with thousands of digits.
            Value::Int(v) => match v.as_i64() {
                Some(v) => v.to_string(),
                None => pytext::format_spec(&FormatArg::Int(v.to_bigint()), "")?,
            },
            Value::Float(v) => pytext::repr_f64(*v),
            Value::Complex(v) => pytext::repr_complex(v.re, v.im),
            Value::Str(v) => pytext::repr_str(&v.chars().map(u32::from).collect::<Vec<_>>()),
            Value::WideStr(v) => pytext::repr_str(v),
            Value::Bytes(v) => pytext::repr_bytes(v),
            Value::Tuple(v) => match &join(v)?[..] {
                item if v.len() == 1 => format!("({item},)"),
                items => format!("({items})"),
            },
            Value::List(v) => format!("[{}]", join(v)?),
            Value::Date(v) => date_text(v, TextKind::Repr),
            Value::DateTime(v) => datetime_text(v, TextKind::Repr),
            Value::TimeDelta(v) => timedelta_text(v, TextKind::Repr),
            Value::DType(v) => format!("{v:?}"),
            Value::Scalar(v) => scalar_text(v, printing::scalar_repr)?,
            Value::Array(v) => nested(REPR, 10, || printing::array_repr(v))?,
        })
    }

    /// Python's `str`. A lone surrogate, which Rust text cannot hold, becomes U+FFFD.
    pub fn str(&self) -> Result<String> {
        Ok(match self {
            Value::Str(v) => v.clone(),
            Value::WideStr(v) => {
                let char = |&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER);
                v.iter().map(char).collect()
            }
            Value::Date(v) => date_text(v, TextKind::Str),
            Value::DateTime(v) => datetime_text(v, TextKind::Str),
            Value::TimeDelta(v) => timedelta_text(v, TextKind::Str),
            Value::DType(v) => v.to_string(),
            Value::Scalar(v) => scalar_text(v, printing::scalar_str)?,
            Value::Array(v) => nested(REPR, 10, || printing::array_str(v))?,
            other => other.repr()?,
        })
    }

    /// The code points of `str(value)`.
    pub(super) fn str_code_points(&self) -> Result<Vec<u32>> {
        match self.code_points() {
            Some(text) => Ok(text),
            None => Ok(self.str()?.chars().map(u32::from).collect()),
        }
    }
}

impl FormatObject for Value {
    fn type_name(&self) -> Cow<'_, str> {
        self.type_name()
    }
    fn str(&self) -> Result<Vec<u32>> {
        self.str_code_points()
    }
    fn repr(&self) -> Result<Vec<u32>> {
        Ok(self.repr()?.chars().map(u32::from).collect())
    }
    fn index(&self) -> Option<BigInt> {
        ops::index(self).ok().flatten().map(|v| v.to_bigint())
    }
    fn int(&self) -> Option<Result<BigInt>> {
        arrays::to_int(self).map(|v| v.map(|v| v.to_bigint()))
    }
    fn float(&self) -> Result<f64> {
        arrays::to_float(self)
    }
    fn bytes(&self) -> Option<Vec<u8>> {
        arrays::buffer(self).ok().flatten()
    }
    fn is_bytes(&self) -> bool {
        matches!(self, Value::Bytes(_) | Value::Scalar(Scalar::Bytes(_)))
    }
    fn text(&self) -> Option<Vec<u32>> {
        self.without_text_type().code_points()
    }
}

/// Text of a NumPy scalar. A user-defined dtype that has none of its own for its elements asks
/// the runtime, which leads back to here.
fn scalar_text(v: &Scalar, text: fn(&Scalar) -> Result<String>) -> Result<String> {
    thread_local!(static ASKED: Cell<bool> = const { Cell::new(false) });
    let Scalar::Void(element) = v else { return text(v) };
    let DTypeClass::User(class) = element.dtype().class() else { return text(v) };
    if ASKED.replace(true) {
        return Ok(format!("<{} object>", class.get().class_name()));
    }
    let result = text(v);
    ASKED.set(false);
    result
}

const REPR: &str = " while getting the repr of an object";

fn join(items: &[Value]) -> Result<String> {
    let items = nested(REPR, 1, || items.iter().map(Value::repr).collect::<Result<Vec<_>>>())?;
    Ok(items.join(", "))
}
