//! Elements as text the way `tofile` writes them: `str(a.item(i))` or `format % a.item(i)`.

use std::borrow::Cow;

use num_bigint::BigInt;
use num_traits::ToPrimitive;
use rustynumpy_math::half;

use crate::array::NdArray;
use crate::datetime::calendar::{DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item};
use crate::dtype::{DType, NaKind, TypeNum};
use crate::element::c128;
use crate::error::{Error, ErrorKind, Result};
use crate::object::{BinOp, ObjectRef, runtime};
use crate::printing::array_repr;
use crate::pytext::{
    FormatArg, FormatObject, percent_format_u32, repr_bytes, repr_complex, repr_f64, repr_str,
};
use crate::scalar::Scalar;
use crate::warnings::{Category, warn};

/// What `a.item()` returns.
enum Item {
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Complex(c128),
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    /// The only numbers that Python has no type for.
    LongDouble(f64),
    CLongDouble(c128),
    /// `str(x)`, `repr(x)` and the name of the type of everything else.
    Other(String, String, String),
    Object(ObjectRef),
}

/// `str(x)`, `repr(x)` and the name of the type of something that is no number.
#[derive(Debug)]
struct Texts<'a>(Vec<u32>, Vec<u32>, &'a str);

impl FormatObject for Texts<'_> {
    fn type_name(&self) -> Cow<'_, str> {
        self.2.into()
    }
    fn str(&self) -> Result<Vec<u32>> {
        Ok(self.0.clone())
    }
    fn repr(&self) -> Result<Vec<u32>> {
        Ok(self.1.clone())
    }
    fn index(&self) -> Option<BigInt> {
        None
    }
    fn int(&self) -> Option<Result<BigInt>> {
        None
    }
    fn float(&self) -> Result<f64> {
        crate::bail!(Type, "must be real number, not {}", self.2)
    }
    fn bytes(&self) -> Option<Vec<u8>> {
        None
    }
    fn text(&self) -> Option<Vec<u32>> {
        None
    }
}

impl Item {
    fn other(str: &str, repr: String, type_name: &str) -> Item {
        Item::Other(str.to_owned(), repr, type_name.to_owned())
    }

    fn new(value: &Scalar) -> Result<Item> {
        Ok(match value {
            Scalar::Bool(v) => Item::Bool(*v),
            Scalar::I8(v) => Item::Int((*v).into()),
            Scalar::U8(v) => Item::Int((*v).into()),
            Scalar::I16(v) => Item::Int((*v).into()),
            Scalar::U16(v) => Item::Int((*v).into()),
            Scalar::I32(v) => Item::Int((*v).into()),
            Scalar::U32(v) => Item::Int((*v).into()),
            Scalar::I64(v) | Scalar::LongLong(v) => Item::Int((*v).into()),
            Scalar::U64(v) | Scalar::ULongLong(v) => Item::Int((*v).into()),
            Scalar::F16(v) => Item::Float(half::to_f64(*v)),
            Scalar::F32(v) => Item::Float((*v).into()),
            Scalar::F64(v) => Item::Float(*v),
            Scalar::C64(v) => Item::Complex(c128::new(v.re.into(), v.im.into())),
            Scalar::C128(v) => Item::Complex(*v),
            Scalar::LongDouble(v) => Item::LongDouble(*v),
            Scalar::CLongDouble(v) => Item::CLongDouble(*v),
            Scalar::Bytes(v) => Item::Bytes(v.clone()),
            Scalar::Str(v) => Item::Str(v.clone()),
            Scalar::VString(Some(v)) => Item::Str(v.chars().map(u32::from).collect()),
            // Not here: only the array knows what stands for a missing text.
            Scalar::VString(None) => Item::none(),
            Scalar::DateTime(v, meta) => match datetime_item(*v, *meta)? {
                DateTimeItem::None => Item::none(),
                DateTimeItem::Int(v) => Item::Int(v.into()),
                DateTimeItem::Date(d) => {
                    let (y, m, d) = (d.year, d.month, d.day);
                    let str = format!("{y:04}-{m:02}-{d:02}");
                    Item::other(&str, format!("datetime.date({y}, {m}, {d})"), "datetime.date")
                }
                DateTimeItem::DateTime(t) => {
                    let (y, m, d) = (t.year, t.month, t.day);
                    let mut str =
                        format!("{y:04}-{m:02}-{d:02} {:02}:{:02}:{:02}", t.hour, t.min, t.sec);
                    let mut repr =
                        format!("datetime.datetime({y}, {m}, {d}, {}, {}", t.hour, t.min);
                    if t.us != 0 {
                        str += &format!(".{:06}", t.us);
                        repr += &format!(", {}, {}", t.sec, t.us);
                    } else if t.sec != 0 {
                        repr += &format!(", {}", t.sec);
                    }
                    Item::other(&str, repr + ")", "datetime.datetime")
                }
            },
            Scalar::TimeDelta(v, meta) => match timedelta_item(*v, *meta)? {
                TimeDeltaItem::None => Item::none(),
                TimeDeltaItem::Int(v) => Item::Int(v.into()),
                TimeDeltaItem::Delta(t) => delta(t.day, t.sec, t.us),
            },
            Scalar::Void(a) => return Item::void(a),
            Scalar::Object(o) => Item::Object(o.clone()),
        })
    }

    fn none() -> Item {
        Item::other("None", "None".into(), "NoneType")
    }

    fn void(a: &NdArray) -> Result<Item> {
        let Some(fields) = a.dtype().fields() else {
            return Ok(if a.dtype().num() == TypeNum::User {
                Item::new(&a.astype(DType::STR0)?.to_scalar()?)?
            } else {
                Item::Bytes(a.tobytes(crate::Order::C)?)
            });
        };
        let mut text = String::from("(");
        for (i, field) in fields.iter().enumerate() {
            if i > 0 {
                text.push_str(", ");
            }
            let value = a.field_view(&field.name)?;
            if value.ndim() == 0 {
                text.push_str(&Item::new(&value.to_scalar()?)?.repr()?);
            } else {
                text.push_str(&array_repr(&value)?);
            }
        }
        text.push_str(if fields.len() == 1 { ",)" } else { ")" });
        Ok(Item::other(&text.clone(), text, "tuple"))
    }

    /// `str(item)` as code points.
    fn str(&self) -> Result<Vec<u32>> {
        Ok(match self {
            Item::Object(o) => code_points(&runtime().str(o)?),
            Item::Str(s) => s.clone(),
            Item::Other(str, ..) => code_points(str),
            Item::LongDouble(v) => code_points(&repr_f64(*v)),
            Item::CLongDouble(v) => code_points(&repr_complex(v.re, v.im)),
            _ => code_points(&self.repr()?),
        })
    }

    fn repr(&self) -> Result<String> {
        Ok(match self {
            Item::Object(o) => runtime().repr(o)?,
            Item::Bool(v) => if *v { "True" } else { "False" }.into(),
            Item::Int(v) => v.to_string(),
            Item::Float(v) => repr_f64(*v),
            Item::Complex(v) => repr_complex(v.re, v.im),
            Item::Str(s) => repr_str(s),
            Item::Bytes(b) => repr_bytes(b),
            Item::LongDouble(v) => format!("np.longdouble('{}')", repr_f64(*v)),
            Item::CLongDouble(v) => {
                let text = repr_complex(v.re, v.im);
                let text = text.trim_start_matches('(').trim_end_matches(')');
                format!("np.clongdouble('{text}')")
            }
            Item::Other(_, repr, _) => repr.clone(),
        })
    }

    /// `format % (item,)`
    fn formatted(&self, format: &[u32]) -> Result<Vec<u32>> {
        let texts;
        // Conversions to text get the object, those to numbers what `float(x)` returns.
        let object = |type_name: &str| {
            let texts = Texts(self.str()?, code_points(&self.repr()?), type_name);
            percent_format_u32(format, &[FormatArg::Object(&texts)])
        };
        let arg = match self {
            Item::LongDouble(v) => {
                let text = object("numpy.longdouble");
                return text.or_else(|e| long_number(format, *v).unwrap_or(Err(e)));
            }
            Item::CLongDouble(v) => {
                let text = object("numpy.clongdouble");
                return text.or_else(|e| {
                    let Some(text) = long_number(format, v.re) else { return Err(e) };
                    let message = "Casting complex values to real discards the imaginary part";
                    warn(Category::Complex, message)?;
                    text
                });
            }
            Item::Bool(v) => FormatArg::Bool(*v),
            Item::Int(v) => FormatArg::Int(v.clone()),
            Item::Float(v) => FormatArg::Float(*v),
            Item::Complex(v) => FormatArg::Complex(*v),
            Item::Str(s) => FormatArg::Str(s),
            Item::Bytes(b) => FormatArg::Bytes(b),
            Item::Other(s, r, type_name) => {
                texts = Texts(code_points(s), code_points(r), type_name);
                FormatArg::Object(&texts)
            }
            Item::Object(o) => {
                let runtime = runtime();
                let args = runtime.sequence(vec![o.clone()], true)?;
                let format = runtime.from_scalar(&Scalar::Str(format.to_vec()))?;
                let text = runtime.binary(BinOp::Mod, &format, &args)?;
                return Ok(code_points(&runtime.str(&text)?));
            }
        };
        percent_format_u32(format, &[arg])
    }
}

/// `format % x` if the format wants a number and accepts a `float`.
fn long_number(format: &[u32], x: f64) -> Option<Result<Vec<u32>>> {
    match percent_format_u32(format, &[FormatArg::Float(x)]) {
        Err(e) if e.kind() == ErrorKind::Type => None,
        Err(e) => {
            let message = e.message().replace(" float ", " longdouble ");
            Some(Err(Error::new(e.kind(), message)))
        }
        text => Some(text),
    }
}

/// `datetime.timedelta(days, seconds, microseconds)`
fn delta(days: i64, seconds: i32, us: i32) -> Item {
    let mut str = String::new();
    if days != 0 {
        str += &format!("{days} day{}, ", if days.abs() == 1 { "" } else { "s" });
    }
    str += &format!("{}:{:02}:{:02}", seconds / 3600, seconds / 60 % 60, seconds % 60);
    if us != 0 {
        str += &format!(".{us:06}");
    }
    let parts = [("days", days), ("seconds", seconds.into()), ("microseconds", us.into())];
    let parts: Vec<String> =
        parts.iter().filter(|p| p.1 != 0).map(|(name, v)| format!("{name}={v}")).collect();
    let parts = if parts.is_empty() { "0".into() } else { parts.join(", ") };
    Item::other(&str, format!("datetime.timedelta({parts})"), "datetime.timedelta")
}

pub(super) fn code_points(s: &str) -> Vec<u32> {
    s.chars().map(u32::from).collect()
}

/// Append the text of an element, which must be ASCII. `format` is empty or a format string
/// for the `%` operator.
pub(super) fn write_item(
    out: &mut Vec<u8>,
    value: &Scalar,
    dtype: &DType,
    format: &[u32],
) -> Result<()> {
    // The most common cases without detours.
    if format.is_empty() {
        let text = match value {
            Scalar::F64(v) | Scalar::LongDouble(v) => repr_f64(*v),
            Scalar::F32(v) => repr_f64((*v).into()),
            Scalar::I64(v) | Scalar::LongLong(v) => v.to_string(),
            Scalar::I32(v) => v.to_string(),
            Scalar::U8(v) => v.to_string(),
            _ => String::new(),
        };
        if !text.is_empty() {
            out.extend_from_slice(text.as_bytes());
            return Ok(());
        }
    }
    let item = match (value, &dtype.vstring_params().na) {
        (Scalar::VString(None), Some(na)) => match &na.kind {
            NaKind::Str(s) => Item::Str(code_points(s)),
            NaKind::Nan if na.name == "nan" => Item::Float(f64::NAN),
            _ if na.name == "None" => Item::none(),
            _ => Item::other(&na.name, runtime().metadata_repr(&na.object), "object"),
        },
        _ => Item::new(value)?,
    };
    let text = if format.is_empty() { item.str()? } else { item.formatted(format)? };
    let is_ascii = |c: &u32| c.to_u8().is_some_and(|c| c.is_ascii());
    if let Some(start) = text.iter().position(|c| !is_ascii(c)) {
        let len = text[start..].iter().take_while(|c| !is_ascii(c)).count();
        let reason = "ordinal not in range(128)";
        return Err(Error::unicode_encode("ascii", &text, start, start + len, reason));
    }
    out.extend(text.iter().map(|&c| c as u8));
    Ok(())
}
