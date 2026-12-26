//! Python's `str` methods as `_core/arrayprint.py` uses them, and `repr` and `str` of the
//! Python objects that `ndarray.item` returns.

use crate::array::NdArray;
use crate::datetime::calendar::{
    DateTimeFields, DateTimeItem, TimeDeltaFields, TimeDeltaItem, datetime_item, timedelta_item,
};
use crate::dtype::TypeNum;
use crate::error::Result;
use crate::object;
use crate::pytext;
use crate::scalar::Scalar;
use crate::strings::unicode;

use super::scalar::{scalar_text, text_of};
use super::{TextKind, array_repr};

/// `len(s)`
pub(super) fn char_len(s: &str) -> usize {
    if s.is_ascii() { s.len() } else { s.chars().count() }
}

/// `s.rstrip()`
pub(super) fn rstrip(s: &str) -> &str {
    s.trim_end_matches(|c| unicode::is_space(c as u32))
}

/// `s.splitlines()`
pub(super) fn splitlines(s: &str) -> Vec<&str> {
    let is_break = |c| {
        matches!(
            c,
            '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}'
        )
    };
    let mut lines = Vec::new();
    let mut rest = s;
    while !rest.is_empty() {
        let Some(at) = rest.find(is_break) else {
            lines.push(rest);
            break;
        };
        lines.push(&rest[..at]);
        let end = match rest[at..].strip_prefix("\r\n") {
            Some(tail) => rest.len() - tail.len(),
            None => at + rest[at..].chars().next().map_or(0, char::len_utf8),
        };
        rest = &rest[end..];
    }
    lines
}

pub(super) fn push_spaces(out: &mut String, n: usize) {
    out.extend(std::iter::repeat_n(' ', n));
}

/// Append `s.rjust(width)`.
pub(super) fn push_right(out: &mut String, s: &str, width: usize) {
    push_spaces(out, width.saturating_sub(char_len(s)));
    out.push_str(s);
}

/// `str` or `repr` of a `datetime.date`.
pub(crate) fn date_text(f: &DateTimeFields, kind: TextKind) -> String {
    match kind {
        TextKind::Str => format!("{:04}-{:02}-{:02}", f.year, f.month, f.day),
        TextKind::Repr => format!("datetime.date({}, {}, {})", f.year, f.month, f.day),
    }
}

/// `str` or `repr` of a `datetime.datetime`.
pub(crate) fn datetime_text(f: &DateTimeFields, kind: TextKind) -> String {
    match kind {
        TextKind::Str => {
            let date = date_text(f, kind);
            let mut text = format!("{date} {:02}:{:02}:{:02}", f.hour, f.min, f.sec);
            if f.us != 0 {
                text.push_str(&format!(".{:06}", f.us));
            }
            text
        }
        TextKind::Repr => {
            let mut text = format!(
                "datetime.datetime({}, {}, {}, {}, {}",
                f.year, f.month, f.day, f.hour, f.min
            );
            if f.sec != 0 || f.us != 0 {
                text.push_str(&format!(", {}", f.sec));
            }
            if f.us != 0 {
                text.push_str(&format!(", {}", f.us));
            }
            text.push(')');
            text
        }
    }
}

/// `str` or `repr` of a `datetime.timedelta`.
pub(crate) fn timedelta_text(f: &TimeDeltaFields, kind: TextKind) -> String {
    match kind {
        TextKind::Str => {
            let mut text = match f.day {
                0 => String::new(),
                1 | -1 => format!("{} day, ", f.day),
                n => format!("{n} days, "),
            };
            text.push_str(&format!("{}:{:02}:{:02}", f.sec / 3600, f.sec / 60 % 60, f.sec % 60));
            if f.us != 0 {
                text.push_str(&format!(".{:06}", f.us));
            }
            text
        }
        TextKind::Repr => {
            let parts = [("days", f.day), ("seconds", f.sec.into()), ("microseconds", f.us.into())];
            let shown: Vec<String> = parts
                .iter()
                .filter(|(_, v)| *v != 0)
                .map(|(name, v)| format!("{name}={v}"))
                .collect();
            match shown.is_empty() {
                true => "datetime.timedelta(0)".to_owned(),
                false => format!("datetime.timedelta({})", shown.join(", ")),
            }
        }
    }
}

/// `repr` of the tuple that `item` makes of a structured element.
fn tuple_text(a: &NdArray) -> Result<String> {
    let fields = a.dtype().fields().unwrap_or_default();
    let items = fields.iter().map(|field| match a.field_view(&field.name)? {
        item if item.ndim() == 0 => item_text(&item, TextKind::Repr),
        item => array_repr(&item),
    });
    let items = items.collect::<Result<Vec<_>>>()?;
    Ok(match &items[..] {
        [item] => format!("({item},)"),
        items => format!("({})", items.join(", ")),
    })
}

/// `str(a.item())`: the text of the Python object for the only element. See [`item_repr`].
pub fn item_str(a: &NdArray) -> Result<String> {
    item_text(a, TextKind::Str)
}

/// `repr(a.item())`: how Python shows the object for the only element, which is how it looks in
/// an array with the dtype `object`. Unlike [`scalar_repr`](super::scalar_repr), it does not
/// depend on the active print options, except for `longdouble`, which Python does not have:
/// it gives the digits alone.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::printing::item_repr;
/// assert_eq!(item_repr(&NdArray::from_elem(0.1f32))?, "0.10000000149011612");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn item_repr(a: &NdArray) -> Result<String> {
    item_text(a, TextKind::Repr)
}

/// [`item_repr`] or [`item_str`].
pub(super) fn item_text(a: &NdArray, kind: TextKind) -> Result<String> {
    let item = a.to_scalar()?;
    let float = |v: f64| Ok(pytext::repr_f64(v));
    match &item {
        Scalar::Bool(v) => Ok(if *v { "True" } else { "False" }.to_owned()),
        Scalar::F16(v) => float(v.to_f64()),
        Scalar::F32(v) => float(*v as f64),
        Scalar::F64(v) => float(*v),
        Scalar::C64(v) => Ok(pytext::repr_complex(v.re as f64, v.im as f64)),
        Scalar::C128(v) => Ok(pytext::repr_complex(v.re, v.im)),
        Scalar::Bytes(v) => Ok(pytext::repr_bytes(v)),
        Scalar::Str(v) if kind == TextKind::Repr => Ok(pytext::repr_str(v)),
        Scalar::DateTime(v, meta) => Ok(match datetime_item(*v, *meta)? {
            DateTimeItem::None => "None".to_owned(),
            DateTimeItem::Int(v) => v.to_string(),
            DateTimeItem::Date(f) => date_text(&f, kind),
            DateTimeItem::DateTime(f) => datetime_text(&f, kind),
        }),
        Scalar::TimeDelta(v, meta) => Ok(match timedelta_item(*v, *meta)? {
            TimeDeltaItem::None => "None".to_owned(),
            TimeDeltaItem::Int(v) => v.to_string(),
            TimeDeltaItem::Delta(f) => timedelta_text(&f, kind),
        }),
        Scalar::Void(v) if v.dtype().has_fields() => tuple_text(v),
        Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
            // SAFETY: a void element of this size.
            let bytes = unsafe { std::slice::from_raw_parts(v.data_ptr(), v.itemsize()) };
            Ok(pytext::repr_bytes(bytes))
        }
        Scalar::Void(v) => {
            // SAFETY: the element of a dtype without fields.
            let item = unsafe { object::runtime().load(v.dtype(), v.data_ptr())? };
            match kind {
                TextKind::Str => object::runtime().str(&item),
                TextKind::Repr => object::runtime().repr(&item),
            }
        }
        Scalar::VString(_) => text_of(a, kind),
        // Python has no such type, so the item is a NumPy scalar or the object itself. The
        // `repr` of integers has no type in this mode.
        _ => scalar_text(&item, kind, super::Legacy::V1_13),
    }
}
