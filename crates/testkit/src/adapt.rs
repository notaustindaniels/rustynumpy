//! The only module that depends on details of `rustynumpy_core` that are still
//! growing: element storage of object and string arrays, dtype construction, the
//! warnings handler and error names.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use rustynumpy_core::datetime::calendar::{DateTimeFields, TimeDeltaFields};
use rustynumpy_core::dtype::{
    ByteOrder, DateTimeMeta, DateTimeUnit, ExtKind, Field, Metadata, NaKind, NaObject, Title,
    TypeNum, VStringParams,
};
use rustynumpy_core::element::Element;
use rustynumpy_core::error::Detail;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::{Constant, Value as Object};
use rustynumpy_core::strings::vstring;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Error, ErrorKind, NdArray, Scalar};
use serde_json::Value as Json;

use crate::decode::Memory;
use crate::value::Value;

// --- errors and warnings ------------------------------------------------------

/// Name of the Python exception for `error`.
pub fn error_name(error: &Error) -> &'static str {
    match (error.kind(), error.detail()) {
        (ErrorKind::Memory, Detail::Memory { .. }) => "_ArrayMemoryError",
        (kind, _) => kind.python_name(),
    }
}

thread_local! {
    static CAPTURED: RefCell<Option<Vec<(String, String)>>> = const { RefCell::new(None) };
}

fn collect(category: Category, message: &str) -> rustynumpy_core::Result<()> {
    CAPTURED.with_borrow_mut(|slot| {
        if let Some(list) = slot {
            list.push((category.python_name().to_owned(), message.to_owned()));
        }
    });
    Ok(())
}

/// Install the handler that [`capture_warnings`] needs. It is process-wide, so tests
/// of the same binary must not install another one.
pub fn install_warnings_handler() {
    warnings::set_handler(Some(collect));
}

/// Start collecting the warnings issued by this thread.
pub fn begin_warnings() {
    CAPTURED.set(Some(Vec::new()));
}

/// Stop collecting; returns `(category, message)` in order.
pub fn end_warnings() -> Vec<(String, String)> {
    CAPTURED.take().unwrap_or_default()
}

// --- dtypes -------------------------------------------------------------------

/// `StringDType` compares missing-value objects by identity, so equal ones have to be
/// the same object.
fn na_object(json: &Json, value: &Value) -> Result<Arc<NaObject>, String> {
    static KNOWN: Mutex<Vec<(Json, Arc<NaObject>)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, na)) = known.iter().find(|(j, _)| j == json) {
        return Ok(na.clone());
    }
    let (kind, name, object) = match value {
        Value::Float(v) if v.is_nan() => (NaKind::Nan, "nan".to_owned(), Constant::Float(*v)),
        Value::None => (NaKind::Other, "None".to_owned(), Constant::None),
        Value::Str(text) => {
            let text = string(text)?;
            (NaKind::Str(text.clone()), text.clone(), Constant::Str(text))
        }
        other => return Err(format!("na_object of type {} is not supported", other.type_name())),
    };
    let object: Metadata = Arc::new(object);
    let na = Arc::new(NaObject { object, kind, name });
    known.push((json.clone(), na.clone()));
    Ok(na)
}

fn string(code_points: &[u32]) -> Result<String, String> {
    let chars = code_points.iter().map(|&c| char::from_u32(c));
    chars.collect::<Option<_>>().ok_or_else(|| "text with surrogates is not supported".to_owned())
}

/// Decode what `golden.encode_dtype` wrote.
pub fn decode_dtype(json: &Json) -> Result<DType, String> {
    let bad = || format!("invalid dtype record {json}");
    if let Some(code) = json.as_str() {
        return dtype_from_code(code).ok_or_else(bad);
    }
    let size = |v: &Json| v.as_u64().map(|v| v as usize).ok_or_else(bad);
    if let Some(p) = json.get("vstring") {
        return Ok(DType::vstring(VStringParams {
            na: match p.get("na") {
                Some(na) => Some(na_object(na, &Memory::new(&[]).value(na)?)?),
                None => None,
            },
            no_coerce: p["coerce"] == Json::Bool(false),
        }));
    }
    if let Some(base) = json.get("base") {
        let shape = json["shape"].as_array().ok_or_else(bad)?;
        let shape: Vec<usize> = shape.iter().map(size).collect::<Result<_, _>>()?;
        return DType::subarray(decode_dtype(base)?, &shape).map_err(|e| e.to_string());
    }
    let mut fields = Vec::new();
    for f in json["fields"].as_array().ok_or_else(bad)? {
        fields.push(Field {
            name: f[0].as_str().ok_or("field names with surrogates are not supported")?.to_owned(),
            title: match &f[1] {
                Json::Null => None,
                t => Some(Title::Str(
                    t.as_str().ok_or("field titles with surrogates are not supported")?.to_owned(),
                )),
            },
            dtype: decode_dtype(&f[2])?,
            offset: size(&f[3])?,
        });
    }
    let aligned = json["aligned"].as_bool().ok_or_else(bad)?;
    let (itemsize, alignment) = (size(&json["size"])?, size(&json["align"])?);
    let end = |f: &Field| f.offset.saturating_add(f.dtype.itemsize());
    let apart = |a: &Field, b: &Field| end(a) <= b.offset || end(b) <= a.offset;
    let clash =
        |a: &Field, b: &Field| (a.dtype.is_refcounted() || b.dtype.is_refcounted()) && !apart(a, b);
    if itemsize > i32::MAX as usize
        || !(alignment.is_power_of_two() && alignment <= 16)
        || fields.iter().any(|f| end(f) > itemsize)
        || fields.iter().enumerate().any(|(i, a)| fields[..i].iter().any(|b| clash(a, b)))
    {
        return Err(bad());
    }
    // SAFETY: the fields are inside of the element, and references are not shared.
    Ok(unsafe { DType::struct_unchecked(fields, itemsize, alignment, aligned) })
}

/// `d`, `>d`, `S5`, `U3`, `V8`, `M[25s]`: `dtype.char` with the parameters it needs.
fn dtype_from_code(code: &str) -> Option<DType> {
    let (swapped, code) = match code.strip_prefix('>') {
        Some(rest) => (true, rest),
        None => (false, code),
    };
    let char = code.chars().next()?;
    let rest = &code[char.len_utf8()..];
    let num = TypeNum::from_char(char)?;
    let dtype = match num {
        TypeNum::String => DType::bytes(rest.parse().ok()?),
        TypeNum::Unicode => DType::str_(rest.parse().ok()?),
        TypeNum::Void => DType::void(rest.parse().ok()?),
        TypeNum::DateTime => DType::datetime(datetime_meta(rest)?),
        TypeNum::TimeDelta => DType::timedelta(datetime_meta(rest)?),
        _ if rest.is_empty() => DType::builtin(num),
        _ => return None,
    };
    Some(if swapped { dtype.with_byteorder(ByteOrder::Swapped) } else { dtype })
}

const UNITS: [(&str, DateTimeUnit); 14] = [
    ("Y", DateTimeUnit::Y),
    ("M", DateTimeUnit::M),
    ("W", DateTimeUnit::W),
    ("D", DateTimeUnit::D),
    ("h", DateTimeUnit::H),
    ("m", DateTimeUnit::Min),
    ("s", DateTimeUnit::S),
    ("ms", DateTimeUnit::Ms),
    ("us", DateTimeUnit::Us),
    ("ns", DateTimeUnit::Ns),
    ("ps", DateTimeUnit::Ps),
    ("fs", DateTimeUnit::Fs),
    ("as", DateTimeUnit::As),
    ("generic", DateTimeUnit::Generic),
];

/// `[25s]`
fn datetime_meta(text: &str) -> Option<DateTimeMeta> {
    let text = text.strip_prefix('[')?.strip_suffix(']')?;
    let digits = text.len() - text.trim_start_matches(|c: char| c.is_ascii_digit()).len();
    let num = if digits == 0 { 1 } else { text[..digits].parse().ok()? };
    let (_, base) = UNITS.iter().find(|(name, _)| *name == &text[digits..])?;
    Some(DateTimeMeta::new(*base, num))
}

/// The dtype meant by a `dtype=` argument given as text: names (`float64`, `int`),
/// character codes and `<f8`-style strings. Independent of the parser in core, which is
/// under test; `None` for what it does not know.
pub fn dtype_from_text(text: &str) -> Option<DType> {
    if let Some(num) = named_type(text) {
        return Some(DType::builtin(num));
    }
    let (swapped, text) = match text.strip_prefix(['<', '>', '=', '|']) {
        Some(rest) => (text.starts_with('>'), rest),
        None => (false, text),
    };
    let first = text.chars().next()?;
    let rest = &text[first.len_utf8()..];
    let times = [("datetime64", 'M'), ("timedelta64", 'm'), ("M8", 'M'), ("m8", 'm')];
    let time = times.iter().find_map(|(name, char)| Some((*char, text.strip_prefix(name)?)));
    let dtype = if let Some((char, unit)) = time {
        let unit = if unit.is_empty() { "[generic]" } else { unit };
        dtype_from_code(&format!("{char}{unit}"))?
    } else if text == "c" {
        DType::bytes(1)
    } else if rest.is_empty() {
        DType::builtin(TypeNum::from_char(first)?)
    } else {
        let size: usize = rest.parse().ok()?;
        match first {
            'S' => DType::bytes(size),
            'U' => DType::str_(size),
            'V' => DType::void(size),
            'O' if size == 4 || size == 8 => DType::OBJECT,
            // The first match: `long` comes before `longlong`, `double` before `longdouble`.
            _ => DType::builtin(
                (0..=23)
                    .filter_map(TypeNum::from_num)
                    .find(|n| n.kind() == first && n.itemsize() == size)?,
            ),
        }
    };
    Some(if swapped { dtype.with_byteorder(ByteOrder::Swapped) } else { dtype })
}

/// Types by name: the canonical names and NumPy's aliases for them.
fn named_type(text: &str) -> Option<TypeNum> {
    use TypeNum::*;
    Some(match text {
        "bool_" => Bool,
        "byte" => Byte,
        "ubyte" => UByte,
        "short" => Short,
        "ushort" => UShort,
        "intc" => Int,
        "uintc" => UInt,
        "int" | "intp" | "int_" | "long" => Long,
        "uint" | "uintp" | "ulong" => ULong,
        "half" => Half,
        "single" => Float,
        "float" | "double" => Double,
        "csingle" => CFloat,
        "complex" | "cdouble" => CDouble,
        "object_" => Object,
        "bytes_" => String,
        "str_" | "unicode" => Unicode,
        _ => {
            return (0..=23).filter_map(TypeNum::from_num).find(|n| n.name() == text);
        }
    })
}

/// Readable text for messages: `float64`, `>float64`, `S5`, `datetime64[25s]`,
/// `{a: int32 @0, b: float64 @8; 16 bytes, aligned}`.
pub fn dtype_text(dtype: &DType) -> String {
    let order = if dtype.is_swapped() { ">" } else { "" };
    match dtype.ext_kind() {
        ExtKind::Struct { fields, aligned } => {
            let fields: Vec<String> = fields
                .iter()
                .map(|f| {
                    let title = f.title.as_ref().map_or(String::new(), |t| format!(" ({t:?})"));
                    format!("{}{title}: {} @{}", f.name, dtype_text(&f.dtype), f.offset)
                })
                .collect();
            let aligned = if *aligned { ", aligned" } else { "" };
            return format!("{{{}; {} bytes{aligned}}}", fields.join(", "), dtype.itemsize());
        }
        ExtKind::SubArray { base, shape } => return format!("({}, {shape:?})", dtype_text(base)),
        ExtKind::VString(p) => {
            let na = p.na.as_ref().map_or(String::new(), |na| format!("na_object={}", na.name));
            let coerce = if p.no_coerce { "coerce=False" } else { "" };
            let comma = if !na.is_empty() && p.no_coerce { ", " } else { "" };
            return format!("StringDType({na}{comma}{coerce})");
        }
        _ => {}
    }
    match dtype.num() {
        TypeNum::String => format!("S{}", dtype.itemsize()),
        TypeNum::Unicode => format!("{order}U{}", dtype.itemsize() / 4),
        TypeNum::Void => format!("V{}", dtype.itemsize()),
        num @ (TypeNum::DateTime | TypeNum::TimeDelta) => {
            let meta = dtype.datetime_meta();
            let unit = UNITS.iter().find(|(_, u)| *u == meta.base).map_or("?", |(name, _)| name);
            let count = if meta.num == 1 { String::new() } else { meta.num.to_string() };
            format!("{order}{}[{count}{unit}]", num.name())
        }
        num => format!("{order}{}", num.name()),
    }
}

/// Is `actual` exactly the dtype `expected`, including everything `==` ignores: the type
/// number (`long` and `longlong` are equal), field titles, alignment and offsets?
pub fn same_dtype(expected: &DType, actual: &DType) -> bool {
    if expected.num() != actual.num()
        || expected.itemsize() != actual.itemsize()
        || expected.alignment() != actual.alignment()
        || expected.is_swapped() != actual.is_swapped()
        || expected.metadata().is_some() != actual.metadata().is_some()
    {
        return false;
    }
    match (expected.ext_kind(), actual.ext_kind()) {
        (ExtKind::Struct { fields: a, aligned: x }, ExtKind::Struct { fields: b, aligned: y }) => {
            x == y
                && a.len() == b.len()
                && a.iter().zip(b).all(|(a, b)| {
                    a.name == b.name
                        && a.title == b.title
                        && a.offset == b.offset
                        && same_dtype(&a.dtype, &b.dtype)
                })
        }
        (ExtKind::SubArray { base: a, shape: s }, ExtKind::SubArray { base: b, shape: t }) => {
            s == t && same_dtype(a, b)
        }
        // A `StringDType` without parameters may or may not have an extension record.
        _ if expected.num() == TypeNum::VString => expected == actual,
        (ExtKind::Plain, ExtKind::Plain) => expected.datetime_meta() == actual.datetime_meta(),
        _ => false,
    }
}

// --- elements -----------------------------------------------------------------

/// `np.asarray` of a Python number or string, but strings have only the size they need.
pub fn value_to_array(value: &Value) -> Option<NdArray> {
    Some(match value {
        Value::Bool(v) => NdArray::from_elem(*v),
        Value::Int(v) => match i64::try_from(v) {
            Ok(v) => NdArray::from_elem(v),
            // `np.asarray(2**63)` is a `ulonglong`, not a `ulong`.
            Err(_) => NdArray::from_scalar(&Scalar::ULongLong(u64::try_from(v).ok()?)),
        },
        Value::Float(v) => NdArray::from_elem(*v),
        Value::Complex(v) => NdArray::from_elem(*v),
        Value::Str(s) => NdArray::from_scalar(&Scalar::Str(s.clone())),
        Value::Bytes(b) => NdArray::from_scalar(&Scalar::Bytes(b.clone())),
        _ => return None,
    })
}

/// The object of the default runtime for a recorded Python value.
fn object(value: &Value) -> Result<Object, String> {
    let all = |items: &[Value]| items.iter().map(object).collect::<Result<Vec<_>, _>>();
    Ok(match value {
        Value::None => Object::None,
        Value::Bool(v) => Object::Bool(*v),
        Value::Int(v) => Object::Int(v.clone().into()),
        Value::Float(v) => Object::Float(*v),
        Value::Complex(v) => Object::Complex(*v),
        Value::Str(v) => Object::text(v),
        Value::Bytes(v) => Object::Bytes(v.clone()),
        Value::Tuple(v) => Object::Tuple(all(v)?),
        Value::List(v) => Object::List(all(v)?),
        Value::Array(a) => Object::Array(a.clone()),
        Value::NpScalar(a) => Object::Scalar(a.to_scalar().map_err(|e| e.to_string())?),
        Value::DType(v) => Object::DType(v.clone()),
        Value::Date(v) => Object::Date(date(v)?),
        Value::DateTime(v) => Object::DateTime(moment(v)?),
        Value::TimeDelta([days, sec, us]) => {
            let (day, sec, us) = (*days, *sec as i32, *us as i32);
            Object::TimeDelta(TimeDeltaFields { day, sec, us, ..TimeDeltaFields::default() })
        }
        other => {
            return Err(format!(
                "object arrays: elements of type {} are not supported yet",
                other.type_name()
            ));
        }
    })
}

fn date(v: &[i64; 3]) -> Result<DateTimeFields, String> {
    DateTimeFields::from_date(v[0], v[1] as i32, v[2] as i32).map_err(|e| e.to_string())
}

fn moment(v: &[i64; 7]) -> Result<DateTimeFields, String> {
    let [_, month, day, hour, min, sec, us] = v.map(|v| v as i32);
    DateTimeFields::from_datetime(v[0], month, day, hour, min, sec, us).map_err(|e| e.to_string())
}

/// Put `value` into an empty (null) slot of an object array.
///
/// # Safety
/// `slot` must hold an initialised object element.
pub unsafe fn store_object(slot: *mut u8, value: &Value) -> Result<(), String> {
    let object = ObjectRef::from(object(value)?);
    // SAFETY: guaranteed by the caller.
    unsafe { object.store(slot) };
    Ok(())
}

/// Python's `repr` of an element of an object array.
///
/// # Safety
/// `slot` must be valid for reading an object element of the default runtime.
pub unsafe fn object_repr(slot: *const u8) -> Result<String, String> {
    // SAFETY: guaranteed by the caller.
    let element = unsafe { ObjectRef::load(slot) };
    // SAFETY: tests run with the default runtime.
    python_repr(unsafe { Object::from_ref(&element) })
}

/// The missing value of `dtype` as recorded, if it is a decoded `StringDType` with one.
pub fn missing_value(dtype: &DType) -> Option<Value> {
    let ExtKind::VString(p) = dtype.ext_kind() else { return None };
    match p.na.as_ref()?.object.downcast_ref::<Constant>()? {
        Constant::None => Some(Value::None),
        Constant::Float(v) => Some(Value::Float(*v)),
        Constant::Str(s) => Some(Value::str(s)),
        _ => None,
    }
}

/// `repr` written independently of the one in core, which is under test, and
/// [`unescaped`]. That of arrays and of other types with a lot of rules is taken from there.
fn python_repr(value: &Object) -> Result<String, String> {
    let join = |items: &[Object]| -> Result<String, String> {
        Ok(items.iter().map(python_repr).collect::<Result<Vec<_>, _>>()?.join(", "))
    };
    Ok(match value {
        Object::None => "None".to_owned(),
        Object::Bool(v) => if *v { "True" } else { "False" }.to_owned(),
        Object::Int(v) => v.to_string(),
        Object::Float(v) => float_repr(*v),
        Object::Complex(v) => {
            let part = |v: f64| float_repr(v).trim_end_matches(".0").to_owned();
            let (re, im) = (part(v.re), part(v.im));
            let sign = if im.starts_with('-') { "" } else { "+" };
            if v.re == 0.0 && v.re.is_sign_positive() {
                format!("{im}j")
            } else {
                format!("({re}{sign}{im}j)")
            }
        }
        Object::Str(v) => quoted(v.chars(), |c| matches!(c, '\u{80}'..='\u{a0}' | '\u{ad}')),
        Object::Bytes(v) => {
            format!("b{}", quoted(v.iter().map(|&b| char::from(b)), |c| !c.is_ascii()))
        }
        Object::Tuple(v) if v.len() == 1 => format!("({},)", join(v)?),
        Object::Tuple(v) => format!("({})", join(v)?),
        Object::List(v) => format!("[{}]", join(v)?),
        other => unescaped(&other.repr().map_err(|e| e.to_string())?),
    })
}

/// Characters in quotes, those that `escaped` accepts as `\xNN`. Other characters that
/// Python takes for unprintable are left as they are: see [`unescaped`].
fn quoted(text: impl Iterator<Item = char> + Clone, escaped: fn(char) -> bool) -> String {
    let has = |c: char| text.clone().any(|x| x == c);
    let quote = if has('\'') && !has('"') { '"' } else { '\'' };
    let mut out = quote.to_string();
    for c in text {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => out.extend(['\\', c]),
            c if c < ' ' || c == '\x7f' || escaped(c) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// A `repr` made by Python with the escapes `\uNNNN` and `\UNNNNNNNN` undone. Which
/// characters Python escapes this way depends on its Unicode tables, which the test kit
/// does not have.
pub fn unescaped(repr: &str) -> String {
    let mut out = String::new();
    let mut rest = repr;
    while let Some(at) = rest.find('\\') {
        out.push_str(&rest[..at]);
        rest = &rest[at..];
        let digits = match rest.as_bytes().get(1) {
            Some(b'u') => 4,
            Some(b'U') => 8,
            _ => 0,
        };
        let code = rest.get(2..2 + digits).and_then(|hex| u32::from_str_radix(hex, 16).ok());
        match code.filter(|_| digits > 0).and_then(char::from_u32) {
            Some(c) => {
                out.push(c);
                rest = &rest[2 + digits..];
            }
            None => {
                // The character after the backslash is no escape of its own.
                let end = 1 + rest[1..].chars().next().map_or(0, char::len_utf8);
                out.push_str(&rest[..end]);
                rest = &rest[end..];
            }
        }
    }
    out + rest
}

/// Shortest digits that round-trip, with an exponent below 1e-4 and from 1e16 on.
fn float_repr(v: f64) -> String {
    if !v.is_finite() {
        return if v.is_nan() {
            "nan"
        } else if v > 0.0 {
            "inf"
        } else {
            "-inf"
        }
        .to_owned();
    }
    let mut scientific = format!("{v:e}");
    // Of two shortest numbers equally close to `v`, Python takes the one with the even last
    // digit, as formatting with a fixed number of digits does.
    let digits = scientific.split('e').next().unwrap_or_default();
    let decimals = digits.split_once('.').map_or(0, |(_, decimals)| decimals.len());
    let even = format!("{v:.decimals$e}");
    if even.parse() == Ok(v) {
        scientific = even;
    }
    let (digits, exponent) = scientific.split_once('e').expect("LowerExp writes an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp writes an exponent");
    if (-4..16).contains(&exponent) || v == 0.0 {
        // The same digits, with as many decimals as the exponent leaves over. (Only powers of
        // two may fail to read back above, and those of this size are written exactly.)
        format!("{v:.*}", (decimals as i32 - exponent).max(1) as usize)
    } else {
        let sign = if exponent < 0 { '-' } else { '+' };
        format!("{digits}e{sign}{:02}", exponent.abs())
    }
}

/// Write an element of a `StringDType` array; `None` is the missing value.
///
/// # Safety
/// `slot` must hold an initialised element.
pub unsafe fn store_string(slot: *mut u8, text: Option<&[u32]>) -> Result<(), String> {
    let text = text.map(string).transpose()?;
    // SAFETY: guaranteed by the caller.
    unsafe { vstring::Element::new(text.as_deref()).store(slot) };
    Ok(())
}

/// Read an element of a `StringDType` array.
///
/// # Safety
/// `slot` must be valid for reading an initialised element.
pub unsafe fn load_string(slot: *const u8) -> Option<Vec<u32>> {
    // SAFETY: guaranteed by the caller; the text is copied at once.
    unsafe { vstring::get(slot) }.map(|text| text.chars().map(u32::from).collect())
}

/// Read a number stored in native or swapped byte order.
pub fn read_number<T: Element>(bytes: &[u8], swapped: bool) -> T {
    let size = size_of::<T>();
    let mut buffer = [0u8; 16];
    buffer[..size].copy_from_slice(&bytes[..size]);
    if swapped {
        buffer[..size].reverse();
    }
    // SAFETY: the buffer is at least as large as any element type.
    unsafe { T::read(buffer.as_ptr()) }
}
