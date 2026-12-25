//! The only module that depends on details of `rustynumpy_core` that are still
//! growing: element storage of object and string arrays, dtype construction, the
//! warnings handler and error names.

use std::cell::RefCell;
use std::sync::{Arc, Mutex};

use rustynumpy_core::dtype::{
    ByteOrder, DateTimeMeta, DateTimeUnit, ExtKind, Field, Metadata, NaKind, NaObject, Title,
    TypeNum, VStringParams,
};
use rustynumpy_core::element::Element;
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::object::value::Value as Object;
use rustynumpy_core::strings::vstring;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Error, ErrorKind, NdArray, Scalar};
use serde_json::Value as Json;

use crate::decode::Memory;
use crate::value::Value;

// --- errors and warnings ------------------------------------------------------

/// Name of the Python exception for `error`.
pub fn error_name(error: &Error) -> &'static str {
    error.kind().python_name()
}

/// The name under which `ErrorKind` knows a recorded exception class.
pub fn canonical_error_name(python: &str) -> &str {
    match python {
        "_ArrayMemoryError" => ErrorKind::Memory.python_name(),
        "FileNotFoundError" => ErrorKind::Os.python_name(),
        other => other,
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

/// The missing-value object of a decoded `StringDType`, in its recorded form.
#[derive(Debug)]
pub struct RecordedNa(pub Json);

/// `StringDType` compares missing-value objects by identity, so equal ones have to be
/// the same object.
fn na_object(json: &Json, value: &Value) -> Result<Arc<NaObject>, String> {
    static KNOWN: Mutex<Vec<(Json, Arc<NaObject>)>> = Mutex::new(Vec::new());
    let mut known = KNOWN.lock().unwrap_or_else(|e| e.into_inner());
    if let Some((_, na)) = known.iter().find(|(j, _)| j == json) {
        return Ok(na.clone());
    }
    let (kind, name) = match value {
        Value::Float(v) if v.is_nan() => (NaKind::Nan, "nan".to_owned()),
        Value::None => (NaKind::Other, "None".to_owned()),
        Value::Str(text) => {
            let text = string(text)?;
            (NaKind::Str(text.clone()), text)
        }
        other => return Err(format!("na_object of type {} is not supported", other.type_name())),
    };
    let object: Metadata = Arc::new(RecordedNa(json.clone()));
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
            title: f[1].as_str().map(|t| Title::Str(t.to_owned())),
            dtype: decode_dtype(&f[2])?,
            offset: size(&f[3])?,
        });
    }
    let aligned = json["aligned"].as_bool().ok_or_else(bad)?;
    // SAFETY: NumPy checked the layout when the dtype was made there.
    Ok(unsafe {
        DType::struct_unchecked(fields, size(&json["size"])?, size(&json["align"])?, aligned)
    })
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
/// character codes and `<f8`-style strings. Not a port of NumPy's parser.
pub fn dtype_from_text(text: &str) -> Option<DType> {
    let (order, rest) = match text.chars().next()? {
        c @ ('<' | '>' | '=' | '|') => (Some(c), &text[1..]),
        _ => (None, text),
    };
    let dtype = named_dtype(rest)?;
    Some(if order == Some('>') { dtype.with_byteorder(ByteOrder::Swapped) } else { dtype })
}

fn named_dtype(text: &str) -> Option<DType> {
    let num = match text {
        "int" | "intp" => TypeNum::Long,
        "uint" | "uintp" => TypeNum::ULong,
        "float" | "double" => TypeNum::Double,
        "complex" => TypeNum::CDouble,
        "single" => TypeNum::Float,
        "half" => TypeNum::Half,
        _ => {
            let mut chars = text.chars();
            let first = chars.next()?;
            let named = (0..=23).chain([2056]).filter_map(TypeNum::from_num);
            if let Some(num) = named.into_iter().find(|n| n.name() == text) {
                num
            } else if chars.as_str().is_empty() {
                TypeNum::from_char(first)?
            } else if let ('M' | 'm', Some(rest)) = (first, chars.as_str().strip_prefix('8')) {
                let unit = if rest.is_empty() { "[generic]" } else { rest };
                return dtype_from_code(&format!("{first}{unit}"));
            } else {
                let size: usize = chars.as_str().parse().ok()?;
                match first {
                    'S' | 'a' => return Some(DType::bytes(size)),
                    'U' => return Some(DType::str_(size)),
                    'V' => return Some(DType::void(size)),
                    _ => (0..=23)
                        .filter_map(TypeNum::from_num)
                        .find(|n| n.kind() == first && n.itemsize() == size)?,
                }
            }
        }
    };
    Some(DType::builtin(num))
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

/// Bytes of a zero-dimensional array holding `scalar`.
pub fn scalar_to_array(scalar: &Scalar) -> NdArray {
    let array = |dtype: DType, bytes: &[u8]| {
        let a = NdArray::zeros((), dtype).expect("a scalar fits in memory");
        assert_eq!(a.nbytes(), bytes.len(), "size of a scalar and of its dtype differ");
        // SAFETY: `a` was just allocated with exactly this many bytes.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), a.data_ptr(), bytes.len()) };
        a
    };
    let number = scalar.dtype();
    macro_rules! elem {
        ($($v:ident),*) => {
            match scalar {
                $(Scalar::$v(x) => NdArray::from_elem(*x),)*
                Scalar::Bytes(b) => array(number, b),
                Scalar::Str(s) => {
                    array(number, &s.iter().flat_map(|c| c.to_ne_bytes()).collect::<Vec<u8>>())
                }
                Scalar::DateTime(t, _) | Scalar::TimeDelta(t, _) => array(number, &t.to_ne_bytes()),
                Scalar::Void(a) => (**a).clone(),
                Scalar::Object(o) => {
                    let a = NdArray::zeros((), DType::OBJECT).expect("one element");
                    // SAFETY: the array has one initialised object element.
                    unsafe { o.clone().store(a.data_ptr()) };
                    a
                }
                other => panic!("cannot convert the scalar {other:?} to an array"),
            }
        };
    }
    elem!(Bool, I8, U8, I16, U16, I32, U32, I64, U64, F16, F32, F64, C64, C128)
}

/// Python numbers and strings as zero-dimensional arrays of their default dtype.
pub fn value_to_array(value: &Value) -> Option<NdArray> {
    Some(match value {
        Value::Bool(v) => NdArray::from_elem(*v),
        Value::Int(v) => match i64::try_from(v) {
            Ok(v) => NdArray::from_elem(v),
            Err(_) => NdArray::from_elem(u64::try_from(v).ok()?),
        },
        Value::Float(v) => NdArray::from_elem(*v),
        Value::Complex(v) => NdArray::from_elem(*v),
        Value::Str(s) => scalar_to_array(&Scalar::Str(s.clone())),
        Value::Bytes(b) => scalar_to_array(&Scalar::Bytes(b.clone())),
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
        Value::Str(v) => Object::Str(string(v)?),
        Value::Bytes(v) => Object::Bytes(v.clone()),
        Value::Tuple(v) => Object::Tuple(all(v)?),
        Value::List(v) => Object::List(all(v)?),
        other => {
            return Err(format!(
                "object arrays: elements of type {} are not supported yet",
                other.type_name()
            ));
        }
    })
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

/// `repr` written independently of the one in core, which is under test.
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
        Object::Str(v) => quoted(v.chars(), v.contains('\''), v.contains('"')),
        Object::Bytes(v) => {
            let has = |c: u8| v.contains(&c);
            format!("b{}", quoted(v.iter().map(|&b| b as char), has(b'\''), has(b'"')))
        }
        Object::Tuple(v) if v.len() == 1 => format!("({},)", join(v)?),
        Object::Tuple(v) => format!("({})", join(v)?),
        Object::List(v) => format!("[{}]", join(v)?),
        other => return Err(format!("no repr of {other:?} in the test kit yet")),
    })
}

/// Printable non-ASCII text is left as it is; other characters above `~` of bytes
/// and Latin-1 are escaped.
fn quoted(text: impl Iterator<Item = char>, single: bool, double: bool) -> String {
    let quote = if single && !double { '"' } else { '\'' };
    let mut out = quote.to_string();
    for c in text {
        match c {
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\\' => out.push_str("\\\\"),
            c if c == quote => out.extend(['\\', c]),
            c if c < ' ' || ('\x7f'..'\u{a1}').contains(&c) => {
                out.push_str(&format!("\\x{:02x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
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
    let scientific = format!("{v:e}");
    let (digits, exponent) = scientific.split_once('e').expect("LowerExp writes an exponent");
    let exponent: i32 = exponent.parse().expect("LowerExp writes an exponent");
    if (-4..16).contains(&exponent) || v == 0.0 {
        format!("{v:?}")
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
