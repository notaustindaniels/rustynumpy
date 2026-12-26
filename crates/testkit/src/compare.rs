//! Compares what a replayed call did with what real NumPy did.

use rustynumpy_core::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum};
use serde_json::Value as Json;

use crate::adapt::{self, dtype_text, same_dtype};
use crate::case::Case;
use crate::decode::{ArrayRecord, Memory, Snapshot, decode_elements, decode_text, default_strides};
use crate::elements::{Elements, Tol, close, code_points_text, offsets};
use crate::raw::Ulp;
use crate::value::Value;

type Check = Result<(), String>;

/// A recorded result.
struct Expected {
    /// Python's `repr`, recorded where the result may be an element of an object array.
    repr: Option<String>,
    body: Option<Body>,
}

enum Body {
    Array(ArrayResult),
    Sequence {
        items: Vec<Expected>,
        /// Type and field names of a namedtuple.
        names: Option<(String, Vec<String>)>,
    },
    Dict(Vec<(Value, Expected)>),
    Plain(Value),
}

struct ArrayResult {
    elements: Elements,
    strides: Vec<isize>,
    writeable: bool,
    scalar: bool,
    /// Memory block of the arguments and offset in it, if the result is a view of one.
    inside: Option<(usize, isize)>,
}

fn decode(json: &Json) -> Result<Expected, String> {
    let bad = || format!("invalid golden result {json}");
    let decode_all = |items: &Json| -> Result<Vec<Expected>, String> {
        items.as_array().ok_or_else(bad)?.iter().map(decode).collect()
    };
    if let Some(repr) = json.get("r") {
        let body = json.get("o").map(decode).transpose()?.and_then(|e| e.body);
        return Ok(Expected { repr: Some(adapt::unescaped(&decode_text(repr)?)), body });
    }
    let body = if let Some(a) = json.get("a") {
        let elements = decode_elements(a)?;
        let ints = |v: &Json| -> Result<Vec<isize>, String> {
            let items = v.as_array().ok_or_else(bad)?;
            items.iter().map(|v| v.as_i64().map(|v| v as isize).ok_or_else(bad)).collect()
        };
        Body::Array(ArrayResult {
            strides: match a.get("st") {
                Some(st) => ints(st)?,
                None => default_strides(&elements.shape, elements.dtype.itemsize()),
            },
            elements,
            writeable: a.get("ro").is_none(),
            scalar: a.get("scalar").is_some(),
            inside: match a.get("in") {
                Some(place) => {
                    let place = ints(place)?;
                    Some((place[0] as usize, place[1]))
                }
                None => None,
            },
        })
    } else if json.is_array() {
        Body::Sequence { items: decode_all(json)?, names: None }
    } else if let Some(items) = json.get("t") {
        let names = match json.get("name").and_then(Json::as_str) {
            None => None,
            Some(name) => {
                let fields = json["fields"].as_array().ok_or_else(bad)?;
                let fields = fields.iter().map(|f| f.as_str().unwrap_or("?").to_owned()).collect();
                Some((name.to_owned(), fields))
            }
        };
        Body::Sequence { items: decode_all(items)?, names }
    } else if let Some(items) = json.get("m") {
        let items = items.as_array().ok_or_else(bad)?;
        let pair = |kv: &Json| Ok((Memory::new(&[]).value(&kv[0])?, decode(&kv[1])?));
        Body::Dict(items.iter().map(pair).collect::<Result<_, String>>()?)
    } else {
        Body::Plain(Memory::new(&[]).value(json)?)
    };
    Ok(Expected { repr: None, body: Some(body) })
}

/// How strictly to compare.
#[derive(Clone, Copy)]
pub struct Rules {
    pub tol: Tol,
    pub layout: bool,
}

/// Compare the recorded result `expected` with `actual`.
pub fn check_result(case: &Case, expected: &Json, actual: &Value, rules: Rules) -> Check {
    check(case, &decode(expected)?, actual, rules)
}

/// The arrays of numbers in a recorded result.
pub(crate) fn expected_arrays(json: &Json) -> Vec<NdArray> {
    fn walk(e: Expected, out: &mut Vec<NdArray>) {
        match e.body {
            Some(Body::Array(a))
                if !a.elements.dtype.is_refcounted()
                    && a.elements.bytes.len() == a.elements.nbytes() =>
            {
                out.push(a.elements.to_array());
            }
            Some(Body::Sequence { items, .. }) => items.into_iter().for_each(|e| walk(e, out)),
            _ => {}
        }
    }
    let mut out = Vec::new();
    walk(decode(json).expect("a readable golden result"), &mut out);
    out
}

/// Text of a recorded result.
pub fn show_expected(json: &Json, limit: usize) -> String {
    fn text(e: &Expected, limit: usize) -> String {
        let list = |items: Vec<String>| items.join(", ");
        match &e.body {
            Some(Body::Array(a)) => {
                let kind = if a.scalar { "NumPy scalar " } else { "" };
                let mut out = format!("{kind}{}", show_elements(&a.elements, limit));
                if a.strides != default_strides(&a.elements.shape, a.elements.dtype.itemsize()) {
                    out += &format!(" strides {:?}", a.strides);
                }
                if let Some((block, offset)) = a.inside {
                    out += &format!(" at byte {offset} of argument memory {block}");
                }
                out
            }
            Some(Body::Sequence { items, names }) => {
                let name = names.as_ref().map_or("", |(name, _)| name);
                format!("{name}({})", list(items.iter().map(|i| text(i, limit)).collect()))
            }
            Some(Body::Dict(items)) => {
                let item =
                    |(k, v): &(Value, Expected)| format!("{}: {}", show(k, limit), text(v, limit));
                format!("{{{}}}", list(items.iter().map(item).collect()))
            }
            Some(Body::Plain(v)) => show(v, limit),
            None => e.repr.clone().unwrap_or_default(),
        }
    }
    decode(json).map_or_else(|e| e, |e| text(&e, limit))
}

fn check(case: &Case, expected: &Expected, actual: &Value, rules: Rules) -> Check {
    // A 0-d object array stands for the object in it.
    if let Value::Array(a) | Value::NpScalar(a) = actual
        && a.ndim() == 0
        && a.dtype().num() == TypeNum::Object
        && !matches!(expected.body, Some(Body::Array(_)))
    {
        let wanted = expected.repr.clone().or_else(|| match &expected.body {
            Some(Body::Plain(v)) => simple_repr(v),
            _ => None,
        });
        let wanted = wanted.ok_or("expected no object, but got an element of an object array")?;
        let got = Elements::of(a)?.objects.remove(0);
        return if wanted == got { Ok(()) } else { Err(format!("expected {wanted}, got {got}")) };
    }
    // Elements of a `StringDType` array are Python strings.
    if let Value::Array(a) | Value::NpScalar(a) = actual
        && a.ndim() == 0
        && a.dtype().num() == TypeNum::VString
        && let Some(Body::Plain(e)) = &expected.body
    {
        let got = match Elements::of(a)?.strings.remove(0) {
            Some(text) => Value::Str(text),
            None => adapt::missing_value(a.dtype()).unwrap_or(Value::None),
        };
        return plain_check(e, &got, Tol::Exact);
    }
    let Some(body) = &expected.body else {
        let repr = expected.repr.as_deref().unwrap_or("?");
        return Err(format!("expected the object {repr}, got {}", show(actual, 6)));
    };
    match body {
        Body::Array(e) => match actual {
            Value::Array(a) | Value::NpScalar(a) => check_array(case, e, a, rules),
            _ => match adapt::value_to_array(actual).filter(|_| e.scalar) {
                Some(a) => check_array(case, e, &a, rules),
                None => Err(mismatch(&show_elements(&e.elements, 6), actual)),
            },
        },
        Body::Sequence { items, names } => {
            let (actual_items, actual_names): (Vec<&Value>, _) = match actual {
                Value::Tuple(v) | Value::List(v) => (v.iter().collect(), None),
                Value::Named { name, fields } => {
                    let names = fields.iter().map(|(n, _)| n.clone()).collect::<Vec<_>>();
                    (fields.iter().map(|(_, v)| v).collect(), Some((name.clone(), names)))
                }
                _ => return Err(mismatch(&format!("a sequence of {}", items.len()), actual)),
            };
            if actual_names.is_some() && actual_names != *names {
                return Err(format!("expected names {names:?}, got {actual_names:?}"));
            }
            if items.len() != actual_items.len() {
                return Err(format!(
                    "expected a sequence of {}, got one of {}",
                    items.len(),
                    actual_items.len()
                ));
            }
            for (i, (e, a)) in items.iter().zip(actual_items).enumerate() {
                check(case, e, a, rules).map_err(|m| format!("result {i}: {m}"))?;
            }
            Ok(())
        }
        Body::Dict(items) => {
            let Value::Dict(actual_items) = actual else {
                return Err(mismatch("a dict", actual));
            };
            for (key, e) in items {
                let found =
                    actual_items.iter().find(|(k, _)| plain_check(key, k, Tol::Exact).is_ok());
                let (_, a) = found.ok_or_else(|| format!("missing key {}", show(key, 6)))?;
                check(case, e, a, rules).map_err(|m| format!("value of {}: {m}", show(key, 6)))?;
            }
            if items.len() != actual_items.len() {
                return Err(format!(
                    "expected {} dict entries, got {}",
                    items.len(),
                    actual_items.len()
                ));
            }
            Ok(())
        }
        Body::Plain(e) => match actual {
            // A Python number matches the 0-d array of its default dtype.
            Value::Array(a) | Value::NpScalar(a) => match adapt::value_to_array(e) {
                Some(e) if a.ndim() == 0 => {
                    let elements = Elements::of(&e)?;
                    let e = ArrayResult {
                        strides: Vec::new(),
                        elements,
                        writeable: true,
                        scalar: true,
                        inside: None,
                    };
                    check_array(case, &e, a, rules)
                }
                _ => Err(mismatch(&show(e, 6), actual)),
            },
            _ => plain_check(e, actual, rules.tol),
        },
    }
}

fn mismatch(expected: &str, actual: &Value) -> String {
    format!("expected {expected}, got {}", show(actual, 6))
}

/// `repr` of the values whose `repr` needs no float formatting.
fn simple_repr(v: &Value) -> Option<String> {
    Some(match v {
        Value::None => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Int(v) => v.to_string(),
        _ => return None,
    })
}

fn check_array(case: &Case, e: &ArrayResult, actual: &NdArray, rules: Rules) -> Check {
    let mut a = Elements::of(actual)?;
    let want = &e.elements;
    if e.scalar {
        // NumPy scalars have no byte order, and strings only the size they need.
        if a.dtype.num() != TypeNum::Void {
            a = a.to_native();
        }
        if a.shape.is_empty()
            && a.dtype.num() == want.dtype.num()
            && matches!(want.dtype.num(), TypeNum::String | TypeNum::Unicode)
        {
            let strip = |mut b: Vec<u8>| {
                b.truncate(b.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1));
                b
            };
            if strip(a.bytes.clone()) == strip(want.bytes.clone()) {
                return Ok(());
            }
            return Err(format!("expected {}, got {}", want.text(1), a.text(1)));
        }
    }
    if !same_dtype(&want.dtype, &a.dtype) {
        return Err(format!(
            "expected dtype {}, got {}{}",
            dtype_text(&want.dtype),
            dtype_text(&a.dtype),
            dtype_note(&want.dtype, &a.dtype),
        ));
    }
    if want.shape != a.shape {
        return Err(format!("expected shape {:?}, got {:?}", want.shape, a.shape));
    }
    want.compare(&a, rules.tol)?;
    if rules.layout && !e.scalar {
        check_layout(case, e, actual)?;
    }
    Ok(())
}

/// Explains differences that `dtype_text` does not show.
fn dtype_note(expected: &DType, actual: &DType) -> String {
    if dtype_text(expected) != dtype_text(actual) {
        return String::new();
    }
    if expected.alignment() != actual.alignment() {
        return format!(" (alignment {}, got {})", expected.alignment(), actual.alignment());
    }
    " (they differ in metadata or in a nested alignment)".to_owned()
}

fn check_layout(case: &Case, e: &ArrayResult, a: &NdArray) -> Check {
    let inside = case.memory.find(a);
    let place = |p: Option<(usize, isize)>| match p {
        Some((block, offset)) => format!("a view at byte {offset} of argument memory {block}"),
        None => "an array with memory of its own".to_owned(),
    };
    // Without bytes there is no telling where an array lives.
    if a.nbytes() > 0 && e.inside != inside {
        return Err(format!("layout: expected {}, got {}", place(e.inside), place(inside)));
    }
    if e.strides != a.strides() {
        return Err(format!("layout: expected strides {:?}, got {:?}", e.strides, a.strides()));
    }
    if e.writeable != a.is_writeable() {
        return Err(format!(
            "layout: expected writeable={}, got {}",
            e.writeable,
            a.is_writeable()
        ));
    }
    Ok(())
}

fn plain_check(e: &Value, a: &Value, tol: Tol) -> Check {
    let float = |x: f64, y: f64, scale: f64| close(tol, x, y, x.ulps(y), scale);
    let same = match (e, a) {
        (Value::None, Value::None)
        | (Value::Ellipsis, Value::Ellipsis)
        | (Value::NoValue, Value::NoValue) => true,
        (Value::Bool(x), Value::Bool(y)) => x == y,
        (Value::Int(x), Value::Int(y)) => x == y,
        (Value::Float(x), Value::Float(y)) => float(*x, *y, x.abs()),
        (Value::Complex(x), Value::Complex(y)) => {
            // As for arrays, the largest finite part counts.
            let size = |v: f64| if v.is_finite() { v.abs() } else { 0.0 };
            let scale = size(x.re).max(size(x.im));
            float(x.re, y.re, scale) && float(x.im, y.im, scale)
        }
        (Value::Str(x), Value::Str(y)) => x == y,
        (Value::Bytes(x), Value::Bytes(y)) => x == y,
        (Value::DType(x), Value::DType(y)) => same_dtype(x, y),
        (Value::Type { name: x, .. }, Value::Type { name: y, .. }) => x == y,
        (Value::UFunc(x), Value::UFunc(y)) => x == y,
        (Value::Date(x), Value::Date(y)) | (Value::TimeDelta(x), Value::TimeDelta(y)) => x == y,
        (Value::DateTime(x), Value::DateTime(y)) => x == y,
        (Value::Slice(x), Value::Slice(y)) => {
            x.iter().zip(y.iter()).all(|(x, y)| plain_check(x, y, tol).is_ok())
        }
        (Value::Tuple(x), Value::Tuple(y)) | (Value::List(x), Value::List(y)) => {
            x.len() == y.len() && x.iter().zip(y).all(|(x, y)| plain_check(x, y, tol).is_ok())
        }
        _ => false,
    };
    if same { Ok(()) } else { Err(mismatch(&show(e, 6), a)) }
}

fn show_elements(e: &Elements, limit: usize) -> String {
    if e.shape.is_empty() {
        let text = e.text(limit);
        return format!("{}({})", dtype_text(&e.dtype), &text[1..text.len() - 1]);
    }
    format!("{}{:?}{}", dtype_text(&e.dtype), e.shape, e.text(limit))
}

/// Text of a value for messages, with at most `limit` elements of each array.
pub fn show(v: &Value, limit: usize) -> String {
    let list =
        |items: &[Value]| items.iter().map(|v| show(v, limit)).collect::<Vec<_>>().join(", ");
    match v {
        Value::Array(a) | Value::NpScalar(a) => {
            let mut out = match Elements::head(a, limit) {
                Ok(e) => show_elements(&e, limit),
                Err(e) => format!("{}{:?}<{e}>", dtype_text(a.dtype()), a.shape()),
            };
            if a.strides() != default_strides(a.shape(), a.itemsize()) {
                out += &format!(" strides {:?}", a.strides());
            }
            if !a.is_aligned() {
                out += " unaligned";
            }
            if !a.is_writeable() {
                out += " read-only";
            }
            out
        }
        Value::None => "None".to_owned(),
        Value::Bool(true) => "True".to_owned(),
        Value::Bool(false) => "False".to_owned(),
        Value::Int(v) => v.to_string(),
        Value::Float(v) => format!("{v:?}"),
        Value::Complex(v) => format!("({:?}{:+?}j)", v.re, v.im),
        Value::Str(s) => code_points_text(s),
        Value::Bytes(b) => format!("b\"{}\"", b.escape_ascii()),
        Value::Tuple(items) => format!("({})", list(items)),
        Value::List(items) => format!("[{}]", list(items)),
        Value::Named { name, fields } => {
            let fields: Vec<String> =
                fields.iter().map(|(k, v)| format!("{k}={}", show(v, limit))).collect();
            format!("{name}({})", fields.join(", "))
        }
        Value::Dict(items) => {
            let items: Vec<String> = items
                .iter()
                .map(|(k, v)| format!("{}: {}", show(k, limit), show(v, limit)))
                .collect();
            format!("{{{}}}", items.join(", "))
        }
        Value::Slice(s) => format!("slice({})", list(&s[..])),
        Value::Ellipsis => "Ellipsis".to_owned(),
        Value::NoValue => "np._NoValue".to_owned(),
        Value::DType(d) => format!("dtype {}", dtype_text(d)),
        Value::Type { name, .. } => format!("type {name}"),
        Value::UFunc(name) => format!("ufunc {name}"),
        Value::Date(v) => format!("date{v:?}"),
        Value::DateTime(v) => format!("datetime{v:?}"),
        Value::TimeDelta(v) => format!("timedelta{v:?}"),
    }
}

/// Array arguments with their names, including arrays in tuples and lists.
fn array_arguments(case: &Case) -> Vec<(String, ArrayRecord)> {
    fn walk(path: &str, json: &Json, out: &mut Vec<(String, ArrayRecord)>) {
        if let Some(a) = json.get("a") {
            if let Ok(Some(record)) = ArrayRecord::decode(a) {
                out.push((path.to_owned(), record));
            }
        } else if let Some(items) = json.as_array().or_else(|| json.get("t")?.as_array()) {
            for (i, item) in items.iter().enumerate() {
                walk(&format!("{path}[{i}]"), item, out);
            }
        } else if let Some(items) = json.get("m").and_then(Json::as_array) {
            for kv in items {
                walk(&format!("{path}[{}]", kv[0]), &kv[1], out);
            }
        }
    }
    let mut out = Vec::new();
    for (i, json) in case.args_json().iter().enumerate() {
        walk(&i.to_string(), json, &mut out);
    }
    for (name, json) in case.kwargs_json() {
        walk(name, json, &mut out);
    }
    out
}

/// Compare the memory of all array arguments with what it was after the recorded call.
/// Everything NumPy left alone, gaps between elements included, has to be untouched.
pub fn check_arguments(case: &Case, tol: Tol) -> Check {
    let after = case.record.get("after");
    for i in 0..case.memory.len() {
        let recorded = after.and_then(|a| a.get(i.to_string()));
        let Some(block) = case.memory.used(i) else {
            if recorded.is_some() {
                return Err("an argument that the call modifies was not used".to_owned());
            }
            continue;
        };
        let now = block.snapshot()?;
        let (expected, tol) = match recorded {
            Some(json) => (block.decode_after(json)?, tol),
            None => (block.initial.clone(), Tol::Exact),
        };
        if now == expected {
            continue;
        }
        // Compare element by element for the sake of NaNs and tolerances, then the rest.
        let mut rest = (now.clone(), expected.clone());
        for (path, a) in array_arguments(case).iter().filter(|(_, a)| a.block == i) {
            if a.shape.contains(&0) {
                continue;
            }
            let places: Vec<isize> =
                offsets(&a.shape, &a.strides).iter().map(|o| o + a.offset).collect();
            let want = block.view(&expected, &a.dtype, &a.shape, &places);
            let got = block.view(&now, &a.dtype, &a.shape, &places);
            want.compare(&got, tol).map_err(|m| {
                let changed = if recorded.is_none() { "modified " } else { "" };
                format!("{changed}argument {path} after the call: {m}")
            })?;
            for s in [&mut rest.0, &mut rest.1] {
                forget(s, &places, a.dtype.itemsize());
            }
        }
        if let Some(at) = rest.0.bytes.iter().zip(&rest.1.bytes).position(|(a, b)| a != b) {
            return Err(format!(
                "memory block {i} of the arguments changed at byte {at}, outside of the elements"
            ));
        }
        if rest.0.objects != rest.1.objects || rest.0.strings != rest.1.strings {
            return Err(format!("objects of memory block {i} of the arguments differ"));
        }
    }
    Ok(())
}

fn forget(s: &mut Snapshot, places: &[isize], itemsize: usize) {
    if s.bytes.is_empty() {
        return;
    }
    for &p in places {
        s.bytes[p as usize..p as usize + itemsize].fill(0);
    }
}
