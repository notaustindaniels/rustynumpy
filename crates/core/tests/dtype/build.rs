//! Turns the specs of `gen_dtype.py` into dtypes the way NumPy goes through its arguments,
//! and compares the outcome with a record.

use std::sync::Arc;

use rustynumpy_core::dtype::{DType, StructBuilder, Title, TupleArg};
use rustynumpy_core::object::value::Value as Object;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{Error, ErrorKind, Result};
use rustynumpy_testkit::adapt;
use rustynumpy_testkit::raw::{Checker, Value as Json, json};

pub fn text(v: &Json) -> &str {
    v.as_str().unwrap_or_else(|| panic!("{v} is no string"))
}
pub fn list(v: &Json) -> &[Json] {
    v.as_array().unwrap_or_else(|| panic!("{v} is no list"))
}

/// Integers beyond 64 bits lose digits in JSON, but their exact value never matters.
fn int(v: &Json) -> PyInt {
    match (v.as_i64(), v.as_u64()) {
        (Some(n), _) => PyInt::from(n),
        (_, Some(n)) => PyInt::from(n),
        _ => {
            let digits = format!("{:.0}", v.as_f64().expect("a number"));
            PyInt::from(digits.parse::<num_bigint::BigInt>().unwrap())
        }
    }
}

fn title(v: &Json) -> Option<Title> {
    match v {
        Json::Null => None,
        Json::String(s) => Some(Title::Str(s.clone())),
        n => Some(Title::Object(Arc::new(Object::Int(int(n))))),
    }
}

fn tuple(base: DType, item: &Json) -> Result<DType> {
    match item {
        Json::Array(dims) if dims.iter().all(Json::is_number) => {
            let dims: Vec<PyInt> = dims.iter().map(int).collect();
            DType::from_tuple(base, TupleArg::Ints(&dims))
        }
        Json::Number(_) => DType::from_tuple(base, TupleArg::Int(&int(item))),
        spec => match build(spec, false) {
            Ok(d) => DType::from_tuple(base, TupleArg::DType(&d)),
            Err(_) => DType::from_tuple(base, TupleArg::Invalid),
        },
    }
}

/// The dtype of a spec; see `build` in `gen_dtype.py`.
pub fn build(spec: &Json, align: bool) -> Result<DType> {
    if let Some(s) = spec.as_str() {
        return DType::from_text(s, align);
    }
    let args = list(spec);
    match text(&args[0]) {
        "list" => {
            let mut b = StructBuilder::new(align);
            for f in list(&args[1]) {
                let title = title(&f[1]);
                StructBuilder::field_name(text(&f[0]), title.as_ref(), b.len())?;
                let mut dtype = build(&f[2], align)?;
                if !f[3].is_null() {
                    dtype = tuple(dtype, &f[3])?;
                }
                b.push(text(&f[0]), title, dtype)?;
            }
            b.finish()
        }
        "dict" => {
            let d = &args[1];
            let align = align || d.get("aligned") == Some(&Json::Bool(true));
            let mut b = StructBuilder::new(align);
            for (i, name) in list(&d["names"]).iter().enumerate() {
                let title = d.get("titles").and_then(|t| title(&t[i]));
                let dtype = build(&d["formats"][i], align)?;
                let offset = d.get("offsets").map(|o| int(&o[i]));
                b.push_at(text(name), title, dtype, offset.as_ref())?;
            }
            b.finish_with(d.get("itemsize").map(int).as_ref())
        }
        "fields" => {
            // Like `_makenames_list`, whose offsets are Python integers.
            let mut fields = Vec::new();
            for f in list(&args[1]) {
                if f[3] == f[0] {
                    continue;
                }
                let offset = f[2].as_i64().unwrap();
                if offset < 0 {
                    return Err(Error::value("invalid offset."));
                }
                fields.push((f, build(&f[1], align)?, offset));
            }
            fields.sort_by_key(|f| f.2);
            let mut b = StructBuilder::new(align);
            for (f, dtype, offset) in fields {
                b.push_at(text(&f[0]), title(&f[3]), dtype, Some(&PyInt::from(offset)))?;
            }
            b.finish()
        }
        "tuple" => tuple(build(&args[1], align)?, &args[2]),
        "of" => {
            let d = build(&args[1], align)?;
            let arg = &args[3];
            let names = || list(arg).iter().map(text).collect::<Vec<_>>();
            match text(&args[2]) {
                "select" => d.select_fields(&names()),
                "names" => d.with_names(&names()),
                "order" => d.newbyteorder(text(arg)),
                "canonical" => d.ensure_canonical(),
                "times" => d.repeat(arg.as_i64().unwrap() as isize),
                "record" => d.to_record(),
                "repack" => d.repack_fields(arg[0] == true, arg[1] == true),
                op => panic!("unknown operation {op}"),
            }
        }
        kind => panic!("unknown spec {kind}"),
    }
}

/// `[class, message]` of an error.
pub fn error_json(e: &Error) -> Json {
    json!([adapt::error_name(e), e.message()])
}

/// Everything a record can say about a dtype, under its key.
pub fn property(d: &DType, key: &str) -> Json {
    match key {
        "repr" => json!(format!("{d:?}")),
        "str" => json!(d.to_string()),
        "name" => json!(d.name()),
        "typestr" => json!(d.typestr()),
        "descr" => match d.descr() {
            Ok(fields) => {
                let fields: Vec<String> = fields.iter().map(|f| f.to_string()).collect();
                json!(format!("[{}]", fields.join(", ")))
            }
            Err(e) => json!({ "error": error_json(&e) }),
        },
        "order" => json!(d.byteorder_char().to_string()),
        "keys" => {
            // The string keys of `dtype.fields`.
            let mut keys: Vec<&str> = Vec::new();
            for f in d.fields().unwrap_or_default() {
                let title = f.title.as_ref().and_then(Title::as_str);
                keys.extend([Some(f.name.as_str()), title].into_iter().flatten());
            }
            keys.retain(|key| d.field(key).is_some());
            keys.sort_unstable();
            keys.dedup();
            json!(keys)
        }
        "size" => json!(d.itemsize()),
        "alignment" => json!(d.alignment()),
        "flags" => json!(d.flags()),
        "num" => json!(d.type_number()),
        "char" => json!(d.char().to_string()),
        "kind" => json!(d.kind().to_string()),
        "len" => json!(d.len()),
        "attrs" => json!([d.has_object(), d.isnative(), d.is_aligned_struct()]),
        "type" => json!(format!("{}.{}", d.scalar_module(), d.scalar_name())),
        "builtin" => json!(d.isbuiltin()),
        "offsets" => {
            json!(d.fields().map(|f| f.iter().map(|f| f.offset).collect::<Vec<_>>()))
        }
        "titles" => {
            let title = |t: &Title| match t {
                Title::Str(_) => title_repr(t),
                Title::Object(o) => match o.downcast_ref::<Object>() {
                    Some(Object::Int(n)) => n.to_string(),
                    other => panic!("unexpected title {other:?}"),
                },
            };
            let fields = d.fields().unwrap_or_default();
            json!(fields.iter().map(|f| f.title.as_ref().map(title)).collect::<Vec<_>>())
        }
        key => panic!("unknown property {key}"),
    }
}

/// The `repr` of a title as it shows up in a dtype's `repr`.
fn title_repr(t: &Title) -> String {
    let mut b = StructBuilder::new(false);
    b.push("a", Some(t.clone()), DType::BOOL)
        .or_else(|_| b.push("b", Some(t.clone()), DType::BOOL))
        .unwrap();
    let repr = format!("{:?}", b.finish().unwrap());
    let end = repr.rfind(", '").unwrap();
    repr["dtype([((".len()..repr[..end].rfind(", '").unwrap()].to_owned()
}

/// Compare the outcome of `build` with a record; `skip` lists keys that are no properties.
pub fn compare(c: &mut Checker, r: &Json, got: &Result<DType>, skip: &[&str]) {
    let what = || {
        let source = r.get("spec").unwrap_or(&r["format"]);
        format!("{source}{}", if r.get("align").is_some() { " aligned" } else { "" })
    };
    match (got, r.get("error")) {
        (Err(e), Some(expected)) => {
            // A Python error of the right class, but with another text, is a failure, too.
            let actual = error_json(e);
            c.check(actual == *expected, || format!("{}: {actual} instead of {expected}", what()));
        }
        (Err(e), None) => c.check(false, || format!("{}: {e:?} instead of {}", what(), r["repr"])),
        (Ok(d), Some(expected)) => {
            c.check(false, || format!("{}: {d:?} instead of {expected}", what()))
        }
        (Ok(d), None) => {
            for (key, expected) in r.as_object().unwrap() {
                if ["spec", "align", "format", "warnings"].contains(&key.as_str())
                    || skip.contains(&key.as_str())
                {
                    continue;
                }
                let actual = property(d, key);
                c.check(actual == *expected, || {
                    format!("{} = {d:?}: {key} is {actual}, not {expected}", what())
                });
            }
        }
    }
}

/// Run `f` and compare the warnings with those of the record.
pub fn with_warnings<T>(c: &mut Checker, r: &Json, f: impl FnOnce() -> T) -> T {
    adapt::install_warnings_handler();
    adapt::begin_warnings();
    let result = f();
    let got = adapt::end_warnings();
    let expected: Vec<(String, String)> = r
        .get("warnings")
        .and_then(Json::as_array)
        .map(|w| w.iter().map(|w| (text(&w[0]).to_owned(), text(&w[1]).to_owned())).collect())
        .unwrap_or_default();
    c.check(got == expected, || format!("{r}: warnings {got:?} instead of {expected:?}"));
    result
}

/// Assert that `result` is an error of this kind and text.
#[track_caller]
pub fn assert_error<T>(result: Result<T>, kind: ErrorKind, message: &str) {
    match result {
        Ok(_) => panic!("no error, expected {kind:?}: {message}"),
        Err(e) => assert_eq!((e.kind(), &*e.message()), (kind, message)),
    }
}
