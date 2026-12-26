//! Record arrays.

use std::io::Cursor;

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::printing::{Legacy, PrintOpts, printoptions};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{NdArray, Order, Result, Scalar};
use rustynumpy_lib::rec::{self, *};
use rustynumpy_testkit::{Arg, Case, Value, adapt, golden, unknown};

fn nested(v: &Value) -> Nested {
    match v {
        Value::Array(a) => a.clone().into_nested(),
        Value::NpScalar(a) => Nested::Scalars(a.clone()),
        Value::Int(v) => PyInt::from(v.clone()).into_nested(),
        Value::Str(s) => Nested::Values(NdArray::from_scalar(&Scalar::Str(s.clone()))),
        Value::Bytes(s) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(s.clone()))),
        Value::List(v) => Nested::List(v.iter().map(nested).collect()),
        Value::Tuple(v) => Nested::Tuple(v.iter().map(nested).collect()),
        Value::None => Nested::Values(NdArray::from_scalar(&Scalar::Object(ObjectRef::NONE))),
        v => match adapt::value_to_array(v) {
            Some(a) => Nested::Values(a),
            None => panic!("a {} as an argument", v.type_name()),
        },
    }
}

/// The array without the record type, but with the alignment that goes with it.
fn plain(a: &NdArray) -> Value {
    let dtype = match a.dtype().names() {
        Some(_) => a.dtype().to_record().unwrap().with_scalar_type(None),
        None => a.dtype().with_scalar_type(None),
    };
    a.clone().with_dtype(dtype).into()
}

fn describe(x: RecValue) -> Result<Vec<(&'static str, Value)>> {
    let data = plain(x.as_array());
    let record = Value::Bool(x.as_array().dtype().is_record());
    Ok(match x {
        RecValue::Array(_) => {
            vec![("kind", Value::str("array")), ("record", record), ("data", data)]
        }
        RecValue::Records(r) => vec![
            ("kind", Value::str("recarray")),
            ("record", record),
            ("data", data),
            ("str", Value::str(&r.to_str()?)),
            ("repr", Value::str(&r.to_repr()?)),
        ],
        RecValue::Record(r) => vec![
            ("kind", Value::str("record")),
            ("data", data),
            ("str", Value::str(&r.to_str()?)),
            ("repr", Value::str(&r.to_repr()?)),
        ],
    })
}

fn records(r: RecArray) -> Result<Value> {
    describe(RecValue::Records(r)).map(Value::dict)
}

fn field_key(arg: Arg) -> FieldKey {
    match arg.value() {
        Value::Str(_) => arg.str().into(),
        _ => arg.isize().into(),
    }
}

fn steps(case: &Case) -> Result<Value> {
    let mut x = RecValue::Records(RecArray::from_ndarray(case.arg(0).array()));
    for step in case.arg(1).items() {
        let mut args = step.items().into_iter();
        let op = args.next().unwrap().str();
        let mut arg = || args.next().unwrap();
        x = match (x, op.as_str()) {
            (RecValue::Records(r), op) => match op {
                "attr" => r.attr(&arg().str())?,
                "field" => r.field(field_key(arg()))?,
                "get" => r.index(&arg().index())?,
                "view" => RecValue::Records(r.view_dtype(arg().dtype())?),
                "copy" => RecValue::Records(r.copy()?),
                "reshape" => RecValue::Records(r.reshape(arg().isizes())?),
                op => {
                    match op {
                        "set_attr" => r.set_attr(&arg().str(), nested(&arg().value()))?,
                        "set_field" => r.set_field(field_key(arg()), nested(&arg().value()))?,
                        "set" => {
                            let index = arg().index();
                            r.set_index(&index, nested(&arg().value()))?
                        }
                        op => return unknown(op),
                    }
                    RecValue::Records(r)
                }
            },
            (RecValue::Record(r), op) => match op {
                "attr" => r.attr(&arg().str())?,
                "get" => match arg().index().as_slice() {
                    [index] => r.get(index.clone())?,
                    [] => RecValue::Record(r),
                    _ => panic!("records have no other index"),
                },
                "pprint" => return Ok(Value::str(&r.pprint()?)),
                op => {
                    match op {
                        "set_attr" => r.set_attr(&arg().str(), nested(&arg().value()))?,
                        "set" => {
                            let index = arg().index().remove(0);
                            r.set(index, nested(&arg().value()))?
                        }
                        op => return unknown(op),
                    }
                    RecValue::Record(r)
                }
            },
            (RecValue::Array(a), "get") => RecValue::Array(a.index(&arg().index())?),
            (_, op) => return unknown(op),
        };
    }
    describe(x).map(Value::dict)
}

fn shape(arg: Arg) -> RecShape {
    match arg.value() {
        Value::Int(_) => arg.isize().into(),
        _ => arg.isizes().into(),
    }
}

fn names(arg: Arg) -> FieldNames {
    match arg.value() {
        Value::Str(_) => arg.str().into(),
        _ => strings(arg).into(),
    }
}

fn strings(arg: Arg) -> Vec<String> {
    arg.items().into_iter().map(Arg::str).collect()
}

fn formats(arg: Arg) -> Formats {
    let format = |arg: Arg| match arg.value() {
        Value::DType(dtype) => Format::DType(dtype),
        _ => Format::Text(arg.str()),
    };
    match arg.value() {
        Value::Str(_) => arg.str().into(),
        Value::DType(dtype) => dtype.into(),
        _ => Formats::List(arg.items().into_iter().map(format).collect()),
    }
}

macro_rules! opts {
    ($case:ident, $name:ident { $($field:ident: $value:expr),* $(,)? }) => {
        $name {
            dtype: $case.opt_kwarg("dtype").map(Arg::dtype),
            formats: $case.opt_kwarg("formats").and_then(|v| v.opt(formats)),
            names: $case.opt_kwarg("names").map(names),
            titles: $case.opt_kwarg("titles").map(strings),
            aligned: $case.kwarg_or("aligned", false, Arg::bool),
            byteorder: $case.opt_kwarg("byteorder").map(Arg::str),
            $($field: $value,)*
            ..Default::default()
        }
    };
}

fn run(case: &Case) -> Result<Value> {
    let given_shape = || case.opt_kwarg("shape").and_then(|v| v.opt(shape));
    let strides = || case.opt_kwarg("strides").map(Arg::isizes);
    records(match case.op() {
        "format_parser" => {
            let opts = FormatParserOpts {
                names: case.opt_kwarg("names").map(names),
                titles: case.opt_kwarg("titles").map(strings),
                aligned: case.kwarg_or("aligned", false, Arg::bool),
                byteorder: case.opt_kwarg("byteorder").map(Arg::str),
                ..Default::default()
            };
            if case.arg(0).is_none() {
                // Only the constructors of arrays can leave the formats away.
                let opts = RecArrayOpts {
                    names: opts.names,
                    titles: opts.titles,
                    aligned: opts.aligned,
                    byteorder: opts.byteorder,
                    ..Default::default()
                };
                return RecArray::new_with(1, &opts).map(|r| r.dtype().clone().into());
            }
            return format_parser(formats(case.arg(0)), &opts).map(Value::from);
        }
        "find_duplicate" => {
            let items = case.arg(0).items();
            let texts: Vec<_> =
                items.iter().map(|v| format!("{:?}", v.value().type_name())).collect();
            if texts.iter().any(|t| t.contains("str")) {
                let items: Vec<String> = items.into_iter().map(Arg::str).collect();
                let found: Vec<String> = find_duplicate(&items);
                return Ok(Value::List(found.iter().map(|s| Value::str(s)).collect()));
            }
            let items: Vec<i64> = items.into_iter().map(Arg::i64).collect();
            return Ok(find_duplicate(&items).into());
        }
        "recarray" => {
            let opts = opts!(
                case,
                RecArrayOpts {
                    buf: case.opt_kwarg("buf").map(|v| v.bytes().into()),
                    offset: case.kwarg_or("offset", 0, Arg::isize),
                    strides: strides(),
                    order: case.kwarg_or("order", Order::C, Arg::order),
                }
            );
            let r = RecArray::new_with(shape(case.arg(0)), &opts)?;
            let strides = r.strides().iter().map(|&s| s as i64).collect::<Vec<_>>();
            let mut out = describe(RecValue::Records(r))?;
            out.push(("strides", strides.into()));
            return Ok(Value::dict(out));
        }
        "steps" => return steps(case),
        "legacy" => {
            let opts = PrintOpts {
                legacy: Some(match case.arg(1).value() {
                    Value::Bool(_) => Legacy::Off,
                    _ => case.arg(1).str().parse()?,
                }),
                ..Default::default()
            };
            let r = RecArray::from_ndarray(case.arg(0).array());
            let texts = || -> Result<Vec<String>> {
                let mut out = vec![r.to_repr()?, r.to_str()?];
                if r.ndim() == 1 && !r.dtype().is_empty() {
                    let record = r.i(1)?.into_record().unwrap();
                    out.extend([record.to_repr()?, record.to_str()?, record.pprint()?]);
                }
                Ok(out)
            };
            let out = printoptions(&opts, |_| texts())??;
            return Ok(Value::List(out.iter().map(|s| Value::str(s)).collect()));
        }
        "fromarrays" => {
            let arrays: Vec<Nested> =
                case.arg(0).items().iter().map(|v| nested(&v.value())).collect();
            fromarrays_with(&arrays, &opts!(case, FromarraysOpts { shape: given_shape() }))?
        }
        "fromrecords" => {
            let opts = opts!(case, FromrecordsOpts { shape: given_shape() });
            fromrecords_with(nested(&case.arg(0).value()), &opts)?
        }
        "fromstring" => {
            let opts = opts!(
                case,
                FromstringOpts {
                    shape: given_shape(),
                    offset: case.kwarg_or("offset", 0, Arg::isize),
                }
            );
            fromstring(case.arg(0).bytes(), &opts)?
        }
        "fromfile" => {
            let opts = opts!(
                case,
                FromfileOpts { shape: given_shape(), offset: case.kwarg_or("offset", 0, Arg::i64) }
            );
            let mut file = Cursor::new(case.arg(0).bytes());
            file.set_position(case.arg_or(1, 0, Arg::u64));
            let r = fromfile_from(&mut file, &opts)?;
            let mut out = describe(RecValue::Records(r))?;
            out.push(("tell", Value::int(file.position())));
            return Ok(Value::dict(out));
        }
        op @ ("array" | "array_from" | "empty") => {
            let opts = opts!(
                case,
                RecOpts {
                    shape: given_shape(),
                    offset: case.kwarg_or("offset", 0, Arg::i64),
                    strides: strides(),
                    copy: case.kwarg_or("copy", true, Arg::bool),
                }
            );
            match op {
                "array_from" => array_from(&mut Cursor::new(case.arg(0).bytes()), &opts)?,
                "empty" => {
                    let shape = array_with(RecSource::Empty, &opts)?.shape().to_vec();
                    return Ok(Value::Tuple(shape.into_iter().map(Value::int).collect()));
                }
                _ => array_with(
                    match case.arg(0).value() {
                        Value::None => RecSource::Empty,
                        Value::Bytes(bytes) => RecSource::Bytes(bytes.into()),
                        Value::NpScalar(a) if a.dtype().kind() == 'S' => {
                            let Scalar::Bytes(bytes) = a.to_scalar()? else { unreachable!() };
                            RecSource::Bytes(bytes.into())
                        }
                        // Such a scalar has an array interface.
                        Value::NpScalar(a) if opts.dtype.is_some() || opts.formats.is_some() => {
                            a.into()
                        }
                        v => nested(&v).into(),
                    },
                    &opts,
                )?,
            }
        }
        op => return unknown(op),
    })
}

#[test]
fn records_and_arrays() {
    golden!("rec").run(run);
}

#[test]
fn random() {
    golden!("rec_random").run(run);
}

#[test]
fn objects() {
    golden!("rec_objects").run(run);
}

#[test]
#[ignore = "late: needs W-vstring"]
fn strings_of_any_length() {
    golden!("rec_strings").run(run);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("rec_times").run(run);
}

#[test]
fn files_by_name() {
    let dir = std::env::temp_dir().join(format!("rustynumpy-rec-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("records");
    std::fs::write(&path, [9, 1, 2, 3, 4]).unwrap();
    let opts = FromfileOpts { formats: Some("u1,u1".into()), offset: 1, ..Default::default() };
    let r = rec::fromfile(&path, &opts);
    let missing = rec::fromfile(dir.join("other"), &opts);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(r.unwrap().to_string(), "[(1, 2) (3, 4)]");
    let e = missing.unwrap_err();
    let path = dir.join("other");
    let text =
        format!("FileNotFoundError: [Errno 2] No such file or directory: '{}'", path.display());
    assert_eq!(format!("{e:?}"), text);
}
