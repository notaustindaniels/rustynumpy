//! Masked records.

mod records;

use rustynumpy_core::Result;
use rustynumpy_lib::rec::{FieldNames, RecShape};
use rustynumpy_ma::mrecords::{self, *};
use rustynumpy_ma::recfunctions::StructuredArray;
use rustynumpy_ma::{MaArg, Mask, MaskArg, MaskedValue};
use rustynumpy_testkit::{Arg, Case, Value, adapt, golden, unknown};

use records::{describe, describe_value, structured, value};

fn field_of(x: &MaskedRecords, op: &str, name: &str) -> Result<MaskedValue> {
    if op.starts_with("attr") { x.attr(name) } else { x.field(name) }
}

/// One operation on records. Those that change them return them.
fn step(x: MaskedRecords, op: &str, args: &[Arg]) -> Result<MaskedRecValue> {
    let mut x = x;
    let val = |i: usize| value(&args[i].value());
    let mask = || MaskArg::from(val(0));
    let array = |a: rustynumpy_core::NdArray| {
        let dtype = a.dtype().with_scalar_type(None);
        MaskedRecValue::Field(MaskedValue::Value(a.with_dtype(dtype)))
    };
    Ok(match op {
        "attr" => MaskedRecValue::Field(x.attr(&args[0].clone().str())?),
        "get" => x.index(&args[0].clone().index())?,
        "view" if !args.is_empty() => x.view_dtype(args[0].clone().dtype())?,
        "fieldmask" => array(x.fieldmask()?),
        "recordmask" => array(match x.recordmask()? {
            Mask::NoMask => rustynumpy_core::NdArray::from_elem(false),
            Mask::Array(m) => m,
        }),
        "filled" => match args {
            [] => array(x.filled_default()?),
            _ => array(x.filled(val(0))?),
        },
        op => {
            match op {
                "view" => x = x.view(),
                "copy" => x = x.copy()?,
                "set_attr" => x.set_attr(&args[0].clone().str(), val(1))?,
                "set" => x.set_index(&args[0].clone().index(), val(1))?,
                "attr_set" | "field_set" => {
                    let field = field_of(&x, op, &args[0].clone().str())?;
                    field.into_array()?.set_index(&args[1].clone().index(), val(2))?;
                }
                "attr_set_mask" | "field_set_mask" => {
                    let field = field_of(&x, op, &args[0].clone().str())?;
                    field.into_array()?.set_mask(MaskArg::from(val(1)))?;
                }
                "harden" => drop(x.harden_mask()),
                "soften" => drop(x.soften_mask()),
                "set_mask" | "set_fieldmask" => x.set_mask(mask())?,
                "set_fill_value" => x.set_fill_value(val(0))?,
                op => panic!("unknown step {op}"),
            }
            MaskedRecValue::Records(x)
        }
    })
}

fn steps(case: &Case) -> Result<Value> {
    let StructuredArray::MaskedRecords(mut x) = structured(&case.arg(0).value()) else {
        panic!("no records");
    };
    // Python steps change the same object as long as they do not make a new one.
    let mut current = x.clone();
    let mut is_first = true;
    let mut out = Vec::new();
    for todo in case.arg(1).items() {
        let todo = todo.items();
        let (op, args) = (todo[0].clone().str(), &todo[1..]);
        let special = match op.as_str() {
            "len" => Some(Value::int(current.len() as i64)),
            "records" => Some(describe(&current.records().into(), true)?),
            "hard" => Some(Value::int(i64::from(current.hard_mask()))),
            _ => None,
        };
        if let Some(value) = special {
            out.push(Value::Tuple(vec![value, describe(&(&x).into(), true)?]));
            break;
        }
        let result = step(current.clone(), &op, args);
        let changes = !matches!(
            op.as_str(),
            "attr" | "get" | "view" | "records" | "fieldmask" | "filled" | "copy" | "recordmask"
        );
        let mut stop = false;
        let described = match result {
            Ok(MaskedRecValue::Records(r)) => {
                if changes && is_first {
                    x = r.clone();
                }
                is_first &= changes;
                current = r;
                describe(&(&current).into(), true)?
            }
            Ok(value) => {
                stop = true;
                describe_value(&value)?
            }
            Err(e) => {
                let e = (Value::str("error"), Value::str(adapt::error_name(&e)), {
                    Value::str(&e.message())
                });
                Value::Tuple(vec![e.0, e.1, e.2])
            }
        };
        out.push(Value::Tuple(vec![described, describe(&(&x).into(), true)?]));
        if stop {
            break;
        }
    }
    Ok(Value::List(out))
}

fn shape(arg: Arg) -> RecShape {
    match arg.value() {
        Value::Int(_) => arg.isize().into(),
        _ => arg.isizes().into(),
    }
}

fn strings(arg: Arg) -> Vec<String> {
    arg.items().into_iter().map(Arg::str).collect()
}

fn mask(arg: Arg) -> MaskArg {
    value(&arg.value()).into()
}

macro_rules! opts {
    ($case:ident, $name:ident { $($field:ident: $value:expr),* $(,)? }) => {
        $name {
            dtype: $case.opt_kwarg("dtype").map(Arg::dtype),
            formats: $case.opt_kwarg("formats").map(|v| v.str().into()),
            names: $case.opt_kwarg("names").map(|v| FieldNames::from(v.str())),
            titles: $case.opt_kwarg("titles").map(strings),
            aligned: $case.kwarg_or("aligned", false, Arg::bool),
            byteorder: $case.opt_kwarg("byteorder").map(Arg::str),
            fill_value: $case.opt_kwarg("fill_value").map(|v| value(&v.value())),
            $($field: $value,)*
            ..Default::default()
        }
    };
}

fn records(r: MaskedRecords) -> Result<Value> {
    describe(&r.into(), true)
}

fn run(case: &Case) -> Result<Value> {
    let given_shape = || case.opt_kwarg("shape").map(shape);
    let given_mask = || case.opt_kwarg("mask").map_or(MaskArg::NoMask, mask);
    records(match case.op() {
        "steps" => return steps(case),
        "new" => {
            let opts = opts!(
                case,
                MaskedRecordsOpts {
                    buf: case.opt_kwarg("buf").map(|v| v.bytes().into()),
                    offset: case.kwarg_or("offset", 0, Arg::isize),
                    strides: case.opt_kwarg("strides").map(Arg::isizes),
                    mask: given_mask(),
                    hard_mask: case.kwarg_or("hard_mask", false, Arg::bool),
                    keep_mask: case.kwarg_or("keep_mask", true, Arg::bool),
                    copy: case.kwarg_or("copy", false, Arg::bool),
                }
            );
            let r = MaskedRecords::new_with(shape(case.arg(0)), &opts)?;
            let flags = (r.hard_mask(), r.shared_mask(), r.raw_fill_value().is_none());
            let Value::Dict(mut out) = records(r)? else { unreachable!() };
            out.push((Value::str("flags"), flags.into()));
            return Ok(Value::Dict(out));
        }
        "view" => {
            let r = match structured(&case.arg(0).value()) {
                StructuredArray::Masked(a) => MaskedRecords::from_masked_array(a)?,
                a => MaskedRecords::from_ndarray(a.into_data())?,
            };
            let unknown_fill = Value::Bool(r.raw_fill_value().is_none());
            return Ok(Value::Tuple(vec![records(r)?, unknown_fill]));
        }
        "fromarrays" => {
            let arrays: Vec<MaArg> =
                case.arg(0).items().iter().map(|v| value(&v.value())).collect();
            fromarrays_with(arrays, &opts!(case, FromarraysOpts { shape: given_shape() }))?
        }
        "fromrecords" => {
            let opts = opts!(case, FromrecordsOpts { shape: given_shape(), mask: given_mask() });
            fromrecords_with(value(&case.arg(0).value()), &opts)?
        }
        op @ ("addfield" | "addfield_data") => {
            let StructuredArray::MaskedRecords(x) = structured(&case.arg(0).value()) else {
                panic!("no records");
            };
            let name = case.opt_arg(2).and_then(|v| v.opt(Arg::str));
            let r = addfield(&x, value(&case.arg(1).value()), name.as_deref())?;
            if op == "addfield_data" {
                return describe(&r.records().into(), true);
            }
            r
        }
        "fromtextfile" => {
            let default = FromtextfileOpts::default();
            let opts = FromtextfileOpts {
                delimiter: case.opt_kwarg("delimiter").map(Arg::str),
                commentchar: case.kwarg_or("commentchar", default.commentchar, Arg::str),
                missingchar: case.kwarg_or("missingchar", default.missingchar, Arg::str),
                varnames: case.opt_kwarg("varnames").map(strings),
                vartypes: case
                    .opt_kwarg("vartypes")
                    .map(|v| v.items().into_iter().map(Arg::dtype).collect()),
                ..Default::default()
            };
            fromtextfile_from(&mut &case.arg(0).bytes()[..], &opts)?
        }
        "openfile" => {
            let path = std::env::temp_dir().join(format!(
                "rustynumpy-mrecords-{}-{}",
                std::process::id(),
                case.index()
            ));
            std::fs::write(&path, case.arg(0).bytes()).unwrap();
            let text = openfile(&path).map(|f| std::io::read_to_string(f).unwrap());
            std::fs::remove_file(&path).unwrap();
            return text.map(|text| Value::str(&text));
        }
        op => return unknown(op),
    })
}

#[test]
fn masked_records() {
    golden!("mrecords").run(run);
}

#[test]
fn random() {
    golden!("mrecords_random").run(run);
}

#[test]
#[ignore = "late: needs M-core-a2"]
fn objects() {
    golden!("mrecords_objects").run(run);
}

#[test]
#[ignore = "late: needs W-datetime"]
fn times() {
    golden!("mrecords_times").run(run);
}

#[test]
fn files_by_name() {
    let dir = std::env::temp_dir().join(format!("rustynumpy-mrecords-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("table");
    std::fs::write(&path, "a b\n1 x\n").unwrap();
    let r = mrecords::fromtextfile(&path);
    let missing = mrecords::fromtextfile(dir.join("other"));
    let directory = mrecords::fromtextfile(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    assert_eq!(r.unwrap().records().to_string(), "[(1, 'x')]");
    let text = format!("FileNotFoundError: No such file: '{}'", dir.join("other").display());
    assert_eq!(format!("{:?}", missing.unwrap_err()), text);
    let e = directory.unwrap_err();
    assert_eq!(e.message(), format!("[Errno 21] Is a directory: '{}'", dir.display()));
}
