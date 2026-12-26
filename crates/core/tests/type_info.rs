//! `np.finfo`, `np.iinfo`, the hierarchy of scalar types and related tables against NumPy.

use rustynumpy_core::dtype::info::*;
use rustynumpy_core::dtype::{DType, ScalarType, TypeNum};
use rustynumpy_core::element::c128;
use rustynumpy_core::operand::Operand;
use rustynumpy_core::{NdArray, Result};
use rustynumpy_testkit::{Arg, Case, Replay, Value, golden, golden_records, unknown};

/// A scalar type or dtype.
fn scalar_class(arg: Arg<'_>) -> ScalarClass {
    match arg.value() {
        Value::DType(d) => d.into(),
        Value::Type { char: Some(c), .. } => TypeNum::from_char(c).unwrap().into(),
        Value::Type { name, .. } => abstract_type(&name).into(),
        _ => arg.dtype().into(),
    }
}

fn abstract_type(name: &str) -> AbstractType {
    let short = name.trim_start_matches("np.");
    AbstractType::ALL.into_iter().find(|t| t.name() == short).unwrap()
}

fn kind(value: Value) -> Result<DTypeKind> {
    Ok(match value {
        Value::Str(text) => {
            text.into_iter().map(|c| char::from_u32(c).unwrap()).collect::<String>().parse()?
        }
        Value::DType(d) => d.into(),
        Value::Type { name, .. } => abstract_type(&name).into(),
        other => panic!("unexpected {}", other.type_name()),
    })
}

fn kinds(value: Value) -> Result<Vec<DTypeKind>> {
    match value {
        Value::Tuple(all) => all.into_iter().map(kind).collect(),
        one => Ok(vec![kind(one)?]),
    }
}

fn operand(arg: Arg<'_>) -> Operand {
    match arg.value() {
        Value::Array(a) | Value::NpScalar(a) => a.into(),
        Value::Bool(v) => v.into(),
        Value::Float(v) => v.into(),
        Value::Complex(v) => v.into(),
        _ => arg.i64().into(),
    }
}

fn finfo_dict(info: FInfo) -> Value {
    Value::dict([
        ("dtype", Value::from(info.dtype.clone())),
        ("str", Value::str(&info.to_string())),
        ("repr", Value::str(&format!("{info:?}"))),
        ("eps", info.eps.into()),
        ("epsneg", info.epsneg.into()),
        ("max", info.max.into()),
        ("min", info.min.into()),
        ("tiny", info.tiny.into()),
        ("smallest_normal", info.smallest_normal.into()),
        ("smallest_subnormal", info.smallest_subnormal.into()),
        ("resolution", info.resolution.into()),
        ("bits", Value::int(info.bits)),
        ("machep", info.machep.into()),
        ("negep", info.negep.into()),
        ("minexp", info.minexp.into()),
        ("maxexp", info.maxexp.into()),
        ("nexp", info.nexp.into()),
        ("iexp", info.iexp.into()),
        ("nmant", info.nmant.into()),
        ("precision", info.precision.into()),
    ])
}

fn iinfo_dict(info: IInfo) -> Value {
    Value::dict([
        ("dtype", Value::from(info.dtype.clone())),
        ("str", Value::str(&info.to_string())),
        ("repr", Value::str(&format!("{info:?}"))),
        ("key", Value::str(&info.key())),
        ("kind", Value::str(&info.kind.to_string())),
        ("bits", Value::int(info.bits)),
        ("min", Value::int(info.min)),
        ("max", Value::int(info.max)),
    ])
}

fn dtypes(nums: &[TypeNum]) -> Value {
    Value::Tuple(nums.iter().map(|&num| DType::from(num).into()).collect())
}

fn pairs(items: impl IntoIterator<Item = (&'static str, Value)>) -> Value {
    Value::Tuple(items.into_iter().map(|(k, v)| Value::Tuple(vec![Value::str(k), v])).collect())
}

fn call(case: &Case) -> Result<Value> {
    Ok(match case.op() {
        "issubdtype" => issubdtype(scalar_class(case.arg(0)), scalar_class(case.arg(1))).into(),
        "isdtype" => isdtype(&case.arg(0).dtype(), &kinds(case.arg(1).value())?)?.into(),
        "sctype2char" => Value::str(&sctype2char(&case.arg(0).dtype())?.to_string()),
        "issctype" => issctype(&case.arg(0).dtype()).into(),
        "sctypeDict" => pairs(SCTYPE_DICT.map(|(name, num)| (name, DType::from(num).into()))),
        "typecodes" => pairs(TYPECODES.map(|(name, chars)| (name, Value::str(chars)))),
        "sctypes" => pairs(SCTYPES.map(|(name, nums)| (name, dtypes(nums)))),
        "ScalarType" => Value::Tuple(vec![
            Value::Tuple(PYTHON_SCALAR_TYPES.map(Value::str).to_vec()),
            dtypes(&SCALAR_TYPES),
        ]),
        "repr" => {
            let Value::Type { name, .. } = case.arg(0).value() else { panic!("expected a type") };
            Value::str(&abstract_type(&name).to_string())
        }
        "finfo" | "finfo repr" => finfo_dict(finfo(case.arg(0).dtype())?),
        "iinfo" | "iinfo repr" => iinfo_dict(iinfo(case.arg(0).dtype())?),
        "common_type" => {
            // Read them all first: common_type stops at the first array that is not numeric.
            let arrays: Vec<_> = case.args().into_iter().map(|a| a.array_like()).collect();
            common_type(arrays)?.into()
        }
        "iscomplexobj" => iscomplexobj(operand(case.arg(0))).into(),
        "isrealobj" => isrealobj(operand(case.arg(0))).into(),
        "mintypecode" => {
            let chars: Vec<String> = case.arg(0).items().into_iter().map(Arg::str).collect();
            let chars: Vec<&str> = chars.iter().map(String::as_str).collect();
            let text = |i, default: &str| case.arg_or(i, default.to_owned(), Arg::str);
            let result = mintypecode_with(&chars, &text(1, "GDFgdf"), &text(2, "d"));
            if case.num_args() == 1 {
                assert_eq!(mintypecode(&chars).ok(), result.as_ref().ok().cloned());
            }
            Value::str(&result?)
        }
        "typename" => Value::str(typename(&case.arg(0).str())?),
        "capabilities" => {
            let c = ArrayNamespaceInfo.capabilities();
            Value::dict([
                ("boolean-indexing", c.boolean_indexing.into()),
                ("data-dependent-shapes", c.data_dependent_shapes.into()),
                ("max-dimensions", Value::from(c.max_dimensions)),
            ])
        }
        "devices" => Value::Tuple(vec![
            Value::str(ArrayNamespaceInfo.default_device()),
            Value::List(ArrayNamespaceInfo.devices().iter().map(|d| Value::str(d)).collect()),
        ]),
        "default_dtypes" => {
            let device = case.kwarg("device").opt_str();
            Value::dict(ArrayNamespaceInfo.default_dtypes(device.as_deref())?)
        }
        "dtypes" => {
            let device = case.opt_kwarg("device").and_then(Arg::opt_str);
            let kinds = case.opt_kwarg("kind").map(|kind| match kind.value() {
                Value::Tuple(_) => kind.items().into_iter().map(Arg::str).collect(),
                _ => vec![kind.str()],
            });
            let kinds: Option<Vec<&str>> =
                kinds.as_ref().map(|all: &Vec<String>| all.iter().map(String::as_str).collect());
            Value::dict(ArrayNamespaceInfo.dtypes(device.as_deref(), kinds.as_deref())?)
        }
        other => return unknown(other),
    })
}

#[test]
fn recorded_calls() {
    let mut cases = golden_records!("type_info");
    cases.retain(|case| !case["op"].as_str().unwrap().ends_with(" repr"));
    Replay::from_records("type_info", cases).run(call);
}

#[test]
#[ignore = "late: needs F-dtype"]
fn dtypes_in_messages() {
    golden!("type_info").filter(" repr").run(call);
}

#[test]
fn record_dtypes() {
    let record = DType::void(4).with_scalar_type(Some(ScalarType::Record));
    let void = DType::void(4);
    let error = isdtype(&record, &[DTypeKind::Numeric]).unwrap_err();
    assert_eq!(
        error.message(),
        "dtype argument must be a NumPy dtype, but it is a <class 'numpy.dtypes.VoidDType'>."
    );
    let error = isdtype(&void, &[DTypeKind::Numeric, (&record).into()]).unwrap_err();
    assert_eq!(
        error.message(),
        "kind argument must be comprised of NumPy dtypes or strings only, but is a <class \
         'numpy.dtypes.VoidDType'>."
    );
    assert!(issubdtype(&record, &void));
    assert!(issubdtype(&record, &record));
    assert!(issubdtype(&record, AbstractType::Flexible));
    assert!(!issubdtype(&void, &record));
    assert_eq!(sctype2char(&record).unwrap_err().message(), "<class 'numpy.record'>");
}

#[test]
fn numbers_and_names_as_arguments() {
    assert_eq!(common_type([1.5f32]).unwrap(), DType::F32);
    assert_eq!(common_type([c128::new(0.0, 1.0)]).unwrap(), DType::C128);
    assert_eq!(common_type::<NdArray>([]).unwrap(), DType::F16);
    assert_eq!(finfo("F").unwrap(), finfo(DType::F32).unwrap());
    assert_ne!(finfo("f").unwrap(), finfo("d").unwrap());
    assert_eq!(iinfo("h").unwrap().max, 32767);
    assert!(finfo("nonsense").is_err());
}
