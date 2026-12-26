//! Recorded calls of `np.result_type`, `np.min_scalar_type`, `np.can_cast` and others.

use rustynumpy_core::Casting;
use rustynumpy_core::dtype::{
    DType, DTypeClass, DateTimeUnit, ResultArg, TypeArg, TypeNum, can_cast, can_cast_weak,
    concatenation_dtype, min_scalar_type, promote_to_class, result_type,
};
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_testkit::{Case, Value, golden, unknown};

pub type Arg = ResultArg;

fn weak(value: &Value) -> Option<WeakScalar> {
    Some(match value {
        Value::Int(v) => WeakScalar::Int(PyInt::from(v.clone())),
        Value::Float(v) => WeakScalar::Float(*v),
        Value::Complex(v) => WeakScalar::Complex(*v),
        _ => return None,
    })
}

fn result_arg(value: Value) -> ResultArg {
    match value {
        Value::DType(d) => d.into(),
        Value::Array(a) | Value::NpScalar(a) => a.into(),
        other => weak(&other).unwrap_or_else(|| panic!("unexpected {}", other.type_name())).into(),
    }
}

fn operand(value: Value) -> Operand {
    match value {
        Value::Array(a) | Value::NpScalar(a) => a.into(),
        other => weak(&other).unwrap_or_else(|| panic!("unexpected {}", other.type_name())).into(),
    }
}

/// `S` or `M8` as an argument only names a class.
fn requested(dtype: DType) -> TypeArg {
    let no_unit = dtype.num().is_datetime() && dtype.datetime_meta().base == DateTimeUnit::Generic;
    if dtype.is_unsized() || no_unit { dtype.class().into() } else { dtype.into() }
}

fn call(case: &Case) -> rustynumpy_core::Result<Value> {
    match case.op().split(' ').next().unwrap() {
        "result_type" => {
            result_type(case.args().into_iter().map(|a| result_arg(a.value()))).map(Value::from)
        }
        "min_scalar_type" => min_scalar_type(operand(case.arg(0).value())).map(Value::from),
        "can_cast" => can_cast(
            result_arg(case.arg(0).value()),
            case.arg(1).dtype(),
            case.kwarg("casting").casting(),
        )
        .map(Value::from),
        "can_cast_weak" => {
            let number = weak(&case.arg(1).value()).unwrap().class();
            let rule = case.arg(2).casting();
            Ok(can_cast_weak(number, &case.arg(0).dtype(), rule).into())
        }
        "concatenation_dtype" => {
            let dtype = case.arg(0).opt_dtype().map(requested);
            let arrays: Vec<DType> = case.args().into_iter().skip(1).map(|a| a.dtype()).collect();
            let result = concatenation_dtype(&arrays, dtype.as_ref());
            if let (Some(TypeArg::Class(class)), Ok(result)) = (&dtype, &result) {
                assert!(promote_to_class(&arrays, *class).unwrap().is_same(result));
            }
            result.map(Value::from)
        }
        other => unknown(other),
    }
}

/// Replay the calls of one group.
fn run(group: &str) {
    let mut replay = golden!("promotion");
    if std::env::var_os("GOLDEN_FILTER").is_none() {
        replay = replay.filter(group);
    }
    replay.run(call);
}

#[test]
fn calls() {
    run(" numbers");
}

#[test]
#[ignore = "late: needs F-cast"]
fn calls_that_need_casts() {
    run(" casts");
}

#[test]
#[ignore = "late: needs W-datetime"]
fn calls_with_times() {
    run(" times");
}

#[test]
#[ignore = "late: needs F-object"]
fn calls_with_objects() {
    run(" objects");
}

#[test]
#[ignore = "late: needs F-dtype"]
fn calls_with_dtypes_in_messages() {
    run(" repr");
}

#[test]
fn argument_types() {
    // Number literals adapt, other Rust numbers and all arrays keep their dtype.
    assert_eq!(result_type([ResultArg::from(1.5f32), 1.into()]).unwrap(), DType::F32);
    assert_eq!(result_type([ResultArg::from(1u8), 1.5.into()]).unwrap(), DType::F64);
    assert_eq!(result_type([ResultArg::from("f"), 1.5.into()]).unwrap(), DType::F32);
    assert!(result_type(["f", "nonsense"]).is_err());
    assert!(can_cast("i", "d", Casting::Safe).unwrap());
    // Numbers may lose their fraction or imaginary part only with these two rules.
    for (rule, expected) in
        [(Casting::SameKind, false), (Casting::Unsafe, true), (Casting::SameValue, true)]
    {
        assert_eq!(can_cast_weak(DTypeClass::PyFloat, &DType::I64, rule), expected);
        assert_eq!(can_cast_weak(DTypeClass::PyComplex, &DType::F16, rule), expected);
    }
    // Between a double and a long double, which has 8 bytes here, everything is allowed.
    let number = DType::from(TypeNum::LongDouble);
    assert!(can_cast(&number, &DType::F64, Casting::No).unwrap());
    let result = result_type([&number, &DType::C64]).unwrap();
    assert_eq!(result.class(), TypeNum::CDouble);
}

#[test]
fn numbers_above_i64_are_unsigned_long_longs() {
    let number = Operand::from(1u64 << 63).to_array().unwrap();
    assert_eq!(number.dtype().char(), 'L');
    let number = Operand::from(PyInt::from(1u64 << 63)).to_array().unwrap();
    assert_eq!(number.dtype().char(), 'Q');
}
