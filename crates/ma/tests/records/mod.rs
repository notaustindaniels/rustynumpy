//! Arguments and results of the golden files for records, as `tools/golden/record_values.py` has
//! them.

#![allow(dead_code, reason = "every test file uses a part of it")]

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{NdArray, Order, Result, Scalar};
use rustynumpy_lib::rec::RecArray;
use rustynumpy_ma::mrecords::{MaskedRecValue, MaskedRecords};
use rustynumpy_ma::recfunctions::StructuredArray;
use rustynumpy_ma::{MASKED, MaArg, Mask, MaskArg, MaskedArray, MaskedValue, NOMASK};
use rustynumpy_testkit::{Value, adapt};

fn text(v: &Value) -> String {
    match v {
        Value::Str(s) => s.iter().filter_map(|&c| char::from_u32(c)).collect(),
        v => panic!("expected a string, got a {}", v.type_name()),
    }
}

/// The value of an entry of a dict.
fn entry<'a>(v: &'a Value, name: &str) -> Option<&'a Value> {
    let Value::Dict(items) = v else { return None };
    items.iter().find(|(key, _)| text(key) == name).map(|(_, value)| value)
}

fn array(v: &Value) -> NdArray {
    match v {
        Value::Array(a) => a.copy_order(Order::K).unwrap(),
        v => panic!("expected an array, got a {}", v.type_name()),
    }
}

/// A value without masked arrays in it.
pub fn nested(v: &Value) -> Nested {
    match v {
        Value::Array(_) => array(v).into_nested(),
        Value::NpScalar(a) => Nested::Scalars(a.clone()),
        Value::Int(v) => PyInt::from(v.clone()).into_nested(),
        Value::Str(s) => Nested::Values(NdArray::from_scalar(&Scalar::Str(s.clone()))),
        Value::Bytes(s) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(s.clone()))),
        Value::List(v) => Nested::List(v.iter().map(nested).collect()),
        Value::Tuple(v) => Nested::Tuple(v.iter().map(nested).collect()),
        v => match adapt::value_to_array(v) {
            Some(a) => Nested::Values(a),
            None => panic!("a {} as an argument", v.type_name()),
        },
    }
}

/// The array that a description stands for.
pub fn structured(v: &Value) -> StructuredArray {
    if let Some(a) = entry(v, "rec") {
        return RecArray::from_ndarray(array(a)).into();
    }
    let Some(data) = entry(v, "data") else {
        return match v {
            Value::Array(_) => array(v).into(),
            v => rustynumpy_core::create::array(nested(v)).unwrap().into(),
        };
    };
    let mask = match entry(v, "mask") {
        None | Some(Value::None) => NOMASK.into(),
        Some(mask) => MaskArg::from(nested(mask)),
    };
    let a = MaskedArray::with_mask(array(data), mask).unwrap();
    if let Some(fill) = entry(v, "fill").filter(|v| !matches!(v, Value::None)) {
        a.set_fill_value(nested(fill)).unwrap();
    }
    match entry(v, "records") {
        Some(Value::Bool(true)) => MaskedRecords::from_masked_array(a).unwrap().into(),
        _ => a.into(),
    }
}

/// Any argument.
pub fn value(v: &Value) -> MaArg {
    match v {
        Value::Dict(_) if entry(v, "masked").is_some() => MASKED.into(),
        Value::Dict(_) => structured(v).into(),
        Value::List(items)
            if items.iter().any(|v| matches!(v, Value::Dict(_) | Value::List(_))) =>
        {
            MaArg::List(items.iter().map(value).collect())
        }
        v => nested(v).into(),
    }
}

/// The elements without the record type, but with the alignment that goes with it.
pub fn plain(a: &NdArray) -> Value {
    let dtype = match a.dtype().names() {
        Some(_) => a.dtype().to_record().unwrap().with_scalar_type(None),
        None => a.dtype().clone(),
    };
    a.view().with_dtype(dtype).copy_order(Order::K).unwrap().into()
}

fn masked(kind: &str, a: &MaskedArray, raw: bool) -> Result<Value> {
    let mut out = vec![
        ("kind", Value::str(kind)),
        ("record", a.dtype().is_record().into()),
        ("has fill value", a.raw_fill_value().is_some().into()),
        ("filled", plain(&a.filled_default()?)),
        ("mask", a.mask().as_array().map_or(Value::None, plain)),
        ("fill_value", plain(&a.fill_value()?)),
    ];
    if raw {
        out.push(("data", plain(a.data())));
    }
    Ok(Value::dict(out))
}

fn unmasked(kind: &str, a: &NdArray) -> Value {
    let record = a.dtype().is_record();
    Value::dict([("kind", Value::str(kind)), ("record", record.into()), ("data", plain(a))])
}

/// `describe_masked`
pub fn describe(a: &StructuredArray, raw: bool) -> Result<Value> {
    Ok(match a {
        StructuredArray::Array(a) => unmasked("array", a),
        StructuredArray::Records(a) => unmasked("recarray", a),
        StructuredArray::Masked(a) => masked("masked array", a, raw)?,
        StructuredArray::MaskedRecords(a) => masked("masked records", a, raw)?,
    })
}

/// `describe_masked` of the result of an index.
pub fn describe_value(v: &MaskedRecValue) -> Result<Value> {
    describe(
        &match v {
            MaskedRecValue::Records(r) => r.into(),
            MaskedRecValue::Field(MaskedValue::Masked) => return Ok(Value::str("masked")),
            MaskedRecValue::Field(MaskedValue::Value(a)) => a.into(),
            MaskedRecValue::Field(MaskedValue::Array(a)) => a.into(),
            v => panic!("{v:?}"),
        },
        true,
    )
}

pub fn mask_of(a: &MaskedArray) -> Option<NdArray> {
    match a.mask() {
        Mask::NoMask => None,
        Mask::Array(m) => Some(m.clone()),
    }
}
