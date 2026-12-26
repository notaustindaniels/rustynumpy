//! Recorded Python values as arguments of `np::array`.

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_core::object::ObjectRef;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{NdArray, Operand, Scalar};
use rustynumpy_testkit::{Arg, Value};

pub fn operand(arg: Arg) -> Operand {
    match nested(arg.value()) {
        Nested::Int(v) => Operand::Weak(WeakScalar::Int(v)),
        Nested::Array(a) | Nested::Scalars(a) => a.into(),
        Nested::Values(a) if a.ndim() == 0 && a.dtype().num().is_number() => {
            match a.to_scalar().unwrap() {
                Scalar::I64(v) => v.into(),
                Scalar::F64(v) => v.into(),
                Scalar::C128(v) => v.into(),
                Scalar::Bool(v) => v.into(),
                other => panic!("{other:?}"),
            }
        }
        // Strings, too, as `np.asarray` converts them.
        list => rustynumpy_core::create::array(list).unwrap().into(),
    }
}

/// Lists stay lists of single values.
pub fn nested(value: Value) -> Nested {
    match value {
        Value::Bool(v) => v.into_nested(),
        Value::Int(v) => PyInt::from(v).into_nested(),
        Value::Float(v) => v.into_nested(),
        Value::Complex(v) => v.into_nested(),
        Value::Str(v) => Nested::Values(NdArray::from_scalar(&Scalar::Str(v))),
        Value::Bytes(v) => Nested::Values(NdArray::from_scalar(&Scalar::Bytes(v))),
        Value::Array(a) => a.into_nested(),
        Value::NpScalar(a) => Nested::Scalars(a),
        Value::List(v) => Nested::List(v.into_iter().map(nested).collect()),
        Value::Tuple(v) => Nested::Tuple(v.into_iter().map(nested).collect()),
        Value::None => ObjectRef::NONE.into_nested(),
        other => panic!("{} is not an array element", other.type_name()),
    }
}
