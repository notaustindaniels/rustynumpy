//! Python values as Rust data: arguments of recorded calls and results to compare.

use num_bigint::BigInt;
use rustynumpy_core::args::Dims;
use rustynumpy_core::{DType, NdArray, Scalar, c64, c128, f16};

use crate::adapt;

/// Any value a golden file can hold.
///
/// Results are built with `Value::from`: arrays, tuples and vectors of them, dtypes,
/// strings, `()`/`Option` (None) and numbers. As everywhere in rustynumpy, `i32`,
/// `i64`, `isize`, `usize`, `f64`, `c128` and `bool` stand for Python's own numbers and
/// the other Rust number types for NumPy scalars.
#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(BigInt),
    Float(f64),
    Complex(c128),
    /// Code points, because Python strings may contain surrogates.
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    Array(NdArray),
    /// A NumPy scalar, as a zero-dimensional array.
    NpScalar(NdArray),
    Tuple(Vec<Value>),
    List(Vec<Value>),
    /// A namedtuple.
    Named {
        name: String,
        fields: Vec<(String, Value)>,
    },
    Dict(Vec<(Value, Value)>),
    /// `slice(start, stop, step)`
    Slice(Box<[Value; 3]>),
    Ellipsis,
    /// NumPy's marker for "argument not given".
    NoValue,
    DType(DType),
    /// A scalar type or DType class, `float` or `np.float64`. `char` is the code of the
    /// dtype it stands for; abstract types have none.
    Type {
        name: String,
        char: Option<char>,
    },
    UFunc(String),
    /// `datetime.date`: year, month, day.
    Date([i64; 3]),
    /// `datetime.datetime`: year, month, day, hour, minute, second, microsecond.
    DateTime([i64; 7]),
    /// `datetime.timedelta`: days, seconds, microseconds.
    TimeDelta([i64; 3]),
}

/// What a replayed call returns.
pub type Outcome = Value;

impl Value {
    /// A `str`.
    pub fn str(s: &str) -> Value {
        Value::Str(s.chars().map(|c| c as u32).collect())
    }
    /// A `bytes` object.
    pub fn bytes(b: impl Into<Vec<u8>>) -> Value {
        Value::Bytes(b.into())
    }
    /// A Python `int`, also from the types that `Value::from` turns into NumPy scalars.
    pub fn int(v: impl Into<BigInt>) -> Value {
        Value::Int(v.into())
    }
    /// A namedtuple. The names are only compared for results built with this function;
    /// a plain tuple matches a recorded namedtuple as well.
    pub fn named<V: Into<Value>>(
        name: &str,
        fields: impl IntoIterator<Item = (&'static str, V)>,
    ) -> Value {
        Value::Named {
            name: name.to_owned(),
            fields: fields.into_iter().map(|(k, v)| (k.to_owned(), v.into())).collect(),
        }
    }
    /// A `dict` with string keys.
    pub fn dict<V: Into<Value>>(items: impl IntoIterator<Item = (&'static str, V)>) -> Value {
        Value::Dict(items.into_iter().map(|(k, v)| (Value::str(k), v.into())).collect())
    }

    /// Python name of the type, for messages.
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "None",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::Array(_) => "array",
            Value::NpScalar(_) => "NumPy scalar",
            Value::Tuple(_) => "tuple",
            Value::List(_) => "list",
            Value::Named { .. } => "namedtuple",
            Value::Dict(_) => "dict",
            Value::Slice(_) => "slice",
            Value::Ellipsis => "Ellipsis",
            Value::NoValue => "np._NoValue",
            Value::DType(_) => "dtype",
            Value::Type { .. } => "type",
            Value::UFunc(_) => "ufunc",
            Value::Date(_) => "date",
            Value::DateTime(_) => "datetime",
            Value::TimeDelta(_) => "timedelta",
        }
    }
}

impl From<()> for Value {
    fn from(_: ()) -> Value {
        Value::None
    }
}
impl From<bool> for Value {
    fn from(v: bool) -> Value {
        Value::Bool(v)
    }
}
impl From<f64> for Value {
    fn from(v: f64) -> Value {
        Value::Float(v)
    }
}
impl From<c128> for Value {
    fn from(v: c128) -> Value {
        Value::Complex(v)
    }
}
macro_rules! from_int {
    ($($t:ty),*) => {$(
        impl From<$t> for Value {
            fn from(v: $t) -> Value {
                Value::Int(v.into())
            }
        }
    )*};
}
from_int!(i32, i64, isize, usize, BigInt);

macro_rules! from_numpy_scalar {
    ($($t:ty),*) => {$(
        impl From<$t> for Value {
            fn from(v: $t) -> Value {
                Value::NpScalar(NdArray::from_elem(v))
            }
        }
    )*};
}
from_numpy_scalar!(i8, i16, u16, u32, u64, f16, f32, c64);

impl From<&str> for Value {
    fn from(v: &str) -> Value {
        Value::str(v)
    }
}
impl From<String> for Value {
    fn from(v: String) -> Value {
        Value::str(&v)
    }
}
impl From<NdArray> for Value {
    fn from(v: NdArray) -> Value {
        Value::Array(v)
    }
}
impl From<&NdArray> for Value {
    fn from(v: &NdArray) -> Value {
        Value::Array(v.clone())
    }
}
impl From<DType> for Value {
    fn from(v: DType) -> Value {
        Value::DType(v)
    }
}
impl From<&DType> for Value {
    fn from(v: &DType) -> Value {
        Value::DType(v.clone())
    }
}
impl From<Scalar> for Value {
    fn from(v: Scalar) -> Value {
        Value::NpScalar(adapt::scalar_to_array(&v))
    }
}
impl<T: Into<Value>> From<Option<T>> for Value {
    fn from(v: Option<T>) -> Value {
        v.map_or(Value::None, Into::into)
    }
}
impl<T: Into<Value>> From<Vec<T>> for Value {
    fn from(v: Vec<T>) -> Value {
        Value::List(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Into<Value>, const N: usize> From<[T; N]> for Value {
    fn from(v: [T; N]) -> Value {
        Value::Tuple(v.into_iter().map(Into::into).collect())
    }
}
impl<T: Clone + Into<Value>> From<&[T]> for Value {
    fn from(v: &[T]) -> Value {
        Value::Tuple(v.iter().cloned().map(Into::into).collect())
    }
}
impl From<Dims> for Value {
    fn from(v: Dims) -> Value {
        Value::from(&v[..])
    }
}

macro_rules! from_tuple {
    ($($T:ident $i:tt),+) => {
        impl<$($T: Into<Value>),+> From<($($T,)+)> for Value {
            fn from(v: ($($T,)+)) -> Value {
                Value::Tuple(vec![$(v.$i.into()),+])
            }
        }
    };
}
from_tuple!(A 0);
from_tuple!(A 0, B 1);
from_tuple!(A 0, B 1, C 2);
from_tuple!(A 0, B 1, C 2, D 3);
from_tuple!(A 0, B 1, C 2, D 3, E 4);
from_tuple!(A 0, B 1, C 2, D 3, E 4, F 5);
