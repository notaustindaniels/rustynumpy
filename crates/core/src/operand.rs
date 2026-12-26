//! Arguments of ufuncs and operators: arrays, or plain numbers that adapt to the
//! other operand.

use crate::array::NdArray;
use crate::dtype::{DType, DTypeClass};
use crate::element::{c64, c128, f16};
use crate::error::Result;
use crate::pyint::PyInt;
use crate::scalar::Scalar;

/// A number written without a dtype (NEP 50).
///
/// In Python these are the builtin `int`, `float` and `complex`. In Rust they
/// are the types that number literals have: `i32`, `i64`, `isize`, `usize`,
/// `f64` and `c128`. All other types (`u8`, `f32`, ...) and all arrays, 0-d ones
/// included, keep their dtype. So `a_f32 + 1.5` is a `float32` array, whereas
/// `a_f32 + NdArray::from_elem(1.5)` is a `float64` array.
#[derive(Clone, PartialEq, Debug)]
pub enum WeakScalar {
    Int(PyInt),
    Float(f64),
    Complex(c128),
}

impl WeakScalar {
    pub fn class(&self) -> DTypeClass {
        match self {
            WeakScalar::Int(_) => DTypeClass::PyInt,
            WeakScalar::Float(_) => DTypeClass::PyFloat,
            WeakScalar::Complex(_) => DTypeClass::PyComplex,
        }
    }
    /// Dtype of `np.array(scalar)`: integers from `2**63` up are
    /// `ulonglong`, and those that do not fit become objects.
    pub fn discovered_dtype(&self) -> DType {
        match self {
            WeakScalar::Int(v) if v.as_i64().is_some() => DType::I64,
            WeakScalar::Int(v) if v.as_u64().is_some() => DType::ULONGLONG,
            WeakScalar::Int(_) => DType::OBJECT,
            WeakScalar::Float(_) => DType::F64,
            WeakScalar::Complex(_) => DType::C128,
        }
    }
    /// Zero-dimensional array of the given dtype. An integer that is out of
    /// range for an integer dtype is an `OverflowError`.
    pub fn to_array(&self, dtype: &DType) -> Result<NdArray> {
        crate::create::weak_to_array(self, dtype)
    }
}

/// Argument of a ufunc: everything `np.add(x, y)` accepts for `x`.
#[derive(Clone, Debug)]
pub enum Operand {
    Array(NdArray),
    Weak(WeakScalar),
}

impl Operand {
    /// The class that takes part in promotion.
    pub fn class(&self) -> DTypeClass {
        match self {
            Operand::Array(a) => a.dtype().class(),
            Operand::Weak(w) => w.class(),
        }
    }
    /// The array, or `np.asarray` of the number.
    pub fn to_array(&self) -> Result<NdArray> {
        match self {
            Operand::Array(a) => Ok(a.clone()),
            Operand::Weak(w) => w.to_array(&w.discovered_dtype()),
        }
    }
    /// Shape after conversion to an array.
    pub fn shape(&self) -> &[usize] {
        match self {
            Operand::Array(a) => a.shape(),
            Operand::Weak(_) => &[],
        }
    }
}

impl From<WeakScalar> for Operand {
    fn from(v: WeakScalar) -> Operand {
        Operand::Weak(v)
    }
}
impl From<PyInt> for Operand {
    fn from(v: PyInt) -> Operand {
        Operand::Weak(WeakScalar::Int(v))
    }
}
macro_rules! weak {
    ($($t:ty => |$v:ident| $weak:expr),* $(,)?) => {$(
        impl From<$t> for Operand {
            #[inline]
            fn from($v: $t) -> Operand { Operand::Weak($weak) }
        }
    )*};
}
weak! {
    i32 => |v| WeakScalar::Int(v.into()),
    i64 => |v| WeakScalar::Int(v.into()),
    isize => |v| WeakScalar::Int(v.into()),
    usize => |v| WeakScalar::Int(v.into()),
    f64 => |v| WeakScalar::Float(v),
    c128 => |v| WeakScalar::Complex(v),
}
macro_rules! strong {
    ($($t:ty),*) => {$(
        impl From<$t> for Operand {
            fn from(v: $t) -> Operand { Operand::Array(NdArray::from_elem(v)) }
        }
    )*};
}
strong!(bool, i8, u8, i16, u16, u32, u64, f16, f32, c64);

impl From<NdArray> for Operand {
    #[inline]
    fn from(a: NdArray) -> Operand {
        Operand::Array(a)
    }
}
impl From<&NdArray> for Operand {
    #[inline]
    fn from(a: &NdArray) -> Operand {
        Operand::Array(a.clone())
    }
}
impl From<&Operand> for Operand {
    fn from(v: &Operand) -> Operand {
        v.clone()
    }
}
/// NumPy scalars keep their dtype, except that arrays of strings have room for a character.
impl From<&Scalar> for Operand {
    fn from(v: &Scalar) -> Operand {
        Operand::Array(match v {
            Scalar::Str(s) if s.is_empty() => NdArray::from_scalar(&Scalar::Str(vec![0])),
            Scalar::Bytes(s) if s.is_empty() => NdArray::from_scalar(&Scalar::Bytes(vec![0])),
            v => NdArray::from_scalar(v),
        })
    }
}
impl From<Scalar> for Operand {
    fn from(v: Scalar) -> Operand {
        (&v).into()
    }
}
impl From<&str> for Operand {
    fn from(v: &str) -> Operand {
        Scalar::from(v).into()
    }
}
