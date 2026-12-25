//! Dynamically typed single values.

use crate::array::NdArray;
use crate::dtype::{DType, DateTimeMeta, TypeNum};
use crate::element::{Element, c64, c128, f16};
use crate::object::ObjectRef;

/// One array element, detached from its array: NumPy's scalar types.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum Scalar {
    Bool(bool),
    I8(i8),
    U8(u8),
    I16(i16),
    U16(u16),
    I32(i32),
    U32(u32),
    I64(i64),
    U64(u64),
    LongLong(i64),
    ULongLong(u64),
    F16(f16),
    F32(f32),
    F64(f64),
    LongDouble(f64),
    C64(c64),
    C128(c128),
    CLongDouble(c128),
    /// `bytes_`, trailing NULs stripped.
    Bytes(Vec<u8>),
    /// `str_`, trailing NULs stripped. Code points are kept as `u32` because
    /// array memory may hold surrogates that are not valid `char`s.
    Str(Vec<u32>),
    /// Element of a `StringDType` array; `None` is a missing value.
    VString(Option<String>),
    /// Ticks since the epoch; `i64::MIN` is NaT.
    DateTime(i64, DateTimeMeta),
    TimeDelta(i64, DateTimeMeta),
    /// A `void`, structured or user-defined element as a 0-d array. An element
    /// with fields shares memory with the array it was taken from, like
    /// `numpy.void`.
    Void(Box<NdArray>),
    Object(ObjectRef),
}

macro_rules! scalar_types {
    ($($v:ident($t:ty) = $num:ident;)*) => {
        impl Scalar {
            /// Type number of the scalar's dtype.
            pub fn num(&self) -> TypeNum {
                match self {
                    $(Scalar::$v(_) => TypeNum::$num,)*
                    Scalar::Bytes(_) => TypeNum::String,
                    Scalar::Str(_) => TypeNum::Unicode,
                    Scalar::VString(_) => TypeNum::VString,
                    Scalar::DateTime(..) => TypeNum::DateTime,
                    Scalar::TimeDelta(..) => TypeNum::TimeDelta,
                    Scalar::Void(a) => a.dtype().num(),
                    Scalar::Object(_) => TypeNum::Object,
                }
            }

            /// Read a number of native-order type `num`; `None` for other types.
            ///
            /// # Safety
            /// `ptr` must point to a readable element of that type.
            pub unsafe fn read_number(num: TypeNum, ptr: *const u8) -> Option<Scalar> {
                unsafe {
                    Some(match num {
                        $(TypeNum::$num => Scalar::$v(<$t>::read(ptr)),)*
                        _ => return None,
                    })
                }
            }

            /// Zero-dimensional array of a number; `None` for other types.
            pub(crate) fn number_to_array(&self) -> Option<NdArray> {
                Some(match self {
                    $(Scalar::$v(v) => {
                        NdArray::from_elem(*v).with_dtype(DType::builtin(TypeNum::$num))
                    })*
                    _ => return None,
                })
            }
        }
    };
}
scalar_types! {
    Bool(bool) = Bool;
    I8(i8) = Byte;
    U8(u8) = UByte;
    I16(i16) = Short;
    U16(u16) = UShort;
    I32(i32) = Int;
    U32(u32) = UInt;
    I64(i64) = Long;
    U64(u64) = ULong;
    LongLong(i64) = LongLong;
    ULongLong(u64) = ULongLong;
    F16(f16) = Half;
    F32(f32) = Float;
    F64(f64) = Double;
    LongDouble(f64) = LongDouble;
    C64(c64) = CFloat;
    C128(c128) = CDouble;
    CLongDouble(c128) = CLongDouble;
}

impl Scalar {
    pub fn dtype(&self) -> DType {
        match self {
            Scalar::Bytes(b) => DType::bytes(b.len()),
            Scalar::Str(s) => DType::str_(s.len()),
            Scalar::DateTime(_, m) => DType::datetime(*m),
            Scalar::TimeDelta(_, m) => DType::timedelta(*m),
            Scalar::Void(a) => a.dtype().clone(),
            _ => DType::builtin(self.num()),
        }
    }

    /// Text of a string scalar with invalid code points replaced.
    pub fn as_text(&self) -> Option<String> {
        match self {
            Scalar::Str(s) => Some(
                s.iter()
                    .map(|&c| char::from_u32(c).unwrap_or(char::REPLACEMENT_CHARACTER))
                    .collect(),
            ),
            Scalar::VString(s) => s.clone(),
            _ => None,
        }
    }
}

macro_rules! scalar_from {
    ($($t:ty => |$v:ident| $s:expr),* $(,)?) => {
        $(impl From<$t> for Scalar { fn from($v: $t) -> Scalar { $s } })*
    };
}
scalar_from! {
    bool => |v| Scalar::Bool(v), i8 => |v| Scalar::I8(v), u8 => |v| Scalar::U8(v),
    i16 => |v| Scalar::I16(v), u16 => |v| Scalar::U16(v), i32 => |v| Scalar::I32(v),
    u32 => |v| Scalar::U32(v), i64 => |v| Scalar::I64(v), u64 => |v| Scalar::U64(v),
    isize => |v| Scalar::I64(v as i64), usize => |v| Scalar::U64(v as u64),
    f16 => |v| Scalar::F16(v), f32 => |v| Scalar::F32(v), f64 => |v| Scalar::F64(v),
    c64 => |v| Scalar::C64(v), c128 => |v| Scalar::C128(v),
    &str => |v| Scalar::Str(v.chars().map(|c| c as u32).collect()),
    String => |v| v.as_str().into(),
    &[u8] => |v| Scalar::Bytes(v.to_vec()),
    ObjectRef => |v| Scalar::Object(v),
}
