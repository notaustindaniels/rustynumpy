//! Type numbers (`NPY_TYPES`) and their static properties.

use super::user::UserType;
use std::ffi::{c_int, c_long, c_longlong, c_short};
use std::mem::{align_of, size_of};

/// NumPy's type numbers, in their order. `Long` and `LongLong` stay distinct even where
/// they have the same size, because NumPy exposes them as different scalar types.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum TypeNum {
    Bool,
    Byte,
    UByte,
    Short,
    UShort,
    Int,
    UInt,
    Long,
    ULong,
    LongLong,
    ULongLong,
    Float,
    Double,
    /// The target C long double. The storage and alignment are defined by rnp-math.
    LongDouble,
    CFloat,
    CDouble,
    CLongDouble,
    Object,
    String,
    Unicode,
    Void,
    Datetime,
    Timedelta,
    Half,
    /// `numpy.dtypes.StringDType`.
    VString,
    /// A class from [`user::register`](super::user::register).
    User(UserType),
}

/// `NPY_VSTRING`
const VSTRING_NUMBER: i32 = 2056;

/// Whether a C `long` has 64 bits, as everywhere but on Windows. The integers of 32 bits are `int`s then, and
/// `long`s otherwise.
pub const LONG_IS_64: bool = size_of::<c_long>() == 8;

/// Two types with the same elements.
#[cfg(test)]
pub(crate) const TWINS: [TypeNum; 2] = if LONG_IS_64 {
    [TypeNum::Long, TypeNum::LongLong]
} else {
    [TypeNum::Long, TypeNum::Int]
};

impl TypeNum {
    pub const INT8: TypeNum = TypeNum::Byte;
    pub const UINT8: TypeNum = TypeNum::UByte;
    pub const INT16: TypeNum = TypeNum::Short;
    pub const UINT16: TypeNum = TypeNum::UShort;
    pub const INT32: TypeNum = if LONG_IS_64 {
        TypeNum::Int
    } else {
        TypeNum::Long
    };
    pub const UINT32: TypeNum = if LONG_IS_64 {
        TypeNum::UInt
    } else {
        TypeNum::ULong
    };
    pub const INT64: TypeNum = if LONG_IS_64 {
        TypeNum::Long
    } else {
        TypeNum::LongLong
    };
    pub const UINT64: TypeNum = if LONG_IS_64 {
        TypeNum::ULong
    } else {
        TypeNum::ULongLong
    };
    pub const FLOAT16: TypeNum = TypeNum::Half;
    pub const FLOAT32: TypeNum = TypeNum::Float;
    pub const FLOAT64: TypeNum = TypeNum::Double;
    pub const COMPLEX64: TypeNum = TypeNum::CFloat;
    pub const COMPLEX128: TypeNum = TypeNum::CDouble;
    /// The type of `np.intp`, NumPy's default integer.
    pub const INTP: TypeNum = if size_of::<isize>() == size_of::<c_long>() {
        TypeNum::Long
    } else if size_of::<isize>() == size_of::<c_int>() {
        TypeNum::Int
    } else {
        TypeNum::LongLong
    };
    pub const UINTP: TypeNum = match TypeNum::INTP {
        TypeNum::Long => TypeNum::ULong,
        TypeNum::Int => TypeNum::UInt,
        _ => TypeNum::ULongLong,
    };

    /// Number of legacy types; their numbers are `0..NTYPES_LEGACY`.
    pub const NTYPES_LEGACY: usize = 24;

    /// All builtin types, in type number order.
    pub const ALL: [TypeNum; 25] = {
        use TypeNum::*;
        [
            Bool,
            Byte,
            UByte,
            Short,
            UShort,
            Int,
            UInt,
            Long,
            ULong,
            LongLong,
            ULongLong,
            Float,
            Double,
            LongDouble,
            CFloat,
            CDouble,
            CLongDouble,
            Object,
            String,
            Unicode,
            Void,
            Datetime,
            Timedelta,
            Half,
            VString,
        ]
    };

    /// The position in [`TypeNum::ALL`]. User-defined types have none.
    #[inline]
    pub const fn index(self) -> Option<usize> {
        use TypeNum::*;
        Some(match self {
            Bool => 0,
            Byte => 1,
            UByte => 2,
            Short => 3,
            UShort => 4,
            Int => 5,
            UInt => 6,
            Long => 7,
            ULong => 8,
            LongLong => 9,
            ULongLong => 10,
            Float => 11,
            Double => 12,
            LongDouble => 13,
            CFloat => 14,
            CDouble => 15,
            CLongDouble => 16,
            Object => 17,
            String => 18,
            Unicode => 19,
            Void => 20,
            Datetime => 21,
            Timedelta => 22,
            Half => 23,
            VString => 24,
            User(_) => return None,
        })
    }

    /// A small number that no other type has.
    pub(crate) const fn code(self) -> u32 {
        match (self, self.index()) {
            (_, Some(index)) => index as u32,
            (TypeNum::User(user), None) => Self::ALL.len() as u32 + user.index() as u32,
            (_, None) => unreachable!(),
        }
    }

    /// `dtype.num`
    pub fn number(self) -> i32 {
        match (self, self.index()) {
            (TypeNum::User(user), _) => user.number(),
            (TypeNum::VString, _) => VSTRING_NUMBER,
            (_, index) => index.map_or(-1, |index| index as i32),
        }
    }

    /// The type with this `dtype.num`.
    pub fn from_number(number: i32) -> Option<TypeNum> {
        match usize::try_from(number) {
            Ok(index) if index < Self::NTYPES_LEGACY => Some(Self::ALL[index]),
            _ if number == VSTRING_NUMBER => Some(TypeNum::VString),
            _ => UserType::from_number(number).map(TypeNum::User),
        }
    }

    /// Whether the class is of the old kind (`NPY_DT_is_legacy`), like all but `StringDType`
    /// and some user-defined ones.
    #[inline]
    pub fn is_legacy(self) -> bool {
        match self {
            TypeNum::VString => false,
            TypeNum::User(user) => user.class().is_legacy(),
            _ => true,
        }
    }

    #[inline]
    pub const fn is_user(self) -> bool {
        matches!(self, TypeNum::User(_))
    }

    /// Resolves a one-character type code (`dtype.char`), including the
    /// aliases `p`, `P`, `n`, `N` (pointer/size sized) and `c` (`S1`).
    pub const fn from_char(c: u8) -> Option<TypeNum> {
        Some(match c {
            b'?' => TypeNum::Bool,
            b'b' => TypeNum::Byte,
            b'B' => TypeNum::UByte,
            b'h' => TypeNum::Short,
            b'H' => TypeNum::UShort,
            b'i' => TypeNum::Int,
            b'I' => TypeNum::UInt,
            b'l' => TypeNum::Long,
            b'L' => TypeNum::ULong,
            b'q' => TypeNum::LongLong,
            b'Q' => TypeNum::ULongLong,
            b'p' | b'n' => TypeNum::INTP,
            b'P' | b'N' => TypeNum::UINTP,
            b'e' => TypeNum::Half,
            b'f' => TypeNum::Float,
            b'd' => TypeNum::Double,
            b'g' => TypeNum::LongDouble,
            b'F' => TypeNum::CFloat,
            b'D' => TypeNum::CDouble,
            b'G' => TypeNum::CLongDouble,
            b'O' => TypeNum::Object,
            b'S' | b'c' => TypeNum::String,
            b'U' => TypeNum::Unicode,
            b'V' => TypeNum::Void,
            b'M' => TypeNum::Datetime,
            b'm' => TypeNum::Timedelta,
            b'T' => TypeNum::VString,
            _ => return None,
        })
    }

    /// `dtype.char`, or 0 for user-defined types; see [`DType::char`](super::DType::char).
    pub const fn char(self) -> u8 {
        match self {
            TypeNum::Bool => b'?',
            TypeNum::Byte => b'b',
            TypeNum::UByte => b'B',
            TypeNum::Short => b'h',
            TypeNum::UShort => b'H',
            TypeNum::Int => b'i',
            TypeNum::UInt => b'I',
            TypeNum::Long => b'l',
            TypeNum::ULong => b'L',
            TypeNum::LongLong => b'q',
            TypeNum::ULongLong => b'Q',
            TypeNum::Float => b'f',
            TypeNum::Double => b'd',
            TypeNum::LongDouble => b'g',
            TypeNum::CFloat => b'F',
            TypeNum::CDouble => b'D',
            TypeNum::CLongDouble => b'G',
            TypeNum::Object => b'O',
            TypeNum::String => b'S',
            TypeNum::Unicode => b'U',
            TypeNum::Void => b'V',
            TypeNum::Datetime => b'M',
            TypeNum::Timedelta => b'm',
            TypeNum::Half => b'e',
            TypeNum::VString => b'T',
            TypeNum::User(_) => 0,
        }
    }

    /// `dtype.kind`, or 0 for user-defined types, which are not numbers even if their kind is
    /// that of a number. See [`DType::kind`](super::DType::kind).
    pub const fn kind(self) -> u8 {
        use TypeNum::*;
        match self {
            Bool => b'b',
            Byte | Short | Int | Long | LongLong => b'i',
            UByte | UShort | UInt | ULong | ULongLong => b'u',
            Half | Float | Double | LongDouble => b'f',
            CFloat | CDouble | CLongDouble => b'c',
            Object => b'O',
            String => b'S',
            Unicode => b'U',
            Void => b'V',
            Datetime => b'M',
            Timedelta => b'm',
            VString => b'T',
            User(_) => 0,
        }
    }

    /// Element size in bytes; 0 for the flexible and user-defined types.
    pub const fn itemsize(self) -> usize {
        use TypeNum::*;
        match self {
            Bool | Byte | UByte => 1,
            Short | UShort => size_of::<c_short>(),
            Int | UInt => size_of::<c_int>(),
            Long | ULong => size_of::<c_long>(),
            LongLong | ULongLong => size_of::<c_longlong>(),
            Half => 2,
            Float => 4,
            Double => 8,
            LongDouble => size_of::<rnp_math::LongDouble>(),
            CFloat => 8,
            CDouble => 16,
            CLongDouble => size_of::<rnp_math::CLongDouble>(),
            Object => size_of::<*mut u8>(),
            String | Unicode | Void => 0,
            Datetime | Timedelta => 8,
            VString => 16,
            User(_) => 0,
        }
    }

    pub const fn alignment(self) -> usize {
        use TypeNum::*;
        match self {
            Bool | Byte | UByte | String | Void => 1,
            Short | UShort => align_of::<c_short>(),
            Int | UInt => align_of::<c_int>(),
            Long | ULong => align_of::<c_long>(),
            LongLong | ULongLong => align_of::<c_longlong>(),
            Half => 2,
            Float | CFloat => align_of::<f32>(),
            Double | CDouble => align_of::<f64>(),
            LongDouble | CLongDouble => align_of::<rnp_math::LongDouble>(),
            Object => align_of::<*mut u8>(),
            Unicode => 4,
            Datetime | Timedelta => align_of::<i64>(),
            VString => align_of::<usize>(),
            User(_) => 1,
        }
    }

    /// `PyTypeNum_ISBOOL`
    #[inline]
    pub const fn is_bool(self) -> bool {
        matches!(self, TypeNum::Bool)
    }

    /// Integers, excluding bool (`PyTypeNum_ISINTEGER`).
    #[inline]
    pub const fn is_integer(self) -> bool {
        matches!(self.kind(), b'i' | b'u')
    }

    #[inline]
    pub const fn is_signed(self) -> bool {
        self.kind() == b'i'
    }

    #[inline]
    pub const fn is_unsigned(self) -> bool {
        self.kind() == b'u'
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        self.kind() == b'f'
    }

    #[inline]
    pub const fn is_complex(self) -> bool {
        self.kind() == b'c'
    }

    #[inline]
    pub const fn is_inexact(self) -> bool {
        matches!(self.kind(), b'f' | b'c')
    }

    /// Integers, floats and complex numbers, excluding bool (`PyTypeNum_ISNUMBER`).
    #[inline]
    pub const fn is_number(self) -> bool {
        matches!(self.kind(), b'i' | b'u' | b'f' | b'c')
    }

    /// `S`, `U` and `V`, whose size is part of the dtype instance.
    #[inline]
    pub const fn is_flexible(self) -> bool {
        matches!(self, TypeNum::String | TypeNum::Unicode | TypeNum::Void)
    }

    #[inline]
    pub const fn is_string(self) -> bool {
        matches!(self, TypeNum::String | TypeNum::Unicode)
    }

    #[inline]
    pub const fn is_datetime(self) -> bool {
        matches!(self, TypeNum::Datetime | TypeNum::Timedelta)
    }

    #[inline]
    pub const fn is_object(self) -> bool {
        matches!(self, TypeNum::Object)
    }

    /// Bool and all numbers: everything with a plain machine representation
    /// and no parameters.
    #[inline]
    pub const fn is_numeric(self) -> bool {
        self.is_bool() || self.is_number()
    }

    /// Types whose elements NumPy stores in a byte order (`PyDataType_ISNOTSWAPPED`
    /// is meaningful for them).
    #[inline]
    pub const fn has_byteorder(self) -> bool {
        !matches!(
            self,
            TypeNum::Bool
                | TypeNum::Byte
                | TypeNum::UByte
                | TypeNum::Object
                | TypeNum::String
                | TypeNum::Void
                | TypeNum::VString
                | TypeNum::User(_)
        )
    }

    /// The integer type of the given width and signedness.
    pub const fn integer(bytes: usize, signed: bool) -> Option<TypeNum> {
        Some(match (bytes, signed) {
            (1, true) => TypeNum::INT8,
            (1, false) => TypeNum::UINT8,
            (2, true) => TypeNum::INT16,
            (2, false) => TypeNum::UINT16,
            (4, true) => TypeNum::INT32,
            (4, false) => TypeNum::UINT32,
            (8, true) => TypeNum::INT64,
            (8, false) => TypeNum::UINT64,
            _ => return None,
        })
    }

    /// The complex type whose parts have this float type.
    pub const fn to_complex(self) -> Option<TypeNum> {
        match self {
            TypeNum::Half | TypeNum::Float => Some(TypeNum::CFloat),
            TypeNum::Double => Some(TypeNum::CDouble),
            TypeNum::LongDouble => Some(TypeNum::CLongDouble),
            _ => None,
        }
    }

    /// The float type of the parts of this complex type.
    pub const fn real_part(self) -> Option<TypeNum> {
        match self {
            TypeNum::CFloat => Some(TypeNum::Float),
            TypeNum::CDouble => Some(TypeNum::Double),
            TypeNum::CLongDouble => Some(TypeNum::LongDouble),
            _ => None,
        }
    }

    /// Name of the scalar type (`np.float64.__name__`). User-defined types have names of their
    /// own.
    pub const fn scalar_name(self) -> &'static str {
        match self {
            TypeNum::Bool => "bool",
            TypeNum::Byte => "int8",
            TypeNum::UByte => "uint8",
            TypeNum::Short => "int16",
            TypeNum::UShort => "uint16",
            TypeNum::Int => {
                if LONG_IS_64 {
                    "int32"
                } else {
                    "intc"
                }
            }
            TypeNum::UInt => {
                if LONG_IS_64 {
                    "uint32"
                } else {
                    "uintc"
                }
            }
            TypeNum::Long => {
                if LONG_IS_64 {
                    "int64"
                } else {
                    "int32"
                }
            }
            TypeNum::ULong => {
                if LONG_IS_64 {
                    "uint64"
                } else {
                    "uint32"
                }
            }
            TypeNum::LongLong => {
                if LONG_IS_64 {
                    "longlong"
                } else {
                    "int64"
                }
            }
            TypeNum::ULongLong => {
                if LONG_IS_64 {
                    "ulonglong"
                } else {
                    "uint64"
                }
            }
            TypeNum::Half => "float16",
            TypeNum::Float => "float32",
            TypeNum::Double => "float64",
            TypeNum::LongDouble => "longdouble",
            TypeNum::CFloat => "complex64",
            TypeNum::CDouble => "complex128",
            TypeNum::CLongDouble => "clongdouble",
            TypeNum::Object => "object_",
            TypeNum::String => "bytes_",
            TypeNum::Unicode => "str_",
            TypeNum::Void => "void",
            TypeNum::Datetime => "datetime64",
            TypeNum::Timedelta => "timedelta64",
            TypeNum::VString => "str",
            TypeNum::User(_) => "generic",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn numbers_and_chars_round_trip() {
        for t in TypeNum::ALL {
            assert_eq!(TypeNum::from_number(t.number()), Some(t));
            assert_eq!(TypeNum::ALL[t.index().unwrap()], t);
            assert_eq!(TypeNum::from_char(t.char()), Some(t));
        }
        assert_eq!(TypeNum::VString.number(), 2056);
        assert_eq!(TypeNum::from_number(24), None);
        assert_eq!(TypeNum::from_number(-1), None);
    }
}
