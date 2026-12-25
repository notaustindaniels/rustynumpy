//! The builtin type numbers and their static properties.

use std::fmt;

/// Builtin dtype classes, numbered like NumPy's `NPY_TYPES`.
///
/// The C integer model is always LP64 (`long` is 64 bits) and `longdouble` is
/// an alias of `double` with its own type number, exactly like NumPy built with
/// MSVC or on macOS/arm64.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
#[non_exhaustive]
pub enum TypeNum {
    Bool = 0,
    Byte = 1,
    UByte = 2,
    Short = 3,
    UShort = 4,
    Int = 5,
    UInt = 6,
    Long = 7,
    ULong = 8,
    LongLong = 9,
    ULongLong = 10,
    Float = 11,
    Double = 12,
    LongDouble = 13,
    CFloat = 14,
    CDouble = 15,
    CLongDouble = 16,
    Object = 17,
    String = 18,
    Unicode = 19,
    Void = 20,
    DateTime = 21,
    TimeDelta = 22,
    Half = 23,
    /// `StringDType` (`NPY_VSTRING`, number 2056 in NumPy).
    VString = 24,
    /// A dtype registered at run time; see [`UserDType`](super::UserDType).
    User = 25,
}

use TypeNum::*;

/// All legacy type numbers in numeric order (everything but `VString` and
/// `User`).
pub const LEGACY_TYPES: [TypeNum; 24] = [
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
    DateTime,
    TimeDelta,
    Half,
];

impl TypeNum {
    /// The number NumPy reports as `dtype.num`; -1 for `User`, whose numbers
    /// [`DType::type_number`](super::DType::type_number) knows.
    pub const fn num(self) -> i32 {
        match self {
            VString => 2056,
            User => -1,
            t => t as i32,
        }
    }

    pub const fn from_num(num: i32) -> Option<TypeNum> {
        match num {
            0..=23 => Some(LEGACY_TYPES[num as usize]),
            2056 => Some(VString),
            _ => None,
        }
    }

    /// `dtype.char`.
    pub const fn char(self) -> char {
        match self {
            Bool => '?',
            Byte => 'b',
            UByte => 'B',
            Short => 'h',
            UShort => 'H',
            Int => 'i',
            UInt => 'I',
            Long => 'l',
            ULong => 'L',
            LongLong => 'q',
            ULongLong => 'Q',
            Half => 'e',
            Float => 'f',
            Double => 'd',
            LongDouble => 'g',
            CFloat => 'F',
            CDouble => 'D',
            CLongDouble => 'G',
            Object => 'O',
            String => 'S',
            Unicode => 'U',
            Void => 'V',
            DateTime => 'M',
            TimeDelta => 'm',
            VString => 'T',
            User => 'V',
        }
    }

    /// Inverse of [`TypeNum::char`]; also accepts `p`/`P` (intp/uintp) and `c`.
    pub const fn from_char(c: char) -> Option<TypeNum> {
        Some(match c {
            '?' => Bool,
            'b' => Byte,
            'B' => UByte,
            'h' => Short,
            'H' => UShort,
            'i' => Int,
            'I' => UInt,
            'l' | 'p' | 'n' => Long,
            'L' | 'P' | 'N' => ULong,
            'q' => LongLong,
            'Q' => ULongLong,
            'e' => Half,
            'f' => Float,
            'd' => Double,
            'g' => LongDouble,
            'F' => CFloat,
            'D' => CDouble,
            'G' => CLongDouble,
            'O' => Object,
            'S' | 'c' => String,
            'U' => Unicode,
            'V' => Void,
            'M' => DateTime,
            'm' => TimeDelta,
            'T' => VString,
            _ => return None,
        })
    }

    /// `dtype.kind`.
    pub const fn kind(self) -> char {
        match self {
            Bool => 'b',
            Byte | Short | Int | Long | LongLong => 'i',
            UByte | UShort | UInt | ULong | ULongLong => 'u',
            Half | Float | Double | LongDouble => 'f',
            CFloat | CDouble | CLongDouble => 'c',
            Object => 'O',
            String => 'S',
            Unicode => 'U',
            Void => 'V',
            DateTime => 'M',
            TimeDelta => 'm',
            VString => 'T',
            User => 'V',
        }
    }

    /// Element size in bytes; 0 for types whose size is a parameter.
    pub const fn itemsize(self) -> usize {
        match self {
            Bool | Byte | UByte => 1,
            Short | UShort | Half => 2,
            Int | UInt | Float => 4,
            Long | ULong | LongLong | ULongLong | Double | LongDouble => 8,
            CFloat => 8,
            CDouble | CLongDouble => 16,
            Object | DateTime | TimeDelta => 8,
            VString => 16,
            String | Unicode | Void | User => 0,
        }
    }

    pub const fn alignment(self) -> usize {
        match self {
            CFloat => 4,
            CDouble | CLongDouble => 8,
            Unicode => 4,
            String | Void | User => 1,
            VString => 8,
            t => t.itemsize(),
        }
    }

    /// Canonical scalar type name (`dtype.name` without a size suffix).
    pub const fn name(self) -> &'static str {
        match self {
            Bool => "bool",
            Byte => "int8",
            UByte => "uint8",
            Short => "int16",
            UShort => "uint16",
            Int => "int32",
            UInt => "uint32",
            Long => "int64",
            ULong => "uint64",
            LongLong => "longlong",
            ULongLong => "ulonglong",
            Half => "float16",
            Float => "float32",
            Double => "float64",
            LongDouble => "longdouble",
            CFloat => "complex64",
            CDouble => "complex128",
            CLongDouble => "clongdouble",
            Object => "object",
            String => "bytes",
            Unicode => "str",
            Void => "void",
            DateTime => "datetime64",
            TimeDelta => "timedelta64",
            VString => "StringDType",
            User => "user",
        }
    }

    /// Name of the numeric C type in error messages, e.g. `ulong`.
    pub const fn c_name(self) -> &'static str {
        match self {
            Byte => "byte",
            UByte => "ubyte",
            Short => "short",
            UShort => "ushort",
            Int => "int",
            UInt => "uint",
            Long => "long",
            ULong => "ulong",
            LongLong => "longlong",
            ULongLong => "ulonglong",
            Half => "half",
            Float => "float",
            Double => "double",
            LongDouble => "longdouble",
            CFloat => "cfloat",
            CDouble => "cdouble",
            CLongDouble => "clongdouble",
            t => t.name(),
        }
    }

    /// Name of the Python class in `numpy.dtypes`, e.g. `Int64DType`.
    pub const fn class_name(self) -> &'static str {
        match self {
            Bool => "BoolDType",
            Byte => "Int8DType",
            UByte => "UInt8DType",
            Short => "Int16DType",
            UShort => "UInt16DType",
            Int => "Int32DType",
            UInt => "UInt32DType",
            Long => "Int64DType",
            ULong => "UInt64DType",
            LongLong => "LongLongDType",
            ULongLong => "ULongLongDType",
            Half => "Float16DType",
            Float => "Float32DType",
            Double => "Float64DType",
            LongDouble => "LongDoubleDType",
            CFloat => "Complex64DType",
            CDouble => "Complex128DType",
            CLongDouble => "CLongDoubleDType",
            Object => "ObjectDType",
            String => "BytesDType",
            Unicode => "StrDType",
            Void => "VoidDType",
            DateTime => "DateTime64DType",
            TimeDelta => "TimeDelta64DType",
            VString => "StringDType",
            User => "dtype",
        }
    }

    pub const fn is_bool(self) -> bool {
        matches!(self, Bool)
    }
    pub const fn is_signed(self) -> bool {
        matches!(self, Byte | Short | Int | Long | LongLong)
    }
    pub const fn is_unsigned(self) -> bool {
        matches!(self, UByte | UShort | UInt | ULong | ULongLong)
    }
    /// Signed or unsigned integer, not bool.
    pub const fn is_integer(self) -> bool {
        self.is_signed() || self.is_unsigned()
    }
    /// Real floating point.
    pub const fn is_float(self) -> bool {
        matches!(self, Half | Float | Double | LongDouble)
    }
    pub const fn is_complex(self) -> bool {
        matches!(self, CFloat | CDouble | CLongDouble)
    }
    /// Bool, integer, float or complex.
    pub const fn is_number(self) -> bool {
        self.is_bool() || self.is_integer() || self.is_float() || self.is_complex()
    }
    /// Datetime or timedelta.
    pub const fn is_datetime(self) -> bool {
        matches!(self, DateTime | TimeDelta)
    }
    /// Types whose item size is a parameter.
    pub const fn is_flexible(self) -> bool {
        matches!(self, String | Unicode | Void)
    }

    /// Dtypes that existed before NumPy 1.20 and take part in the old promotion
    /// and loop search rules: everything but `StringDType`.
    pub const fn is_legacy(self) -> bool {
        !matches!(self, VString)
    }

    /// Collapse type numbers that share a machine representation: `longlong`
    /// becomes `long`, `longdouble` becomes `double` and so on. Use this before
    /// matching on physical types.
    pub const fn canonical(self) -> TypeNum {
        match self {
            LongLong => Long,
            ULongLong => ULong,
            LongDouble => Double,
            CLongDouble => CDouble,
            t => t,
        }
    }

    /// Real type with the precision of this complex type (identity otherwise).
    pub const fn real_part(self) -> TypeNum {
        match self {
            CFloat => Float,
            CDouble => Double,
            CLongDouble => LongDouble,
            t => t,
        }
    }
}

impl fmt::Display for TypeNum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Run `$body` with the type alias `$T` bound to the Rust element type of a
/// numeric [`TypeNum`]; `$other` is evaluated for non-numeric types.
///
/// `LongLong`, `ULongLong`, `LongDouble` and `CLongDouble` map to the same Rust
/// types as `Long`, `ULong`, `Double` and `CDouble`.
#[macro_export]
macro_rules! with_number_type {
    ($num:expr, $T:ident => $body:expr, _ => $other:expr) => {{
        use $crate::dtype::TypeNum as __N;
        match $num {
            __N::Bool => {
                type $T = bool;
                $body
            }
            __N::Byte => {
                type $T = i8;
                $body
            }
            __N::UByte => {
                type $T = u8;
                $body
            }
            __N::Short => {
                type $T = i16;
                $body
            }
            __N::UShort => {
                type $T = u16;
                $body
            }
            __N::Int => {
                type $T = i32;
                $body
            }
            __N::UInt => {
                type $T = u32;
                $body
            }
            __N::Long | __N::LongLong => {
                type $T = i64;
                $body
            }
            __N::ULong | __N::ULongLong => {
                type $T = u64;
                $body
            }
            __N::Half => {
                type $T = $crate::element::f16;
                $body
            }
            __N::Float => {
                type $T = f32;
                $body
            }
            __N::Double | __N::LongDouble => {
                type $T = f64;
                $body
            }
            __N::CFloat => {
                type $T = $crate::element::c64;
                $body
            }
            __N::CDouble | __N::CLongDouble => {
                type $T = $crate::element::c128;
                $body
            }
            _ => $other,
        }
    }};
}

/// Like [`with_number_type!`] for signed and unsigned integers only.
#[macro_export]
macro_rules! with_integer_type {
    ($num:expr, $T:ident => $body:expr, _ => $other:expr) => {{
        use $crate::dtype::TypeNum as __N;
        match $num {
            __N::Byte => {
                type $T = i8;
                $body
            }
            __N::UByte => {
                type $T = u8;
                $body
            }
            __N::Short => {
                type $T = i16;
                $body
            }
            __N::UShort => {
                type $T = u16;
                $body
            }
            __N::Int => {
                type $T = i32;
                $body
            }
            __N::UInt => {
                type $T = u32;
                $body
            }
            __N::Long | __N::LongLong => {
                type $T = i64;
                $body
            }
            __N::ULong | __N::ULongLong => {
                type $T = u64;
                $body
            }
            _ => $other,
        }
    }};
}

/// Like [`with_number_type!`] for half, single and double precision floats.
#[macro_export]
macro_rules! with_float_type {
    ($num:expr, $T:ident => $body:expr, _ => $other:expr) => {{
        use $crate::dtype::TypeNum as __N;
        match $num {
            __N::Half => {
                type $T = $crate::element::f16;
                $body
            }
            __N::Float => {
                type $T = f32;
                $body
            }
            __N::Double | __N::LongDouble => {
                type $T = f64;
                $body
            }
            _ => $other,
        }
    }};
}
