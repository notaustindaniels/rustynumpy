//! The hierarchy of scalar types and names of dtypes (`_core/numerictypes.py`,
//! `_core/_type_aliases.py`).

use std::fmt;
use std::str::FromStr;

use super::python_repr;
use crate::dtype::{DType, DTypeClass, ScalarType, TypeNum};
use crate::error::{Error, Result};
use crate::object;
use crate::{bail, err};

/// Scalar types without elements of their own. They only group others, as in
/// `np.issubdtype(dtype, np.integer)`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AbstractType {
    /// Every NumPy scalar.
    Generic,
    Number,
    /// `timedelta64` included.
    Integer,
    /// `timedelta64` included.
    SignedInteger,
    UnsignedInteger,
    /// Real and complex floating point.
    Inexact,
    Floating,
    ComplexFloating,
    /// Types with a length: strings and `void`.
    Flexible,
    /// Fixed-size strings.
    Character,
}

impl AbstractType {
    pub const ALL: [AbstractType; 10] = {
        use AbstractType::*;
        [
            Generic,
            Number,
            Integer,
            SignedInteger,
            UnsignedInteger,
            Inexact,
            Floating,
            ComplexFloating,
            Flexible,
            Character,
        ]
    };

    /// The next more general type, `None` for `generic`.
    pub const fn parent(self) -> Option<AbstractType> {
        use AbstractType::*;
        Some(match self {
            Generic => return None,
            Number | Flexible => Generic,
            Integer | Inexact => Number,
            SignedInteger | UnsignedInteger => Integer,
            Floating | ComplexFloating => Inexact,
            Character => Flexible,
        })
    }
    /// `issubclass(self, other)`; every type is a subclass of itself.
    pub fn is_subclass(self, other: AbstractType) -> bool {
        std::iter::successors(Some(self), |t| t.parent()).any(|t| t == other)
    }
    /// Name in the `numpy` namespace.
    pub const fn name(self) -> &'static str {
        use AbstractType::*;
        match self {
            Generic => "generic",
            Number => "number",
            Integer => "integer",
            SignedInteger => "signedinteger",
            UnsignedInteger => "unsignedinteger",
            Inexact => "inexact",
            Floating => "floating",
            ComplexFloating => "complexfloating",
            Flexible => "flexible",
            Character => "character",
        }
    }
    /// The group a builtin scalar type directly belongs to. `StringDType` has none: its
    /// scalars are Python strings.
    pub const fn of(num: TypeNum) -> Option<AbstractType> {
        use AbstractType::*;
        Some(match num {
            TypeNum::VString => return None,
            TypeNum::String | TypeNum::Unicode => Character,
            TypeNum::Void => Flexible,
            TypeNum::TimeDelta => SignedInteger,
            _ if num.is_signed() => SignedInteger,
            _ if num.is_unsigned() => UnsignedInteger,
            _ if num.is_float() => Floating,
            _ if num.is_complex() => ComplexFloating,
            _ => Generic,
        })
    }
}

/// `repr` of the type.
impl fmt::Display for AbstractType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<class 'numpy.{}'>", self.name())
    }
}

/// Argument of [`issubdtype`]: a scalar type, either abstract or that of a dtype.
#[derive(Clone, Debug)]
pub enum ScalarClass {
    Abstract(AbstractType),
    /// The scalar type of this dtype (`dtype.type`).
    Of(DType),
}

impl From<AbstractType> for ScalarClass {
    fn from(t: AbstractType) -> ScalarClass {
        ScalarClass::Abstract(t)
    }
}
impl From<DType> for ScalarClass {
    fn from(dtype: DType) -> ScalarClass {
        ScalarClass::Of(dtype)
    }
}
impl From<&DType> for ScalarClass {
    fn from(dtype: &DType) -> ScalarClass {
        ScalarClass::Of(dtype.clone())
    }
}
impl From<TypeNum> for ScalarClass {
    fn from(num: TypeNum) -> ScalarClass {
        ScalarClass::Of(num.into())
    }
}

/// Is the first scalar type the second one or a kind of it (`np.issubdtype`)?
///
/// Only types count: byte order, lengths and units do not matter, and `long` is not
/// `longlong`.
pub fn issubdtype(a: impl Into<ScalarClass>, b: impl Into<ScalarClass>) -> bool {
    match (a.into(), b.into()) {
        (ScalarClass::Abstract(a), ScalarClass::Abstract(b)) => a.is_subclass(b),
        (ScalarClass::Abstract(_), ScalarClass::Of(_)) => false,
        (ScalarClass::Of(a), ScalarClass::Abstract(b)) => {
            AbstractType::of(a.num()).is_some_and(|a| a.is_subclass(b))
        }
        (ScalarClass::Of(a), ScalarClass::Of(b)) => match (a.scalar_type(), b.scalar_type()) {
            (
                Some(ScalarType::Other { class: a, .. }),
                Some(ScalarType::Other { class: b, .. }),
            ) => object::same_metadata(a, b),
            (a, Some(ScalarType::Record)) => matches!(a, Some(ScalarType::Record)),
            (_, Some(ScalarType::Other { .. })) => false,
            // `str_` derives from `str`, the scalar type of `StringDType`.
            _ => {
                a.class() == b.class() || (a.num(), b.num()) == (TypeNum::Unicode, TypeNum::VString)
            }
        },
    }
}

/// What [`isdtype`] looks for. Parses from the names NumPy uses, such as
/// `"signed integer"`.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum DTypeKind {
    /// `"bool"`
    Bool,
    /// `"signed integer"`, without `timedelta64`
    SignedInteger,
    /// `"unsigned integer"`
    UnsignedInteger,
    /// `"integral"`: signed and unsigned integers
    Integral,
    /// `"real floating"`
    RealFloating,
    /// `"complex floating"`
    ComplexFloating,
    /// `"numeric"`: all numbers but bool
    Numeric,
    /// The scalar type of this dtype.
    DType(DType),
    /// NumPy accepts abstract types, but no dtype matches them.
    Abstract(AbstractType),
}

impl From<DType> for DTypeKind {
    fn from(dtype: DType) -> DTypeKind {
        DTypeKind::DType(dtype)
    }
}
impl From<&DType> for DTypeKind {
    fn from(dtype: &DType) -> DTypeKind {
        DTypeKind::DType(dtype.clone())
    }
}
impl From<TypeNum> for DTypeKind {
    fn from(num: TypeNum) -> DTypeKind {
        DTypeKind::DType(num.into())
    }
}
impl From<AbstractType> for DTypeKind {
    fn from(t: AbstractType) -> DTypeKind {
        DTypeKind::Abstract(t)
    }
}

impl FromStr for DTypeKind {
    type Err = Error;
    fn from_str(name: &str) -> Result<DTypeKind> {
        Ok(match name {
            "bool" => DTypeKind::Bool,
            "signed integer" => DTypeKind::SignedInteger,
            "unsigned integer" => DTypeKind::UnsignedInteger,
            "integral" => DTypeKind::Integral,
            "real floating" => DTypeKind::RealFloating,
            "complex floating" => DTypeKind::ComplexFloating,
            "numeric" => DTypeKind::Numeric,
            _ => bail!(
                Value,
                "kind argument is a string, but {} is not a known kind name.",
                python_repr(name)
            ),
        })
    }
}

/// Is `dtype` of one of the given kinds (`np.isdtype`)?
///
/// Byte order, lengths and units are ignored. Record dtypes and dtypes defined outside of
/// NumPy are a `TypeError`.
pub fn isdtype(dtype: &DType, kinds: &[DTypeKind]) -> Result<bool> {
    if !has_numpy_scalars(dtype) {
        bail!(Type, "dtype argument must be a NumPy dtype, but it is a {}.", dtype.class());
    }
    let num = dtype.num();
    let mut found = false;
    for kind in kinds {
        found |= match kind {
            DTypeKind::Bool => num.is_bool(),
            DTypeKind::SignedInteger => num.is_signed(),
            DTypeKind::UnsignedInteger => num.is_unsigned(),
            DTypeKind::Integral => num.is_integer(),
            DTypeKind::RealFloating => num.is_float(),
            DTypeKind::ComplexFloating => num.is_complex(),
            DTypeKind::Numeric => num.is_number() && !num.is_bool(),
            DTypeKind::Abstract(_) => false,
            DTypeKind::DType(kind) if has_numpy_scalars(kind) => kind.num() == num,
            DTypeKind::DType(kind) => bail!(
                Type,
                "kind argument must be comprised of NumPy dtypes or strings only, but is a {}.",
                kind.class()
            ),
        };
    }
    Ok(found)
}

/// Is `dtype.type` the one that belongs to a builtin type number?
fn has_numpy_scalars(dtype: &DType) -> bool {
    dtype.scalar_type().is_none() && matches!(dtype.class(), DTypeClass::Concrete(_))
}

/// Does the dtype have a scalar type other than `object_` (`issctype`)?
pub fn issctype(dtype: &DType) -> bool {
    dtype.num() != TypeNum::Object
}

/// Type character of the scalar type of `dtype` (`sctype2char`). Only knows the types of
/// [`SCALAR_TYPES`], others are a `KeyError`.
pub fn sctype2char(dtype: &DType) -> Result<char> {
    match dtype.class() {
        _ if dtype.is_record() => Err(err!(Key, "<class 'numpy.record'>")),
        DTypeClass::Concrete(TypeNum::VString) => Err(err!(Key, "<class 'str'>")),
        DTypeClass::Concrete(num) if dtype.scalar_type().is_none() => Ok(num.char()),
        class => Err(err!(Key, "{class}")),
    }
}

/// Every name of a builtin scalar type (`np.sctypeDict`), in NumPy's order.
///
/// `longdouble` has 64 bits, so there is no `float128`, and `float64` is `double`.
pub const SCTYPE_DICT: [(&str, TypeNum); 49] = {
    use TypeNum::*;
    [
        ("bool", Bool),
        ("float16", Half),
        ("float32", Float),
        ("float64", Double),
        ("longdouble", LongDouble),
        ("complex64", CFloat),
        ("complex128", CDouble),
        ("clongdouble", CLongDouble),
        ("bytes_", String),
        ("str_", Unicode),
        ("void", Void),
        ("object_", Object),
        ("datetime64", DateTime),
        ("timedelta64", TimeDelta),
        ("int8", Byte),
        ("byte", Byte),
        ("uint8", UByte),
        ("ubyte", UByte),
        ("int16", Short),
        ("short", Short),
        ("uint16", UShort),
        ("ushort", UShort),
        ("int32", Int),
        ("intc", Int),
        ("uint32", UInt),
        ("uintc", UInt),
        ("int64", Long),
        ("long", Long),
        ("uint64", ULong),
        ("ulong", ULong),
        ("longlong", LongLong),
        ("ulonglong", ULongLong),
        ("intp", Long),
        ("uintp", ULong),
        ("double", Double),
        ("cdouble", CDouble),
        ("single", Float),
        ("csingle", CFloat),
        ("half", Half),
        ("bool_", Bool),
        ("int_", Long),
        ("uint", ULong),
        ("float", Double),
        ("complex", CDouble),
        ("object", Object),
        ("bytes", String),
        ("int", Long),
        ("str", Unicode),
        ("unicode", Unicode),
    ]
};

/// Type characters by group (`np.typecodes`).
pub const TYPECODES: [(&str, &str); 9] = [
    ("Character", "c"),
    ("Integer", "bhilqnp"),
    ("UnsignedInteger", "BHILQNP"),
    ("Float", "efdg"),
    ("Complex", "FDG"),
    ("AllInteger", "bBhHiIlLqQnNpP"),
    ("AllFloat", "efdgFDG"),
    ("Datetime", "Mm"),
    ("All", "?bhilqnpBHILQNPefdgFDGSUVOMm"),
];

/// Number types by group and size (`np._core.sctypes`, without its rest group `others`).
pub const SCTYPES: [(&str, &[TypeNum]); 4] = {
    use TypeNum::*;
    [
        ("int", &[Byte, Short, Int, Long, LongLong]),
        ("uint", &[UByte, UShort, UInt, ULong, ULongLong]),
        ("float", &[Half, Float, Double, LongDouble]),
        ("complex", &[CFloat, CDouble, CLongDouble]),
    ]
};

/// The Python types at the start of `np.ScalarType`.
pub const PYTHON_SCALAR_TYPES: [&str; 7] =
    ["int", "float", "complex", "bool", "bytes", "str", "memoryview"];

/// All builtin scalar types, sorted by kind and size: the rest of `np.ScalarType`.
pub const SCALAR_TYPES: [TypeNum; 24] = {
    use TypeNum::*;
    [
        Bool,
        CFloat,
        CDouble,
        CLongDouble,
        Half,
        Float,
        Double,
        LongDouble,
        Byte,
        Short,
        Int,
        Long,
        LongLong,
        DateTime,
        TimeDelta,
        Object,
        String,
        Unicode,
        UByte,
        UShort,
        UInt,
        ULong,
        ULongLong,
        Void,
    ]
};
