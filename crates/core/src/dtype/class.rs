//! Dtype *classes*: a dtype without its parameters, `type(dtype)` in Python.
//!
//! Ufunc loops and casts are found by class. Byte order, string lengths and
//! datetime units belong to the instance ([`DType`]) and are settled afterwards.

use std::fmt;

use super::{DType, TypeNum, UserClass};

/// Class of a dtype or of a plain Python number.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DTypeClass {
    /// A builtin class, for example `numpy.dtypes.Int64DType`.
    Concrete(TypeNum),
    /// A class registered at run time.
    User(UserClass),
    /// A Python `int` that did not become an array yet: it adapts to the other
    /// operand (NEP 50).
    PyInt,
    /// A Python `float`; see [`DTypeClass::PyInt`].
    PyFloat,
    /// A Python `complex`; see [`DTypeClass::PyInt`].
    PyComplex,
}

impl DTypeClass {
    /// The builtin type number, if there is one.
    pub const fn type_num(self) -> Option<TypeNum> {
        match self {
            DTypeClass::Concrete(n) => Some(n),
            _ => None,
        }
    }
    /// Is this the class of a Python number?
    pub const fn is_weak(self) -> bool {
        matches!(self, DTypeClass::PyInt | DTypeClass::PyFloat | DTypeClass::PyComplex)
    }
    /// Does the class take part in the old promotion and loop search rules?
    pub fn is_legacy(self) -> bool {
        match self {
            DTypeClass::Concrete(n) => n.is_legacy(),
            DTypeClass::User(u) => u.get().is_legacy(),
            _ => true,
        }
    }
    /// Can instances differ in more than byte order?
    pub fn is_parametric(self) -> bool {
        match self {
            DTypeClass::Concrete(n) => n.is_flexible() || n.is_datetime() || n == TypeNum::VString,
            DTypeClass::User(u) => u.get().is_parametric(),
            _ => false,
        }
    }
    /// The dtype used when only the class is known. The parameters of flexible
    /// types are missing (`S0`), and Python numbers get their default dtype.
    pub fn default_dtype(self) -> DType {
        match self {
            DTypeClass::Concrete(n) => DType::builtin(n),
            DTypeClass::User(u) => u.get().default_dtype(u),
            DTypeClass::PyInt => DType::I64,
            DTypeClass::PyFloat => DType::F64,
            DTypeClass::PyComplex => DType::C128,
        }
    }
}

/// `repr(type(dtype))`, e.g. `<class 'numpy.dtypes.Int64DType'>`.
impl fmt::Display for DTypeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DTypeClass::Concrete(n) => n.class_name(),
            DTypeClass::User(u) => return write!(f, "<class '{}'>", u.get().class_name()),
            DTypeClass::PyInt => "_PyLongDType",
            DTypeClass::PyFloat => "_PyFloatDType",
            DTypeClass::PyComplex => "_PyComplexDType",
        };
        write!(f, "<class 'numpy.dtypes.{name}'>")
    }
}

impl From<TypeNum> for DTypeClass {
    fn from(num: TypeNum) -> DTypeClass {
        DTypeClass::Concrete(num)
    }
}
impl PartialEq<TypeNum> for DTypeClass {
    fn eq(&self, num: &TypeNum) -> bool {
        self.type_num() == Some(*num)
    }
}

/// A set of dtype classes, for ufunc promoters.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ClassPattern {
    /// Exactly this class.
    Is(DTypeClass),
    /// Every integer class and Python `int`, but not bool.
    AnyInteger,
    /// Every real floating point class and Python `float`.
    AnyFloat,
    /// Every complex class and Python `complex`.
    AnyComplex,
    /// Everything.
    Any,
}

impl ClassPattern {
    /// Is `class` in the set?
    pub fn matches(self, class: DTypeClass) -> bool {
        let num = class.type_num();
        match self {
            ClassPattern::Any => true,
            ClassPattern::Is(c) => c == class,
            ClassPattern::AnyInteger => {
                class == DTypeClass::PyInt || num.is_some_and(TypeNum::is_integer)
            }
            ClassPattern::AnyFloat => {
                class == DTypeClass::PyFloat || num.is_some_and(TypeNum::is_float)
            }
            ClassPattern::AnyComplex => {
                class == DTypeClass::PyComplex || num.is_some_and(TypeNum::is_complex)
            }
        }
    }
    /// Is every class of `self` in `other`, and not the other way round?
    pub fn is_narrower_than(self, other: ClassPattern) -> bool {
        match (self, other) {
            (a, b) if a == b => false,
            (_, ClassPattern::Any) => true,
            (ClassPattern::Is(c), b) => b.matches(c),
            _ => false,
        }
    }
}

impl From<DTypeClass> for ClassPattern {
    fn from(class: DTypeClass) -> ClassPattern {
        ClassPattern::Is(class)
    }
}
impl From<TypeNum> for ClassPattern {
    fn from(num: TypeNum) -> ClassPattern {
        ClassPattern::Is(num.into())
    }
}

/// A dtype argument that may be a class or an instance, e.g. an entry of a
/// ufunc's `signature=`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum TypeArg {
    Class(DTypeClass),
    Instance(DType),
}

impl TypeArg {
    pub fn class(&self) -> DTypeClass {
        match self {
            TypeArg::Class(c) => *c,
            TypeArg::Instance(d) => d.class(),
        }
    }
    pub fn instance(&self) -> Option<&DType> {
        match self {
            TypeArg::Class(_) => None,
            TypeArg::Instance(d) => Some(d),
        }
    }
}

/// `repr` of the class or dtype, as used in error messages.
impl fmt::Display for TypeArg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TypeArg::Class(c) => write!(f, "{c}"),
            TypeArg::Instance(d) => write!(f, "{d:?}"),
        }
    }
}
impl From<DTypeClass> for TypeArg {
    fn from(class: DTypeClass) -> TypeArg {
        TypeArg::Class(class)
    }
}
impl From<DType> for TypeArg {
    fn from(dtype: DType) -> TypeArg {
        TypeArg::Instance(dtype)
    }
}
