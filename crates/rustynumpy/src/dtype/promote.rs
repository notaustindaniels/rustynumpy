//! Casting safety and type promotion.
//!
//! Ported from `can_cast_table.h`, `legacy_dtype_implementation.c`,
//! `common_dtype.c`, `abstractdtypes.c` and `convert_datatype.c`.

use super::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use std::fmt;
use std::sync::LazyLock;

/// A DType class: a type number, or the class of a Python scalar whose precision
/// adapts to its partner (NEP 50).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum DTypeClass {
    Num(TypeNum),
    PyInt,
    PyFloat,
    PyComplex,
}

/// One operand of a promotion.
#[derive(Clone, Debug)]
pub enum OpType {
    Concrete(DType),
    /// A Python `int`, `float` or `complex`, which does not force its own precision.
    PyInt,
    PyFloat,
    PyComplex,
}

impl OpType {
    pub fn class(&self) -> DTypeClass {
        match self {
            OpType::Concrete(d) => DTypeClass::Num(d.num()),
            OpType::PyInt => DTypeClass::PyInt,
            OpType::PyFloat => DTypeClass::PyFloat,
            OpType::PyComplex => DTypeClass::PyComplex,
        }
    }
}

impl From<DType> for OpType {
    fn from(d: DType) -> OpType {
        OpType::Concrete(d)
    }
}

impl DTypeClass {
    /// The dtype a class stands for when nothing else decides.
    pub fn default_dtype(self) -> DType {
        DType::builtin(match self {
            DTypeClass::Num(num) => num,
            DTypeClass::PyInt => TypeNum::INTP,
            DTypeClass::PyFloat => TypeNum::Double,
            DTypeClass::PyComplex => TypeNum::CDouble,
        })
    }
}

impl fmt::Display for DTypeClass {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            DTypeClass::PyInt => "_PyLongDType",
            DTypeClass::PyFloat => "_PyFloatDType",
            DTypeClass::PyComplex => "_PyComplexDType",
            DTypeClass::Num(num) => match num {
                TypeNum::Bool => "BoolDType",
                TypeNum::Byte => "Int8DType",
                TypeNum::UByte => "UInt8DType",
                TypeNum::Short => "Int16DType",
                TypeNum::UShort => "UInt16DType",
                TypeNum::Int => "Int32DType",
                TypeNum::UInt => "UInt32DType",
                TypeNum::Long => "Int64DType",
                TypeNum::ULong => "UInt64DType",
                TypeNum::LongLong => "LongLongDType",
                TypeNum::ULongLong => "ULongLongDType",
                TypeNum::Half => "Float16DType",
                TypeNum::Float => "Float32DType",
                TypeNum::Double => "Float64DType",
                TypeNum::LongDouble => "LongDoubleDType",
                TypeNum::CFloat => "Complex64DType",
                TypeNum::CDouble => "Complex128DType",
                TypeNum::CLongDouble => "CLongDoubleDType",
                TypeNum::Object => "ObjectDType",
                TypeNum::String => "BytesDType",
                TypeNum::Unicode => "StrDType",
                TypeNum::Void => "VoidDType",
                TypeNum::Datetime => "DateTime64DType",
                TypeNum::Timedelta => "TimeDelta64DType",
                TypeNum::VString => "StringDType",
            },
        };
        f.write_str(name)
    }
}

const N: usize = TypeNum::NTYPES_LEGACY;

/// `_npy_can_cast_safely_table`: safety between types regardless of any
/// instance parameters.
pub const fn can_cast_safely(from: TypeNum, to: TypeNum) -> bool {
    use TypeNum::*;
    if matches!(from, VString) || matches!(to, VString) {
        return matches!((from, to), (VString, VString | Object));
    }
    // Sizes of the real part, since complex types follow their parts.
    const fn part(t: TypeNum) -> usize {
        if t.is_complex() { t.itemsize() / 2 } else { t.itemsize() }
    }
    let (f, t) = (part(from), part(to));
    let to_float = f < t || (f == t && f >= 8);
    match (from.kind(), to.kind()) {
        (_, b'O') => true,
        // Bool goes anywhere but datetime, which has no zero.
        (b'b', k) => k != b'M',
        (b'i' | b'u' | b'f' | b'c', b'S' | b'U' | b'V') => true,
        (b'i', b'i') | (b'u', b'u') => f <= t,
        (b'u', b'i') => f < t,
        (b'i' | b'u', b'f' | b'c') => to_float,
        (b'i', b'm') => f <= 8,
        (b'u', b'm') => f < 8,
        (b'f', b'f') | (b'c', b'c') => f <= t,
        // Half is the exception that has no complex type of its own size.
        (b'f', b'c') => f <= t,
        (b'S', b'S' | b'U' | b'V') => true,
        (b'U', b'U' | b'V') => true,
        (b'V', b'V') => true,
        (b'M', b'S' | b'U' | b'V' | b'M') => true,
        (b'm', b'S' | b'U' | b'V' | b'm') => true,
        _ => false,
    }
}

/// `_npy_scalar_kinds_table`
const fn scalar_kind(t: TypeNum) -> Option<usize> {
    match t.kind() {
        b'b' => Some(0),
        b'u' => Some(1),
        b'i' => Some(2),
        b'f' => Some(3),
        b'c' => Some(4),
        b'O' => Some(5),
        _ => None,
    }
}

/// `_npy_next_larger_type_table`
const fn next_larger(t: TypeNum) -> Option<TypeNum> {
    use TypeNum::*;
    Some(match t {
        Byte => Short,
        Short => Int,
        Int => Long,
        Long => LongLong,
        UByte => UShort,
        UShort => UInt,
        UInt => ULong,
        ULong => ULongLong,
        Half => Float,
        Float => Double,
        Double => LongDouble,
        CFloat => CDouble,
        CDouble => CLongDouble,
        _ => return None,
    })
}

/// `_npy_smallest_type_of_kind_table`
const SMALLEST_OF_KIND: [TypeNum; 6] = [
    TypeNum::Bool,
    TypeNum::UByte,
    TypeNum::Byte,
    TypeNum::Half,
    TypeNum::CFloat,
    TypeNum::Object,
];

/// `_npy_type_promotion_table`
static PROMOTION: LazyLock<[[Option<TypeNum>; N]; N]> = LazyLock::new(|| {
    let mut table = [[None; N]; N];
    for i in 0..N {
        for j in i..N {
            let p = compute_promotion(TypeNum::ALL[i], TypeNum::ALL[j]);
            table[i][j] = p;
            table[j][i] = p;
        }
    }
    table
});

fn compute_promotion(i: TypeNum, j: TypeNum) -> Option<TypeNum> {
    let contents = |t: TypeNum| t.is_flexible() || t.is_datetime();
    if contents(i) || contents(j) {
        // These need a look at the instances, except that object absorbs all.
        return (i.is_object() || j.is_object()).then_some(TypeNum::Object);
    }
    if i == j || can_cast_safely(i, j) {
        return Some(j);
    }
    if can_cast_safely(j, i) {
        return Some(i);
    }
    // Neither holds the other: climb until some type holds both.
    let (ki, kj) = (scalar_kind(i)?, scalar_kind(j)?);
    let (mut kind, mut k) = if ki > kj { (ki, i) } else { (kj, j) };
    loop {
        k = match next_larger(k) {
            Some(larger) => larger,
            None => {
                kind += 1;
                *SMALLEST_OF_KIND.get(kind)?
            }
        };
        if can_cast_safely(i, k) && can_cast_safely(j, k) {
            return Some(k);
        }
    }
}

/// The type both numeric types can be safely cast to. `None` for pairs that
/// depend on dtype parameters or cannot be combined.
pub fn common_typenum(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    if a == TypeNum::VString || b == TypeNum::VString {
        return None;
    }
    PROMOTION[a as usize][b as usize]
}

/// `PyArray_CommonDType`: promotes two classes.
pub fn common_class(a: DTypeClass, b: DTypeClass) -> Result<DTypeClass> {
    use DTypeClass::*;
    if a == b {
        return Ok(a);
    }
    let no_common = || {
        Error::promotion(format!(
            "The DTypes <class 'numpy.dtypes.{a}'> and <class 'numpy.dtypes.{b}'> do not have a \
             common DType. For example they cannot be stored in a single array unless the dtype \
             is `object`."
        ))
    };
    Ok(match (a, b) {
        (Num(x), Num(y)) => {
            if let Some(num) = common_typenum(x, y) {
                return Ok(Num(num));
            }
            match (x, y) {
                (TypeNum::VString, TypeNum::Object) | (TypeNum::Object, TypeNum::VString) => {
                    Num(TypeNum::Object)
                }
                (TypeNum::VString, s) | (s, TypeNum::VString) if s.is_string() => {
                    Num(TypeNum::VString)
                }
                (TypeNum::String, TypeNum::Unicode) | (TypeNum::Unicode, TypeNum::String) => {
                    Num(TypeNum::Unicode)
                }
                // Numbers become text.
                (s, n) | (n, s) if s.is_string() && n.is_numeric() => Num(s),
                // Integers count timedelta units; datetime absorbs timedelta.
                (TypeNum::Timedelta, n) | (n, TypeNum::Timedelta)
                    if n.is_bool() || n.is_integer() =>
                {
                    Num(TypeNum::Timedelta)
                }
                (TypeNum::Datetime, TypeNum::Timedelta)
                | (TypeNum::Timedelta, TypeNum::Datetime) => Num(TypeNum::Datetime),
                _ => return Err(no_common()),
            }
        }
        (PyInt, PyFloat) | (PyFloat, PyInt) => PyFloat,
        (PyComplex, _) | (_, PyComplex) if !matches!((a, b), (Num(_), _) | (_, Num(_))) => PyComplex,
        (Num(n), py) | (py, Num(n)) => match (py, n.kind()) {
            (_, b'O') => Num(TypeNum::Object),
            (PyInt, b'b') => Num(TypeNum::INTP),
            (PyInt, b'i' | b'u' | b'f' | b'c' | b'm') => Num(n),
            (PyFloat, b'b' | b'i' | b'u') => Num(TypeNum::Double),
            (PyFloat, b'f' | b'c') => Num(n),
            (PyComplex, b'b' | b'i' | b'u') => Num(TypeNum::CDouble),
            (PyComplex, b'f') => Num(n.to_complex().expect("floats have a complex type")),
            (PyComplex, b'c') => Num(n),
            (_, b'S' | b'U') => Num(n),
            _ => return Err(no_common()),
        },
        _ => return Err(no_common()),
    })
}

/// `PyArray_PromoteDTypeSequence`: promotes many classes so that the result does
/// not depend on their order.
pub fn promote_classes(classes: &[DTypeClass]) -> Result<DTypeClass> {
    // Folding in order of decreasing generality gives the "most knowledgeable"
    // class first, as the original's pairwise reduction does.
    let rank = |c: &DTypeClass| match c {
        DTypeClass::Num(n) => match n.kind() {
            b'O' => 0,
            b'T' => 1,
            b'U' => 2,
            b'S' => 3,
            b'V' => 4,
            b'M' => 5,
            b'm' => 6,
            b'c' => 7,
            b'f' => 8,
            b'i' => 9,
            b'u' => 10,
            _ => 11,
        },
        DTypeClass::PyComplex => 12,
        DTypeClass::PyFloat => 13,
        DTypeClass::PyInt => 14,
    };
    let mut sorted = classes.to_vec();
    sorted.sort_by_key(rank);
    let (&first, rest) =
        sorted.split_first().ok_or_else(|| Error::value("at least one array or dtype is required"))?;
    rest.iter().try_fold(first, |acc, &c| common_class(acc, c))
}

/// How safe the cast between two dtype instances is, or `None` when NumPy has
/// no such cast (`PyArray_GetCastInfo`).
pub fn cast_safety(from: &DType, to: &DType) -> Option<Casting> {
    if from.ptr_eq(to) || from.equiv(to) {
        return Some(Casting::No);
    }
    let (f, t) = (from.num(), to.num());
    if f.is_numeric() && t.is_numeric() {
        if from.kind() == to.kind() && from.itemsize() == to.itemsize() {
            // Same representation, so only the byte order can differ.
            return Some(Casting::Equiv);
        }
        return Some(numeric_cast_safety(f, t));
    }
    Some(match (from.kind(), to.kind()) {
        (_, b'O') => Casting::Safe,
        (b'O', _) => Casting::Unsafe,
        (b'S', b'S') | (b'U', b'U') => {
            if from.itemsize() == to.itemsize() {
                Casting::Equiv
            } else if from.itemsize() < to.itemsize() {
                Casting::Safe
            } else {
                Casting::SameKind
            }
        }
        (b'S', b'U') => {
            if from.itemsize() * 4 <= to.itemsize() { Casting::Safe } else { Casting::SameKind }
        }
        (a, b) if a == b && from.itemsize() == to.itemsize() && from.datetime_meta() == to.datetime_meta() => {
            Casting::Equiv
        }
        _ if can_cast_safely(f, t) => Casting::Safe,
        _ => Casting::Unsafe,
    })
}

/// `PyArray_CanCastSafely` / same-kind rule for bool and number types
/// (`add_numeric_cast`).
pub fn numeric_cast_safety(from: TypeNum, to: TypeNum) -> Casting {
    if can_cast_safely(from, to) {
        return Casting::Safe;
    }
    // NPY_SCALARKIND ordering decides what counts as the same kind.
    match (scalar_kind(from), scalar_kind(to)) {
        (Some(f), Some(t)) if f <= t => Casting::SameKind,
        _ => Casting::Unsafe,
    }
}

/// `PyArray_CanCastTypeTo`
pub fn can_cast_types(from: &DType, to: &DType, casting: Casting) -> bool {
    cast_safety(from, to).is_some_and(|safety| safety.permitted_by(casting))
}

/// `np.promote_types`
pub fn promote_types(a: &DType, b: &DType) -> Result<DType> {
    if a.ptr_eq(b) && a.is_native() {
        return Ok(a.clone());
    }
    let class = common_class(DTypeClass::Num(a.num()), DTypeClass::Num(b.num()))?;
    common_instance(class, &[a, b])
}

/// Finds the instance of `class` that fits all `dtypes`
/// (`PyArray_CastToDTypeAndPromoteDescriptors`).
fn common_instance(class: DTypeClass, dtypes: &[&DType]) -> Result<DType> {
    let num = match class {
        DTypeClass::Num(num) => num,
        other => return Ok(other.default_dtype()),
    };
    if num.is_numeric() || num.is_object() {
        return Ok(DType::builtin(num));
    }
    if num.is_string() {
        let chars = dtypes.iter().map(|d| string_length_for(d)).max().unwrap_or(0);
        return Ok(if num == TypeNum::String { DType::bytes(chars) } else { DType::unicode(chars) });
    }
    let mut candidates = dtypes.iter().filter(|d| d.num() == num);
    let first = candidates.next().map(|d| d.to_native()).unwrap_or_else(|| DType::builtin(num));
    if candidates.all(|d| **d == first || d.to_native() == first) {
        return Ok(first);
    }
    Err(Error::type_("invalid type promotion with structured datatype(s)."))
}

/// How many characters the text form of any value of a dtype can take.
fn string_length_for(d: &DType) -> usize {
    use TypeNum::*;
    match d.num() {
        String => d.itemsize(),
        Unicode => d.itemsize() / 4,
        Bool => 5,
        num if num.is_integer() => {
            let digits = match num.itemsize() {
                1 => 3,
                2 => 5,
                4 => 10,
                _ => 20,
            };
            digits + (num.is_signed() || num.itemsize() == 8 && num.is_unsigned()) as usize
                - (num.itemsize() == 8 && num.is_unsigned()) as usize
        }
        num if num.is_float() => 32,
        num if num.is_complex() => 64,
        _ => d.itemsize(),
    }
}

/// `np.result_type` for dtypes and Python scalars.
pub fn result_type(ops: &[OpType]) -> Result<DType> {
    if let [OpType::Concrete(d)] = ops {
        return Ok(d.to_native());
    }
    let classes: Vec<DTypeClass> = ops.iter().map(OpType::class).collect();
    let class = promote_classes(&classes)?;
    let concrete: Vec<&DType> = ops
        .iter()
        .filter_map(|op| match op {
            OpType::Concrete(d) => Some(d),
            _ => None,
        })
        .collect();
    common_instance(class, &concrete)
}

#[cfg(test)]
mod tests {
    use super::*;
    use TypeNum::*;

    #[test]
    fn numeric_promotion() {
        let p = |a, b| common_typenum(a, b).unwrap();
        assert_eq!(p(Bool, Byte), Byte);
        assert_eq!(p(Byte, UByte), Short);
        assert_eq!(p(Int, UInt), Long);
        assert_eq!(p(Long, ULong), Double);
        assert_eq!(p(Int, Float), Double);
        assert_eq!(p(Short, Float), Float);
        assert_eq!(p(UByte, Half), Half);
        assert_eq!(p(Short, Half), Float);
        assert_eq!(p(Float, CFloat), CFloat);
        assert_eq!(p(Double, CFloat), CDouble);
        assert_eq!(p(Long, Object), Object);
        assert_eq!(p(Long, LongLong), LongLong);
    }

    #[test]
    fn python_scalars_are_weak() {
        let r = |ops: &[OpType]| result_type(ops).unwrap().num();
        assert_eq!(r(&[DType::builtin(Byte).into(), OpType::PyInt]), Byte);
        assert_eq!(r(&[DType::builtin(Half).into(), OpType::PyFloat]), Half);
        assert_eq!(r(&[DType::builtin(Byte).into(), OpType::PyFloat]), Double);
        assert_eq!(r(&[DType::builtin(Float).into(), OpType::PyComplex]), CFloat);
        assert_eq!(r(&[DType::builtin(Bool).into(), OpType::PyInt]), TypeNum::INTP);
        assert_eq!(r(&[OpType::PyInt, OpType::PyFloat]), Double);
    }

    #[test]
    fn same_kind_rule() {
        let c = |a: TypeNum, b: TypeNum, k| can_cast_types(&a.into(), &b.into(), k);
        assert!(c(Double, Float, Casting::SameKind));
        assert!(!c(Double, Float, Casting::Safe));
        assert!(!c(Double, Long, Casting::SameKind));
        assert!(c(UInt, Int, Casting::SameKind));
        assert!(!c(Int, UInt, Casting::SameKind));
        assert!(c(CDouble, Bool, Casting::Unsafe));
    }
}
