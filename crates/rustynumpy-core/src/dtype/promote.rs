//! What several dtypes have in common.
//!
//! Ported from `multiarray/common_dtype.c`, `multiarray/abstractdtypes.c`, the
//! promotion parts of `multiarray/convert_datatype.c`, the `common_dtype` and
//! `common_instance` slots of `multiarray/dtypemeta.c`, and `_promote_fields` of
//! `_core/_internal.py`.

use super::castinfo::{can_cast_safely, cast_to_class};
use super::typenum::LONG_IS_64;
use super::{
    DType, DatetimeMeta, Detail, Field, ItemFlags, StructBuilder, Title, TypeNum, requested_class,
};
use crate::error::{Error, Result};
use rnp_datetime::meta::{TimeType, datetime_type_promotion};
use rnp_format::pyrepr::repr_str;
use smallvec::SmallVec;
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
    /// The type number of [`DTypeClass::default_dtype`].
    #[inline]
    pub const fn default_num(self) -> TypeNum {
        match self {
            DTypeClass::Num(num) => num,
            DTypeClass::PyInt => TypeNum::INTP,
            DTypeClass::PyFloat => TypeNum::Double,
            DTypeClass::PyComplex => TypeNum::CDouble,
        }
    }

    /// The dtype a class stands for when nothing else decides
    /// (`NPY_DT_CALL_default_descr`).
    pub fn default_dtype(self) -> DType {
        match self.default_num() {
            TypeNum::String => DType::bytes(1),
            TypeNum::Unicode => DType::unicode(1),
            // The size `np.array([], "V")` always had, that of the float64 it is
            // made from.
            TypeNum::Void => DType::void(8),
            num => DType::builtin(num),
        }
    }

    /// `str()` of the class, as error messages show it: `<class 'numpy.dtypes.Float64DType'>`.
    pub fn repr(self) -> ClassRepr {
        ClassRepr(self)
    }
}

/// The name of the class without its module, `Float64DType`. For user-defined classes it is the
/// whole name.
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
                TypeNum::Int if LONG_IS_64 => "Int32DType",
                TypeNum::UInt if LONG_IS_64 => "UInt32DType",
                TypeNum::Long if LONG_IS_64 => "Int64DType",
                TypeNum::ULong if LONG_IS_64 => "UInt64DType",
                TypeNum::LongLong if LONG_IS_64 => "LongLongDType",
                TypeNum::ULongLong if LONG_IS_64 => "ULongLongDType",
                TypeNum::Int => "IntDType",
                TypeNum::UInt => "UIntDType",
                TypeNum::Long => "Int32DType",
                TypeNum::ULong => "UInt32DType",
                TypeNum::LongLong => "Int64DType",
                TypeNum::ULongLong => "UInt64DType",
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
                TypeNum::User(user) => user.class().name(),
            },
        };
        f.write_str(name)
    }
}

/// See [`DTypeClass::repr`].
pub struct ClassRepr(DTypeClass);

impl fmt::Display for ClassRepr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            DTypeClass::Num(TypeNum::User(user)) => write!(f, "<class '{}'>", user.class().name()),
            class => write!(f, "<class '{}.dtypes.{class}'>", crate::package::name()),
        }
    }
}

const N: usize = TypeNum::NTYPES_LEGACY;

/// `_npy_scalar_kinds_table`
const fn scalar_kind(kind: u8) -> Option<usize> {
    match kind {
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

/// `i` does not come after `j`.
fn compute_promotion(i: TypeNum, j: TypeNum) -> Option<TypeNum> {
    if i.is_object() || j.is_object() {
        return Some(TypeNum::Object);
    }
    if i.is_flexible() || i.is_datetime() || j.is_flexible() {
        // These need a look at the instances.
        return None;
    }
    // This makes a timedelta of it and an integer.
    if i == j || can_cast_safely(i, j) {
        return Some(j);
    }
    if can_cast_safely(j, i) {
        return Some(i);
    }
    // Neither holds the other: climb until some type holds both.
    let (ki, kj) = (scalar_kind(i.kind())?, scalar_kind(j.kind())?);
    let (kind, k) = if ki > kj { (ki, i) } else { (kj, j) };
    first_common(i, j, kind, next_larger(k))
}

/// The first type that both can be cast to safely, from `candidate` upwards. This is a type of
/// `kind`, or missing if there is no larger one of that kind.
fn first_common(
    a: TypeNum,
    b: TypeNum,
    mut kind: usize,
    mut candidate: Option<TypeNum>,
) -> Option<TypeNum> {
    loop {
        let num = match candidate {
            Some(num) => num,
            None => {
                kind += 1;
                *SMALLEST_OF_KIND.get(kind)?
            }
        };
        if can_cast_safely(a, num) && can_cast_safely(b, num) {
            return Some(num);
        }
        candidate = next_larger(num);
    }
}

/// The smallest type for the values of two types if at least one of them is user-defined and
/// neither can be cast to the other. Both need to have the kind of a number.
pub(super) fn smallest_common(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    let kind = |num: TypeNum| {
        let kind = scalar_kind(DType::builtin_ref(num).kind());
        kind.filter(|&kind| SMALLEST_OF_KIND[kind] != TypeNum::Object)
    };
    let kind = kind(a)?.max(kind(b)?);
    first_common(a, b, kind, Some(SMALLEST_OF_KIND[kind]))
}

/// The type both numeric types can be safely cast to. `None` for pairs that
/// depend on dtype parameters or cannot be combined.
pub fn common_typenum(a: TypeNum, b: TypeNum) -> Option<TypeNum> {
    *PROMOTION.get(a.index()?)?.get(b.index()?)?
}

/// The DType's own answer to what it has in common with `other`
/// (`NPY_DT_CALL_common_dtype`), or `None` for `NotImplemented`, in which case the
/// other one is asked. Numbers and text are ordered such that the more general
/// type knows the answer.
fn common_dtype(class: DTypeClass, other: DTypeClass) -> Option<DTypeClass> {
    use DTypeClass::*;
    let num = match class {
        Num(TypeNum::User(user)) => return user.class().common_dtype(TypeNum::User(user), other),
        Num(num) => num,
        // The Python scalars: only among each other, and with types that have to
        // give way.
        PyInt => {
            return match other {
                Num(TypeNum::Bool) => Some(Num(TypeNum::INTP)),
                Num(n) => ask_legacy(n, &[TypeNum::UINT8, TypeNum::INT8, TypeNum::INTP]),
                _ => None,
            };
        }
        PyFloat => {
            return match other {
                Num(n) if n.is_bool() || n.is_integer() => Some(Num(TypeNum::Double)),
                Num(n) => ask_legacy(n, &[TypeNum::Half, TypeNum::Double]),
                PyInt => Some(PyFloat),
                _ => None,
            };
        }
        PyComplex => {
            return match other {
                Num(n) if n.is_bool() || n.is_integer() => Some(Num(TypeNum::CDouble)),
                Num(n) => ask_legacy(n, &[TypeNum::CFloat, TypeNum::CDouble]),
                PyInt | PyFloat => Some(PyComplex),
                _ => None,
            };
        }
    };
    match (num, other) {
        (TypeNum::Object, _) => Some(class),
        // Not bytes, although they can be cast.
        (TypeNum::VString, _) => (other == Num(TypeNum::Unicode)).then_some(class),
        (TypeNum::Unicode, Num(TypeNum::String)) => Some(class),
        (TypeNum::Unicode | TypeNum::String, Num(n)) if n.is_numeric() => Some(class),
        (TypeNum::Unicode | TypeNum::String, _) => None,
        // `np.add` relies on this for a datetime and a timedelta.
        (TypeNum::Datetime, Num(TypeNum::Timedelta)) => Some(class),
        (_, PyComplex) if num.is_complex() => Some(class),
        (_, PyComplex) => num.to_complex().map(Num),
        (_, PyFloat) => num.is_inexact().then_some(class),
        (_, PyInt) => (num.is_number() || num == TypeNum::Timedelta).then_some(class),
        // The larger type number decides, which is right for half as well.
        (_, Num(n)) if n > num => None,
        (_, Num(n)) => common_typenum(num, n).map(Num),
    }
}

/// User-defined types of the old kind do not know about Python's scalars. They are asked for
/// what they have in common with types that could hold the scalar, one after the other.
fn ask_legacy(num: TypeNum, stand_ins: &[TypeNum]) -> Option<DTypeClass> {
    if !num.is_user() || !num.is_legacy() {
        return None;
    }
    let mut stand_ins = stand_ins.iter();
    stand_ins.find_map(|&other| common_dtype(DTypeClass::Num(num), DTypeClass::Num(other)))
}

/// `PyArray_CommonDType`: promotes two classes.
pub fn common_class(a: DTypeClass, b: DTypeClass) -> Result<DTypeClass> {
    if a == b {
        return Ok(a);
    }
    common_dtype(a, b).or_else(|| common_dtype(b, a)).ok_or_else(|| {
        Error::promotion(format!(
            "The DTypes {} and {} do not have a common DType. For example they cannot be stored in \
             a single array unless the dtype is `object`.",
            a.repr(),
            b.repr()
        ))
    })
}

/// `reduce_dtypes_to_most_knowledgeable`: moves the class that is likely to know
/// all others to the front, and removes those that make no difference. Returns
/// what the first two have in common, if one of them told.
fn reduce_to_most_knowledgeable(mut classes: &mut [Option<DTypeClass>]) -> Option<DTypeClass> {
    loop {
        let length = classes.len();
        let mut result = None;
        for low in 0..length / 2 {
            let high = length - 1 - low;
            let (Some(a), Some(b)) = (classes[low], classes[high]) else {
                unreachable!("only classes that are not looked at again are removed")
            };
            result = if a == b { Some(a) } else { common_dtype(a, b) };
            match result {
                None => classes.swap(low, high),
                Some(common) if common == a => classes[high] = None,
                Some(_) => {}
            }
        }
        if length == 2 {
            return result;
        }
        classes = &mut classes[..length - length / 2];
    }
}

/// `PyArray_PromoteDTypeSequence`: promotes many classes so that the result does
/// not depend on their order, even where promoting them one after another would.
pub fn promote_classes(classes: &[DTypeClass]) -> Result<DTypeClass> {
    match classes {
        [] => return Err(Error::type_("at least one type needed to promote")),
        [single] => return Ok(*single),
        _ => {}
    }
    let mut sorted: SmallVec<[Option<DTypeClass>; 16]> =
        classes.iter().copied().map(Some).collect();
    let mut result = reduce_to_most_knowledgeable(&mut sorted);
    let main = sorted[0].expect("the first class is never removed");
    // The first two are taken care of if there is a result.
    let start = if result.is_some() { 2 } else { 1 };
    for &class in sorted[start..].iter().flatten() {
        let promotion = common_dtype(main, class).ok_or_else(|| {
            let all: Vec<String> = classes.iter().map(|class| class.repr().to_string()).collect();
            Error::promotion(format!(
                "The DType {} could not be promoted by {}. This means that no common DType exists for \
                 the given inputs. For example they cannot be stored in a single array unless the \
                 dtype is `object`. The full list of DTypes is: ({})",
                class.repr(),
                main.repr(),
                all.join(", ")
            ))
        })?;
        result = Some(match result {
            None => promotion,
            Some(result) => common_class(result, promotion)?,
        });
    }
    Ok(result.unwrap_or(main))
}

/// `np.promote_types` (`PyArray_PromoteTypes`)
pub fn promote_types(a: &DType, b: &DType) -> Result<DType> {
    if a.ptr_eq(b) && !a.is_swapped() && a.num().is_legacy() && a.num() != TypeNum::Void {
        return Ok(a.clone());
    }
    let class = common_class(DTypeClass::Num(a.num()), DTypeClass::Num(b.num()))?;
    let DTypeClass::Num(num) = class else {
        return Ok(class.default_dtype());
    };
    if !is_parametric(num) {
        return Ok(DType::builtin(num));
    }
    common_instance(&cast_to_class(a, num)?, &cast_to_class(b, num)?)
}

/// Whether the class has more than one instance (`NPY_DT_is_parametric`), byte
/// orders aside.
pub(super) fn is_parametric(num: TypeNum) -> bool {
    match num {
        TypeNum::User(user) => user.class().is_parametric(),
        num => !num.is_numeric() && !num.is_object(),
    }
}

/// The `common_instance` slots: the instance that fits values of two instances of
/// the same parametric class.
fn common_instance(a: &DType, b: &DType) -> Result<DType> {
    match a.num() {
        TypeNum::String | TypeNum::Unicode => Ok(if a.itemsize() >= b.itemsize() {
            a.to_native()
        } else {
            b.to_native()
        }),
        TypeNum::VString => crate::vstring::common_instance(a, b),
        TypeNum::Void => common_void(a, b),
        TypeNum::User(user) => user.class().common_instance(a, b),
        _ => {
            let time = |dtype: &DType| {
                let meta = dtype
                    .datetime_meta()
                    .unwrap_or(DatetimeMeta::GENERIC)
                    .into();
                if dtype.num() == TypeNum::Datetime {
                    TimeType::datetime(meta)
                } else {
                    TimeType::timedelta(meta)
                }
            };
            let common = datetime_type_promotion(&time(a), &time(b))?;
            Ok(DType::builtin(a.num()).with_datetime_meta(common.meta.into()))
        }
    }
}

/// `void_common_instance`
fn common_void(a: &DType, b: &DType) -> Result<DType> {
    if a.ptr_eq(b) && a.has_subarray() {
        return Ok(a.to_native());
    }
    // Promotion assembles a new storage dtype. Check before descending.
    a.check_storage()?;
    b.check_storage()?;
    match (a.detail(), b.detail()) {
        (Detail::Struct { fields: x }, Detail::Struct { fields: y }) => promote_fields(a, x, b, y),
        (
            Detail::Subarray { base: x, shape },
            Detail::Subarray {
                base: y,
                shape: other_shape,
            },
        ) => {
            if shape != other_shape {
                return Err(Error::promotion(
                    "invalid type promotion with subarray datatypes (shape mismatch).",
                ));
            }
            let base = promote_types(x, y)?;
            if a.ptr_eq(b) && base.ptr_eq(x) {
                return Ok(a.clone());
            }
            // NumPy keeps the size of the first one whatever the new base is.
            a.with_subarray_base(base, shape).checked()
        }
        (Detail::Struct { .. } | Detail::Subarray { .. }, _)
        | (_, Detail::Struct { .. } | Detail::Subarray { .. }) => Err(Error::promotion(
            "invalid type promotion with structured datatype(s).",
        )),
        _ if a.itemsize() != b.itemsize() => Err(Error::promotion(
            "Invalid type promotion with void datatypes of different lengths. Use the `np.bytes_` \
             datatype instead to pad the shorter value with trailing zero bytes.",
        )),
        _ => Ok(a.clone()),
    }
}

/// `_promote_fields`: field by field, which have to have the same names and titles
/// in the same order.
fn promote_fields(a: &DType, x: &[Field], b: &DType, y: &[Field]) -> Result<DType> {
    if x.len() != y.len() || x.iter().zip(y).any(|(x, y)| x.name != y.name) {
        return Err(Error::promotion(format!(
            "field names `{}` and `{}` mismatch.",
            names_repr(x),
            names_repr(y)
        )));
    }
    let same_title = |x: &Field, y: &Field| match (&x.title, &y.title) {
        (None, None) => true,
        (Some(Title::Str(x)), Some(Title::Str(y))) => x == y,
        (Some(Title::Foreign(x)), Some(Title::Foreign(y))) => x == y,
        _ => false,
    };
    let is_aligned = |dtype: &DType| dtype.flags().contains(ItemFlags::ALIGNED_STRUCT);
    let mut unchanged = a.ptr_eq(b);
    let mut builder = StructBuilder::new(is_aligned(a) || is_aligned(b));
    for (x, y) in x.iter().zip(y) {
        let dtype = promote_types(&x.dtype, &y.dtype)?;
        unchanged &= dtype.ptr_eq(&x.dtype);
        if !same_title(x, y) {
            return Err(Error::promotion(format!(
                "field titles of field '{}' mismatch",
                x.name
            )));
        }
        // _promote_fields reconstructs a list of fields. In this form a
        // renamed empty field acquires its title or a generated name.
        let name = if x.name.is_empty() {
            builder.next_name(&x.name, x.title.as_ref())?
        } else {
            x.name.clone()
        };
        builder.push(name, x.title.clone(), dtype)?;
    }
    let result = builder.finish()?;
    // The identity is kept where possible, and with it the metadata.
    if unchanged && result.itemsize() == a.itemsize() {
        for (old, new) in x.iter().zip(result.any_fields().unwrap_or_default()) {
            // NumPy looks up each original key to compare offsets.
            if old.name != new.name {
                return Err(Error::key(old.name.to_string()));
            }
            if old.offset != new.offset {
                return Ok(result);
            }
        }
        return Ok(a.clone());
    }
    Ok(result)
}

/// `repr(dtype.names)`
fn names_repr(fields: &[Field]) -> String {
    match fields {
        [field] => format!("({},)", repr_str(&field.name)),
        _ => format!(
            "({})",
            fields
                .iter()
                .map(|f| repr_str(&f.name))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// `PyArray_CastToDTypeAndPromoteDescriptors`: the instance of a class that fits
/// the values of all `dtypes`, of which there has to be at least one.
pub fn promote_to_class<'a>(
    dtypes: impl IntoIterator<Item = &'a DType>,
    class: TypeNum,
) -> Result<DType> {
    let mut dtypes = dtypes.into_iter();
    let first = dtypes
        .next()
        .ok_or_else(|| Error::type_("at least one type needed to promote"))?;
    let result = cast_to_class(first, class)?;
    if !is_parametric(class) {
        // The array converter keeps the first descriptor, including byte
        // order and metadata, until a second descriptor needs promotion.
        return Ok(if dtypes.next().is_none() {
            result
        } else {
            DType::builtin(class)
        });
    }
    dtypes.try_fold(result, |result, dtype| {
        common_instance(&result, &cast_to_class(dtype, class)?)
    })
}

/// `np.result_type` (`PyArray_ResultType`). NumPy puts dtypes before arrays, which
/// can make a difference for which error is raised.
pub fn result_type(ops: &[OpType]) -> Result<DType> {
    match ops {
        [] => {
            return Err(Error::type_(
                "no arrays or types available to calculate result type",
            ));
        }
        [OpType::Concrete(dtype)] => return Ok(dtype.to_native()),
        [scalar] => return Ok(scalar.class().default_dtype()),
        _ => {}
    }
    let classes: SmallVec<[DTypeClass; 16]> = ops.iter().map(OpType::class).collect();
    let class = promote_classes(&classes)?;
    let num = match class {
        DTypeClass::Num(num) if is_parametric(num) => num,
        _ => return Ok(class.default_dtype()),
    };
    let mut dtypes = ops
        .iter()
        .filter_map(|op| match op {
            OpType::Concrete(dtype) => Some(dtype),
            _ => None,
        })
        .peekable();
    if dtypes.peek().is_none() {
        Ok(class.default_dtype())
    } else {
        promote_to_class(dtypes, num)
    }
}

/// `PyArray_FindConcatenationDescriptor`: the dtype of arrays joined together, with
/// the `dtype` argument if there was one. `arrays` must not be empty.
pub fn concatenation_dtype(arrays: &[OpType], requested: Option<&DType>) -> Result<DType> {
    let Some(requested) = requested else {
        return result_type(arrays);
    };
    let Some(class) = requested_class(requested) else {
        if requested.has_subarray() {
            return Err(Error::type_(format!(
                "The dtype `{requested:?}` is not a valid dtype for concatenation since it is a \
                 subarray dtype (the subarray dimensions would be added as array dimensions)."
            )));
        }
        return Ok(requested.clone());
    };
    let dtypes: SmallVec<[DType; 8]> = arrays
        .iter()
        .map(|op| match op {
            OpType::Concrete(dtype) => dtype.clone(),
            scalar => scalar.class().default_dtype(),
        })
        .collect();
    promote_to_class(&dtypes, class)
}

/// `npy_find_descr_for_scalar`: the dtype a Python scalar is given next to an
/// operand of another class. `original` is the dtype it has on its own.
pub fn dtype_for_scalar(original: &DType, scalar: DTypeClass, operand: DTypeClass) -> DType {
    let own_class = DTypeClass::Num(original.num());
    if own_class == operand {
        return original.clone();
    }
    match common_class(scalar, operand) {
        Ok(common) if common != own_class => common.default_dtype(),
        // Without a common class the scalar's own dtype may still do.
        _ => original.clone(),
    }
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
        assert_eq!(p(Int, UInt), TypeNum::INT64);
        assert_eq!(p(LongLong, ULongLong), Double);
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
        assert_eq!(
            r(&[DType::builtin(Float).into(), OpType::PyComplex]),
            CFloat
        );
        assert_eq!(
            r(&[DType::builtin(Bool).into(), OpType::PyInt]),
            TypeNum::INTP
        );
        assert_eq!(r(&[OpType::PyInt, OpType::PyFloat]), Double);
    }

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    fn promote(a: &str, b: &str) -> std::string::String {
        match promote_types(&dt(a), &dt(b)) {
            Ok(dtype) => dtype.typestr(),
            Err(error) => error.message().to_string(),
        }
    }

    #[test]
    fn parametric_promotion() {
        for (a, b, expected) in [
            ("S5", "i4", "|S11"),
            ("S5", ">U3", "<U5"),
            (">U3", "U2", "<U3"),
            ("?", "m8[s]", "<m8[s]"),
            ("M8[s]", "m8[ns]", "<M8[ns]"),
            ("m8[s]", "m8[3h]", "<m8[s]"),
            ("M8", "M8[us]", "<M8[us]"),
            ("V3", "V3", "|V3"),
            ("U3", "O", "|O"),
            (
                "m8[Y]",
                "m8[s]",
                "Cannot get a common metadata divisor for Numpy datetime metadata [Y] and [s] because \
                 they have incompatible nonlinear base time units.",
            ),
            (
                "u8",
                "m8[s]",
                "The DTypes <class 'numpy.dtypes.UInt64DType'> and <class 'numpy.dtypes.TimeDelta64DType'> \
                 do not have a common DType. For example they cannot be stored in a single array unless the \
                 dtype is `object`.",
            ),
            (
                "V3",
                "V4",
                "Invalid type promotion with void datatypes of different lengths. Use the `np.bytes_` \
                 datatype instead to pad the shorter value with trailing zero bytes.",
            ),
        ] {
            assert_eq!(promote(a, b), expected);
        }
    }

    #[test]
    fn structs_and_subarrays() {
        let list = |fields: &[(&str, &str)], align| {
            DType::structured(
                fields.iter().map(|&(name, format)| (name, dt(format))),
                align,
            )
            .unwrap()
        };
        let plain = list(&[("a", "i4"), ("b", "f4")], false);
        let other = list(&[("a", "i8"), ("b", ">i2")], true);
        let common = promote_types(&plain, &other).unwrap();
        assert_eq!(common, list(&[("a", "i8"), ("b", "f4")], true));
        assert!(common.flags().contains(ItemFlags::ALIGNED_STRUCT));
        assert!(promote_types(&plain, &plain).unwrap().ptr_eq(&plain));
        // On its own it gets canonicalised, which gives a new instance.
        assert!(!result_type(&[plain.clone().into()]).unwrap().ptr_eq(&plain));
        let error = |a: &DType, b: &DType| promote_types(a, b).unwrap_err().message().to_string();
        assert_eq!(
            error(&plain, &list(&[("b", "i4"), ("a", "f4")], false)),
            "field names `('a', 'b')` and `('b', 'a')` mismatch."
        );
        assert_eq!(
            error(&plain, &list(&[("a", "i4")], false)),
            "field names `('a', 'b')` and `('a',)` mismatch."
        );
        assert_eq!(
            error(&plain, &DType::void(8)),
            "invalid type promotion with structured datatype(s)."
        );
        let block = |text, shape: &[isize]| DType::subarray(dt(text), shape).unwrap();
        assert_eq!(
            promote_types(&block("i4", &[2]), &block("f4", &[2])).unwrap(),
            block("f8", &[2])
        );
        assert_eq!(
            error(&block("i4", &[2]), &block("i4", &[1, 2])),
            "invalid type promotion with subarray datatypes (shape mismatch)."
        );
    }

    #[test]
    fn many_types() {
        let r = |ops: &[OpType]| match result_type(ops) {
            Ok(dtype) => dtype.typestr(),
            Err(error) => error.message().to_string(),
        };
        // One after another this would be float32, or float64.
        assert_eq!(
            r(&[dt("u1").into(), dt("i1").into(), dt("e").into()]),
            "<f2"
        );
        assert_eq!(
            r(&[dt("i1").into(), dt("e").into(), dt("u1").into()]),
            "<f2"
        );
        assert_eq!(r(&[dt(">m8[s]").into(), OpType::PyInt]), ">m8[s]");
        assert_eq!(
            r(&[
                dt("S2").into(),
                dt("i1").into(),
                dt("U1").into(),
                dt("f4").into()
            ]),
            "<U32"
        );
        assert_eq!(
            r(&[OpType::PyInt, dt("S3").into()]),
            "The DType <class 'numpy.dtypes._PyLongDType'> could not be promoted by <class \
             'numpy.dtypes.BytesDType'>. This means that no common DType exists for the given inputs. For \
             example they cannot be stored in a single array unless the dtype is `object`. The full list of \
             DTypes is: (<class 'numpy.dtypes._PyLongDType'>, <class 'numpy.dtypes.BytesDType'>)"
        );
        assert_eq!(
            r(&[]),
            "no arrays or types available to calculate result type"
        );
    }

    #[test]
    fn a_single_descriptor_keeps_its_byte_order() {
        let float = dt(">f4");
        let class = float.num();
        assert_eq!(promote_to_class([&float], class).unwrap(), float);
        assert_eq!(
            promote_to_class([&float, &float], class).unwrap(),
            float.to_native()
        );
        assert_eq!(
            promote_to_class([&dt("i4")], class).unwrap(),
            DType::builtin(class)
        );
    }

    #[test]
    fn joining_arrays() {
        let arrays = [OpType::Concrete(dt("i4")), dt("S3").into(), OpType::PyFloat];
        let join = |requested| match concatenation_dtype(&arrays, Some(&dt(requested))) {
            Ok(dtype) => dtype.typestr(),
            Err(error) => error.message().to_string(),
        };
        assert_eq!(join("S"), "|S32");
        assert_eq!(join("U5"), "<U5");
        assert_eq!(join(">i2"), ">i2");
        assert_eq!(concatenation_dtype(&arrays[..2], None).unwrap(), dt("S11"));
        let block = DType::subarray(dt("i4"), &[2]).unwrap();
        assert_eq!(
            concatenation_dtype(&arrays, Some(&block))
                .unwrap_err()
                .message(),
            "The dtype `dtype(('<i4', (2,)))` is not a valid dtype for concatenation since it is a \
             subarray dtype (the subarray dimensions would be added as array dimensions)."
        );
    }
}
