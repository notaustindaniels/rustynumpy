//! `np.promote_types`, `np.result_type`, `np.can_cast` and `np.min_scalar_type`
//! (`common_dtype.c`, `convert_datatype.c`, `multiarraymodule.c`).

use smallvec::SmallVec;

use super::super::{DType, DTypeClass, IntoDType, TypeArg, TypeNum};
use super::{cast_dtype_to_class, common_class, common_instance, promote_classes};
use crate::args::Casting;
use crate::array::NdArray;
use crate::cast::{cast_info, cast_info_to_class};
use crate::element::{c64, c128, f16};
use crate::error::{Error, Result};
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::scalar::Scalar;
use crate::{bail, err};

/// Smallest dtype to which both arguments can be cast safely (`np.promote_types`).
///
/// The result has native byte order, and structured results are laid out again. If both
/// arguments are the same dtype in native order it comes back unchanged, metadata included.
/// Without a common dtype this is a [`DTypePromotion`](crate::ErrorKind::DTypePromotion)
/// error.
pub fn promote_types(a: &DType, b: &DType) -> Result<DType> {
    if a.is_identical(b) && a.class().is_legacy() && !a.is_swapped() && a.num() != TypeNum::Void {
        return Ok(a.clone());
    }
    let class = common_class(a.class(), b.class())?;
    if !class.is_parametric() {
        return Ok(class.default_dtype());
    }
    let a = cast_dtype_to_class(a, class)?;
    let b = cast_dtype_to_class(b, class)?;
    common_instance(&a, &b)
}

/// Dtype of the given class for the elements of all `dtypes`
/// (`PyArray_CastToDTypeAndPromoteDescriptors`).
///
/// A single dtype that already is of that class is returned as it is.
pub fn promote_to_class(dtypes: &[DType], class: DTypeClass) -> Result<DType> {
    let (first, rest) = match dtypes {
        [] => bail!(Type, "at least one type needed to promote"),
        [first, rest @ ..] => (first, rest),
    };
    let mut result = cast_dtype_to_class(first, class)?;
    if !rest.is_empty() && !class.is_parametric() {
        return Ok(class.default_dtype());
    }
    for dtype in rest {
        result = common_instance(&result, &cast_dtype_to_class(dtype, class)?)?;
    }
    Ok(result)
}

/// One argument of [`result_type`], or the source of [`can_cast`].
///
/// `From` accepts what NumPy accepts: dtypes and their names, arrays and scalars (which count
/// with their dtype), and plain numbers. As for ufunc operands, `i32`, `i64`, `isize`,
/// `usize`, `f64` and `c128` values are numbers without a dtype.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ResultArg {
    DType(DType),
    /// Text for [`IntoDType`]. Mistakes in it are reported by the function it is passed to.
    Text(String),
    /// Dtype of an array.
    Array(DType),
    /// A number that adapts to the other arguments.
    Weak(WeakScalar),
}

impl From<DType> for ResultArg {
    fn from(dtype: DType) -> ResultArg {
        ResultArg::DType(dtype)
    }
}
impl From<&DType> for ResultArg {
    fn from(dtype: &DType) -> ResultArg {
        ResultArg::DType(dtype.clone())
    }
}
impl From<TypeNum> for ResultArg {
    fn from(num: TypeNum) -> ResultArg {
        ResultArg::DType(num.into())
    }
}
impl From<&str> for ResultArg {
    fn from(text: &str) -> ResultArg {
        ResultArg::Text(text.to_owned())
    }
}
impl From<&NdArray> for ResultArg {
    fn from(a: &NdArray) -> ResultArg {
        ResultArg::Array(a.dtype().clone())
    }
}
impl From<NdArray> for ResultArg {
    fn from(a: NdArray) -> ResultArg {
        (&a).into()
    }
}
impl From<&Operand> for ResultArg {
    fn from(operand: &Operand) -> ResultArg {
        match operand {
            Operand::Array(a) => a.into(),
            Operand::Weak(number) => ResultArg::Weak(number.clone()),
        }
    }
}
impl From<Operand> for ResultArg {
    fn from(operand: Operand) -> ResultArg {
        (&operand).into()
    }
}
impl From<&ResultArg> for ResultArg {
    fn from(arg: &ResultArg) -> ResultArg {
        arg.clone()
    }
}
macro_rules! via_operand {
    ($($t:ty),*) => {$(
        impl From<$t> for ResultArg {
            fn from(v: $t) -> ResultArg {
                Operand::from(v).into()
            }
        }
    )*};
}
via_operand!(WeakScalar, PyInt, Scalar, &Scalar);
via_operand!(bool, i8, u8, i16, u16, i32, u32, i64, u64, isize, usize, f16, f32, f64, c64, c128);

/// Dtype that results from combining arrays, dtypes and numbers (`np.result_type`).
///
/// Numbers without a dtype only decide between bool, integer, float and complex. All
/// arguments are promoted at once, so their order does not matter except in error messages.
pub fn result_type<A: Into<ResultArg>>(args: impl IntoIterator<Item = A>) -> Result<DType> {
    // Dtypes come before arrays. This order shows in error messages.
    let mut all: SmallVec<[(DTypeClass, Option<DType>); 8]> = SmallVec::new();
    let mut arrays: SmallVec<[(DTypeClass, Option<DType>); 8]> = SmallVec::new();
    let mut first_number = None;
    for arg in args {
        match arg.into() {
            ResultArg::DType(dtype) => all.push((dtype.class(), Some(dtype))),
            ResultArg::Text(text) => {
                let dtype = text.as_str().into_dtype()?;
                all.push((dtype.class(), Some(dtype)));
            }
            ResultArg::Array(dtype) => arrays.push((dtype.class(), Some(dtype))),
            ResultArg::Weak(number) => {
                arrays.push((number.class(), None));
                first_number.get_or_insert(number);
            }
        }
    }
    all.append(&mut arrays);
    match (&all[..], first_number) {
        ([], _) => bail!(Value, "at least one array or dtype is required"),
        ([(_, Some(dtype))], _) => return dtype.canonical(),
        ([_], Some(number)) => return Ok(number.discovered_dtype()),
        _ => {}
    }
    let classes: SmallVec<[DTypeClass; 8]> = all.iter().map(|(class, _)| *class).collect();
    let class = promote_classes(&classes)?;
    if !class.is_parametric() {
        return Ok(class.default_dtype());
    }
    let mut result: Option<DType> = None;
    for dtype in all.iter().filter_map(|(_, dtype)| dtype.as_ref()) {
        let dtype = cast_dtype_to_class(dtype, class)?;
        result = Some(match result {
            Some(result) => common_instance(&result, &dtype)?,
            None => dtype,
        });
    }
    Ok(result.unwrap_or_else(|| class.default_dtype()))
}

/// Dtype of the result of joining arrays (`PyArray_FindConcatenationDescriptor`): the
/// requested dtype, with the parameters the arrays need if only its class was given, or else
/// the promoted one.
///
/// An instance is taken as it is, even without a length or unit. NumPy takes `dtype="S"` and
/// `dtype="M8"` for classes, so callers have to pass these as [`TypeArg::Class`].
pub fn concatenation_dtype<A: Into<ResultArg>>(
    arrays: impl IntoIterator<Item = A>,
    requested: Option<&TypeArg>,
) -> Result<DType> {
    match requested {
        None => result_type(arrays),
        Some(TypeArg::Instance(dtype)) => {
            if dtype.subarray_parts().is_some() {
                bail!(
                    Type,
                    "The dtype `{dtype:?}` is not a valid dtype for concatenation since it is a \
                     subarray dtype (the subarray dimensions would be added as array dimensions)."
                );
            }
            Ok(dtype.clone())
        }
        Some(TypeArg::Class(class)) => {
            let dtypes = arrays.into_iter().map(|a| match a.into() {
                ResultArg::DType(dtype) | ResultArg::Array(dtype) => Ok(dtype),
                ResultArg::Text(text) => text.as_str().into_dtype(),
                ResultArg::Weak(number) => Ok(number.discovered_dtype()),
            });
            promote_to_class(&dtypes.collect::<Result<Vec<_>>>()?, *class)
        }
    }
}

/// May the values be cast under the given rule (`np.can_cast`)?
///
/// A target without a length (`"S"`, `"U"`, `"V"`) stands for any length. Numbers without a
/// dtype are refused with a `TypeError`: see [`can_cast_weak`]. The rule `same_value` depends
/// on the values, which are not looked at, and is a `ValueError`.
pub fn can_cast(from: impl Into<ResultArg>, to: impl IntoDType, casting: Casting) -> Result<bool> {
    let to = to.into_dtype()?;
    casting.reject_same_value()?;
    let from = match from.into() {
        ResultArg::DType(dtype) | ResultArg::Array(dtype) => dtype,
        ResultArg::Text(text) => text.as_str().into_dtype()?,
        ResultArg::Weak(_) => return Err(weak_cast_error()),
    };
    Ok(can_cast_dtypes(&from, &to, casting))
}

/// The `TypeError` of `np.can_cast` for a Python `int`, `float` or `complex`.
pub fn weak_cast_error() -> Error {
    err!(
        Type,
        "can_cast() does not support Python ints, floats, and complex because the result used to \
         depend on the value.\nThis change was part of adopting NEP 50, we may explicitly allow \
         them again in the future."
    )
}

/// [`can_cast`] for two dtypes and every rule, `same_value` included
/// (`PyArray_CanCastTypeTo`). Casts that do not exist, and those whose check fails, are not
/// allowed.
pub fn can_cast_dtypes(from: &DType, to: &DType, casting: Casting) -> bool {
    if stands_for_class(to) {
        return can_cast_to_class(from, to.class(), casting);
    }
    match cast_info(from, to) {
        Ok(Some(cast)) if casting.allows(&cast) => true,
        Ok(None) => false,
        Ok(_) | Err(_) => allows_class(from, to.class(), casting),
    }
}

/// Does the rule allow every cast from `from` to classes with parameters? Then nobody asks
/// which parameters the result needs, or whether they are supported.
fn allows_class(from: &DType, to: DTypeClass, casting: Casting) -> bool {
    match from.num() {
        TypeNum::Object => casting == Casting::Unsafe,
        TypeNum::VString if casting == Casting::SameKind => {
            to.type_num().is_some_and(|n| n.is_flexible() || n == TypeNum::Bool)
        }
        TypeNum::VString => casting == Casting::Unsafe,
        _ => false,
    }
}

/// Does the target of a cast leave its size open (`"S"`)? Empty subarrays are what they are.
fn stands_for_class(to: &DType) -> bool {
    to.is_unsized() && to.subarray_parts().is_none()
}

/// May `from` be cast to a dtype of the given class?
pub fn can_cast_to_class(from: &DType, to: DTypeClass, casting: Casting) -> bool {
    match cast_info_to_class(from, to) {
        Ok(Some(cast)) if casting.allows(&cast) => true,
        Ok(None) => false,
        Ok(_) | Err(_) => allows_class(from, to, casting),
    }
}

/// May a number without a dtype be cast to `to` (`can_cast_pyscalar_scalar_to`)? This is the
/// question for the operands of ufuncs. The value does not matter, only whether the number is
/// an integer, a float or complex.
pub fn can_cast_weak(number: DTypeClass, to: &DType, casting: Casting) -> bool {
    if stands_for_class(to) {
        return can_cast_to_class(&number.default_dtype(), to.class(), casting);
    }
    let anything = matches!(casting, Casting::Unsafe | Casting::SameValue);
    let num = to.num();
    if num.is_complex() {
        true
    } else if num.is_float() {
        number != DTypeClass::PyComplex || anything
    } else if num.is_integer() {
        number == DTypeClass::PyInt || anything
    } else {
        can_cast_dtypes(&weak_dtype_for(number, to.class()), to, casting)
    }
}

/// Dtype with which a number takes part in an operation that works on `class`
/// (`npy_find_descr_for_scalar` for a value that is not known): the default dtype of the
/// number unless both promote to something else.
pub fn weak_dtype_for(number: DTypeClass, class: DTypeClass) -> DType {
    let default = number.default_dtype();
    if default.class() == class {
        return default;
    }
    match common_class(number, class) {
        Ok(common) => common.default_dtype(),
        Err(_) => default,
    }
}

/// Smallest dtype that holds the value of a zero-dimensional numeric array
/// (`np.min_scalar_type`). Integers become unsigned if they can. Floats may lose precision but
/// do not overflow, and never become integers. Other arrays give their own dtype.
pub fn min_scalar_type(a: impl Into<Operand>) -> Result<DType> {
    let a = match a.into() {
        // An integer of more than 64 bits.
        Operand::Weak(number) if number.discovered_dtype().num() == TypeNum::Object => {
            return Ok(DType::OBJECT);
        }
        a => a.to_array()?,
    };
    if a.ndim() > 0 || !a.dtype().num().is_number() {
        return Ok(a.dtype().clone());
    }
    let num = a.dtype().num();
    let fits = |v: f64, limit: f64| v > -limit && v < limit;
    let small = match a.to_scalar()? {
        Scalar::I8(v) => min_int(v.into(), num),
        Scalar::I16(v) => min_int(v.into(), num),
        Scalar::I32(v) => min_int(v.into(), num),
        Scalar::I64(v) | Scalar::LongLong(v) => min_int(v.into(), num),
        Scalar::U16(v) => min_int(v.into(), num),
        Scalar::U32(v) => min_int(v.into(), num),
        Scalar::U64(v) | Scalar::ULongLong(v) => min_int(v.into(), num),
        Scalar::F32(v) => min_float(v.into(), num),
        Scalar::F64(v) | Scalar::LongDouble(v) => min_float(v, num),
        Scalar::C128(v) | Scalar::CLongDouble(v) => {
            if fits(v.re, 3.4e38) && fits(v.im, 3.4e38) {
                TypeNum::CFloat
            } else if fits(v.re, 1.7e308) && fits(v.im, 1.7e308) {
                TypeNum::CDouble
            } else {
                num
            }
        }
        // Nothing is smaller.
        _ => num,
    };
    Ok(DType::builtin(small))
}

fn min_int(v: i128, num: TypeNum) -> TypeNum {
    use TypeNum::*;
    let fits = |n: &TypeNum| {
        let bits = 8 * n.itemsize() as u32;
        if n.is_unsigned() { v >> bits == 0 } else { v >> (bits - 1) == -1 }
    };
    let candidates = if v >= 0 { [UByte, UShort, UInt] } else { [Byte, Short, Int] };
    candidates.into_iter().find(fits).unwrap_or(match num {
        // NumPy continues with the type number of `ulonglong` where a signed one was given.
        Long | LongLong if v >= 0 => ULongLong,
        _ => num,
    })
}

fn min_float(v: f64, num: TypeNum) -> TypeNum {
    let below = |limit: f64| v > -limit && v < limit;
    if below(65000.0) || !v.is_finite() {
        TypeNum::Half
    } else if num != TypeNum::Float && below(3.4e38) {
        TypeNum::Float
    } else if num == TypeNum::LongDouble && below(1.7e308) {
        TypeNum::Double
    } else {
        num
    }
}
