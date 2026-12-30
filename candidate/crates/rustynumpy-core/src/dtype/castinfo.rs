//! What a cast between two dtypes entails: how safe it is, and whether the
//! memory can be looked at with the other dtype instead.
//!
//! Ported from `multiarray/convert_datatype.c`: `PyArray_GetCastInfo` with the
//! `resolve_descriptors` functions of all casts, and what uses them. The ones
//! for datetimes are in `multiarray/datetime.c`, the ones for `StringDType` in
//! `multiarray/stringdtype/casts.cpp`.

use super::promote::{DTypeClass, OpType, dtype_for_scalar, is_parametric};
use super::user::{Resolved, find_cast};
use super::{DType, DatetimeMeta, Detail, Field, Title, TypeNum};
use crate::error::{CastError, Error, Result};
use crate::flags::Casting;
use crate::vstring::VStringInfo;
use rnp_datetime::cast::{StringEncoding, time_to_string_itemsize};
use rnp_datetime::error::TimeKind;
use rnp_datetime::meta::time_to_time_casting;

/// What `PyArray_GetCastInfo` finds out about a cast.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CastInfo {
    /// The level, from [`Casting::No`] to [`Casting::Unsafe`].
    pub safety: Casting,
    /// Whether the cast can check that it does not change values, which
    /// `casting="same_value"` needs (`NPY_SAME_VALUE_CASTING_FLAG`).
    pub same_value: bool,
    /// If set, the elements of the cast's result are already there in memory, that
    /// many bytes after the elements of its input.
    pub view_offset: Option<isize>,
}

impl CastInfo {
    const fn new(safety: Casting, view_offset: Option<isize>) -> CastInfo {
        CastInfo {
            safety,
            same_value: false,
            view_offset,
        }
    }

    /// A cast without a view.
    const fn plain(safety: Casting) -> CastInfo {
        CastInfo::new(safety, None)
    }

    /// Whether `rule` allows the cast.
    #[inline]
    pub fn permitted_by(&self, rule: Casting) -> bool {
        self.safety.level() <= rule.level() && (self.same_value || rule != Casting::SameValue)
    }

    /// The level of doing this and `other` (`PyArray_MinCastSafety`), with the
    /// view of this one.
    fn and(self, other: CastInfo) -> CastInfo {
        CastInfo {
            safety: self.safety.min_safety(other.safety),
            same_value: self.same_value && other.same_value,
            view_offset: self.view_offset,
        }
    }

    fn at_least(self, safety: Casting) -> CastInfo {
        CastInfo {
            safety: self.safety.min_safety(safety),
            ..self
        }
    }
}

/// The names of the types in messages about `casting="same_value"`.
pub const fn same_value_name(num: TypeNum) -> &'static str {
    use TypeNum::*;
    match num {
        Bool => "bool",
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
        _ => num.scalar_name(),
    }
}

/// Safety for the legacy promotion table, which can choose a suitable
/// width for a flexible destination. For the C API use [`can_cast_type_numbers`].
pub fn can_cast_safely(from: TypeNum, to: TypeNum) -> bool {
    if from.is_user() || to.is_user() {
        let is_safe = |info: CastInfo| info.safety.level() <= Casting::Safe.level();
        return from == to || registered(from, to).is_some_and(is_safe);
    }
    can_cast_builtin_safely(from, to)
}

/// `_npy_can_cast_safely_table`
const fn can_cast_builtin_safely(from: TypeNum, to: TypeNum) -> bool {
    use TypeNum::*;
    if matches!(from, VString) || matches!(to, VString) {
        // What the casts are registered as.
        return match (from, to) {
            (VString, VString | Object) => true,
            (_, VString) => from.is_number() || from.is_datetime(),
            _ => false,
        };
    }
    // Sizes of the real part, since complex types follow their parts.
    const fn part(t: TypeNum) -> usize {
        if t.is_complex() {
            t.itemsize() / 2
        } else {
            t.itemsize()
        }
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
        // Half has no complex type of its own size.
        (b'f' | b'c', b'c') | (b'f', b'f') => f <= t,
        (b'S', b'S' | b'U' | b'V') => true,
        (b'U', b'U' | b'V') => true,
        (b'V', b'V') => true,
        (b'M', b'S' | b'U' | b'V' | b'M') => true,
        (b'm', b'S' | b'U' | b'V' | b'm') => true,
        _ => false,
    }
}

/// Whether two numeric types are the same bits under different names, such as
/// `long` and `long long`.
pub(crate) const fn same_representation(a: TypeNum, b: TypeNum) -> bool {
    a.kind() == b.kind() && a.itemsize() == b.itemsize()
}

/// The level of casts between bool and numbers (`add_numeric_cast`), leaving byte
/// orders aside.
const fn numeric_safety(from: TypeNum, to: TypeNum) -> Casting {
    /// `dtype_kind_to_ordering`
    const fn ordering(num: TypeNum) -> u8 {
        match num.kind() {
            b'b' => 0,
            b'u' => 1,
            b'i' => 2,
            b'f' => 4,
            _ => 5,
        }
    }
    if same_representation(from, to) {
        Casting::Equiv
    } else if can_cast_builtin_safely(from, to) {
        Casting::Safe
    } else if ordering(from) <= ordering(to) {
        Casting::SameKind
    } else {
        Casting::Unsafe
    }
}

/// What the cast between two classes is registered with, which is as unsafe as it
/// can get for any instances: NumPy allows a cast by this alone if it can. It has
/// to look at the instances for casts of void, for which this is `None`.
fn registered(from: TypeNum, to: TypeNum) -> Option<CastInfo> {
    if is_user_cast(from, to) {
        return Some(CastInfo::plain(find_cast(from, to)?.casting()));
    }
    registered_builtin(from, to)
}

/// `PyArray_CanCastSafely` uses the safety of the registered cast itself.
/// It has no descriptors to resolve and cannot assume a destination width.
pub fn can_cast_type_numbers(from: TypeNum, to: TypeNum) -> bool {
    from == to || registered(from, to).is_some_and(|info| info.permitted_by(Casting::Safe))
}

/// Whether a cast has to come from [`user::add_cast`](super::user::add_cast). All types can be
/// cast from and to `object` and `void`.
fn is_user_cast(from: TypeNum, to: TypeNum) -> bool {
    let is_general = |num| matches!(num, TypeNum::Object | TypeNum::Void);
    (from.is_user() || to.is_user()) && !is_general(from) && !is_general(to)
}

const fn registered_builtin(from: TypeNum, to: TypeNum) -> Option<CastInfo> {
    use TypeNum::*;
    let safety = match (from, to) {
        (Object, Object) => Casting::No,
        (Object, _) => Casting::Unsafe,
        (_, Object) => Casting::Safe,
        (VString, Unicode | String | Void | Bool) => Casting::SameKind,
        (VString, _) => Casting::Unsafe,
        (Unicode | String | Void | Bool, VString) => Casting::SameKind,
        (_, VString) => Casting::Safe,
        (Void, _) | (_, Void) => return None,
        (Unicode | String | Datetime | Timedelta, String) => Casting::Unsafe,
        (Unicode | Datetime | Timedelta, Unicode) => Casting::Unsafe,
        (_, String | Unicode) => Casting::SameKind,
        (String | Unicode | Datetime | Timedelta, _) | (_, Datetime) => Casting::Unsafe,
        (_, Timedelta) => number_to_timedelta(from),
        _ => {
            return Some(CastInfo {
                safety: numeric_safety(from, to),
                same_value: true,
                view_offset: None,
            });
        }
    };
    Some(CastInfo::plain(safety))
}

const fn number_to_timedelta(from: TypeNum) -> Casting {
    if from.is_inexact() {
        Casting::Unsafe
    } else if from.is_unsigned() && from.itemsize() == 8 {
        Casting::SameKind
    } else {
        Casting::Safe
    }
}

/// `PyArray_GetCastInfo`: how safe the cast between two dtype instances is, and
/// whether it could be a view. `None` if there is no such cast, as between structs
/// with different numbers of fields.
pub fn cast_info(from: &DType, to: &DType) -> Option<CastInfo> {
    let (f, t) = (from.num(), to.num());
    if f.is_numeric() && t.is_numeric() {
        return Some(if !same_representation(f, t) {
            CastInfo {
                safety: numeric_safety(f, t),
                same_value: true,
                view_offset: None,
            }
        } else if from.is_swapped() == to.is_swapped() {
            CastInfo {
                safety: Casting::No,
                same_value: true,
                view_offset: Some(0),
            }
        } else {
            CastInfo {
                safety: Casting::Equiv,
                same_value: true,
                view_offset: None,
            }
        });
    }
    match (f, t) {
        (TypeNum::Object, TypeNum::Object) => Some(CastInfo::new(Casting::No, Some(0))),
        (TypeNum::Object, _) => Some(CastInfo::plain(Casting::Unsafe)),
        (_, TypeNum::Object) => Some(CastInfo::plain(Casting::Safe)),
        _ if is_user_cast(f, t) => {
            let resolved = find_cast(f, t)?.resolve(from, Some(to)).ok()?;
            user_cast_info(from, Some(to), &resolved)
        }
        (TypeNum::VString, _) | (_, TypeNum::VString) => vstring_cast_info(from, to),
        (TypeNum::Void, TypeNum::Void) => void_to_void(from, to),
        (TypeNum::Void, _) => {
            structured_to_nonstructured(from, |base| cast_info(base, to).ok_or(None)).ok()
        }
        (_, TypeNum::Void) => nonstructured_to_structured(from, to),
        (_, TypeNum::String | TypeNum::Unicode) => cast_to_string(from, to),
        (TypeNum::Datetime, TypeNum::Datetime) | (TypeNum::Timedelta, TypeNum::Timedelta) => {
            Some(time_to_time(from, to))
        }
        _ => registered(f, t),
    }
}

/// The whole of a cast with a user-defined dtype, of which `resolved` is the main step
/// (`_get_cast_safety_from_castingimpl`).
fn user_cast_info(from: &DType, to: Option<&DType>, resolved: &Resolved) -> Option<CastInfo> {
    let mut info = CastInfo::new(resolved.safety, resolved.view_offset);
    let mut add_step = |given: &DType, own: &DType| {
        if given.ptr_eq(own) {
            return Some(());
        }
        let step = cast_info(given, own)?;
        info = info.and(step);
        if step.view_offset != info.view_offset {
            info.view_offset = None;
        }
        Some(())
    };
    add_step(from, &resolved.from)?;
    if let Some(to) = to {
        add_step(to, &resolved.to)?;
    }
    Some(info)
}

/// `string_to_string_resolve_descriptors`, `cast_to_string_resolve_descriptors` and
/// `time_to_string_resolve_descriptors`
fn cast_to_string(from: &DType, to: &DType) -> Option<CastInfo> {
    if from.num() == to.num() {
        if from.itemsize() < to.itemsize() {
            return Some(CastInfo::plain(Casting::Safe));
        }
        // Whatever is cut off, the start of the string is where it was.
        let same_order = from.is_swapped() == to.is_swapped();
        let safety = if from.itemsize() > to.itemsize() {
            Casting::SameKind
        } else if same_order {
            Casting::No
        } else {
            Casting::Equiv
        };
        return Some(CastInfo::new(safety, same_order.then_some(0)));
    }
    if from.num().is_datetime() {
        return Some(CastInfo::plain(Casting::Unsafe));
    }
    let needed = string_itemsize(from, to.num()).ok()?;
    Some(CastInfo::plain(if from.num() == TypeNum::Unicode {
        Casting::Unsafe
    } else if to.itemsize() >= needed {
        Casting::Safe
    } else {
        Casting::SameKind
    }))
}

/// The size of an `S` or `U` that holds any value of a number type, or all of
/// another string (`cast_to_string_resolve_descriptors`).
fn string_itemsize(from: &DType, to: TypeNum) -> Result<usize> {
    let chars = match from.num() {
        TypeNum::Bool => 5,
        num if num.is_integer() => {
            // REQUIRED_STR_LEN, and a sign.
            let digits = match num.itemsize() {
                1 => 3,
                2 => 5,
                4 => 10,
                _ => 20,
            };
            digits + num.is_signed() as usize
        }
        TypeNum::Half | TypeNum::Float | TypeNum::Double => 32,
        TypeNum::LongDouble => 48,
        TypeNum::CFloat | TypeNum::CDouble => 64,
        TypeNum::CLongDouble => 96,
        TypeNum::Unicode => from.itemsize() / 4,
        _ => from.itemsize(),
    };
    if to != TypeNum::Unicode {
        return Ok(chars);
    }
    if chars > i32::MAX as usize / 4 {
        return Err(Error::type_(format!(
            "string of length {chars} is too large to store inside array."
        )));
    }
    Ok(chars * 4)
}

/// `time_to_time_resolve_descriptors`
fn time_to_time(from: &DType, to: &DType) -> CastInfo {
    if from.ptr_eq(to) {
        return CastInfo::new(Casting::No, Some(0));
    }
    let meta = |dtype: &DType| {
        dtype
            .datetime_meta()
            .unwrap_or(DatetimeMeta::GENERIC)
            .into()
    };
    let same_order = from.is_swapped() == to.is_swapped();
    let (safety, view) =
        time_to_time_casting(time_kind(from.num()), &meta(from), &meta(to), same_order);
    let safety = match safety {
        rnp_datetime::unit::Casting::No => Casting::No,
        rnp_datetime::unit::Casting::Equiv => Casting::Equiv,
        rnp_datetime::unit::Casting::Safe => Casting::Safe,
        rnp_datetime::unit::Casting::SameKind => Casting::SameKind,
        _ => Casting::Unsafe,
    };
    CastInfo::new(safety, view.then_some(0))
}

fn time_kind(num: TypeNum) -> TimeKind {
    if num == TypeNum::Datetime {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    }
}

/// The casts of `StringDType` from and to anything but objects.
fn vstring_cast_info(from: &DType, to: &DType) -> Option<CastInfo> {
    Some(match (from.vstring_info(), to.vstring_info()) {
        (Some(a), Some(b)) => {
            if a.has_missing() && !b.has_missing() {
                // Missing values become text.
                return Some(CastInfo::plain(Casting::Unsafe));
            }
            // NumPy's strings are in an arena of the dtype instance.
            CastInfo::new(Casting::No, from.ptr_eq(to).then_some(0))
        }
        (Some(_), None) => match to.num() {
            TypeNum::String | TypeNum::Unicode => CastInfo::plain(Casting::SameKind),
            TypeNum::Void if !matches!(to.detail(), Detail::Plain) => return None,
            _ => CastInfo::plain(Casting::Unsafe),
        },
        _ => match from.num() {
            TypeNum::String | TypeNum::Unicode | TypeNum::Void => {
                CastInfo::plain(Casting::SameKind)
            }
            _ => CastInfo::plain(Casting::Safe),
        },
    })
}

/// `void_to_void_resolve_descriptors`
fn void_to_void(from: &DType, to: &DType) -> Option<CastInfo> {
    // A void descriptor made from an inheritance tuple can have both
    // fields and a subarray. NumPy resolves field names and offsets first.
    match (from.any_fields(), to.any_fields()) {
        (Some(a), Some(b)) => fields_cast_info(from, a, to, b),
        (Some(_), _) => {
            structured_to_nonstructured(from, |base| cast_info(base, to).ok_or(None)).ok()
        }
        (_, Some(_)) => nonstructured_to_structured(from, to),
        _ if from.has_subarray() || to.has_subarray() => subarray_cast_info(from, to),
        _ => Some(match from.itemsize().cmp(&to.itemsize()) {
            std::cmp::Ordering::Equal => CastInfo::new(Casting::No, Some(0)),
            std::cmp::Ordering::Less => CastInfo::plain(Casting::Safe),
            std::cmp::Ordering::Greater => CastInfo::new(Casting::SameKind, Some(0)),
        }),
    }
}

/// Between sub-arrays, or a sub-array and plain void.
fn subarray_cast_info(mut from: &DType, mut to: &DType) -> Option<CastInfo> {
    let mut safety = Casting::No;
    let mut view = true;
    // Walk matching layers together. A singleton block does not move the
    // first element, even when only one side has a subarray.
    while from.num() == TypeNum::Void
        && to.num() == TypeNum::Void
        && from.any_fields().is_none()
        && to.any_fields().is_none()
    {
        match (from.subarray_info(), to.subarray_info()) {
            (Some((a, x)), Some((b, y))) => {
                if x != y {
                    safety = Casting::Unsafe;
                    view = false;
                }
                view &= a.itemsize() == b.itemsize() || from.itemsize() == a.itemsize();
                (from, to) = (a, b);
            }
            (Some((a, _)), None) => {
                safety = Casting::Unsafe;
                view &= from.itemsize() == a.itemsize();
                from = a;
            }
            (None, Some((b, _))) => {
                safety = Casting::Unsafe;
                view &= to.itemsize() == b.itemsize();
                to = b;
            }
            (None, None) => break,
        }
    }
    let base = cast_info(from, to)?;
    Some(CastInfo::new(safety, base.view_offset.filter(|_| view)).and(base))
}

/// `can_cast_fields_safety`: fields correspond by position.
fn fields_cast_info(from: &DType, a: &[Field], to: &DType, b: &[Field]) -> Option<CastInfo> {
    if a.len() != b.len() {
        return None;
    }
    let mut info = CastInfo::new(Casting::No, Some(0));
    for (i, (x, y)) in a.iter().zip(b).enumerate() {
        // Other names or titles make it at most a safe cast.
        if x.name != y.name || !same_titles(x, y) {
            info = info.at_least(Casting::Safe);
        }
        let field = cast_info(&x.dtype, &y.dtype)?;
        info = info.and(field);
        let view_offset = field
            .view_offset
            .map(|offset| offset - y.offset as isize + x.offset as isize);
        if i == 0 {
            info.view_offset = view_offset;
        } else if info.view_offset != view_offset {
            info.view_offset = None;
        }
    }
    if info.view_offset != Some(0) || from.itemsize() != to.itemsize() {
        info = info.at_least(Casting::Equiv);
    }
    // The view must stay within the memory of the original.
    info.view_offset = info
        .view_offset
        .filter(|&offset| offset >= 0 && from.itemsize() >= to.itemsize() + offset as usize);
    Some(info)
}

/// Compares titles, for which the name stands in where there is none.
fn same_titles(a: &Field, b: &Field) -> bool {
    let text = |field: &Field| match &field.title {
        None => Some(field.name.clone()),
        Some(Title::Str(title)) => Some(title.clone()),
        Some(Title::Foreign(_)) => None,
    };
    match (&a.title, &b.title) {
        (Some(Title::Foreign(a)), Some(Title::Foreign(b))) => a == b,
        _ => matches!((text(a), text(b)), (Some(a), Some(b)) if a == b),
    }
}

/// `nonstructured_to_structured_resolve_descriptors`: anything to void, including
/// void itself to a struct.
fn nonstructured_to_structured(from: &DType, to: &DType) -> Option<CastInfo> {
    match (to.any_fields(), to.detail()) {
        (Some(fields), _) => {
            let mut view = None;
            for field in fields.iter() {
                let info = cast_info(from, &field.dtype)?;
                view = info
                    .view_offset
                    .map(|offset| offset - field.offset as isize);
            }
            // With several fields there would have to be a view of each.
            Some(CastInfo::new(
                Casting::Unsafe,
                view.filter(|&view| fields.len() == 1 && view >= 0),
            ))
        }
        (_, Detail::Subarray { base, .. }) => {
            let mut inner = base;
            let mut single = to.itemsize() == base.itemsize();
            while let Some((base, _)) = inner.subarray_info()
                && inner.any_fields().is_none()
            {
                single &= inner.itemsize() == base.itemsize();
                inner = base;
            }
            let base_info = cast_info(from, inner)?;
            let view = base_info.view_offset.filter(|_| single);
            Some(CastInfo::new(Casting::Safe, view).and(base_info))
        }
        _ => {
            let view = (!from.has_refs()).then_some(0);
            Some(if from.itemsize() == to.itemsize() && view.is_some() {
                CastInfo::new(Casting::Safe, view)
            } else if from.itemsize() <= to.itemsize() {
                CastInfo::plain(Casting::Safe)
            } else {
                CastInfo::new(Casting::Unsafe, view)
            })
        }
    }
}

/// `structured_to_nonstructured_resolve_descriptors`: void to anything, including
/// a struct to void that is none. `cast_base` is the cast of the elements of a
/// sub-array or of the only field, which has to exist but does not make the whole
/// cast any safer.
fn structured_to_nonstructured(
    from: &DType,
    cast_base: impl FnOnce(&DType) -> Result<CastInfo, Option<Error>>,
) -> Result<CastInfo, Option<Error>> {
    let (base, base_offset) = match (from.any_fields(), from.detail()) {
        (Some([field]), _) => (&field.dtype, Some(field.offset as isize)),
        // NumPy rejects zero or multiple fields without setting an exception.
        (Some(_), _) => return Err(None),
        (_, Detail::Subarray { base, .. }) => {
            let mut inner = base;
            let mut single = from.itemsize() == base.itemsize();
            while let Some((base, _)) = inner.subarray_info()
                && inner.any_fields().is_none()
            {
                single &= inner.itemsize() == base.itemsize();
                inner = base;
            }
            (inner, single.then_some(0))
        }
        _ => return Ok(CastInfo::plain(Casting::Unsafe)),
    };
    let view = cast_base(base)?.view_offset;
    Ok(CastInfo::new(
        Casting::Unsafe,
        view.zip(base_offset).map(|(a, b)| a + b),
    ))
}

/// [`cast_info`] for a cast to a class of which NumPy has to find the instance,
/// such as `S` without a size.
pub fn cast_info_to_class(from: &DType, class: TypeNum) -> Option<CastInfo> {
    resolve_cast_to_class(from, class)
        .ok()
        .map(|(_, info)| info)
}

/// `PyArray_CastDescrToDType`: the dtype instance that a cast of `from` to a class
/// gives. The class of a type number without parameters has only one.
pub fn cast_to_class(from: &DType, class: TypeNum) -> Result<DType> {
    if from.num() == class {
        return Ok(from.clone());
    }
    if !is_parametric(class) {
        return Ok(DType::builtin(class));
    }
    match resolve_class(from, class) {
        Ok((dtype, _)) => Ok(dtype),
        Err(cause) => {
            let err = Error::cast(CastError::NoInstance {
                from: from.clone(),
                class: DTypeClass::Num(class),
            });
            Err(match cause {
                None => err,
                Some(cause) => err.caused_by(cause),
            })
        }
    }
}

/// The dtype instance that a cast to a class gives, like [`cast_to_class`] but always
/// in native byte order, and what the cast to it entails: the resolvers of all casts
/// for `given_descrs[1] == NULL`.
pub fn resolve_cast_to_class(from: &DType, class: TypeNum) -> Result<(DType, CastInfo)> {
    resolve_class(from, class).map_err(|cause| cause.unwrap_or_else(|| no_cast(from, class)))
}

// A negative descriptor resolution can indicate either an unavailable cast
// (no exception) or an actual error. Keep that distinction through nested
// records so PyArray_CastDescrToDType only chains a real exception.
fn resolve_class(from: &DType, class: TypeNum) -> Result<(DType, CastInfo), Option<Error>> {
    let f = from.num();
    if is_user_cast(f, class) {
        let cast = find_cast(f, class).ok_or_else(|| no_cast(from, class))?;
        let resolved = cast.resolve(from, None)?;
        let info = user_cast_info(from, None, &resolved).ok_or_else(|| no_cast(from, class))?;
        return Ok((resolved.to, info));
    }
    if f == class && class != TypeNum::VString || f.is_numeric() && class.is_numeric() {
        let to = if f == class {
            from.to_native()
        } else {
            DType::builtin(class)
        };
        if class == TypeNum::Void {
            // `V` asks for plain void here.
            return Ok(to_void_class(from));
        }
        let info = cast_info(from, &to).ok_or_else(|| no_cast(from, class))?;
        return Ok((to, info));
    }
    let default = DType::builtin(class);
    match (f, class) {
        (TypeNum::Object, TypeNum::VString) => Ok((default, CastInfo::plain(Casting::Unsafe))),
        (TypeNum::Object, _) if is_parametric(class) => Err(Some(Error::type_(format!(
            "casting from object to the parametric DType {} requires the specified output dtype \
             instance. This may be a NumPy issue, since the correct instance should be discovered \
             automatically, however.",
            DTypeClass::Num(class).repr()
        )))),
        (TypeNum::Object, _) => Ok((default, CastInfo::plain(Casting::Unsafe))),
        (_, TypeNum::Object) => Ok((default, CastInfo::plain(Casting::Safe))),
        (TypeNum::VString, TypeNum::VString) => {
            Ok((from.clone(), CastInfo::new(Casting::No, Some(0))))
        }
        (TypeNum::VString, TypeNum::String | TypeNum::Unicode | TypeNum::Void) => {
            Err(Some(Error::type_(
                "Casting from StringDType to a fixed-width dtype with an unspecified size is not \
             currently supported, specify an explicit size for the output dtype instead.",
            )))
        }
        (TypeNum::VString, TypeNum::Datetime | TypeNum::Timedelta) => Err(Some(Error::type_(
            "Casting from StringDType to datetimes without a unit is not currently supported",
        ))),
        (_, TypeNum::VString) => {
            let to = DType::vstring(VStringInfo::default());
            let info = cast_info(from, &to).ok_or_else(|| no_cast(from, class))?;
            Ok((to, info))
        }
        (_, TypeNum::Void) => Ok(to_void_class(from)),
        (TypeNum::Void, _) => {
            // Strings get the size of the void, which is of use for empty arrays
            // at most.
            let to = match class {
                TypeNum::String => DType::bytes(from.itemsize()),
                TypeNum::Unicode => DType::unicode(from.itemsize()),
                _ => default,
            };
            let info = structured_to_nonstructured(from, |base| {
                resolve_class(base, class).map(|(_, info)| info)
            })?;
            Ok((to, info))
        }
        (TypeNum::Datetime | TypeNum::Timedelta, TypeNum::String | TypeNum::Unicode) => {
            let encoding = if class == TypeNum::String {
                StringEncoding::Bytes
            } else {
                StringEncoding::Ucs4
            };
            let meta = from.datetime_meta().unwrap_or(DatetimeMeta::GENERIC).into();
            let size = time_to_string_itemsize(time_kind(f), &meta, encoding, None);
            Ok((
                default.with_itemsize(size),
                CastInfo::plain(Casting::Unsafe),
            ))
        }
        (_, TypeNum::String | TypeNum::Unicode) => {
            let to = default.with_itemsize(string_itemsize(from, class)?);
            let info = cast_info(from, &to).ok_or_else(|| no_cast(from, class))?;
            Ok((to, info))
        }
        (TypeNum::Datetime | TypeNum::Timedelta, TypeNum::Datetime | TypeNum::Timedelta) => {
            let meta = from.datetime_meta().unwrap_or(DatetimeMeta::GENERIC);
            Ok((
                default.with_datetime_meta(meta),
                CastInfo::plain(Casting::Unsafe),
            ))
        }
        _ => {
            let info = registered(f, class).ok_or_else(|| no_cast(from, class))?;
            Ok((default, info))
        }
    }
}

#[cold]
fn no_cast(from: &DType, class: TypeNum) -> Error {
    Error::type_(format!(
        "Cannot cast data from {from} to {}.",
        DTypeClass::Num(class).repr()
    ))
}

/// `cast_to_void_dtype_class`: the bytes as they are.
fn to_void_class(from: &DType) -> (DType, CastInfo) {
    let same = from.num() == TypeNum::Void && !from.has_subarray();
    let safety = if same { Casting::No } else { Casting::Safe };
    (DType::void(from.itemsize()), CastInfo::new(safety, Some(0)))
}

/// `PyArray_CanCastTypeTo`, `np.can_cast` for two dtypes: whether the rule allows
/// the cast. `S`, `U` and `V` without a size stand for the size that fits.
pub fn can_cast_types(from: &DType, to: &DType, casting: Casting) -> bool {
    if registered(from.num(), to.num()).is_some_and(|info| info.permitted_by(casting)) {
        return true;
    }
    let info = if to.is_unsized() {
        cast_info_to_class(from, to.num())
    } else {
        cast_info(from, to)
    };
    info.is_some_and(|info| info.permitted_by(casting))
}

/// `can_cast_pyscalar_scalar_to`: whether a Python number that has no dtype of its
/// own yet can be cast. For [`OpType::Concrete`] it is [`can_cast_types`].
///
/// The value does not matter: that an integer fits is checked when it is converted.
pub fn can_cast_pyscalar(from: &OpType, to: &DType, casting: Casting) -> bool {
    if let OpType::Concrete(from) = from {
        return can_cast_types(from, to, casting);
    }
    let anything = matches!(casting, Casting::Unsafe | Casting::SameValue);
    if to.is_unsized() {
        // NumPy asks for the class, with the default dtype of the scalar.
        return can_cast_types(&from.class().default_dtype(), to, casting);
    }
    match to.num().kind() {
        b'c' => true,
        b'f' => anything || !matches!(from, OpType::PyComplex),
        b'i' | b'u' => anything || matches!(from, OpType::PyInt),
        _ => {
            let class = from.class();
            can_cast_types(
                &dtype_for_scalar(&class.default_dtype(), class, DTypeClass::Num(to.num())),
                to,
                casting,
            )
        }
    }
}

/// The strictest casting rule that allows a cast, or `None` if there is no such
/// cast.
///
/// This is not always the level of [`cast_info`]: NumPy allows casts from
/// `StringDType` to bool as `same_kind` for example, but calls them unsafe where it
/// combines them with others, such as those of further fields.
pub fn cast_safety(from: &DType, to: &DType) -> Option<Casting> {
    let safety = cast_info(from, to)?.safety;
    Some(match registered(from.num(), to.num()) {
        Some(registered) if registered.safety.level() < safety.level() => registered.safety,
        _ => safety,
    })
}

/// `_is_view_safe_cast`: whether an array can be looked at with another dtype
/// instead of converting it (`PyArray_SafeCast` with `NPY_NO_CASTING`).
pub fn is_view_safe_cast(from: &DType, to: &DType) -> bool {
    from.ptr_eq(to)
        || cast_info(from, to)
            .is_some_and(|info| info.safety == Casting::No && info.view_offset == Some(0))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::TitleKey;
    use crate::dtype::typenum::TWINS;

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    fn list(fields: &[(&str, &str)]) -> DType {
        DType::structured(
            fields.iter().map(|&(name, format)| (name, dt(format))),
            false,
        )
        .unwrap()
    }

    fn info(from: &DType, to: &DType) -> (Casting, Option<isize>) {
        let info = cast_info(from, to).unwrap();
        (info.safety, info.view_offset)
    }

    #[test]
    fn registered_cast_safety_is_independent_of_width() {
        use TypeNum::*;
        for dst in [String, Unicode, Void] {
            assert!(can_cast_type_numbers(dst, dst));
            assert!(!can_cast_type_numbers(Int, dst));
        }
        assert!(!can_cast_type_numbers(String, Unicode));
        assert!(can_cast_types(&dt("S3"), &dt("U3"), Casting::Safe));
        assert!(!can_cast_type_numbers(Bool, VString));
        assert!(can_cast_type_numbers(Int, VString));
        assert!(can_cast_type_numbers(Half, Double));
    }

    #[test]
    fn numbers() {
        let [long, other] = TWINS.map(DType::builtin);
        assert_eq!(info(&long, &other), (Casting::No, Some(0)));
        assert_eq!(info(&dt("<i4"), &dt(">i4")), (Casting::Equiv, None));
        assert_eq!(info(&dt("i4"), &dt("f8")), (Casting::Safe, None));
        assert_eq!(info(&dt("f8"), &dt("f4")), (Casting::SameKind, None));
        assert_eq!(info(&dt("f8"), &dt("i8")), (Casting::Unsafe, None));
        let allowed = |a, b, rule| can_cast_types(&dt(a), &dt(b), rule);
        assert!(allowed("f8", "f4", Casting::SameKind) && !allowed("f8", "f4", Casting::Safe));
        assert!(allowed("u4", "i4", Casting::SameKind) && !allowed("i4", "u4", Casting::SameKind));
        assert!(allowed("c16", "?", Casting::Unsafe) && allowed("c16", "?", Casting::SameValue));
        assert!(
            !allowed("S3", "i4", Casting::SameValue) && !allowed("i4", "O", Casting::SameValue)
        );
    }

    #[test]
    fn strings() {
        assert_eq!(info(&dt("S5"), &dt("S3")), (Casting::SameKind, Some(0)));
        assert_eq!(info(&dt("S3"), &dt("S5")), (Casting::Safe, None));
        assert_eq!(info(&dt("<U3"), &dt(">U3")), (Casting::Equiv, None));
        assert_eq!(info(&dt("i4"), &dt("S11")), (Casting::Safe, None));
        assert_eq!(info(&dt("i4"), &dt("U10")), (Casting::SameKind, None));
        assert_eq!(info(&dt("U1"), &dt("S1")), (Casting::Unsafe, None));
        // np.can_cast("f8", "S", "safe"), np.can_cast("f8", "S5", "safe")
        assert!(can_cast_types(&dt("f8"), &dt("S"), Casting::Safe));
        assert!(!can_cast_types(&dt("f8"), &dt("S5"), Casting::Safe));
        for (from, to, dtype) in [
            ("?", "S", "S5"),
            ("i1", "S", "S4"),
            ("u8", "U", "U20"),
            ("i8", "U", "U21"),
            ("f2", "S", "S32"),
            ("D", "S", "S64"),
            ("U7", "S", "S7"),
            ("M8[s]", "S", "S38"),
            ("M8[D]", "U", "U28"),
            ("m8[s]", "U", "U21"),
            ("m8[s]", "M", "M8[s]"),
            ("i4", "M", "M8"),
            ("M8[us]", "V", "V8"),
        ] {
            assert_eq!(
                cast_to_class(&dt(from), dt(to).num()).unwrap(),
                dt(dtype),
                "{from} to {to}"
            );
        }
        assert_eq!(
            cast_to_class(&dt("O"), TypeNum::String)
                .unwrap_err()
                .message(),
            "cannot cast dtype object to <class 'numpy.dtypes.BytesDType'>."
        );
        assert_eq!(
            cast_to_class(&list(&[("a", "i4"), ("b", "i4")]), TypeNum::String)
                .unwrap_err()
                .message(),
            "cannot cast dtype [('a', '<i4'), ('b', '<i4')] to <class 'numpy.dtypes.BytesDType'>."
        );
    }

    #[test]
    fn structured_cast_keeps_only_the_resolver_exception() {
        let no_cast = list(&[("a", "i4"), ("b", "i4")]);
        let object = list(&[("item", "O")]);
        let nested = DType::structured([("outer", no_cast.clone())], false).unwrap();
        for class in [
            TypeNum::String,
            TypeNum::Unicode,
            TypeNum::Datetime,
            TypeNum::Timedelta,
        ] {
            for dtype in [&no_cast, &nested] {
                assert!(cast_to_class(dtype, class).unwrap_err().cause().is_none());
            }
            let err = cast_to_class(&object, class).unwrap_err();
            let inner = cast_to_class(&dt("O"), class).unwrap_err();
            assert_eq!(
                err.cause().unwrap().message(),
                inner.cause().unwrap().message()
            );
        }
    }

    #[test]
    fn void() {
        assert_eq!(info(&dt("V4"), &dt("V4")), (Casting::No, Some(0)));
        assert_eq!(info(&dt("V4"), &dt("V6")), (Casting::Safe, None));
        assert_eq!(info(&dt("V6"), &dt("V4")), (Casting::SameKind, Some(0)));
        assert_eq!(info(&dt("i4"), &dt("V4")), (Casting::Safe, Some(0)));
        assert_eq!(info(&dt("i4"), &dt("V2")), (Casting::Unsafe, Some(0)));
        assert_eq!(info(&dt("V4"), &dt("i4")), (Casting::Unsafe, None));
        // One field that is not at the start.
        let one = |offset| {
            let field = Field {
                name: "a".into(),
                dtype: dt("i4"),
                offset,
                title: None,
                title_key: TitleKey::None,
            };
            DType::structured_at(vec![field], offset + 4, 1, false)
        };
        assert_eq!(info(&one(8), &dt("i4")), (Casting::Unsafe, Some(8)));
        assert_eq!(info(&one(8), &one(0)), (Casting::Equiv, Some(8)));
        assert_eq!(info(&one(0), &one(8)), (Casting::Equiv, None));
        assert_eq!(info(&dt("i4"), &one(0)), (Casting::Unsafe, Some(0)));
        assert_eq!(info(&dt("i4"), &one(8)), (Casting::Unsafe, None));
        assert!(cast_info(&list(&[("a", "i4"), ("b", "i4")]), &dt("i4")).is_none());
        assert!(cast_info(&list(&[("a", "i4"), ("b", "i4")]), &one(0)).is_none());
        assert_eq!(
            info(
                &list(&[("a", "i4"), ("b", "i4")]),
                &list(&[("a", "i4"), ("c", "f8")])
            ),
            (Casting::Safe, None)
        );
    }

    #[test]
    fn subarrays() {
        let block = |text, shape: &[isize]| DType::subarray(dt(text), shape).unwrap();
        assert_eq!(
            info(&block("i4", &[2]), &block("i4", &[2])),
            (Casting::No, Some(0))
        );
        assert_eq!(
            info(&block("i4", &[2]), &block("f8", &[2])),
            (Casting::Safe, None)
        );
        assert_eq!(
            info(&block("i4", &[2]), &block("i4", &[1, 2])),
            (Casting::Unsafe, None)
        );
        assert_eq!(
            info(&block("i4", &[1]), &dt("i4")),
            (Casting::Unsafe, Some(0))
        );
        assert_eq!(
            info(&dt("i4"), &block("i4", &[1])),
            (Casting::Safe, Some(0))
        );
        assert_eq!(info(&dt("i4"), &block("i4", &[3])), (Casting::Safe, None));
        assert_eq!(info(&block("i4", &[2]), &dt("V8")), (Casting::Unsafe, None));
    }

    #[test]
    fn python_scalars() {
        let allowed = |from: OpType, to: &str, rule| can_cast_pyscalar(&from, &dt(to), rule);
        assert!(allowed(OpType::PyInt, "u1", Casting::No));
        assert!(!allowed(OpType::PyFloat, "i8", Casting::SameKind));
        assert!(allowed(OpType::PyFloat, "i8", Casting::Unsafe));
        assert!(!allowed(OpType::PyComplex, "f8", Casting::SameKind));
        assert!(allowed(OpType::PyComplex, "F", Casting::No));
        assert!(allowed(OpType::PyInt, "m8[s]", Casting::Safe));
        assert!(!allowed(OpType::PyInt, "?", Casting::SameKind));
        assert!(allowed(OpType::PyInt, "O", Casting::Safe));
    }

    #[test]
    fn views() {
        let [long, other] = TWINS.map(DType::builtin);
        assert!(is_view_safe_cast(&long, &other));
        assert!(!is_view_safe_cast(&dt("i4"), &dt(">i4")));
        assert!(!is_view_safe_cast(&dt("S5"), &dt("S3")));
        assert!(is_view_safe_cast(&dt("V5"), &dt("V5")));
    }
}
