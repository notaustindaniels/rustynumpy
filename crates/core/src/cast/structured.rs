//! Conversions where one side has fields, is a subarray or is plain `void`: how safe they are
//! and whether they need a copy (`convert_datatype.c`: `void_to_void_*`,
//! `structured_to_nonstructured_*`, `nonstructured_to_structured_*`, `can_cast_fields_safety`).
//!
//! Fields are matched by position, never by name.

mod loops;

pub(super) use loops::cast_loop;

use super::{CastInfo, CastLevel, info};
use crate::dtype::{DType, DTypeClass, ExtKind, Field, TypeNum};
use crate::error::Result;

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    from.check_depth()?;
    if let Some(given) = given {
        given.check_depth()?;
    }
    match given {
        None if to.type_num() == Some(TypeNum::Void) => Ok(Some(to_plain_void_class(from))),
        Some(given) if given.num() == TypeNum::Void => {
            if from.num() == TypeNum::Void {
                void_to_void(from, given)
            } else {
                to_structured(from, given)
            }
        }
        _ => from_structured(from, to, given),
    }
}

fn result(to: &DType, level: CastLevel, view_offset: Option<isize>) -> Result<Option<CastInfo>> {
    Ok(Some(CastInfo { to: to.clone(), level, same_value: false, view_offset }))
}

/// `V` without a size means the bytes of any dtype.
fn to_plain_void_class(from: &DType) -> CastInfo {
    let is_view = from.num() == TypeNum::Void && from.subarray_parts().is_none();
    let level = if is_view { CastLevel::No } else { CastLevel::Safe };
    let to = DType::void(from.itemsize());
    CastInfo { to, level, same_value: false, view_offset: Some(0) }
}

/// Anything without fields into a `void` dtype.
fn to_structured(from: &DType, to: &DType) -> Result<Option<CastInfo>> {
    match to.ext_kind() {
        ExtKind::SubArray { base, .. } => {
            let Some(cast) = info(from, base.class(), Some(base))? else { return Ok(None) };
            let single = to.itemsize() == base.itemsize();
            let view_offset = cast.view_offset.filter(|_| single);
            result(to, cast.level.max(CastLevel::Safe), view_offset)
        }
        ExtKind::Struct { fields, .. } => {
            let mut view_offset = None;
            for field in fields {
                let target = &field.dtype;
                let Some(cast) = info(from, target.class(), Some(target))? else {
                    return Ok(None);
                };
                view_offset = cast.view_offset.map(|v| v - field.offset as isize);
            }
            // Several fields could overlap, but nobody has that in mind.
            let view_offset = view_offset.filter(|&v| fields.len() == 1 && v >= 0);
            result(to, CastLevel::Unsafe, view_offset)
        }
        _ => {
            let view = (!from.is_refcounted()).then_some(0);
            if from.itemsize() == to.itemsize() {
                result(to, CastLevel::Safe, view)
            } else if from.itemsize() < to.itemsize() {
                result(to, CastLevel::Safe, None)
            } else {
                result(to, CastLevel::Unsafe, view)
            }
        }
    }
}

/// A `void` dtype into anything without fields.
fn from_structured(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    // The one element that may be converted, and where it is unless there are several.
    let element = match from.ext_kind() {
        ExtKind::SubArray { base, .. } => {
            Some((base, (from.itemsize() == base.itemsize()).then_some(0)))
        }
        ExtKind::Struct { fields, .. } => {
            let [field] = &fields[..] else { return Ok(None) };
            Some((&field.dtype, Some(field.offset as isize)))
        }
        // Plain bytes are converted like the scalar.
        _ => None,
    };
    let mut view_offset = None;
    if let Some((dtype, offset)) = element {
        let Some(cast) = info(dtype, to, given)? else { return Ok(None) };
        view_offset = cast.view_offset.zip(offset).map(|(a, b)| a + b);
    }

    let to = match (given, to.type_num()) {
        (Some(given), _) => given.clone(),
        // Only useful for empty arrays: the elements have no text.
        (None, Some(TypeNum::String)) => DType::bytes(from.itemsize()),
        (None, Some(TypeNum::Unicode)) => DType::str_(from.itemsize()),
        (None, _) => to.default_dtype(),
    };
    result(&to, CastLevel::Unsafe, view_offset)
}

fn void_to_void(from: &DType, to: &DType) -> Result<Option<CastInfo>> {
    match (from.ext_kind(), to.ext_kind()) {
        (ExtKind::Struct { fields: a, .. }, ExtKind::Struct { fields: b, .. }) => {
            match fields_to_fields((from, a), (to, b))? {
                Some((level, view_offset)) => result(to, level, view_offset),
                None => Ok(None),
            }
        }
        (ExtKind::Struct { .. }, _) => from_structured(from, to.class(), Some(to)),
        (_, ExtKind::Struct { .. }) => to_structured(from, to),
        (ExtKind::SubArray { .. }, _) | (_, ExtKind::SubArray { .. }) => {
            subarray_to_subarray(from, to)
        }
        // Plain bytes: cut or filled up with zeros.
        _ if from.itemsize() == to.itemsize() => result(to, CastLevel::No, Some(0)),
        _ if from.itemsize() < to.itemsize() => result(to, CastLevel::Safe, None),
        _ => result(to, CastLevel::SameKind, Some(0)),
    }
}

/// What a field is called when it has no title is its name.
fn same_title(a: &Field, b: &Field) -> bool {
    match (&a.title, &b.title) {
        (None, None) => a.name == b.name,
        (Some(a), Some(b)) => a == b,
        (Some(title), None) => title.as_str() == Some(&b.name),
        (None, Some(title)) => title.as_str() == Some(&a.name),
    }
}

fn fields_to_fields(
    (from, a): (&DType, &[Field]),
    (to, b): (&DType, &[Field]),
) -> Result<Option<(CastLevel, Option<isize>)>> {
    if a.len() != b.len() {
        return Ok(None);
    }
    let mut level = CastLevel::No;
    let mut view_offset = Some(0);
    for (i, (f, t)) in a.iter().zip(b).enumerate() {
        if f.name != t.name || !same_title(f, t) {
            level = level.max(CastLevel::Safe);
        }
        let Some(cast) = info(&f.dtype, t.dtype.class(), Some(&t.dtype))? else {
            return Ok(None);
        };
        level = level.max(cast.level);
        let field_view = cast.view_offset.map(|v| v - t.offset as isize + f.offset as isize);
        // A view has to work for all fields at once.
        if i == 0 {
            view_offset = field_view;
        } else if view_offset != field_view {
            view_offset = None;
        }
    }
    if view_offset != Some(0) || from.itemsize() != to.itemsize() {
        level = level.max(CastLevel::Equiv);
    }
    // Padding counts too: a view must not reach beyond the element.
    let fits = |&v: &isize| v >= 0 && from.itemsize() >= to.itemsize() + v as usize;
    Ok(Some((level, view_offset.filter(fits))))
}

/// At least one side is a subarray and the other one has no fields.
fn subarray_to_subarray(from: &DType, to: &DType) -> Result<Option<CastInfo>> {
    let (from_sub, to_sub) = (from.subarray_parts(), to.subarray_parts());
    let (from_base, to_base) = (from.base(), to.base());
    let same_shape = matches!((from_sub, to_sub), (Some((_, s)), Some((_, t))) if s == t);
    let level = if same_shape { CastLevel::No } else { CastLevel::Unsafe };
    let single = |dtype: &DType| dtype.itemsize() == dtype.base().itemsize();
    let views = match (from_sub, to_sub) {
        (Some(_), Some(_)) => {
            same_shape && (from_base.itemsize() == to_base.itemsize() || single(from))
        }
        (Some(_), None) => single(from),
        _ => single(to),
    };
    let Some(cast) = info(from_base, to_base.class(), Some(to_base))? else { return Ok(None) };
    result(to, level.max(cast.level), cast.view_offset.filter(|_| views))
}
