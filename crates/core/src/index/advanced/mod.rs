//! Indexing with arrays, masks and field names (`mapping.c`: `array_subscript`,
//! `array_assign_subscript`).

pub(crate) mod kernels;
pub(crate) mod mapiter;
mod mask;
mod prepare;
pub(crate) mod subspace;

use std::borrow::Cow;

use self::kernels::{Line, Mover, put_line, take_line};
use self::mapiter::{Companion, MapIter, plain_positions};
pub(crate) use self::prepare::out_of_bounds;
use self::prepare::{Entry, Kind, Layout, Prepared, layout, prepare, single_mask};
use self::subspace::PairNest;
use super::Index;
use crate::args::{Dims, Order};
use crate::array::NdArray;
use crate::array::overlap::arrays_overlap;
use crate::cast::{CastOpts, cast_info, equiv_types, get_cast};
use crate::create::{self, Nested};
use crate::dtype::{DType, DateTimeUnit, TypeNum};
use crate::error::{ErrorKind, Result};
use crate::operand::Operand;
use crate::strided::NestOrder;
use crate::ufunc::buffer::Access;
use crate::ufunc::check_convertible;

/// `a[index]`. A copy if the index contains arrays, otherwise a view, except that a
/// single element is a copy, too.
pub fn get(a: &NdArray, index: &[Index]) -> Result<NdArray> {
    if let [Index::Array(positions)] = index
        && a.ndim() == 1
        && positions.ndim() > 0
        && let Some(taken) = get_line(a, positions)?
    {
        return Ok(taken);
    }
    if let Some(view) = fields(a, index)? {
        return Ok(view);
    }
    if let Some(m) = single_mask(a, index) {
        return mask::get(a, m);
    }
    let prepared = prepare(a.shape(), index)?;
    let selected = || layout(a, &prepared.entries);
    // SAFETY (all views): there are no index arrays.
    let subspace = match prepared.kind {
        Kind::Fancy => None,
        Kind::FancyView => Some(selected()?),
        Kind::View => return Ok(unsafe { selected()?.into_view(a) }),
        Kind::Copy => return unsafe { selected()?.into_view(a) }.copy_order(Order::K),
        Kind::Element => {
            let element = unsafe { selected()?.into_view(a) };
            // Elements with fields stay connected to the array.
            return if a.dtype().has_fields() { Ok(element) } else { element.copy() };
        }
    };
    get_fancy(a, prepared, subspace)
}

/// Integers and slices that come before index arrays leave a part of the array to be
/// indexed.
fn get_fancy(a: &NdArray, prepared: Prepared, subspace: Option<Layout>) -> Result<NdArray> {
    let map = MapIter::new(a, prepared, subspace)?;
    let out = map.allocate(a.dtype())?;
    map.check_size()?;
    let empty = out.size() == 0;
    if map.arrays.len() > 1 || empty {
        map.check()?;
    }
    if empty {
        return Ok(map.to_result(out));
    }
    let check = map.arrays.len() == 1;
    let fancy = map.shape.len();
    let target = Companion {
        ptr: out.data_ptr(),
        strides: &out.strides()[..fancy],
        aligned: true,
        dtype: a.dtype(),
        loop_dtype: a.dtype(),
        access: Access::Write,
    };
    let base = map.base;
    match &map.subspace {
        Some(sub) if map.uses_subspace() => {
            let copy = get_cast(a.dtype(), a.dtype(), CastOpts::default())?;
            let ops = [(base, &sub.strides[..]), (out.data_ptr(), &out.strides()[fancy..])];
            let nest = PairNest::new(&sub.shape, ops, NestOrder::K);
            // SAFETY: the positions are within bounds, and `out` is new.
            unsafe {
                map.run(Some(target), NestOrder::C, check, |s| {
                    for (k, &offset) in s.offsets.iter().enumerate() {
                        let to = s.ptr.wrapping_offset(k as isize * s.step);
                        nest.run([base.wrapping_offset(offset), to], |p, st, n| {
                            copy.call(p[0], st[0], p[1], st[1], n)
                        })?;
                    }
                    Ok(())
                })?
            };
        }
        _ => {
            let mover = Mover::new(a.dtype(), a.dtype())?;
            // SAFETY: as above.
            unsafe {
                map.run(Some(target), NestOrder::KNoFlip, check, |s| {
                    mover.gather(base, s.offsets, s.ptr, s.step)
                })?
            };
        }
    }
    Ok(map.to_result(out))
}

/// `a[positions]` for an array with one axis, if the positions can be used as they are
/// (`mapiter_trivial_get`).
fn get_line(a: &NdArray, positions: &NdArray) -> Result<Option<NdArray>> {
    let Some(plain) = plain_positions(positions) else { return Ok(None) };
    let fortran = positions.is_f_contiguous() && !positions.is_c_contiguous();
    let order = if fortran { Order::F } else { Order::C };
    let dtype = a.dtype();
    // SAFETY: all elements are written before anybody sees the array.
    let out = unsafe {
        if dtype.num().is_number() && positions.ndim() == 1 {
            NdArray::uninit_numbers(positions.shape(), dtype, order)?
        } else {
            NdArray::uninit(Dims::from_slice(positions.shape()), dtype, order)?
        }
    };
    let mover = Mover::new(dtype, dtype)?;
    let line = Line { ptr: a.data_ptr(), stride: a.strides()[0], count: a.shape()[0] };
    // SAFETY: `out` is new and has as many elements as there are positions.
    match unsafe { take_line(line, plain, out.data_ptr(), a.itemsize(), &mover)? } {
        Some(bad) => Err(out_of_bounds(bad, Some(0), line.count)),
        None => Ok(Some(out)),
    }
}

/// `a["name"]` and `a[["x", "y"]]`: views of fields.
fn fields(a: &NdArray, index: &[Index]) -> Result<Option<NdArray>> {
    match index {
        [Index::Field(name)] if a.dtype().has_fields() => a.field_view(name).map(Some),
        [Index::Fields(names)] if a.dtype().has_fields() => {
            let dtype = a.dtype().select_fields(names)?;
            let (shape, strides) = (a.shape().into(), a.strides().into());
            // SAFETY: some fields of the same elements. The dtype remembers whether there
            // are references that it does not show.
            Ok(Some(unsafe { a.view_raw(a.data_ptr(), dtype, shape, strides) }))
        }
        _ => Ok(None),
    }
}

/// `a[index] = value`
pub fn set(a: &NdArray, index: &[Index], value: &Operand) -> Result<()> {
    a.require_writeable("assignment destination")?;
    if let Some(view) = fields(a, index)? {
        return view.assign_operand(value);
    }
    let array = || match value {
        Operand::Array(v) => Ok(Cow::Borrowed(v)),
        Operand::Weak(v) => v.to_array(a.dtype()).map(Cow::Owned),
    };
    if let Some(m) = single_mask(a, index) {
        return mask::set(a, m, &*array()?);
    }
    let mut prepared = prepare(a.shape(), index)?;
    let subspace = match prepared.kind {
        Kind::Fancy => None,
        Kind::FancyView => Some(layout(a, &prepared.entries)?),
        Kind::View | Kind::Copy | Kind::Element => {
            // SAFETY: there are no index arrays.
            let view = unsafe { layout(a, &prepared.entries)?.into_view(a) };
            if let (Kind::Element, Operand::Array(v)) = (prepared.kind, value) {
                return create::assign_element(&view, &Nested::Array(v.clone()));
            }
            return view.assign_operand(value);
        }
    };
    let mut value = array()?;
    if arrays_overlap(a, &value) {
        value = Cow::Owned(value.copy_order(Order::A)?);
    }
    for entry in &mut prepared.entries {
        if let Entry::Fancy { index, .. } = entry
            && arrays_overlap(a, index)
        {
            *index = Cow::Owned(index.copy()?);
        }
    }
    if let (Kind::Fancy, [Entry::Fancy { index, .. }]) = (prepared.kind, &prepared.entries[..])
        && set_line(a, index, &value)?
    {
        return Ok(());
    }
    let map = MapIter::new(a, prepared, subspace)?;
    if !map.uses_subspace() {
        value = with_unit(value, a.dtype())?;
    }
    set_fancy(a, &map, &value)
}

/// Is this the dtype of times without a unit?
fn lacks_unit(dtype: &DType) -> bool {
    dtype.num().is_datetime() && dtype.datetime_meta().base == DateTimeUnit::Generic
}

/// Values for an array of times without a unit. NumPy's iterator over the positions gives such a
/// dtype the unit of the values, and the conversion from there fails even where one from the values
/// themselves does not.
fn with_unit<'a>(value: Cow<'a, NdArray>, dtype: &DType) -> Result<Cow<'a, NdArray>> {
    let from = value.dtype().num();
    let other_time = from.is_datetime() && from != dtype.num();
    let text = matches!(from, TypeNum::String | TypeNum::Unicode);
    let adapts = lacks_unit(dtype) && (other_time || text && dtype.num() == TypeNum::DateTime);
    Ok(if adapts { Cow::Owned(value.astype(dtype)?) } else { value })
}

fn set_fancy(a: &NdArray, map: &MapIter, value: &NdArray) -> Result<()> {
    let Some(strides) = map.value_strides(value) else { return Err(map.value_error(value)) };
    map.check_size()?;
    // Such values cannot be converted, which NumPy notices after wrong positions.
    let has_other_unit = lacks_unit(a.dtype())
        && value.dtype().num() == a.dtype().num()
        && !lacks_unit(value.dtype());
    if !map.uses_subspace() {
        // An iterator over the positions converts the values: a single one right away, even
        // if there are no positions.
        if cast_info(value.dtype(), a.dtype())?.is_none()
            && let Err(e) = get_cast(value.dtype(), a.dtype(), CastOpts::default())
        {
            if e.kind() == ErrorKind::Type {
                check_convertible(1, value, a.dtype(), false)?;
            }
            return Err(e);
        }
        if value.ndim() == 0 && !has_other_unit && !equiv_types(value.dtype(), a.dtype()) {
            // `astype` would keep the byte order of times without a unit.
            let converted = NdArray::zeros((), a.dtype())?;
            converted.assign(value)?;
            return set_fancy(a, map, &converted);
        }
    }
    if let Err(error) = map.check() {
        // NumPy prepares the conversion of single elements before it looks at the positions,
        // so that its warnings and errors come first.
        if !map.uses_subspace() && !has_other_unit {
            get_cast(value.dtype(), a.dtype(), CastOpts::default())?;
        }
        return Err(error);
    }
    // Converting and releasing objects can run code that changes the positions.
    let check = a.dtype().is_refcounted() || value.dtype().is_refcounted();
    let (fancy_st, sub_st) = strides.split_at(map.shape.len());
    let base = map.base;
    let mut source = Companion {
        ptr: value.data_ptr(),
        strides: fancy_st,
        aligned: value.is_aligned(),
        dtype: value.dtype(),
        loop_dtype: a.dtype(),
        access: Access::Read,
    };
    let Some(sub) = map.subspace.as_ref().filter(|_| map.uses_subspace()) else {
        // A single list of positions is used in the order that it has.
        let ordered = matches!(&map.arrays[..], [one] if one.ndim() == 1);
        let order = if ordered { NestOrder::KNoFlip } else { NestOrder::K };
        let mover = Mover::new(a.dtype(), a.dtype())?;
        // SAFETY: all positions were checked, and nothing overlaps with `a`.
        return unsafe {
            map.run(Some(source), order, check, |s| mover.scatter(base, s.offsets, s.ptr, s.step))
        };
    };
    // The values are converted when they are written.
    let cast = get_cast(value.dtype(), a.dtype(), CastOpts::default())?;
    (source.loop_dtype, source.aligned) = (source.dtype, true);
    if map.shape.contains(&0) || sub.size() == 0 {
        return Ok(());
    }
    let ops = [(base, &sub.strides[..]), (value.data_ptr(), sub_st)];
    let nest = PairNest::new(&sub.shape, ops, NestOrder::K);
    cast.checked(|| {
        // SAFETY: as above.
        unsafe {
            map.run(Some(source), NestOrder::C, check, |s| {
                for (k, &offset) in s.offsets.iter().enumerate() {
                    let from = s.ptr.wrapping_offset(k as isize * s.step);
                    nest.run([base.wrapping_offset(offset), from], |p, st, n| {
                        cast.call(p[1], st[1], p[0], st[0], n)
                    })?;
                }
                Ok(())
            })
        }
    })
}

/// `a[positions] = value` for an array with one axis, if nothing has to be converted and
/// both arrays have the same layout (`mapiter_trivial_set`).
fn set_line(a: &NdArray, index: &NdArray, value: &NdArray) -> Result<bool> {
    let Some(positions) = plain_positions(index) else { return Ok(false) };
    let step = match (index.ndim(), value.strides()) {
        (_, []) => 0,
        (1, [step]) if value.shape() == index.shape() => *step,
        _ if value.shape() == index.shape()
            && (index.is_c_contiguous() && value.is_c_contiguous()
                || index.is_f_contiguous() && value.is_f_contiguous()) =>
        {
            value.itemsize() as isize
        }
        _ => return Ok(false),
    };
    if !a.dtype().is_same(value.dtype()) && !equiv_types(a.dtype(), value.dtype()) {
        return Ok(false);
    }
    let line = Line { ptr: a.data_ptr(), stride: a.strides()[0], count: a.shape()[0] };
    // SAFETY: both arrays have `positions.count` elements, nothing overlaps with `a`, and
    // the positions are checked before they are used.
    unsafe {
        if let Some(bad) = positions.first_outside(line.count) {
            return Err(out_of_bounds(bad, Some(0), line.count));
        }
        let mover = Mover::new(value.dtype(), a.dtype())?;
        put_line(line, positions, value.data_ptr(), step, &mover)?;
    }
    Ok(true)
}

/// Where a value goes that is no array yet.
pub(super) enum Target {
    /// It is stored in a view, or in its only element.
    View(NdArray),
    Element(NdArray),
    /// It is stored in a new array, which can then be assigned as a whole.
    Space(NdArray),
    /// It becomes an array of its own shape, which is assigned.
    Any,
}

/// Find out what [`set`] would do with a value. Fails if the index is not valid.
pub(super) fn target(a: &NdArray, index: &[Index]) -> Result<Target> {
    if let Some(view) = fields(a, index)? {
        return Ok(Target::View(view));
    }
    if single_mask(a, index).is_some() {
        return Ok(Target::Any);
    }
    let prepared = prepare(a.shape(), index)?;
    let subspace = match prepared.kind {
        Kind::Fancy => None,
        _ => Some(layout(a, &prepared.entries)?),
    };
    match (prepared.kind, subspace) {
        // SAFETY: there are no index arrays.
        (Kind::View | Kind::Copy, Some(view)) => Ok(Target::View(unsafe { view.into_view(a) })),
        (Kind::Element, Some(view)) => Ok(Target::Element(unsafe { view.into_view(a) })),
        (_, subspace) if a.dtype().is_refcounted() => {
            // A list may be an element.
            let map = MapIter::new(a, prepared, subspace)?;
            let space = map.allocate(a.dtype())?;
            Ok(Target::Space(map.to_result(space)))
        }
        _ => Ok(Target::Any),
    }
}

/// The part of `a` that `index` selects, to be changed in place by `ufunc.at`. Masks and
/// slices without any index array are possible as well. Nothing may overlap with `a`.
pub(crate) fn walk<'a>(a: &NdArray, index: &'a [Index]) -> Result<MapIter<'a>> {
    let prepared = prepare(a.shape(), index)?;
    let subspace = match prepared.kind {
        Kind::Fancy => None,
        _ => Some(layout(a, &prepared.entries)?),
    };
    MapIter::new(a, prepared, subspace)
}
