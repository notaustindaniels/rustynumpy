//! `sort` and `argsort`.
//!
//! Ported from `PyArray_Sort` and `PyArray_ArgSort` in
//! `multiarray/item_selection.c`, and from the `order` argument of the array
//! methods in `multiarray/methods.c`.

use super::lanes::{check_axis, check_writeable, index_lanes, permute_lanes};
use super::sorter::Sorter;
use crate::alloc::Allocated;
use crate::dims::normalize_axis;
use crate::dtype::{DType, Field, ItemFlags, TypeNum};
use crate::error::{Error, Result};
use crate::flags::SortFlags;
use crate::raw::RawArray;
use crate::sort_kernels::SortKind;

/// Chooses the sort for a dtype and `kind=`, `stable=` and `descending=`. `what` is
/// `sort` or `argsort`.
fn sorter(dtype: &DType, flags: SortFlags, what: &str) -> Result<Sorter> {
    // Heapsort is an alias of the default.
    let flags = flags.without(SortFlags::HEAP);
    let kind = if flags.contains(SortFlags::STABLE) {
        SortKind::Stable
    } else {
        SortKind::Quick
    };
    let descending = flags.contains(SortFlags::DESCENDING);
    let unavailable = || {
        Err(Error::type_(format!(
            "no current {what} function meets the requirements"
        )))
    };
    match dtype.num() {
        TypeNum::User(user) => {
            if let Some(method) = user.class().sort() {
                return Sorter::with_method(method, dtype, flags);
            }
            let sorter = Sorter::new(dtype, kind, false)?;
            return if descending {
                unavailable()
            } else {
                Ok(sorter)
            };
        }
        TypeNum::VString if descending => return Err(Error::runtime("unsupported sort kind")),
        TypeNum::Object | TypeNum::Void if descending => return unavailable(),
        _ => {}
    }
    Sorter::new(dtype, kind, descending)
}

/// Sorts an array in place along an axis (`ndarray.sort`, `PyArray_Sort`).
///
/// NaN and NaT go to the end, also in descending order. All types can be sorted in
/// ascending order. Descending order is not available for objects, `void` and
/// `StringDType`.
///
/// If comparing two objects fails, the error is returned once the array is in some
/// order; no element is lost.
///
/// # Safety
/// The array must be readable and writable. Sorting objects requires the host's
/// interpreter lock.
pub unsafe fn sort(array: &RawArray, axis: isize, flags: SortFlags) -> Result<()> {
    let axis = normalize_axis(axis, array.ndim())?;
    check_writeable(array, "sort array")?;
    let sorter = sorter(&array.dtype, flags, "sort")?;
    let len = array.shape[axis] as usize;
    // SAFETY: guaranteed by the caller.
    unsafe { permute_lanes(array, axis, |lane| sorter.sort(lane, len)) }
}

/// Fails if [`argsort`] cannot sort elements of this type with these flags. NumPy
/// reports this before a wrong axis.
pub fn check_argsort(dtype: &DType, flags: SortFlags) -> Result<()> {
    sorter(dtype, flags, "argsort").map(drop)
}

/// The indices that sort an array along an axis, or its elements in C order for
/// `None` (`ndarray.argsort`, `PyArray_ArgSort`).
///
/// The result has type `intp`, the shape of the array, and one dimension if the
/// array has none. See [`sort`] for the order.
///
/// # Safety
/// The array must be readable. Sorting objects requires the host's interpreter
/// lock.
pub unsafe fn argsort(
    array: &RawArray,
    axis: Option<isize>,
    flags: SortFlags,
) -> Result<Allocated> {
    let sorter = sorter(&array.dtype, flags, "argsort")?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (array, axis) = check_axis(array, axis)?;
        index_lanes(&array, axis, |lane, perm| sorter.argsort(lane, perm))
    }
}

/// The dtype to sort with when `order=` names the fields to compare first: the same
/// layout with another order of the fields (`_newnames` in `_core/_internal.py`).
///
/// Fields that are not mentioned follow in their old order, to break ties. Use the
/// result in place of the array's own dtype for `sort`, `argsort`, `partition` and
/// `argpartition`.
pub fn with_field_order(dtype: &DType, order: &[&str]) -> Result<DType> {
    let Some(fields) = dtype.fields() else {
        return Err(Error::value(
            "Cannot specify order when the array has no fields.",
        ));
    };
    let mut rest: Vec<&Field> = fields.iter().collect();
    let mut sorted: Vec<Field> = Vec::with_capacity(fields.len());
    for name in order {
        let Some(i) = rest.iter().position(|f| *f.name == **name) else {
            let seen = sorted.iter().any(|f| *f.name == **name);
            let problem = if seen { "duplicate" } else { "unknown" };
            return Err(Error::value(format!("{problem} field name: {name}")));
        };
        sorted.push(rest.remove(i).clone());
    }
    sorted.extend(rest.into_iter().cloned());
    let aligned = dtype.flags().contains(ItemFlags::ALIGNED_STRUCT);
    Ok(DType::structured_unchecked(
        sorted,
        dtype.itemsize(),
        dtype.alignment(),
        aligned,
    ))
}
