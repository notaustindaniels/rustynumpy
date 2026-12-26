//! `partition` and `argpartition`.
//!
//! Ported from `PyArray_Partition`, `PyArray_ArgPartition` and
//! `partition_prep_kth_array` in `multiarray/item_selection.c`.

use super::lanes::{check_axis, check_writeable, index_lanes, permute_lanes};
use super::sorter::Sorter;
use crate::alloc::Allocated;
use crate::dims::normalize_axis;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::match_numeric;
use crate::raw::RawArray;
use crate::sort_kernels::{self as kernels, SortKey, SortKind};
use crate::transfer;

/// Fails if `kth` is not a list of positions. The array methods check this before
/// everything else, when they turn the argument into an array.
fn check_depth(kth: &RawArray) -> Result<()> {
    if kth.ndim() > 1 {
        return Err(Error::value("object too deep for desired array"));
    }
    Ok(())
}

/// Reads and checks the positions to partition around. The result is sorted.
///
/// # Safety
/// `kth` must be readable.
unsafe fn prepare_kth(kth: &RawArray, array: &RawArray, axis: usize) -> Result<Vec<usize>> {
    if kth.dtype.num().is_bool() {
        return Err(Error::value("Booleans unacceptable as partition index"));
    }
    if !kth.dtype.num().is_integer() {
        return Err(Error::type_("Partition index must be integer"));
    }
    // SAFETY: the copy is contiguous and of this type.
    let copy = unsafe { transfer::to_new(kth, &DType::intp(), Order::C)? };
    // SAFETY: as above.
    let kth = unsafe { std::slice::from_raw_parts(copy.data.cast::<isize>(), copy.size()) };
    if array.size() == 0 {
        // NumPy does not check bounds here, and there is nothing to do.
        return Ok(Vec::new());
    }
    let mut kth = kernels::prepare_kth(kth, array.shape[axis] as usize)
        .map_err(|e| Error::value(e.to_string()))?;
    if let [k] = kth[..]
        && array.dtype.num() == TypeNum::LongDouble
    {
        // NumPy does not partition long doubles with vector instructions, which arrange
        // the other elements differently. The kernels only do it for one position.
        kth.push(k);
    }
    Ok(kth)
}

/// How to partition contiguous elements of one dtype.
enum Method {
    Typed {
        partition: unsafe fn(*mut u8, usize, &[usize]),
        argpartition: unsafe fn(*const u8, &mut [isize], &[usize]),
    },
    /// Types without a partial sort are sorted entirely.
    Sort(Sorter),
}

unsafe fn partition_typed<T: SortKey>(data: *mut u8, n: usize, kth: &[usize]) {
    // SAFETY: the caller passes `n` aligned elements of this type.
    kernels::partition(
        unsafe { std::slice::from_raw_parts_mut(data.cast::<T>(), n) },
        kth,
    );
}

unsafe fn argpartition_typed<T: SortKey>(data: *const u8, perm: &mut [isize], kth: &[usize]) {
    // SAFETY: the caller passes one aligned element of this type for each index.
    let values = unsafe { std::slice::from_raw_parts(data.cast::<T>(), perm.len()) };
    kernels::argpartition(values, perm, kth);
}

impl Method {
    fn new(dtype: &DType) -> Result<Method> {
        fn typed<T: SortKey>() -> Method {
            Method::Typed {
                partition: partition_typed::<T>,
                argpartition: argpartition_typed::<T>,
            }
        }
        Ok(match_numeric!(dtype.num(), T => typed::<T>(), _ => {
            Method::Sort(Sorter::new(dtype, SortKind::Quick, false)?)
        }))
    }
}

/// Rearranges the elements of an array along an axis so that those at the positions
/// in `kth` are where a sort would put them, with nothing larger before and nothing
/// smaller after them (`ndarray.partition`, `PyArray_Partition`).
///
/// `kth` is an integer or a list of integers. Negative ones count from the end.
///
/// # Safety
/// The array must be readable and writable, and `kth` readable. Comparing objects
/// requires the host's interpreter lock.
pub unsafe fn partition(array: &RawArray, kth: &RawArray, axis: isize) -> Result<()> {
    check_depth(kth)?;
    let axis = normalize_axis(axis, array.ndim())?;
    check_writeable(array, "partition array")?;
    let method = Method::new(&array.dtype)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let kth = prepare_kth(kth, array, axis)?;
        let len = array.shape[axis] as usize;
        permute_lanes(array, axis, |lane| match &method {
            Method::Typed { partition, .. } => {
                partition(lane, len, &kth);
                Ok(())
            }
            Method::Sort(sorter) => sorter.sort(lane, len),
        })
    }
}

/// The indices that [`partition`] an array along an axis, or its elements in C order
/// for `None` (`ndarray.argpartition`, `PyArray_ArgPartition`).
///
/// # Safety
/// The arrays must be readable. Comparing objects requires the host's interpreter
/// lock.
pub unsafe fn argpartition(
    array: &RawArray,
    kth: &RawArray,
    axis: Option<isize>,
) -> Result<Allocated> {
    check_depth(kth)?;
    let method = Method::new(&array.dtype)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (array, axis) = check_axis(array, axis)?;
        let kth = prepare_kth(kth, &array, axis)?;
        index_lanes(&array, axis, |lane, perm| match &method {
            Method::Typed { argpartition, .. } => {
                argpartition(lane, perm, &kth);
                Ok(())
            }
            Method::Sort(sorter) => sorter.argsort(lane, perm),
        })
    }
}
