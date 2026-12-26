//! `searchsorted`.
//!
//! Ported from `PyArray_SearchSorted` in `multiarray/item_selection.c`. The searches
//! are in [`sort_kernels`](crate::sort_kernels).

use super::compare::{Comparator, chars};
use super::convert::{Converted, check_one_dimensional, check_safe_cast, convert};
use crate::alloc::Allocated;
use crate::dtype::user::UserType;
use crate::dtype::{DType, TypeNum, can_cast_types, promote_types, requested_class};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order, SearchSide};
use crate::match_numeric;
use crate::raw::RawArray;
use crate::sort_kernels::strings::{self, Chars};
use crate::sort_kernels::{
    self as kernels, Datetime64, IndexOutOfRange, SearchError, Side, SortKey, generic,
};
use std::convert::Infallible;

/// The dtype in which `searchsorted` compares keys with the elements of an array:
/// their common dtype, or `object` if there is none.
pub fn search_dtype(haystack: &DType, keys: &DType) -> DType {
    promote_types(keys, haystack).map_or_else(|_| DType::object(), |common| common.to_native())
}

/// What an array is converted to before the search: the common dtype. But a time without a
/// unit fits any array for NumPy, so that a duration can be searched among dates.
fn searched_as(array: &DType, common: &DType) -> DType {
    let fits = array.num().is_datetime() && requested_class(common).is_some();
    if fits {
        array.to_native()
    } else {
        common.clone()
    }
}

/// The arguments of the kernels.
#[derive(Clone, Copy)]
struct Search {
    haystack: *const u8,
    /// Contiguous elements.
    keys: *const u8,
    /// Data and stride of the sorter, which has as many elements as the haystack.
    sorter: Option<(*const u8, isize)>,
    out: *mut u8,
    len: isize,
    num_keys: isize,
    stride: isize,
    itemsize: isize,
    side: Side,
}

/// The distance of the results.
const STEP: isize = size_of::<isize>() as isize;

impl Search {
    /// # Safety
    /// The arrays must be as described, have elements of type `T`, and room for as many
    /// results as there are keys.
    unsafe fn typed<T: SortKey>(self) -> Result<(), IndexOutOfRange> {
        let (a, keys, out, side) = (self.haystack, self.keys, self.out, self.side);
        let (len, n, stride, size) = (self.len, self.num_keys, self.stride, self.itemsize);
        // SAFETY: guaranteed by the caller.
        unsafe {
            match self.sorter {
                None => {
                    kernels::searchsorted::<T>(a, keys, out, len, n, stride, size, STEP, side);
                    Ok(())
                }
                Some((sorter, step)) => kernels::argsearchsorted::<T>(
                    a, keys, sorter, out, len, n, stride, size, step, STEP, side,
                ),
            }
        }
    }

    /// # Safety
    /// As for [`typed`](Self::typed) with strings.
    unsafe fn text(self, chars: Chars) -> Result<(), IndexOutOfRange> {
        let (a, keys, out, side) = (self.haystack, self.keys, self.out, self.side);
        let (len, n, stride, size) = (self.len, self.num_keys, self.stride, self.itemsize);
        let width = size as usize;
        // SAFETY: guaranteed by the caller.
        unsafe {
            match self.sorter {
                None => {
                    strings::searchsorted(
                        a, keys, out, len, n, stride, size, STEP, width, chars, side,
                    );
                    Ok(())
                }
                Some((sorter, step)) => strings::argsearchsorted(
                    a, keys, sorter, out, len, n, stride, size, step, STEP, width, chars, side,
                ),
            }
        }
    }

    /// Like NumPy, goes on after a comparison that failed. An index that is out of
    /// range takes precedence over that.
    ///
    /// # Safety
    /// As for [`typed`](Self::typed) with elements that `cmp` can compare.
    unsafe fn generic(self, cmp: &Comparator) -> Result<()> {
        let (a, keys, out, side) = (self.haystack, self.keys, self.out, self.side);
        let (len, n, stride, size) = (self.len, self.num_keys, self.stride, self.itemsize);
        let mut error = None;
        // SAFETY: guaranteed by the caller.
        let result: Result<(), SearchError<Infallible>> = unsafe {
            let cmp = |_, a, b| Ok(cmp.order(a, b, &mut error));
            match self.sorter {
                None => generic::searchsorted(a, keys, out, len, n, stride, size, STEP, side, cmp)
                    .map_err(SearchError::Compare),
                Some((sorter, step)) => generic::argsearchsorted(
                    a, keys, sorter, out, len, n, stride, size, step, STEP, side, cmp,
                ),
            }
        };
        match (result, error) {
            (Err(SearchError::IndexOutOfRange), _) => Err(out_of_range(IndexOutOfRange)),
            (_, Some(error)) => Err(error),
            _ => Ok(()),
        }
    }
}

fn out_of_range(error: IndexOutOfRange) -> Error {
    Error::value(error.to_string())
}

/// Finds where in a sorted array to insert keys to keep it sorted
/// (`ndarray.searchsorted`, `PyArray_SearchSorted`).
///
/// The result has the shape of `keys` and type `intp`. With [`SearchSide::Left`] a key
/// goes before elements that are equal to it, with [`SearchSide::Right`] after them.
/// `sorter` contains the indices that sort the array if it is not sorted itself.
///
/// Both arrays are converted to [`search_dtype`] first. NumPy finds that dtype while it
/// turns the argument of `searchsorted` into an array, which should be done with this
/// dtype right away.
///
/// # Safety
/// The arrays must be readable. Searching among objects requires the host's
/// interpreter lock.
pub unsafe fn searchsorted(
    haystack: &RawArray,
    keys: &RawArray,
    side: SearchSide,
    sorter: Option<&RawArray>,
) -> Result<Allocated> {
    let dtype = search_dtype(&haystack.dtype, &keys.dtype);
    if dtype.user().is_some_and(UserType::is_unordered) {
        return Err(Error::type_("compare not supported for type"));
    }
    let wanted = searched_as(&keys.dtype, &dtype);
    check_safe_cast(keys, &wanted)?;
    // SAFETY: guaranteed by the caller.
    let keys = unsafe { convert(keys, &wanted, true)? };

    check_one_dimensional(haystack)?;
    let wanted = searched_as(&haystack.dtype, &dtype);
    check_safe_cast(haystack, &wanted)?;
    // If there are more keys than elements, a contiguous copy of the elements makes
    // better use of the cache.
    let contiguous = keys.size() > haystack.size();
    // SAFETY: guaranteed by the caller.
    let haystack = unsafe { convert(haystack, &wanted, contiguous)? };

    let sorter = match sorter {
        None => None,
        // SAFETY: guaranteed by the caller.
        Some(sorter) => Some(unsafe { convert_sorter(sorter, haystack.size())? }),
    };
    let sorter = sorter.as_deref();

    let out = Allocated::uninit(&keys.shape, DType::intp(), Order::C)?;
    let side = match side {
        SearchSide::Left => Side::Left,
        SearchSide::Right => Side::Right,
    };
    let search = Search {
        haystack: haystack.data,
        keys: keys.data,
        sorter: sorter.map(|sorter| (sorter.data.cast_const(), sorter.strides[0])),
        out: out.data,
        len: haystack.size() as isize,
        num_keys: keys.size() as isize,
        stride: haystack.strides[0],
        itemsize: dtype.itemsize() as isize,
        side,
    };
    // SAFETY: the arrays were converted to this type.
    unsafe {
        match dtype.num() {
            TypeNum::Datetime | TypeNum::Timedelta => search.typed::<Datetime64>(),
            num => match_numeric!(num, T => search.typed::<T>(), _ => match chars(&dtype) {
                Some(chars) => search.text(chars),
                None => return search.generic(&Comparator::new(&dtype)?).map(|()| out),
            }),
        }
    }
    .map_err(out_of_range)?;
    Ok(out)
}

/// # Safety
/// The array must be readable.
unsafe fn convert_sorter(sorter: &RawArray, size: usize) -> Result<Converted<'_>> {
    if sorter.ndim() != 1 {
        return Err(Error::type_("could not parse sorter argument"));
    }
    if !sorter.dtype.num().is_integer() {
        return Err(Error::type_("sorter must only contain integers"));
    }
    if !can_cast_types(&sorter.dtype, &DType::intp(), Casting::Safe) {
        return Err(Error::value("could not parse sorter argument"));
    }
    // SAFETY: guaranteed by the caller.
    let sorter = unsafe { convert(sorter, &DType::intp(), false)? };
    if sorter.size() != size {
        return Err(Error::value("sorter.size must equal a.size"));
    }
    Ok(sorter)
}
