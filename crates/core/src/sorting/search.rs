//! `np.searchsorted` (`PyArray_SearchSorted` of `multiarray/item_selection.c`,
//! `common/npy_binsearch.h`).

use std::cell::RefCell;
use std::cmp::Ordering;
use std::str::FromStr;

use rustynumpy_math::sorting::string::{Bytes, Ucs4};
use rustynumpy_math::sorting::{
    self as math, ArgSearchError, Side, SorterOutOfRange, generic, string,
};

use super::kernel::with_sort_key;
use crate::args::{Casting, Order};
use crate::array::{NdArray, require_cast};
use crate::create::{IntoArray, asarray};
use crate::dtype::{DType, TypeNum, promote_types};
use crate::dtype_ops;
use crate::error::{Error, ErrorKind, Result};
use crate::{bail, err};

/// Which place to choose among elements equal to the key (`side=` of `np.searchsorted`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SearchSide {
    /// `"left"`: before the equal elements, `a[i-1] < v <= a[i]`.
    #[default]
    Left,
    /// `"right"`: after the equal elements, `a[i-1] <= v < a[i]`.
    Right,
}

impl FromStr for SearchSide {
    type Err = Error;
    fn from_str(s: &str) -> Result<SearchSide> {
        match s {
            "left" => Ok(SearchSide::Left),
            "right" => Ok(SearchSide::Right),
            _ if s.starts_with(['l', 'L', 'r', 'R']) => {
                bail!(Value, "search side must be one of 'left' or 'right'")
            }
            _ => bail!(
                Value,
                "search side must be 'left' or 'right' (got {})",
                super::python_repr(s)
            ),
        }
    }
}

/// Options of [`searchsorted_with`].
#[derive(Clone, Debug, Default)]
pub struct SearchsortedOpts {
    /// Where to put a key among equal elements.
    pub side: SearchSide,
    /// Integers that bring the array into ascending order, usually the result of
    /// [`argsort`](super::argsort). Without them the array must be sorted already.
    pub sorter: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Find the places where elements `v` belong in the sorted array `a`:
/// `np.searchsorted(a, v)`.
///
/// `v` can be a number, a list or an array; the `int64` result has its shape. Both sides are
/// converted to their common dtype first.
///
/// ```
/// use rustynumpy_core::{create::array, sorting::searchsorted};
/// let a = array([1.0, 2.0, 2.0, 5.0])?;
/// assert_eq!(searchsorted(&a, 2.0)?.to_vec::<i64>()?, [1]);
/// assert_eq!(searchsorted(&a, [9, 0])?.to_vec::<i64>()?, [4, 0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn searchsorted(a: &NdArray, v: impl IntoArray) -> Result<NdArray> {
    a.searchsorted(v)
}

/// `np.searchsorted(a, v, side, sorter)`
pub fn searchsorted_with(
    a: &NdArray,
    v: impl IntoArray,
    opts: &SearchsortedOpts,
) -> Result<NdArray> {
    a.searchsorted_with(v, opts)
}

impl NdArray {
    /// `a.searchsorted(v)`: see [`searchsorted`].
    pub fn searchsorted(&self, v: impl IntoArray) -> Result<NdArray> {
        self.searchsorted_with(v, &SearchsortedOpts::default())
    }

    /// `a.searchsorted(v, side, sorter)`: see [`searchsorted`].
    pub fn searchsorted_with(&self, v: impl IntoArray, opts: &SearchsortedOpts) -> Result<NdArray> {
        let side = match opts.side {
            SearchSide::Left => Side::Left,
            SearchSide::Right => Side::Right,
        };
        search(self, &asarray(v)?, side, opts.sorter.as_ref())
    }
}

/// The dtype in which two arrays are compared: objects if nothing else has room for both.
fn common_dtype(keys: &DType, a: &DType) -> Result<DType> {
    let dtype = match promote_types(keys, a) {
        Err(e) if e.kind() == ErrorKind::DTypePromotion => DType::OBJECT,
        other => other?,
    };
    Ok(if dtype.is_swapped() { dtype.to_native() } else { dtype })
}

/// `a` as `dtype`, if that is a safe conversion. The result is contiguous if asked for.
fn convert(a: &NdArray, dtype: &DType, contiguous: bool) -> Result<NdArray> {
    if a.dtype().is_same(dtype) && (!contiguous || a.is_c_contiguous()) {
        return Ok(a.clone());
    }
    require_cast(a.dtype(), dtype, Casting::Safe, a.ndim() == 0)?;
    a.converted(dtype, Order::C)
}

fn search(a: &NdArray, keys: &NdArray, side: Side, sorter: Option<&NdArray>) -> Result<NdArray> {
    let dtype = common_dtype(keys.dtype(), a.dtype())?;
    if dtype_ops::sort_order(&dtype).is_none() {
        return Err(dtype_ops::no_search());
    }
    let keys = convert(keys, &dtype, true)?;
    match a.ndim() {
        0 => bail!(Value, "object of too small depth for desired array"),
        1 => {}
        _ => bail!(Value, "object too deep for desired array"),
    }
    // Reading the array from end to end once pays off if it is searched often.
    let a = convert(a, &dtype, keys.size() > a.size())?;
    let sorter = sorter.map(|s| prepare_sorter(s, a.size())).transpose()?;
    // SAFETY: the search writes one index for every key.
    let out = unsafe { NdArray::uninit_numbers(keys.shape(), &DType::I64, Order::C)? };
    // SAFETY: the arrays have the same native dtype and the sorter is as long as `a`.
    unsafe { run(&dtype, &a, &keys, side, sorter.as_ref(), &out)? };
    Ok(out)
}

fn prepare_sorter(sorter: &NdArray, n: usize) -> Result<NdArray> {
    if sorter.ndim() != 1 {
        bail!(Type, "could not parse sorter argument");
    }
    if !sorter.dtype().num().is_integer() {
        bail!(Type, "sorter must only contain integers");
    }
    let sorter = convert(sorter, &DType::I64, false)
        .map_err(|_| err!(Value, "could not parse sorter argument"))?;
    if sorter.size() != n {
        bail!(Value, "sorter.size must equal a.size");
    }
    Ok(sorter)
}

fn out_of_range(_: SorterOutOfRange) -> Error {
    err!(Value, "Sorter index out of range.")
}

/// Search `a` for all keys and write the places to `out`.
///
/// # Safety
/// `a`, `keys` and `out` must be as [`search`] prepares them: the first two of the native
/// `dtype`, the last two contiguous.
unsafe fn run(
    dtype: &DType,
    a: &NdArray,
    keys: &NdArray,
    side: Side,
    sorter: Option<&NdArray>,
    out: &NdArray,
) -> Result<()> {
    let size = dtype.itemsize();
    let (arr, arr_step, n) = (a.data_ptr().cast_const(), a.strides()[0], a.size());
    let (key, key_step, m) = (keys.data_ptr().cast_const(), size as isize, keys.size());
    let (to, to_step) = (out.data_ptr(), size_of::<i64>() as isize);
    let sorter = sorter.map(|s| (s.data_ptr().cast_const(), s.strides()[0]));
    macro_rules! search {
        ($plain:path, $sorted:path) => {
            match sorter {
                None => $plain(side, arr, arr_step, n, key, key_step, m, to, to_step),
                Some((s, step)) => {
                    $sorted(side, arr, arr_step, n, key, key_step, m, s, step, to, to_step)
                        .map_err(out_of_range)?
                }
            }
        };
        (strings $C:ty) => {
            match sorter {
                None => string::searchsorted::<$C>(
                    side, size, arr, arr_step, n, key, key_step, m, to, to_step,
                ),
                Some((s, step)) => string::argsearchsorted::<$C>(
                    side, size, arr, arr_step, n, key, key_step, m, s, step, to, to_step,
                )
                .map_err(out_of_range)?,
            }
        };
    }
    // SAFETY: pointers, lengths and steps describe the arrays.
    unsafe {
        with_sort_key!(
            dtype.num(),
            T => search!(math::searchsorted::<T>, math::argsearchsorted::<T>),
            _ => match dtype.num() {
                TypeNum::String => search!(strings Bytes),
                TypeNum::Unicode => search!(strings Ucs4),
                _ => {
                    let order = dtype_ops::require_order(dtype)?;
                    match sorter {
                        None => generic::binsearch(
                            side,
                            arr,
                            arr_step,
                            n,
                            key,
                            key_step,
                            m,
                            to,
                            to_step,
                            &mut |a, b| order.compare(a, b),
                            &mut |a, b| order.compare(a, b),
                        )?,
                        Some((s, step)) => {
                            // A bad sorter is reported rather than an earlier error of a
                            // comparison, so the search goes on. Objects are not compared
                            // any more then.
                            let failed = RefCell::new(None);
                            let compare = |a, b| {
                                if failed.borrow().is_some() && dtype.num() != TypeNum::VString {
                                    return Ok(Ordering::Equal);
                                }
                                order.compare(a, b).or_else(|e| {
                                    failed.borrow_mut().get_or_insert(e);
                                    Ok(Ordering::Equal)
                                })
                            };
                            generic::argbinsearch(
                                side,
                                arr,
                                arr_step,
                                n,
                                key,
                                key_step,
                                m,
                                s,
                                step,
                                to,
                                to_step,
                                &mut { compare },
                                &mut { compare },
                            )
                            .map_err(|e| match e {
                                ArgSearchError::SorterOutOfRange => out_of_range(SorterOutOfRange),
                                ArgSearchError::Compare(e) => e,
                            })?;
                            if let Some(e) = failed.into_inner() {
                                return Err(e);
                            }
                        }
                    }
                }
            }
        )
    }
    Ok(())
}
