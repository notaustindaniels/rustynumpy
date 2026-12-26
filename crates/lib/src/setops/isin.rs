//! `np.isin` and `np.setdiff1d`.

use std::str::FromStr;

use rustynumpy_core::create::LikeOpts;
use rustynumpy_core::create::{IntoArray, asarray, concatenate, ones_like_with, zeros_like_with};
use rustynumpy_core::sorting::argsort_with;
use rustynumpy_core::{DType, Element, Error, NdArray, Result, bail, s, ufuncs, with_integer_type};

use super::unique::{UniqueOpts, unique, unique_with};
use super::{SetOpts, stable};

/// Algorithm of [`isin_with`] (`kind=`). It has no influence on the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum IsinKind {
    /// Sort both arrays.
    Sort,
    /// Look integers up in a table that covers their range.
    Table,
}

impl FromStr for IsinKind {
    type Err = Error;
    fn from_str(s: &str) -> Result<IsinKind> {
        match s {
            "sort" => Ok(IsinKind::Sort),
            "table" => Ok(IsinKind::Table),
            _ => bail!(Value, "Invalid kind: '{s}'. Please use None, 'sort' or 'table'."),
        }
    }
}

/// Options of [`isin_with`].
#[derive(Clone, Debug, Default)]
pub struct IsinOpts {
    /// Both arrays have no element twice, which makes sorting faster. If that is not true, the
    /// result can be wrong.
    pub assume_unique: bool,
    /// Tell which elements are *not* in the other array.
    pub invert: bool,
    /// Chosen by speed and use of memory if not given.
    pub kind: Option<IsinKind>,
    #[doc(hidden)]
    pub __more: (),
}

/// Which elements of the first array are also in the second one: `np.isin(element,
/// test_elements)`. The result has the shape of the first.
///
/// ```
/// use rustynumpy_lib::setops::isin;
/// assert_eq!(isin([0i64, 2, 4, 6], [1i64, 2, 4])?.to_vec::<bool>()?, [false, true, true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn isin(element: impl IntoArray, test_elements: impl IntoArray) -> Result<NdArray> {
    isin_with(element, test_elements, &IsinOpts::default())
}

/// `np.isin(element, test_elements, assume_unique, invert, kind=kind)`
pub fn isin_with(
    element: impl IntoArray,
    test_elements: impl IntoArray,
    opts: &IsinOpts,
) -> Result<NdArray> {
    let element = asarray(element)?;
    let flat = isin_flat(&element.ravel()?, &asarray(test_elements)?.ravel()?, opts)?;
    flat.reshape(element.shape().iter().map(|&n| n as isize).collect::<Vec<_>>())
}

/// Elements of the first array that are not in the second one: `np.setdiff1d(ar1, ar2)`.
/// Sorted, and without duplicates.
///
/// ```
/// use rustynumpy_lib::setops::setdiff1d;
/// assert_eq!(setdiff1d([1i64, 2, 3, 2, 4, 1], [3i64, 4, 5, 6])?.to_vec::<i64>()?, [1, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn setdiff1d(ar1: impl IntoArray, ar2: impl IntoArray) -> Result<NdArray> {
    setdiff1d_with(ar1, ar2, &SetOpts::default())
}

/// `np.setdiff1d(ar1, ar2, assume_unique)`. With `assume_unique` the order is that of `ar1`.
pub fn setdiff1d_with(ar1: impl IntoArray, ar2: impl IntoArray, opts: &SetOpts) -> Result<NdArray> {
    let (mut ar1, mut ar2) = (asarray(ar1)?, asarray(ar2)?);
    if opts.assume_unique {
        (ar1, ar2) = (ar1.ravel()?, ar2.ravel()?);
    } else {
        (ar1, ar2) = (unique(&ar1)?, unique(&ar2)?);
    }
    let opts = IsinOpts { assume_unique: true, invert: true, ..Default::default() };
    let keep = isin_flat(&ar1, &ar2, &opts)?;
    ar1.i(keep)
}

/// `_isin` for one-dimensional arrays.
fn isin_flat(ar1: &NdArray, ar2: &NdArray, opts: &IsinOpts) -> Result<NdArray> {
    let is_int = |a: &NdArray| a.dtype().num().is_integer() || a.dtype().num().is_bool();
    if is_int(ar1) && is_int(ar2) && opts.kind != Some(IsinKind::Sort) {
        if let Some(found) = by_table(ar1, ar2, opts)? {
            return Ok(found);
        }
    } else if opts.kind == Some(IsinKind::Table) {
        bail!(
            Value,
            "The 'table' method is only supported for boolean or integer arrays. Please select \
             'sort' or None for kind."
        );
    }

    let (n1, n2) = (ar1.size(), ar2.size());
    // Few elements are faster to compare one after the other, and objects may have no order.
    let objects = ar1.dtype().has_object() || ar2.dtype().has_object();
    if (n2 as f64) < 10.0 * (n1 as f64).powf(0.145) || objects {
        let mask = NdArray::zeros(n1, DType::BOOL)?;
        if opts.invert {
            mask.fill(true)?;
        }
        for i in 0..n2 {
            // Objects stay in an array, so that sequences among them are not looked into.
            let one = if objects { ar2.i(s![i..i + 1])? } else { ar2.i(i)? };
            let (ufunc, equal) = if opts.invert {
                (&ufuncs::BITWISE_AND, ar1.ne(one)?)
            } else {
                (&ufuncs::BITWISE_OR, ar1.eq(one)?)
            };
            ufunc.call_into([(&mask).into(), equal.into()], &mask)?;
        }
        return Ok(mask);
    }

    let mut inverse = None;
    let (mut first, mut second) = (ar1.clone(), ar2.clone());
    if !opts.assume_unique {
        let u = unique_with(ar1, &UniqueOpts { return_inverse: true, ..Default::default() })?;
        (first, inverse) = (u.values, u.inverse);
        second = unique(ar2)?;
    }
    let all = concatenate(&[&first, &second], 0)?;
    // Equal elements of the first array come before those of the second one.
    let order = argsort_with(&all, -1, &stable())?;
    let sorted = all.i(&order)?;
    let (later, earlier) = (sorted.i(s![1..])?, sorted.i(s![..-1])?);
    let flag = if opts.invert { later.ne(&earlier)? } else { later.eq(&earlier)? };
    let flag = concatenate(&[flag, NdArray::from([opts.invert])], 0)?;
    let found = NdArray::zeros(all.size(), DType::BOOL)?;
    found.set_i(&order, flag)?;
    match inverse {
        Some(inverse) => found.i(inverse),
        None => found.i(s![..n1]),
    }
}

/// Look integers up in a table of all numbers from the smallest to the largest of `ar2`.
/// `None` if sorting is better, because the table would be too large.
fn by_table(ar1: &NdArray, ar2: &NdArray, opts: &IsinOpts) -> Result<Option<NdArray>> {
    let like = LikeOpts { dtype: Some(DType::BOOL), ..Default::default() };
    let out = if opts.invert { ones_like_with(ar1, &like)? } else { zeros_like_with(ar1, &like)? };
    if ar2.size() == 0 {
        return Ok(Some(out));
    }
    let (ar1, ar2) = (plain(ar1)?, plain(ar2)?);
    // SAFETY (here and below): the kernels stay within the arrays, whose dtype is that of `T`,
    // and call no foreign code.
    let (min, max) = with_integer_type!(ar2.dtype().num(),
        T => unsafe { extremes::<T>(&ar2) }, _ => unreachable!());
    let limit = with_integer_type!(ar2.dtype().num(), T => T::limits().1, _ => unreachable!());
    let range = max - min;
    let small = range <= 6 * (ar1.size() as i128 + ar2.size() as i128);
    if range > limit || !small && opts.kind != Some(IsinKind::Table) {
        if opts.kind == Some(IsinKind::Table) {
            bail!(
                Runtime,
                "You have specified kind='table', but the range of values in `ar2` or `ar1` \
                 exceed the maximum integer of the datatype. Please set `kind` to None or 'sort'."
            );
        }
        return Ok(None);
    }
    let Some(length) = usize::try_from(range + 1).ok().filter(|&n| n <= isize::MAX as usize) else {
        bail!(Value, "Maximum allowed dimension exceeded");
    };
    let table = NdArray::zeros(length, DType::BOOL)?;
    if opts.invert {
        table.fill(true)?;
    }
    with_integer_type!(ar2.dtype().num(),
        T => unsafe { mark::<T>(&ar2, min, table.data_ptr(), !opts.invert) },
        _ => unreachable!());
    with_integer_type!(ar1.dtype().num(),
        T => unsafe { look_up::<T>(&ar1, min, max, table.data_ptr(), out.data_ptr()) },
        _ => unreachable!());
    Ok(Some(out))
}

/// The same numbers in native byte order, truth values as 0 and 1.
fn plain(a: &NdArray) -> Result<NdArray> {
    if a.dtype().num().is_bool() {
        a.astype(DType::U8)
    } else if a.dtype().is_swapped() {
        a.astype(a.dtype().to_native())
    } else {
        Ok(a.clone())
    }
}

trait Integer: Element + Ord {
    fn wide(self) -> i128;
    /// Of a number that fits.
    fn narrow(v: i128) -> Self;
    fn limits() -> (i128, i128);
    /// `self - base`, which is known to be neither negative nor larger than the type's maximum.
    fn distance(self, base: Self) -> usize;
}
macro_rules! integers {
    ($($t:ty)*) => {$(
        impl Integer for $t {
            #[inline]
            fn wide(self) -> i128 { self as i128 }
            #[inline]
            fn narrow(v: i128) -> Self { v as $t }
            fn limits() -> (i128, i128) { (<$t>::MIN as i128, <$t>::MAX as i128) }
            #[inline]
            fn distance(self, base: Self) -> usize { self.abs_diff(base) as usize }
        }
    )*};
}
integers!(i8 u8 i16 u16 i32 u32 i64 u64);

/// The elements of a one-dimensional array.
unsafe fn elements<T: Integer>(a: &NdArray) -> impl Iterator<Item = T> {
    let (base, step) = (a.data_ptr(), a.strides()[0]);
    (0..a.size()).map(move |i| unsafe { T::read(base.offset(i as isize * step)) })
}

unsafe fn extremes<T: Integer>(a: &NdArray) -> (i128, i128) {
    let first = unsafe { T::read(a.data_ptr()) };
    let both = unsafe { elements::<T>(a) }
        .fold((first, first), |(low, high), v| (low.min(v), high.max(v)));
    (both.0.wide(), both.1.wide())
}

unsafe fn mark<T: Integer>(a: &NdArray, min: i128, table: *mut u8, value: bool) {
    let base = T::narrow(min);
    for v in unsafe { elements::<T>(a) } {
        unsafe { table.add(v.distance(base)).write(value as u8) };
    }
}

/// Copy from the table to `out`, which is contiguous, for all numbers that are in its range.
unsafe fn look_up<T: Integer>(a: &NdArray, min: i128, max: i128, table: *const u8, out: *mut u8) {
    let (lowest, highest) = T::limits();
    if max < lowest || min > highest {
        return;
    }
    // The part of the range that numbers of this type can have.
    let (from, to) = (T::narrow(min.max(lowest)), T::narrow(max.min(highest)));
    let skipped = (from.wide() - min) as usize;
    for (i, v) in unsafe { elements::<T>(a) }.enumerate() {
        if from <= v && v <= to {
            unsafe { out.add(i).write(*table.add(skipped + v.distance(from))) };
        }
    }
}
