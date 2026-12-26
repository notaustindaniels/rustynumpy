//! `unique`, `isin`, `union1d`, ... (`lib/_arraysetops_impl.py`).

mod hash;
mod isin;
mod unique;

#[doc(hidden)]
pub use hash::unique_hash;
pub use isin::{IsinKind, IsinOpts, isin, isin_with, setdiff1d, setdiff1d_with};
pub use unique::{
    UniqueAllResult, UniqueCountsResult, UniqueInverseResult, UniqueOpts, UniqueResult, unique,
    unique_all, unique_counts, unique_inverse, unique_values, unique_with,
};

use rustynumpy_core::array::NdArray;
use rustynumpy_core::create::{IntoArray, LikeOpts, asanyarray, concatenate, empty_like_with};
use rustynumpy_core::dtype::{ResultArg, can_cast};
use rustynumpy_core::sorting::{SortKind, SortOpts, argsort_with};
use rustynumpy_core::{Casting, Result, bail, s, ufuncs, umath};

pub(crate) fn stable() -> SortOpts {
    SortOpts { kind: Some(SortKind::Stable), ..Default::default() }
}

/// Options of [`ediff1d_with`].
#[derive(Clone, Debug, Default)]
pub struct Ediff1dOpts {
    /// Values to put after the differences.
    pub to_end: Option<NdArray>,
    /// Values to put before the differences.
    pub to_begin: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Differences between consecutive elements of the flattened array: `np.ediff1d(ary)`.
///
/// ```
/// use rustynumpy_lib::setops::ediff1d;
/// assert_eq!(ediff1d([1i64, 2, 4, 7, 0])?.to_vec::<i64>()?, [1, 2, 3, -7]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn ediff1d(ary: impl IntoArray) -> Result<NdArray> {
    ediff1d_with(ary, &Ediff1dOpts::default())
}

/// `np.ediff1d(ary, to_end, to_begin)`. The result has the dtype of `ary`, to which the other
/// values have to be convertible with casting `same_kind`.
pub fn ediff1d_with(ary: impl IntoArray, opts: &Ediff1dOpts) -> Result<NdArray> {
    let ary = asanyarray(ary)?.ravel()?;
    let (later, earlier) = (ary.i(s![1..])?, ary.i(s![..-1])?);
    if opts.to_begin.is_none() && opts.to_end.is_none() {
        return umath::subtract(later, earlier);
    }
    let flat = |values: &Option<NdArray>, name: &str| -> Result<Option<NdArray>> {
        let Some(values) = values else { return Ok(None) };
        if !can_cast(ResultArg::from(values), ary.dtype(), Casting::SameKind)? {
            bail!(
                Type,
                "dtype of `{name}` must be compatible with input `ary` under the `same_kind` rule."
            );
        }
        values.ravel().map(Some)
    };
    let begin = flat(&opts.to_begin, "to_begin")?;
    let end = flat(&opts.to_end, "to_end")?;
    let length = |a: &Option<NdArray>| a.as_ref().map_or(0, NdArray::size);
    let (first, differences) = (length(&begin), ary.size().saturating_sub(1));
    let last = first + differences;
    let shape = Some(vec![last + length(&end)]);
    let out = empty_like_with(&ary, &LikeOpts { shape, ..Default::default() })?;
    if let Some(begin) = begin.filter(|b| b.size() > 0) {
        out.set_i(s![..first], begin)?;
    }
    if let Some(end) = end.filter(|e| e.size() > 0) {
        out.set_i(s![last..], end)?;
    }
    ufuncs::SUBTRACT.call_into([later.into(), earlier.into()], &out.i(s![first..last])?)?;
    Ok(out)
}

/// Options of [`intersect1d_with`].
#[derive(Clone, Debug, Default)]
pub struct Intersect1dOpts {
    /// Both arrays have no element twice. If that is not true, the result is wrong.
    pub assume_unique: bool,
    /// Also return where the common elements are in the flattened arrays.
    pub return_indices: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Result of [`intersect1d_with`].
#[derive(Clone, Debug)]
pub struct Intersect1dResult {
    pub values: NdArray,
    /// Positions of the first occurrences in both arrays, if asked for.
    pub indices: Option<(NdArray, NdArray)>,
}

/// Sorted elements that are in both arrays: `np.intersect1d(ar1, ar2)`.
///
/// ```
/// use rustynumpy_lib::setops::intersect1d;
/// assert_eq!(intersect1d([1i64, 3, 4, 3], [3i64, 1, 2, 1])?.to_vec::<i64>()?, [1, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn intersect1d(ar1: impl IntoArray, ar2: impl IntoArray) -> Result<NdArray> {
    Ok(intersect1d_with(ar1, ar2, &Intersect1dOpts::default())?.values)
}

/// `np.intersect1d(ar1, ar2, assume_unique, return_indices)`
pub fn intersect1d_with(
    ar1: impl IntoArray,
    ar2: impl IntoArray,
    opts: &Intersect1dOpts,
) -> Result<Intersect1dResult> {
    let (ar1, ar2) = (asanyarray(ar1)?, asanyarray(ar2)?);
    let prepare = |a: &NdArray| -> Result<(NdArray, Option<NdArray>)> {
        if opts.assume_unique {
            return Ok((a.ravel()?, None));
        }
        let return_index = opts.return_indices;
        let u = unique_with(a, &UniqueOpts { return_index, ..Default::default() })?;
        Ok((u.values, u.index))
    };
    let ((ar1, index1), (ar2, index2)) = (prepare(&ar1)?, prepare(&ar2)?);
    let mut aux = concatenate(&[&ar1, &ar2], 0)?;
    let mut order = None;
    if opts.return_indices {
        let positions = argsort_with(&aux, -1, &stable())?;
        aux = aux.i(&positions)?;
        order = Some(positions);
    } else {
        aux.sort(-1)?;
    }
    let mask = aux.i(s![1..])?.eq(&aux.i(s![..-1])?)?;
    let values = aux.i(s![..-1])?.i(&mask)?;
    let indices = match order {
        None => None,
        Some(order) => {
            let mut first = order.i(s![..-1])?.i(&mask)?;
            let mut second = umath::subtract(order.i(s![1..])?.i(&mask)?, ar1.size())?;
            if let (Some(index1), Some(index2)) = (index1, index2) {
                first = index1.i(&first)?;
                second = index2.i(&second)?;
            }
            Some((first, second))
        }
    };
    Ok(Intersect1dResult { values, indices })
}

/// Options of [`setxor1d_with`] and [`setdiff1d_with`].
#[derive(Clone, Debug, Default)]
pub struct SetOpts {
    /// Both arrays have no element twice. If that is not true, the result is wrong.
    pub assume_unique: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Sorted elements that are in only one of the arrays: `np.setxor1d(ar1, ar2)`.
pub fn setxor1d(ar1: impl IntoArray, ar2: impl IntoArray) -> Result<NdArray> {
    setxor1d_with(ar1, ar2, &SetOpts::default())
}

/// `np.setxor1d(ar1, ar2, assume_unique)`
pub fn setxor1d_with(ar1: impl IntoArray, ar2: impl IntoArray, opts: &SetOpts) -> Result<NdArray> {
    let (mut ar1, mut ar2) = (asanyarray(ar1)?, asanyarray(ar2)?);
    if !opts.assume_unique {
        (ar1, ar2) = (unique(&ar1)?, unique(&ar2)?);
    }
    let aux = concatenate(&[&ar1, &ar2], None)?;
    if aux.size() == 0 {
        return Ok(aux);
    }
    aux.sort(-1)?;
    let ends = NdArray::from([true]);
    let differs = aux.i(s![1..])?.ne(&aux.i(s![..-1])?)?;
    let flag = concatenate(&[&ends, &differs, &ends], 0)?;
    aux.i(umath::bitwise_and(flag.i(s![1..])?, flag.i(s![..-1])?)?)
}

/// Sorted elements that are in one of the arrays or both: `np.union1d(ar1, ar2)`.
pub fn union1d(ar1: impl IntoArray, ar2: impl IntoArray) -> Result<NdArray> {
    unique(concatenate(&[asanyarray(ar1)?, asanyarray(ar2)?], None)?)
}
