//! Set operations in which all masked elements count as one value (`ma/extras.py`, `_unique1d`
//! in `lib/_arraysetops_impl.py`).

use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::sorting::{SortKind, SortOpts, searchsorted};
use rustynumpy_core::{Axis, DType, NdArray, Result, bail, s, umath};
use rustynumpy_lib::setops as plain;

use super::hstack;
use crate::array::{asanyarray, asarray};
use crate::functions::args::{any, data_of};
use crate::functions::ufuncs::SUBTRACT;
use crate::masks::Mask;
use crate::functions::{MaSortOpts, concatenate, default_argsort_axis};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`ediff1d_with`].
#[derive(Clone, Debug, Default)]
pub struct MaEdiff1dOpts {
    /// Values to put after the differences.
    pub to_end: Option<MaArg>,
    /// Values to put before the differences.
    pub to_begin: Option<MaArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Differences between consecutive elements of the flattened array, masked where one of the two
/// is.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::ediff1d};
/// let x = MaskedArray::with_mask([1, 2, 4, 7, 0], [false, false, false, false, true])?;
/// assert_eq!(ediff1d(&x)?.filled(-1)?.to_vec::<i64>()?, [1, 2, 3, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn ediff1d(arr: impl Into<MaArg>) -> Result<MaskedArray> {
    ediff1d_with(arr, &MaEdiff1dOpts::default())
}

/// `np.ma.ediff1d(arr, to_end, to_begin)`. The result has a dtype for all values, unlike that of
/// the function for plain arrays.
pub fn ediff1d_with(arr: impl Into<MaArg>, opts: &MaEdiff1dOpts) -> Result<MaskedArray> {
    let flat = asanyarray(arr)?.flat()?;
    let differences = SUBTRACT.call(flat.get(s![1..])?, flat.get(s![..-1])?)?;
    if opts.to_begin.is_none() && opts.to_end.is_none() {
        return differences.into_array();
    }
    let parts = [&opts.to_begin, &Some(differences.into()), &opts.to_end];
    hstack(parts.into_iter().flatten())
}

/// Keyword arguments of [`unique_with`].
#[derive(Clone, Debug, Default)]
pub struct MaUniqueOpts {
    /// Also return where each distinct element occurs first.
    pub return_index: bool,
    /// Also return which distinct element is at each position of the array.
    pub return_inverse: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Result of [`unique_with`].
#[derive(Clone, Debug)]
pub struct MaUniqueResult {
    pub values: MaskedArray,
    /// Position of the first occurrence of each value in the flattened array.
    pub index: Option<NdArray>,
    /// Positions in `values` that make up the array again, in its shape.
    pub inverse: Option<NdArray>,
}

/// Sorted distinct elements of an array. If there are masked ones, one of them is at the end.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::unique};
/// let x = MaskedArray::with_mask([1, 2, 1, 9, 8], [false, false, false, true, true])?;
/// let values = unique(&x)?;
/// assert_eq!(values.filled(-1)?.to_vec::<i64>()?, [1, 2, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unique(ar1: impl Into<MaArg>) -> Result<MaskedArray> {
    Ok(unique_with(ar1, &MaUniqueOpts::default())?.values)
}

/// `np.ma.unique(ar1, return_index, return_inverse)`
pub fn unique_with(ar1: impl Into<MaArg>, opts: &MaUniqueOpts) -> Result<MaUniqueResult> {
    let ar1 = ar1.into();
    let MaUniqueOpts { return_index, return_inverse, __more: () } = *opts;
    let Some(ar) = ar1.as_masked_array() else {
        let opts = plain::UniqueOpts { return_index, return_inverse, ..Default::default() };
        let found = plain::unique_with(data_of(&ar1)?, &opts)?;
        let values = MaskedArray::from_ndarray(found.values)?;
        return Ok(MaUniqueResult { values, index: found.index, inverse: found.inverse });
    };
    let mut flat = ar.flatten()?;
    let positions = return_index || return_inverse;
    let is_masked = || match flat.mask() {
        Mask::NoMask => Ok(false),
        Mask::Array(mask) => any(mask),
    };
    if !positions
        && !is_masked()?
        && let Some(values) = plain::unique_hash(flat.data(), true)?
    {
        values.sort(-1)?;
        let mut values = MaskedArray::from_ndarray(values)?;
        values.update_from(&flat)?;
        return Ok(MaUniqueResult { values: values.view()?, index: None, inverse: None });
    }
    let mut order = None;
    let sorted = if positions {
        // Only with `return_index` does it matter which of several equal elements is taken.
        let kind = return_index.then_some(SortKind::Stable);
        let positions = flat.argsort_with(-1, &MaSortOpts { kind, ..Default::default() })?;
        let sorted = flat.i(&positions)?.into_array()?;
        order = Some(positions);
        sorted
    } else {
        flat.sort(-1)?;
        flat
    };
    let first = first_of_each(&sorted)?;
    let values = sorted.i(&first)?.into_array()?.view()?;
    let (mut index, mut inverse) = (None, None);
    if let Some(order) = order {
        if return_index {
            index = Some(order.i(&first)?);
        }
        if return_inverse {
            let number = umath::subtract(first.cumsum(None)?, 1)?;
            let numbers = NdArray::zeros(first.size(), DType::INTP)?;
            numbers.set_i(&order, number)?;
            let shape: Vec<isize> = ar.shape().iter().map(|&n| n as isize).collect();
            inverse = Some(numbers.reshape(shape)?);
        }
    }
    Ok(MaUniqueResult { values, index, inverse })
}

/// Which elements of the sorted array differ from the one before.
fn first_of_each(sorted: &MaskedArray) -> Result<NdArray> {
    let n = sorted.size();
    let first = NdArray::zeros(n, DType::BOOL)?;
    first.i(s![..1])?.fill(true)?;
    let differs = |start: usize, stop: usize| -> Result<NdArray> {
        let (a, b) = (sorted.i(s![start..stop])?, sorted.i(s![start - 1..stop - 1])?);
        Ok(a.into_array()?.rich_compare(b, CmpOp::Ne)?.data())
    };
    let kind = sorted.dtype().kind();
    if n > 0
        && matches!(kind, 'c' | 'f' | 'm' | 'M')
        && let MaskedValue::Value(last) = sorted.i(-1)?
        && truth_value(&umath::isnan(&last)?)?
    {
        // All NaNs are the same.
        let nan = if kind == 'c' {
            searchsorted(&umath::isnan(sorted.data())?, true)?
        } else {
            searchsorted(sorted.data(), &last)?
        };
        let nan = nan.item::<i64>()? as usize;
        if nan > 0 {
            first.set_i(s![1..nan], differs(1, nan)?)?;
        }
        first.i(s![nan..nan + 1])?.fill(true)?;
        first.i(s![nan + 1..])?.fill(false)?;
    } else if n > 1 {
        first.set_i(s![1..], differs(1, n)?)?;
    }
    Ok(first)
}

/// Keyword arguments of [`intersect1d_with`], [`setxor1d_with`] and [`setdiff1d_with`].
#[derive(Clone, Debug, Default)]
pub struct MaSetOpts {
    /// Both arrays have no element twice, which saves work. If that is not true, the result is
    /// wrong.
    pub assume_unique: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// `a[1:] op a[:-1]`
fn compare_neighbours(a: &MaskedArray, op: CmpOp) -> Result<MaskedArray> {
    a.i(s![1..])?.into_array()?.rich_compare(a.i(s![..-1])?, op)?.into_array()
}

/// Sorted elements that are in both arrays. Masked elements in both of them count as equal.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::intersect1d};
/// let x = MaskedArray::with_mask([1, 3, 3, 3], [false, false, false, true])?;
/// let y = MaskedArray::with_mask([3, 1, 1, 1], [false, false, false, true])?;
/// assert_eq!(intersect1d(&x, &y)?.filled(-1)?.to_vec::<i64>()?, [1, 3, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn intersect1d(ar1: impl Into<MaArg>, ar2: impl Into<MaArg>) -> Result<MaskedArray> {
    intersect1d_with(ar1, ar2, &MaSetOpts::default())
}

/// `np.ma.intersect1d(ar1, ar2, assume_unique)`
pub fn intersect1d_with(
    ar1: impl Into<MaArg>,
    ar2: impl Into<MaArg>,
    opts: &MaSetOpts,
) -> Result<MaskedArray> {
    let mut aux = if opts.assume_unique {
        concatenate([ar1.into(), ar2.into()], 0)?
    } else {
        concatenate([unique(ar1)?, unique(ar2)?], 0)?
    };
    aux.sort(-1)?;
    let same = compare_neighbours(&aux, CmpOp::Eq)?;
    aux.i(s![..-1])?.into_array()?.i(&same)?.into_array()
}

/// Sorted elements that are in only one of the arrays. Below, masked elements have to compare
/// with others: as in NumPy they do that with their fill value.
pub fn setxor1d(ar1: impl Into<MaArg>, ar2: impl Into<MaArg>) -> Result<MaskedArray> {
    setxor1d_with(ar1, ar2, &MaSetOpts::default())
}

/// `np.ma.setxor1d(ar1, ar2, assume_unique)`
pub fn setxor1d_with(
    ar1: impl Into<MaArg>,
    ar2: impl Into<MaArg>,
    opts: &MaSetOpts,
) -> Result<MaskedArray> {
    let mut aux = if opts.assume_unique {
        concatenate([ar1.into(), ar2.into()], Axis::None)?
    } else {
        concatenate([unique(ar1)?, unique(ar2)?], Axis::None)?
    };
    if aux.size() == 0 {
        return Ok(aux);
    }
    aux.sort(-1)?;
    let filled = aux.filled_default()?;
    let differs = filled.i(s![1..])?.rich_compare(&filled.i(s![..-1])?.into(), CmpOp::Ne)?;
    let ends = MaArg::from([true]);
    let flag = concatenate([ends.clone(), differs.into(), ends], 0)?;
    aux.i(&compare_neighbours(&flag, CmpOp::Eq)?)?.into_array()
}

/// Keyword arguments of [`isin_with`] and [`in1d_with`].
#[derive(Clone, Debug, Default)]
pub struct MaIsinOpts {
    /// Both arrays have no element twice, which saves work. If that is not true, the result is
    /// wrong.
    pub assume_unique: bool,
    /// Tell which elements are *not* in the other array.
    pub invert: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Which elements of the first array are also in the second one, like [`isin`]. With
/// [`MaIsinOpts::assume_unique`] only vectors work.
pub fn in1d(ar1: impl Into<MaArg>, ar2: impl Into<MaArg>) -> Result<MaskedValue> {
    in1d_with(ar1, ar2, &MaIsinOpts::default())
}

/// `np.ma.in1d(ar1, ar2, assume_unique, invert)`
pub fn in1d_with(
    ar1: impl Into<MaArg>,
    ar2: impl Into<MaArg>,
    opts: &MaIsinOpts,
) -> Result<MaskedValue> {
    let MaIsinOpts { assume_unique, invert, __more: () } = *opts;
    let (mut ar1, mut ar2, mut inverse) = (ar1.into(), ar2.into(), None);
    if !assume_unique {
        let found = unique_with(ar1, &MaUniqueOpts { return_inverse: true, ..Default::default() })?;
        (ar1, inverse) = (found.values.into(), found.inverse);
        ar2 = unique(ar2)?.into();
    }
    let length = match &ar1 {
        MaArg::List(items) | MaArg::Tuple(items) => Some(items.len()),
        ar1 => data_of(ar1)?.shape().first().copied(),
    };
    let ar = concatenate([ar1, ar2], 0)?;
    // Elements of the first array come before equal ones of the second.
    let stable = MaSortOpts { kind: Some(SortKind::Mergesort), ..Default::default() };
    let order = ar.argsort_with(default_argsort_axis(&ar)?, &stable)?;
    let sorted = ar.i(&order)?.into_array()?;
    let flag = compare_neighbours(&sorted, if invert { CmpOp::Ne } else { CmpOp::Eq })?;
    let flag = concatenate([MaArg::from(flag), [invert].into()], 0)?;
    let stable = SortOpts { kind: Some(SortKind::Mergesort), ..Default::default() };
    let positions = order.argsort_with(-1, &stable)?;
    let Some(length) = length else { bail!(Type, "len() of unsized object") };
    let flag = flag.i(&positions.i(s![..length])?)?.into_array()?;
    match inverse {
        Some(inverse) => flag.i(&inverse),
        None => Ok(flag.into()),
    }
}

/// Which elements of the first array are also in the second one, in the shape of the first. A
/// masked element is in every array that has one, too. The result for a single value is
/// [`MaskedValue::Value`].
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::isin};
/// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[false, false], [false, true]])?;
/// let found = isin(&x, [2, 4])?.into_array()?;
/// assert_eq!(found.data().to_vec::<bool>()?, [false, true, false, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn isin(element: impl Into<MaArg>, test_elements: impl Into<MaArg>) -> Result<MaskedValue> {
    isin_with(element, test_elements, &MaIsinOpts::default())
}

/// `np.ma.isin(element, test_elements, assume_unique, invert)`
pub fn isin_with(
    element: impl Into<MaArg>,
    test_elements: impl Into<MaArg>,
    opts: &MaIsinOpts,
) -> Result<MaskedValue> {
    let element = asarray(element)?;
    let shape: Vec<isize> = element.shape().iter().map(|&n| n as isize).collect();
    match in1d_with(element, test_elements, opts)? {
        MaskedValue::Value(found) => Ok(MaskedValue::Value(found)),
        found => Ok(found.into_array()?.reshape(shape)?.into()),
    }
}

/// Sorted distinct elements that are in at least one of the arrays, masked ones at the end.
pub fn union1d(ar1: impl Into<MaArg>, ar2: impl Into<MaArg>) -> Result<MaskedArray> {
    unique(concatenate([ar1.into(), ar2.into()], Axis::None)?)
}

/// Sorted distinct elements of the first array that are not in the second one.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::setdiff1d};
/// let x = MaskedArray::with_mask([1, 2, 3, 4], [false, true, false, true])?;
/// assert_eq!(setdiff1d(&x, [1, 2])?.filled(-1)?.to_vec::<i64>()?, [3, -1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn setdiff1d(ar1: impl Into<MaArg>, ar2: impl Into<MaArg>) -> Result<MaskedArray> {
    setdiff1d_with(ar1, ar2, &MaSetOpts::default())
}

/// `np.ma.setdiff1d(ar1, ar2, assume_unique)`. With `assume_unique` the elements keep their order.
pub fn setdiff1d_with(
    ar1: impl Into<MaArg>,
    ar2: impl Into<MaArg>,
    opts: &MaSetOpts,
) -> Result<MaskedArray> {
    let (ar1, ar2) = if opts.assume_unique {
        (asarray(ar1)?.ravel()?, ar2.into())
    } else {
        (unique(ar1)?, unique(ar2)?.into())
    };
    let opts = MaIsinOpts { assume_unique: true, invert: true, ..Default::default() };
    ar1.i(&in1d_with(&ar1, ar2, &opts)?.into_array()?)?.into_array()
}
