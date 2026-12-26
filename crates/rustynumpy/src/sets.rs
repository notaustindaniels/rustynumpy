//! Unique elements, and sets (`numpy/lib/_arraysetops_impl.py`).

use crate::args::{Sort, options::options};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Kind, Side, calls};
use rustynumpy_core as engine;
use rustynumpy_core::dims::normalize_axis;
use rustynumpy_core::{Error, ErrorKind};

options! {
    /// Options of [`np::unique`](crate::unique) and its relatives. The axis can also be given
    /// directly.
    Unique from axes {
        /// `axis=`: compares whole rows, or what belongs to an index of another axis. The default
        /// is to compare the single elements.
        axis: axes;
        /// `equal_nan=`: whether all NaN count as one element. Like in NumPy, this is true for
        /// `np::unique`, and false for the other functions.
        equal_nan: some(bool);
        /// `sorted=`: whether the elements are sorted. This is false for `np::unique_values`, and
        /// true for the others. Those that return more than the elements sort them in any case.
        sorted: some(bool);
    }
}

/// `np.unique(ar, ...)`: the different elements, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::unique([3, 1, 2, 3, 1], ())?, [1, 2, 3]);
/// // The different rows.
/// assert_eq!(np::unique([[1, 0], [0, 1], [1, 0]], 0)?, [[0, 1], [1, 0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `return_index`, `return_inverse` or `return_counts` this is
/// [`np::unique_all`](unique_all), [`np::unique_inverse`](unique_inverse) or
/// [`np::unique_counts`](unique_counts).
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn unique(ar: impl ArrayLike, options: impl Into<Unique>) -> Result<Array> {
    let mut options = options.into();
    options.equal_nan.get_or_insert(true);
    Ok(find_unique(&ar.asarray(), &options, &Wanted::default())?.values)
}

/// What [`np::unique_all`](unique_all) returns.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct UniqueAllResult {
    /// The different elements, sorted.
    pub values: Array,
    /// The index where each of them is for the first time: `x.ravel()[indices]` are the values.
    pub indices: Array,
    /// Which one each element is: `values[inverse_indices]` is the original array.
    pub inverse_indices: Array,
    /// How often each of them occurs.
    pub counts: Array,
}

/// `np.unique_all(x)`: the different elements, their first indices, the indices that make the
/// original array out of them, and how often each one occurs.
///
/// ```
/// # use rustynumpy as np;
/// let x = np::array(["b", "a", "b"]);
/// let unique = np::unique_all(&x, ())?;
/// assert_eq!(unique.values, ["a", "b"]);
/// assert_eq!(unique.indices, [1, 0]);
/// assert_eq!(unique.inverse_indices, [1, 0, 1]);
/// assert_eq!(unique.counts, [1, 2]);
/// assert_eq!(unique.values.get(&unique.inverse_indices)?, x);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is also `np.unique(x, return_index=True, return_inverse=True, return_counts=True)`, if the
/// option `equal_nan` is true. It is false here if it is not given.
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn unique_all(x: impl ArrayLike, options: impl Into<Unique>) -> Result<UniqueAllResult> {
    let wanted = Wanted {
        indices: true,
        inverse: true,
        counts: true,
    };
    let found = find_unique(&x.asarray(), &options.into(), &wanted)?;
    Ok(UniqueAllResult {
        values: found.values,
        indices: found.indices.expect("they are wanted"),
        inverse_indices: found.inverse.expect("they are wanted"),
        counts: found.counts.expect("they are wanted"),
    })
}

/// `np.unique_counts(x)`: the different elements, and how often each one occurs.
///
/// ```
/// # use rustynumpy as np;
/// let (values, counts) = np::unique_counts([3, 1, 3, 3], ())?;
/// assert_eq!(values, [1, 3]);
/// assert_eq!(counts, [1, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is also `np.unique(x, return_counts=True)`, if the option `equal_nan` is true. It is false
/// here if it is not given.
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn unique_counts(x: impl ArrayLike, options: impl Into<Unique>) -> Result<(Array, Array)> {
    let wanted = Wanted {
        counts: true,
        ..Wanted::default()
    };
    let found = find_unique(&x.asarray(), &options.into(), &wanted)?;
    Ok((found.values, found.counts.expect("they are wanted")))
}

/// `np.unique_inverse(x)`: the different elements, and the indices that make the original array out
/// of them.
///
/// ```
/// # use rustynumpy as np;
/// let labels = np::array([["cat", "dog"], ["dog", "cow"]]);
/// let (values, codes) = np::unique_inverse(&labels, ())?;
/// assert_eq!(values, ["cat", "cow", "dog"]);
/// assert_eq!(codes, [[0, 2], [2, 1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is also `np.unique(x, return_inverse=True)`, if the option `equal_nan` is true. It is false
/// here if it is not given.
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn unique_inverse(x: impl ArrayLike, options: impl Into<Unique>) -> Result<(Array, Array)> {
    let wanted = Wanted {
        inverse: true,
        ..Wanted::default()
    };
    let found = find_unique(&x.asarray(), &options.into(), &wanted)?;
    Ok((found.values, found.inverse.expect("they are wanted")))
}

/// `np.unique_values(x)`: the different elements in no particular order. This is faster than
/// [`np::unique`](unique).
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::unique_values([3, 1, 2, 3, 1], ())?.size(), 3);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis, or the elements cannot be compared.
#[track_caller]
pub fn unique_values(x: impl ArrayLike, options: impl Into<Unique>) -> Result<Array> {
    let mut options = options.into();
    options.sorted.get_or_insert(false);
    Ok(find_unique(&x.asarray(), &options, &Wanted::default())?.values)
}

/// What a function returns besides the elements.
#[derive(Default)]
struct Wanted {
    indices: bool,
    inverse: bool,
    counts: bool,
}

struct Found {
    values: Array,
    indices: Option<Array>,
    inverse: Option<Array>,
    counts: Option<Array>,
}

fn find_unique(ar: &ArrayView<'_>, options: &Unique, wanted: &Wanted) -> engine::Result<Found> {
    let equal_nan = options.equal_nan.unwrap_or(false);
    let sorted = options.sorted.unwrap_or(true);
    let axis = options.axis.one(None)?;
    let axis = axis
        .map(|axis| normalize_axis(axis, ar.ndim()))
        .transpose()?;
    let Some(axis) = axis.filter(|_| ar.ndim() > 1) else {
        let mut found = find_in_vector(ar.flatten()?, equal_nan, sorted, wanted)?;
        if let Some(inverse) = &mut found.inverse {
            *inverse = inverse.reshaped(&ar.raw().shape)?.into_owned();
        }
        return Ok(found);
    };

    // Each row becomes one element with many fields.
    let rows = crate::moveaxis(ar, axis, 0)?;
    let mut shape = rows.shape().to_vec();
    let (count, width) = (shape[0], shape[1..].iter().product::<usize>());
    let rows = rows.flatten()?.reshape((count, width))?.into_owned();
    let field = |i| (format!("f{i}"), rows.dtype());
    let record = crate::dtype((0..width).map(field).collect::<Vec<_>>());
    let records = record.and_then(|record| match width {
        0 => crate::zeros(count, &record),
        _ => rows.view_as(&record)?.flatten(),
    });
    let records = records.map_err(|error| match Error::from(error) {
        error if error.kind() == ErrorKind::Type => Error::type_(format!(
            "The axis argument to unique is not supported for dtype {}",
            ar.dtype()
        )),
        error => error,
    })?;
    let mut found = find_in_vector(records, equal_nan, sorted, wanted)?;
    shape[0] = found.values.size();
    let values = match width {
        0 => crate::zeros(shape, rows.dtype())?,
        _ => {
            let values = found.values.view_as(rows.dtype())?;
            values.reshape(shape)?.into_owned()
        }
    };
    found.values = crate::moveaxis(values, 0, axis)?.into_owned();
    Ok(found)
}

/// `_unique1d`, for a new array with one dimension.
fn find_in_vector(
    mut ar: Array,
    equal_nan: bool,
    sorted: bool,
    wanted: &Wanted,
) -> engine::Result<Found> {
    if !(wanted.indices || wanted.inverse || wanted.counts)
        && let Some(mut values) = calls::unique_hash(&ar, equal_nan)?
    {
        if sorted {
            sort_in_place(&mut values)?;
        }
        return Ok(Found {
            values,
            indices: None,
            inverse: None,
            counts: None,
        });
    }

    let order = match wanted.indices || wanted.inverse {
        true => {
            let order = calls::argsort(&ar, Some(-1), &Sort::new().stable(wanted.indices))?;
            ar = ar.get(&order)?.into_owned();
            Some(order)
        }
        false => {
            sort_in_place(&mut ar)?;
            None
        }
    };
    let is_first = first_of_each(&ar, equal_nan)?;
    let inverse = match (&order, wanted.inverse) {
        (Some(order), true) => {
            let numbers = crate::cumsum(&is_first, ())? - 1;
            let mut inverse = crate::zeros(ar.size(), crate::intp)?;
            inverse.set(order, numbers)?;
            Some(inverse)
        }
        _ => None,
    };
    let counts = match wanted.counts {
        true => {
            let starts = crate::flatnonzero(&is_first)?;
            let limits = crate::concatenate((starts, [ar.size()]), ())?;
            Some(crate::diff(limits, ())?)
        }
        false => None,
    };
    let indices = order.filter(|_| wanted.indices);
    Ok(Found {
        values: ar.get(&is_first)?.into_owned(),
        indices: indices
            .map(|order| order.get(&is_first).map(ArrayView::into_owned))
            .transpose()?,
        inverse,
        counts,
    })
}

fn sort_in_place(ar: &mut Array) -> engine::Result<()> {
    calls::sort(&mut *ar.elements_mut()?, -1, &Sort::default())
}

/// Where the elements of a sorted array differ from the one before.
fn first_of_each(ar: &Array, equal_nan: bool) -> engine::Result<Array> {
    let size = ar.size();
    let mut is_first = crate::ones(size, crate::bool_)?;
    if size == 0 {
        return Ok(is_first);
    }
    let kind = ar.dtype().kind();
    let has_nan = matches!(
        kind,
        Kind::Complex | Kind::Float | Kind::Timedelta | Kind::Datetime
    );
    if equal_nan && has_nan && crate::isnan(ar.get(-1)?)?.truth()? {
        // All complex numbers with a NaN are at the end, in some order.
        let first_nan = match kind {
            Kind::Complex => crate::searchsorted(crate::isnan(ar)?, crate::array([true]), ())?,
            _ => crate::searchsorted(ar, ar.get(-1)?, Side::Left)?,
        };
        let first_nan: usize = first_nan.item()?;
        if first_nan > 0 {
            let differs = is_different(&ar.get(..first_nan)?)?;
            is_first.set(1..first_nan, differs)?;
        }
        is_first.set(first_nan + 1.., false)?;
    } else {
        is_first.set(1.., is_different(ar)?)?;
    }
    Ok(is_first)
}

/// `ar[1:] != ar[:-1]`
fn is_different(ar: &ArrayView<'_>) -> engine::Result<Array> {
    neighbours(ar, false)
}

/// `ar[1:] == ar[:-1]`, or `!=` if `equal` is false.
fn neighbours(ar: &ArrayView<'_>, equal: bool) -> engine::Result<Array> {
    calls::equal(&ar.get(1..)?.operand(), &ar.get(..-1)?.operand(), equal)
}

options! {
    /// Options of functions for two sets, like [`np::intersect1d`](crate::intersect1d) and
    /// [`np::setdiff1d`](crate::setdiff1d).
    SetOperation from value(assume_unique: bool) {
        /// `assume_unique=`: whether no element occurs twice in one of the arrays, which saves
        /// time. If this is wrong, so is the result.
        assume_unique: flag;
    }
}

/// `np.intersect1d(ar1, ar2, assume_unique)`: the elements that are in both arrays, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::intersect1d([3, 1, 2, 3], [5, 3, 2], ())?, [2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `return_indices=True` this is [`np::intersect1d_indices`](intersect1d_indices).
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn intersect1d(
    ar1: impl ArrayLike,
    ar2: impl ArrayLike,
    options: impl Into<SetOperation>,
) -> Result<Array> {
    let (ar1, ar2) = as_sets(&ar1.asarray(), &ar2.asarray(), &options.into())?;
    let mut all = crate::concatenate((ar1, ar2), ())?;
    sort_in_place(&mut all)?;
    let is_twice = neighbours(&all, true)?;
    Ok(all.get(..-1)?.get(is_twice)?.into_owned())
}

/// What [`np::intersect1d_indices`](intersect1d_indices) returns.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct Intersect1dIndices {
    /// The elements that are in both arrays, sorted.
    pub intersect1d: Array,
    /// Where they are for the first time in the first array, if it is flattened.
    pub comm1: Array,
    /// Where they are for the first time in the second array, if it is flattened.
    pub comm2: Array,
}

/// `np.intersect1d(ar1, ar2, assume_unique, return_indices=True)`: the elements that are in both
/// arrays, and where they are.
///
/// ```
/// # use rustynumpy as np;
/// let (x, y) = (np::array([1, 1, 2, 3, 4]), np::array([2, 1, 4, 6]));
/// let common = np::intersect1d_indices(&x, &y, ())?;
/// assert_eq!(common.intersect1d, [1, 2, 4]);
/// assert_eq!(x.get(&common.comm1)?, [1, 2, 4]);
/// assert_eq!(y.get(&common.comm2)?, [1, 2, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
#[doc(alias = "return_indices")]
pub fn intersect1d_indices(
    ar1: impl ArrayLike,
    ar2: impl ArrayLike,
    options: impl Into<SetOperation>,
) -> Result<Intersect1dIndices> {
    let assume_unique = options.into().assume_unique;
    let set = |ar: ArrayView<'_>| -> engine::Result<(Array, Option<Array>)> {
        if assume_unique {
            return Ok((ar.flatten()?, None));
        }
        let found = unique_all(ar, Unique::new().equal_nan(true))?;
        Ok((found.values, Some(found.indices)))
    };
    let (ar1, indices1) = set(ar1.asarray())?;
    let (ar2, indices2) = set(ar2.asarray())?;

    let all = crate::concatenate((&ar1, &ar2), ())?;
    let order = calls::argsort(&all, Some(-1), &Sort::new().stable(true))?;
    let all = all.get(&order)?;
    let is_twice = neighbours(&all, true)?;
    let comm1 = order.get(..-1)?.get(&is_twice)?.into_owned();
    let comm2 = order.get(1..)?.get(&is_twice)? - ar1.size();
    let in_original = |indices: Option<Array>, common: Array| match indices {
        Some(indices) => indices.get(common).map(ArrayView::into_owned),
        None => Ok(common),
    };
    Ok(Intersect1dIndices {
        intersect1d: all.get(..-1)?.get(&is_twice)?.into_owned(),
        comm1: in_original(indices1, comm1)?,
        comm2: in_original(indices2, comm2)?,
    })
}

/// Both arrays with one dimension, and without duplicates if there may be some.
fn as_sets(
    ar1: &ArrayView<'_>,
    ar2: &ArrayView<'_>,
    options: &SetOperation,
) -> engine::Result<(Array, Array)> {
    match options.assume_unique {
        true => Ok((ar1.flatten()?, ar2.flatten()?)),
        false => Ok((unique(ar1, ())?, unique(ar2, ())?)),
    }
}

/// `np.setxor1d(ar1, ar2, assume_unique)`: the elements that are in only one of the arrays, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::setxor1d([1, 2, 3, 2], [2, 3, 5], ())?, [1, 5]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn setxor1d(
    ar1: impl ArrayLike,
    ar2: impl ArrayLike,
    options: impl Into<SetOperation>,
) -> Result<Array> {
    let (ar1, ar2) = as_sets(&ar1.asarray(), &ar2.asarray(), &options.into())?;
    let mut all = crate::concatenate((ar1, ar2), ())?;
    if all.size() == 0 {
        return Ok(all);
    }
    sort_in_place(&mut all)?;
    let limits = crate::concatenate(([true], is_different(&all)?, [true]), ())?;
    let is_single = limits.get(1..)? & limits.get(..-1)?;
    Ok(all.get(is_single)?.into_owned())
}

/// `np.union1d(ar1, ar2)`: the elements that are in at least one of the arrays, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::union1d([3, 1], [2, 3])?, [1, 2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn union1d(ar1: impl ArrayLike, ar2: impl ArrayLike) -> Result<Array> {
    unique(crate::concatenate((ar1, ar2), None)?, ())
}

/// `np.setdiff1d(ar1, ar2, assume_unique)`: the elements of the first array that are not in the
/// second one, sorted.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::setdiff1d([4, 1, 2, 4], [2, 3], ())?, [1, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// With `assume_unique`, they stay in the order that they have.
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
pub fn setdiff1d(
    ar1: impl ArrayLike,
    ar2: impl ArrayLike,
    options: impl Into<SetOperation>,
) -> Result<Array> {
    let (ar1, ar2) = as_sets(&ar1.asarray(), &ar2.asarray(), &options.into())?;
    let is_only_first = is_in(&ar1, &ar2, true, true)?;
    Ok(ar1.get(is_only_first)?.into_owned())
}

options! {
    /// Options of [`np::isin`](crate::isin).
    IsIn {
        /// `assume_unique=`: whether no element occurs twice in one of the arrays, which saves
        /// time. If this is wrong, so is the result.
        assume_unique: flag;
        /// `invert=`: whether the result is the opposite: which elements are not there.
        invert: flag;
    }
}

/// `np.isin(element, test_elements, ...)`: which elements of the first array are in the second one.
///
/// ```
/// # use rustynumpy as np;
/// use np::IsIn;
/// let a = np::array([[1, 2], [3, 4]]);
/// assert_eq!(np::isin(&a, [2, 4, 8], ())?, [[false, true], [false, true]]);
/// // All rows without one of these names.
/// let names = np::array(["Ann", "Bob", "Cid"]);
/// let others = np::isin(&names, ["Bob"], IsIn::new().invert(true))?;
/// assert_eq!(names.get(others)?, ["Ann", "Cid"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The option `kind` of NumPy only chooses between algorithms, and does not exist here.
///
/// # Errors
/// If the elements cannot be compared.
#[track_caller]
#[doc(alias = "in1d")]
pub fn isin(
    element: impl ArrayLike,
    test_elements: impl ArrayLike,
    options: impl Into<IsIn>,
) -> Result<Array> {
    let options = options.into();
    let element = element.asarray();
    let is_in = is_in(
        &element.ravel()?,
        &test_elements.asarray().ravel()?,
        options.assume_unique,
        options.invert,
    )?;
    Ok(is_in.reshaped(&element.raw().shape)?.into_owned())
}

/// `_isin`, for arrays with one dimension.
fn is_in(
    ar1: &ArrayView<'_>,
    ar2: &ArrayView<'_>,
    assume_unique: bool,
    invert: bool,
) -> engine::Result<Array> {
    let is_integer = |ar: &ArrayView<'_>| {
        let kind = ar.dtype().kind();
        kind.is_integer() || kind == Kind::Bool
    };
    if is_integer(ar1)
        && is_integer(ar2)
        && let Some(is_in) = find_in_table(ar1, ar2)?
    {
        return Ok(if invert { !is_in } else { is_in });
    }

    if (ar2.size() as f64) < 10.0 * (ar1.size() as f64).powf(0.145) {
        // Only a few elements to compare with.
        let mut result = crate::full(ar1.size(), invert, crate::bool_)?;
        for x in ar2.rows()? {
            let comparison = calls::equal(&ar1.operand(), &x.operand(), !invert)?;
            match invert {
                true => result &= comparison,
                false => result |= comparison,
            }
        }
        return Ok(result);
    }

    let (ar1, inverse, ar2) = match assume_unique {
        true => (ar1.view().into_owned(), None, ar2.view().into_owned()),
        false => {
            let (ar1, inverse) = unique_inverse(ar1, Unique::new().equal_nan(true))?;
            (ar1, Some(inverse), unique(ar2, ())?)
        }
    };
    let all = crate::concatenate((&ar1, ar2), ())?;
    // Equal elements of the first array come before those of the second one.
    let order = calls::argsort(&all, Some(-1), &Sort::new().stable(true))?;
    let mut result = crate::full(all.size(), invert, crate::bool_)?;
    let is_followed = neighbours(&all.get(&order)?, !invert)?;
    result.set(order.get(..-1)?, is_followed)?;
    let result = result.get(..ar1.size())?;
    Ok(match inverse {
        Some(inverse) => result.get(inverse)?.into_owned(),
        None => result.into_owned(),
    })
}

/// Looks integers up in a table that says for each number whether it is in `ar2`. `None` if this
/// would take too much memory.
fn find_in_table(ar1: &ArrayView<'_>, ar2: &ArrayView<'_>) -> engine::Result<Option<Array>> {
    if ar2.size() == 0 {
        return Ok(Some(crate::zeros(ar1.size(), crate::bool_)?));
    }
    let (min, max) = (ar2.min(())?, ar2.max(())?);
    let integer = |x: &Array| -> engine::Result<i128> {
        match x.dtype().kind() {
            Kind::UnsignedInteger => Ok(x.only_item::<u64>()?.into()),
            Kind::Bool => Ok(x.only_item::<bool>()?.into()),
            _ => Ok(x.only_item::<i64>()?.into()),
        }
    };
    let first = integer(&min)?;
    let range = integer(&max)? - first;
    if range > 6 * (ar1.size() as i128 + ar2.size() as i128) {
        return Ok(None);
    }
    // Modulo 2^64, which is correct for `uint64`, too.
    let position = |ar: &ArrayView<'_>| -> engine::Result<Array> {
        Ok(crate::subtract(ar.astype(crate::int64)?, first as i64)?)
    };
    let mut table = crate::zeros(range as usize + 1, crate::bool_)?;
    table.set(position(ar2)?, true)?;

    let is_inside = crate::less_equal(ar1, max)? & crate::greater_equal(ar1, min)?;
    let mut result = crate::zeros(ar1.size(), crate::bool_)?;
    let found = table.get(position(&ar1.get(&is_inside)?)?)?;
    result.set(&is_inside, found)?;
    Ok(Some(result))
}
