//! `np.unique` and its relatives of the array API standard.

use rustynumpy_core::args::Axis;
use rustynumpy_core::array::moveaxis;
use rustynumpy_core::create::{IntoArray, asanyarray, ascontiguousarray, concatenate};
use rustynumpy_core::dtype::{DType, FieldSpec};
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::sorting::{argsort_with, searchsorted};
use rustynumpy_core::{NdArray, Result, err, s, umath};

use super::hash::unique_hash;
use super::stable;
use crate::functions::diff;

/// Options of [`unique_with`].
#[derive(Clone, Debug)]
pub struct UniqueOpts {
    /// Also return where each distinct element occurs first.
    pub return_index: bool,
    /// Also return which distinct element is at each position of the array.
    pub return_inverse: bool,
    /// Also return how often each distinct element occurs.
    pub return_counts: bool,
    /// Compare the parts along this axis instead of single elements. NaNs are all different
    /// then.
    pub axis: Axis,
    /// Take all NaNs, and all NaTs, for equal.
    pub equal_nan: bool,
    /// Sort the result. If this is false it may still be sorted, because that depends on the
    /// dtype and the other options.
    pub sorted: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for UniqueOpts {
    fn default() -> Self {
        UniqueOpts {
            return_index: false,
            return_inverse: false,
            return_counts: false,
            axis: Axis::None,
            equal_nan: true,
            sorted: true,
            __more: (),
        }
    }
}

/// Result of [`unique_with`].
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct UniqueResult {
    pub values: NdArray,
    /// Position of the first occurrence of each value, in the flattened array or along the
    /// axis.
    pub index: Option<NdArray>,
    /// Positions in `values` that make up the array again. Without an axis it has the shape of
    /// the array.
    pub inverse: Option<NdArray>,
    pub counts: Option<NdArray>,
}

/// Sorted distinct elements of an array: `np.unique(ar)`. All NaNs count as one value.
///
/// ```
/// use rustynumpy_lib::setops::unique;
/// assert_eq!(unique([[1i64, 1], [2, 3]])?.to_vec::<i64>()?, [1, 2, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unique(ar: impl IntoArray) -> Result<NdArray> {
    Ok(unique_with(ar, &UniqueOpts::default())?.values)
}

/// `np.unique(ar, return_index, return_inverse, return_counts, axis, equal_nan=equal_nan,
/// sorted=sorted)`
///
/// ```
/// use rustynumpy_lib::setops::{UniqueOpts, unique_with};
/// let opts = UniqueOpts { return_counts: true, ..Default::default() };
/// let u = unique_with([1i64, 2, 6, 4, 2, 3, 2], &opts)?;
/// assert_eq!(u.values.to_vec::<i64>()?, [1, 2, 3, 4, 6]);
/// assert_eq!(u.counts.unwrap().to_vec::<i64>()?, [1, 3, 1, 1, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn unique_with(ar: impl IntoArray, opts: &UniqueOpts) -> Result<UniqueResult> {
    let ar = asanyarray(ar)?;
    if opts.axis.is_none() || ar.ndim() == 1 {
        if !opts.axis.is_none() {
            opts.axis.single(1)?;
        }
        let mut out = unique1d(&ar, opts)?;
        if let Some(inverse) = &mut out.inverse {
            *inverse = inverse.reshape(as_isize(ar.shape()))?;
        }
        return Ok(out);
    }
    unique_along(&ar, opts)
}

fn as_isize(shape: &[usize]) -> Vec<isize> {
    shape.iter().map(|&n| n as isize).collect()
}

/// With an axis every part along it becomes one element with many fields.
fn unique_along(ar: &NdArray, opts: &UniqueOpts) -> Result<UniqueResult> {
    let axis = opts.axis.single(ar.ndim())?;
    let ar = moveaxis(ar, axis, 0)?;
    let (shape, dtype) = (ar.shape(), ar.dtype().clone());
    let rows = shape[0];
    // The product wraps in NumPy, but only for shapes without elements.
    let columns = shape[1..].iter().fold(1usize, |a, &n| a.wrapping_mul(n));
    let flat = ascontiguousarray(ar.reshape([rows as isize, columns as isize])?)?;
    let fields: Vec<FieldSpec> =
        (0..columns).map(|i| FieldSpec::new(format!("f{i}"), dtype.clone())).collect();
    let row = DType::from_list(&fields, false);
    let consolidated = if columns > 0 {
        row.and_then(|row| flat.view_dtype(row)).map_err(|e| {
            if !e.is_type_error() {
                return e;
            }
            err!(Type, "The axis argument to unique is not supported for dtype {dtype}")
                .with_cause(e)
        })?
    } else {
        NdArray::zeros(rows, row?)?
    };
    let mut out = unique1d(&consolidated, opts)?;
    let mut uniq_shape = as_isize(shape);
    uniq_shape[0] = out.values.size() as isize;
    let uniq = out.values.view_dtype(&dtype)?.reshape(uniq_shape)?;
    out.values = moveaxis(&uniq, 0, axis)?;
    Ok(out)
}

/// `_unique1d`
fn unique1d(ar: &NdArray, opts: &UniqueOpts) -> Result<UniqueResult> {
    let mut out = UniqueResult { values: ar.clone(), index: None, inverse: None, counts: None };
    let optional_indices = opts.return_index || opts.return_inverse;
    if !optional_indices
        && !opts.return_counts
        && let Some(values) = unique_hash(&ar.ravel()?, opts.equal_nan)?
    {
        if opts.sorted {
            values.sort(-1)?;
        }
        out.values = values;
        return Ok(out);
    }

    let mut perm = None;
    let aux = if optional_indices {
        let ar = ar.ravel()?;
        // Without `return_index` it is not specified in which order equal elements come. It shows
        // in the inverse of different NaNs, and in the sign of zeros.
        let order = if opts.return_index { stable() } else { Default::default() };
        let positions = argsort_with(&ar, -1, &order)?;
        let aux = ar.i(&positions)?;
        perm = Some(positions);
        aux
    } else {
        let ar = ar.flatten()?;
        ar.sort(-1)?;
        ar
    };
    let mask = first_of_each(&aux, opts.equal_nan)?;
    out.values = aux.i(&mask)?;
    if let Some(perm) = perm {
        if opts.return_index {
            out.index = Some(perm.i(&mask)?);
        }
        if opts.return_inverse {
            let number = umath::subtract(mask.cumsum(None)?, 1)?;
            let inverse = NdArray::zeros(mask.size(), DType::I64)?;
            inverse.set_i(&perm, number)?;
            out.inverse = Some(inverse);
        }
    }
    if opts.return_counts {
        let mut ends = mask.nonzero()?;
        ends.push(NdArray::from([mask.size() as i64]));
        out.counts = Some(diff(&concatenate(&ends, 0)?)?);
    }
    Ok(out)
}

/// Which elements of the sorted array differ from the one before.
fn first_of_each(aux: &NdArray, equal_nan: bool) -> Result<NdArray> {
    let n = aux.size();
    let mask = NdArray::zeros(n, DType::BOOL)?;
    mask.i(s![..1])?.fill(true)?;
    let kind = aux.dtype().kind();
    if equal_nan
        && n > 0
        && matches!(kind, 'c' | 'f' | 'm' | 'M')
        && truth_value(&umath::isnan(aux.i(-1)?)?)?
    {
        let first_nan = if kind == 'c' {
            // Complex numbers with a NaN in one part or both are all the same.
            searchsorted(&umath::isnan(aux)?, true)?
        } else {
            searchsorted(aux, aux.i(-1)?)?
        };
        let first_nan = first_nan.item::<i64>()? as usize;
        if first_nan > 0 {
            let differs = aux.i(s![1..first_nan])?.ne(&aux.i(s![..first_nan - 1])?)?;
            mask.set_i(s![1..first_nan], differs)?;
        }
        mask.i(s![first_nan..first_nan + 1])?.fill(true)?;
        mask.i(s![first_nan + 1..])?.fill(false)?;
    } else if n > 1 {
        mask.set_i(s![1..], aux.i(s![1..])?.ne(&aux.i(s![..-1])?)?)?;
    }
    Ok(mask)
}

/// Result of [`unique_all`].
#[derive(Clone, Debug)]
pub struct UniqueAllResult {
    pub values: NdArray,
    /// Position of the first occurrence of each value in the flattened array.
    pub indices: NdArray,
    /// Positions in `values` that make up the array again.
    pub inverse_indices: NdArray,
    pub counts: NdArray,
}

/// Result of [`unique_counts`].
#[derive(Clone, Debug)]
pub struct UniqueCountsResult {
    pub values: NdArray,
    pub counts: NdArray,
}

/// Result of [`unique_inverse`].
#[derive(Clone, Debug)]
pub struct UniqueInverseResult {
    pub values: NdArray,
    /// Positions in `values` that make up the array again.
    pub inverse_indices: NdArray,
}

fn distinct_nans() -> UniqueOpts {
    UniqueOpts { equal_nan: false, ..Default::default() }
}

/// `np.unique_all(x)`: distinct elements with their first positions, the inverse and the
/// counts. Every NaN is a value of its own.
pub fn unique_all(x: impl IntoArray) -> Result<UniqueAllResult> {
    let opts = UniqueOpts {
        return_index: true,
        return_inverse: true,
        return_counts: true,
        ..distinct_nans()
    };
    let u = unique_with(x, &opts)?;
    Ok(UniqueAllResult {
        values: u.values,
        indices: u.index.expect("asked for"),
        inverse_indices: u.inverse.expect("asked for"),
        counts: u.counts.expect("asked for"),
    })
}

/// `np.unique_counts(x)`: distinct elements and how often they occur. Every NaN is a value of
/// its own.
pub fn unique_counts(x: impl IntoArray) -> Result<UniqueCountsResult> {
    let u = unique_with(x, &UniqueOpts { return_counts: true, ..distinct_nans() })?;
    Ok(UniqueCountsResult { values: u.values, counts: u.counts.expect("asked for") })
}

/// `np.unique_inverse(x)`: distinct elements and the positions that make up the array again.
/// Every NaN is a value of its own.
pub fn unique_inverse(x: impl IntoArray) -> Result<UniqueInverseResult> {
    let u = unique_with(x, &UniqueOpts { return_inverse: true, ..distinct_nans() })?;
    Ok(UniqueInverseResult { values: u.values, inverse_indices: u.inverse.expect("asked for") })
}

/// `np.unique_values(x)`: distinct elements, for many dtypes in the order of a hash table.
/// Every NaN is a value of its own.
///
/// The order is the one NumPy has on Linux, except for missing values of a `StringDType`, which
/// NumPy puts at places that change from run to run.
pub fn unique_values(x: impl IntoArray) -> Result<NdArray> {
    Ok(unique_with(x, &UniqueOpts { sorted: false, ..distinct_nans() })?.values)
}
