//! `median` (`lib/_function_base_impl.py`, `_median_nancheck` in `lib/_utils_impl.py`).

use rustynumpy_core::reductions::MeanOpts;
use rustynumpy_core::sorting::partition;
use rustynumpy_core::umath;
use rustynumpy_core::{Axis, NdArray, Result, args::Casting};

use super::lanes::{self, Lanes};
use super::scalars::{any, at_axis, copy_where, is_inexact, native, slice, unboxed};

/// Options of [`median_with`] and [`nanmedian_with`](crate::nanfunctions::nanmedian_with).
#[derive(Clone, Debug, Default)]
pub struct MedianOpts {
    /// Where the result goes.
    pub out: Option<NdArray>,
    /// Use the memory of the array for the calculation, which reorders its elements.
    pub overwrite_input: bool,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Median of the elements of `a` over `axis`; `None` stands for all axes. It is the mean of the
/// two middle elements if their number is even, and NaN if one of them is.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_lib::statistics::median;
///
/// let a = NdArray::from_vec(vec![10, 7, 4, 3]);
/// assert_eq!(median(&a, None)?.item::<f64>()?, 5.5);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn median(a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
    median_with(a, axis, &MedianOpts::default())
}

/// `np.median(a, axis, out, overwrite_input, keepdims)`
pub fn median_with(a: &NdArray, axis: impl Into<Axis>, opts: &MedianOpts) -> Result<NdArray> {
    median_watched(a, &axis.into(), opts, |_| Ok(()))
}

/// [`median_with`] that calls `after_mean` with the number of elements in each mean once those are
/// in `out`, before it looks for NaN. Masked arrays get their mask at this point.
#[doc(hidden)]
pub fn median_watched(
    a: &NdArray,
    axis: &Axis,
    opts: &MedianOpts,
    after_mean: impl Fn(usize) -> Result<()>,
) -> Result<NdArray> {
    let MedianOpts { out, overwrite_input, keepdims, __more: () } = opts;
    lanes::reduce(a, None, axis, out.as_ref(), *keepdims, |lanes| {
        median_of(&lanes, *overwrite_input, &after_mean)
    })
}

fn median_of(
    lanes: &Lanes,
    overwrite_input: bool,
    after_mean: &dyn Fn(usize) -> Result<()>,
) -> Result<NdArray> {
    let Lanes { a, axis, out, .. } = lanes;
    let n = axis.map_or(a.size(), |axis| a.shape()[axis]);
    let half = (n / 2) as i64;
    let mut kth = if n % 2 == 0 { vec![half - 1, half] } else { vec![half] };
    let supports_nans = is_inexact(a.dtype()) || a.dtype().num().is_datetime();
    if supports_nans {
        kth.push(-1);
    }
    let part = if overwrite_input {
        let part = if axis.is_none() { a.ravel()? } else { a.clone() };
        part.partition(kth, axis.unwrap_or(0))?;
        part
    } else {
        partition(a, kth, axis.map_or(Axis::None, Axis::from))?
    };

    let axis = axis.unwrap_or(0);
    // One element or two: the mean settles the dtype in both cases.
    let first = half - i64::from(n % 2 == 0);
    let middle = part.index(&at_axis(axis, slice(first as isize, half as isize + 1)))?;
    let mean = MeanOpts { out: out.clone(), ..Default::default() };
    let result = unboxed(middle.mean_with(axis, &mean)?)?;
    after_mean(middle.shape()[axis])?;
    if supports_nans && n > 0 { nan_check(&part, result, axis, out.is_some()) } else { Ok(result) }
}

/// Put the last elements of the partitioned lanes into the result where they are NaN.
fn nan_check(part: &NdArray, result: NdArray, axis: usize, is_array: bool) -> Result<NdArray> {
    if part.size() == 0 {
        return Ok(result);
    }
    let mut last = part.take(-1, axis)?;
    if last.ndim() == 0 {
        last = native(last)?;
    }
    let is_nan = umath::isnan(&last)?;
    if !any(&is_nan)? {
        return Ok(result);
    }
    if result.ndim() == 0 && !is_array {
        return Ok(last);
    }
    copy_where(&result, &last, &is_nan, Casting::SameKind)?;
    Ok(result)
}
