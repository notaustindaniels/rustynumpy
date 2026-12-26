//! `np.bincount`, `np.digitize` and `_monotonicity` (`multiarray/compiled_base.c`,
//! `digitize` of `lib/_function_base_impl.py`).

use crate::args::{Casting, Dims, Order};
use crate::array::{NdArray, require_cast};
use crate::bail;
use crate::create::{ArrayOpts, IntoArray, Nested, array_with, asarray};
use crate::dtype::DType;
use crate::error::Result;
use crate::sorting::{SearchSide, SearchsortedOpts};

/// Options of [`bincount_with`].
#[derive(Clone, Debug, Default)]
pub struct BincountOpts {
    /// Number to add for each element, instead of one. The sums are `float64`.
    pub weights: Option<NdArray>,
    /// The result is at least so long.
    pub minlength: isize,
    #[doc(hidden)]
    pub __more: (),
}

/// How often each number from 0 to the largest one occurs in `x`: `np.bincount(x)`.
///
/// ```
/// use rustynumpy_core::raw::bincount;
/// assert_eq!(bincount([1, 0, 1, 3])?.to_vec::<i64>()?, [1, 2, 0, 1]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn bincount(x: impl IntoArray) -> Result<NdArray> {
    bincount_with(x, &BincountOpts::default())
}

/// `np.bincount(x, weights, minlength)`
pub fn bincount_with(x: impl IntoArray, opts: &BincountOpts) -> Result<NdArray> {
    let nested = x.into_nested();
    let is_array = matches!(nested, Nested::Array(_));
    let x = vector_argument(nested, None)?;
    let x = if x.dtype().num().is_integer() {
        // Unsigned 64-bit numbers too: large ones become negative.
        convert(&x, &DType::I64)?
    } else if !is_array && x.size() == 0 {
        // An empty list has no integers, but nothing else either.
        NdArray::from_vec(Vec::<i64>::new())
    } else {
        contiguous(&x, &DType::I64)?
    };
    let Ok(minlength) = usize::try_from(opts.minlength) else {
        bail!(Value, "'minlength' must not be negative");
    };
    let n = x.size();
    if n == 0 {
        return NdArray::zeros(minlength, DType::I64);
    }
    let numbers = x.data_ptr().cast_const().cast::<i64>();
    // SAFETY: `x` has `n` contiguous elements.
    let (min, max) = unsafe { min_max(numbers, n) };
    if min < 0 {
        bail!(Value, "'list' argument must have no negative elements");
    }
    // NumPy overflows and writes out of bounds if the largest number is `i64::MAX`.
    let len = (max as usize + 1).max(minlength);
    let Some(weights) = &opts.weights else {
        let out = NdArray::zeros(len, DType::I64)?;
        let to = out.data_ptr().cast::<i64>();
        for i in 0..n {
            // SAFETY: `i` is an element of `x`, and `at` one of `out`. It is checked again
            // because another thread could have written to `x`.
            unsafe {
                let at = numbers.add(i).read_unaligned() as usize;
                if at < len {
                    *to.add(at) += 1;
                }
            }
        }
        return Ok(out);
    };
    let weights = vector(weights.into_nested(), &DType::F64)?;
    if weights.size() != n {
        bail!(Value, "The weights and list don't have the same length.");
    }
    let weights = weights.data_ptr().cast_const().cast::<f64>();
    let out = NdArray::zeros(len, DType::F64)?;
    let to = out.data_ptr().cast::<f64>();
    for i in 0..n {
        // SAFETY: as above, and there are `n` weights.
        unsafe {
            let at = numbers.add(i).read_unaligned() as usize;
            if at < len {
                *to.add(at) += weights.add(i).read_unaligned();
            }
        }
    }
    Ok(out)
}

/// # Safety
/// `p` must point to `n > 0` elements.
unsafe fn min_max(p: *const i64, n: usize) -> (i64, i64) {
    // SAFETY: within the array.
    let get = |i| unsafe { p.add(i).read_unaligned() };
    let first = get(0);
    (0..n).map(get).fold((first, first), |(min, max), v| (min.min(v), max.max(v)))
}

/// `a` in C order without gaps, as native `dtype`. The cast is not checked.
pub(super) fn convert(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    let same = a.dtype().num().canonical() == dtype.num() && a.dtype().is_native();
    if same && a.is_c_contiguous() {
        return Ok(a.clone());
    }
    a.converted(dtype, Order::C)
}

/// `PyArray_ContiguousFromAny(a, dtype, 0, 0)`: a safe cast to contiguous memory.
pub(super) fn contiguous(a: &NdArray, dtype: &DType) -> Result<NdArray> {
    require_cast(a.dtype(), dtype, Casting::Safe, a.ndim() == 0)?;
    convert(a, dtype)
}

/// `PyArray_ContiguousFromAny(x, dtype, 1, 1)`
pub(super) fn vector(x: Nested, dtype: &DType) -> Result<NdArray> {
    contiguous(&vector_argument(x, Some(dtype))?, dtype)
}

/// An argument that must be an array or a list with one dimension.
/// The elements of lists are converted to `dtype`, which also works with texts.
fn vector_argument(x: Nested, dtype: Option<&DType>) -> Result<NdArray> {
    // NumPy finds out about the depth before it converts anything.
    let is_number = match &x {
        Nested::Values(v) | Nested::Scalars(v) => v.ndim() == 0,
        Nested::Int(_) => true,
        _ => false,
    };
    let dtype = dtype.filter(|_| !is_number).cloned();
    let opts = ArrayOpts { dtype, copy: None, ndmax: 1, ..Default::default() };
    let x = if let Nested::Array(x) = x { x } else { array_with(x, &opts)? };
    match x.ndim() {
        0 => bail!(Value, "object of too small depth for desired array"),
        1 => Ok(x),
        _ => bail!(Value, "object too deep for desired array"),
    }
}

/// Is `x` sorted? 1 if it increases (or all elements are equal), -1 if it decreases, 0
/// otherwise: `np._core.multiarray._monotonicity(x)`.
pub fn monotonicity(x: impl IntoArray) -> Result<i64> {
    let x = vector(x.into_nested(), &DType::F64)?;
    let (p, n) = (x.data_ptr().cast_const().cast::<f64>(), x.size());
    // SAFETY: `x` has `n` contiguous elements.
    let get = |i| unsafe { p.add(i).read_unaligned() };
    if n == 0 {
        return Ok(1);
    }
    // Equal elements at the start do not tell the direction.
    let first = get(0);
    let Some(start) = (1..n).find(|&i| get(i) != first) else {
        return Ok(1);
    };
    // Written so that NaNs do what they do in C: they never violate an order.
    Ok(if first < get(start) {
        !(start + 1..n).any(|i| get(i - 1) > get(i)) as i64
    } else {
        -(!(start + 1..n).any(|i| get(i - 1) < get(i)) as i64)
    })
}

/// Index of the bin that each element of `x` belongs to: `np.digitize(x, bins)`.
///
/// `bins` must be sorted. If it increases, bin `i` is `bins[i-1] <= x < bins[i]`, or
/// `bins[i-1] < x <= bins[i]` with `right`; if it decreases, `bins[i-1] > x >= bins[i]`, or
/// `bins[i-1] >= x > bins[i]` with `right`. The indices are 0 and `bins.len()` for elements
/// beyond the ends.
///
/// ```
/// use rustynumpy_core::raw::digitize;
/// let bins = digitize([0.2, 6.4, 3.0, 1.6], [0.0, 1.0, 2.5, 4.0, 10.0], false)?;
/// assert_eq!(bins.to_vec::<i64>()?, [1, 4, 3, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn digitize(x: impl IntoArray, bins: impl IntoArray, right: bool) -> Result<NdArray> {
    let (x, bins) = (asarray(x)?, asarray(bins)?);
    if x.dtype().num().is_complex() {
        bail!(Type, "x may not be complex");
    }
    let order = monotonicity(&bins)?;
    if order == 0 {
        bail!(Value, "bins must be monotonically increasing or decreasing");
    }
    // The sides are swapped because the function searches for bins that contain `x`.
    let side = if right { SearchSide::Left } else { SearchSide::Right };
    let opts = SearchsortedOpts { side, ..Default::default() };
    if order == 1 {
        return bins.searchsorted_with(&x, &opts);
    }
    let n = bins.size();
    let step = bins.strides()[0];
    let shape = Dims::from_slice(&[n]);
    let reversed = bins.view_layout(step * (n as isize - 1), shape, [-step][..].into())?;
    let out = reversed.searchsorted_with(&x, &opts)?;
    let to = out.data_ptr().cast::<i64>();
    for i in 0..out.size() {
        // SAFETY: the result of the search is a new contiguous array.
        unsafe { *to.add(i) = n as i64 - *to.add(i) };
    }
    Ok(out)
}
