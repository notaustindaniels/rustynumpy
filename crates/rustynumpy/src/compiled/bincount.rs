//! `bincount` and the direction of bins for `digitize`.
//!
//! Ported from `arr_bincount` and `arr__monotonicity` in `multiarray/compiled_base.c`.

use super::{elements, vector};
use crate::alloc::Allocated;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::RawArray;
use crate::select::convert::Converted;
use std::ops::AddAssign;

/// The smallest and the largest value, or `None` if there are no values.
fn minmax(values: &[isize]) -> Option<(isize, isize)> {
    let &first = values.first()?;
    Some(values.iter().fold((first, first), |(min, max), &value| {
        (min.min(value), max.max(value))
    }))
}

/// Values that are going to be counted, the first half of [`bincount`].
///
/// NumPy does not even look at the weights if it finds an error in the values, or if
/// there are none. This type allows doing the same.
pub struct Bincount<'a> {
    values: Converted<'a>,
    bins: isize,
}

impl<'a> Bincount<'a> {
    /// Checks the values, which have to be an array with one dimension, and finds out
    /// how many bins they need. There will be at least `minlength`.
    ///
    /// Integers of every type are accepted, others only if they can be converted to
    /// `intp` safely.
    ///
    /// # Safety
    /// The array must be readable for as long as the result is used.
    pub unsafe fn new(values: &'a RawArray, minlength: isize) -> Result<Bincount<'a>> {
        let casting = if values.dtype.num().is_integer() {
            Casting::Unsafe
        } else {
            Casting::Safe
        };
        // SAFETY: guaranteed by the caller.
        let values = unsafe { vector(values, &DType::intp(), casting)? };
        if minlength < 0 {
            return Err(Error::value("'minlength' must not be negative"));
        }
        let mut result = Bincount {
            values,
            bins: minlength,
        };
        if let Some((min, max)) = minmax(result.values()) {
            if min < 0 {
                let message = "'list' argument must have no negative elements";
                return Err(Error::value(message));
            }
            result.bins = max.saturating_add(1).max(minlength);
        }
        Ok(result)
    }

    fn values(&self) -> &[isize] {
        // SAFETY: the array was converted to this type, and the caller of `new`
        // guarantees that it can be read.
        unsafe { elements(&self.values) }
    }

    /// Whether there are no values. Then weights do not matter, and the result is
    /// what [`count`](Self::count) returns.
    pub fn is_empty(&self) -> bool {
        self.values.size() == 0
    }

    fn add_up<T: Copy + AddAssign>(
        &self,
        dtype: DType,
        weights: impl Iterator<Item = T>,
    ) -> Result<Allocated> {
        let out = Allocated::zeros(&[self.bins], dtype, Order::C)?;
        // SAFETY: the array is new and has this type and size.
        let bins: &mut [T] =
            unsafe { std::slice::from_raw_parts_mut(out.data.cast(), self.bins as usize) };
        for (&value, weight) in self.values().iter().zip(weights) {
            // Converting the weights may have run code that changed the values.
            if let Some(bin) = bins.get_mut(value as usize) {
                *bin += weight;
            }
        }
        Ok(out)
    }

    /// How often each number occurs, as `intp`.
    pub fn count(&self) -> Result<Allocated> {
        self.add_up(DType::intp(), std::iter::repeat(1isize))
    }

    /// The sum of the weights of all occurrences of each number, as `float64`.
    ///
    /// # Safety
    /// The array must be readable.
    pub unsafe fn sum(&self, weights: &RawArray) -> Result<Allocated> {
        if self.is_empty() {
            return self.count();
        }
        let dtype = DType::of::<f64>();
        // SAFETY: guaranteed by the caller.
        let weights = unsafe { vector(weights, &dtype, Casting::Safe)? };
        if weights.size() != self.values.size() {
            let message = "The weights and list don't have the same length.";
            return Err(Error::value(message));
        }
        // SAFETY: the array was converted to this type.
        let weights: &[f64] = unsafe { elements(&weights) };
        self.add_up(dtype, weights.iter().copied())
    }
}

/// Counts how often each non-negative integer occurs, or adds up weights
/// (`np.bincount`).
///
/// See [`Bincount`] for a way to convert the weights only when NumPy does.
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn bincount(
    values: &RawArray,
    weights: Option<&RawArray>,
    minlength: isize,
) -> Result<Allocated> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let bins = Bincount::new(values, minlength)?;
        match weights {
            None => bins.count(),
            Some(weights) => bins.sum(weights),
        }
    }
}

/// Whether `f` is true for any two neighbours.
fn any_pair(values: &[f64], f: impl Fn(f64, f64) -> bool) -> bool {
    // Without an exit in the innermost loop the compiler can vectorise it.
    const BLOCK: usize = 256;
    (0..values.len().saturating_sub(1))
        .step_by(BLOCK)
        .any(|start| {
            let block = &values[start..values.len().min(start + BLOCK + 1)];
            let pairs = block.iter().zip(&block[1..]);
            pairs.fold(false, |found, (&a, &b)| found | f(a, b))
        })
}

/// 1 if the values never decrease, -1 if they never increase, 0 otherwise
/// (`check_array_monotonic`). Equal values, or none, count as increasing.
fn direction(values: &[f64]) -> i32 {
    let Some((&first, rest)) = values.split_first() else {
        return 1;
    };
    let Some(i) = rest.iter().position(|&value| value != first) else {
        return 1;
    };
    // Comparisons with NaN are false, which makes them count as decreasing here and
    // as anything afterwards.
    if first < rest[i] {
        i32::from(!any_pair(&rest[i..], |a, b| a > b))
    } else {
        -i32::from(!any_pair(&rest[i..], |a, b| a < b))
    }
}

/// Whether the elements of an array with one dimension are sorted: 1 if in ascending
/// order, -1 if in descending order, 0 if not (`_monotonicity`, for `np.digitize`).
/// They are converted to `float64` first.
///
/// # Safety
/// The array must be readable.
pub unsafe fn monotonicity(bins: &RawArray) -> Result<i32> {
    // SAFETY: guaranteed by the caller; the array is converted to this type.
    unsafe {
        let bins = vector(bins, &DType::of::<f64>(), Casting::Safe)?;
        Ok(direction(elements(&bins)))
    }
}
