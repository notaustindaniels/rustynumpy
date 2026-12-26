//! `np.count_nonzero` (`PyArray_CountNonzero` in `multiarray/item_selection.c`,
//! `count_nonzero` in `numpy/_core/numeric.py`).

use smallvec::SmallVec;

use crate::args::{Axis, Casting, Dims, Order};
use crate::array::NdArray;
use crate::array::require_cast;
use crate::cast::{CastFlags, CastLoop, CastOpts, get_cast};
use crate::dtype::{DType, TypeNum};
use crate::dtype_ops::{count_nonzero_run, is_true};
use crate::error::Result;
use crate::strided::{LoopNest, NestOrder, best_axis_order};

/// Optional arguments of [`count_nonzero_with`].
#[derive(Clone, Debug, Default)]
pub struct CountNonzeroOpts {
    /// Axes along which to count; all of them by default.
    pub axis: Axis,
    /// Leave those axes in the result, with length one.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Number of elements that are true (not zero).
pub fn count_nonzero(a: &NdArray) -> Result<usize> {
    let nest = LoopNest::new(a.shape(), &[(a.data_ptr(), a.strides())], NestOrder::Any);
    let mut count = 0;
    // SAFETY: elements of `a`.
    unsafe {
        nest.run(|p, s, n| {
            count += count_nonzero_run(a.dtype(), p[0], s[0], n)?;
            Ok(())
        })?
    };
    Ok(count)
}

/// `np.count_nonzero(a, axis, keepdims=keepdims)`: the numbers of true elements along the
/// given axes as `int64`.
pub fn count_nonzero_with(a: &NdArray, opts: &CountNonzeroOpts) -> Result<NdArray> {
    if opts.axis.is_none() && !opts.keepdims {
        return Ok(NdArray::from_elem(count_nonzero(a)? as i64));
    }
    let dtype = a.dtype();
    if dtype.has_fields() {
        // In contrast to the plain count, NumPy converts the elements here.
        require_cast(dtype, &DType::BOOL, Casting::Unsafe, a.ndim() == 0)?;
    }
    let axes = opts.axis.resolve_reduce(a.ndim())?;
    let lengths = a.shape().iter().enumerate();
    let shape: Dims = lengths.map(|(i, &n)| if axes.contains(&i) { 1 } else { n }).collect();
    // NumPy adds up flags: a copy with the same order, but for strings the result of a
    // comparison.
    let zero = |(&n, &s): (&usize, &isize)| n > 1 && s == 0;
    let ordered = match dtype.num() {
        TypeNum::Bool => true,
        // New arrays without elements have strides of 0.
        _ if a.size() == 0 => false,
        TypeNum::String | TypeNum::Unicode => true,
        _ => !a.shape().iter().zip(a.strides()).any(zero),
    };
    let flags = if !ordered {
        // SAFETY: only the strides are used.
        Some(unsafe { a.uninit_like(None, &DType::BOOL, Order::K)? })
    } else {
        None
    };
    let layout = flags.as_ref().unwrap_or(a).strides();
    let kept: SmallVec<[usize; 4]> =
        (0..a.ndim()).filter(|i| opts.keepdims || !axes.contains(i)).collect();
    let out_shape: Dims = kept.iter().map(|&i| shape[i]).collect();
    let order: SmallVec<[usize; 4]> = best_axis_order(a.shape(), &[layout])
        .iter()
        .filter_map(|axis| kept.iter().position(|i| i == axis))
        .collect();
    // SAFETY: filled with zeros below.
    let out = unsafe { NdArray::uninit_axis_order(&out_shape, DType::I64, &order)? };
    out.fill(0)?;

    let mut strides: SmallVec<[isize; 4]> = SmallVec::from_elem(0, a.ndim());
    for (&i, &stride) in kept.iter().zip(out.strides()) {
        if !axes.contains(&i) {
            strides[i] = stride;
        }
    }
    let ops = [(a.data_ptr(), a.strides()), (out.data_ptr(), &strides[..])];
    let nest = LoopNest::new(a.shape(), &ops, NestOrder::Any);
    let cast = truth_kernel(dtype)?;
    // Signalling NaNs are reported by conversions, but not reliably by loops that count.
    let countable = cast.as_ref().is_none_or(|cast| cast.flags.contains(CastFlags::NO_FPE));
    let mut flags = [0u8; 256];
    // SAFETY: elements of `a` and counters of `out`, which is new.
    let mut count_all = || unsafe {
        nest.run(|p, s, n| {
            let counter = |i: usize| p[1].wrapping_offset(i as isize * s[1]) as *mut i64;
            if s[1] == 0 && countable {
                *counter(0) += count_nonzero_run(dtype, p[0], s[0], n)? as i64;
                return Ok(());
            }
            let mut start = 0;
            while start < n {
                let count = (n - start).min(flags.len());
                let from = p[0].wrapping_offset(start as isize * s[0]);
                match &cast {
                    Some(cast) => cast.call(from, s[0], flags.as_mut_ptr(), 1, count)?,
                    None => {
                        for (i, flag) in flags[..count].iter_mut().enumerate() {
                            let element = from.wrapping_offset(i as isize * s[0]);
                            *flag = is_true(dtype, element)? as u8;
                        }
                    }
                }
                if s[1] == 0 {
                    *counter(0) += flags[..count].iter().map(|&flag| flag as i64).sum::<i64>();
                } else if s[1] == size_of::<i64>() as isize {
                    let to = counter(start);
                    for (i, &flag) in flags[..count].iter().enumerate() {
                        *to.add(i) += flag as i64;
                    }
                } else {
                    for (i, &flag) in flags[..count].iter().enumerate() {
                        *counter(start + i) += flag as i64;
                    }
                }
                start += count;
            }
            Ok(())
        })
    };
    match &cast {
        Some(cast) => cast.checked(count_all)?,
        None => count_all()?,
    }
    Ok(out)
}

/// Kernel that converts numbers to flags 0 and 1. `None` for all other dtypes.
pub(super) fn truth_kernel(dtype: &DType) -> Result<Option<CastLoop>> {
    if !dtype.num().is_number() {
        return Ok(None);
    }
    get_cast(dtype, &DType::BOOL, CastOpts::default()).map(Some)
}
