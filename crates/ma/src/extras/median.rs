//! Median of masked arrays (`median` in `ma/extras.py`, `_ureduce` in
//! `lib/_function_base_impl.py`, `_median_nancheck` in `lib/_utils_impl.py`).

use std::cell::RefCell;

use rustynumpy_core::args::{normalize_axis_index, normalize_axis_tuple};
use rustynumpy_core::create;
use rustynumpy_core::manip::take_along_axis;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::reductions::AnyOpts;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::{
    Axis, Casting, Index, NdArray, Operand, Result, Slice, bail, s, ufuncs, umath,
};
use rustynumpy_lib::statistics::{MedianOpts, median_watched};

use crate::array::{MaCountOpts, minimum_fill_value};
use crate::functions::args::{any, any_true, copy_where, data_of, not};
use crate::functions::wrap::{MaUFuncOpts, call_ufunc, wrap_in_place};
use crate::functions::{MaOut, MaSortOpts, MaSumOpts, sort_with};
use crate::masks::{Mask, getmaskarray};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`median_with`].
#[derive(Clone, Debug, Default)]
pub struct MaMedianOpts {
    /// Where the result goes. For several floating point medians of a masked array this has to be
    /// a masked array, too.
    pub out: Option<MaOut>,
    /// Use the memory of the array for the calculation, which reorders its elements.
    pub overwrite_input: bool,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Median of the elements of `a` over `axis`; `None` stands for all axes. Masked elements do not
/// count, and where nothing is left, the result is masked.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::median};
/// let mask = [false, false, false, true, true, true];
/// let x = MaskedArray::with_mask([0, 1, 3, 4, 5, 6], mask)?;
/// assert_eq!(median(&x, None)?.item::<f64>()?, Some(1.0));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn median(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    median_with(a, axis, &MaMedianOpts::default())
}

/// `np.ma.median(a, axis, out, overwrite_input, keepdims)`
pub fn median_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaMedianOpts,
) -> Result<MaskedValue> {
    let (a, axis) = (a.into(), axis.into());
    match a.as_masked_array() {
        Some(a) => reduce(a, axis, opts),
        None => of_plain(&data_of(&a)?, axis, opts),
    }
}

/// The median of an array without a mask, which is masked only if it goes to a masked array.
fn of_plain(a: &NdArray, axis: Axis, opts: &MaMedianOpts) -> Result<MaskedValue> {
    let MaMedianOpts { out, overwrite_input, keepdims, __more: () } = opts;
    let plain = MedianOpts {
        out: out.as_ref().map(|out| out.data().clone()),
        overwrite_input: *overwrite_input,
        keepdims: *keepdims,
        ..Default::default()
    };
    let result = if let Some(MaOut::Masked(out)) = out {
        let part = match keepdims {
            true => {
                let reduced = reduced_axes(&axis, a.ndim())?;
                part_of(&out.into(), a.ndim(), reduced.as_deref())?
            }
            false => out.into(),
        };
        let MaOut::Masked(part) = part else { unreachable!("a part of a masked array") };
        let wrapped = RefCell::new(None);
        median_watched(a, &axis, &plain, |count| {
            // The mean ends with a division, which has a domain for this output.
            let inputs = [MaArg::from(&part), (count as i64).into()];
            wrapped.replace(Some(wrap_in_place(Some(&ufuncs::DIVIDE), &inputs, &part)?));
            Ok(())
        })?;
        match wrapped.into_inner() {
            Some(wrapped) if !keepdims => wrapped.into(),
            // The part has written to the memory of the whole.
            _ => out.clone().into(),
        }
    } else {
        MaskedValue::Value(median_watched(a, &axis, &plain, |_| Ok(()))?)
    };
    if result.data().ndim() == 0 {
        return Ok(result);
    }
    Ok(MaskedArray::new(result)?.into())
}

/// The axes from the start, `None` for all of them.
fn reduced_axes(axis: &Axis, ndim: usize) -> Result<Option<Vec<usize>>> {
    Ok(match axis {
        Axis::None => None,
        Axis::One(axis) => Some(normalize_axis_tuple(&[*axis], ndim, None, false)?.to_vec()),
        Axis::Many(axes) => Some(normalize_axis_tuple(axes, ndim, None, false)?.to_vec()),
    })
}

/// The view of `out` without the axes that it keeps with length 1.
fn part_of(out: &MaOut, ndim: usize, axes: Option<&[usize]>) -> Result<MaOut> {
    let mut index = vec![Index::Ellipsis];
    index.extend((0..ndim).map(|i| match axes.is_none_or(|axes| axes.contains(&i)) {
        true => Index::Int(0),
        false => Slice::default().into(),
    }));
    Ok(match out {
        MaOut::Array(out) => MaOut::Array(out.index(&index)?),
        MaOut::Masked(out) => match out.index(&index)? {
            MaskedValue::Array(out) => MaOut::Masked(out),
            _ => unreachable!("an ellipsis selects an array"),
        },
    })
}

/// `_ureduce(a, _median, ...)`: with several axes, or with `keepdims`.
fn reduce(a: MaskedArray, axis: Axis, opts: &MaMedianOpts) -> Result<MaskedValue> {
    let ndim = a.ndim();
    let axes = reduced_axes(&axis, ndim)?;
    let reduced = |i: usize| axes.as_ref().is_none_or(|axes| axes.contains(&i));
    let part = match &opts.out {
        Some(out) if opts.keepdims => Some(part_of(out, ndim, axes.as_deref())?),
        out => out.clone(),
    };
    let (a, axis) = match axes.as_deref() {
        None => (a, None),
        Some([axis]) => (a, Some(*axis as isize)),
        Some(axes) => {
            let keep: Vec<usize> = (0..ndim).filter(|i| !axes.contains(i)).collect();
            let order: Vec<isize> =
                keep.iter().chain(&sorted(axes)).map(|&axis| axis as isize).collect();
            let mut shape: Vec<isize> = keep.iter().map(|&i| a.shape()[i] as isize).collect();
            shape.push(-1);
            (a.transpose(order)?.reshape(shape)?, Some(-1))
        }
    };
    let result = masked_median(a, axis, part, opts.overwrite_input)?;
    let result = match (result, &opts.out) {
        // The part has written to the memory of the whole.
        (_, Some(out)) if opts.keepdims => return Ok(out.clone().into()),
        (Median::Out(out), _) => return Ok(out.into()),
        (Median::Value(result), _) if !opts.keepdims => return Ok(result),
        (Median::Number(number), _) => {
            let number = number.to_array()?;
            if opts.keepdims {
                let class = if number.dtype().kind() == 'f' { "float" } else { "int" };
                bail!(Type, "'{class}' object is not subscriptable");
            }
            return Ok(MaskedValue::Value(number));
        }
        (Median::Value(result), _) => result,
    };
    let mut index = vec![Index::Ellipsis];
    index.extend((0..ndim).map(|i| match reduced(i) {
        true => Index::NewAxis,
        false => Slice::default().into(),
    }));
    Ok(match result {
        MaskedValue::Value(a) => MaskedValue::Value(a.index(&index)?),
        // Also makes an array of `masked`.
        a => a.into_array()?.index(&index)?,
    })
}

fn sorted(axes: &[usize]) -> Vec<usize> {
    let mut axes = axes.to_vec();
    axes.sort();
    axes
}

/// What [`masked_median`] returns.
enum Median {
    /// The array that was given for the result.
    Out(MaOut),
    Value(MaskedValue),
    /// A number of Python.
    Number(Operand),
}

/// `_median`
fn masked_median(
    mut a: MaskedArray,
    axis: Option<isize>,
    out: Option<MaOut>,
    overwrite_input: bool,
) -> Result<Median> {
    let inexact = matches!(a.dtype().kind(), 'f' | 'c');
    // NaN has to come after what is masked, so that it is noticed.
    let sort_opts =
        MaSortOpts { fill_value: inexact.then(|| f64::INFINITY.into()), ..Default::default() };
    let sorted = match (overwrite_input, axis) {
        (true, None) => {
            let mut a = a.ravel()?;
            a.sort_with(-1, &sort_opts)?;
            a
        }
        (true, Some(axis)) => {
            a.sort_with(axis, &sort_opts)?;
            a
        }
        (false, axis) => {
            sort_with(&a, axis.map_or(Axis::None, Axis::One), &sort_opts)?.into_array()?
        }
    };
    let axis = normalize_axis_index(axis.unwrap_or(0), sorted.ndim(), None)?;
    let sum_opts = MaSumOpts { out: out.clone(), ..Default::default() };
    // Functions with an output return it.
    let wrapped = |result: MaskedValue| match (&out, result) {
        (None, result) => Median::Value(result),
        (Some(MaOut::Array(out)), _) => Median::Out(out.into()),
        (Some(MaOut::Masked(_)), MaskedValue::Array(out)) => Median::Out(out.into()),
        (Some(out), _) => Median::Out(out.clone()),
    };
    if sorted.shape()[axis] == 0 {
        return Ok(wrapped(sorted.mean_with(axis as isize, &sum_opts)?));
    }
    if sorted.ndim() == 1 {
        let count = sorted.count(None)?.item::<i64>()? as isize;
        let (half, odd) = (count / 2, count % 2);
        let middle = sorted.i(s![half + odd - 1..half + 1])?.into_array()?;
        let mut result = if inexact {
            // Not the mean, because that masks infinity.
            let mut sum = middle.sum_with(None, &sum_opts)?;
            if odd == 0 {
                let opts = MaUFuncOpts {
                    out: out.as_ref().map(|_| into_out(sum.clone())),
                    casting: Casting::Safe,
                    ..Default::default()
                };
                let mut half = call_ufunc(&ufuncs::DIVIDE, &[sum.into(), 2.0.into()], &opts)?;
                sum = half.pop().expect("a ufunc returns all outputs");
            }
            check_nan(&sorted, sum, axis, out.is_some())?
        } else {
            middle.mean_with(None, &sum_opts)?
        };
        if result.is_masked() || any_true(&result.mask())? {
            let all_masked = match sorted.mask() {
                Mask::NoMask => false,
                Mask::Array(mask) => mask.all(None)?.item()?,
            };
            if !all_masked && out.is_none() {
                // The element in the middle is as large as what stands for masked ones.
                match minimum_fill_value(&sorted)? {
                    Some(number) => return Ok(Median::Number(number)),
                    None => result = MaskedValue::Masked,
                }
            }
        }
        return Ok(wrapped(result));
    }
    let count = sorted.count_with(axis as isize, &MaCountOpts { keepdims: true, ..Default::default() })?;
    let high = umath::floor_divide(&count, 2)?;
    let odd = umath::remainder(&count, 2)?.rich_compare(&1.into(), CmpOp::Eq)?;
    let low = umath::subtract(&high, umath::logical_not(&odd)?.astype(high.dtype())?)?;
    let positions = create::concatenate(&[low, high], axis as isize)?;
    let taken = |a: &NdArray| take_along_axis(a, &positions, axis as isize);
    let middle = sorted.map(taken)?;
    if let (true, Mask::Array(mask), Mask::Array(all)) =
        (any_true(middle.mask())?, middle.mask(), sorted.mask())
    {
        // Elements as large as what stands for masked ones may be anywhere among those.
        let all = all.all_with(axis as isize, &AnyOpts { keepdims: true, ..Default::default() })?;
        let replaced = umath::bitwise_and(not(&all)?, mask)?;
        if let Some(number) = minimum_fill_value(&sorted)? {
            middle.data().set_i(&replaced, number)?;
        }
        copy_where(mask, false, &replaced)?;
    }
    if !inexact {
        return Ok(wrapped(middle.mean_with(axis as isize, &sum_opts)?));
    }
    let sum = middle.sum_with(axis as isize, &sum_opts)?;
    let MaskedValue::Array(sum) = sum else {
        // What other arrays have as `data` is no array.
        bail!(Type, "return arrays must be of ArrayType");
    };
    let opts = UFuncOpts {
        out: [Some(sum.data().clone())].into_iter().collect(),
        casting: Casting::Unsafe,
        ..Default::default()
    };
    ufuncs::DIVIDE.call_with(&[sum.data().into(), 2.0.into()], &opts)?;
    Ok(wrapped(check_nan(&sorted, sum.into(), axis, true)?))
}

fn into_out(value: MaskedValue) -> MaOut {
    match value {
        MaskedValue::Array(a) => a.into(),
        value => value.data().into(),
    }
}

/// `_median_nancheck`: the median is NaN where the last element of the sorted array is.
fn check_nan(
    sorted: &MaskedArray,
    result: MaskedValue,
    axis: usize,
    is_array: bool,
) -> Result<MaskedValue> {
    if sorted.size() == 0 {
        return Ok(result);
    }
    let last = sorted.take(-1, axis as isize)?;
    let is_nan = umath::isnan(&last.data())?;
    let is_nan = umath::bitwise_and(&is_nan, not(&getmaskarray(&last)?)?)?;
    if !any(&is_nan)? {
        return Ok(result);
    }
    if let (MaskedValue::Value(_), false) = (&result, is_array) {
        // Scalars do not keep another order of bytes.
        let last = last.data();
        return Ok(MaskedValue::Value(last.astype(last.dtype().to_native())?));
    }
    copy_where(&result.data(), &last.data(), &is_nan)?;
    Ok(result)
}

