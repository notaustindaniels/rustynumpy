//! `append`, `insert`, `delete` and `trim_zeros` (`lib/_function_base_impl.py`).

use std::fmt::Display;
use std::str::FromStr;

use super::{at_axis, slice};
use crate::args::{Axis, Order};
use crate::array::{NdArray, moveaxis};
use crate::create::{
    ArangeOpts, ArrayOpts, IntoArray, arange_with, array_with, asarray, concatenate, empty_order,
    ones,
};
use crate::datetime::calendar::{DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::index::funcs::{argwhere, flatnonzero};
use crate::index::{Index, Slice};
use crate::object::{CmpOp, ObjectRef, runtime};
use crate::operand::Operand;
use crate::printing::array_str;
use crate::pyint::PyInt;
use crate::pytext::{repr_f64, repr_str};
use crate::scalar::Scalar;
use crate::umath::ufuncs;
use crate::{bail, err};

/// Join `values` to the end of an array along `axis`. Without an axis, both are
/// flattened first.
pub fn append(a: &NdArray, values: impl IntoArray, axis: impl Into<Axis>) -> Result<NdArray> {
    let axis = axis.into();
    let values = asarray(values)?;
    if axis.is_none() {
        return concatenate(&[a.ravel()?, values.ravel()?], 0);
    }
    concatenate(&[a, &values], axis)
}

/// The array and the axis that [`insert`] and [`delete`] work on, and the memory order
/// of their results.
fn target(a: &NdArray, axis: Axis) -> Result<(NdArray, usize, Order)> {
    let order = if a.flags().fnc() { Order::F } else { Order::C };
    if axis.is_none() {
        return Ok((a.ravel()?, 0, order));
    }
    let axis = axis.single(a.ndim())?;
    Ok((a.clone(), axis, order))
}

/// An empty array that differs from `a` in the length of one axis.
fn with_length(a: &NdArray, axis: usize, n: usize, order: Order) -> Result<NdArray> {
    let mut shape = a.shape().to_vec();
    shape[axis] = n;
    empty_order(&shape, a.dtype(), order)
}

/// Copy the elements `from` of an axis of `a` to the elements `to` of `new`.
fn copy_part(
    new: &NdArray,
    to: impl Into<Index>,
    a: &NdArray,
    from: impl Into<Index>,
    axis: usize,
) -> Result<()> {
    new.index(&at_axis(axis, to))?.assign(&a.index(&at_axis(axis, from))?)
}

fn out_of_bounds(index: impl Display, axis: usize, n: usize) -> Error {
    err!(Index, "index {index} is out of bounds for axis {axis} with size {n}")
}

/// Copy of an array without some of its parts along `axis`; without an axis, of the
/// flattened array. `obj` says which: a position, a slice, a list of positions or a
/// mask of booleans.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::delete};
/// let a = NdArray::from_shape_vec([2, 3], vec![1, 2, 3, 4, 5, 6])?;
/// assert_eq!(delete(&a, 1, 1)?.to_vec::<i32>()?, [1, 3, 4, 6]);
/// assert_eq!(delete(&a, [0, -1], None)?.to_vec::<i32>()?, [2, 3, 4, 5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn delete(a: &NdArray, obj: impl Into<Index>, axis: impl Into<Axis>) -> Result<NdArray> {
    let (a, axis, order) = target(a, axis.into())?;
    let n = a.shape()[axis];
    let obj = match obj.into() {
        Index::Slice(s) => return delete_slice(&a, s, axis, order),
        Index::Int(i) => return delete_one(&a, &i.into(), axis, order),
        Index::Array(obj) => obj,
        Index::NewAxis | Index::Ellipsis | Index::Field(_) | Index::Fields(_) => {
            bail!(Index, "arrays used as indices must be of integer (or boolean) type")
        }
    };
    if obj.size() == 1 && obj.dtype().num().is_integer() {
        return delete_one(&a, &integer(&obj)?, axis, order);
    }
    let keep = if obj.dtype().num().is_bool() {
        if obj.shape() != [n] {
            bail!(
                Value,
                "boolean array argument obj to delete must be one dimensional and match the axis \
                 length of {n}"
            );
        }
        ufuncs::LOGICAL_NOT.call([obj.into()])?
    } else {
        let keep = ones(n, DType::BOOL)?;
        keep.set_index(&[Index::Array(obj)], false)?;
        keep
    };
    a.index(&at_axis(axis, keep))
}

fn delete_one(a: &NdArray, obj: &PyInt, axis: usize, order: Order) -> Result<NdArray> {
    let n = a.shape()[axis];
    let Some(i) = position(obj, n).filter(|&i| i < n) else {
        return Err(out_of_bounds(obj, axis, n));
    };
    let new = with_length(a, axis, n - 1, order)?;
    let i = Some(i as isize);
    copy_part(&new, slice(None, i), a, slice(None, i), axis)?;
    copy_part(&new, slice(i, None), a, slice(i.map(|i| i + 1), None), axis)?;
    Ok(new)
}

/// The position from the start that an integer in `-n..=n` stands for.
fn position(obj: &PyInt, n: usize) -> Option<usize> {
    let i = obj.as_i64()? as isize;
    let i = if i < 0 { i.checked_add_unsigned(n)? } else { i };
    usize::try_from(i).ok().filter(|&i| i <= n)
}

/// The only element of an array of integers.
fn integer(a: &NdArray) -> Result<PyInt> {
    Ok(if a.dtype().num().is_unsigned() {
        a.astype(DType::U64)?.item::<u64>()?.into()
    } else {
        a.astype(DType::I64)?.item::<i64>()?.into()
    })
}

fn delete_slice(a: &NdArray, obj: Slice, axis: usize, order: Order) -> Result<NdArray> {
    let n = a.shape()[axis] as isize;
    let (start, step, count) = obj.indices(n as usize)?;
    if count == 0 {
        return a.copy_order(order);
    }
    let count = count as isize;
    let last = start + (count - 1) * step;
    // The same positions in increasing order.
    let (start, stop, step) = (start.min(last), start.max(last) + 1, step.saturating_abs());

    let new = with_length(a, axis, (n - count) as usize, order)?;
    if start != 0 {
        copy_part(&new, slice(None, Some(start)), a, slice(None, Some(start)), axis)?;
    }
    if stop != n {
        copy_part(&new, slice(Some(stop - count), None), a, slice(Some(stop), None), axis)?;
    }
    if step != 1 {
        let keep = ones((stop - start) as usize, DType::BOOL)?;
        keep.set_i(slice(None, None).by(step), false)?;
        let middle = a.index(&at_axis(axis, slice(Some(start), Some(stop))))?;
        copy_part(&new, slice(Some(start), Some(stop - count)), &middle, keep, axis)?;
    }
    Ok(new)
}

/// Copy of an array with values inserted before the given positions along `axis`;
/// without an axis, of the flattened array. The positions refer to `a` as it is: they
/// can be an integer, a slice, a list or a mask of booleans.
///
/// The values are converted to the dtype of `a` and broadcast against the space that is
/// made for them. A single position is special: it takes any number of values, and if
/// it is not in a list, the first axis of the values belongs to `axis`.
///
/// ```
/// use rustynumpy_core::{NdArray, manip::insert};
/// let a = NdArray::from_shape_vec([2, 2], vec![1, 2, 3, 4])?;
/// assert_eq!(insert(&a, 1, 9, 1)?.to_vec::<i32>()?, [1, 9, 2, 3, 9, 4]);
/// assert_eq!(insert(&a, [0, -1], [7, 8], None)?.to_vec::<i32>()?, [7, 1, 2, 3, 8, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn insert(
    a: &NdArray,
    obj: impl Into<Index>,
    values: impl IntoArray,
    axis: impl Into<Axis>,
) -> Result<NdArray> {
    let (a, axis, order) = target(a, axis.into())?;
    let n = a.shape()[axis];
    let intp = || ArangeOpts { dtype: Some(DType::INTP), ..Default::default() };
    // The text of the position, for a message.
    let mut mask = None;
    let indices = match obj.into() {
        Index::Slice(s) => {
            let (start, step, count) = s.indices(n)?;
            // The last position is a valid one, but the step beyond it may not be.
            let stop = start + count.saturating_sub(1) as isize * step + step.signum();
            arange_with(start, if count == 0 { start } else { stop }, step, &intp())?
        }
        Index::Int(i) => {
            let Some(i) = position(&i.into(), n) else { return Err(out_of_bounds(i, axis, n)) };
            return insert_at(&a, Some(i), values, axis, true, order);
        }
        Index::Array(obj) if obj.dtype().num().is_bool() => {
            if obj.ndim() != 1 {
                bail!(Value, "boolean array argument obj to insert must be one dimensional");
            }
            let indices = flatnonzero(&obj)?;
            mask = Some(obj);
            indices
        }
        Index::Array(obj) => obj.copy_order(Order::K)?,
        Index::NewAxis => return Err(not_ordered("NoneType")),
        Index::Ellipsis => return Err(not_ordered("ellipsis")),
        Index::Field(_) => return Err(not_ordered("str")),
        Index::Fields(names) => asarray(names.iter().map(String::as_str).collect::<Vec<&str>>())?,
    };
    if indices.ndim() > 1 {
        bail!(Value, "index array argument obj to insert must be one dimensional or scalar");
    }
    if indices.size() == 1 {
        let is_scalar = indices.ndim() == 0;
        return match single_position(&indices, n)? {
            Single::At(i) => insert_at(&a, Some(i), values, axis, is_scalar, order),
            Single::NoInteger => insert_at(&a, None, values, axis, is_scalar, order),
            // Formatted by Python, a number has all its digits.
            Single::Outside(Some(v)) if is_scalar => Err(out_of_bounds(repr_f64(v), axis, n)),
            Single::Outside(_) => {
                Err(out_of_bounds(array_str(mask.as_ref().unwrap_or(&indices))?, axis, n))
            }
        };
    }

    // The positions keep their dtype, whose limits show in errors.
    let negative = ufuncs::LESS.call([(&indices).into(), 0.into()])?;
    update(&indices, negative, n.into())?;
    let count = indices.size();
    update(&indices, stable_order(&indices)?, count_up(count)?.into())?;

    let total = n
        .checked_add(count)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| err!(Value, "Maximum allowed dimension exceeded"))?;
    let old = ones(total, DType::BOOL)?;
    old.set_index(&[Index::Array(indices.clone())], false)?;
    let new = with_length(&a, axis, total, order)?;
    new.set_index(&at_axis(axis, indices), values)?;
    new.set_index(&at_axis(axis, old), &a)?;
    Ok(new)
}

fn count_up(n: usize) -> Result<NdArray> {
    super::count_to(n as isize, &DType::I64)
}

/// `a[index] += add`
fn update(a: &NdArray, index: NdArray, add: Operand) -> Result<()> {
    let index = [Index::Array(index)];
    let part = a.index(&index)?;
    ufuncs::ADD.call_into([(&part).into(), add], &part)?;
    a.set_index(&index, part)
}

/// Positions that sort integers, with equal ones in their order. Other dtypes fail later,
/// so that the order does not matter.
fn stable_order(indices: &NdArray) -> Result<NdArray> {
    let mut order: Vec<i64> = (0..indices.size() as i64).collect();
    let num = indices.dtype().num();
    if num.is_unsigned() {
        let keys = indices.astype(DType::U64)?.to_vec::<u64>()?;
        order.sort_by_key(|&i| keys[i as usize]);
    } else if num.is_integer() {
        let keys = indices.astype(DType::I64)?.to_vec::<i64>()?;
        order.sort_by_key(|&i| keys[i as usize]);
    }
    Ok(NdArray::from_vec(order))
}

/// Insert everything there is along `axis` of the values before position `i`. Without one
/// this fails, but errors of the values come first.
fn insert_at(
    a: &NdArray,
    i: Option<usize>,
    values: impl IntoArray,
    axis: usize,
    is_scalar: bool,
    order: Order,
) -> Result<NdArray> {
    let opts = ArrayOpts {
        dtype: Some(a.dtype().clone()),
        copy: None,
        ndmin: a.ndim() as isize,
        ..Default::default()
    };
    let mut values = array_with(values, &opts)?;
    if is_scalar {
        // `a[:, 0, :] = v` broadcasts in another way than `a[:, [0], :] = v`. This makes
        // both of them behave like the second one.
        values = moveaxis(&values, 0, axis as isize)?;
    }
    let count = values.shape()[axis];
    let total = a.shape()[axis]
        .checked_add(count)
        .filter(|&n| n <= isize::MAX as usize)
        .ok_or_else(|| err!(Value, "Maximum allowed dimension exceeded"))?;
    let new = with_length(a, axis, total, order)?;
    let Some(i) = i else {
        bail!(Type, "slice indices must be integers or None or have an __index__ method")
    };
    let (start, stop) = (Some(i as isize), Some((i + count) as isize));
    copy_part(&new, slice(None, start), a, slice(None, start), axis)?;
    new.index(&at_axis(axis, slice(start, stop)))?.assign(&values)?;
    copy_part(&new, slice(stop, None), a, slice(start, None), axis)?;
    Ok(new)
}

fn not_ordered(name: &str) -> Error {
    err!(Type, "'<' not supported between instances of '{name}' and 'int'")
}

/// What a single element says about the position to insert at.
enum Single {
    At(usize),
    /// A number in the right range, but not an integer.
    NoInteger,
    /// Not in the right range. The value is known if it is a `float`.
    Outside(Option<f64>),
}

/// Look at the only element of an array the way Python does after `a.item()`: some times are
/// integers then.
fn single_position(indices: &NdArray, n: usize) -> Result<Single> {
    if indices.dtype().num().is_integer() {
        return Ok(position(&integer(indices)?, n).map_or(Single::Outside(None), Single::At));
    }
    let ticks = |v: i64| Ok(position(&v.into(), n).map_or(Single::Outside(None), Single::At));
    let value = match indices.ravel()?.view_element(0).to_scalar()? {
        Scalar::F16(v) => v.to_f64(),
        Scalar::F32(v) => v as f64,
        Scalar::F64(v) | Scalar::LongDouble(v) => v,
        Scalar::C64(_) | Scalar::C128(_) | Scalar::CLongDouble(_) => {
            return Err(not_ordered("complex"));
        }
        Scalar::Str(_) | Scalar::VString(Some(_)) => return Err(not_ordered("str")),
        Scalar::Bytes(_) => return Err(not_ordered("bytes")),
        Scalar::DateTime(v, meta) => {
            return match datetime_item(v, meta)? {
                DateTimeItem::Int(v) => ticks(v),
                DateTimeItem::None => Err(not_ordered("NoneType")),
                DateTimeItem::Date(_) => Err(not_ordered("datetime.date")),
                DateTimeItem::DateTime(_) => Err(not_ordered("datetime.datetime")),
            };
        }
        Scalar::TimeDelta(v, meta) => {
            return match timedelta_item(v, meta)? {
                TimeDeltaItem::Int(v) => ticks(v),
                TimeDeltaItem::None => Err(not_ordered("NoneType")),
                TimeDeltaItem::Delta(_) => Err(not_ordered("datetime.timedelta")),
            };
        }
        Scalar::Void(v) if v.dtype().fields().is_some() => return Err(not_ordered("tuple")),
        Scalar::Void(_) => return Err(not_ordered("bytes")),
        Scalar::Object(v) => return object_position(indices, &v, n),
        _ => bail!(Type, "slice indices must be integers or None or have an __index__ method"),
    };
    let outside = value < -(n as f64) || value > n as f64;
    Ok(if outside { Single::Outside(Some(value)) } else { Single::NoInteger })
}

/// [`single_position`] for an object, which is the only element of `indices`.
fn object_position(indices: &NdArray, v: &ObjectRef, n: usize) -> Result<Single> {
    let rt = runtime();
    let n = n as i64;
    for (op, end) in [(CmpOp::Lt, -n), (CmpOp::Gt, n)] {
        if rt.is_true(&rt.compare(op, v, &rt.from_scalar(&Scalar::I64(end))?)?)? {
            return Ok(Single::Outside(None));
        }
    }
    let is_index = matches!(rt.type_name(v).as_str(), "int" | "bool")
        || rt.get_attr(v, "__index__")?.is_some();
    if !is_index {
        return Ok(Single::NoInteger);
    }
    let i = indices.astype(DType::I64)?.item::<i64>()?;
    Ok(position(&i.into(), n as usize).map_or(Single::Outside(None), Single::At))
}

/// Which ends [`trim_zeros_with`] cuts off.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum TrimZeros {
    /// `'f'`
    Front,
    /// `'b'`
    Back,
    /// `'fb'`
    #[default]
    Both,
}

impl FromStr for TrimZeros {
    type Err = Error;
    fn from_str(s: &str) -> Result<TrimZeros> {
        // Only these letters become an `f` or a `b`.
        Ok(match s.to_ascii_lowercase().as_str() {
            "fb" | "bf" => TrimZeros::Both,
            "f" => TrimZeros::Front,
            "b" => TrimZeros::Back,
            _ => {
                let lower = s.to_lowercase().chars().map(u32::from).collect::<Vec<u32>>();
                bail!(Value, "unexpected character(s) in `trim`: {}", repr_str(&lower))
            }
        })
    }
}

/// Options of [`trim_zeros_with`].
#[derive(Clone, Debug, Default)]
pub struct TrimZerosOpts {
    pub trim: TrimZeros,
    /// The axes to trim; all by default.
    pub axis: Axis,
    #[doc(hidden)]
    pub __more: (),
}

/// The smallest part of an array that has all elements other than zero, as a view.
pub fn trim_zeros(filt: &NdArray) -> Result<NdArray> {
    trim_zeros_with(filt, &TrimZerosOpts::default())
}

/// `np.trim_zeros(filt, trim, axis)`
pub fn trim_zeros_with(filt: &NdArray, opts: &TrimZerosOpts) -> Result<NdArray> {
    let ndim = filt.ndim();
    let axes = match &opts.axis {
        Axis::Many(v) => crate::args::normalize_axis_tuple(v, ndim, Some("axis"), false)?,
        Axis::One(v) => crate::args::normalize_axis_tuple(&[*v], ndim, Some("axis"), false)?,
        Axis::None => (0..ndim).collect(),
    };
    if axes.is_empty() {
        return Ok(filt.clone());
    }
    let found = if filt.dtype().num() == TypeNum::Object {
        // `None` counts as different from zero here.
        argwhere(&ufuncs::NOT_EQUAL.call([filt.into(), 0.into()])?)?
    } else {
        argwhere(filt)?
    };
    let found = found.to_vec::<i64>()?;
    let mut index = Vec::with_capacity(ndim);
    for axis in 0..ndim {
        let positions = || found.iter().skip(axis).step_by(ndim).map(|&i| i as isize);
        index.push(Index::from(if !axes.contains(&axis) {
            slice(None, None)
        } else if found.is_empty() {
            slice(Some(0), Some(0))
        } else {
            let first = positions().min().filter(|_| opts.trim != TrimZeros::Back);
            let last = positions().max().filter(|_| opts.trim != TrimZeros::Front);
            slice(first, last.map(|i| i + 1))
        }));
    }
    filt.index(&index)
}
