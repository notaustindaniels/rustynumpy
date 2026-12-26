//! Splitting arrays.

use super::moved;
use crate::args::{IntoAxes, IntoView, Sequence, along};
use crate::error::Result;
use crate::{ArrayView, Arrays, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;

/// `np.split(ary, indices_or_sections, axis)`: splits an array along an axis into this number of equal
/// parts, or before each of these indices. The default is the first axis.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::arange(6)?;
/// let [left, right] = np::split(&a, 2, ())?.unpack()?;
/// assert_eq!((left.sum(())?.item()?, right.sum(())?.item()?), (3, 12));
/// let [start, middle, end] = np::split(&a, [1, 4], 0)?.unpack()?;
/// assert_eq!(middle, [1, 2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// The parts share the memory of the array. To change them, use
/// [`split_at`](crate::ArrayViewMut::split_at).
///
/// # Errors
/// If the parts would not be equal, or there is no such axis.
#[track_caller]
pub fn split<'a>(
    ary: impl IntoView<'a>,
    indices_or_sections: impl Sequence,
    axis: impl IntoAxes,
) -> Result<Arrays<ArrayView<'a>>> {
    let axis = axis.into_axes().one(Some(0))?.unwrap_or(0);
    equal_parts(&ary.into_view(), &indices_or_sections, axis)
}

#[track_caller]
fn equal_parts<'a>(
    ary: &ArrayView<'a>,
    indices_or_sections: &impl Sequence,
    axis: isize,
) -> Result<Arrays<ArrayView<'a>>> {
    let sections = indices_or_sections.sequence()?;
    if sections.ndim() == 0 {
        let count: isize = sections.item()?;
        let len = ary.shape()[normalize_axis(axis, ary.ndim())?] as isize;
        if count == 0 {
            let kind = engine::ErrorKind::ZeroDivision;
            return Err(Error::new(kind, "integer modulo by zero"))?;
        }
        if len % count != 0 {
            return Err(Error::value(
                "array split does not result in an equal division",
            ))?;
        }
    }
    Ok(parts(ary, &sections, axis)?)
}

/// `np.array_split(ary, indices_or_sections, axis)`: the same as [`np::split`](split), but the parts do
/// not have to be equal. If the array cannot be divided by their number, the first ones are longer.
///
/// ```
/// # use rustynumpy as np;
/// let batches = np::array_split(np::arange(8)?, 3, ())?;
/// assert_eq!(batches[0], [0, 1, 2]);
/// assert_eq!(batches[1], [3, 4, 5]);
/// assert_eq!(batches[2], [6, 7]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the number is not positive, or there is no such axis.
#[track_caller]
pub fn array_split<'a>(
    ary: impl IntoView<'a>,
    indices_or_sections: impl Sequence,
    axis: impl IntoAxes,
) -> Result<Arrays<ArrayView<'a>>> {
    let axis = axis.into_axes().one(Some(0))?.unwrap_or(0);
    let sections = indices_or_sections.sequence()?;
    Ok(parts(&ary.into_view(), &sections, axis)?)
}

fn parts<'a>(
    ary: &ArrayView<'a>,
    sections: &ArrayView<'_>,
    axis: isize,
) -> engine::Result<Arrays<ArrayView<'a>>> {
    let axis = normalize_axis(axis, ary.ndim())?;
    let len = ary.shape()[axis] as isize;
    let mut bounds = vec![0];
    if sections.ndim() == 0 {
        let count: isize = sections.only_item()?;
        if count <= 0 {
            return Err(Error::value("number sections must be larger than 0."));
        }
        let (size, extras) = (len / count, len % count);
        bounds.extend((1..=count).map(|i| i * size + i.min(extras)));
    } else {
        if sections.ndim() > 1 || !sections.dtype().kind().is_integer() {
            return Err(Error::type_(
                "slice indices must be integers or None or have an __index__ method",
            ));
        }
        bounds.extend(sections.iter::<isize>()?);
        bounds.push(len);
    }
    let parts = bounds
        .windows(2)
        .map(|bounds| calls::get(ary, &along(axis, bounds[0]..bounds[1])));
    Ok(Arrays(parts.collect::<engine::Result<_>>()?))
}

/// `np.hsplit(ary, indices_or_sections)`: splits an array horizontally, which means along the second
/// axis, or the only one. See [`np::split`](split).
///
/// ```
/// # use rustynumpy as np;
/// let table = np::array([[1, 10, 11], [2, 20, 21]]);
/// let [index, data] = np::hsplit(&table, [1])?.unpack()?;
/// assert_eq!(index, [[1], [2]]);
/// assert_eq!(data, [[10, 11], [20, 21]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions, or the parts would not be equal.
#[track_caller]
pub fn hsplit<'a>(
    ary: impl IntoView<'a>,
    indices_or_sections: impl Sequence,
) -> Result<Arrays<ArrayView<'a>>> {
    let ary = ary.into_view();
    match ary.ndim() {
        0 => Err(Error::value(
            "hsplit only works on arrays of 1 or more dimensions",
        ))?,
        1 => equal_parts(&ary, &indices_or_sections, 0),
        _ => equal_parts(&ary, &indices_or_sections, 1),
    }
}

/// `np.vsplit(ary, indices_or_sections)`: splits an array vertically, which means along the first
/// axis. See [`np::split`](split).
///
/// # Errors
/// If the array has fewer than two dimensions, or the parts would not be equal.
#[track_caller]
pub fn vsplit<'a>(
    ary: impl IntoView<'a>,
    indices_or_sections: impl Sequence,
) -> Result<Arrays<ArrayView<'a>>> {
    let ary = ary.into_view();
    if ary.ndim() < 2 {
        return Err(Error::value(
            "vsplit only works on arrays of 2 or more dimensions",
        ))?;
    }
    equal_parts(&ary, &indices_or_sections, 0)
}

/// `np.dsplit(ary, indices_or_sections)`: splits an array along the third axis. See
/// [`np::split`](split).
///
/// # Errors
/// If the array has fewer than three dimensions, or the parts would not be equal.
#[track_caller]
pub fn dsplit<'a>(
    ary: impl IntoView<'a>,
    indices_or_sections: impl Sequence,
) -> Result<Arrays<ArrayView<'a>>> {
    let ary = ary.into_view();
    if ary.ndim() < 3 {
        return Err(Error::value(
            "dsplit only works on arrays of 3 or more dimensions",
        ))?;
    }
    equal_parts(&ary, &indices_or_sections, 2)
}

/// `np.unstack(x, axis)`: the parts of an array along an axis, without that axis. The default is the
/// first one. This is the opposite of [`np::stack`](crate::stack).
///
/// ```
/// # use rustynumpy as np;
/// let points = np::array([[1, 2], [3, 4], [5, 6]]);
/// let [x, y] = np::unstack(&points, 1)?.unpack()?;
/// assert_eq!(x, [1, 3, 5]);
/// assert_eq!(y, [2, 4, 6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions, or there is no such axis.
#[track_caller]
pub fn unstack<'a>(x: impl IntoView<'a>, axis: impl IntoAxes) -> Result<Arrays<ArrayView<'a>>> {
    let x = x.into_view();
    if x.ndim() == 0 {
        return Err(Error::value("Input array must be at least 1-d."))?;
    }
    let axis = axis.into_axes().one(Some(0))?.unwrap_or(0);
    let parts = moved(&x, &[axis], &[0])?.rows()?;
    Ok(Arrays(parts.collect()))
}
