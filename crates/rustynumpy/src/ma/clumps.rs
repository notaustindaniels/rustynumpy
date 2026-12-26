//! Runs of elements that are masked, or not, and matrices without their masked rows.

use super::{MaskedArray, MaskedLike, masked, masks};
use crate::args::{Axes, Integer, IntoAxes, along, distinct_axes};
use crate::error::Result;
use crate::{Array, Arrays, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::dims::normalize_axis;
use std::ops::Range;

// ---- Inside of the module

/// The mask in one dimension.
fn flat(mask: &Array) -> engine::Result<Vec<bool>> {
    Ok(masks::of_records(mask)?.to_vec()?)
}

/// The runs of elements with a flag, in order.
fn runs(flags: &[bool], wanted: bool) -> Vec<Range<usize>> {
    let mut start = 0;
    let mut runs = Vec::new();
    for run in flags.chunk_by(|a, b| a == b) {
        let stop = start + run.len();
        if run[0] == wanted {
            runs.push(start..stop);
        }
        start = stop;
    }
    runs
}

/// The runs of elements that are not masked. Without a mask, there is one, which may be empty.
fn unmasked_runs(a: &MaskedArray) -> engine::Result<Vec<Range<usize>>> {
    Ok(match a.known_mask() {
        None => std::iter::once(0..a.size()).collect(),
        Some(mask) => runs(&flat(mask)?, false),
    })
}

fn matrix_only(a: &MaskedArray, name: &str) -> engine::Result<()> {
    match a.ndim() {
        2 => Ok(()),
        _ => Err(Error::not_implemented(format!(
            "{name} works for 2D arrays only."
        ))),
    }
}

/// Whether anything is masked in each part along an axis.
fn any_along(mask: &Array, axis: usize) -> engine::Result<Array> {
    let mask = masks::of_any_field(mask)?;
    let others: Vec<isize> = (0..mask.ndim() as isize)
        .filter(|&other| other != axis as isize)
        .collect();
    Ok(crate::any(mask, &others[..])?)
}

// ---- The functions of NumPy

/// `np.ma.clump_masked(a)`: the runs of masked elements of an array with one dimension.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_less([5, 1, 2, 6, 7, 0], 3)?;
/// assert_eq!(np::ma::clump_masked(&m)?, [1..3, 5..6]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn clump_masked(a: impl MaskedLike) -> Result<Vec<Range<usize>>> {
    match a.argument().mask() {
        None => Ok(Vec::new()),
        Some(mask) => Ok(runs(&flat(mask)?, true)),
    }
}

/// `np.ma.clump_unmasked(a)`: the runs of elements of an array with one dimension that are not
/// masked.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_less([5, 1, 2, 6, 7, 0], 3)?;
/// for run in np::ma::clump_unmasked(&m)? {
///     println!("{}", m.data().get(run)?); // [5], and [6 7]
/// }
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[doc(alias = "flatnotmasked_contiguous")]
#[track_caller]
pub fn clump_unmasked(a: impl MaskedLike) -> Result<Vec<Range<usize>>> {
    Ok(unmasked_runs(&a.argument().into_masked_array())?)
}

pub use self::clump_unmasked as flatnotmasked_contiguous;

/// `np.ma.notmasked_contiguous(a, axis)`: the runs of elements that are not masked, for each row or
/// column of a matrix. The axis is the one along which they go: 0 for the columns.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0, 1], [1, 1, 0]], 0)?;
/// assert_eq!(np::ma::notmasked_contiguous(&m, 1)?, [vec![0..1, 2..3], vec![0..2]]);
/// assert_eq!(np::ma::notmasked_contiguous(&m, 0)?, [vec![0..2], vec![1..2], vec![0..1]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// In Python the axis may be `None`, which is [`flatnotmasked_contiguous`] here. An array with one
/// dimension is like a matrix with a single row.
///
/// # Errors
/// If there are more than two dimensions, or there is no such axis.
#[track_caller]
pub fn notmasked_contiguous(
    a: impl MaskedLike,
    axis: impl Integer,
) -> Result<Vec<Vec<Range<usize>>>> {
    let a = a.argument().into_masked_array();
    if a.ndim() > 2 {
        return Err(Error::not_implemented(
            "Currently limited to at most 2D array.",
        ))?;
    }
    let axis = normalize_axis(axis.to_isize(), a.ndim())?;
    if a.ndim() == 1 {
        return Ok(vec![unmasked_runs(&a)?]);
    }
    let mut result = Vec::new();
    for i in 0..a.shape()[1 - axis] {
        result.push(unmasked_runs(&a.get(along(1 - axis, i))?)?);
    }
    Ok(result)
}

/// `np.ma.flatnotmasked_edges(a)`: the indices of the first and the last element that are not masked
/// in the flattened array, or `None` if all of them are.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_less([1, 5, 2, 6, 0], 3)?;
/// assert_eq!(np::ma::flatnotmasked_edges(&m)?.unwrap(), [1, 3]);
/// assert!(np::ma::flatnotmasked_edges(np::ma::masked_all(3, ())?)?.is_none());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn flatnotmasked_edges(a: impl MaskedLike) -> Result<Option<Array>> {
    let a = a.argument().into_masked_array();
    let last = a.size() as isize - 1;
    let runs = unmasked_runs(&a)?;
    if !super::is_masked(&a)? {
        return Ok(Some(crate::array([0, last])));
    }
    let (Some(first), Some(last)) = (runs.first(), runs.last()) else {
        return Ok(None);
    };
    Ok(Some(crate::array([first.start, last.end - 1])))
}

/// `np.ma.notmasked_edges(a, axis)`: the indices of the first and of the last elements along an axis
/// that are not masked. Each of the two results has an array of indices for each dimension.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[0, 1, 1], [1, 1, 0], [0, 0, 0]], 0)?;
/// let (first, last) = np::ma::notmasked_edges(&m, 1)?;
/// let [rows, columns] = first.unpack()?;
/// assert_eq!((rows, columns), (np::array([0, 1]), np::array([1, 0])));
/// assert_eq!(last[1], [2, 1]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Rows without any such element are left out. In Python the axis may be `None`, which is
/// [`flatnotmasked_edges`] here.
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn notmasked_edges(a: impl MaskedLike, axis: impl Integer) -> Result<(Arrays, Arrays)> {
    let a = a.argument();
    let (mask, axis) = (masks::of_records(&a.full_mask()?)?, axis.to_isize());
    let (mut first, mut last) = (Vec::new(), Vec::new());
    for indices in crate::indices(mask.shape(), ())?.rows()? {
        let indices = MaskedArray::from_parts(indices.into_owned(), Some(mask.clone()));
        first.push(indices.min(axis)?.compressed()?);
        last.push(indices.max(axis)?.compressed()?);
    }
    Ok((first.into(), last.into()))
}

/// `np.ma.compress_nd(x, axis)`: an ordinary array without the parts along some axes that have a
/// masked element, by default along all of them.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0, 3], [4, 5, 6], [7, 8, 9]], 0)?;
/// assert_eq!(np::ma::compress_nd(&m, ())?, [[4, 6], [7, 9]]);
/// assert_eq!(np::ma::compress_nd(&m, 0)?, [[4, 5, 6], [7, 8, 9]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is no such axis.
#[track_caller]
pub fn compress_nd(x: impl MaskedLike, axis: impl IntoAxes) -> Result<Array> {
    Ok(without_masked(
        &x.argument().into_masked_array(),
        &axis.into_axes(),
    )?)
}

fn without_masked(x: &MaskedArray, axes: &Axes) -> engine::Result<Array> {
    let axes = match axes.list() {
        Some(axes) => distinct_axes(axes, x.ndim(), None)?,
        None => (0..x.ndim()).collect(),
    };
    let mask = match x.known_mask() {
        Some(mask) if masks::any(mask)? => mask,
        _ => return Ok(x.data().clone()),
    };
    if masks::all(mask)? {
        return Ok(crate::zeros(0, ())?);
    }
    let mut data = x.data().clone();
    for axis in axes {
        let is_free = crate::logical_not(any_along(mask, axis)?)?;
        data = calls::compress(&data, &is_free, Some(axis as isize))?;
    }
    Ok(data)
}

/// `np.ma.compress_rowcols(x, axis)`: a matrix without the rows and columns that have a masked
/// element. With axis 0 only the rows are left out, and with 1 only the columns.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0, 3], [4, 5, 6]], 0)?;
/// assert_eq!(np::ma::compress_rowcols(&m, ())?, [[4, 6]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have two dimensions, or there is no such axis.
#[track_caller]
pub fn compress_rowcols(x: impl MaskedLike, axis: impl IntoAxes) -> Result<Array> {
    let x = x.argument().into_masked_array();
    matrix_only(&x, "compress_rowcols")?;
    Ok(without_masked(&x, &axis.into_axes())?)
}

/// `np.ma.compress_rows(a)`: a matrix without the rows that have a masked element.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_invalid([[1.0, np::nan], [3.0, 4.0]])?;
/// assert_eq!(np::ma::compress_rows(&m)?, [[3.0, 4.0]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn compress_rows(a: impl MaskedLike) -> Result<Array> {
    let a = a.argument().into_masked_array();
    matrix_only(&a, "compress_rows")?;
    Ok(without_masked(&a, &0.into_axes())?)
}

/// `np.ma.compress_cols(a)`: a matrix without the columns that have a masked element.
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn compress_cols(a: impl MaskedLike) -> Result<Array> {
    let a = a.argument().into_masked_array();
    matrix_only(&a, "compress_cols")?;
    Ok(without_masked(&a, &1.into_axes())?)
}

/// `np.ma.mask_rowcols(a, axis)`: masks the rows and columns of a matrix that have a masked element.
/// With axis 0 these are only the rows, and with 1 only the columns.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0], [3, 4]], 0)?;
/// assert_eq!(np::ma::mask_rowcols(&m, ())?, [[None, None], [Some(3), None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have two dimensions, or there is no such axis.
#[track_caller]
pub fn mask_rowcols(a: impl MaskedLike, axis: impl IntoAxes) -> Result<MaskedArray> {
    let mut a = a.argument().into_masked_array();
    matrix_only(&a, "mask_rowcols")?;
    let axis = match axis.into_axes().one(None)? {
        Some(axis) => Some(normalize_axis(axis, 2)?),
        None => None,
    };
    let mask = match a.known_mask() {
        Some(mask) if masks::any(mask)? => mask.clone(),
        _ => return Ok(a),
    };
    for line in [0, 1] {
        if axis.is_none_or(|axis| axis == line) {
            a.set(along(line, any_along(&mask, line)?), masked)?;
        }
    }
    Ok(a)
}

/// `np.ma.mask_rows(a)`: masks the rows of a matrix that have a masked element.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([[1, 0], [3, 4]], 0)?;
/// assert_eq!(np::ma::mask_rows(&m)?, [[None, None], [Some(3), Some(4)]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn mask_rows(a: impl MaskedLike) -> Result<MaskedArray> {
    mask_rowcols(a, 0)
}

/// `np.ma.mask_cols(a)`: masks the columns of a matrix that have a masked element.
///
/// # Errors
/// If the array does not have two dimensions.
#[track_caller]
pub fn mask_cols(a: impl MaskedLike) -> Result<MaskedArray> {
    mask_rowcols(a, 1)
}
