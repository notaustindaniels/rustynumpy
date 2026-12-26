//! Rows and columns with masked elements (`compress_nd`, `mask_rowcols` and their neighbours in
//! `ma/extras.py`).

use rustynumpy_core::args::normalize_axis_tuple;
use rustynumpy_core::create;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, DType, Index, NdArray, Result, Slice, bail};
use rustynumpy_lib::setops::unique;

use crate::array::{array, asarray};
use crate::functions::args::{any, not};
use crate::masks::Mask;
use crate::{MASKED, MaArg, MaskedArray};

/// The data without the parts that contain masked elements: along each of the axes, only
/// positions at which nothing is masked remain. `None` stands for all axes.
///
/// If everything is masked, the result is an empty array of `float64` with one dimension.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::compress_nd};
/// let mask = [[true, false], [false, false], [false, false]];
/// let x = MaskedArray::with_mask([[1, 2], [3, 4], [5, 6]], mask)?;
/// assert_eq!(compress_nd(&x, None)?.to_vec::<i64>()?, [4, 6]);
/// assert_eq!(compress_nd(&x, 0)?.to_vec::<i64>()?, [3, 4, 5, 6]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn compress_nd(x: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NdArray> {
    let x = asarray(x)?;
    let axes = match axis.into() {
        Axis::None => (0..x.ndim()).collect(),
        Axis::One(axis) => normalize_axis_tuple(&[axis], x.ndim(), None, false)?,
        Axis::Many(axes) => normalize_axis_tuple(&axes, x.ndim(), None, false)?,
    };
    let Mask::Array(mask) = x.mask() else { return Ok(x.data().clone()) };
    if !any(mask)? {
        return Ok(x.data().clone());
    }
    if mask.all(None)?.item()? {
        return create::empty(0, DType::F64);
    }
    let mut data = x.data().clone();
    for axis in axes {
        let others: Vec<isize> =
            (0..x.ndim()).filter(|&i| i != axis).map(|i| i as isize).collect();
        let mut index = vec![Index::from(Slice::default()); axis];
        index.push(Index::Array(not(&mask.any(others)?)?));
        data = data.index(&index)?;
    }
    Ok(data)
}

/// The rows and columns of a matrix without masked elements: [`compress_nd`] for two dimensions.
/// Axis 0 stands for the rows only, axis 1 for the columns.
pub fn compress_rowcols(x: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NdArray> {
    let x = x.into();
    // A list is converted twice, with all warnings.
    require_matrix(&asarray(&x)?, "compress_rowcols")?;
    compress_nd(x, axis)
}

/// The rows of a matrix without masked elements.
pub fn compress_rows(a: impl Into<MaArg>) -> Result<NdArray> {
    let a = asarray(a)?;
    require_matrix(&a, "compress_rows")?;
    compress_nd(a, 0)
}

/// The columns of a matrix without masked elements.
pub fn compress_cols(a: impl Into<MaArg>) -> Result<NdArray> {
    let a = asarray(a)?;
    require_matrix(&a, "compress_cols")?;
    compress_nd(a, 1)
}

fn require_matrix(a: &MaskedArray, name: &str) -> Result<()> {
    if a.ndim() != 2 {
        bail!(NotImplemented, "{name} works for 2D arrays only.");
    }
    Ok(())
}

/// Mask all rows (axis 0), all columns (axis 1 or -1), or both (`None`) that contain a masked
/// element. The result shares its data with `a`, but not its mask. Other axes do nothing.
///
/// ```
/// use rustynumpy_ma::{MaskedArray, extras::mask_rowcols};
/// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[true, false], [false, false]])?;
/// assert_eq!(mask_rowcols(&x, None)?.compressed()?.to_vec::<i64>()?, [4]);
/// assert_eq!(mask_rowcols(&x, 0)?.compressed()?.to_vec::<i64>()?, [3, 4]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn mask_rowcols(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedArray> {
    let (rows, columns) = match axis.into() {
        Axis::None => (true, true),
        Axis::One(axis) => (axis == 0, axis == 1 || axis == -1),
        Axis::Many(axes) => (axes.is_empty(), false),
    };
    let mut a = array(a)?;
    require_matrix(&a, "mask_rowcols")?;
    let Mask::Array(mask) = a.mask().clone() else { return Ok(a) };
    if !any(&mask)? {
        return Ok(a);
    }
    let masked = mask.nonzero()?;
    a.set_raw_mask(mask.copy()?);
    if rows {
        a.set_index(&[Index::Array(unique(&masked[0])?)], MASKED)?;
    }
    if columns {
        a.set_index(&[Slice::default().into(), Index::Array(unique(&masked[1])?)], MASKED)?;
    }
    Ok(a)
}

/// Keyword arguments of [`mask_rows_with`] and [`mask_cols_with`].
#[derive(Clone, Debug, Default)]
pub struct MaskRowsOpts {
    /// Has no effect except for a `DeprecationWarning`.
    pub axis: Option<Axis>,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskRowsOpts {
    fn warn(&self) -> Result<()> {
        if self.axis.is_none() {
            return Ok(());
        }
        warnings::warn(
            Category::Deprecation,
            "The axis argument has always been ignored, in future passing it will raise TypeError",
        )
    }
}

/// Mask all rows of a matrix that contain a masked element: see [`mask_rowcols`].
pub fn mask_rows(a: impl Into<MaArg>) -> Result<MaskedArray> {
    mask_rowcols(a, 0)
}
/// `np.ma.mask_rows(a, axis)`
pub fn mask_rows_with(a: impl Into<MaArg>, opts: &MaskRowsOpts) -> Result<MaskedArray> {
    opts.warn()?;
    mask_rows(a)
}

/// Mask all columns of a matrix that contain a masked element: see [`mask_rowcols`].
pub fn mask_cols(a: impl Into<MaArg>) -> Result<MaskedArray> {
    mask_rowcols(a, 1)
}
/// `np.ma.mask_cols(a, axis)`
pub fn mask_cols_with(a: impl Into<MaArg>, opts: &MaskRowsOpts) -> Result<MaskedArray> {
    opts.warn()?;
    mask_cols(a)
}
