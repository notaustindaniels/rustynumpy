//! `as_strided`, `sliding_window_view` (`lib/_stride_tricks_impl.py`).

use smallvec::SmallVec;

use super::overlap::layout_byte_bounds;
use super::{ArrayFlags, NdArray};
use crate::args::{
    Axis, Dims, IntoNewShape, IntoShape, MAXDIMS, Strides, c_strides, checked_nbytes,
    normalize_axis_tuple,
};
use crate::bail;
use crate::error::Result;

/// Options of [`as_strided_with`].
#[derive(Clone, Debug)]
pub struct AsStridedOpts {
    /// Shape of the result; that of the array by default.
    pub shape: Option<Dims>,
    /// Strides of the result in bytes; those of the array by default.
    pub strides: Option<Strides>,
    /// `false` makes the result read-only.
    pub writeable: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AsStridedOpts {
    fn default() -> Self {
        AsStridedOpts { shape: None, strides: None, writeable: true, __more: () }
    }
}

/// View of the memory of `a` with any shape and strides
/// (`np.lib.stride_tricks.as_strided`).
///
/// Elements may lie outside of `a` but not outside of the memory that `a` is a view
/// of; NumPy checks that only with `check_bounds=True`. Elements may overlap, so be
/// careful with writing.
pub fn as_strided(a: &NdArray, shape: impl IntoShape, strides: &[isize]) -> Result<NdArray> {
    as_strided_impl(a, Some(shape.into_shape()), Some(Strides::from_slice(strides)), true)
}

/// [`as_strided`] with all options.
pub fn as_strided_with(a: &NdArray, opts: &AsStridedOpts) -> Result<NdArray> {
    as_strided_impl(a, opts.shape.clone(), opts.strides.clone(), opts.writeable)
}

fn as_strided_impl(
    a: &NdArray,
    shape: Option<Dims>,
    strides: Option<Strides>,
    writeable: bool,
) -> Result<NdArray> {
    let shape = shape.unwrap_or_else(|| SmallVec::from_slice(a.shape()));
    if shape.len() > MAXDIMS {
        bail!(Value, "number of dimensions must be within [0, {MAXDIMS}], got {}", shape.len());
    }
    checked_nbytes(&shape, a.itemsize())?;
    let strides = match strides {
        Some(st) => st,
        // The array interface leaves out the strides of contiguous arrays.
        None if a.is_c_contiguous() => c_strides(&shape, a.itemsize()),
        None => SmallVec::from_slice(a.strides()),
    };
    if strides.len() != shape.len() {
        bail!(Value, "mismatch in length of strides and shape");
    }
    if !shape.contains(&0) {
        check_bounds(a, &shape, &strides)?;
    }
    let mut v = a.view_layout(0, shape, strides)?;
    // Results of `broadcast_arrays` pass on their memory as read-only.
    if !writeable || a.flags().contains(ArrayFlags::WARN_ON_WRITE) {
        v.set_writeable(false)?;
    }
    Ok(v)
}

/// Would a view of `a` with this layout leave the memory? NumPy asks that of its
/// `check_bounds=True`, where the memory is that of the array at the end of the chain
/// of bases.
fn check_bounds(a: &NdArray, shape: &[usize], strides: &[isize]) -> Result<()> {
    let (view_low, view_high) =
        layout_byte_bounds(a.data_ptr() as usize, a.itemsize(), shape, strides);
    let base_low = a.storage().as_ptr() as usize;
    let base_high = base_low + a.storage().nbytes();
    if view_low < base_low {
        bail!(
            Value,
            "Given shape and strides would access memory out of bounds. View starts {} bytes \
             before lowest address",
            base_low - view_low
        );
    }
    if view_high > base_high {
        bail!(
            Value,
            "Given shape and strides would access memory out of bounds. View ends {} bytes after \
             highest address",
            view_high - base_high
        );
    }
    Ok(())
}

/// Options of [`sliding_window_view_with`].
#[derive(Clone, Debug, Default)]
pub struct SlidingWindowOpts {
    /// The axes along which the window slides, one for each entry of its shape. All
    /// axes by default.
    pub axis: Axis,
    /// Make the result as writeable as the array.
    pub writeable: bool,
    #[doc(hidden)]
    pub __more: (),
}

/// Read-only view of all windows of the given shape
/// (`np.lib.stride_tricks.sliding_window_view`). The axes of the window come last;
/// `axis` names the axes it slides along, all of them for `None`.
pub fn sliding_window_view(
    a: &NdArray,
    window_shape: impl IntoNewShape,
    axis: impl Into<Axis>,
) -> Result<NdArray> {
    sliding_impl(a, &window_shape.into_new_shape(), &axis.into(), false)
}

/// [`sliding_window_view`] with all options.
pub fn sliding_window_view_with(
    a: &NdArray,
    window_shape: impl IntoNewShape,
    opts: &SlidingWindowOpts,
) -> Result<NdArray> {
    sliding_impl(a, &window_shape.into_new_shape(), &opts.axis, opts.writeable)
}

fn sliding_impl(a: &NdArray, window: &[isize], axis: &Axis, writeable: bool) -> Result<NdArray> {
    if window.iter().any(|&n| n < 0) {
        bail!(Value, "`window_shape` cannot contain negative values");
    }
    let axes = match axis {
        Axis::None => {
            if window.len() != a.ndim() {
                bail!(
                    Value,
                    "Since axis is `None`, must provide window_shape for all dimensions of `x`; \
                     got {} window_shape elements and `x.ndim` is {}.",
                    window.len(),
                    a.ndim()
                );
            }
            (0..a.ndim()).collect()
        }
        Axis::One(i) => normalize_axis_tuple(&[*i], a.ndim(), None, true)?,
        Axis::Many(v) => normalize_axis_tuple(v, a.ndim(), None, true)?,
    };
    if window.len() != axes.len() {
        bail!(
            Value,
            "Must provide matching length window_shape and axis; got {} window_shape elements \
             and {} axes elements.",
            window.len(),
            axes.len()
        );
    }
    let mut shape = Dims::from_slice(a.shape());
    let mut strides = Strides::from_slice(a.strides());
    for (&ax, &n) in axes.iter().zip(window) {
        let n = n as usize;
        if shape[ax] < n {
            bail!(Value, "window shape cannot be larger than input array shape");
        }
        // An axis may occur several times. An empty window fits once more than there
        // are elements.
        shape[ax] = shape[ax] + 1 - n;
        strides.push(a.strides()[ax]);
    }
    shape.extend(window.iter().map(|&n| n as usize));
    as_strided_impl(a, Some(shape), Some(strides), writeable)
}
