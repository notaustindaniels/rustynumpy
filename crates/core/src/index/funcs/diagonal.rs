//! `np.diagonal` (`PyArray_Diagonal` in `multiarray/item_selection.c`).

use crate::args::{Dims, Strides, normalize_axis_index};
use crate::array::NdArray;
use crate::bail;
use crate::error::Result;

/// Optional arguments of [`diagonal_with`].
#[derive(Clone, Debug)]
pub struct DiagonalOpts {
    /// Distance from the main diagonal; positive ones are above it.
    pub offset: isize,
    /// Axes of the two-dimensional parts whose diagonals are taken.
    pub axis1: isize,
    pub axis2: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for DiagonalOpts {
    fn default() -> Self {
        DiagonalOpts { offset: 0, axis1: 0, axis2: 1, __more: () }
    }
}

/// The diagonal of the first two axes as a read-only view. It becomes the last axis.
pub fn diagonal(a: &NdArray) -> Result<NdArray> {
    a.diagonal()
}

/// `np.diagonal(a, offset, axis1, axis2)`
pub fn diagonal_with(a: &NdArray, opts: &DiagonalOpts) -> Result<NdArray> {
    a.diagonal_with(opts)
}

impl NdArray {
    /// `a.diagonal()`: see [`diagonal`].
    pub fn diagonal(&self) -> Result<NdArray> {
        self.diagonal_with(&DiagonalOpts::default())
    }

    /// `a.diagonal(offset, axis1, axis2)`: a read-only view. Fails with fewer than two
    /// dimensions, and if the axes are the same.
    pub fn diagonal_with(&self, opts: &DiagonalOpts) -> Result<NdArray> {
        let mut view = self.diagonal_mut(opts)?;
        view.set_writeable(false)?;
        Ok(view)
    }

    /// Like [`NdArray::diagonal_with`], but as writeable as `self`.
    pub fn diagonal_mut(&self, opts: &DiagonalOpts) -> Result<NdArray> {
        let ndim = self.ndim();
        if ndim < 2 {
            bail!(Value, "diag requires an array of at least two dimensions");
        }
        let axis1 = normalize_axis_index(opts.axis1, ndim, Some("axis1"))?;
        let axis2 = normalize_axis_index(opts.axis2, ndim, Some("axis2"))?;
        if axis1 == axis2 {
            bail!(Value, "axis1 and axis2 cannot be the same");
        }
        let (stride1, stride2) = (self.strides()[axis1], self.strides()[axis2]);
        let (mut n1, mut n2) = (self.shape()[axis1], self.shape()[axis2]);
        let skip = opts.offset.unsigned_abs();
        let (n, stride) = if opts.offset >= 0 { (&mut n2, stride2) } else { (&mut n1, stride1) };
        let fits = skip <= *n;
        *n = n.saturating_sub(skip);
        let offset = if fits { skip as isize * stride } else { 0 };
        let others = (0..ndim).filter(|&i| i != axis1 && i != axis2);
        let mut shape: Dims = others.clone().map(|i| self.shape()[i]).collect();
        let mut strides: Strides = others.map(|i| self.strides()[i]).collect();
        shape.push(n1.min(n2));
        strides.push(stride1.wrapping_add(stride2));
        // SAFETY: the diagonal has no more elements than either axis from `offset` on.
        Ok(unsafe {
            let data = self.data_ptr().wrapping_offset(offset);
            self.view_raw(data, self.dtype().clone(), shape, strides)
        })
    }
}
