//! Broadcasting (`_lib/_stride_tricks_impl.py`, `iterators.c`).

use smallvec::SmallVec;

use super::NdArray;
use crate::args::{IntoShape, Strides, fmt_shape};
use crate::error::{Error, Result};
use crate::warnings::{self, Category};

/// What writing to an array returned by `broadcast_arrays` leads to.
pub(super) fn warn_on_write() -> Result<()> {
    warnings::warn(
        Category::Deprecation,
        "Numpy has detected that you (may be) writing to an array with\n\
         overlapping memory from np.broadcast_arrays. If this is intentional\n\
         set the WRITEABLE flag True or make a copy immediately before writing.",
    )
}

impl NdArray {
    /// Strides that broadcast `self` to `shape`, or `None` if incompatible.
    pub fn broadcast_strides(&self, shape: &[usize]) -> Option<Strides> {
        let lead = shape.len().checked_sub(self.ndim())?;
        let mut st: Strides = SmallVec::from_elem(0, shape.len());
        for i in 0..self.ndim() {
            let (have, want) = (self.shape[i], shape[lead + i]);
            if have == want {
                st[lead + i] = if have == 1 { 0 } else { self.strides[i] };
            } else if have != 1 {
                return None;
            }
        }
        Some(st)
    }

    /// Read-only view broadcast to `shape` (`np.broadcast_to`).
    pub fn broadcast_to(&self, shape: impl IntoShape) -> Result<NdArray> {
        let shape = shape.into_shape();
        let Some(st) = self.broadcast_strides(&shape) else {
            return Err(Error::value(format!(
                "operands could not be broadcast together with remapped shapes \
                 [original->remapped]: {}  and requested shape {}",
                fmt_shape(&self.shape),
                fmt_shape(&shape)
            )));
        };
        let mut v = self.view_layout(0, shape, st)?;
        v.set_writeable(false)?;
        Ok(v)
    }
}
