//! The shapes of arrays: `reshape`, `ravel`, `resize`, `transpose`, `squeeze`,
//! `concatenate` and the rules for strides.
//!
//! Ported from `shape.c` and from the parts of `multiarraymodule.c`, `getset.c`,
//! `arrayobject.c`, `ctors.c` and `conversion_utils.c` that are about shapes.
//!
//! Functions that only look at an array in another way return a [`RawArray`] that describes
//! the same memory, and never touch the elements. What may need new memory has two forms:
//! one tells what has to be done, for hosts whose arrays are more than their elements, like
//! [`Reshape`], [`Resize`] and [`Concatenation`]. The other one does it.
//!
//! [`RawArray`]: crate::raw::RawArray

mod axes;
mod concatenate;
mod reshape;
mod resize;
mod strides;
#[cfg(test)]
mod tests;

pub use axes::{
    AxisFlags, AxisList, mark_axes, mark_axis, matrix_transpose, permutation, prepend_ones,
    remove_axes, squeeze, swap_axes, transpose,
};
pub use concatenate::{Concatenation, concatenate};
pub use reshape::{
    Reshape, Reshaped, flat_view, flatten, nocopy_strides, ravel, reshape, resolve_shape,
    with_shape,
};
pub use resize::Resize;
pub use strides::{common_stride_order, memory_of, strides_fit, strides_in_order, with_strides};
