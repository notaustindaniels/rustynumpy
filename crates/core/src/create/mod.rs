//! Creation of arrays: `np.array` on Rust values, `full`, `arange`,
//! `concatenate`, `copyto`, ...

mod arange;
mod convert;
mod copyto;
mod filled;
mod join;
mod literal;
mod nested;
mod pack;
mod setitem;

#[doc(hidden)]
pub use arange::divide as python_divide;
pub(crate) use arange::scalar_arithmetic;
pub(crate) use arange::subtract as python_subtract;
pub use arange::{ArangeOpts, arange, arange_with, continue_arange};
pub use convert::{
    ArrayOpts, AsContiguousOpts, AsarrayOpts, Requirement, array, array_with, asanyarray,
    asanyarray_with, asarray, asarray_with, ascontiguousarray, ascontiguousarray_with,
    asfortranarray, asfortranarray_with, copy, copy_order, require, require_with,
};
pub(crate) use copyto::number_for;
pub use copyto::{CopytoOpts, copyto, copyto_with};
pub use filled::{
    FullOpts, LikeOpts, empty, empty_like, empty_like_with, empty_order, full, full_like,
    full_like_with, full_with, ones, ones_like, ones_like_with, ones_order, zeros, zeros_like,
    zeros_like_with, zeros_order,
};
pub use join::{
    ConcatenateOpts, concat, concat_with, concatenate, concatenate_operands, concatenate_with,
    fromiter, resize,
};
#[doc(hidden)]
pub use literal::check_regular;
pub use nested::{IntoArray, Nested};
pub(crate) use pack::{
    assign_element, assign_value, fill, parse_number, set_item, set_item_array, weak_from_scalar,
};
pub(crate) use setitem::{
    python_type, store_weak, to_ticks as weak_to_ticks, truncate, weak_to_array,
};
