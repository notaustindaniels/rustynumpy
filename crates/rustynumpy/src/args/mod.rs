//! What functions accept as arguments.

mod arrays;
mod files;
mod index;
mod input;
mod integers;
mod lists;
pub(crate) mod options;
mod out;
mod per_axis;
mod sequences;
mod strings;

pub use arrays::ArrayList;
pub(crate) use files::{Archive, Input, io_error};
pub use files::{Source, Target};
pub use index::{
    Bound, Ellipsis, Index, IndexItem, IndexListItem, IntoIndex, Item, NewAxis, Slice, slice,
    slice_inclusive,
};
pub(crate) use index::{Trusted, along};
pub use input::{ArrayLike, IntoValue, IntoView, Value};
pub(crate) use input::{Number, Operand};
pub(crate) use integers::{Axes, distinct_axes};
pub use integers::{Integer, IntoAxes, IntoFloat, IntoInteger, IntoShape, Shape};
pub use lists::ListItem;
pub use options::{Accumulate, Call, Casting, ClipMode, Order, Reduce, Sort, Var, axis};
pub(crate) use options::{GivenDType, Single, accept};
pub use out::{Output, Outputs, Writable};
pub(crate) use per_axis::ForAxes;
pub use per_axis::{AxisValues, PerAxis};
pub use sequences::Sequence;
pub use strings::Strings;
pub(crate) use strings::StringsKind;
