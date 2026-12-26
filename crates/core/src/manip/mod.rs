//! Joining, splitting, repeating, editing and generating arrays: `stack`,
//! `split`, `tile`, `insert`, `linspace`, `tril`, `mgrid`, `take_along_axis`, ...
//!
//! NumPy's `s_[...]` and `index_exp[...]` are the macro [`s!`](crate::s).

mod along_axis;
mod block;
mod concatenator;
mod diagonals;
mod edit;
mod flip;
mod grids;
mod spaces;
mod split;
mod stack;
mod tile;
mod twodim;

pub use along_axis::{put_along_axis, take_along_axis};
pub use block::{Block, block};
#[doc(hidden)]
pub use block::{block_concatenate, block_slicing};
pub use concatenator::{AxisConcatenator, Item, c_, r_};
pub use diagonals::{
    FillDiagonalOpts, diag, diag_indices, diag_indices_from, diagflat, fill_diagonal,
    fill_diagonal_with,
};
pub use edit::{TrimZeros, TrimZerosOpts, append, delete, insert, trim_zeros, trim_zeros_with};
pub use flip::{Rot90Opts, flip, fliplr, flipud, roll, rot90, rot90_with};
pub use grids::{
    FromFunctionOpts, GridSlice, Indexing, IndicesOpts, MeshgridOpts, fromfunction,
    fromfunction_with, grid_slice, indices, indices_sparse, indices_with, ix_, meshgrid,
    meshgrid_with, mgrid, ogrid,
};
pub use spaces::{
    GeomspaceOpts, Linspace, LinspaceOpts, LogspaceOpts, geomspace, geomspace_with, linspace,
    linspace_with, logspace, logspace_with,
};
pub use split::{Sections, array_split, dsplit, hsplit, split, vsplit};
pub use stack::{
    JoinOpts, StackOpts, column_stack, dstack, hstack, hstack_with, stack, stack_with, unstack,
    vstack, vstack_with,
};
pub use tile::tile;
pub use twodim::{
    EyeOpts, IdentityOpts, TriOpts, VanderOpts, eye, eye_with, identity, identity_with,
    mask_indices, tri, tri_with, tril, tril_indices, tril_indices_from, triu, triu_indices,
    triu_indices_from, vander, vander_with,
};

use crate::args::Axis;
use crate::array::NdArray;
use crate::create::{ArangeOpts, arange_with};
use crate::datetime::convert::TimeSource;
use crate::datetime::funcs::arange as times;
use crate::dtype::DType;
use crate::error::Result;
use crate::index::{Index, Slice};

/// An index with `entry` for one axis and everything of the axes before it.
fn at_axis(axis: usize, entry: impl Into<Index>) -> Vec<Index> {
    let mut index = vec![Index::from(..); axis];
    index.push(entry.into());
    index
}

fn slice(start: Option<isize>, stop: Option<isize>) -> Slice {
    Slice { start, stop, step: None }
}

/// The elements `start..stop` of one axis, as a view.
fn range_of(a: &NdArray, axis: usize, start: usize, stop: usize) -> Result<NdArray> {
    a.index(&at_axis(axis, slice(Some(start as isize), Some(stop as isize))))
}

/// `np.arange(n, dtype=dtype)`
fn count_to(n: isize, dtype: &DType) -> Result<NdArray> {
    if dtype.num().is_datetime() {
        // Dates cannot do without a start.
        return times(None, Some(&TimeSource::Int(n.into())), None, Some(dtype));
    }
    arange_with(0, n, 1, &ArangeOpts { dtype: Some(dtype.clone()), ..Default::default() })
}

/// Length of an axis of a new array.
fn length(n: isize) -> Result<usize> {
    usize::try_from(n).map_err(|_| crate::err!(Value, "negative dimensions are not allowed"))
}

/// Is the axis the first one, as a comparison of the argument with 0 finds?
fn is_zero(axis: &Axis) -> bool {
    matches!(axis, Axis::One(0))
}
