//! `np.block` (`_core/shape_base.py`).

use smallvec::SmallVec;

use crate::args::{Dims, Order};
use crate::array::NdArray;
use crate::create::{ArrayOpts, array_with, concatenate, empty_order};
use crate::dtype::result_type;
use crate::error::Result;
use crate::index::{Index, Slice};
use crate::operand::Operand;
use crate::{bail, err};

/// Argument of [`block`]: an array or a number, or a list of such blocks.
#[derive(Clone, Debug)]
pub enum Block {
    Array(NdArray),
    /// Blocks that are joined along an axis: the last one for the innermost lists,
    /// the one before that for lists of them, and so on.
    List(Vec<Block>),
}

impl From<NdArray> for Block {
    fn from(a: NdArray) -> Block {
        Block::Array(a)
    }
}
impl From<&NdArray> for Block {
    fn from(a: &NdArray) -> Block {
        Block::Array(a.clone())
    }
}
macro_rules! numbers {
    ($($t:ty),*) => {$(
        impl From<$t> for Block {
            fn from(v: $t) -> Block { Block::Array(NdArray::from_elem(v)) }
        }
    )*};
}
numbers!(bool, i32, i64, f32, f64);
impl<B: Into<Block>> From<Vec<B>> for Block {
    fn from(v: Vec<B>) -> Block {
        Block::List(v.into_iter().map(Into::into).collect())
    }
}
impl<B: Into<Block>, const N: usize> From<[B; N]> for Block {
    fn from(v: [B; N]) -> Block {
        Block::List(v.into_iter().map(Into::into).collect())
    }
}
impl TryFrom<Operand> for Block {
    type Error = crate::Error;
    fn try_from(v: Operand) -> Result<Block> {
        v.to_array().map(Block::Array)
    }
}

/// How deep lists may be nested: Python's limit for recursion.
const MAX_DEPTH: usize = 1000;

/// What the shape of the nested lists says about the result.
struct Layout {
    list_ndim: usize,
    result_ndim: usize,
    final_size: usize,
}

/// Build an array from nested lists of blocks. All arrays must be in lists of the
/// same depth. They get axes of length one in front if they have fewer dimensions
/// than others, or than there are levels of lists.
///
/// ```
/// use rustynumpy_core::{DType, create::{ones, zeros}, manip::{block, eye}};
/// let a = block([[eye(2)?, zeros([2, 1], DType::F64)?], [ones([1, 2], DType::F64)?, ones([1, 1], DType::F64)?]])?;
/// assert_eq!(a.to_vec::<f64>()?, [1., 0., 0., 0., 1., 0., 1., 1., 1.]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn block(arrays: impl Into<Block>) -> Result<NdArray> {
    let arrays = arrays.into();
    let layout = setup(&arrays)?;
    // For large results it pays off to copy every element only once.
    if layout.list_ndim.saturating_mul(layout.final_size) > 2 * 512 * 512 {
        by_slicing(&arrays, &layout)
    } else {
        by_concatenation(&arrays, &layout)
    }
}

/// [`block`] by joining the lists from the inside out.
#[doc(hidden)]
pub fn block_concatenate(arrays: impl Into<Block>) -> Result<NdArray> {
    let arrays = arrays.into();
    by_concatenation(&arrays, &setup(&arrays)?)
}

/// [`block`] by copying the arrays to their places in the result.
#[doc(hidden)]
pub fn block_slicing(arrays: impl Into<Block>) -> Result<NdArray> {
    let arrays = arrays.into();
    by_slicing(&arrays, &setup(&arrays)?)
}

fn setup(arrays: &Block) -> Result<Layout> {
    let mut path = Vec::new();
    let bottom = check_depths(arrays, &mut path)?;
    if bottom.is_empty {
        bail!(Value, "List at {} cannot be empty", format_index(&bottom.index));
    }
    let list_ndim = bottom.index.len();
    Ok(Layout { list_ndim, result_ndim: bottom.max_ndim.max(list_ndim), final_size: bottom.size })
}

struct Bottom {
    /// Positions that lead to the first array, or to the last empty list.
    index: Vec<usize>,
    is_empty: bool,
    max_ndim: usize,
    size: usize,
}

impl Bottom {
    /// An empty list is one level deeper than its position.
    fn depth(&self) -> usize {
        self.index.len() + self.is_empty as usize
    }
}

fn check_depths(arrays: &Block, path: &mut Vec<usize>) -> Result<Bottom> {
    if path.len() > MAX_DEPTH {
        bail!(Recursion, "maximum recursion depth exceeded");
    }
    let items = match arrays {
        Block::Array(a) => {
            return Ok(Bottom {
                index: path.clone(),
                is_empty: false,
                max_ndim: a.ndim(),
                size: a.size(),
            });
        }
        Block::List(items) => items,
    };
    let mut first: Option<Bottom> = None;
    for (i, item) in items.iter().enumerate() {
        path.push(i);
        let next = check_depths(item, path)?;
        path.pop();
        let Some(first) = &mut first else {
            first = Some(next);
            continue;
        };
        first.size = first.size.saturating_add(next.size);
        first.max_ndim = first.max_ndim.max(next.max_ndim);
        if next.depth() != first.depth() {
            bail!(
                Value,
                "List depths are mismatched. First element was at depth {}, but there is an \
                 element at depth {} ({})",
                first.depth(),
                next.depth(),
                format_index(&next.index)
            );
        }
        if next.is_empty {
            (first.index, first.is_empty) = (next.index, true);
        }
    }
    Ok(first.unwrap_or_else(|| Bottom {
        index: path.clone(),
        is_empty: true,
        max_ndim: 0,
        size: 0,
    }))
}

/// `arrays[1][0]`
fn format_index(index: &[usize]) -> String {
    index.iter().fold("arrays".to_owned(), |text, i| text + &format!("[{i}]"))
}

fn at_least(a: &NdArray, ndim: usize) -> Result<NdArray> {
    array_with(a, &ArrayOpts { copy: None, ndmin: ndim as isize, ..Default::default() })
}

fn by_concatenation(arrays: &Block, layout: &Layout) -> Result<NdArray> {
    let result = join(arrays, layout, 0)?;
    // Without a list, that is a view.
    if layout.list_ndim == 0 { result.copy() } else { Ok(result) }
}

fn join(arrays: &Block, layout: &Layout, depth: usize) -> Result<NdArray> {
    match arrays {
        Block::Array(a) => at_least(a, layout.result_ndim),
        Block::List(items) => {
            let parts =
                items.iter().map(|b| join(b, layout, depth + 1)).collect::<Result<Vec<_>>>()?;
            concatenate(&parts, -((layout.list_ndim - depth) as isize))
        }
    }
}

/// An array and its place: a range of each of the last axes of the result.
struct Placed {
    ranges: SmallVec<[Slice; 4]>,
    array: NdArray,
}

fn by_slicing(arrays: &Block, layout: &Layout) -> Result<NdArray> {
    let mut placed = Vec::new();
    let shape = place(arrays, layout, 0, &mut placed)?;
    let dtype = result_type(placed.iter().map(|p| p.array.dtype()))?;
    let all_f = placed.iter().all(|p| p.array.is_f_contiguous());
    let all_c = placed.iter().all(|p| p.array.is_c_contiguous());
    let order = if all_f && !all_c { Order::F } else { Order::C };
    let result = empty_order(&shape[..], dtype, order)?;
    for Placed { ranges, array } in placed {
        let mut index = vec![Index::Ellipsis];
        // The ranges of the innermost lists were found first.
        index.extend(ranges.into_iter().rev().map(Index::Slice));
        result.index(&index)?.assign(&array)?;
    }
    Ok(result)
}

/// Collect the arrays with their places, and return the shape they fill together.
fn place(arrays: &Block, layout: &Layout, depth: usize, out: &mut Vec<Placed>) -> Result<Dims> {
    let items = match arrays {
        Block::Array(a) => {
            let array = at_least(a, layout.result_ndim)?;
            let shape = Dims::from_slice(array.shape());
            out.push(Placed { ranges: SmallVec::new(), array });
            return Ok(shape);
        }
        Block::List(items) => items,
    };
    let axis = layout.result_ndim - layout.list_ndim + depth;
    let mut whole: Option<Dims> = None;
    // All shapes are found before they are compared, as errors of the inner lists
    // come first.
    let mut mismatch = false;
    let mut start = 0usize;
    for item in items {
        let known = out.len();
        let shape = place(item, layout, depth + 1, out)?;
        let end = start
            .checked_add(shape[axis])
            .filter(|&n| n <= isize::MAX as usize)
            .ok_or_else(|| err!(Value, "Maximum allowed dimension exceeded"))?;
        let range = Slice { start: Some(start as isize), stop: Some(end as isize), step: None };
        for placed in &mut out[known..] {
            placed.ranges.push(range);
        }
        match &whole {
            None => whole = Some(shape),
            Some(first) => {
                mismatch |= first[..axis] != shape[..axis] || first[axis + 1..] != shape[axis + 1..]
            }
        }
        start = end;
    }
    if mismatch {
        bail!(Value, "Mismatched array shapes in block along axis {axis}.");
    }
    let mut whole = whole.expect("empty lists have been rejected");
    whole[axis] = start;
    Ok(whole)
}
