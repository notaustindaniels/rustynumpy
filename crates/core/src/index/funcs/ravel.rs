//! Positions in a flattened array and per axis: `np.ravel_multi_index` and
//! `np.unravel_index` (`multiarray/compiled_base.c`).

use smallvec::SmallVec;

use super::mode::wrap_around;
use super::{ClipMode, ClipModes, Sequence, check_iteration};
use crate::args::{Dims, IntoShape, MAXDIMS, Order, Strides};
use crate::array::NdArray;
use crate::array::broadcast_operands;
use crate::bail;
use crate::create::{ArrayOpts, IntoArray, Nested, array_with};
use crate::dtype::DType;
use crate::error::Result;
use crate::errstate;
use crate::index::multiply_list;
use crate::operand::Operand;
use crate::strided::{NestOrder, best_axis_order};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts};

const NOT_INTEGERS: &str = "only int indices permitted";
const EMPTY_LIST: &str = "indices must be integral: the provided empty sequence was inferred as \
     float. Wrap it with 'np.array(indices, dtype=np.intp)'";

/// Optional arguments of [`ravel_multi_index_with`].
#[derive(Clone, Debug)]
pub struct RavelMultiIndexOpts {
    /// What to do with positions that are out of bounds: for all axes or for each.
    pub mode: ClipModes,
    /// Whether the last (C) or the first axis (F) of the flattened array changes fastest.
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for RavelMultiIndexOpts {
    fn default() -> Self {
        RavelMultiIndexOpts { mode: ClipModes::default(), order: Order::C, __more: () }
    }
}

/// Positions in the flattened array of shape `dims` from one array of positions for each
/// axis, which are broadcast against each other.
pub fn ravel_multi_index(
    multi_index: impl Into<Sequence>,
    dims: impl IntoShape,
) -> Result<NdArray> {
    ravel_multi_index_with(multi_index, dims, &RavelMultiIndexOpts::default())
}

/// `np.ravel_multi_index(multi_index, dims, mode, order)`
pub fn ravel_multi_index_with(
    multi_index: impl Into<Sequence>,
    dims: impl IntoShape,
    opts: &RavelMultiIndexOpts,
) -> Result<NdArray> {
    let dims = dims.into_shape();
    let ndim = dims.len();
    if ndim > MAXDIMS {
        bail!(
            Value,
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {ndim}"
        );
    } else if ndim == MAXDIMS {
        bail!(Value, "too many dimensions passed to ravel_multi_index");
    }
    let modes = opts.mode.resolve(ndim)?;
    let mut steps: SmallVec<[isize; 4]> = SmallVec::from_elem(0, ndim);
    let mut size = 1isize;
    let mut step = |i: usize| {
        steps[i] = size;
        match isize::try_from(dims[i]).ok().and_then(|n| size.checked_mul(n)) {
            Some(n) => size = n,
            None => bail!(
                Value,
                "invalid dims: array size defined by dims is larger than the maximum possible \
                 size."
            ),
        }
        Ok(())
    };
    match opts.order {
        Order::C => (0..ndim).rev().try_for_each(&mut step)?,
        Order::F => (0..ndim).try_for_each(&mut step)?,
        _ => bail!(Value, "only 'C' or 'F' order is permitted"),
    }

    let items = multi_index.into().items().filter(|items| items.len() == ndim);
    let Some(items) = items else {
        bail!(Value, "parameter multi_index must be a sequence of length {ndim}")
    };
    let items = items.iter().map(integers).collect::<Result<Vec<_>>>()?;
    let shapes: SmallVec<[&[usize]; 4]> = items.iter().map(|a| a.shape()).collect();
    let shape = broadcast_operands(&shapes)?;
    check_iteration(&shape)?;
    let strides: SmallVec<[Strides; 4]> = (items.iter())
        .map(|a| a.broadcast_strides(&shape).expect("shapes were broadcast"))
        .collect();
    let like: SmallVec<[&[isize]; 4]> = strides.iter().map(|s| &s[..]).collect();
    // SAFETY: all elements are written below.
    let out = unsafe { NdArray::uninit_k_order(&shape, DType::INTP, &like)? };
    if out.size() == 0 {
        return Ok(out);
    }
    if dims.contains(&0) {
        bail!(Value, "cannot unravel if shape has zero entries (is empty).");
    }

    let intp = DType::INTP;
    let mut ops: SmallVec<[BufferedOp; 4]> =
        items.iter().zip(&strides).map(|(a, s)| input(a, s, &intp)).collect();
    ops.push(BufferedOp { access: Access::Write, ..input(&out, out.strides(), &intp) });
    let mut nest = nest(&shape, &ops)?;
    drop(ops);
    // SAFETY: elements of the arrays, and `out` is new.
    unsafe {
        nest.run(|run| {
            for i in 0..run.n as isize {
                let at = |k: usize| run.ptrs[k].wrapping_offset(i * run.steps[k]) as *mut isize;
                let mut flat = 0isize;
                for (k, (&n, &mode)) in dims.iter().zip(&modes).enumerate() {
                    let (n, j) = (n as isize, at(k).read());
                    let j = match mode {
                        _ if (0..n).contains(&j) => j,
                        ClipMode::Raise => bail!(Value, "invalid entry in coordinates array"),
                        ClipMode::Wrap => wrap_around(j, n),
                        ClipMode::Clip => j.clamp(0, n - 1),
                    };
                    flat += j * steps[k];
                }
                at(ndim).write(flat);
            }
            Ok(())
        })?
    };
    Ok(out)
}

/// Positions along each axis of an array of the given shape from positions in the
/// flattened array: one array for each axis.
pub fn unravel_index(indices: impl IntoArray, shape: impl IntoShape) -> Result<Vec<NdArray>> {
    unravel_index_order(indices, shape, Order::C)
}

/// `np.unravel_index(indices, shape, order)`: `order` tells whether the last (C) or the
/// first axis (F) of the flattened array changes fastest.
pub fn unravel_index_order(
    indices: impl IntoArray,
    shape: impl IntoShape,
    order: Order,
) -> Result<Vec<NdArray>> {
    let dims = shape.into_shape();
    if dims.len() > MAXDIMS {
        bail!(
            Value,
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
            dims.len()
        );
    }
    let Some(size) = multiply_list(&dims) else {
        bail!(
            Value,
            "dimensions are too large; arrays and shapes with a total size greater than 'intp' \
             are not supported."
        );
    };
    let indices = any_integers(indices)?;
    let (ndim, item) = (dims.len(), size_of::<isize>());
    // A block with all positions of an element next to each other.
    let full: Dims = indices.shape().iter().copied().chain([ndim]).collect();
    // SAFETY: all elements are written below.
    let block = unsafe { NdArray::uninit(full, DType::INTP, Order::C)? };
    if !matches!(order, Order::C | Order::F) {
        bail!(Value, "only 'C' or 'F' order is permitted");
    }
    let mut strides = Strides::from_elem(0, indices.ndim());
    let mut step = (ndim * item) as isize;
    let from = indices.broadcast_strides(indices.shape()).expect("the shape of the array");
    for &axis in best_axis_order(indices.shape(), &[&from]).iter().rev() {
        strides[axis] = step;
        step *= indices.shape()[axis] as isize;
    }

    let intp = DType::INTP;
    let ops = [input(&indices, indices.strides(), &intp)];
    let mut next = block.data_ptr() as *mut isize;
    // SAFETY: elements of `indices`. They come in the order in which their positions are in
    // the block.
    unsafe {
        nest(indices.shape(), &ops)?.run(|run| {
            for i in 0..run.n as isize {
                let mut flat =
                    (run.ptrs[0].wrapping_offset(i * run.steps[0]) as *const isize).read();
                if flat < 0 || flat >= size as isize {
                    bail!(Value, "index {flat} is out of bounds for array with size {size}");
                }
                let mut split = |k: usize| {
                    let n = dims[k] as isize;
                    next.add(k).write(flat % n);
                    flat /= n;
                };
                match order {
                    Order::F => (0..ndim).for_each(&mut split),
                    _ => (0..ndim).rev().for_each(&mut split),
                }
                next = next.add(ndim);
            }
            Ok(())
        })?
    };
    if ndim == 0 && indices.ndim() > 0 {
        bail!(Value, "multiple indices are not supported for 0d arrays");
    }
    let axis = |k: usize| {
        let data = block.data_ptr().wrapping_add(if block.nbytes() > 0 { k * item } else { 0 });
        // SAFETY: the positions along one axis in the block.
        unsafe { block.view_raw(data, DType::INTP, indices.shape().into(), strides.clone()) }
    };
    Ok((0..ndim).map(axis).collect())
}

fn input<'a>(a: &'a NdArray, strides: &'a [isize], intp: &'a DType) -> BufferedOp<'a> {
    BufferedOp {
        ptr: a.data_ptr(),
        strides,
        aligned: a.is_aligned(),
        dtype: a.dtype(),
        loop_dtype: intp,
        access: Access::Read,
        masked: false,
        reduces: false,
    }
}

fn nest(shape: &[usize], ops: &[BufferedOp]) -> Result<BufferedNest> {
    let bufsize = errstate::current()?.bufsize;
    let order = NestOrder::KNoFlip;
    BufferedNest::new(shape, ops, BufferedOpts { order, bufsize, grow_inner: false, mask: None })
}

fn integers(item: &Operand) -> Result<NdArray> {
    any_integers(item.clone())
}

/// An array of integers or booleans (`astype_anyint`).
fn any_integers(value: impl IntoArray) -> Result<NdArray> {
    let nested = value.into_nested();
    let given = matches!(nested, Nested::Array(_));
    let a = array_with(nested, &ArrayOpts { copy: None, ..Default::default() })?;
    if !given && a.size() == 0 {
        bail!(Type, "{EMPTY_LIST}");
    }
    if !a.dtype().num().is_integer() && !a.dtype().num().is_bool() {
        bail!(Type, "{NOT_INTEGERS}");
    }
    Ok(a)
}
