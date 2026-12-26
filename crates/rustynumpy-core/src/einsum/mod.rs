//! `np.einsum` without path optimisation (`einsum.cpp`, `einsum_sumprod.c.src`).

mod kernels;
mod subscripts;
#[cfg(test)]
mod tests;

use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags, reduction_axis};
use crate::raw::RawArray;
use crate::transfer;
use smallvec::SmallVec;
use subscripts::{Label, Labels, Subscripts};

/// Operands and the result must be less than this many (`NPY_MAXARGS`).
pub const MAX_OPERANDS: usize = 63;

/// Pointers to an element of each operand and of the result.
type Pointers = SmallVec<[*mut u8; 4]>;

/// What [`einsum`] has made.
#[derive(Debug)]
pub enum Sum {
    /// Nothing had to be computed: this is a part of the only operand, with the axes in
    /// another order. It is writeable if the operand is.
    View(RawArray),
    /// A new array.
    New(Allocated),
    /// Everything is in the array that was passed as output.
    Written,
}

/// Optional arguments of [`einsum`].
#[derive(Clone, Copy)]
pub struct Options<'a> {
    /// The dtype to compute with. The default is the one that all arrays, including `out`,
    /// can be converted to.
    pub dtype: Option<&'a DType>,
    /// The memory layout of the result.
    pub order: Order,
    /// Which conversions are allowed.
    pub casting: Casting,
    /// Where to put the result. It may overlap the operands.
    pub out: Option<&'a RawArray>,
}

impl Default for Options<'_> {
    fn default() -> Self {
        Options {
            dtype: None,
            order: Order::Keep,
            casting: Casting::Safe,
            out: None,
        }
    }
}

/// Multiplies arrays and sums over axes, as given by a string (`PyArray_EinsteinSum`).
///
/// Each operand has a letter for each of its axes, separated by commas. Axes with the same
/// letter go together. The letters after `->` are those of the result, the products are
/// summed over all others. Without `->` they are the letters that occur once, in
/// alphabetical order. An ellipsis stands for any number of axes that are broadcast.
///
/// * `"ij,jk->ik"` is the product of two matrices,
/// * `"ii"` the trace of a matrix, and `"ii->i"` its diagonal,
/// * `"...ij->...ji"` transposes a stack of matrices.
///
/// # Safety
/// The operands must be readable, and `out` writable, with valid or zeroed elements.
pub unsafe fn einsum(
    subscripts: &[u8],
    operands: &[RawArray],
    options: Options<'_>,
) -> Result<Sum> {
    let problem = match operands.len() {
        0 => "not enough",
        1..=MAX_OPERANDS => "",
        _ => "too many",
    };
    if !problem.is_empty() {
        return Err(Error::value(format!(
            "{problem} operands provided to einstein sum function"
        )));
    }
    let ndims: SmallVec<[usize; 4]> = operands.iter().map(RawArray::ndim).collect();
    let mut labels = Subscripts::parse(subscripts, &ndims)?;
    if let Some(out) = options.out
        && out.ndim() != labels.output.len()
    {
        return Err(Error::value(format!(
            "out parameter does not have the correct number of dimensions, has {} but should \
             have {}",
            out.ndim(),
            labels.output.len()
        )));
    }

    if let ([operand], None) = (operands, options.out)
        && let Some(view) = view_of(operand, &labels.operands[0], &labels.output)?
    {
        return Ok(Sum::View(view));
    }

    let mut arrays: SmallVec<[IterOperand; 4]> = SmallVec::new();
    for (iop, (operand, labels)) in operands.iter().zip(&mut labels.operands).enumerate() {
        arrays.push(IterOperand {
            array: Some(diagonal(operand, iop, labels)?),
            flags: OpFlags::READONLY | OpFlags::NBO | OpFlags::ALIGNED,
            dtype: options.dtype.cloned(),
        });
    }
    arrays.push(IterOperand {
        array: options.out.cloned(),
        flags: OpFlags::READWRITE | OpFlags::NBO | OpFlags::ALIGNED | OpFlags::ALLOCATE,
        dtype: options.dtype.cloned(),
    });

    // The iterator goes over the axes of the result, and those to sum over.
    let ndim = labels.output.len() + labels.summed.len();
    if ndim > crate::MAXDIMS {
        return Err(Error::value("too many subscripts in einsum"));
    }
    let mut op_axes: SmallVec<[SmallVec<[i32; 8]>; 4]> = labels
        .operands
        .iter()
        .map(|operand| axes_of(operand, &labels.output, &labels.summed))
        .collect();
    op_axes.push(
        (0..ndim as i32)
            .map(|axis| match axis < labels.output.len() as i32 {
                true => axis,
                false => reduction_axis(-1),
            })
            .collect(),
    );
    let op_axes: SmallVec<[Option<&[i32]>; 4]> =
        op_axes.iter().map(|axes| Some(axes.as_slice())).collect();

    // Without `GROWINNER`, long sums have parts of the size of a buffer, which gives
    // smaller rounding errors.
    let mut flags = IterFlags::EXTERNAL_LOOP
        | IterFlags::BUFFERED
        | IterFlags::DELAY_BUFALLOC
        | IterFlags::REFS_OK
        | IterFlags::ZEROSIZE_OK;
    if options.out.is_some() {
        flags |= IterFlags::COPY_IF_OVERLAP;
    }
    if options.dtype.is_none() {
        flags |= IterFlags::COMMON_DTYPE;
    }
    let iter_options = IterOptions {
        op_axes: Some(&op_axes),
        oa_ndim: Some(ndim),
        ..Default::default()
    };
    // SAFETY: the caller vouches for the operands. The memory of the result stays in the
    // iterator until that is finished.
    let mut iter =
        unsafe { NdIter::new(&arrays, flags, options.order, options.casting, iter_options)? };
    let result = iter.operand(operands.len()).expect("given or allocated");
    // SAFETY: the result is writable.
    unsafe {
        transfer::assign_zero(result, None)?;
        add_products(&mut iter)?;
    }
    iter.finish()?;
    Ok(match options.out {
        Some(_) => Sum::Written,
        None => Sum::New(
            iter.take_allocated(operands.len())
                .expect("a result was allocated"),
        ),
    })
}

/// Goes through the products and adds them to the result.
///
/// # Safety
/// The iterator is one made by [`einsum`].
unsafe fn add_products(iter: &mut NdIter) -> Result<()> {
    let num = iter.dtypes()[0].num();
    let find = |strides: &[isize]| {
        kernels::find(num, strides).ok_or_else(|| Error::type_("invalid data type for einsum"))
    };
    if iter.iter_size() == 0 {
        // There is not even an element of the result, perhaps.
        return find(iter.axis_strides(0)?).map(|_| ());
    }
    let ndim = iter.ndim();
    if !iter.requires_buffering() && iter.nop() <= 3 && matches!(ndim, 2 | 3) {
        // The arrays can be used as they are, and the inner loops have their full length.
        let shape = iter.shape();
        let kernel = find(iter.axis_strides(0)?)?;
        let steps = [iter.axis_strides(0)?, iter.axis_strides(1)?];
        let (planes, plane_step) = match ndim {
            2 => (1, None),
            _ => (shape[2], Some(iter.axis_strides(2)?)),
        };
        let mut plane = Pointers::from_slice(iter.initial_data_ptrs());
        for _ in 0..planes {
            let mut row = plane.clone();
            for _ in 0..shape[1] {
                // SAFETY: these are the elements that the iterator would visit.
                unsafe { kernel(&row, steps[0], shape[0] as usize)? };
                advance(&mut row, steps[1]);
            }
            if let Some(step) = plane_step {
                advance(&mut plane, step);
            }
        }
        return Ok(());
    }

    iter.reset()?;
    let kernel = find(iter.inner_strides())?;
    loop {
        let count = iter.inner_size() as usize;
        // SAFETY: the iterator has buffers for elements that are not aligned or of another
        // type, and copies of operands that overlap the result.
        unsafe { kernel(iter.data_ptrs(), iter.inner_strides(), count)? };
        if !iter.iternext()? {
            return Ok(());
        }
    }
}

#[inline(always)]
fn advance(pointers: &mut [*mut u8], strides: &[isize]) {
    for (pointer, &stride) in pointers.iter_mut().zip(strides) {
        *pointer = pointer.wrapping_offset(stride);
    }
}

/// The result as a part of the only operand, or `None` if something has to be summed
/// (`get_single_op_view`).
fn view_of(operand: &RawArray, labels: &Labels, output: &Labels) -> Result<Option<RawArray>> {
    let mut shape: [Option<isize>; crate::MAXDIMS] = [None; crate::MAXDIMS];
    let mut strides = Dims::from_elem(0, output.len());
    let mut broadcast = (0..output.len()).filter(|&axis| output[axis] == Label::Broadcast);
    let mut empty = None;
    for (axis, &label) in labels.iter().enumerate() {
        let to = match label {
            Label::Broadcast => broadcast.next(),
            Label::Letter(_) => output.iter().position(|&other| other == label),
        };
        let Some(to) = to else {
            return Ok(None);
        };
        let len = operand.shape[axis];
        if let Some(previous) = shape[to]
            && previous != len
            && let Label::Letter(letter) = label
        {
            let error = Error::value(format!(
                "dimensions in single operand for collapsing index '{}' don't match \
                 ({previous} != {len})",
                letter as char
            ));
            if previous != 0 {
                return Err(error);
            }
            // NumPy forgets to complain, and goes on with the other length.
            empty.get_or_insert(error);
        }
        shape[to] = Some(len);
        strides[to] = strides[to].wrapping_add(operand.strides[axis]);
    }
    if let Some(error) = empty {
        // The operand has no elements that the view could show.
        return Err(error);
    }
    let shape: Dims = shape[..output.len()]
        .iter()
        .map(|len| len.unwrap_or(0))
        .collect();
    Ok(Some(RawArray::new(
        operand.data,
        &shape,
        &strides,
        operand.dtype.clone(),
        operand.is_writeable(),
    )))
}

/// The operand with a single axis for each letter, which is a diagonal if several axes had
/// it (`get_combined_dims_view`). Takes the labels of the other axes away.
fn diagonal(operand: &RawArray, iop: usize, labels: &mut Labels) -> Result<RawArray> {
    let mut combined = Labels::new();
    let (mut shape, mut strides) = (Dims::new(), Dims::new());
    for (axis, &label) in labels.iter().enumerate() {
        let (len, stride) = (operand.shape[axis], operand.strides[axis]);
        if let Label::Letter(letter) = label
            && let Some(first) = combined.iter().position(|&other| other == label)
        {
            if shape[first] != len {
                return Err(Error::value(format!(
                    "dimensions in operand {iop} for collapsing index '{}' don't match ({} != \
                     {len})",
                    letter as char, shape[first]
                )));
            }
            strides[first] = strides[first].wrapping_add(stride);
        } else {
            combined.push(label);
            shape.push(len);
            strides.push(stride);
        }
    }
    if combined.len() == labels.len() {
        return Ok(operand.clone());
    }
    *labels = combined;
    Ok(RawArray::new(
        operand.data,
        &shape,
        &strides,
        operand.dtype.clone(),
        operand.is_writeable(),
    ))
}

/// The axis of an operand for each axis of the iterator, -1 if there is none
/// (`prepare_op_axes`).
fn axes_of(operand: &Labels, output: &Labels, summed: &[u8]) -> SmallVec<[i32; 8]> {
    let find = |label| operand.iter().position(|&other| other == label);
    // The axes of the ellipsis are aligned at the last one.
    let mut broadcast = (0..operand.len())
        .rev()
        .filter(|&axis| operand[axis] == Label::Broadcast);
    let mut axes: SmallVec<[i32; 8]> = output
        .iter()
        .rev()
        .map(|&label| match label {
            Label::Broadcast => broadcast.next(),
            Label::Letter(_) => find(label),
        })
        .map(|axis| axis.map_or(-1, |axis| axis as i32))
        .collect();
    axes.reverse();
    axes.extend(
        summed
            .iter()
            .map(|&letter| find(Label::Letter(letter)).map_or(-1, |axis| axis as i32)),
    );
    axes
}
