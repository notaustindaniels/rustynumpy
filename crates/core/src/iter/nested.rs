//! `nested_iters` (`NpyIter_NestedIters` in `nditer_pywrap.c`).

use smallvec::SmallVec;

use super::construct::{Args, construct};
use super::flags::{IntoIterOperands, IterFlags, IterOperand, NEW_AXIS, NdIterOpts, OpFlags};
use super::nditer::{NdIter, operand_args};
use crate::args::MAXDIMS;
use crate::bail;
use crate::dtype::DType;
use crate::error::Result;

/// Iterators for nested loops over the same operands (`np.nested_iters`): `axes[i]` lists the
/// axes of iterator `i`, from the outermost to the innermost loop. Each step of an iterator
/// sets the next inner ones back to their start at the new position.
///
/// The options `op_axes` and `itershape` are not used. Only the innermost iterator gets
/// the flags `EXTERNAL_LOOP` and `BUFFERED`.
///
/// ```
/// use rustynumpy_core::create::arange;
/// use rustynumpy_core::iter::{IterFlags, NdIterOpts, nested_iters};
///
/// let a = arange(0i64, 6, 1)?.reshape([2, 3])?;
/// let opts = NdIterOpts { flags: IterFlags::MULTI_INDEX, ..Default::default() };
/// let its = nested_iters(&a, &[vec![1], vec![0]], &opts)?;
/// let mut seen = Vec::new();
/// for _ in its[0].clone_handle() {
///     for x in its[1].clone_handle() {
///         seen.push(x?[0].item::<i64>()?);
///     }
/// }
/// assert_eq!(seen, [0, 3, 1, 4, 2, 5]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn nested_iters(
    operands: impl IntoIterOperands,
    axes: &[impl AsRef<[isize]>],
    opts: &NdIterOpts,
) -> Result<Vec<NdIter>> {
    opts.casting.reject_same_value()?;
    let axes = check_axes(axes)?;
    let operands = operands.into_operands();
    let nop = operands.len();
    let (mut op_flags, mut op_dtypes) = operand_args(&operands, opts)?;
    op_dtypes.resize(nop, None);
    let mut operands: SmallVec<[IterOperand; 4]> = operands.into_iter().collect();

    // Copies and allocations are up to the outermost iterator, and buffers up to the
    // innermost one, unless the outermost makes a copy that needs none.
    let copies = OpFlags::COPY | OpFlags::UPDATEIFCOPY;
    let mut inner_flags = op_flags.clone();
    let mut inner_dtypes: SmallVec<[Option<DType>; 4]> = SmallVec::from_elem(None, nop);
    for i in 0..nop {
        if operands[i].array.is_some() {
            op_flags[i].remove(OpFlags::ALLOCATE);
        }
        inner_flags[i] = op_flags[i] - copies - OpFlags::ALLOCATE;
        if opts.flags.contains(IterFlags::BUFFERED)
            && !op_flags[i].intersects(copies | OpFlags::ALLOCATE)
        {
            op_flags[i] -= OpFlags::NBO | OpFlags::ALIGNED | OpFlags::CONTIG;
            inner_dtypes[i] = op_dtypes[i].take();
        }
    }
    let mut flags = opts.flags - (IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED);

    let mut iters: Vec<NdIter> = Vec::with_capacity(axes.len());
    for (level, axes) in axes.iter().enumerate() {
        let innermost = level + 1 == iters.capacity();
        let new = [NEW_AXIS; MAXDIMS];
        let op_axes: SmallVec<[Option<&[i32]>; 4]> = op_flags
            .iter()
            .map(|f| match (f.contains(OpFlags::ALLOCATE), level) {
                (false, _) => Some(&axes[..]),
                (true, 0) => None,
                (true, _) => Some(&new[..axes.len()]),
            })
            .collect();
        let args = Args {
            flags: if innermost { opts.flags - IterFlags::COMMON_DTYPE } else { flags },
            order: opts.order,
            casting: opts.casting,
            op_flags: if innermost { &inner_flags } else { &op_flags },
            op_dtypes: if innermost { &inner_dtypes } else { &op_dtypes },
            op_axes: Some((axes.len(), &op_axes)),
            itershape: None,
            buffersize: if innermost { opts.buffersize } else { 0 },
        };
        let it = NdIter::from_state(construct(operands.iter().cloned(), &args)?);
        it.check_iternext()?;
        if level == 0 {
            // The others use the same arrays.
            operands = it.operands()?.into_iter().map(IterOperand::from).collect();
            op_flags.iter_mut().for_each(|f| *f -= copies);
            flags -= IterFlags::COMMON_DTYPE;
        }
        iters.push(it);
    }
    for pair in iters.windows(2) {
        pair[0].set_child(pair[1].clone_handle())?;
    }
    Ok(iters)
}

type Axes = SmallVec<[i32; 4]>;

fn check_axes(axes: &[impl AsRef<[isize]>]) -> Result<SmallVec<[Axes; 3]>> {
    if axes.len() < 2 {
        bail!(Value, "axes must have at least 2 entries for nested iteration");
    }
    let (mut used, mut count) = (0u64, 0);
    axes.iter()
        .map(|axes| {
            let axes = axes.as_ref();
            count += axes.len();
            if count > MAXDIMS {
                bail!(Value, "Too many axes given");
            }
            axes.iter()
                .map(|&axis| {
                    if axis < 0 || axis >= MAXDIMS as isize {
                        bail!(Value, "An axis is out of bounds");
                    }
                    // Without this check there could be accesses out of bounds.
                    if used & 1 << axis != 0 {
                        bail!(Value, "An axis is used more than once");
                    }
                    used |= 1 << axis;
                    Ok(axis as i32)
                })
                .collect()
        })
        .collect()
}
