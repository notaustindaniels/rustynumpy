//! What `np.nditer` and `np.nested_iters` need besides the iterator itself: flags
//! given by name, and iterators that share operands (`nditer_pywrap.c`).

use super::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::dims::MAXDIMS;
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Casting, Order};
use smallvec::SmallVec;

impl IterFlags {
    /// The flag of a name in the `flags` argument of `np.nditer`
    /// (`NpyIter_GlobalFlagsConverter`).
    pub fn from_name(name: &str) -> Result<IterFlags> {
        Ok(match name {
            "buffered" => IterFlags::BUFFERED,
            "c_index" => IterFlags::C_INDEX,
            "common_dtype" => IterFlags::COMMON_DTYPE,
            "copy_if_overlap" => IterFlags::COPY_IF_OVERLAP,
            "delay_bufalloc" => IterFlags::DELAY_BUFALLOC,
            "external_loop" => IterFlags::EXTERNAL_LOOP,
            "f_index" => IterFlags::F_INDEX,
            // The first is documented, the second is what NumPy had originally.
            "grow_inner" | "growinner" => IterFlags::GROWINNER,
            "multi_index" => IterFlags::MULTI_INDEX,
            "ranged" => IterFlags::RANGED,
            "reduce_ok" => IterFlags::REDUCE_OK,
            "refs_ok" => IterFlags::REFS_OK,
            "zerosize_ok" => IterFlags::ZEROSIZE_OK,
            _ => {
                return Err(Error::value(format!(
                    "Unexpected iterator global flag \"{name}\""
                )));
            }
        })
    }
}

impl OpFlags {
    /// The flag of a name in the `op_flags` argument of `np.nditer`
    /// (`NpyIter_OpFlagsConverter`).
    pub fn from_name(name: &str) -> Result<OpFlags> {
        Ok(match name {
            "aligned" => OpFlags::ALIGNED,
            "allocate" => OpFlags::ALLOCATE,
            "arraymask" => OpFlags::ARRAYMASK,
            "contig" => OpFlags::CONTIG,
            "copy" => OpFlags::COPY,
            "nbo" => OpFlags::NBO,
            "no_broadcast" => OpFlags::NO_BROADCAST,
            "no_subtype" => OpFlags::NO_SUBTYPE,
            "overlap_assume_elementwise" => OpFlags::OVERLAP_ASSUME_ELEMENTWISE,
            "readonly" => OpFlags::READONLY,
            "readwrite" => OpFlags::READWRITE,
            "updateifcopy" => OpFlags::UPDATEIFCOPY,
            "virtual" => OpFlags::VIRTUAL,
            "writemasked" => OpFlags::WRITEMASKED,
            "writeonly" => OpFlags::WRITEONLY,
            _ => {
                return Err(Error::value(format!(
                    "Unexpected per-op iterator flag \"{name}\""
                )));
            }
        })
    }
}

/// The `axes` argument of `np.nested_iters`: which axes of the operands each of
/// the nested iterators walks.
pub struct NestedAxes {
    axes: SmallVec<[i32; 8]>,
    /// Where the axes of each level end.
    ends: SmallVec<[usize; 4]>,
    used: u64,
}

fn check_levels(levels: usize) -> Result<()> {
    if levels < 2 {
        return Err(Error::value(
            "axes must have at least 2 entries for nested iteration",
        ));
    }
    Ok(())
}

impl NestedAxes {
    /// Starts with no axes. The number of levels is known from the beginning, so
    /// that it can be checked before anything else.
    pub fn new(levels: usize) -> Result<NestedAxes> {
        check_levels(levels)?;
        Ok(NestedAxes {
            axes: SmallVec::new(),
            ends: SmallVec::new(),
            used: 0,
        })
    }

    /// Adds the axes of the next level, from the outermost iterator to the
    /// innermost. What cannot be converted to an integer counts as -1.
    pub fn push_level(&mut self, axes: &[isize]) -> Result<()> {
        if self.axes.len() + axes.len() > MAXDIMS {
            return Err(Error::value("Too many axes given"));
        }
        for &axis in axes {
            if axis < 0 || axis >= MAXDIMS as isize {
                return Err(Error::value("An axis is out of bounds"));
            }
            if self.used & 1 << axis != 0 {
                return Err(Error::value("An axis is used more than once"));
            }
            self.used |= 1 << axis;
            self.axes.push(axis as i32);
        }
        self.ends.push(self.axes.len());
        Ok(())
    }

    fn levels(&self) -> impl Iterator<Item = &[i32]> {
        let starts = std::iter::once(0).chain(self.ends.iter().copied());
        starts
            .zip(&self.ends)
            .map(|(start, &end)| &self.axes[start..end])
    }
}

/// Builds iterators to be used in nested loops (`np.nested_iters`), outermost
/// first. Each walks the elements of its own axes, at the place in the operands
/// where the one around it is.
///
/// For that, the iterators inside must be moved to the
/// [`data_ptrs`](NdIter::data_ptrs) of the one around them, with
/// [`reset_base_pointers`](NdIter::reset_base_pointers) and from the outside to
/// the inside, whenever that one has moved. This function does it once.
///
/// The first iterator owns the arrays it allocates and the copies it makes. The
/// others use them as well.
///
/// If an iterator cannot be made or not be [iterated](NdIter::check_iterable), the result is an
/// error besides the iterators there are until then, because these may have copies that are to
/// be written back.
///
/// # Safety
/// As for [`NdIter::new`], for all iterators. The first one must outlive the
/// others unless what it owns was taken from it.
pub unsafe fn nested_iters(
    ops: &[IterOperand],
    axes: &NestedAxes,
    flags: IterFlags,
    order: Order,
    casting: Casting,
    options: IterOptions<'_>,
) -> (Vec<NdIter>, Result<()>) {
    let mut iters = Vec::with_capacity(axes.ends.len());
    // SAFETY: forwarded.
    let result = unsafe { nest(&mut iters, ops, axes, flags, order, casting, options) };
    (iters, result)
}

/// # Safety
/// As for [`nested_iters`].
unsafe fn nest(
    iters: &mut Vec<NdIter>,
    ops: &[IterOperand],
    axes: &NestedAxes,
    flags: IterFlags,
    order: Order,
    casting: Casting,
    options: IterOptions<'_>,
) -> Result<()> {
    check_levels(axes.ends.len())?;
    let copy_flags = OpFlags::COPY | OpFlags::UPDATEIFCOPY;
    let mut outer: SmallVec<[IterOperand; 4]> = ops.into();
    let mut inner = outer.clone();
    for (outer, inner) in outer.iter_mut().zip(&mut inner) {
        if outer.array.is_some() {
            // From here on this marks the operands that will be allocated.
            outer.flags.set(OpFlags::ALLOCATE, false);
        }
        inner.flags = outer.flags.without(copy_flags | OpFlags::ALLOCATE);
        // Only the innermost iterator has buffers. It takes care of casts then,
        // except where new arrays are made anyway.
        if flags.contains(IterFlags::BUFFERED)
            && !outer.flags.intersects(copy_flags | OpFlags::ALLOCATE)
        {
            outer.flags = outer
                .flags
                .without(OpFlags::NBO | OpFlags::ALIGNED | OpFlags::CONTIG);
            outer.dtype = None;
        } else {
            inner.dtype = None;
        }
    }
    let inner_flags = flags.without(IterFlags::COMMON_DTYPE);
    let mut outer_flags = flags.without(IterFlags::EXTERNAL_LOOP | IterFlags::BUFFERED);

    let new_axes: SmallVec<[i32; 8]> = SmallVec::from_elem(-1, axes.axes.len());
    let last = axes.ends.len() - 1;
    for (level, level_axes) in axes.levels().enumerate() {
        // Missing operands get the axes of the first iterator. The others
        // broadcast them.
        let op_axes: SmallVec<[Option<&[i32]>; 4]> = outer
            .iter()
            .map(|op| match (op.flags.contains(OpFlags::ALLOCATE), level) {
                (false, _) => Some(level_axes),
                (true, 0) => None,
                (true, _) => Some(&new_axes[..level_axes.len()]),
            })
            .collect();
        let is_innermost = level == last;
        let level_options = IterOptions {
            op_axes: Some(&op_axes),
            itershape: None,
            buffer_size: if is_innermost { options.buffer_size } else { 0 },
            oa_ndim: Some(level_axes.len()),
            ..options
        };
        let (ops, flags) = if is_innermost {
            (&inner, inner_flags)
        } else {
            (&outer, outer_flags)
        };
        // SAFETY: forwarded.
        iters.push(unsafe { NdIter::new(ops, flags, order, casting, level_options)? });
        let iter = &iters[level];
        iter.check_iterable()?;
        if level == 0 {
            for (iop, (outer, inner)) in outer.iter_mut().zip(&mut inner).enumerate() {
                outer.array = iter.operand(iop).cloned();
                if let Some(array) = &mut outer.array {
                    // The first iterator has given the warning.
                    array.flags.set(ArrayFlags::WARN_ON_WRITE, false);
                }
                inner.array.clone_from(&outer.array);
                outer.flags = outer.flags.without(copy_flags);
            }
            outer_flags = outer_flags.without(IterFlags::COMMON_DTYPE);
        }
    }

    for level in 1..iters.len() {
        let (around, inside) = iters.split_at_mut(level);
        // SAFETY: the pointers are to elements of the same operands. The
        // iterators walk different axes of them.
        unsafe { inside[0].reset_base_pointers(around[level - 1].data_ptrs())? };
    }
    Ok(())
}
