//! Construction of an iterator (`NpyIter_AdvancedNew` and what it calls in `nditer_constr.c`,
//! apart from the buffers).

use std::sync::Arc;
use std::sync::atomic::AtomicBool;

use smallvec::{SmallVec, smallvec};

use super::buffer;
use super::core::{Axis, Core, Op, OpOrigin, Ptrs, Writeback};
use super::flags::{ItFlags, IterFlags, IterOperand, OpFlags, OpItFlags, identical, split_op_axis};
use super::nditer::State;
use crate::args::{Casting, Dims, MAXDIMS, Order, Strides, c_strides, checked_nbytes};
use crate::array::{NdArray, overlap, sized};
use crate::cast::equiv_types;
use crate::dtype::{ByteOrder, DType, ResultArg, can_cast_dtypes, result_type};
use crate::error::Result;
use crate::{bail, err};

/// Arguments of `NpyIter_AdvancedNew` besides the operands.
pub(super) struct Args<'a> {
    pub flags: IterFlags,
    pub order: Order,
    pub casting: Casting,
    /// One entry per operand.
    pub op_flags: &'a [OpFlags],
    /// Nothing, or one entry per operand.
    pub op_dtypes: &'a [Option<DType>],
    /// `oa_ndim` and `op_axes`.
    pub op_axes: Option<(usize, &'a [Option<&'a [i32]>])>,
    pub itershape: Option<&'a [isize]>,
    pub buffersize: isize,
}

impl Args<'_> {
    fn axes(&self, op: usize) -> Option<&[i32]> {
        self.op_axes.and_then(|(_, axes)| axes[op])
    }
    fn requested(&self, op: usize) -> Option<&DType> {
        self.op_dtypes.get(op).and_then(Option::as_ref)
    }
}

/// `NpyIter_AdvancedNew`
pub(super) fn construct(
    operands: impl ExactSizeIterator<Item = IterOperand>,
    args: &Args,
) -> Result<Box<State>> {
    let nop = operands.len();
    check_op_axes(args)?;
    let mut flags = check_global_flags(args.flags)?;
    flags.insert(ItFlags::IDENTPERM);

    // NumPy checks the operands after it has looked at their dimensions, which cannot fail.
    let (ops, mask) = prepare_operands(operands, args)?;
    let ndim = match args.op_axes {
        Some((ndim, _)) => ndim,
        None => ops.iter().filter_map(|op| op.array.as_ref()).map(NdArray::ndim).max().unwrap_or(0),
    };
    let row = nop + 1;
    let mut ptrs: Ptrs = ops
        .iter()
        .map(|op| op.array.as_ref().map_or(std::ptr::null_mut(), NdArray::data_ptr))
        .collect();
    ptrs.push(std::ptr::null_mut());
    let rows = ndim.max(1);
    let core = Core {
        flags,
        ndim,
        mask,
        size: 1,
        start: 0,
        end: 1,
        index: 0,
        perm: (0..ndim as i8).collect(),
        axes: smallvec![Axis { len: 1, index: 0 }; rows],
        strides: smallvec![0; rows * row],
        ops,
        user_ptrs: Ptrs::from_slice(&ptrs),
        reset_ptrs: Ptrs::from_slice(&ptrs),
        ptrs,
        base_offsets: smallvec![0; row],
        buffers: None,
    };
    State::construct(core, |core| complete(core, args))
}

/// What needs the operands.
fn complete(core: &mut Core, args: &Args) -> Result<()> {
    core.fill_axes(args)?;
    core.find_index_strides(args.flags);
    core.apply_order(args.order);

    let missing = |op: &Op| op.array.is_none();
    if !core.flags.contains(ItFlags::FORCEDORDER) {
        core.sort_axes();
        // An array that is allocated has its elements in the order of the iteration. If that
        // went backwards, so would the array.
        if !args.flags.contains(IterFlags::DONT_NEGATE_STRIDES) && !core.ops.iter().any(missing) {
            core.flip_negative_strides();
        }
    }
    let common = args.flags.contains(IterFlags::COMMON_DTYPE);
    if common || core.ops.iter().any(|op| op.dtype.is_none()) {
        let dtype = common_dtype(&core.ops, args, !common)?;
        for op in &mut core.ops {
            if common || op.dtype.is_none() {
                op.dtype = Some(dtype.clone());
            }
        }
    }
    check_casting(&mut core.ops, args.casting)?;
    core.allocate_arrays(args)?;
    core.fill_voids()?;
    if core.ndim > 1 && !core.flags.contains(ItFlags::HASMULTIINDEX) {
        core.coalesce();
    }
    if core.flags.contains(ItFlags::BUFFER) {
        buffer::plan(core, args.buffersize);
        buffer::find_casts(core)?;
        if !core.flags.contains(ItFlags::DELAYBUF) {
            core.allocate_buffers()?;
            core.fill_buffers(None)?;
        }
    } else {
        let external = core.flags.contains(ItFlags::EXLOOP);
        if core.size == if external { core.axes[0].len } else { 1 } {
            core.flags.insert(ItFlags::ONEITERATION);
        }
        core.user_ptrs.copy_from_slice(&core.ptrs);
    }
    Ok(())
}

/// `npyiter_check_global_flags`
fn check_global_flags(flags: IterFlags) -> Result<ItFlags> {
    if flags.bits() & 0xffff_0000 != 0 {
        bail!(Value, "A per-operand flag was passed as a global flag to the iterator constructor");
    }
    let mut out = ItFlags::empty();
    let index = flags & (IterFlags::C_INDEX | IterFlags::F_INDEX);
    if index == IterFlags::C_INDEX | IterFlags::F_INDEX {
        bail!(Value, "Iterator flags C_INDEX and F_INDEX cannot both be specified");
    }
    out.set(ItFlags::HASINDEX, !index.is_empty());
    out.set(ItFlags::HASMULTIINDEX, flags.contains(IterFlags::MULTI_INDEX));
    if flags.contains(IterFlags::EXTERNAL_LOOP) {
        if !out.is_empty() {
            bail!(
                Value,
                "Iterator flag EXTERNAL_LOOP cannot be used \
                 if an index or multi-index is being tracked"
            );
        }
        out |= ItFlags::EXLOOP;
    }
    if flags.contains(IterFlags::RANGED) {
        out |= ItFlags::RANGE;
        if flags.contains(IterFlags::EXTERNAL_LOOP) && !flags.contains(IterFlags::BUFFERED) {
            bail!(
                Value,
                "Iterator flag RANGED cannot be used with \
                 the flag EXTERNAL_LOOP unless BUFFERED is also enabled"
            );
        }
    }
    if flags.contains(IterFlags::BUFFERED) {
        out |= ItFlags::BUFFER;
        out.set(ItFlags::GROWINNER, flags.contains(IterFlags::GROWINNER));
        out.set(ItFlags::DELAYBUF, flags.contains(IterFlags::DELAY_BUFALLOC));
    }
    Ok(out)
}

/// `npyiter_check_op_axes`
fn check_op_axes(args: &Args) -> Result<()> {
    let Some((ndim, op_axes)) = args.op_axes else { return Ok(()) };
    if ndim > MAXDIMS {
        bail!(
            Value,
            "Cannot construct an iterator with more than {MAXDIMS} dimensions \
             ({ndim} were requested for op_axes)"
        );
    }
    for (op, axes) in op_axes.iter().enumerate() {
        let mut seen = 0u64;
        for &axis in axes.iter().copied().flatten() {
            let (i, _) = split_op_axis(axis);
            if i < 0 {
                continue;
            }
            if i as usize >= MAXDIMS {
                bail!(
                    Value,
                    "The 'op_axes' provided to the iterator constructor for operand {op} \
                     contained invalid values {i}"
                );
            }
            if seen & 1 << i != 0 {
                bail!(
                    Value,
                    "The 'op_axes' provided to the iterator constructor for operand {op} \
                     contained duplicate value {i}"
                );
            }
            seen |= 1 << i;
        }
    }
    Ok(())
}

/// `npyiter_check_per_op_flags`
fn check_op_flags(flags: OpFlags) -> Result<OpItFlags> {
    if flags.bits() & 0xffff != 0 {
        bail!(
            Value,
            "A global iterator flag was passed as a per-operand flag to the iterator constructor"
        );
    }
    let access = OpFlags::READONLY | OpFlags::READWRITE | OpFlags::WRITEONLY;
    let access = flags & access;
    let mut out = if access == OpFlags::READONLY {
        OpItFlags::READ
    } else if access == OpFlags::READWRITE {
        OpItFlags::READ | OpItFlags::WRITE
    } else if access == OpFlags::WRITEONLY {
        OpItFlags::WRITE
    } else if access.is_empty() {
        bail!(
            Value,
            "None of the iterator flags READWRITE, READONLY, or WRITEONLY were \
             specified for an operand"
        )
    } else {
        bail!(
            Value,
            "Only one of the iterator flags READWRITE, READONLY, and WRITEONLY may be \
             specified for an operand"
        )
    };
    let copies = flags & (OpFlags::COPY | OpFlags::UPDATEIFCOPY);
    if out.contains(OpItFlags::WRITE) && copies == OpFlags::COPY {
        bail!(
            Value,
            "If an iterator operand is writeable, must use the flag UPDATEIFCOPY instead of COPY"
        );
    }
    if flags.contains(OpFlags::WRITEMASKED) {
        if !out.contains(OpItFlags::WRITE) {
            bail!(
                Value,
                "The iterator flag WRITEMASKED may only be used with READWRITE or WRITEONLY"
            );
        }
        if flags.contains(OpFlags::ARRAYMASK) {
            bail!(Value, "The iterator flag WRITEMASKED may not be used together with ARRAYMASK");
        }
        out |= OpItFlags::WRITEMASKED;
    }
    if flags.contains(OpFlags::VIRTUAL) {
        if !flags.contains(OpFlags::READWRITE) {
            bail!(Value, "The iterator flag VIRTUAL should be be used together with READWRITE");
        }
        out |= OpItFlags::VIRTUAL;
    }
    out.set(OpItFlags::CONTIG, flags.contains(OpFlags::CONTIG));
    Ok(out)
}

/// `npyiter_prepare_operands`
fn prepare_operands(
    operands: impl ExactSizeIterator<Item = IterOperand>,
    args: &Args,
) -> Result<(SmallVec<[Op; 2]>, Option<usize>)> {
    let mut ops = SmallVec::with_capacity(operands.len());
    let (mut mask, mut any_masked) = (None, false);
    for (i, operand) in operands.enumerate() {
        let op_flags = args.op_flags[i];
        let flags = check_op_flags(op_flags)?;
        if op_flags.contains(OpFlags::ARRAYMASK) {
            if mask.is_some() {
                bail!(Value, "Only one iterator operand may receive an ARRAYMASK flag");
            }
            mask = Some(i);
        }
        any_masked |= op_flags.contains(OpFlags::WRITEMASKED);
        ops.push(prepare_operand(operand, args.requested(i), args.flags, op_flags, flags)?);
    }
    if any_masked && mask.is_none() {
        bail!(
            Value,
            "An iterator operand was flagged as WRITEMASKED, \
             but no ARRAYMASK operand was given to supply the mask"
        );
    }
    if !any_masked && mask.is_some() {
        bail!(
            Value,
            "An iterator operand was flagged as the ARRAYMASK, \
             but no WRITEMASKED operands were given to use the mask"
        );
    }
    Ok((ops, mask))
}

/// `npyiter_prepare_one_operand`
fn prepare_operand(
    IterOperand { array, identity }: IterOperand,
    requested: Option<&DType>,
    global: IterFlags,
    op_flags: OpFlags,
    mut flags: OpItFlags,
) -> Result<Op> {
    let Some(array) = array else {
        if !op_flags.intersects(OpFlags::ALLOCATE | OpFlags::VIRTUAL) {
            bail!(
                Value,
                "Iterator operand was NULL, but neither the \
                 ALLOCATE nor the VIRTUAL flag was specified"
            );
        }
        let mut dtype = None;
        if op_flags.contains(OpFlags::ALLOCATE) {
            if !flags.contains(OpItFlags::WRITE) {
                bail!(
                    Value,
                    "Automatic allocation was requested for an iterator \
                     operand, but it wasn't flagged for writing"
                );
            }
            // The caller has to initialise it before the buffers are filled.
            let buffering = global & (IterFlags::BUFFERED | IterFlags::DELAY_BUFALLOC);
            if buffering == IterFlags::BUFFERED && flags.contains(OpItFlags::READ) {
                bail!(
                    Value,
                    "Automatic allocation was requested for an iterator \
                     operand, and it was flagged as readable, but \
                     buffering  without delayed allocation was enabled"
                );
            }
            dtype = requested.cloned();
        }
        if op_flags.contains(OpFlags::ARRAYMASK) && dtype.is_none() {
            dtype = Some(DType::BOOL);
        }
        let origin = OpOrigin::Allocated;
        return Ok(Op {
            array: None,
            identity,
            dtype,
            flags,
            origin,
            writeback: None,
            element: None,
        });
    };
    if op_flags.contains(OpFlags::VIRTUAL) {
        bail!(Value, "Iterator operand flag VIRTUAL was specified, but the operand was not NULL");
    }
    if flags.contains(OpItFlags::WRITE) {
        array.require_writeable("operand array with iterator write flag set")?;
    }
    if !global.contains(IterFlags::ZEROSIZE_OK) && array.size() == 0 {
        bail!(Value, "Iteration of zero-sized operands is not enabled");
    }
    let mut dtype = match requested {
        Some(dtype) if !dtype.is_same(array.dtype()) => array.adapted(dtype)?,
        _ => array.dtype().clone(),
    };
    if !global.contains(IterFlags::REFS_OK)
        && (array.dtype().is_refcounted() || dtype.is_refcounted())
    {
        bail!(
            Type,
            "Iterator operand or requested dtype holds \
             references, but the NPY_ITER_REFS_OK flag was not enabled"
        );
    }
    if op_flags.contains(OpFlags::NBO) && dtype.byteorder() == ByteOrder::Swapped {
        dtype = dtype.with_byteorder(ByteOrder::Native);
        flags |= OpItFlags::CAST;
    }
    if op_flags.contains(OpFlags::ALIGNED) && !array.is_aligned() {
        flags |= OpItFlags::CAST;
    }
    let origin = OpOrigin::Given;
    Ok(Op {
        array: Some(array),
        identity,
        dtype: Some(dtype),
        flags,
        origin,
        writeback: None,
        element: None,
    })
}

/// A shape in an error message (`convert_shape_to_string`). Negative lengths stand for new
/// axes, which are left out at the start.
fn shape_text(shape: &[isize]) -> String {
    let skipped = shape.iter().take_while(|&&n| n < 0).count();
    let mut out = String::from("(");
    for (i, n) in shape[skipped..].iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if *n < 0 {
            out.push_str("newaxis");
        } else {
            out.push_str(&n.to_string());
        }
    }
    // Skipped axes count here.
    out.push_str(if shape.len() == 1 && skipped == 0 { ",)" } else { ")" });
    out
}

fn signed(shape: &[usize]) -> SmallVec<[isize; 4]> {
    shape.iter().map(|&n| n as isize).collect()
}

/// Shape of an operand after `op_axes` for error messages.
fn remapped(shape: &[usize], axes: impl Iterator<Item = i32>) -> String {
    let lens = axes.map(|i| usize::try_from(i).ok().and_then(|i| shape.get(i)));
    shape_text(&lens.map(|n| n.map_or(-1, |&n| n as isize)).collect::<SmallVec<[isize; 4]>>())
}

impl Core {
    /// `npyiter_fill_axisdata`
    fn fill_axes(&mut self, args: &Args) -> Result<()> {
        let ndim = self.ndim;
        let mut shape: SmallVec<[isize; 4]> = match args.itershape {
            Some(shape) => shape.iter().map(|&n| if n < 0 { 1 } else { n }).collect(),
            None => smallvec![1; ndim],
        };
        for (i, op) in self.ops.iter().enumerate() {
            let Some(array) = &op.array else { continue };
            let lens = array.shape();
            let mut combine = |to: usize, n: usize| {
                if shape[to] == 1 {
                    shape[to] = n as isize;
                } else if shape[to] != n as isize && n != 1 {
                    return Err(broadcast_error(&self.ops, args));
                }
                Ok(())
            };
            match args.axes(i) {
                None => {
                    if lens.len() > ndim {
                        bail!(
                            Value,
                            "input operand has more dimensions than allowed \
                             by the axis remapping"
                        );
                    }
                    for (k, &n) in lens.iter().enumerate() {
                        combine(k + ndim - lens.len(), n)?;
                    }
                }
                Some(axes) => {
                    for (k, &axis) in axes.iter().enumerate() {
                        let (axis, _) = split_op_axis(axis);
                        if axis < 0 {
                            continue;
                        }
                        let Some(&n) = lens.get(axis as usize) else {
                            bail!(
                                Value,
                                "Iterator input op_axes[{i}][{}] (=={axis}) \
                                 is not a valid axis of op[{i}], which \
                                 has {} dimensions ",
                                ndim - k - 1,
                                lens.len()
                            );
                        };
                        combine(k, n)?;
                    }
                }
            }
        }
        if let Some(wanted) = args.itershape
            && wanted.iter().zip(&shape).any(|(&w, &n)| w == 1 && n != 1)
        {
            return Err(broadcast_error(&self.ops, args));
        }

        let row = self.row();
        for d in 0..ndim {
            let len = shape[ndim - d - 1];
            self.axes[d].len = len;
            for i in 0..self.ops.len() {
                let array = self.ops[i].array.as_ref();
                let no_broadcast = args.op_flags[i].contains(OpFlags::NO_BROADCAST);
                let stride = match args.axes(i) {
                    None => {
                        let Some(array) = array else { continue };
                        match array.ndim().checked_sub(d + 1) {
                            Some(axis) if len != 1 && array.shape()[axis] != 1 => {
                                array.strides()[axis]
                            }
                            axis => {
                                if no_broadcast && (len != 1 || axis.is_none()) {
                                    return Err(not_broadcastable(array, args, i, &shape));
                                }
                                if len != 1 {
                                    self.require_reduce_ok(i, args.flags, d as i32)?;
                                }
                                0
                            }
                        }
                    }
                    Some(axes) => {
                        let (axis, reduces) = split_op_axis(axes[ndim - d - 1]);
                        if reduces {
                            // -1 stands for an axis that the operand does not have.
                            let len = usize::try_from(axis)
                                .ok()
                                .and_then(|axis| array.map(|a| a.shape()[axis]));
                            if let Some(len) = len.filter(|&len| len != 1) {
                                bail!(
                                    Value,
                                    "operand was set up as a reduction along axis \
                                     {axis}, but the length of the axis is {len} \
                                     (it has to be 1)"
                                );
                            }
                            self.flags |= ItFlags::REDUCE;
                            self.ops[i].flags |= OpItFlags::REDUCE;
                            0
                        } else if len == 1 {
                            0
                        } else if axis < 0 {
                            self.require_reduce_ok(i, args.flags, axis)?;
                            0
                        } else {
                            match array {
                                // The stride is known when it is allocated.
                                None => 0,
                                Some(array) if array.shape()[axis as usize] == 1 => {
                                    if no_broadcast {
                                        return Err(not_broadcastable(array, args, i, &shape));
                                    }
                                    self.require_reduce_ok(i, args.flags, axis)?;
                                    0
                                }
                                Some(array) => array.strides()[axis as usize],
                            }
                        }
                    }
                };
                self.strides[d * row + i] = stride;
            }
        }

        let size = shape.iter().try_fold(1isize, |size, &n| size.checked_mul(n));
        self.size = match size {
            Some(size) => size,
            // Axes may still be removed, so the check waits until then.
            None if self.flags.contains(ItFlags::HASMULTIINDEX)
                && !self.flags.intersects(ItFlags::HASINDEX | ItFlags::BUFFER) =>
            {
                -1
            }
            None => bail!(Value, "iterator is too large"),
        };
        (self.start, self.end) = (0, self.size);
        Ok(())
    }

    /// An operand is broadcast: if it is written, that must be allowed
    /// (`npyiter_check_reduce_ok_and_set_flags`).
    fn require_reduce_ok(&mut self, op: usize, flags: IterFlags, dim: i32) -> Result<()> {
        if !self.ops[op].flags.contains(OpItFlags::WRITE) {
            return Ok(());
        }
        if !flags.contains(IterFlags::REDUCE_OK) {
            bail!(
                Value,
                "output operand requires a reduction along dimension {dim}, \
                 but the reduction is not enabled. The dimension size of 1 \
                 does not match the expected output shape."
            );
        }
        if !self.ops[op].flags.contains(OpItFlags::READ) {
            bail!(
                Value,
                "output operand requires a reduction, but is flagged as write-only, not read-write"
            );
        }
        // An element may be written where the mask is true, and a later step of the
        // reduction of the mask could forbid that.
        if self.mask == Some(op) {
            bail!(
                Value,
                "output operand requires a reduction, but is flagged as \
                 the ARRAYMASK operand which is not permitted to be the \
                 result of a reduction"
            );
        }
        self.flags |= ItFlags::REDUCE;
        self.ops[op].flags |= OpItFlags::REDUCE;
        Ok(())
    }

    /// `npyiter_compute_index_strides`
    fn find_index_strides(&mut self, flags: IterFlags) {
        if self.size == 1 || !self.flags.contains(ItFlags::HASINDEX) {
            return;
        }
        let (row, nop) = (self.row(), self.nop());
        let mut stride = 1isize;
        for k in 0..self.ndim {
            let d = if flags.contains(IterFlags::C_INDEX) { k } else { self.ndim - 1 - k };
            let len = self.axes[d].len;
            self.strides[d * row + nop] = if len == 1 { 0 } else { stride };
            stride = stride.wrapping_mul(len);
        }
    }

    /// `npyiter_apply_forced_iteration_order`
    fn apply_order(&mut self, order: Order) {
        let fortran = match order {
            Order::K => return,
            Order::C => false,
            Order::F => true,
            Order::A => {
                self.ops.iter().filter_map(|op| op.array.as_ref()).all(NdArray::is_f_contiguous)
            }
        };
        self.flags |= ItFlags::FORCEDORDER;
        if fortran && self.ndim > 1 {
            let order: SmallVec<[usize; 4]> = (0..self.ndim).rev().collect();
            self.permute(&order);
        }
    }

    /// Axis `i` becomes the one that was number `order[i]`.
    fn permute(&mut self, order: &[usize]) {
        let row = self.row();
        let (axes, strides) = (self.axes.clone(), self.strides.clone());
        for (to, &from) in order.iter().enumerate() {
            self.axes[to] = axes[from];
            self.strides[to * row..(to + 1) * row]
                .copy_from_slice(&strides[from * row..(from + 1) * row]);
            self.perm[to] = from as i8;
        }
        self.flags.remove(ItFlags::IDENTPERM);
    }

    /// Sort the axes from the smallest to the largest stride
    /// (`npyiter_find_best_axis_ordering`).
    fn sort_axes(&mut self) {
        let nop = self.nop();
        let mut order: SmallVec<[usize; 4]> = (0..self.ndim).collect();
        let mut permuted = false;
        // An insertion sort, because operands that disagree make the comparison
        // intransitive, and the result depends on the algorithm.
        for i in 1..self.ndim {
            let axis = order[i];
            let mut to = i;
            for j in (0..i).rev() {
                let (mine, others) = (self.axis_strides(axis), self.axis_strides(order[j]));
                let mut swap = None;
                for (s0, s1) in mine[..nop].iter().zip(others) {
                    if *s0 != 0 && *s1 != 0 {
                        if s1.unsigned_abs() <= s0.unsigned_abs() {
                            // C order wins if there are different answers.
                            swap = Some(false);
                        } else if swap.is_none() {
                            swap = Some(true);
                        }
                    }
                }
                match swap {
                    Some(true) => to = j,
                    Some(false) => break,
                    None => {}
                }
            }
            if to != i {
                order.copy_within(to..i, to + 1);
                order[to] = axis;
                permuted = true;
            }
        }
        if permuted {
            self.permute(&order);
        }
    }

    /// Go through axes the other way round if no operand has a positive stride there
    /// (`npyiter_flip_negative_strides`).
    fn flip_negative_strides(&mut self) {
        let (row, nop) = (self.row(), self.nop());
        let mut any_flipped = false;
        for d in 0..self.ndim {
            let strides = &mut self.strides[d * row..(d + 1) * row];
            if strides[..nop].iter().any(|&s| s > 0) || strides[..nop].iter().all(|&s| s == 0) {
                continue;
            }
            for (s, offset) in strides.iter_mut().zip(&mut self.base_offsets) {
                *offset = offset.wrapping_add((self.axes[d].len - 1).wrapping_mul(*s));
                *s = s.wrapping_neg();
            }
            self.perm[d] = -1 - self.perm[d];
            any_flipped = true;
        }
        if any_flipped {
            for ((reset, p), offset) in
                self.reset_ptrs.iter_mut().zip(&mut self.ptrs).zip(&self.base_offsets)
            {
                *reset = reset.wrapping_offset(*offset);
                *p = *reset;
            }
            self.flags.insert(ItFlags::NEGPERM);
            self.flags.remove(ItFlags::IDENTPERM);
        }
    }

    /// Use the elements of another array for an operand (`npyiter_replace_axisdata`).
    /// Strides of zero for axes that the operand does not have remain.
    fn replace_array(&mut self, op: usize, array: NdArray, ndim: usize, op_axes: Option<&[i32]>) {
        let row = self.row();
        let mut offset = 0isize;
        for d in 0..self.ndim {
            let (axis, backwards) = match op_axes {
                Some(axes) => {
                    let (axis, backwards) = self.original_axis(d, self.ndim);
                    (split_op_axis(axes[axis as usize]).0 as isize, backwards)
                }
                None => self.original_axis(d, ndim),
            };
            if axis < 0 || array.shape()[axis as usize] == 1 {
                continue;
            }
            let (len, stride) = (array.shape()[axis as usize], array.strides()[axis as usize]);
            self.strides[d * row + op] = if backwards {
                offset = offset.wrapping_add(stride.wrapping_mul(len as isize - 1));
                -stride
            } else {
                stride
            };
        }
        let ptr = array.data_ptr().wrapping_offset(offset);
        self.reset_ptrs[op] = ptr;
        self.ptrs[op] = ptr;
        self.base_offsets[op] = offset;
        self.ops[op].array = Some(array);
        self.ops[op].flags.remove(OpItFlags::CAST);
    }

    /// Allocate an array with the elements in the order of the iteration
    /// (`npyiter_new_temp_array`), of the given shape or that of the iterator.
    fn new_array(
        &self,
        op_axes: Option<&[i32]>,
        ndim: usize,
        shape: Option<&[usize]>,
        dtype: &DType,
    ) -> Result<NdArray> {
        const UNSET: isize = isize::MAX;
        let itemsize = dtype.itemsize() as isize;
        let mut strides: SmallVec<[isize; 4]> = smallvec![UNSET; ndim];
        let mut new_shape: Dims = shape.map_or_else(|| smallvec![0; ndim], Dims::from_slice);
        let mut stride = itemsize;
        let mut used = 0;
        for d in 0..self.ndim {
            let (axis, reduces) = match op_axes {
                Some(axes) => split_op_axis(axes[self.original_axis(d, self.ndim).0 as usize]),
                None => (self.original_axis(d, ndim).0 as i32, false),
            };
            if axis < 0 {
                continue;
            }
            let axis = axis as usize;
            used += 1;
            if shape.is_none() {
                if axis >= self.ndim {
                    bail!(
                        Value,
                        "automatically allocated output array \
                         specified with an inconsistent axis mapping; \
                         the axis mapping cannot include dimension {axis} \
                         which is too large for the iterator dimension of {}.",
                        self.ndim
                    );
                }
                new_shape[axis] = if reduces { 1 } else { self.axes[d].len as usize };
            }
            strides[axis] = stride;
            stride = stride.wrapping_mul(new_shape[axis] as isize);
        }
        if shape.is_none() {
            new_shape.truncate(used);
            strides.truncate(used);
            if let Some(i) = strides.iter().position(|&s| s == UNSET) {
                bail!(
                    Value,
                    "automatically allocated output array \
                     specified with an inconsistent axis mapping; \
                     the axis mapping is missing an entry for dimension {i}."
                );
            }
        } else if used < ndim {
            // The iterator does not know these axes. They are the innermost ones, which is good
            // for nested loops.
            let mut factor = 1isize;
            let mut inner = strides.clone();
            for i in (0..ndim).rev() {
                if strides[i] == UNSET {
                    inner[i] = factor.wrapping_mul(itemsize);
                    factor = factor.wrapping_mul(new_shape[i] as isize);
                }
            }
            for (s, inner) in strides.iter_mut().zip(inner) {
                *s = if *s == UNSET { inner } else { s.wrapping_mul(factor) };
            }
        }
        checked_nbytes(&new_shape, dtype.itemsize())?;
        let mut strides = Strides::from_slice(&strides);
        // A subarray dtype adds its dimensions. They are ignored by the iterator, because
        // it has settled the strides already.
        let mut dtype = sized(dtype);
        while let Some((base, sub)) = dtype.subarray_parts() {
            strides.extend(c_strides(sub, base.itemsize()));
            new_shape.extend(sub.iter().copied());
            if new_shape.len() > MAXDIMS {
                bail!(Value, "number of dimensions must be within [0, {MAXDIMS}]");
            }
            dtype = base.clone();
        }
        // NumPy does not initialise the elements. Values that are read before they are
        // written are not worth undefined behaviour.
        NdArray::allocate(new_shape, dtype, strides, true)
    }

    /// `npyiter_allocate_arrays`
    fn allocate_arrays(&mut self, args: &Args) -> Result<()> {
        if args.flags.contains(IterFlags::COPY_IF_OVERLAP) {
            self.find_overlaps(args.op_flags);
        }
        let mut masked_reduction = false;
        for i in 0..self.nop() {
            let op_flags = args.op_flags[i];
            let flags = self.ops[i].flags;
            masked_reduction |= flags.contains(OpItFlags::WRITEMASKED | OpItFlags::REDUCE);
            let cast = flags.contains(OpItFlags::CAST);
            let read_only = !flags.contains(OpItFlags::WRITE);
            let copies = op_flags.intersects(OpFlags::COPY | OpFlags::UPDATEIFCOPY);
            let dtype = self.ops[i].dtype().clone();
            match &self.ops[i].array {
                None => {
                    let new = self.new_array(args.axes(i), self.ndim, None, &dtype)?;
                    self.replace_array(i, new, self.ndim, args.axes(i));
                }
                // A single element that is only read needs no permission to be copied.
                Some(old) if cast && read_only && old.ndim() == 0 => {
                    let new = self.new_array(None, 0, Some(&[]), &dtype)?;
                    new.assign(old)?;
                    self.ops[i].origin = OpOrigin::Copied;
                    self.replace_array(i, new, 0, None);
                }
                Some(old) if cast && copies || flags.contains(OpItFlags::FORCECOPY) => {
                    let (old, ndim) = (old.clone(), old.ndim());
                    let new = self.new_array(args.axes(i), ndim, Some(old.shape()), &dtype)?;
                    if flags.contains(OpItFlags::READ) {
                        new.assign(&old)?;
                    }
                    if !read_only {
                        let target =
                            IterOperand { array: Some(old), identity: self.ops[i].identity };
                        self.lock_base(&target)?;
                        let done = AtomicBool::new(false);
                        self.ops[i].writeback = Some(Arc::new(Writeback { target, done }));
                    }
                    self.ops[i].origin = OpOrigin::Copied;
                    self.replace_array(i, new, ndim, args.axes(i));
                }
                Some(_) if cast && !self.flags.contains(ItFlags::BUFFER) => bail!(
                    Type,
                    "Iterator operand required copying or buffering, \
                     but neither copying nor buffering was enabled"
                ),
                Some(_) => {}
            }
            // As in NumPy only the innermost axis counts, before axes are merged.
            if flags.contains(OpItFlags::CONTIG) && self.stride(0, i) != dtype.itemsize() as isize {
                self.ops[i].flags |= OpItFlags::CAST;
                if !self.flags.contains(ItFlags::BUFFER) {
                    bail!(
                        Type,
                        "Iterator operand required buffering, \
                         to be contiguous as requested, but buffering is not enabled"
                    );
                }
            }
        }
        let Some(mask) = self.mask.filter(|_| masked_reduction) else { return Ok(()) };
        for i in 0..self.nop() {
            if self.ops[i].flags.contains(OpItFlags::WRITEMASKED | OpItFlags::REDUCE)
                && (0..self.ndim).any(|d| self.stride(d, mask) != 0 && self.stride(d, i) == 0)
            {
                bail!(
                    Value,
                    "Iterator reduction operand is WRITEMASKED, \
                     but also broadcasts to multiple mask values. \
                     There can be only one mask value per WRITEMASKED element."
                );
            }
        }
        Ok(())
    }

    /// NumPy makes an array read-only until its temporary copy is written back, so that there
    /// cannot be a second one. Here that can only be seen in the same array as another operand.
    fn lock_base(&mut self, given: &IterOperand) -> Result<()> {
        if self.ops.iter().filter_map(|op| op.writeback.as_ref()).any(|w| w.target.is_same(given)) {
            bail!(Value, "WRITEBACKIFCOPY base is read-only");
        }
        for op in &mut self.ops {
            match &mut op.array {
                Some(a) if op.origin == OpOrigin::Given && given.is_array(a, op.identity) => {
                    a.set_flags(Some(false), None, None)?;
                }
                _ => {}
            }
        }
        Ok(())
    }

    /// Mark the written operands that share memory with one that is read.
    fn find_overlaps(&mut self, op_flags: &[OpFlags]) {
        let elementwise = |i: usize| op_flags[i].contains(OpFlags::OVERLAP_ASSUME_ELEMENTWISE);
        for i in 0..self.nop() {
            let op = &self.ops[i];
            let Some(a) = op.array.as_ref().filter(|_| op.flags.contains(OpItFlags::WRITE)) else {
                continue;
            };
            let overlaps = self.ops.iter().enumerate().any(|(j, other)| {
                let Some(b) = &other.array else { return false };
                i != j
                    && other.flags & (OpItFlags::READ | OpItFlags::FORCECOPY) == OpItFlags::READ
                    // Elements that are visited at the same time do not matter, unless there are
                    // several visits.
                    && !(elementwise(i)
                        && elementwise(j)
                        && identical(a, b)
                        && overlap::solve_may_have_internal_overlap(a, 1) == overlap::Overlap::No)
                    && overlap::arrays_overlap(a, b)
            });
            if overlaps {
                self.ops[i].flags |= OpItFlags::FORCECOPY;
            }
        }
    }
}

/// `npyiter_get_common_dtype`. Without `COMMON_DTYPE` only operands that are read count.
fn common_dtype(ops: &[Op], args: &Args, only_inputs: bool) -> Result<DType> {
    let mut arrays: SmallVec<[&DType; 4]> = SmallVec::new();
    let mut dtypes: SmallVec<[&DType; 4]> = SmallVec::new();
    for (i, op) in ops.iter().enumerate() {
        let Some(dtype) = &op.dtype else { continue };
        if only_inputs && !op.flags.contains(OpItFlags::READ) {
            continue;
        }
        match &op.array {
            Some(a) if a.ndim() == 0 && args.requested(i).is_none() => arrays.push(a.dtype()),
            _ => dtypes.push(dtype),
        }
    }
    if arrays.is_empty()
        && let Some((first, rest)) = dtypes.split_first()
        && rest.iter().all(|d| d.is_same(first))
    {
        return Ok(if rest.is_empty() || first.byteorder() != ByteOrder::Swapped {
            (*first).clone()
        } else {
            first.with_byteorder(ByteOrder::Native)
        });
    }
    if arrays.is_empty() && dtypes.is_empty() {
        bail!(Type, "no arrays or types available to calculate result type");
    }
    let arrays = arrays.into_iter().map(|d| ResultArg::Array(d.clone()));
    result_type(arrays.chain(dtypes.into_iter().map(|d| ResultArg::DType(d.clone()))))
}

/// `npyiter_check_casting`
fn check_casting(ops: &mut [Op], casting: Casting) -> Result<()> {
    for (i, op) in ops.iter_mut().enumerate() {
        let (Some(array), Some(to)) = (&op.array, &op.dtype) else { continue };
        let from = array.dtype();
        if equiv_types(from, to) {
            continue;
        }
        if op.flags.contains(OpItFlags::READ) && !can_cast_dtypes(from, to, casting) {
            bail!(
                Type,
                "Iterator operand {i} dtype could not be cast from \
                 {from:?} to {to:?} according to the rule '{casting}'"
            );
        }
        if op.flags.contains(OpItFlags::WRITE) && !can_cast_dtypes(to, from, casting) {
            bail!(
                Type,
                "Iterator requested dtype could not be cast from \
                 {to:?} to {from:?}, the operand {i} dtype, according to the rule '{casting}'"
            );
        }
        op.flags |= OpItFlags::CAST;
    }
    Ok(())
}

/// The shapes of the operands do not fit (`broadcast_error` in `npyiter_fill_axisdata`).
#[cold]
fn broadcast_error(ops: &[Op], args: &Args) -> crate::error::Error {
    let mut shapes = String::new();
    for (i, op) in ops.iter().enumerate() {
        let Some(array) = &op.array else { continue };
        shapes.push_str(&shape_text(&signed(array.shape())));
        if let Some(axes) = args.axes(i) {
            shapes.push_str("->");
            let axes = axes.iter().map(|&axis| split_op_axis(axis).0);
            shapes.push_str(&remapped(array.shape(), axes));
        }
        shapes.push(' ');
    }
    let what =
        if args.op_axes.is_some() { "remapped shapes [original->remapped]: " } else { "shapes " };
    match args.itershape {
        None => err!(Value, "operands could not be broadcast together with {what}{shapes}"),
        Some(shape) => err!(
            Value,
            "operands could not be broadcast together with {what}{shapes} and requested shape {}",
            shape_text(shape)
        ),
    }
}

/// An operand with `NO_BROADCAST` would have to be broadcast
/// (`operand_different_than_broadcast` in `npyiter_fill_axisdata`).
#[cold]
fn not_broadcastable(
    array: &NdArray,
    args: &Args,
    op: usize,
    shape: &[isize],
) -> crate::error::Error {
    let own = shape_text(&signed(array.shape()));
    let output = if args.op_flags[op].contains(OpFlags::READONLY) { "" } else { "output " };
    // NumPy lists the axes backwards.
    let remapped = args.axes(op).map_or_else(String::new, |axes| {
        format!(" [remapped to {}]", remapped(array.shape(), axes.iter().rev().copied()))
    });
    err!(
        Value,
        "non-broadcastable {output}operand with shape {own}{remapped} doesn't \
         match the broadcast shape {}",
        shape_text(shape)
    )
}
