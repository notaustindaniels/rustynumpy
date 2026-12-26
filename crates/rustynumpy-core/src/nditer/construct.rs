//! Building an iterator: checking the arguments, broadcasting the operands and
//! choosing their dtypes (`nditer_constr.c`).

use super::axes::split_op_axis;
use super::operands::{Backing, Operand};
use super::state::{ItFlags, OpItFlags, PerOp, State};
use super::{DiscoverDType, IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::dims::{Dims, MAXDIMS, shape_string};
use crate::dtype::{DType, OpType, adapt_to_array, can_cast_types, is_view_safe_cast, result_type};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::RawArray;

/// Flags below this bit belong to the whole iterator, those above to an operand.
const GLOBAL_FLAGS: u32 = 0x0000_ffff;

/// An operand's axis for each iterator axis, `None` for default broadcasting.
type OpAxes<'a> = Option<&'a [Option<&'a [i32]>]>;

impl NdIter {
    /// Builds an iterator over `ops` (`NpyIter_AdvancedNew`).
    ///
    /// # Safety
    /// * The arrays must be valid for the accesses their flags announce, from any
    ///   thread the iterator is used on, until the iterator and all its copies are
    ///   closed or dropped.
    /// * They must be readable now if a dtype was requested that leaves something
    ///   open, such as `'S'`.
    /// * Memory handed out by [`take_allocated`](Self::take_allocated) must stay
    ///   valid that long, too.
    pub unsafe fn new(
        ops: &[IterOperand],
        flags: IterFlags,
        order: Order,
        casting: Casting,
        options: IterOptions<'_>,
    ) -> Result<NdIter> {
        let nop = ops.len();
        if let Some(objects) = options.objects {
            assert_eq!(objects.len(), nop, "one object per operand");
        }
        check_op_axes(nop, &options)?;
        let itflags = check_global_flags(flags)?;
        let op_axes = options.op_axes;
        let ndim = options.oa_ndim.unwrap_or_else(|| {
            let ndim = |op: &IterOperand| op.array.as_ref().map_or(0, RawArray::ndim);
            ops.iter().map(ndim).fold(0, usize::max)
        });

        let mut iter = State::new(itflags, ndim, nop);
        // SAFETY: the caller vouches for the operands.
        let undecided = unsafe { iter.prepare_operands(ops, flags, options.discover_dtype)? };
        iter.fill_axes(ops, flags, op_axes, options.itershape)?;
        iter.compute_index_strides(flags);

        iter.apply_forced_order(order);
        let any_missing = iter.operands.iter().any(Option::is_none);
        if !iter.itflags.contains(ItFlags::FORCEDORDER) {
            iter.find_best_axis_order();
            // New arrays are laid out in the order of iteration, and that should
            // give them positive strides.
            if !any_missing && !flags.contains(IterFlags::DONT_NEGATE_STRIDES) {
                iter.flip_negative_strides();
            }
        }

        if flags.contains(IterFlags::COMMON_DTYPE) {
            let common = iter.common_dtype(ops, &undecided, false)?;
            iter.dtypes.fill(common);
        } else if !undecided.is_empty() {
            let common = iter.common_dtype(ops, &undecided, true)?;
            for iop in undecided {
                iter.dtypes[iop] = common.clone();
            }
        }
        iter.check_casting(casting)?;

        // SAFETY: the caller vouches for the operands.
        unsafe { iter.allocate_arrays(ops, flags, &options)? };
        if iter.ndim > 1 && !iter.itflags.contains(ItFlags::HASMULTIINDEX) {
            iter.coalesce_axes();
        }
        if op_axes.is_some() {
            iter.replace_empty_operands()?;
        }
        if iter.itflags.contains(ItFlags::BUFFER) {
            iter.find_buffering_setup(options.buffer_size, options.zero_buffers);
            iter.find_transfers()?;
            if !iter.itflags.contains(ItFlags::DELAYBUF) {
                iter.allocate_buffers()?;
                // SAFETY: the iterator is at its start.
                unsafe { iter.fill_buffers(false)? };
            }
        } else {
            let inner = if iter.itflags.contains(ItFlags::EXLOOP) {
                iter.axes.shape(0)
            } else {
                1
            };
            iter.itflags
                .set(ItFlags::ONEITERATION, iter.itersize == inner);
        }
        iter.choose_advance();
        Ok(NdIter { state: iter })
    }
}

impl State {
    /// Checks the operands in turn and finds their dtypes
    /// (`npyiter_prepare_operands`). Returns the operands whose dtypes depend on
    /// the others.
    ///
    /// # Safety
    /// As for [`NdIter::new`].
    unsafe fn prepare_operands(
        &mut self,
        ops: &[IterOperand],
        flags: IterFlags,
        discover: Option<&DiscoverDType<'_>>,
    ) -> Result<PerOp<usize>> {
        let mut undecided = PerOp::new();
        let mut any_masked = false;
        self.op_itflags.reserve_exact(self.nop);
        self.dtypes.reserve_exact(self.nop);
        self.operands.reserve_exact(self.nop);
        for (iop, op) in ops.iter().enumerate() {
            let mut itflags = check_op_flags(op.flags)?;
            if op.flags.contains(OpFlags::ARRAYMASK) {
                if self.maskop.is_some() {
                    return Err(Error::value(
                        "Only one iterator operand may receive an ARRAYMASK flag",
                    ));
                }
                self.maskop = Some(iop);
            }
            any_masked |= op.flags.contains(OpFlags::WRITEMASKED);
            // SAFETY: forwarded.
            let dtype = unsafe { prepare_operand(op, flags, discover, &mut itflags)? };
            self.dtypes.push(dtype.unwrap_or_else(|| {
                undecided.push(iop);
                DType::boolean()
            }));
            self.op_itflags.push(itflags);
            if let Some(array) = &op.array {
                self.reset_ptrs[iop] = array.data;
                self.data_ptrs[iop] = array.data;
            }
            self.operands.push(op.array.as_ref().map(|array| Operand {
                array: array.clone(),
                backing: Backing::Original,
                placeholder: None,
            }));
        }
        if any_masked && self.maskop.is_none() {
            return Err(Error::value(
                "An iterator operand was flagged as WRITEMASKED, but no ARRAYMASK operand was given to \
                 supply the mask",
            ));
        }
        if !any_masked && self.maskop.is_some() {
            return Err(Error::value(
                "An iterator operand was flagged as the ARRAYMASK, but no WRITEMASKED operands were \
                 given to use the mask",
            ));
        }
        Ok(undecided)
    }

    /// Broadcasts the operands and sets up the axes, in C order from the last to
    /// the first (`npyiter_fill_axisdata`).
    fn fill_axes(
        &mut self,
        ops: &[IterOperand],
        flags: IterFlags,
        op_axes: OpAxes<'_>,
        itershape: Option<&[isize]>,
    ) -> Result<()> {
        let ndim = self.ndim;
        let mut shape: Dims = match itershape {
            // Lengths that are not known are found out from the operands.
            Some(itershape) => itershape
                .iter()
                .map(|&dim| if dim < 0 { 1 } else { dim })
                .collect(),
            None => Dims::from_elem(1, ndim),
        };
        let axes_of = |iop: usize| op_axes.and_then(|op_axes| op_axes[iop]);

        for (iop, op) in ops.iter().enumerate() {
            let Some(array) = &op.array else { continue };
            // False if the lengths do not fit together.
            let broadcast = |to: &mut isize, dim: isize| {
                if *to == 1 {
                    *to = dim;
                }
                *to == dim || dim == 1
            };
            let fits = match axes_of(iop) {
                None => {
                    let Some(extra) = ndim.checked_sub(array.ndim()) else {
                        return Err(Error::value(
                            "input operand has more dimensions than allowed by the axis remapping",
                        ));
                    };
                    shape[extra..]
                        .iter_mut()
                        .zip(&array.shape)
                        .all(|(to, &dim)| broadcast(to, dim))
                }
                Some(axes) => {
                    let mut fits = true;
                    for (axis, to) in shape.iter_mut().enumerate() {
                        let (i, _) = split_op_axis(axes[axis]);
                        if i >= 0 && i as usize >= array.ndim() {
                            return Err(Error::value(format!(
                                "Iterator input op_axes[{iop}][{}] (=={i}) is not a valid axis of \
                                 op[{iop}], which has {} dimensions ",
                                ndim - axis - 1,
                                array.ndim()
                            )));
                        }
                        if i >= 0 && !broadcast(to, array.shape[i as usize]) {
                            fits = false;
                            break;
                        }
                    }
                    fits
                }
            };
            if !fits {
                return Err(broadcast_error(ops, op_axes, itershape));
            }
        }
        // A length of 1 that was asked for must not have been stretched.
        if let Some(itershape) = itershape
            && itershape
                .iter()
                .zip(&shape)
                .any(|(&asked, &got)| asked == 1 && got != 1)
        {
            return Err(broadcast_error(ops, op_axes, itershape.into()));
        }

        for axis in 0..ndim {
            let c_axis = ndim - 1 - axis;
            let len = shape[c_axis];
            self.axes.set_shape(axis, len);
            for (iop, op) in ops.iter().enumerate() {
                let stride = match (axes_of(iop), &op.array) {
                    (None, None) => 0,
                    (None, Some(array)) => match array.ndim().checked_sub(axis + 1) {
                        Some(_) if len == 1 => 0,
                        Some(i) if array.shape[i] == len => array.strides[i],
                        _ => {
                            check_broadcast(op, None, &shape)?;
                            if len != 1 {
                                self.allow_reduction(flags, iop, axis as isize)?;
                            }
                            0
                        }
                    },
                    (Some(axes), array) => match split_op_axis(axes[c_axis]) {
                        (i, true) => {
                            self.itflags |= ItFlags::REDUCE;
                            self.op_itflags[iop] |= OpItFlags::REDUCE;
                            if let Some(array) = array
                                && i >= 0
                                && array.shape[i as usize] != 1
                            {
                                return Err(Error::value(format!(
                                    "operand was set up as a reduction along axis {i}, but the length \
                                     of the axis is {} (it has to be 1)",
                                    array.shape[i as usize]
                                )));
                            }
                            0
                        }
                        // New axes are fine if there is only one element anyway.
                        _ if len == 1 => 0,
                        (i @ 0.., false) => match array {
                            // Known once the array is allocated.
                            None => 0,
                            Some(array) if array.shape[i as usize] == 1 => {
                                check_broadcast(op, Some(axes), &shape)?;
                                self.allow_reduction(flags, iop, i as isize)?;
                                0
                            }
                            Some(array) => array.strides[i as usize],
                        },
                        (i, false) => {
                            self.allow_reduction(flags, iop, i as isize)?;
                            0
                        }
                    },
                };
                self.axes.strides_mut(axis)[iop] = stride;
            }
        }

        // Too many elements are not a problem yet if axes can still be removed.
        let size = shape
            .iter()
            .try_fold(1isize, |size, &dim| size.checked_mul(dim));
        let may_shrink = ItFlags::HASMULTIINDEX;
        self.itersize = match size {
            Some(size) => size,
            None if self.itflags & (may_shrink | ItFlags::HASINDEX | ItFlags::BUFFER)
                == may_shrink =>
            {
                -1
            }
            None => return Err(too_large()),
        };
        self.iterstart = 0;
        self.iterend = self.itersize;
        Ok(())
    }

    /// Broadcasting an operand that is written makes it a reduction, which must
    /// have been allowed (`npyiter_check_reduce_ok_and_set_flags`).
    fn allow_reduction(&mut self, flags: IterFlags, iop: usize, axis: isize) -> Result<()> {
        if !self.op_itflags[iop].contains(OpItFlags::WRITE) {
            return Ok(());
        }
        if !flags.contains(IterFlags::REDUCE_OK) {
            return Err(Error::value(format!(
                "output operand requires a reduction along dimension {axis}, but the reduction is not \
                 enabled. The dimension size of 1 does not match the expected output shape."
            )));
        }
        if !self.op_itflags[iop].contains(OpItFlags::READ) {
            return Err(Error::value(
                "output operand requires a reduction, but is flagged as write-only, not read-write",
            ));
        }
        // An element could be written back while the mask is true, and the mask
        // become false afterwards.
        if self.maskop == Some(iop) {
            return Err(Error::value(
                "output operand requires a reduction, but is flagged as the ARRAYMASK operand which is \
                 not permitted to be the result of a reduction",
            ));
        }
        self.itflags |= ItFlags::REDUCE;
        self.op_itflags[iop] |= OpItFlags::REDUCE;
        Ok(())
    }

    /// Finds a dtype that all operands, or all that are read, can be converted to
    /// (`npyiter_get_common_dtype`).
    fn common_dtype(
        &self,
        ops: &[IterOperand],
        undecided: &[usize],
        only_inputs: bool,
    ) -> Result<DType> {
        // NumPy passes 0-d arrays separately, and they come last.
        let mut scalars: PerOp<&DType> = PerOp::new();
        let mut others: PerOp<&DType> = PerOp::new();
        for (iop, dtype) in self.dtypes.iter().enumerate() {
            if undecided.contains(&iop)
                || only_inputs && !self.op_itflags[iop].contains(OpItFlags::READ)
            {
                continue;
            }
            let is_scalar = ops[iop]
                .array
                .as_ref()
                .is_some_and(|array| array.ndim() == 0);
            if ops[iop].dtype.is_none() && is_scalar {
                scalars.push(dtype);
            } else {
                others.push(dtype);
            }
        }
        if scalars.is_empty()
            && let Some((&first, rest)) = others.split_first()
            && rest.iter().all(|dtype| dtype.ptr_eq(first))
        {
            return Ok(if first.is_swapped() && !rest.is_empty() {
                first.to_native()
            } else {
                first.clone()
            });
        }
        let all: PerOp<OpType> = others
            .into_iter()
            .chain(scalars)
            .map(|dtype| OpType::Concrete(dtype.clone()))
            .collect();
        result_type(&all)
    }

    /// Checks the conversions between the arrays' dtypes and the final ones, and
    /// marks operands that need one (`npyiter_check_casting`).
    fn check_casting(&mut self, casting: Casting) -> Result<()> {
        for iop in 0..self.nop {
            let to = &self.dtypes[iop];
            let Some(Operand {
                array: RawArray { dtype: from, .. },
                ..
            }) = &self.operands[iop]
            else {
                continue;
            };
            if from.ptr_eq(to) || is_view_safe_cast(from, to) {
                continue;
            }
            let itflags = self.op_itflags[iop];
            let rule = || match casting {
                Casting::SameValue => "<unknown>".to_owned(),
                casting => format!("'{casting}'"),
            };
            if itflags.contains(OpItFlags::READ) && !can_cast_types(from, to, casting) {
                return Err(input_cast_error(from, to, iop, &rule()));
            }
            if itflags.contains(OpItFlags::WRITE) && !can_cast_types(to, from, casting) {
                return Err(output_cast_error(to, from, iop, &rule()));
            }
            self.op_itflags[iop] |= OpItFlags::CAST;
        }
        Ok(())
    }
}

/// The error for an input with the dtype `from` that cannot be converted to `to`.
pub(crate) fn input_cast_error(from: &DType, to: &DType, iop: usize, rule: &str) -> Error {
    Error::type_(format!(
        "Iterator operand {iop} dtype could not be cast from {from:?} to {to:?} according to the \
         rule {rule}"
    ))
}

/// The error for an output whose dtype `to` nothing can be stored in that has the dtype `from`.
pub(crate) fn output_cast_error(from: &DType, to: &DType, iop: usize, rule: &str) -> Error {
    Error::type_(format!(
        "Iterator requested dtype could not be cast from {from:?} to {to:?}, the operand {iop} \
         dtype, according to the rule {rule}"
    ))
}

pub(super) fn too_large() -> Error {
    Error::value("iterator is too large")
}

/// `npyiter_check_op_axes`
fn check_op_axes(nop: usize, options: &IterOptions<'_>) -> Result<()> {
    let Some(ndim) = options.oa_ndim else {
        if options.op_axes.is_some() || options.itershape.is_some() {
            return Err(Error::value(
                "If 'op_axes' or 'itershape' is not NULL in the iterator constructor, 'oa_ndim' must \
                 be zero or greater",
            ));
        }
        return Ok(());
    };
    if ndim == 0 && options.op_axes.is_none() {
        return Err(Error::value(
            "Using `oa_ndim == 0` when `op_axes` is NULL. Use `oa_ndim == -1` or the MultiNew iterator \
             for NumPy <1.8 compatibility",
        ));
    }
    if ndim > MAXDIMS {
        return Err(Error::value(format!(
            "Cannot construct an iterator with more than {MAXDIMS} dimensions ({ndim} were requested \
             for op_axes)"
        )));
    }
    let Some(op_axes) = options.op_axes else {
        return Err(Error::value(
            "If 'oa_ndim' is zero or greater in the iterator constructor, then op_axes cannot be NULL",
        ));
    };
    // C callers cannot get these wrong in a way that would be noticed.
    if op_axes.len() != nop || op_axes.iter().flatten().any(|axes| axes.len() != ndim) {
        return Err(Error::value(
            "op_axes must have one entry per operand and iterator dimension",
        ));
    }
    if options
        .itershape
        .is_some_and(|itershape| itershape.len() != ndim)
    {
        return Err(Error::value(
            "'op_axes' and 'itershape' must have the same number of entries equal to the iterator ndim",
        ));
    }
    for (iop, axes) in op_axes.iter().enumerate() {
        let mut seen = 0u64;
        for &axis in axes.iter().copied().flatten() {
            let (i, _) = split_op_axis(axis);
            if i < 0 {
                continue;
            }
            let problem = if i as usize >= MAXDIMS {
                "invalid values"
            } else if seen & 1 << i != 0 {
                "duplicate value"
            } else {
                seen |= 1 << i;
                continue;
            };
            return Err(Error::value(format!(
                "The 'op_axes' provided to the iterator constructor for operand {iop} contained \
                 {problem} {i}"
            )));
        }
    }
    Ok(())
}

/// `npyiter_check_global_flags`
fn check_global_flags(flags: IterFlags) -> Result<ItFlags> {
    if flags.0 & !GLOBAL_FLAGS != 0 {
        return Err(Error::value(
            "A per-operand flag was passed as a global flag to the iterator constructor",
        ));
    }
    let mut itflags = ItFlags::IDENTPERM;
    if flags.contains(IterFlags::C_INDEX | IterFlags::F_INDEX) {
        return Err(Error::value(
            "Iterator flags C_INDEX and F_INDEX cannot both be specified",
        ));
    }
    itflags.set(
        ItFlags::HASINDEX,
        flags.intersects(IterFlags::C_INDEX | IterFlags::F_INDEX),
    );
    itflags.set(
        ItFlags::HASMULTIINDEX,
        flags.contains(IterFlags::MULTI_INDEX),
    );
    if flags.contains(IterFlags::EXTERNAL_LOOP) {
        if itflags.intersects(ItFlags::HASINDEX | ItFlags::HASMULTIINDEX) {
            return Err(Error::value(
                "Iterator flag EXTERNAL_LOOP cannot be used if an index or multi-index is being tracked",
            ));
        }
        itflags |= ItFlags::EXLOOP;
    }
    if flags.contains(IterFlags::RANGED) {
        itflags |= ItFlags::RANGE;
        if flags.contains(IterFlags::EXTERNAL_LOOP) && !flags.contains(IterFlags::BUFFERED) {
            return Err(Error::value(
                "Iterator flag RANGED cannot be used with the flag EXTERNAL_LOOP unless BUFFERED is \
                 also enabled",
            ));
        }
    }
    if flags.contains(IterFlags::BUFFERED) {
        itflags |= ItFlags::BUFFER;
        itflags.set(ItFlags::GROWINNER, flags.contains(IterFlags::GROWINNER));
        itflags.set(ItFlags::DELAYBUF, flags.contains(IterFlags::DELAY_BUFALLOC));
    }
    Ok(itflags)
}

/// `npyiter_check_per_op_flags`
fn check_op_flags(flags: OpFlags) -> Result<OpItFlags> {
    if flags.0 & GLOBAL_FLAGS != 0 {
        return Err(Error::value(
            "A global iterator flag was passed as a per-operand flag to the iterator constructor",
        ));
    }
    let access =
        [OpFlags::READONLY, OpFlags::READWRITE, OpFlags::WRITEONLY].map(|f| flags.contains(f));
    let mut itflags = match access {
        [true, false, false] => OpItFlags::READ,
        [false, true, false] => OpItFlags::READ | OpItFlags::WRITE,
        [false, false, true] => OpItFlags::WRITE,
        [false, false, false] => {
            return Err(Error::value(
                "None of the iterator flags READWRITE, READONLY, or WRITEONLY were specified for an \
                 operand",
            ));
        }
        _ => {
            return Err(Error::value(
                "Only one of the iterator flags READWRITE, READONLY, and WRITEONLY may be specified for \
                 an operand",
            ));
        }
    };
    if itflags.contains(OpItFlags::WRITE)
        && flags.contains(OpFlags::COPY)
        && !flags.contains(OpFlags::UPDATEIFCOPY)
    {
        return Err(Error::value(
            "If an iterator operand is writeable, must use the flag UPDATEIFCOPY instead of COPY",
        ));
    }
    if flags.contains(OpFlags::WRITEMASKED) {
        if !itflags.contains(OpItFlags::WRITE) {
            return Err(Error::value(
                "The iterator flag WRITEMASKED may only be used with READWRITE or WRITEONLY",
            ));
        }
        if flags.contains(OpFlags::ARRAYMASK) {
            return Err(Error::value(
                "The iterator flag WRITEMASKED may not be used together with ARRAYMASK",
            ));
        }
        itflags |= OpItFlags::WRITEMASKED;
    }
    if flags.contains(OpFlags::VIRTUAL) {
        if !flags.contains(OpFlags::READWRITE) {
            return Err(Error::value(
                "The iterator flag VIRTUAL should be be used together with READWRITE",
            ));
        }
        itflags |= OpItFlags::VIRTUAL;
    }
    itflags.set(OpItFlags::CONTIG, flags.contains(OpFlags::CONTIG));
    Ok(itflags)
}

/// Checks one operand and returns the dtype it will be seen in, or `None` if that
/// depends on the others (`npyiter_prepare_one_operand`).
///
/// # Safety
/// As for [`NdIter::new`].
unsafe fn prepare_operand(
    op: &IterOperand,
    flags: IterFlags,
    discover: Option<&DiscoverDType<'_>>,
    itflags: &mut OpItFlags,
) -> Result<Option<DType>> {
    let Some(array) = &op.array else {
        if !op.flags.intersects(OpFlags::ALLOCATE | OpFlags::VIRTUAL) {
            return Err(Error::value(
                "Iterator operand was NULL, but neither the ALLOCATE nor the VIRTUAL flag was specified",
            ));
        }
        let mut dtype = None;
        if op.flags.contains(OpFlags::ALLOCATE) {
            if !itflags.contains(OpItFlags::WRITE) {
                return Err(Error::value(
                    "Automatic allocation was requested for an iterator operand, but it wasn't flagged \
                     for writing",
                ));
            }
            // The caller has no chance to initialise the elements before they are
            // read into a buffer.
            if flags.contains(IterFlags::BUFFERED)
                && !flags.contains(IterFlags::DELAY_BUFALLOC)
                && itflags.contains(OpItFlags::READ)
            {
                return Err(Error::value(
                    "Automatic allocation was requested for an iterator operand, and it was flagged as \
                     readable, but buffering  without delayed allocation was enabled",
                ));
            }
            dtype.clone_from(&op.dtype);
        }
        if op.flags.contains(OpFlags::ARRAYMASK) {
            dtype.get_or_insert_with(DType::boolean);
        }
        return Ok(dtype);
    };

    if op.flags.contains(OpFlags::VIRTUAL) {
        return Err(Error::value(
            "Iterator operand flag VIRTUAL was specified, but the operand was not NULL",
        ));
    }
    if itflags.contains(OpItFlags::WRITE) {
        array.fail_unless_writeable("operand array with iterator write flag set")?;
    }
    if !flags.contains(IterFlags::ZEROSIZE_OK) && array.shape.contains(&0) {
        return Err(Error::value(
            "Iteration of zero-sized operands is not enabled",
        ));
    }
    let mut dtype = match &op.dtype {
        Some(dtype) if !dtype.ptr_eq(&array.dtype) => {
            let mut discover = |object| match discover {
                Some(discover) => discover(object, dtype.num()),
                None => Err(Error::type_("the dtypes of objects are not known")),
            };
            // SAFETY: forwarded.
            unsafe { adapt_to_array(array, dtype, &mut discover)? }
        }
        _ => array.dtype.clone(),
    };
    if !flags.contains(IterFlags::REFS_OK)
        && (holds_references(&array.dtype) || holds_references(&dtype))
    {
        return Err(Error::type_(
            "Iterator operand or requested dtype holds references, but the NPY_ITER_REFS_OK flag was \
             not enabled",
        ));
    }
    if op.flags.contains(OpFlags::NBO) && dtype.is_swapped() {
        dtype = dtype.to_native();
        *itflags |= OpItFlags::CAST;
    }
    if op.flags.contains(OpFlags::ALIGNED) && !array.is_aligned() {
        *itflags |= OpItFlags::CAST;
    }
    Ok(Some(dtype))
}

/// Whether elements point to something (`NPY_ITEM_REFCOUNT | NPY_ITEM_IS_POINTER`).
fn holds_references(dtype: &DType) -> bool {
    use crate::dtype::ItemFlags;
    dtype
        .flags()
        .intersects(ItemFlags::REFCOUNT | ItemFlags::IS_POINTER)
}

/// The lengths an operand contributes to each iterator axis, negative for axes it
/// does not have.
fn remapped_shape(array: &RawArray, axes: impl Iterator<Item = i32>) -> String {
    let shape: Dims = axes
        .map(|i| {
            usize::try_from(i)
                .ok()
                .and_then(|i| array.shape.get(i))
                .copied()
                .unwrap_or(-1)
        })
        .collect();
    shape_string(&shape)
}

#[cold]
fn broadcast_error(ops: &[IterOperand], op_axes: OpAxes<'_>, itershape: Option<&[isize]>) -> Error {
    let mut message = String::from("operands could not be broadcast together with ");
    message += if op_axes.is_some() {
        "remapped shapes [original->remapped]: "
    } else {
        "shapes "
    };
    for (iop, op) in ops.iter().enumerate() {
        let Some(array) = &op.array else { continue };
        message += &shape_string(&array.shape);
        if let Some(axes) = op_axes.and_then(|op_axes| op_axes[iop]) {
            message += "->";
            message += &remapped_shape(array, axes.iter().map(|&axis| split_op_axis(axis).0));
        }
        message += " ";
    }
    if let Some(itershape) = itershape {
        message += " and requested shape ";
        message += &shape_string(itershape);
    }
    Error::value(message)
}

/// Fails if an operand must not be broadcast, because it would have to be.
fn check_broadcast(op: &IterOperand, axes: Option<&[i32]>, shape: &[isize]) -> Result<()> {
    if op.flags.contains(OpFlags::NO_BROADCAST) {
        return Err(no_broadcast_error(op, axes, shape));
    }
    Ok(())
}

#[cold]
fn no_broadcast_error(op: &IterOperand, axes: Option<&[i32]>, shape: &[isize]) -> Error {
    let what = if op.flags.contains(OpFlags::READONLY) {
        "operand"
    } else {
        "output operand"
    };
    let mut message = format!("non-broadcastable {what} with shape ");
    if let Some(array) = &op.array {
        message += &shape_string(&array.shape);
        if let Some(axes) = axes {
            // NumPy shows the axes in reverse, and leaves the marks on.
            message += " [remapped to ";
            message += &remapped_shape(array, axes.iter().rev().copied());
            message += "]";
        }
    }
    message += " doesn't match the broadcast shape ";
    message += &shape_string(shape);
    Error::value(message)
}
