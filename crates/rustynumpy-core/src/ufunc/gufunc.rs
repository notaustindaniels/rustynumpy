//! Generalised ufuncs, whose loops work on whole vectors and matrices
//! (`PyUFunc_GeneralizedFunctionInternal` in `ufunc_object.c`).
//!
//! The last axes of the operands, or those named by `axis` and `axes`, are the
//! core dimensions. The iterator walks over the others, and also sees the core
//! dimensions of the outputs until these are allocated.

use super::Ufunc;
use super::exec::{INPUT, OUTPUT, Outputs, Prepared, finish, may_raise_fp_errors};
use super::operands::Operand;
use super::signature::CoreSignature;
use crate::alloc::Allocated;
use crate::dims::{Dims, MAXDIMS, normalize_axis};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::errstate;
use crate::flags::{ArrayFlags, Casting, Order};
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags, reduction_axis};
use crate::transfer::LoopFlags;
use smallvec::{SmallVec, smallvec};

/// The `axes` argument: which axes of each operand are its core dimensions.
/// [`prepare`](super::exec::prepare) converts the host's objects as late as NumPy
/// does, so that errors come in the same order.
#[expect(clippy::len_without_is_empty, reason = "there may be no length at all")]
pub trait AxesList {
    /// The number of entries. Fails with "axes should be a list." if it is not one.
    fn len(&self) -> Result<usize>;

    /// Length of the tuple for an operand, `None` if the entry is not a tuple.
    fn tuple_len(&self, operand: usize) -> Option<usize>;

    /// An axis from the tuple for an operand, possibly negative. If the entry is not
    /// a tuple, this is asked for index 0 and converts the entry itself.
    fn axis(&self, operand: usize, index: usize) -> Result<i32>;
}

impl AxesList for [&[i32]] {
    fn len(&self) -> Result<usize> {
        Ok(<[&[i32]]>::len(self))
    }

    fn tuple_len(&self, operand: usize) -> Option<usize> {
        Some(self[operand].len())
    }

    fn axis(&self, operand: usize, index: usize) -> Result<i32> {
        Ok(self[operand][index])
    }
}

/// Where the core dimensions are.
#[derive(Clone, Copy)]
pub enum CoreAxes<'a> {
    /// In the last axes.
    Default,
    /// `axis=`: the core dimension that all operands share. The function converts
    /// the argument.
    Axis(&'a dyn Fn() -> Result<i32>),
    /// `axes=`
    Axes(&'a dyn AxesList),
}

/// For each operand, its axes with the core dimensions last; `None` if that is how
/// they are anyway.
type AxisMaps = SmallVec<[Option<SmallVec<[usize; 4]>>; 4]>;

/// The core dimensions of one call.
pub(super) struct Core<'a> {
    ufunc: &'a Ufunc,
    signature: &'a CoreSignature,
    /// Numbers of dimensions of the operands that were given.
    ndims: SmallVec<[Option<usize>; 4]>,
    /// Number of dimensions to iterate over. Outputs can make the call repeat over
    /// inputs, as for other ufuncs.
    broadcast_ndim: usize,
    /// Sizes of the distinct dimensions, -1 where unknown.
    sizes: Dims,
    /// Which dimensions the operands lack.
    missing: SmallVec<[bool; 4]>,
    /// Number of core dimensions of the operands, without missing ones. With
    /// `keepdims`, outputs have as many as the inputs.
    counts: SmallVec<[usize; 4]>,
    keepdims: bool,
    /// Empty if no axes were given.
    maps: AxisMaps,
}

/// Runs a call of a ufunc with core dimensions.
///
/// # Safety
/// See [`Prepared::run`].
pub(super) unsafe fn run(call: &Prepared<'_>, core: &Core<'_>) -> Result<Outputs> {
    let ufunc = call.ufunc;
    let (nin, nargs) = (ufunc.nin, ufunc.nargs());
    // The core dimensions of the outputs come after the others, so that the
    // iterator can allocate these arrays in the right memory order.
    let broadcast_ndim = core.broadcast_ndim;
    let iter_ndim = broadcast_ndim + core.counts[nin..].iter().sum::<usize>();
    if iter_ndim > MAXDIMS {
        return Err(Error::value(format!(
            "too many dimensions for generalized ufunc {}",
            ufunc.name
        )));
    }
    // SAFETY: guaranteed by the caller.
    if let Some(outputs) = unsafe { run_once(call, core)? } {
        return Ok(outputs);
    }
    let (shape, op_axes) = core.iterator_axes(iter_ndim);
    // The iterator cannot buffer core dimensions. It copies whole arrays instead.
    let input = OpFlags::COPY | INPUT;
    let output = OpFlags::UPDATEIFCOPY | OpFlags::WRITEONLY | OUTPUT;
    let ops: SmallVec<[IterOperand; 4]> = call
        .operands
        .iter()
        .zip(call.dtypes.iter())
        .enumerate()
        .map(|(i, (operand, dtype))| IterOperand {
            array: operand.to_raw(),
            flags: ufunc.operand_flags(i, if i < nin { input } else { output }),
            dtype: Some(dtype.clone()),
        })
        .collect();
    let axes: SmallVec<[Option<&[i32]>; 4]> = (0..nargs)
        .map(|i| Some(&op_axes[i * iter_ndim..][..iter_ndim]))
        .collect();
    let objects: SmallVec<[usize; 4]> = call.operands.iter().map(Operand::identity).collect();
    let options = IterOptions {
        op_axes: Some(&axes),
        itershape: Some(&shape),
        oa_ndim: Some(iter_ndim),
        objects: Some(&objects),
        ..IterOptions::default()
    };
    let flags = ufunc.iter_flags
        | IterFlags::MULTI_INDEX
        | IterFlags::REFS_OK
        | IterFlags::ZEROSIZE_OK
        | IterFlags::COPY_IF_OVERLAP
        | IterFlags::DELAY_BUFALLOC;
    // SAFETY: the caller vouches for the arrays; the outputs that are taken out at
    // the end are not dropped before the iterator.
    let mut iter = unsafe { NdIter::new(&ops, flags, call.args.order, Casting::Unsafe, options)? };

    // The iterator may have made copies with other strides.
    let mut steps: SmallVec<[isize; 16]> = smallvec![0; nargs];
    for i in 0..nargs {
        let array = iter
            .operand(i)
            .ok_or_else(|| Error::runtime("the iterator has no array for an operand"))?;
        core.push_steps(i, &array.shape, &array.strides, &mut steps);
    }
    for _ in broadcast_ndim..iter_ndim {
        iter.remove_axis(broadcast_ndim)?;
    }
    iter.remove_multi_index()?;
    iter.enable_external_loop()?;

    for i in 0..nargs {
        // The strides of arrays without elements may be too large to compute with.
        let is_empty = iter
            .operand(i)
            .is_some_and(|array| array.shape.contains(&0));
        steps[i] = if is_empty { 0 } else { iter.inner_strides()[i] };
    }
    let mut dims: Dims = smallvec![0];
    dims.extend_from_slice(&core.sizes);
    let dtypes: SmallVec<[DType; 4]> = iter.dtypes()[..nargs].into();
    let inner = call.bind(&dtypes, &steps)?;
    let check = may_raise_fp_errors(inner.flags(), iter.transfer_flags());
    errstate::checked(&ufunc.name, check, || {
        if iter.iter_size() == 0 {
            return Ok(());
        }
        loop {
            dims[0] = iter.inner_size();
            // SAFETY: the iterator hands out valid, aligned elements, and the core
            // dimensions are within the operands.
            unsafe { inner.call_part(&dtypes, iter.data_ptrs(), &dims, &steps)? };
            if !iter.iternext()? {
                return inner.finish();
            }
        }
    })?;
    finish(iter, nin..nargs)
}

/// Calls the loop without the help of an iterator, which takes longer than the loop does
/// for small matrices. `None` if there is something to iterate over, if operands have to
/// be cast or copied, or if there are arrays for the outputs.
///
/// # Safety
/// See [`Prepared::run`].
unsafe fn run_once(call: &Prepared<'_>, core: &Core<'_>) -> Result<Option<Outputs>> {
    let ufunc = call.ufunc;
    let (nin, nargs) = (ufunc.nin, ufunc.nargs());
    let has_input_flags = ufunc.op_flags.iter().take(nin).any(|&f| f != OpFlags::NONE);
    if core.broadcast_ndim != 0
        || !core.maps.is_empty()
        || !matches!(call.args.order, Order::Keep | Order::C)
        || has_input_flags
        || ufunc.iter_flags != IterFlags::NONE
        || !call.dtypes.iter().all(|dtype| dtype.num().is_numeric())
    {
        return Ok(None);
    }
    let mut args: SmallVec<[*mut u8; 4]> = SmallVec::new();
    let mut steps: SmallVec<[isize; 16]> = smallvec![0; nargs];
    for (i, operand) in call.operands.iter().enumerate() {
        match operand.view() {
            None if i >= nin => {}
            Some(view)
                if i < nin
                    && view.flags.contains(ArrayFlags::ALIGNED)
                    && view.dtype.ptr_eq(&call.dtypes[i]) =>
            {
                args.push(view.data);
                core.push_steps(i, view.shape, view.strides, &mut steps);
            }
            _ => return Ok(None),
        }
    }
    let mut outputs = Outputs::new();
    for i in nin..nargs {
        let mut shape = Dims::new();
        core.push_shape(i, &mut shape);
        let output = Allocated::uninit(&shape, call.dtypes[i].clone(), Order::C)?;
        let array = output.raw();
        args.push(array.data);
        core.push_steps(i, &array.shape, &array.strides, &mut steps);
        outputs.push(Some(output));
    }
    let mut dims: Dims = smallvec![1];
    dims.extend_from_slice(&core.sizes);
    let inner = call.bind(&call.dtypes, &steps)?;
    let check = !inner.flags().contains(LoopFlags::NO_FP_ERRORS);
    errstate::checked(&ufunc.name, check, || {
        // SAFETY: the arrays are aligned and have the loop's dtypes. They consist of the
        // core dimensions, and the outputs are new.
        unsafe { inner.call(&call.dtypes, &args, &dims, &steps) }
    })?;
    Ok(Some(outputs))
}

/// `_check_keepdims_support`
fn check_keepdims_support(ufunc: &Ufunc, signature: &CoreSignature) -> Result<()> {
    let nin = ufunc.nin;
    let inputs = signature.operands[0].len();
    for (i, dims) in signature.operands.iter().enumerate().skip(1) {
        if dims.len() != if i < nin { inputs } else { 0 } {
            let (kind, number) = operand_name(i, nin);
            return Err(Error::type_(format!(
                "{} does not support keepdims: its signature {} requires {} {number} to have {} core \
                 dimensions, but keepdims can only be used when all inputs have the same number of \
                 core dimensions and all outputs have no core dimensions.",
                ufunc.name,
                signature.text,
                kind.to_lowercase(),
                dims.len()
            )));
        }
    }
    Ok(())
}

/// `_check_axis_support`
fn check_axis_support(ufunc: &Ufunc, signature: &CoreSignature) -> Result<()> {
    // NumPy does not notice operands that have this dimension more than once, like `(m,m)`.
    if signature.dims.len() == 1 && signature.operands.iter().all(|dims| dims.len() <= 1) {
        return Ok(());
    }
    Err(Error::type_(format!(
        "{}: axis can only be used with a single shared core dimension, not with the {} distinct \
         ones implied by signature {}.",
        ufunc.name,
        signature.dims.len(),
        signature.text
    )))
}

/// How messages refer to an operand.
fn operand_name(i: usize, nin: usize) -> (&'static str, usize) {
    if i < nin {
        ("Input", i)
    } else {
        ("Output", i - nin)
    }
}

impl<'a> Core<'a> {
    /// Matches the operands of a call with the signature. The host's `axis` and
    /// `axes` are converted here.
    pub fn new(call: &Prepared<'a>, signature: &'a CoreSignature) -> Result<Core<'a>> {
        let ufunc = call.ufunc;
        let (nin, nargs) = (ufunc.nin, ufunc.nargs());
        if call.args.keepdims.is_some() {
            check_keepdims_support(ufunc, signature)?;
        }
        if let CoreAxes::Axis(_) = call.args.axes {
            check_axis_support(ufunc, signature)?;
        }
        let shapes: SmallVec<[Option<&[isize]>; 4]> = call
            .operands
            .iter()
            .map(|operand| operand.view().map(|view| view.shape))
            .collect();
        let mut core = Core {
            ufunc,
            signature,
            ndims: shapes
                .iter()
                .map(|shape| shape.map(<[isize]>::len))
                .collect(),
            broadcast_ndim: 0,
            sizes: signature
                .dims
                .iter()
                .map(|dim| dim.fixed.unwrap_or(-1))
                .collect(),
            missing: smallvec![false; signature.dims.len()],
            counts: signature.operands.iter().map(|dims| dims.len()).collect(),
            keepdims: call.args.keepdims == Some(true),
            maps: SmallVec::new(),
        };
        if core.keepdims {
            let count = core.counts[0];
            core.counts[nin..].fill(count);
        }
        core.find_missing()?;
        core.broadcast_ndim = (0..nargs)
            .filter_map(|i| core.loop_ndim(i))
            .max()
            .unwrap_or(0);
        match call.args.axes {
            CoreAxes::Default => {}
            CoreAxes::Axis(axis) => core.map_axis(axis()?)?,
            CoreAxes::Axes(axes) => core.map_axes(axes)?,
        }
        core.find_sizes(&shapes)?;
        Ok(core)
    }

    /// Number of dimensions of an operand that are not core dimensions.
    fn loop_ndim(&self, operand: usize) -> Option<usize> {
        self.ndims[operand].map(|ndim| ndim - self.counts[operand])
    }

    /// Where operands have too few dimensions, finds out which optional ones are
    /// missing (`_validate_num_dims`).
    fn find_missing(&mut self) -> Result<()> {
        let signature = self.signature;
        for (i, dims) in signature.operands.iter().enumerate() {
            let Some(ndim) = self.ndims[i] else {
                continue;
            };
            if ndim >= self.counts[i] {
                continue;
            }
            for &dim in dims {
                if !signature.dims[dim].optional || self.missing[dim] {
                    continue;
                }
                self.missing[dim] = true;
                // The other operands lack it, too.
                for (count, dims) in self.counts.iter_mut().zip(&signature.operands) {
                    *count -= dims.iter().filter(|&&other| other == dim).count();
                }
                if ndim == self.counts[i] {
                    break;
                }
            }
            if ndim < self.counts[i] {
                let (kind, number) = operand_name(i, self.ufunc.nin);
                return Err(Error::value(format!(
                    "{}: {kind} operand {number} does not have enough dimensions (has {ndim}, gufunc \
                     core with signature {} requires {})",
                    self.ufunc.name, signature.text, self.counts[i]
                )));
            }
        }
        Ok(())
    }

    /// The actual axis of an operand, given one with core dimensions last.
    fn axis(&self, operand: usize, axis: usize) -> usize {
        match self.maps.get(operand) {
            Some(Some(map)) => map[axis],
            _ => axis,
        }
    }

    /// Applies the `axis` argument (`_parse_axis_arg`).
    fn map_axis(&mut self, axis: i32) -> Result<()> {
        for (ndim, &count) in self.ndims.iter().zip(&self.counts) {
            if count == 0 {
                self.maps.push(None);
                continue;
            }
            let ndim = ndim.unwrap_or(self.broadcast_ndim + 1);
            let axis = normalize_axis(axis as isize, ndim)?;
            self.maps.push((axis != ndim - 1).then(|| {
                let others = (0..ndim).filter(|&other| other != axis);
                others.chain([axis]).collect()
            }));
        }
        Ok(())
    }

    /// Applies the `axes` argument (`_parse_axes_arg`).
    fn map_axes(&mut self, axes: &dyn AxesList) -> Result<()> {
        let (nin, nargs) = (self.ufunc.nin, self.ufunc.nargs());
        let name = &self.ufunc.name;
        let len = axes.len()?;
        let has_core_outputs = self.signature.operands[nin..]
            .iter()
            .any(|dims| !dims.is_empty());
        if len != nargs && (len != nin || has_core_outputs) {
            return Err(Error::value(format!(
                "axes should be a list with an entry for all {nargs} inputs and outputs; entries for \
                 outputs can only be omitted if none of them has core axes."
            )));
        }
        for i in 0..len {
            let count = self.counts[i];
            let ndim = self.ndims[i].unwrap_or(self.broadcast_ndim + count);
            match axes.tuple_len(i) {
                Some(len) if len != count => {
                    return Err(axis_error(format!(
                        "{name}: operand {i} has {count} core dimensions, but {len} dimensions are \
                         specified by axes tuple."
                    )));
                }
                None if count != 1 => {
                    if axes.axis(i, 0).is_err() {
                        return Err(Error::type_(format!(
                            "{name}: axes item {i} should be a tuple."
                        )));
                    }
                    return Err(axis_error(format!(
                        "{name}: operand {i} has {count} core dimensions, but the axes item is a \
                         single integer."
                    )));
                }
                _ => {}
            }
            let mut chosen: SmallVec<[usize; 4]> = SmallVec::new();
            for index in 0..count {
                let axis = normalize_axis(axes.axis(i, index)? as isize, ndim)?;
                if chosen.contains(&axis) {
                    return Err(Error::value(format!(
                        "axes item {i} has value {axis} repeated"
                    )));
                }
                chosen.push(axis);
            }
            let others = (0..ndim).filter(|axis| !chosen.contains(axis));
            let map: SmallVec<[usize; 4]> = others.chain(chosen.iter().copied()).collect();
            let is_default = map.iter().copied().eq(0..ndim);
            self.maps.push((!is_default).then_some(map));
        }
        Ok(())
    }

    /// Collects the sizes of the core dimensions, and checks that the operands
    /// agree on them (`_get_coredim_sizes`).
    fn find_sizes(&mut self, shapes: &[Option<&[isize]>]) -> Result<()> {
        let (ufunc, signature) = (self.ufunc, self.signature);
        for (i, dims) in signature.operands.iter().enumerate() {
            let Some(shape) = shapes[i] else {
                continue;
            };
            let start = shape.len() - self.counts[i];
            let mut skipped = 0;
            for (index, &dim) in dims.iter().enumerate() {
                let size = if self.missing[dim] {
                    skipped += 1;
                    1
                } else {
                    shape[self.axis(i, start + index - skipped)]
                };
                if self.sizes[dim] < 0 {
                    self.sizes[dim] = size;
                } else if self.sizes[dim] != size {
                    let (kind, number) = operand_name(i, ufunc.nin);
                    return Err(Error::value(format!(
                        "{}: {kind} operand {number} has a mismatch in its core dimension {}, with \
                         gufunc signature {} (size {size} is different from {})",
                        ufunc.name,
                        index as isize - skipped as isize,
                        signature.text,
                        self.sizes[dim]
                    )));
                }
            }
        }
        if let Some(process) = ufunc.process_core_dims {
            process(ufunc, &mut self.sizes)?;
        }
        for (i, dims) in signature.operands[ufunc.nin..].iter().enumerate() {
            if let Some(position) = dims.iter().position(|&dim| self.sizes[dim] < 0) {
                return Err(Error::value(format!(
                    "{}: Output operand {i} has core dimension {position} unspecified, with gufunc \
                     signature {}",
                    ufunc.name, signature.text
                )));
            }
        }
        Ok(())
    }

    /// The shape for the iterator, and for each operand the axes that it has to
    /// use, one operand after the other.
    fn iterator_axes(&self, iter_ndim: usize) -> (Dims, Vec<i32>) {
        let (nin, broadcast_ndim) = (self.ufunc.nin, self.broadcast_ndim);
        // Leaves the size of the loop dimensions to the iterator.
        let mut shape: Dims = smallvec![-1; broadcast_ndim];
        let mut op_axes = Vec::with_capacity(self.counts.len() * iter_ndim);
        for i in 0..self.counts.len() {
            let ndim = self.loop_ndim(i).unwrap_or(broadcast_ndim);
            let new_axes = broadcast_ndim - ndim;
            op_axes.resize(op_axes.len() + new_axes, -1);
            op_axes.extend((0..ndim).map(|axis| self.axis(i, axis) as i32));
            // Core dimensions of other outputs do not concern this operand. They are
            // removed before the iteration.
            let start = op_axes.len() - broadcast_ndim;
            op_axes.resize(start + iter_ndim, reduction_axis(-1));
            if i < nin {
                continue;
            }
            let own_axes = (0..self.counts[i]).map(|axis| self.axis(i, ndim + axis) as i32);
            let own_start = start + shape.len();
            for (to, axis) in op_axes[own_start..].iter_mut().zip(own_axes) {
                *to = axis;
            }
            self.push_shape(i, &mut shape);
        }
        (shape, op_axes)
    }

    /// Adds the core dimensions of an output.
    fn push_shape(&self, output: usize, shape: &mut Dims) {
        if self.keepdims {
            shape.resize(shape.len() + self.counts[output], 1);
        } else {
            let dims = self.signature.operands[output].iter();
            let present = dims.filter(|&&dim| !self.missing[dim]);
            shape.extend(present.map(|&dim| self.sizes[dim]));
        }
    }

    /// Adds the strides of an operand's core dimensions. They are 0 for those of
    /// size 1, and for missing ones, so that the loop can broadcast them. They are also
    /// 0 for operands without elements.
    fn push_steps(
        &self,
        operand: usize,
        shape: &[isize],
        strides: &[isize],
        steps: &mut SmallVec<[isize; 16]>,
    ) {
        // With `keepdims`, outputs have more axes than the signature says.
        let mut axis = shape.len() - self.counts[operand];
        let is_empty = shape.contains(&0);
        for &dim in &self.signature.operands[operand] {
            if self.missing[dim] {
                steps.push(0);
                continue;
            }
            let actual = self.axis(operand, axis);
            steps.push(if is_empty || shape[actual] == 1 {
                0
            } else {
                strides[actual]
            });
            axis += 1;
        }
    }
}

/// An `AxisError` with a text of its own.
fn axis_error(message: String) -> Error {
    Error::new(crate::error::ErrorKind::Axis, message)
}
