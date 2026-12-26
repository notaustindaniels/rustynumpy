//! Calls of generalized ufuncs, whose loops work on whole axes, and of ufuncs that change
//! an input (`PyUFunc_GeneralizedFunctionInternal`, `_validate_num_dims`,
//! `_parse_axes_arg`, `_parse_axis_arg`, `_get_coredim_sizes` and `_ufunc_setup_flags` in
//! `umath/ufunc_object.c`).

use rustynumpy_math::fpe::{self, FpFlags};
use smallvec::SmallVec;

use super::call::{Bound, Outputs, copy_elements};
use super::reduce::remap::{AxisData, IterOp, OpAxis, fill_axis_data, new_temp_array};
use super::{CoreDimsHook, CoreSignature, LoopFlags, UFunc, UFuncOpts};
use crate::args::{Axis, Dims, MAXARGS, MAXDIMS, Order, Strides, normalize_axis_index};
use crate::array::NdArray;
use crate::array::overlap::{Overlap, arrays_overlap, solve_may_have_internal_overlap};
use crate::cast::equiv_types;
use crate::error::Result;
use crate::loops::kernel::{Mask, run_masked};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder};
use crate::{bail, err, errstate};

impl UFunc {
    /// Let `hook` check or compute sizes of core dimensions before the loop runs
    /// (`process_core_dims_func`). It gets one entry per dimension of the signature,
    /// `None` for those that no operand has given.
    pub fn with_core_dims(mut self, hook: CoreDimsHook) -> UFunc {
        self.core_dims = Some(hook);
        self
    }

    /// Let the loop write to this input (`op_flags` with `NPY_ITER_READWRITE`). If other
    /// operands are repeated along an axis that it lacks, the loop sees it repeatedly.
    pub fn with_in_place_input(mut self, input: usize) -> UFunc {
        assert!(input < self.nin, "input {input} of a ufunc with {} inputs", self.nin);
        self.in_place |= 1 << input;
        self
    }

    /// The loop writes to this input although NumPy's iterator does not know, as that of
    /// `numpy.linalg._umath_linalg.qr_r_raw` does. The caller sees the changes unless the operand
    /// had to be converted. NumPy also writes to read-only arrays; here the loop gets a copy.
    pub fn with_overwritten_input(mut self, input: usize) -> UFunc {
        assert!(input < self.nin, "input {input} of a ufunc with {} inputs", self.nin);
        self.overwritten |= 1 << input;
        self
    }
}

/// What the core dimensions of a call are.
struct Core<'a> {
    ufunc: &'a UFunc,
    signature: Option<&'a CoreSignature>,
    /// Core dimensions that the operands really have, which includes those of length 1 that
    /// `keepdims` adds to outputs.
    ndims: SmallVec<[usize; 4]>,
    /// Optional dimensions that are left out.
    missing: SmallVec<[bool; 4]>,
    /// `None` until an operand or the signature gives the size.
    sizes: SmallVec<[Option<usize>; 4]>,
    /// For every operand its axes, those of the loop first, if `axes=` or `axis=` changes them.
    remap: SmallVec<[Option<SmallVec<[usize; 4]>>; 4]>,
}

type Ops = SmallVec<[Option<NdArray>; 4]>;

/// "Input operand 0"
fn title(i: usize, nin: usize) -> String {
    if i < nin { format!("Input operand {i}") } else { format!("Output operand {}", i - nin) }
}

impl<'a> Core<'a> {
    /// Look at the options and at the number of dimensions of the operands.
    fn new(ufunc: &'a UFunc, ops: &[Option<NdArray>], opts: &UFuncOpts) -> Result<Core<'a>> {
        let signature = ufunc.signature.as_ref();
        let dims = signature.map_or(&[][..], |s| &s.dims);
        let mut core = Core {
            ufunc,
            signature,
            ndims: SmallVec::new(),
            missing: SmallVec::from_elem(false, dims.len()),
            sizes: dims.iter().map(|d| d.size).collect(),
            remap: SmallVec::from_elem(None, ops.len()),
        };
        core.ndims = (0..ops.len()).map(|i| core.dims(i).len()).collect();
        if opts.keepdims.is_some() {
            core.check_keepdims()?;
        }
        if opts.axis.is_some() && dims.len() != 1 {
            bail!(
                Type,
                "{}: axis can only be used with a single shared core dimension, not with the {} \
                 distinct ones implied by signature {}.",
                ufunc.name,
                dims.len(),
                core.text()
            );
        }
        if opts.keepdims == Some(true) {
            let n = core.ndims[0];
            core.ndims[ufunc.nin..].fill(n);
        }
        core.drop_optional(ops)?;
        Ok(core)
    }

    /// The core dimensions of an operand according to the signature.
    fn dims(&self, i: usize) -> &'a [usize] {
        self.signature.map_or(&[], |s| &s.operands[i])
    }

    fn text(&self) -> String {
        self.signature.map_or_else(String::new, |s| s.to_string())
    }

    fn check_keepdims(&self) -> Result<()> {
        let nin = self.ufunc.nin;
        for (i, &n) in self.ndims.iter().enumerate().skip(1) {
            if n != if i < nin { self.ndims[0] } else { 0 } {
                bail!(
                    Type,
                    "{} does not support keepdims: its signature {} requires {} {} to have {n} \
                     core dimensions, but keepdims can only be used when all inputs have the same \
                     number of core dimensions and all outputs have no core dimensions.",
                    self.ufunc.name,
                    self.text(),
                    if i < nin { "input" } else { "output" },
                    if i < nin { i } else { i - nin }
                );
            }
        }
        Ok(())
    }

    /// Operands with too few dimensions do without optional ones (`_validate_num_dims`).
    fn drop_optional(&mut self, ops: &[Option<NdArray>]) -> Result<()> {
        let nin = self.ufunc.nin;
        for (i, op) in ops.iter().enumerate() {
            let Some(op) = op else { continue };
            if op.ndim() >= self.ndims[i] {
                continue;
            }
            for &dim in self.dims(i) {
                let signature = self.signature.expect("the operand has core dimensions");
                if signature.dims[dim].optional && !self.missing[dim] {
                    self.missing[dim] = true;
                    for k in 0..ops.len() {
                        self.ndims[k] -= self.dims(k).iter().filter(|d| **d == dim).count();
                    }
                    if op.ndim() == self.ndims[i] {
                        break;
                    }
                }
            }
            if op.ndim() < self.ndims[i] {
                bail!(
                    Value,
                    "{}: {} does not have enough dimensions (has {}, gufunc core with signature \
                     {} requires {})",
                    self.ufunc.name,
                    title(i, nin),
                    op.ndim(),
                    self.text(),
                    self.ndims[i]
                );
            }
        }
        Ok(())
    }

    /// Axis of operand `i` that is used as its axis `axis`.
    fn axis(&self, i: usize, axis: usize) -> usize {
        self.remap[i].as_ref().map_or(axis, |remap| remap[axis])
    }

    /// `axis=` (`_parse_axis_arg`)
    fn set_axis(&mut self, axis: isize, ops: &[Option<NdArray>], loop_ndim: usize) -> Result<()> {
        for (i, op) in ops.iter().enumerate() {
            if self.ndims[i] == 0 {
                continue;
            }
            // A single name may stand for several dimensions of an operand: `(m,m)->(m,m)`.
            // NumPy moves only the last one then, and reads garbage for new outputs.
            let ndim = op.as_ref().map_or(loop_ndim + self.ndims[i], NdArray::ndim);
            let axis = normalize_axis_index(axis, ndim, None)?;
            self.remap[i] = Some((0..ndim).filter(|a| *a != axis).chain([axis]).collect());
        }
        Ok(())
    }

    /// `axes=` (`_parse_axes_arg`)
    fn set_axes(&mut self, axes: &[Axis], ops: &[Option<NdArray>], loop_ndim: usize) -> Result<()> {
        let (name, nin) = (&self.ufunc.name, self.ufunc.nin);
        let output_dims = (nin..ops.len()).any(|i| !self.dims(i).is_empty());
        if axes.len() != ops.len() && (axes.len() != nin || output_dims) {
            bail!(
                Value,
                "axes should be a list with an entry for all {} inputs and outputs; entries for \
                 outputs can only be omitted if none of them has core axes.",
                ops.len()
            );
        }
        for (i, item) in axes.iter().enumerate() {
            let ncore = self.ndims[i];
            let ndim = ops[i].as_ref().map_or(loop_ndim + ncore, NdArray::ndim);
            let entries = match item {
                Axis::Many(entries) if entries.len() != ncore => {
                    return Err(err!(
                        Axis,
                        "{name}: operand {i} has {ncore} core dimensions, but {} dimensions are \
                         specified by axes tuple.",
                        entries.len()
                    ));
                }
                Axis::Many(entries) => &entries[..],
                Axis::One(axis) if ncore == 1 => std::slice::from_ref(axis),
                Axis::None if ncore == 1 => {
                    bail!(Type, "'NoneType' object cannot be interpreted as an integer")
                }
                Axis::None => bail!(Type, "{name}: axes item {i} should be a tuple."),
                Axis::One(_) => bail!(
                    Axis,
                    "{name}: operand {i} has {ncore} core dimensions, but the axes item is a \
                     single integer."
                ),
            };
            let mut core: SmallVec<[usize; 4]> = SmallVec::new();
            for &axis in entries {
                let axis = normalize_axis_index(axis, ndim, None)?;
                if core.contains(&axis) {
                    bail!(Value, "axes item {i} has value {axis} repeated");
                }
                core.push(axis);
            }
            let others = (0..ndim).filter(|a| !core.contains(a));
            self.remap[i] = Some(others.chain(core.iter().copied()).collect());
        }
        Ok(())
    }

    /// Collect the sizes of the core dimensions (`_get_coredim_sizes`).
    fn find_sizes(&mut self, ops: &[Option<NdArray>]) -> Result<()> {
        let (name, nin) = (&self.ufunc.name, self.ufunc.nin);
        for (i, op) in ops.iter().enumerate() {
            let Some(op) = op else { continue };
            let mut axis = op.ndim() - self.ndims[i];
            for (k, &dim) in self.dims(i).iter().enumerate() {
                let n = if self.missing[dim] {
                    1
                } else {
                    axis += 1;
                    op.shape()[self.axis(i, axis - 1)]
                };
                let size = *self.sizes[dim].get_or_insert(n);
                if n != size {
                    let before = self.dims(i)[..k].iter().filter(|d| self.missing[**d]).count();
                    // A dimension that is left out itself counts, too.
                    let position = (k - before) as isize - self.missing[dim] as isize;
                    bail!(
                        Value,
                        "{name}: {} has a mismatch in its core dimension {position}, with gufunc \
                         signature {} (size {n} is different from {size})",
                        title(i, nin),
                        self.text()
                    );
                }
            }
        }
        if let Some(hook) = self.ufunc.core_dims {
            hook(self.ufunc, &mut self.sizes)?;
        }
        for i in nin..ops.len() {
            if let Some(k) = self.dims(i).iter().position(|dim| self.sizes[*dim].is_none()) {
                bail!(
                    Value,
                    "{name}: {} has core dimension {k} unspecified, with gufunc signature {}",
                    title(i, nin),
                    self.text()
                );
            }
        }
        Ok(())
    }

    /// Append the steps of the core dimensions of operand `i`, which is `a`.
    fn push_steps<const N: usize>(&self, i: usize, a: &NdArray, steps: &mut SmallVec<[isize; N]>)
    where
        [isize; N]: smallvec::Array<Item = isize>,
    {
        let mut axis = a.ndim() - self.ndims[i];
        for &dim in self.dims(i) {
            if self.missing[dim] {
                steps.push(0);
                continue;
            }
            axis += 1;
            let axis = self.axis(i, axis - 1);
            steps.push(if a.shape()[axis] == 1 { 0 } else { a.strides()[axis] });
        }
    }
}

/// Call a ufunc with core dimensions, or with inputs that it changes.
///
/// `report`: handle floating point errors before the results are copied to outputs that a
/// temporary array stood in for, as NumPy does. The flags returned are empty then.
pub(super) fn call(
    ufunc: &UFunc,
    inputs: &[Operand],
    opts: &UFuncOpts,
    report: bool,
) -> Result<(Outputs, FpFlags)> {
    if ufunc.signature.is_some() && opts.mask.is_some() {
        bail!(Type, "{}() got an unexpected keyword argument 'where'", ufunc.name);
    }
    if opts.axis.is_some() && opts.axes.is_some() {
        bail!(Type, "cannot specify both 'axis' and 'axes'");
    }
    if opts.mask.is_some() && ufunc.nargs() + 1 > MAXARGS {
        bail!(Value, "Too many operands when including where= parameter");
    }
    let mut settled = ufunc.settle(inputs, opts)?;
    if ufunc.signature.is_none() && settled.mask.is_none() {
        // This converts small inputs, so that changes of them are lost, as in NumPy.
        settled.prepare()?;
    }
    settled.validate()?;
    let (bound, nin) = (&settled.bound, ufunc.nin);
    let mut ops: Ops = SmallVec::new();
    for held in &settled.held {
        ops.push(Some(held.to_array()?));
    }
    if ufunc.overwritten != 0 {
        for (i, op) in ops.iter_mut().flatten().enumerate() {
            if ufunc.overwritten >> i & 1 == 1 && !op.is_writeable() {
                *op = op.copy()?;
            }
        }
    }
    ops.extend((0..ufunc.nout).map(|i| settled.out.get(i).cloned().flatten()));

    let mut core = Core::new(ufunc, &ops, opts)?;
    let loop_dims = |i: usize, op: &NdArray, core: &Core| op.ndim() - core.ndims[i];
    let loop_ndim = (ops.iter().enumerate())
        .filter_map(|(i, op)| op.as_ref().map(|op| loop_dims(i, op, &core)))
        .chain(settled.mask.iter().map(NdArray::ndim))
        .max()
        .unwrap_or(0);
    if let Some(axis) = opts.axis {
        core.set_axis(axis, &ops, loop_ndim)?;
    } else if let Some(axes) = &opts.axes {
        core.set_axes(axes, &ops, loop_ndim)?;
    }
    core.find_sizes(&ops)?;
    let once = loop_ndim == 0
        && ufunc.signature.is_some()
        && ufunc.in_place == 0
        && opts.keepdims.is_none()
        && matches!(opts.order, Order::K | Order::C)
        && core.remap.iter().all(Option::is_none)
        && settled.out.iter().all(Option::is_none)
        && (ops.iter().flatten().zip(&bound.dtypes))
            .all(|(op, dtype)| op.is_aligned() && equiv_types(op.dtype(), dtype));
    if once {
        return call_once(&core, bound, ops, report);
    }

    // NumPy's iterator also runs over the core dimensions of the outputs, so that new
    // outputs get the right order of axes.
    let ndim = loop_ndim + core.ndims[nin..].iter().sum::<usize>();
    if ndim > MAXDIMS {
        bail!(Value, "too many dimensions for generalized ufunc {}", ufunc.name);
    }
    let mut given: SmallVec<[Option<usize>; 4]> = SmallVec::from_elem(None, loop_ndim);
    let mut axes: SmallVec<[SmallVec<[OpAxis; 4]>; 4]> = SmallVec::new();
    for (i, op) in ops.iter().enumerate() {
        let n = op.as_ref().map_or(loop_ndim, |op| loop_dims(i, op, &core));
        let mut own: SmallVec<[OpAxis; 4]> = SmallVec::from_elem(OpAxis::New, loop_ndim - n);
        own.extend((0..n).map(|axis| OpAxis::Own(core.axis(i, axis))));
        own.resize(ndim, OpAxis::Reduced(None));
        if i >= nin {
            // `keepdims` adds dimensions that are not in the signature.
            let sizes: SmallVec<[usize; 4]> = if core.dims(i).is_empty() {
                SmallVec::from_elem(1, core.ndims[i])
            } else {
                let dims = core.dims(i).iter().filter(|d| !core.missing[**d]);
                dims.map(|d| core.sizes[*d].expect("the sizes are known")).collect()
            };
            for (k, size) in sizes.into_iter().enumerate() {
                own[given.len()] = OpAxis::Own(core.axis(i, n + k));
                given.push(Some(size));
            }
        }
        axes.push(own);
    }

    // Without core dimensions the axes line up from the right.
    let axes_of = |i: usize| ufunc.signature.is_some().then(|| &axes[i][..]);
    let given = ufunc.signature.is_some().then_some(&given[..]);
    let writes = |i: usize| i >= nin || ufunc.in_place >> i & 1 == 1;
    let mut iter_ops: SmallVec<[IterOp; 4]> = SmallVec::new();
    for (i, op) in ops.iter().enumerate() {
        if i < nin
            && writes(i)
            && let Some(op) = op
        {
            op.require_writeable("operand array with iterator write flag set")?;
        }
        iter_ops.push(IterOp {
            layout: op.as_ref().map(|a| (a.shape(), a.strides())),
            axes: axes_of(i),
            reads: i < nin,
            writes: writes(i),
            no_broadcast: i >= nin,
        });
    }
    iter_ops.extend(settled.mask.iter().map(|mask| IterOp::input(mask, None)));
    let mut data = fill_axis_data(&iter_ops, ndim, given, ufunc.in_place != 0)?;
    let order: SmallVec<[usize; 4]> = match opts.order {
        Order::K => data.k_order(),
        Order::F => (0..ndim).rev().collect(),
        Order::A if ops.iter().flatten().all(NdArray::is_f_contiguous) => (0..ndim).rev().collect(),
        _ => (0..ndim).collect(),
    };
    let mut backward = data.backward();
    if opts.order != Order::K || ops.iter().any(Option::is_none) {
        backward.fill(false);
    }

    // Copies for conversions and because of overlaps, and new outputs.
    let copied: SmallVec<[bool; 4]> = (0..ops.len())
        .map(|i| writes(i) && ops[i].is_some() && overlaps(&core, &ops, i, settled.mask.as_ref()))
        .collect();
    let mut targets: SmallVec<[NdArray; 4]> = SmallVec::new();
    for (i, op) in ops.iter().enumerate() {
        let dtype = &bound.dtypes[i];
        // SAFETY (both blocks): the loop writes all elements of the outputs, others are
        // copied first.
        let new = |own: Option<&[usize]>| unsafe {
            new_temp_array(&data, &order, axes_of(i), own, dtype)
        };
        let target = match op {
            None => new(None)?,
            Some(op) if !copied[i] && op.is_aligned() && equiv_types(op.dtype(), dtype) => {
                op.clone()
            }
            Some(op) => {
                let copy = new(Some(op.shape()))?;
                if i < nin || ufunc.signature.is_none() && settled.mask.is_some() {
                    copy_elements(op, &copy)?;
                }
                copy
            }
        };
        data.replace(i, &target, axes_of(i));
        targets.push(target);
    }

    let mut dims: SmallVec<[usize; 8]> = SmallVec::from_elem(0, 1);
    dims.extend(core.sizes.iter().map(|n| n.unwrap_or(1)));
    let mut steps: SmallVec<[isize; 16]> = SmallVec::from_elem(0, targets.len());
    for (i, target) in targets.iter().enumerate() {
        core.push_steps(i, target, &mut steps);
    }
    let nest = outer_loop(&data, &order, loop_ndim, &targets, settled.mask.as_ref(), &backward)?;

    let no_fpe = bound.has(LoopFlags::NO_FPE);
    if !no_fpe {
        fpe::clear();
    }
    let (ctx, func, nargs) = (bound.ctx(), bound.kernel()?, targets.len());
    // SAFETY: the operands have been broadcast to the shape of the loop, have the core
    // dimensions of the signature with these sizes and the dtypes of the loop.
    unsafe {
        nest.run(|p, s, n| {
            steps[..nargs].copy_from_slice(&s[..nargs]);
            if let (Some(&ptr), Some(&step)) = (p.get(nargs), s.get(nargs)) {
                let mask = Mask { ptr, step };
                return run_masked(mask, &p[..nargs], &steps, n, |p, n| {
                    func(&ctx, p, &[n], &steps)
                });
            }
            dims[0] = n;
            func(&ctx, p, &dims, &steps)
        })?;
    }
    let mut flags = if no_fpe { FpFlags::EMPTY } else { fpe::take() };
    if report {
        errstate::report(&ufunc.name, std::mem::replace(&mut flags, FpFlags::EMPTY))?;
    }
    let mut outputs = Outputs::new();
    for (i, (op, target)) in ops.iter().zip(&targets).enumerate() {
        if let Some(op) = op
            && writes(i)
            && !op.storage().ptr_eq(target.storage())
        {
            copy_elements(target, op)?;
        }
        if i >= nin {
            outputs.push(op.as_ref().unwrap_or(target).clone());
        }
    }
    Ok((outputs, flags))
}

/// A call without dimensions but those of the core, and without conversions: it takes one run of the
/// loop and new outputs. The general way takes longer than the products of small matrices.
fn call_once(core: &Core, bound: &Bound, mut ops: Ops, report: bool) -> Result<(Outputs, FpFlags)> {
    let nin = core.ufunc.nin;
    for (i, op) in ops.iter_mut().enumerate().skip(nin) {
        let kept = core.dims(i).iter().filter(|dim| !core.missing[**dim]);
        let shape: Dims = kept.map(|dim| core.sizes[*dim].expect("the sizes are known")).collect();
        // SAFETY: the loop writes all elements.
        *op = Some(unsafe { NdArray::uninit(shape, &bound.dtypes[i], Order::C)? });
    }
    let mut dims: SmallVec<[usize; 8]> = SmallVec::from_elem(1, 1);
    dims.extend(core.sizes.iter().map(|n| n.unwrap_or(1)));
    let mut steps: SmallVec<[isize; 16]> = SmallVec::from_elem(0, ops.len());
    let mut args: SmallVec<[*mut u8; 4]> = SmallVec::new();
    for (i, op) in ops.iter().flatten().enumerate() {
        core.push_steps(i, op, &mut steps);
        args.push(op.data_ptr());
    }
    let no_fpe = bound.has(LoopFlags::NO_FPE);
    if !no_fpe {
        fpe::clear();
    }
    // SAFETY: the operands have the core dimensions of the signature with these sizes and the
    // dtypes of the loop.
    unsafe { bound.kernel()?(&bound.ctx(), &args, &dims, &steps)? };
    let mut flags = if no_fpe { FpFlags::EMPTY } else { fpe::take() };
    if report {
        errstate::report(&core.ufunc.name, std::mem::replace(&mut flags, FpFlags::EMPTY))?;
    }
    Ok((ops.into_iter().skip(nin).flatten().collect(), flags))
}

/// Does operand `i`, which is written, share memory with one that is read
/// (`NPY_ITER_COPY_IF_OVERLAP`)? It may be the same array, unless the loop writes results
/// before it has read everything it needs for them.
fn overlaps(core: &Core, ops: &[Option<NdArray>], i: usize, mask: Option<&NdArray>) -> bool {
    let ufunc = core.ufunc;
    let out = ops[i].as_ref().expect("a given operand");
    let conflicts = |(k, a): (usize, &NdArray)| {
        let same = !ufunc.separate_outputs
            // With other axes for the loop, an iteration would change the input of later ones.
            && core.remap[k] == core.remap[i]
            && a.data_ptr() == out.data_ptr()
            && a.shape() == out.shape()
            && a.strides() == out.strides()
            && a.dtype().is_same(out.dtype())
            && solve_may_have_internal_overlap(out, 1) == Overlap::No;
        !same && arrays_overlap(out, a)
    };
    let inputs = ops[..ufunc.nin].iter().enumerate();
    inputs.filter(|(k, _)| *k != i).filter_map(|(k, a)| Some((k, a.as_ref()?))).any(conflicts)
        || mask.is_some_and(|mask| arrays_overlap(out, mask))
}

/// The iteration without the core dimensions, which come after the first `loop_ndim` axes.
/// Axes that are `backward` are turned around.
fn outer_loop(
    data: &AxisData,
    order: &[usize],
    loop_ndim: usize,
    targets: &[NdArray],
    mask: Option<&NdArray>,
    backward: &[bool],
) -> Result<LoopNest> {
    let mut start: SmallVec<[*mut u8; 4]> =
        targets.iter().chain(mask).map(NdArray::data_ptr).collect();
    let mut strides: SmallVec<[Strides; 4]> = SmallVec::from_elem(Strides::new(), start.len());
    let mut shape = Dims::new();
    for &d in order.iter().filter(|d| **d < loop_ndim) {
        let n = data.shape[d];
        shape.push(n);
        for (op, start) in start.iter_mut().enumerate() {
            let stride = data.strides[op][d];
            if backward[d] {
                *start = start.wrapping_offset(stride * (n as isize - 1));
            }
            strides[op].push(if backward[d] { -stride } else { stride });
        }
    }
    if shape.iter().try_fold(1isize, |all, &n| all.checked_mul(n as isize)).is_none() {
        bail!(Value, "iterator is too large");
    }
    let ops: SmallVec<[(*mut u8, &[isize]); 4]> =
        start.iter().zip(&strides).map(|(p, s)| (*p, &s[..])).collect();
    Ok(LoopNest::new(&shape, &ops, NestOrder::C))
}
