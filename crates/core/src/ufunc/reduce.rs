//! Reductions: `ufunc.reduce` (`PyUFunc_Reduce`, `PyUFunc_GenericReduction`, `reduce_loop` in
//! `umath/ufunc_object.c`, `PyUFunc_ReduceWrapper` in `umath/reduction.c`, and the initial
//! values of `umath/legacy_array_method.c`).

pub(super) mod remap;

use rustynumpy_math::fpe::{self, FpFlags};
use smallvec::SmallVec;

use self::remap::{IterOp, OpAxis, fill_axis_data, new_temp_array};
use super::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts};
use super::call::{ArgSpec, Bound, as_mask, check_convertible, copy_elements};
use super::{Classes, Identity, LoopCtx, LoopDef, LoopFlags, LoopFn, UFunc};
use crate::args::{Axis, Casting, MAXDIMS, Order, Strides, normalize_axis_index};
use crate::array::overlap::{Overlap, arrays_overlap, solve_may_have_internal_overlap};
use crate::array::{NdArray, assign_with};
use crate::cast::{CastFlags, CastOpts, cast_error, cast_info, equiv_types, get_cast};
use crate::create::{IntoArray, assign_element, store_weak};
use crate::dtype::{TypeArg, TypeNum, can_cast_dtypes};
use crate::error::Result;
use crate::loops::kernel::{Mask, run_masked};
use crate::object::runtime;
use crate::operand::{Operand, WeakScalar};
use crate::scalar::Scalar;
use crate::strided::{LoopNest, NestOrder, best_axis_order};
use crate::{bail, errstate};

/// What a reduction starts from (`initial=`).
#[derive(Clone, Debug, Default)]
pub enum Initial {
    /// The identity of the operation, or the first element if there is none.
    #[default]
    Default,
    /// `initial=None`: the first element, even if there is an identity.
    None,
    /// This value. It is converted to the dtype of the result like an element that is
    /// assigned; a zero-dimensional array of objects stands for its object.
    Value(Operand),
}

impl<T: Into<Operand>> From<T> for Initial {
    fn from(value: T) -> Initial {
        Initial::Value(value.into())
    }
}

/// Keyword arguments of [`UFunc::reduce_with`].
#[derive(Clone, Debug)]
pub struct ReduceOpts {
    /// Axes to reduce over; 0 unless given, which is also fine without axes.
    pub axis: Axis,
    /// Class of the dtype to compute with. By default that of `out`, or of the array, except that
    /// sums and products of small integers are computed with `int64` or `uint64`.
    pub dtype: Option<TypeArg>,
    pub out: Option<NdArray>,
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    pub initial: Initial,
    /// A boolean array: the elements to include.
    pub where_: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ReduceOpts {
    fn default() -> Self {
        ReduceOpts {
            axis: Axis::One(0),
            dtype: None,
            out: None,
            keepdims: false,
            initial: Initial::Default,
            where_: None,
            __more: (),
        }
    }
}

/// The result of a reduction before everything has been reported and written.
pub(super) struct Finished {
    pub result: NdArray,
    pub flags: FpFlags,
    /// What still has to be copied to `result`, because that overlaps with an operand.
    pub copy: Option<NdArray>,
}

impl Finished {
    /// The loop has written `target`, which is `out` unless that was not given or could not
    /// be written directly.
    pub fn new(out: Option<&NdArray>, target: NdArray, flags: FpFlags) -> Finished {
        match out {
            Some(out) => {
                let copied = !out.storage().ptr_eq(target.storage());
                Finished { result: out.clone(), flags, copy: copied.then_some(target) }
            }
            None => Finished { result: target, flags, copy: None },
        }
    }
}

impl UFunc {
    /// Reduce `a` along `axis`: `np.add.reduce(a, axis)`. `None` means all axes.
    ///
    /// The result is an array without dimensions if no axes are left.
    pub fn reduce(&self, a: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
        self.reduce_with(a, &ReduceOpts { axis: axis.into(), ..<_>::default() })
    }

    /// [`UFunc::reduce`] with keyword arguments.
    pub fn reduce_with(&self, a: &NdArray, opts: &ReduceOpts) -> Result<NdArray> {
        let done = self.run_reduction(a, opts)?;
        errstate::report("reduce", done.flags)?;
        if let Some(copy) = &done.copy {
            copy_elements(copy, &done.result)?;
        }
        Ok(done.result)
    }

    /// Like [`UFunc::reduce_with`], but returns the floating point errors of the loop
    /// instead of handling them as `errstate` says.
    pub fn reduce_status(&self, a: &NdArray, opts: &ReduceOpts) -> Result<(NdArray, FpFlags)> {
        let done = self.run_reduction(a, opts)?;
        if let Some(copy) = &done.copy {
            copy_elements(copy, &done.result)?;
        }
        Ok((done.result, done.flags))
    }

    /// Can this ufunc reduce, accumulate, ...?
    pub(super) fn check_reducible(&self, method: &str) -> Result<()> {
        if self.signature.is_some() {
            bail!(Runtime, "Reduction not defined on ufunc with signature");
        }
        if self.nin != 2 {
            bail!(Value, "{method} only supported for binary functions");
        }
        if self.nout != 1 {
            bail!(Value, "{method} only supported for functions returning a single value");
        }
        Ok(())
    }

    /// The classes that `dtype=` fixes for a reduction.
    pub(super) fn reduction_classes(&self, dtype: Option<&TypeArg>) -> Result<Classes> {
        let mut classes = Classes::from_elem(None, 3);
        if let Some(dtype) = dtype {
            if let Some(instance) = dtype.instance() {
                super::call::check_instance(instance)?;
            }
            classes[0] = Some(dtype.class());
        }
        Ok(classes)
    }

    fn run_reduction(&self, a: &NdArray, opts: &ReduceOpts) -> Result<Finished> {
        self.check_reducible("reduce")?;
        let signature = self.reduction_classes(opts.dtype.as_ref())?;
        if let Some(out) = &opts.out {
            out.require_writeable("output array")?;
        }
        let mask = opts.where_.as_ref().map(as_mask).transpose()?;
        let axes = parse_axes(&opts.axis, a.ndim())?;
        let mut reduced: SmallVec<[bool; 4]> = SmallVec::from_elem(false, a.ndim());
        for &axis in &axes {
            if std::mem::replace(&mut reduced[axis], true) {
                bail!(Value, "duplicate value in 'axis'");
            }
        }
        let out = opts.out.as_ref();
        let arr = ArgSpec::Dtype(a.dtype());
        let out_dtype = out.map(NdArray::dtype);
        let bound =
            self.bind_reduction(arr, out_dtype, signature, false, Casting::Unsafe, "reduce")?;
        let work = Reduction { bound, reduced, out, mask, opts };
        if out.is_none()
            && work.mask.is_none()
            && !opts.keepdims
            && matches!(opts.initial, Initial::Default)
            && axes.len() == a.ndim()
            && let Some(done) = work.run_at_once(a)?
        {
            return Ok(done);
        }
        if let ([axis], [_, _]) = (&axes[..], a.shape())
            && out.is_none()
            && work.mask.is_none()
            && matches!(opts.initial, Initial::Default)
            && let Some(done) = work.run_on_matrix(a, *axis)?
        {
            return Ok(done);
        }
        work.run(a)
    }
}

/// The axes of a reduction in the order given (`_parse_axis`).
pub(super) fn parse_axes(axis: &Axis, ndim: usize) -> Result<SmallVec<[usize; 4]>> {
    match axis {
        Axis::None => Ok((0..ndim).collect()),
        // Sums of single elements are allowed for compatibility.
        Axis::One(0 | -1) if ndim == 0 => Ok(SmallVec::new()),
        Axis::One(axis) => Ok(SmallVec::from_slice(&[normalize_axis_index(*axis, ndim, None)?])),
        Axis::Many(axes) => {
            if axes.len() > MAXDIMS {
                bail!(Value, "too many values for 'axis'");
            }
            axes.iter().map(|axis| normalize_axis_index(*axis, ndim, None)).collect()
        }
    }
}

/// An old style loop with what it gets from its ufunc: whether elements may be reduced
/// in any order, and the value to start from (`PyArray_NewLegacyWrappingArrayMethod`).
pub(super) fn with_identity(mut def: LoopDef, identity: &Identity) -> LoopDef {
    if *identity != Identity::None {
        def.flags |= LoopFlags::REORDERABLE;
    }
    if !matches!(identity, Identity::None | Identity::Reorderable) {
        def.initial.get_or_insert(identity_of_ufunc);
    }
    def
}

/// Write the identity of the ufunc (`get_initial_from_ufunc`).
unsafe fn identity_of_ufunc(ctx: &LoopCtx, reduction_is_empty: bool, out: *mut u8) -> Result<bool> {
    let dtype = &ctx.dtypes[0];
    let unsigned = ctx.dtypes[1].num().is_unsigned();
    let is_object = dtype.num() == TypeNum::Object;
    if !unsigned && is_object && !reduction_is_empty {
        // `add` of objects that are not numbers works as long as there is something to add.
        return Ok(false);
    }
    if let (true, Identity::False | Identity::True) = (is_object, &ctx.ufunc.identity) {
        let value = Scalar::Bool(ctx.ufunc.identity == Identity::True);
        // SAFETY: the caller provides an initialised element of the dtype.
        unsafe { runtime().from_scalar(&value)?.store(out) };
        return Ok(true);
    }
    let value = match &ctx.ufunc.identity {
        Identity::None | Identity::Reorderable => return Ok(false),
        Identity::Zero | Identity::False => WeakScalar::Int(0.into()),
        Identity::One | Identity::True => WeakScalar::Int(1.into()),
        Identity::MinusOne if unsigned => {
            // All bits are set.
            let all = NdArray::from_elem(-1i64);
            // SAFETY: the caller provides an initialised element of the dtype.
            unsafe { crate::cast::cast_raw(all.dtype(), dtype, all.data_ptr(), out)? };
            return Ok(true);
        }
        Identity::MinusOne => WeakScalar::Int((-1).into()),
        Identity::MinusInfinity => WeakScalar::Float(f64::NEG_INFINITY),
        Identity::Object => {
            let Some(value) = ctx.ufunc.object_identity() else { return Ok(false) };
            // SAFETY: as above; the only loop of the ufunc works on objects.
            unsafe { value.store(out) };
            return Ok(true);
        }
    };
    // SAFETY: as above.
    unsafe { store_weak(&value, dtype, out)? };
    Ok(true)
}

/// A reduction whose loop is known.
struct Reduction<'a> {
    bound: Bound<'a>,
    /// Which axes of the operand disappear.
    reduced: SmallVec<[bool; 4]>,
    out: Option<&'a NdArray>,
    mask: Option<NdArray>,
    opts: &'a ReduceOpts,
}

impl Reduction<'_> {
    /// Reduce everything with a single run of the loop, if the elements lie in a row
    /// (`try_reduce_contiguous`).
    fn run_at_once(&self, a: &NdArray) -> Result<Option<Finished>> {
        let dtypes = &self.bound.dtypes;
        let mut n = a.size();
        let straight = a.ndim() <= 1 || a.is_c_contiguous() || a.is_f_contiguous();
        if n == 0
            || !straight
            || a.ndim() > 1 && !self.bound.has(LoopFlags::REORDERABLE)
            || !self.is_plain(a)
        {
            return Ok(None);
        }
        let itemsize = dtypes[0].itemsize();
        let result = NdArray::zeros((), &dtypes[0])?;
        let ctx = self.bound.ctx();
        let (mut from, to) = (a.data_ptr(), result.data_ptr());
        let step = match a.strides() {
            [step] => *step,
            _ => itemsize as isize,
        };
        // SAFETY: `to` is an element of its own, and `from` runs over the elements of `a`.
        unsafe {
            let started = match self.bound.def.initial {
                Some(initial) => initial(&ctx, false, to)?,
                None => false,
            };
            if !started {
                std::ptr::copy_nonoverlapping(from, to, itemsize);
                from = from.wrapping_offset(step);
                n -= 1;
            }
            let mut flags = FpFlags::EMPTY;
            if n > 0 {
                let func = self.bound.kernel()?;
                let no_fpe = self.bound.has(LoopFlags::NO_FPE);
                if !no_fpe {
                    fpe::clear();
                }
                func(&ctx, &[to, from, to], &[n], &[0, step, 0])?;
                if !no_fpe {
                    flags = fpe::get();
                }
            }
            Ok(Some(Finished { result, flags, copy: None }))
        }
    }

    /// Are the elements of `a` numbers that the loop can use as they are, also as results?
    fn is_plain(&self, a: &NdArray) -> bool {
        let dtypes = &self.bound.dtypes;
        (dtypes[0].num().is_number() || dtypes[0].num().is_bool())
            && a.is_aligned()
            && a.dtype().is_same(&dtypes[1])
            && dtypes[0].is_same(&dtypes[1])
    }

    /// Reduce a matrix along one axis. This does the same as [`Self::run`]
    /// without its preparations: there is nothing to convert, and then the iterator of
    /// NumPy has the loop run along one axis at a time.
    fn run_on_matrix(&self, a: &NdArray, axis: usize) -> Result<Option<Finished>> {
        let &[rows, columns] = a.shape() else { return Ok(None) };
        if rows < 2 || columns < 2 || !self.is_plain(a) {
            return Ok(None);
        }
        let dtype = &self.bound.dtypes[0];
        let itemsize = dtype.itemsize();
        let kept = 1 - axis;
        let (mut n, by) = (a.shape()[axis], a.strides()[axis]);
        let (n_kept, by_kept) = (a.shape()[kept], a.strides()[kept]);
        let order = best_axis_order(a.shape(), &[&[0, 0], a.strides()]);
        let (ctx, func) = (self.bound.ctx(), self.bound.kernel()?);
        let mut from = a.data_ptr();
        // SAFETY: all elements are written below. The pointers stay inside of `a` and of the
        // result, which holds one number per element along the axis that is kept.
        unsafe {
            let result = if self.opts.keepdims {
                let mut shape = [1, 1];
                shape[kept] = n_kept;
                NdArray::uninit_axis_order(&shape, dtype, &order)?
            } else {
                NdArray::uninit_numbers(&[n_kept], dtype, Order::C)?
            };
            let to = result.data_ptr();
            let place = |k: usize| to.wrapping_add(k * itemsize);
            let started = match self.bound.def.initial {
                Some(initial) => {
                    std::ptr::write_bytes(to, 0, itemsize);
                    initial(&ctx, false, to)?
                }
                None => false,
            };
            if started {
                repeat_first(to, itemsize, n_kept);
            } else {
                for k in 0..n_kept {
                    let first = from.wrapping_offset(k as isize * by_kept);
                    std::ptr::copy_nonoverlapping(first, place(k), itemsize);
                }
                from = from.wrapping_offset(by);
                n -= 1;
            }

            let no_fpe = self.bound.has(LoopFlags::NO_FPE);
            if !no_fpe {
                fpe::clear();
            }
            let along = order[1] == axis;
            let (outer, inner) = if along { (n_kept, n) } else { (n, n_kept) };
            for k in 0..outer {
                let (from, to, steps) = if along {
                    (from.wrapping_offset(k as isize * by_kept), place(k), [0, by, 0])
                } else {
                    let step = itemsize as isize;
                    (from.wrapping_offset(k as isize * by), to, [step, by_kept, step])
                };
                func(&ctx, &[to, from, to], &[inner], &steps)?;
            }
            let flags = if no_fpe { FpFlags::EMPTY } else { fpe::get() };
            Ok(Some(Finished { result, flags, copy: None }))
        }
    }

    /// The general case (`PyUFunc_ReduceWrapper`).
    #[inline(never)]
    fn run(&self, a: &NdArray) -> Result<Finished> {
        let ndim = a.ndim();
        let name = self.bound.ufunc.name();
        let dtypes = &self.bound.dtypes;
        if !self.bound.has(LoopFlags::REORDERABLE)
            && self.reduced.iter().filter(|r| **r).count() > 1
        {
            bail!(
                Value,
                "reduction operation '{name}' is not reorderable, so at most one axis may be \
                 specified"
            );
        }
        let mut left = 0;
        let mut next = || {
            left += 1;
            left - 1
        };
        let axes: SmallVec<[OpAxis; 4]> = (self.reduced.iter())
            .map(|reduced| match reduced {
                true => OpAxis::Reduced(self.opts.keepdims.then(&mut next)),
                false => OpAxis::Own(next()),
            })
            .collect();
        if let Some(out) = self.out
            && out.ndim() != left
        {
            let hint = " (must match the operand's when keepdims=True)";
            bail!(
                Value,
                "output parameter for reduction operation {name} has the wrong number of \
                 dimensions: Found {} but expected {left}{}",
                out.ndim(),
                if self.opts.keepdims { hint } else { "" }
            );
        }

        // How the iterator runs over the operands.
        let mut ops: SmallVec<[IterOp; 3]> = SmallVec::new();
        ops.push(IterOp { no_broadcast: false, ..IterOp::output(self.out, Some(&axes)) });
        ops.push(IterOp { no_broadcast: true, ..IterOp::input(a, None) });
        ops.extend(self.mask.iter().map(|m| IterOp::input(m, None)));
        let mut data = fill_axis_data(&ops, ndim, None, false)?;
        let Some(size) = data.size else { bail!(Value, "iterator is too large") };
        let order = data.k_order();
        if let Some(out) = self.out {
            check_convertible(0, out, &dtypes[0], true)?;
        }
        check_convertible(1, a, &dtypes[1], false)?;
        let overlaps = |out: &NdArray| {
            arrays_overlap(out, a) || self.mask.as_ref().is_some_and(|m| arrays_overlap(out, m))
        };
        self.check_conversions(a)?;
        // SAFETY (both allocations): the initial values are written below.
        let target = match self.out {
            None => unsafe { new_temp_array(&data, &order, Some(&axes), None, &dtypes[0])? },
            Some(out) if overlaps(out) => {
                let (axes, own) = (Some(&axes[..]), Some(out.shape()));
                let copy = unsafe { new_temp_array(&data, &order, axes, own, &dtypes[0])? };
                copy_elements(out, &copy)?;
                copy
            }
            Some(out) => out.clone(),
        };
        data.replace(0, &target, Some(&axes));
        let fits = a.is_aligned() && equiv_types(a.dtype(), &dtypes[1]);
        let converted = match ndim {
            // Operands without axes are converted before the loop.
            0 if !fits => Some(super::call::converted(a, &dtypes[1])?),
            _ => None,
        };
        let arr = converted.as_ref().unwrap_or(a);

        let shape: SmallVec<[usize; 4]> = order.iter().map(|&d| data.shape[d]).collect();
        let strides: SmallVec<[Strides; 4]> =
            data.strides.iter().map(|s| order.iter().map(|&d| s[d]).collect()).collect();
        let op = |array: &NdArray, i: usize| (array.data_ptr(), array.is_aligned(), i);
        let mut buffered: SmallVec<[BufferedOp; 3]> = SmallVec::new();
        for ((ptr, aligned, i), dtype) in
            [(op(&target, 0), target.dtype()), (op(arr, 1), arr.dtype())]
        {
            buffered.push(BufferedOp {
                ptr,
                strides: &strides[i],
                aligned,
                dtype,
                loop_dtype: &dtypes[i],
                access: if i == 0 { Access::ReadWrite } else { Access::Read },
                masked: false,
                reduces: data.reduces[i],
            });
        }
        if let Some(mask) = &self.mask {
            buffered.push(BufferedOp {
                ptr: mask.data_ptr(),
                strides: &strides[2],
                aligned: true,
                dtype: mask.dtype(),
                loop_dtype: mask.dtype(),
                access: Access::Read,
                masked: false,
                reduces: false,
            });
        }
        let opts = BufferedOpts {
            order: NestOrder::C,
            bufsize: errstate::current()?.bufsize,
            grow_inner: true,
            mask: None,
        };
        let nest = BufferedNest::new(&shape, &buffered, opts)?;
        drop(buffered);
        let initial = self.initial_value(size == 0)?;
        let func = self.bound.kernel()?;

        // Errors of the first conversion count here as well if there was anything to convert.
        let no_fpe = self.bound.has(LoopFlags::NO_FPE)
            && converted.is_none()
            && nest.flags().contains(CastFlags::NO_FPE);
        if !no_fpe {
            fpe::clear();
        }
        let mut skip = 0;
        match &initial {
            Some(initial) => fill(&target, initial)?,
            None if self.mask.is_some() => bail!(
                Value,
                "reduction operation '{name}' does not have an identity, so to use a where mask \
                 one has to specify 'initial'"
            ),
            None => {
                let first = self.first_elements(a)?;
                skip = first.size();
                let (from, to) = (first.dtype(), target.dtype());
                if cast_info(from, to)?.is_none() {
                    return Err(cast_error(from, to, Casting::Unsafe, first.ndim() == 0));
                }
                // Even if there is nothing to copy, this warns about lost imaginary parts.
                write(&first, &target)?;
            }
        }
        if size > 0 {
            self.run_loop(func, nest, skip)?;
        }
        let flags = if no_fpe { FpFlags::EMPTY } else { fpe::get() };
        Ok(Finished::new(self.out, target, flags))
    }

    /// The iterator refuses conversions that do not exist (`npyiter_check_casting`).
    fn check_conversions(&self, a: &NdArray) -> Result<()> {
        let dtypes = &self.bound.dtypes;
        let operands = [(self.out.map(NdArray::dtype), &dtypes[0]), (Some(a.dtype()), &dtypes[1])];
        for (i, (dtype, wanted)) in operands.into_iter().enumerate() {
            let Some(dtype) = dtype.filter(|dtype| !equiv_types(dtype, wanted)) else { continue };
            if !can_cast_dtypes(dtype, wanted, Casting::Unsafe) {
                bail!(
                    Type,
                    "Iterator operand {i} dtype could not be cast from {dtype:?} to {wanted:?} \
                     according to the rule 'unsafe'"
                );
            }
            if i == 0 && !can_cast_dtypes(wanted, dtype, Casting::Unsafe) {
                bail!(
                    Type,
                    "Iterator requested dtype could not be cast from {wanted:?} to {dtype:?}, the \
                     operand {i} dtype, according to the rule 'unsafe'"
                );
            }
        }
        Ok(())
    }

    /// Run the loop over all elements, except for the first `skip` ones of the reductions,
    /// which have been copied to the result (`reduce_loop`).
    fn run_loop(&self, func: LoopFn, mut nest: BufferedNest, mut skip: usize) -> Result<()> {
        let ctx = self.bound.ctx();
        // SAFETY: the operands have been broadcast to the common shape. The result does not
        // overlap with the others and holds initial values, as the loop expects.
        unsafe {
            nest.run(|run| {
                let (out, step) = (run.ptrs[0], run.steps[0]);
                let (mut from, by) = (run.ptrs[1], run.steps[1]);
                let mut n = run.n;
                if skip > 0 && run.is_first_visit(0) {
                    if step == 0 {
                        n -= 1;
                        skip -= 1;
                        from = from.wrapping_offset(by);
                    } else {
                        skip -= n;
                        n = 0;
                    }
                }
                if n == 0 {
                    return Ok(());
                }
                let (args, steps) = ([out, from, out], [step, by, step]);
                match run.ptrs.get(2) {
                    None => func(&ctx, &args, &[n], &steps),
                    Some(&ptr) => {
                        let mask = Mask { ptr, step: run.steps[2] };
                        run_masked(mask, &args, &steps, n, |p, n| func(&ctx, p, &[n], &steps))
                    }
                }
            })
        }
    }

    /// The value to start from, as an element of the dtype of the loop.
    fn initial_value(&self, empty: bool) -> Result<Option<NdArray>> {
        let value = NdArray::zeros((), &self.bound.dtypes[0])?;
        match &self.opts.initial {
            Initial::None => return Ok(None),
            // The element is meant, not the array.
            Initial::Value(Operand::Array(given))
                if value.dtype().num() == TypeNum::Object && given.ndim() == 0 =>
            {
                value.assign(given)?;
            }
            Initial::Value(Operand::Array(given)) => {
                assign_element(&value, &given.clone().into_nested())?;
            }
            // SAFETY (both blocks): the array holds one element of its dtype.
            Initial::Value(Operand::Weak(given)) => unsafe {
                store_weak(given, value.dtype(), value.data_ptr())?;
            },
            Initial::Default => {
                let Some(initial) = self.bound.def.initial else { return Ok(None) };
                if !unsafe { initial(&self.bound.ctx(), empty, value.data_ptr())? } {
                    return Ok(None);
                }
            }
        }
        Ok(Some(value))
    }

    /// The first elements along the reduced axes, in the shape of the result
    /// (`PyArray_CopyInitialReduceValues`).
    fn first_elements(&self, a: &NdArray) -> Result<NdArray> {
        let (mut shape, mut strides) = (SmallVec::new(), Strides::new());
        for (axis, &reduced) in self.reduced.iter().enumerate() {
            let n = a.shape()[axis];
            if !reduced {
                shape.push(n);
                strides.push(a.strides()[axis]);
                continue;
            }
            if n == 0 {
                bail!(
                    Value,
                    "zero-size array to reduction operation {} which has no identity",
                    self.bound.ufunc.name()
                );
            }
            if self.opts.keepdims {
                shape.push(1);
                strides.push(0);
            }
        }
        a.view_layout(0, shape, strides)
    }
}

/// Copy the first of `n` elements in a row to the others.
///
/// # Safety
/// The first element must be initialised and the memory writeable. The elements must not hold
/// references.
unsafe fn repeat_first(first: *mut u8, itemsize: usize, n: usize) {
    let mut done = 1;
    while done < n {
        let more = done.min(n - done);
        // SAFETY: `done + more <= n`, and the two parts do not overlap.
        unsafe {
            let next = first.wrapping_add(done * itemsize);
            std::ptr::copy_nonoverlapping(first, next, more * itemsize);
        }
        done += more;
    }
}

/// Write one value to all elements (`raw_array_assign_scalar`).
fn fill(target: &NdArray, value: &NdArray) -> Result<()> {
    let (dtype, n) = (target.dtype(), target.size());
    if n > 0
        && dtype.num().is_number()
        && dtype.is_same(value.dtype())
        && (target.is_c_contiguous() || target.is_f_contiguous())
    {
        let itemsize = dtype.itemsize();
        // SAFETY: numbers of the same dtype, one after the other from `data_ptr` on.
        unsafe {
            std::ptr::copy_nonoverlapping(value.data_ptr(), target.data_ptr(), itemsize);
            repeat_first(target.data_ptr(), itemsize, n);
        }
        return Ok(());
    }
    let zeros = SmallVec::from_elem(0, target.ndim());
    let value = value.view_layout(0, SmallVec::from_slice(target.shape()), zeros)?;
    write(&value, target).map(drop)
}

/// Copy elements between arrays that do not overlap. The floating point errors of the cast
/// are reported and also returned; `None` if it leaves the status flags alone.
///
/// The status flags stay set, as in NumPy: an error of the first conversion counts for the
/// loop as well, unless the kernel clears them.
pub(super) fn write(from: &NdArray, to: &NdArray) -> Result<Option<FpFlags>> {
    if solve_may_have_internal_overlap(to, 1) != Overlap::No {
        // Which value stays depends on the order.
        assign_with(to, from, Casting::Unsafe, None)?;
        return Ok(None);
    }
    let cast = get_cast(from.dtype(), to.dtype(), CastOpts::default())?;
    let ops = [(from.data_ptr(), from.strides()), (to.data_ptr(), to.strides())];
    let nest = LoopNest::new(from.shape(), &ops, NestOrder::Like(1));
    // NumPy excludes errors only between types that differ in name or byte order alone.
    let (a, b) = (from.dtype(), to.dtype());
    let numbers = [a, b].iter().all(|d| d.num().is_number() || d.num().is_bool());
    let converts = numbers && (a.kind(), a.itemsize()) != (b.kind(), b.itemsize());
    let no_fpe = cast.flags.contains(CastFlags::NO_FPE) && !converts;
    if !no_fpe {
        fpe::clear();
    }
    // SAFETY: both arrays have this shape and do not overlap.
    unsafe { nest.run(|p, s, n| cast.call(p[0], s[0], p[1], s[1], n))? };
    if no_fpe {
        // NumPy also clears the flags for conversions of numbers that cannot fail, such as
        // those to booleans, unless only the byte order changes.
        let (from, to) = (from.dtype(), to.dtype());
        let converts = from.num().is_number()
            && to.num().is_number()
            && (from.kind(), from.itemsize()) != (to.kind(), to.itemsize());
        return Ok(converts.then_some(FpFlags::EMPTY));
    }
    let flags = fpe::get();
    errstate::report("cast", flags)?;
    Ok(Some(flags))
}
