//! Broadcasting and execution (`check_for_trivial_loop`,
//! `try_trivial_single_output_loop`, `execute_ufunc_loop` in `umath/ufunc_object.c`, and
//! the parts of `multiarray/nditer_constr.c` that they use).

use std::borrow::Cow;

use rustynumpy_math::fpe::{self, FpFlags};
use smallvec::SmallVec;

use super::bind::Bound;
use super::operand::{Held, Slot, same_number};
use super::{
    Conversion, Outputs, UFuncOpts, check_convertible, check_writable, conversion, copy_elements,
};
use crate::args::{Dims, MAXARGS, Order, Strides, fmt_shape};
use crate::array::NdArray;
use crate::array::overlap::{Overlap, arrays_overlap, solve_may_have_internal_overlap};
use crate::cast::{CastFlags, equiv_types};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::loops::kernel::{Mask, run_masked};
use crate::operand::Operand;
use crate::strided::{LoopNest, NestOrder, best_axis_order};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts, buffer_dtype};
use crate::ufunc::dispatch::LoopRef;
use crate::ufunc::{LoopCtx, LoopFlags, LoopFn};
use crate::{bail, errstate};

/// A call whose loop is known, with checked arguments.
pub(in crate::ufunc) struct Settled<'a> {
    pub bound: Bound<'a>,
    /// The inputs, not converted yet.
    pub held: SmallVec<[Held<'a>; 3]>,
    pub out: &'a [Option<NdArray>],
    pub mask: Option<NdArray>,
    pub opts: &'a UFuncOpts,
}

/// Up to this many operands are covered by a single run.
pub(super) const MAX_FLAT: usize = 5;

/// An input that is ready for the loop: aligned and of its dtype.
#[derive(Clone, Copy)]
pub(super) struct Flat<'a> {
    ptr: *mut u8,
    /// `None` for a single element on the stack.
    array: Option<&'a NdArray>,
}

impl<'a> Flat<'a> {
    #[inline]
    pub fn array(a: &'a NdArray) -> Flat<'a> {
        Flat { ptr: a.data_ptr(), array: Some(a) }
    }
    #[inline]
    pub fn element(slot: &'a Slot) -> Flat<'a> {
        Flat { ptr: slot.ptr(), array: None }
    }
}

/// Do `n` elements of up to `itemsize` bytes at these addresses and steps lie in separate
/// blocks of memory? A quick answer for most calls.
#[inline]
fn apart(a: (*mut u8, isize), b: (*mut u8, isize), n: usize, itemsize: usize) -> bool {
    let range = |(p, step): (*mut u8, isize)| {
        let (first, reach) = (p as isize, step.wrapping_mul(n as isize - 1));
        (first + reach.min(0), first + reach.max(0) + itemsize as isize)
    };
    let ((a_start, a_end), (b_start, b_end)) = (range(a), range(b));
    a_end <= b_start || b_end <= a_start
}

/// Do everything with a single run of the loop, if the operands allow it
/// (`try_trivial_single_output_loop`).
///
/// Returns the floating point errors, and a new output in `result`: moving that around
/// takes longer than adding a few numbers. `None` means that the operands do not allow it.
/// `reuse`: the operands of the call if nobody needs them afterwards.
#[inline(always)]
pub(super) fn run_flat<const N: usize>(
    ctx: &LoopCtx,
    func: LoopFn,
    loop_flags: LoopFlags,
    inputs: [Flat; N],
    out: Option<&NdArray>,
    order: Order,
    reuse: Option<&[Operand]>,
    result: &mut Option<NdArray>,
) -> Result<Option<FpFlags>> {
    const { assert!(N < MAX_FLAT) };
    let no_fpe = loop_flags.contains(LoopFlags::NO_FPE);
    let dtypes = &ctx.dtypes[..=N];
    let mut ptrs = [std::ptr::null_mut(); MAX_FLAT];
    let mut steps = [0isize; MAX_FLAT];
    // C and Fortran order are still possible.
    let (mut c, mut f) = (order != Order::F, order != Order::C);
    let mut shape: &[usize] = &[];
    for i in 0..=N {
        let array = if i < N {
            ptrs[i] = inputs[i].ptr;
            let Some(array) = inputs[i].array else { continue };
            array
        } else {
            let Some(out) = out else { break };
            ptrs[i] = out.data_ptr();
            out
        };
        let (own, strides) = (array.shape(), array.strides());
        if let (&[n], &[step]) = (own, strides) {
            match *shape {
                [] => shape = own,
                [m] if m == n => {}
                _ => return Ok(None),
            }
            steps[i] = step;
        } else if i == N || !own.is_empty() {
            if shape.is_empty() {
                shape = own;
            } else if own != shape {
                return Ok(None);
            }
            c &= array.is_c_contiguous();
            f &= array.is_f_contiguous();
            if !c && !f {
                return Ok(None);
            }
            steps[i] = array.itemsize() as isize;
        }
    }
    let n = if let [n] = *shape { n } else { shape.iter().product() };
    let dtype = &dtypes[N];
    match out {
        Some(out) => {
            let step = steps[N];
            if shape.len() == 1 && step < dtype.itemsize() as isize && step != 0 {
                return Ok(None);
            }
            let mut in_place = false;
            for i in 0..N {
                let Some(a) = inputs[i].array else { continue };
                let same = ptrs[i] == ptrs[N]
                    && steps[i] == step
                    && a.itemsize() == out.itemsize()
                    && (n != 1 || a.strides() == out.strides());
                let item = a.itemsize().max(out.itemsize());
                let far = n > 0 && apart((ptrs[i], steps[i]), (ptrs[N], step), n, item);
                if !same && !far && arrays_overlap(out, a) {
                    let ahead = if steps[i] < 0 {
                        ptrs[i] <= ptrs[N]
                    } else {
                        steps[i] >= step && step != 0 && ptrs[i] >= ptrs[N]
                    };
                    if n == 1 || !ahead || !loop_flags.contains(LoopFlags::READS_AHEAD) {
                        return Ok(None);
                    }
                }
                in_place |= same;
            }
            if in_place && step == 0 && n > 1 {
                // All results go to one element, but NumPy reads the input before the first one.
                return Ok(None);
            }
            if in_place && n == 1 {
                // NumPy leaves this to its iterator, where single elements have no step and
                // operands with unequal strides are copied. It shows in `clip`, which has another
                // rule for equal numbers without steps.
                steps = [0; MAX_FLAT];
            }
        }
        None => {
            let new = match reuse.and_then(|ops| recycled(ops, dtype, shape, c)) {
                Some(new) => new,
                // SAFETY: the loop writes all elements before anybody reads them. If it
                // fails, the array is dropped.
                None => unsafe {
                    let order = if c { Order::C } else { Order::F };
                    if dtype.num().is_number() || dtype.num().is_bool() {
                        NdArray::uninit_numbers(shape, dtype, order)?
                    } else {
                        NdArray::uninit(Dims::from_slice(shape), dtype, order)?
                    }
                },
            };
            ptrs[N] = new.data_ptr();
            // A function of one number is where NumPy avoids vectors (`try_trivial_scalar_call`).
            let scalar = N == 1 && shape.is_empty();
            steps[N] = if scalar { 0 } else { dtype.itemsize() as isize };
            *result = Some(new);
        }
    }
    let mut flags = FpFlags::EMPTY;
    if n > 0 {
        if !no_fpe {
            fpe::clear();
        }
        // SAFETY: all operands have `n` elements at these steps, are aligned and have the
        // dtypes of the loop. The output is one of the inputs or apart from all of them, or
        // the loop permits that they are ahead of it.
        unsafe { func(ctx, &ptrs[..=N], &[n], &steps[..=N])? };
        if !no_fpe {
            flags = fpe::get();
        }
    }
    Ok(Some(flags))
}

impl<'a> Settled<'a> {
    /// Run an elementwise loop, and return the floating point errors it raised.
    ///
    /// `reuse`: the operands of the call if nobody needs them afterwards. `reports`: the
    /// caller hands the errors to [`errstate::report`]. That has to happen earlier for an
    /// output that is written through a copy, because it stays as it is after an exception.
    pub fn run(mut self, reuse: Option<&[Operand]>, reports: bool) -> Result<(Outputs, FpFlags)> {
        self.forget_overflow();
        if self.mask.is_some() {
            if self.bound.ufunc.nargs() + 1 > MAXARGS {
                bail!(Value, "Too many operands when including where= parameter");
            }
            return self.run_nest(reports);
        }
        let nin = self.held.len();
        if self.prepare()? && self.bound.ufunc.nout() == 1 && (1..MAX_FLAT).contains(&nin) {
            let (mut result, out) = (None, self.given(0));
            let done = match nin {
                1 => self.run_once::<1>(reuse, &mut result)?,
                2 => self.run_once::<2>(reuse, &mut result)?,
                3 => self.run_once::<3>(reuse, &mut result)?,
                _ => self.run_once::<4>(reuse, &mut result)?,
            };
            if let Some(flags) = done {
                let out = out.cloned().or(result);
                return Ok((out.into_iter().collect(), flags));
            }
        }
        self.run_nest(reports)
    }

    /// An overflow of a number that became an array has been reported. A loop over objects that made
    /// this call must not find it again, whether or not the loop of this call has a use for the
    /// flags. Only without elements NumPy does not clear them.
    #[inline]
    fn forget_overflow(&self) {
        let converted = |op: &Held| matches!(op, Held::Owned(_)) && op.shape().is_empty();
        if self.held.iter().any(converted) && !self.held.iter().any(|op| op.shape().contains(&0)) {
            fpe::clear();
        }
    }

    /// Could a single run of the loop do? Small inputs are converted to the dtype of
    /// the loop for this (`check_for_trivial_loop`).
    #[inline]
    pub fn prepare(&mut self) -> Result<bool> {
        for (i, want) in self.bound.dtypes.iter().enumerate().take(self.held.len()) {
            let op = &self.held[i];
            if same_number(op.dtype(), want) && op.is_aligned() {
                continue;
            }
            let copies = match conversion(op.dtype(), want, self.opts.casting)? {
                Conversion::None => !op.is_aligned(),
                Conversion::Allowed => true,
                Conversion::Refused if self.bound.has(LoopFlags::FORCE_CAST_INPUTS) => {
                    !op.is_aligned() || !equiv_types(op.dtype(), want)
                }
                Conversion::Refused => return Ok(false),
            };
            if copies {
                let small = match op.shape() {
                    [] => true,
                    [n] => *n <= errstate::current()?.bufsize,
                    _ => false,
                };
                if !small {
                    return Ok(false);
                }
                self.held[i] = op.converted(want)?;
            }
        }
        for (out, want) in self.out.iter().zip(&self.bound.dtypes[self.held.len()..]) {
            let Some(out) = out else { continue };
            // NumPy asks for the conversion from the output, as if it were read. It matters for
            // times without a unit, which are written to as they are.
            let time = want.num().is_datetime();
            let (from, to) = if time { (out.dtype(), want) } else { (want, out.dtype()) };
            // A longer string can be seen as a shorter one, but not be written as one.
            let same = want.itemsize() == out.itemsize()
                && matches!(conversion(from, to, self.opts.casting)?, Conversion::None);
            if !same || !out.is_aligned() {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// [`run_flat`] for `N` inputs that need no conversion.
    #[inline(never)]
    fn run_once<const N: usize>(
        &self,
        reuse: Option<&[Operand]>,
        result: &mut Option<NdArray>,
    ) -> Result<Option<FpFlags>> {
        // Whether a missing kernel matters depends on the shapes, which are left to the
        // general case.
        let Ok(func) = self.bound.kernel() else { return Ok(None) };
        let held = &self.held;
        let flat =
            std::array::from_fn(|i| Flat { ptr: held[i].data_ptr(), array: held[i].array() });
        let flags = self.bound.def.flags;
        let (out, order) = (self.given(0), self.opts.order);
        run_flat::<N>(&self.bound.ctx(), func, flags, flat, out, order, reuse, result)
    }

    /// The general case (`execute_ufunc_loop`).
    #[inline(never)]
    fn run_nest(&mut self, reports: bool) -> Result<(Outputs, FpFlags)> {
        let nin = self.held.len();
        let nargs = self.bound.dtypes.len();
        let nop = nargs + self.mask.is_some() as usize;
        self.validate()?;
        let mut shape = self.broadcast_shape()?;
        for (i, want) in self.bound.dtypes.iter().enumerate().skip(nin) {
            if let Some(out) = self.given(i - nin) {
                // With a mask, elements that are left out are read and written back.
                match self.mask {
                    Some(_) => check_convertible(i, out, want, true)?,
                    None => check_writable(i, out, want)?,
                }
            }
        }
        for (op, want) in self.held.iter_mut().zip(&self.bound.dtypes) {
            if op.shape().is_empty() && !(op.is_aligned() && equiv_types(op.dtype(), want)) {
                *op = op.converted(want)?;
            }
        }

        // Order of iteration, and of the memory of new outputs.
        let mut strides: SmallVec<[Strides; 4]> = SmallVec::new();
        for i in 0..nop {
            strides.push(match self.layout(i) {
                Some((own, st)) => aligned_strides(&shape, own, st),
                None => SmallVec::from_elem(0, shape.len()),
            });
        }
        let new_output = (0..self.bound.ufunc.nout()).any(|i| self.given(i).is_none());
        let fortran = match self.opts.order {
            Order::F => true,
            Order::A => self.all_fortran(),
            _ => false,
        };
        let axes: SmallVec<[usize; 4]> = match self.opts.order {
            Order::K if shape.len() > 1 => {
                let all: SmallVec<[&[isize]; 4]> = strides.iter().map(|s| &s[..]).collect();
                best_axis_order(&shape, &all)
            }
            _ if fortran => (0..shape.len()).rev().collect(),
            _ => (0..shape.len()).collect(),
        };
        let order = if self.opts.order == Order::K { NestOrder::KNoFlip } else { NestOrder::C };
        // Axes that are walked from their end. The operands decide, not copies of them: these are
        // walked backwards then, in steps that some loops calculate in another way for.
        let may_flip = self.opts.order == Order::K && !new_output;
        let backwards: SmallVec<[usize; 4]> = (0..shape.len())
            .filter(|&d| {
                let mut steps = strides.iter().map(|s| s[d]);
                may_flip && steps.clone().all(|s| s <= 0) && steps.any(|s| s < 0)
            })
            .collect();

        // Outputs: new ones, given ones, and copies of those that overlap with an input.
        let mut outputs = Outputs::new();
        let mut targets: SmallVec<[NdArray; 2]> = SmallVec::new();
        for i in 0..self.bound.ufunc.nout() {
            let dtype = &self.bound.dtypes[nin + i];
            let Some(out) = self.given(i) else {
                let new = new_array(&shape, dtype, &axes, self.mask.is_some())?;
                strides[nin + i] = aligned_strides(&shape, &shape, new.strides());
                outputs.push(new.clone());
                targets.push(new);
                continue;
            };
            outputs.push(out.clone());
            if !self.must_copy(i, &targets) {
                targets.push(out.clone());
                continue;
            }
            // SAFETY: the loop writes all elements, or they are copied first.
            let copy = unsafe { NdArray::uninit_k_order(out.shape(), dtype, &[out.strides()])? };
            if self.mask.is_some() {
                copy_elements(out, &copy)?;
            }
            strides[nin + i] = aligned_strides(&shape, copy.shape(), copy.strides());
            targets.push(copy);
        }
        // Even without elements, conversions warn about lost imaginary parts.
        if fortran {
            shape.reverse();
            strides.iter_mut().for_each(|s| s.reverse());
        }
        let mut ptrs: SmallVec<[*mut u8; 4]> = self.held.iter().map(Held::data_ptr).collect();
        ptrs.extend(targets.iter().chain(&self.mask).map(NdArray::data_ptr));
        for d in backwards {
            for (ptr, st) in ptrs.iter_mut().zip(&mut strides) {
                *ptr = ptr.wrapping_offset(st[d] * (shape[d] as isize - 1));
                st[d] = -st[d];
            }
        }
        let mut flags = self.run_over(&shape, &ptrs, &strides, &targets, order)?;
        let copied = |(out, target): &(&NdArray, &NdArray)| !out.storage().ptr_eq(target.storage());
        if reports && outputs.iter().zip(&targets).any(|pair| copied(&pair)) {
            errstate::report(self.bound.ufunc.name(), std::mem::take(&mut flags))?;
        }
        for (out, target) in outputs.iter().zip(&targets).filter(copied) {
            copy_elements(target, out)?;
        }
        Ok((outputs, flags))
    }

    /// `out[i]`
    fn given(&self, i: usize) -> Option<&'a NdArray> {
        self.out.get(i).and_then(Option::as_ref)
    }

    /// Shape and strides of an operand; `None` for outputs that were not given.
    fn layout(&self, i: usize) -> Option<(&[usize], &[isize])> {
        let nin = self.held.len();
        if let Some(op) = self.held.get(i) {
            return Some((op.shape(), op.strides()));
        }
        let array =
            if i < self.bound.dtypes.len() { self.given(i - nin) } else { self.mask.as_ref() };
        array.map(|a| (a.shape(), a.strides()))
    }

    /// Check `casting`. Nothing has been converted yet, except for small inputs.
    pub fn validate(&self) -> Result<()> {
        self.check_casts()?;
        if self.mask.is_some() && self.bound.ufunc.nout() == 0 {
            bail!(
                Value,
                "An iterator operand was flagged as the ARRAYMASK, but no WRITEMASKED operands \
                 were given to use the mask"
            );
        }
        Ok(())
    }
    fn check_casts(&self) -> Result<()> {
        let nin = self.held.len();
        let dtype = |i: usize| match self.held.get(i) {
            Some(op) => Some(op.dtype()),
            None => self.given(i - nin).map(NdArray::dtype),
        };
        let mut all = self.bound.dtypes.iter().enumerate();
        if all.all(|(i, want)| dtype(i).is_none_or(|d| same_number(d, want))) {
            return Ok(());
        }
        let operands: SmallVec<[Option<DType>; 4]> =
            (0..self.bound.dtypes.len()).map(|i| dtype(i).cloned()).collect();
        self.bound.validate(&operands, self.opts.casting)
    }

    /// Common shape of all operands (`npyiter_fill_axisdata`).
    fn broadcast_shape(&self) -> Result<Dims> {
        let nop = self.bound.dtypes.len() + self.mask.is_some() as usize;
        let shapes = || (0..nop).filter_map(|i| self.layout(i).map(|(shape, _)| shape));
        let ndim = shapes().map(<[usize]>::len).max().unwrap_or(0);
        let mut common = Dims::from_elem(1, ndim);
        for shape in shapes() {
            for (all, &n) in common[ndim - shape.len()..].iter_mut().zip(shape) {
                if *all == 1 {
                    *all = n;
                } else if *all != n && n != 1 {
                    let texts: String = shapes().map(|s| fmt_shape(s) + " ").collect();
                    bail!(Value, "operands could not be broadcast together with shapes {texts}");
                }
            }
        }
        // Outputs are not repeated. NumPy looks at the last axis first.
        for back in 1..=ndim {
            for out in (0..self.bound.ufunc.nout()).filter_map(|i| self.given(i)) {
                let own = out.ndim().checked_sub(back).map(|axis| out.shape()[axis]);
                if own != Some(common[ndim - back]) {
                    bail!(
                        Value,
                        "non-broadcastable output operand with shape {} doesn't match the \
                         broadcast shape {}",
                        fmt_shape(out.shape()),
                        fmt_shape(&common)
                    );
                }
            }
        }
        // Axes of length 0 do not help if the ones before them are too long.
        let size = common.iter().try_fold(1isize, |all, &n| all.checked_mul(n as isize));
        if size.is_none() {
            bail!(Value, "iterator is too large");
        }
        Ok(common)
    }

    fn all_fortran(&self) -> bool {
        let outputs = (0..self.bound.ufunc.nout()).filter_map(|i| self.given(i));
        self.held.iter().all(|op| op.contiguity().1)
            && outputs.chain(&self.mask).all(NdArray::is_f_contiguous)
    }

    /// Does output `i` share memory with something that is read while it is written
    /// (`NPY_ITER_COPY_IF_OVERLAP`)? Outputs that keep elements because of a mask are
    /// read, too. `done` are the places where the earlier outputs are written.
    fn must_copy(&self, i: usize, done: &[NdArray]) -> bool {
        let out = self.given(i).expect("only given outputs can overlap");
        let conflicts = |a: &NdArray| {
            let same = a.data_ptr() == out.data_ptr()
                && a.shape() == out.shape()
                && a.strides() == out.strides()
                && a.dtype().is_same(out.dtype())
                && solve_may_have_internal_overlap(out, 1) == Overlap::No;
            !same && arrays_overlap(out, a)
        };
        if self.held.iter().filter_map(Held::array).any(conflicts) {
            return true;
        }
        let Some(mask) = &self.mask else { return false };
        // The elementwise exception is not made for the mask.
        let later = (i + 1..self.bound.ufunc.nout()).filter_map(|i| self.given(i));
        arrays_overlap(out, mask) || done.iter().chain(later).any(conflicts)
    }

    /// May the elements be visited in another order than NumPy's, although the outputs were
    /// given? Not if one of them is written twice, or if the loop could stop with an error:
    /// those on integers do (`power`), those on real numbers do not. Nobody knows what
    /// loops registered at run time do. The bits of complex products depend on the
    /// direction.
    fn may_reorder(&self, targets: &[NdArray]) -> bool {
        let dtypes = &self.bound.dtypes;
        self.opts.order == Order::K
            && matches!(self.bound.def, LoopRef::Static(_))
            && dtypes.iter().any(|d| d.num().is_float())
            && dtypes.iter().all(|d| d.num().is_number() && !d.num().is_complex())
            && targets.iter().all(|out| solve_may_have_internal_overlap(out, 1) == Overlap::No)
    }

    /// Run the loop over all operands, which have been broadcast to `shape`.
    fn run_over(
        &self,
        shape: &[usize],
        ptrs: &[*mut u8],
        strides: &[Strides],
        targets: &[NdArray],
        order: NestOrder,
    ) -> Result<FpFlags> {
        let nin = self.held.len();
        let nargs = self.bound.dtypes.len();
        let fits = |i: usize| {
            let want = &self.bound.dtypes[i];
            let (dtype, aligned) = match self.held.get(i) {
                Some(op) => (op.dtype(), op.is_aligned()),
                None => (targets[i - nin].dtype(), targets[i - nin].is_aligned()),
            };
            aligned && (same_number(dtype, want) || equiv_types(dtype, want))
        };
        let ctx = self.bound.ctx();
        let inner = |func, late_errors| Inner { ctx: &ctx, func, nargs, late_errors, error: None };
        // Loops that calculate in another way for some steps have to get NumPy's runs, which go
        // through buffers even if there is nothing to convert: some for every call, others only
        // for several axes.
        let own_runs = !self.bound.has(LoopFlags::EXACT_RUNS)
            && (shape.len() < 2 || !self.bound.has(LoopFlags::READS_AHEAD));
        if own_runs && (0..nargs).all(fits) {
            if shape.contains(&0) {
                return Ok(FpFlags::EMPTY);
            }
            let mut inner = inner(self.bound.kernel()?, self.bound.has(LoopFlags::LATE_ERRORS));
            // Nobody can see the order if the results go to new memory.
            let hidden = (0..targets.len()).all(|i| self.given(i).is_none())
                && !self.bound.dtypes.iter().any(DType::is_refcounted);
            let order = if hidden && self.opts.order == Order::K { NestOrder::Any } else { order };
            let ops: SmallVec<[(*mut u8, &[isize]); 4]> =
                ptrs.iter().zip(strides).map(|(p, s)| (*p, &s[..])).collect();
            let mut nest = LoopNest::new(shape, &ops, order);
            // Calls for a few elements each take several times as long as tiles do.
            if matches!(nest.layout().0, [..=8, 64..=usize::MAX, ..]) && self.may_reorder(targets) {
                nest = LoopNest::new(shape, &ops, NestOrder::Any);
            }
            let no_fpe = self.bound.has(LoopFlags::NO_FPE);
            // SAFETY: the operands have been broadcast to the shape, and outputs that
            // overlap with inputs were replaced by copies.
            return with_flags(no_fpe, || unsafe {
                nest.run(|p, s, n| inner.run(p, s, n))?;
                inner.finish()
            });
        }

        let own = |i: usize| match self.held.get(i) {
            Some(op) => (op.dtype(), op.is_aligned()),
            None => (targets[i - nin].dtype(), targets[i - nin].is_aligned()),
        };
        let loop_dtypes: SmallVec<[Cow<DType>; 4]> = (self.bound.dtypes.iter().enumerate())
            .map(|(i, wanted)| buffer_dtype(own(i).0, wanted))
            .collect();
        let mut ops: SmallVec<[BufferedOp; 4]> = SmallVec::new();
        for (i, loop_dtype) in loop_dtypes.iter().enumerate() {
            let (dtype, aligned) = own(i);
            let access = match i < nin {
                true => Access::Read,
                false if self.mask.is_some() && self.given(i - nin).is_some() => Access::ReadWrite,
                false => Access::Write,
            };
            ops.push(BufferedOp {
                ptr: ptrs[i],
                strides: &strides[i],
                aligned,
                dtype,
                loop_dtype,
                access,
                masked: i >= nin && self.mask.is_some(),
                reduces: false,
            });
        }
        if let Some(mask) = &self.mask {
            ops.push(BufferedOp {
                ptr: ptrs[nargs],
                strides: &strides[nargs],
                aligned: true,
                dtype: mask.dtype(),
                loop_dtype: mask.dtype(),
                access: Access::Read,
                masked: false,
                reduces: false,
            });
        }
        let opts = BufferedOpts {
            order,
            bufsize: errstate::current()?.bufsize,
            grow_inner: true,
            mask: self.mask.is_some().then_some(nargs),
        };
        let mut nest = BufferedNest::new(shape, &ops, opts)?;
        if shape.contains(&0) {
            return Ok(FpFlags::EMPTY);
        }
        // An error ends the call even if it could be late: the rest of the buffer of the
        // output has not been written. NumPy copies what is there to the output.
        let mut inner = inner(self.bound.kernel()?, false);
        let no_fpe = self.bound.has(LoopFlags::NO_FPE) && nest.flags().contains(CastFlags::NO_FPE);
        // SAFETY: as above.
        with_flags(no_fpe, || unsafe { nest.run(|run| inner.run(run.ptrs, run.steps, run.n)) })
    }
}

/// The loop of a call that takes several runs.
struct Inner<'a> {
    ctx: &'a LoopCtx<'a>,
    func: LoopFn,
    nargs: usize,
    /// [`LoopFlags::LATE_ERRORS`]
    late_errors: bool,
    /// The first error, if they are late.
    error: Option<Error>,
}

impl Inner<'_> {
    /// One run. An operand after the `nargs` of the loop is its mask.
    #[inline]
    unsafe fn run(&mut self, ptrs: &[*mut u8], steps: &[isize], n: usize) -> Result<()> {
        let mut call = |ptrs: &[*mut u8], steps: &[isize], n: usize| match unsafe {
            (self.func)(self.ctx, ptrs, &[n], steps)
        } {
            Err(e) if self.late_errors => {
                self.error.get_or_insert(e);
                Ok(())
            }
            other => other,
        };
        let nargs = self.nargs;
        if ptrs.len() == nargs {
            return call(ptrs, steps, n);
        }
        let mask = Mask { ptr: ptrs[nargs], step: steps[nargs] };
        let steps = &steps[..nargs];
        unsafe { run_masked(mask, &ptrs[..nargs], steps, n, |p, n| call(p, steps, n)) }
    }

    /// The late error, after the last run.
    fn finish(&mut self) -> Result<()> {
        self.error.take().map_or(Ok(()), Err)
    }
}

/// Run `f` and return the floating point errors it raised, unless there are none worth
/// reporting.
#[inline]
fn with_flags(no_fpe: bool, f: impl FnOnce() -> Result<()>) -> Result<FpFlags> {
    if no_fpe {
        f()?;
        return Ok(FpFlags::EMPTY);
    }
    fpe::clear();
    f()?;
    Ok(fpe::get())
}

/// An operand whose memory can take a contiguous result (`temp_elide.c`).
#[inline]
fn recycled(ops: &[Operand], dtype: &DType, shape: &[usize], c: bool) -> Option<NdArray> {
    ops.iter().find_map(|op| match op {
        Operand::Array(a)
            if a.shape() == shape
                && same_number(a.dtype(), dtype)
                && a.dtype().is_same(dtype)
                && a.is_temporary()
                && a.is_aligned()
                && !shape.contains(&0)
                && has_new_strides(a, c) =>
        {
            Some(a.clone())
        }
        _ => None,
    })
}

/// Does the array have the strides of a new one in C or Fortran order? Contiguous arrays can
/// have others along axes of length 1.
#[inline]
fn has_new_strides(a: &NdArray, c: bool) -> bool {
    let mut step = a.itemsize() as isize;
    let mut expected = |(&n, &stride): (&usize, &isize)| {
        let same = stride == step;
        step *= n as isize;
        same
    };
    let mut axes = a.shape().iter().zip(a.strides());
    if c { axes.rev().all(expected) } else { axes.all(&mut expected) }
}

/// Strides of an operand for each axis of the common shape; 0 where it is repeated or
/// has a single element.
fn aligned_strides(shape: &[usize], own: &[usize], strides: &[isize]) -> Strides {
    let mut all = Strides::from_elem(0, shape.len() - own.len());
    all.extend(own.iter().zip(strides).map(|(&n, &s)| if n == 1 { 0 } else { s }));
    all
}

/// Contiguous memory for an output, with the axes from the slowest to the fastest one in
/// this order. It is filled with zeros if the loop may leave elements out.
fn new_array(shape: &[usize], dtype: &DType, axes: &[usize], masked: bool) -> Result<NdArray> {
    // SAFETY: `axes` holds every axis once. The loop writes every element, or all of them
    // are written right here.
    let array = unsafe { NdArray::uninit_axis_order(shape, dtype, axes)? };
    if masked && !dtype.is_refcounted() {
        // SAFETY: the array was just allocated and is contiguous in some order.
        unsafe { array.data_ptr().write_bytes(0, array.nbytes()) };
    }
    Ok(array)
}
