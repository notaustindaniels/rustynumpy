//! The object `nditer` (`nditer_pywrap.c`) and the parts of the C API that have no counterpart
//! in Python (`nditer_api.c`).

use std::cell::Cell;
use std::ops::{Deref, DerefMut};
use std::sync::Arc;

use smallvec::{SmallVec, smallvec};

use super::construct::{Args, construct};
use super::core::{Core, OpOrigin};
use super::flags::{IntoIterOperands, ItFlags, IterOperand, NdIterOpts, OpFlags, OpItFlags};
use super::{buffer, debug};
use crate::args::{Dims, MAXDIMS, Strides, c_strides, checked_nbytes};
use crate::array::NdArray;
use crate::create::{IntoArray, assign_value};
use crate::dtype::DType;
use crate::error::Result;
use crate::index::Slice;
use crate::storage::Storage;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// An index for every axis, see [`NdIter::multi_index`].
pub type MultiIndex = SmallVec<[isize; 4]>;

/// Iterator over the elements of one or more arrays at the same time (`np.nditer`).
///
/// The operands are broadcast against each other. By default the elements come in the order in
/// which they lie in memory. Options are the [flags](super::IterFlags) of the iterator, the
/// [flags](OpFlags) of each operand and the rest of [`NdIterOpts`]; combinations that
/// NumPy refuses are the same errors.
///
/// The values of a step are views: arrays without dimensions, or with one if
/// [`EXTERNAL_LOOP`](super::IterFlags::EXTERNAL_LOOP) is set. To change an operand, assign to
/// them. An iterator with buffers uses the memory of the values again for later steps, so
/// that they change; copy what you want to keep.
///
/// ```
/// use rustynumpy_core::iter::{IterFlags, NdIter, NdIterOpts, OpFlags};
/// use rustynumpy_core::create::array;
///
/// let a = array([[1i64, 2], [3, 4]])?;
/// // `None` is an output that the iterator allocates.
/// let it = NdIter::new([Some(&a), None])?;
/// for values in it.clone_handle() {
///     let [x, y] = &values?[..] else { unreachable!() };
///     y.assign(&x.copy()?)?;
/// }
/// assert_eq!(it.operands()?[1].to_vec::<i64>()?, [1, 2, 3, 4]);
///
/// // Convert to float32 in chunks.
/// let opts = NdIterOpts {
///     flags: IterFlags::from_names(["buffered", "external_loop"])?,
///     op_flags: vec![OpFlags::READONLY],
///     op_dtypes: vec![Some("f4".parse()?)],
///     casting: "same_kind".parse()?,
///     ..Default::default()
/// };
/// let it = NdIter::with(&a, &opts)?;
/// assert_eq!(it.value(0)?.to_vec::<f32>()?, [1.0, 2.0, 3.0, 4.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
///
/// Changes may still wait in a buffer or in a temporary copy
/// ([`OpFlags::UPDATEIFCOPY`]) when the iteration ends: call [`close`](NdIter::close), which
/// reports errors, before you use the operands. Dropping the iterator closes it as well, with a
/// warning if there were temporary copies.
///
/// This type is a handle. Methods take `&self`, and all methods fail while another one is
/// running, which can only happen if a conversion calls back into foreign code. After a panic in one
/// of them the iterator is at its end.
pub struct NdIter(Arc<Slot>);

/// Holds the state, unless a method is using it.
struct Slot(Cell<Option<Box<State>>>);

/// `NewNpyArrayIterObject`
pub(super) struct State {
    /// Missing after `close`.
    core: Option<Core>,
    started: bool,
    finished: bool,
    /// `NpyIter_GetIterNext` found a function.
    can_step: bool,
    /// `NpyIter_GetGetMultiIndex` found a function.
    can_get_multi_index: bool,
    child: Option<NdIter>,
}

/// The state while a method is using it.
struct Busy<'a> {
    slot: &'a Slot,
    state: Option<Box<State>>,
}

impl Deref for Busy<'_> {
    type Target = State;
    #[inline]
    fn deref(&self) -> &State {
        self.state.as_ref().expect("present until dropped")
    }
}
impl DerefMut for Busy<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut State {
        self.state.as_mut().expect("present until dropped")
    }
}
impl Drop for Busy<'_> {
    #[inline]
    fn drop(&mut self) {
        // A panic of a conversion can leave buffers that were never filled. At the end nobody can
        // look at them.
        if std::thread::panicking() {
            self.finished = true;
        }
        self.slot.0.set(self.state.take());
    }
}

#[cold]
fn invalid() -> crate::error::Error {
    err!(Value, "Iterator is invalid")
}
#[cold]
fn past_the_end() -> crate::error::Error {
    err!(Value, "Iterator is past the end")
}

impl State {
    /// An iterator at its start. It is large, so it goes to its box before anything else is done.
    fn new(core: Core) -> Box<State> {
        let delayed = core.flags.contains(ItFlags::DELAYBUF);
        let mut state = Box::new(State {
            core: Some(core),
            started: false,
            finished: false,
            can_step: true,
            can_get_multi_index: !delayed,
            child: None,
        });
        state.restart();
        state
    }

    /// Complete an iterator with `f`.
    pub(super) fn construct(
        core: Core,
        f: impl FnOnce(&mut Core) -> Result<()>,
    ) -> Result<Box<State>> {
        /// After an error or panic there is nothing to write back.
        struct Incomplete(Option<Box<State>>);
        impl Drop for Incomplete {
            fn drop(&mut self) {
                if let Some(state) = &mut self.0 {
                    state.core = None;
                }
            }
        }
        let mut new = Incomplete(Some(State::new(core)));
        if let Some(core) = new.0.as_mut().and_then(|state| state.core.as_mut()) {
            f(core)?;
        }
        let mut state = new.0.take().expect("nobody else takes it");
        state.restart();
        Ok(state)
    }

    #[inline]
    fn core(&self) -> Result<&Core> {
        self.core.as_ref().ok_or_else(invalid)
    }
    #[inline]
    fn core_mut(&mut self) -> Result<&mut Core> {
        self.core.as_mut().ok_or_else(invalid)
    }

    /// The iterator, provided that it is at an element.
    #[inline]
    fn current(&self) -> Result<&Core> {
        self.core.as_ref().filter(|_| !self.finished).ok_or_else(past_the_end)
    }

    /// The iterator, provided that there are values.
    #[inline]
    fn with_values(&self) -> Result<&Core> {
        let core = self.current()?;
        if core.flags.contains(ItFlags::DELAYBUF) {
            return Err(buffer::delayed());
        }
        Ok(core)
    }

    /// The iterator is at its first element, if there is one.
    fn restart(&mut self) {
        // Without buffers an empty range has one element after a reset, as in NumPy. A buffer
        // would not have been filled for it.
        let unfilled = |core: &Core| {
            core.start >= core.end
                && core.flags.contains(ItFlags::BUFFER)
                && !core.flags.contains(ItFlags::EXLOOP)
        };
        let empty = self.core.as_ref().is_some_and(|core| core.is_empty() || unfilled(core));
        (self.started, self.finished) = (empty, empty);
    }

    /// `npyiter_cache_values`
    fn check_step(&mut self) -> Result<()> {
        let core = self.core()?;
        let (result, delayed) = (core.check_step(), core.flags.contains(ItFlags::DELAYBUF));
        self.can_step = result.is_ok();
        self.can_get_multi_index = !delayed;
        result
    }

    /// Let nested iterators start at the current position
    /// (`npyiter_resetbasepointers`).
    #[inline]
    fn reset_child(&mut self) -> Result<()> {
        match &self.child {
            None => Ok(()),
            Some(child) => {
                let ptrs = self.core()?.data_ptrs();
                let mut child = child.lock()?;
                // SAFETY: both have the same operands, and the axes of the child are others than
                // those of this iterator.
                unsafe { child.core_mut()?.reset_base_ptrs(ptrs)? };
                child.restart();
                child.reset_child()
            }
        }
    }

    /// One step, without a look at `finished`. False at the end.
    #[inline]
    fn step(&mut self) -> Result<bool> {
        if self.core_mut()?.next()? {
            self.reset_child()?;
            return Ok(true);
        }
        Ok(false)
    }

    /// `NpyIter_Deallocate`: write everything back.
    fn finish(core: &mut Core) -> Result<()> {
        let result =
            if core.flags.contains(ItFlags::BUFFER) { core.store_buffers() } else { Ok(()) };
        core.resolve_writebacks(result)
    }
}

impl Drop for State {
    fn drop(&mut self) {
        let Some(core) = &mut self.core else { return };
        // There is nobody to report errors to.
        if core.ops.iter().any(|op| op.writeback.is_some()) {
            let _ = warnings::warn(
                Category::Runtime,
                "Temporary data has not been written back to one of the \
                 operands. Typically nditer is used as a context manager \
                 otherwise 'close' must be called before reading iteration results.",
            );
        }
        let _ = State::finish(core);
    }
}

/// View of the values of an operand at the current position.
fn value(core: &Core, op: usize, ndim: usize) -> NdArray {
    let (ptr, o) = (core.data_ptrs()[op], &core.ops[op]);
    let buffer = core.buffers.as_ref().and_then(|b| b.ops[op].storage.as_ref());
    let storage: &Storage = buffer.unwrap_or_else(|| o.array().storage());
    let external = core.flags.contains(ItFlags::EXLOOP);
    let (mut shape, mut strides): (Dims, Strides) = match ndim {
        0 => (SmallVec::new(), SmallVec::new()),
        _ if external => {
            (smallvec![core.inner_size() as usize], smallvec![core.inner_strides()[op]])
        }
        _ => (smallvec![1], smallvec![0]),
    };
    let mut dtype = o.dtype().clone();
    while let Some((base, sub)) = dtype.subarray_parts() {
        strides.extend(c_strides(sub, base.itemsize()));
        shape.extend_from_slice(sub);
        dtype = base.clone();
    }
    // SAFETY: the position is that of an element, which the operand or the buffer holds. With an
    // external loop there are as many more as `inner_size` says. Written operands were found
    // to be writeable, and buffers are.
    unsafe {
        NdArray::from_raw_parts(
            storage.clone(),
            ptr,
            dtype,
            shape,
            strides,
            o.flags.contains(OpItFlags::WRITE),
        )
    }
}

/// One entry for each operand from a list with none, one or all of them.
fn per_operand<T: Clone>(given: &[T], nop: usize, message: &str) -> Result<SmallVec<[T; 4]>> {
    Ok(match given {
        [one] => smallvec![one.clone(); nop],
        all if all.is_empty() || all.len() == nop => all.iter().cloned().collect(),
        _ => bail!(Value, "{message}"),
    })
}

/// Flags and dtypes for each operand (`npyiter_convert_ops`, `npyiter_convert_dtypes`).
pub(super) type OpArgs = (SmallVec<[OpFlags; 4]>, SmallVec<[Option<DType>; 4]>);

pub(super) fn operand_args(operands: &[IterOperand], opts: &NdIterOpts) -> Result<OpArgs> {
    let nop = operands.len();
    if nop == 0 {
        bail!(Value, "Must provide at least one operand");
    }
    let invalid = "op_flags must be a tuple or array of per-op flag-tuples";
    let mut flags = per_operand(&opts.op_flags, nop, invalid)?;
    if flags.is_empty() {
        let default = |op: &IterOperand| match op.array {
            Some(_) => OpFlags::READONLY,
            None => OpFlags::WRITEONLY | OpFlags::ALLOCATE,
        };
        flags = operands.iter().map(default).collect();
    }
    let invalid = "op_dtypes must be a list with a dtype or None for each operand";
    Ok((flags, per_operand(&opts.op_dtypes, nop, invalid)?))
}

/// `npyiter_convert_op_axes`: the number of dimensions of the iterator.
fn op_axes_ndim(op_axes: &[Option<Vec<i32>>], nop: usize) -> Result<usize> {
    if op_axes.len() != nop {
        bail!(Value, "op_axes must be a tuple/list matching the number of ops");
    }
    let mut lens = op_axes.iter().flatten().map(Vec::len);
    let Some(ndim) = lens.next() else {
        bail!(
            Value,
            "If op_axes is provided, at least one list of axes must be contained within it"
        );
    };
    if ndim > MAXDIMS {
        bail!(Value, "Too many dimensions in op_axes");
    }
    if lens.any(|n| n != ndim) {
        bail!(Value, "Each entry of op_axes must have the same size");
    }
    Ok(ndim)
}

fn build(operands: Vec<IterOperand>, opts: &NdIterOpts) -> Result<Box<State>> {
    opts.casting.reject_same_value()?;
    if let Some(shape) = &opts.itershape
        && shape.len() > MAXDIMS
    {
        bail!(
            Value,
            "maximum supported dimension for an ndarray is currently {MAXDIMS}, found {}",
            shape.len()
        );
    }
    let (op_flags, op_dtypes) = operand_args(&operands, opts)?;
    let nop = operands.len();
    let mut ndim = None;
    let mut op_axes: SmallVec<[Option<&[i32]>; 4]> = SmallVec::new();
    if let Some(axes) = &opts.op_axes {
        ndim = Some(op_axes_ndim(axes, nop)?);
        op_axes.extend(axes.iter().map(Option::as_deref));
    }
    if let Some(shape) = &opts.itershape {
        if ndim.is_some_and(|n| n != shape.len()) {
            bail!(
                Value,
                "'op_axes' and 'itershape' must have the same number \
                 of entries equal to the iterator ndim"
            );
        }
        ndim = Some(shape.len());
        op_axes.resize(nop, None);
    }
    construct(
        operands.into_iter(),
        &Args {
            flags: opts.flags,
            order: opts.order,
            casting: opts.casting,
            op_flags: &op_flags,
            op_dtypes: &op_dtypes,
            op_axes: ndim.map(|ndim| (ndim, &op_axes[..])),
            itershape: opts.itershape.as_deref(),
            buffersize: opts.buffersize,
        },
    )
}

impl NdIter {
    /// Iterator with default options (`np.nditer(ops)`): arrays are read, missing operands are
    /// allocated and written.
    pub fn new(operands: impl IntoIterOperands) -> Result<NdIter> {
        Self::with(operands, &NdIterOpts::default())
    }

    /// Iterator with options (`np.nditer(ops, flags, ...)`).
    pub fn with(operands: impl IntoIterOperands, opts: &NdIterOpts) -> Result<NdIter> {
        let it = Self::unchecked(operands, opts)?;
        it.check_iternext()?;
        Ok(it)
    }

    /// Like [`NdIter::with`], but an iterator with a multi-index may have more elements than an
    /// `isize` can count (`NpyIter_MultiNew`). It has to lose axes before it can be used, and
    /// [`NdIter::check_iternext`] fails until then.
    pub fn unchecked(operands: impl IntoIterOperands, opts: &NdIterOpts) -> Result<NdIter> {
        Ok(Self::from_state(build(operands.into_operands(), opts)?))
    }

    // The Python extension moves iterators between threads, so the count has to be atomic,
    // although only one of them can use an iterator at a time.
    #[allow(clippy::arc_with_non_send_sync)]
    pub(super) fn from_state(state: Box<State>) -> NdIter {
        NdIter(Arc::new(Slot(Cell::new(Some(state)))))
    }

    /// Another handle of the same iterator, for instance to go through its values in a `for`
    /// loop and still have the iterator afterwards. In contrast to [`NdIter::copy`]
    /// both share their position.
    pub fn clone_handle(&self) -> NdIter {
        NdIter(self.0.clone())
    }

    #[inline]
    fn lock(&self) -> Result<Busy<'_>> {
        match self.0.0.take() {
            Some(state) => Ok(Busy { slot: &self.0, state: Some(state) }),
            None => bail!(Runtime, "the iterator is in use by one of its own conversions"),
        }
    }

    // ------------------------------------------------------------------ //
    // Values
    // ------------------------------------------------------------------ //

    /// Current value of an operand (`it[i]`), which may be counted from the last one with
    /// negative numbers.
    pub fn value(&self, operand: isize) -> Result<NdArray> {
        let state = self.lock()?;
        let core = state.with_values()?;
        let op = Self::operand(core, operand)?;
        Ok(value(core, op, core.flags.contains(ItFlags::EXLOOP) as usize))
    }

    /// Current values of all operands (`it.value`).
    pub fn values(&self) -> Result<Vec<NdArray>> {
        self.lock()?.values()
    }

    /// Current values of some operands (`it[1:3]`). The step must be 1.
    pub fn values_slice(&self, operands: impl Into<Slice>) -> Result<Vec<NdArray>> {
        let state = self.lock()?;
        let core = state.with_values()?;
        let (start, step, count) = operands.into().indices(core.nop())?;
        if step != 1 {
            bail!(Value, "Iterator slicing only supports a step of 1");
        }
        let external = core.flags.contains(ItFlags::EXLOOP) as usize;
        Ok((start as usize..start as usize + count).map(|i| value(core, i, external)).collect())
    }

    /// Assign to the current value of an operand (`it[i] = value`).
    pub fn set_value(&self, operand: isize, value: impl IntoArray) -> Result<()> {
        let target = self.target(operand)?;
        assign_value(&target, value.into_nested())
    }

    /// Assign to the current values of some operands (`it[1:3] = values`). The step must
    /// be 1.
    pub fn set_values_slice<T: IntoArray>(
        &self,
        operands: impl Into<Slice>,
        values: impl IntoIterator<Item = T, IntoIter: ExactSizeIterator>,
    ) -> Result<()> {
        let (start, count) = {
            let state = self.lock()?;
            let core = state.with_values()?;
            let (start, step, count) = operands.into().indices(core.nop())?;
            if step != 1 {
                bail!(Value, "Iterator slice assignment only supports a step of 1");
            }
            (start, count)
        };
        let values = values.into_iter();
        if values.len() != count {
            bail!(Value, "Wrong size to assign to iterator slice");
        }
        for (i, v) in values.enumerate() {
            self.set_value(start + i as isize, v)?;
        }
        Ok(())
    }

    fn operand(core: &Core, operand: isize) -> Result<usize> {
        let nop = core.nop() as isize;
        let op = if operand < 0 { operand.wrapping_add(nop) } else { operand };
        if op < 0 || op >= nop {
            bail!(Index, "Iterator operand index {operand} is out of bounds");
        }
        Ok(op as usize)
    }

    /// The elements that an assignment to the value of an operand changes, with one dimension.
    fn target(&self, operand: isize) -> Result<NdArray> {
        let state = self.lock()?;
        let core = state.with_values()?;
        let op = Self::operand(core, operand)?;
        if !core.ops[op].flags.contains(OpItFlags::WRITE) {
            bail!(Runtime, "Iterator operand {operand} is not writeable");
        }
        Ok(value(core, op, 1))
    }

    // ------------------------------------------------------------------ //
    // Movement
    // ------------------------------------------------------------------ //

    /// Go to the next step (`it.iternext()`), and return whether there is one.
    pub fn iternext(&self) -> Result<bool> {
        let mut state = self.lock()?;
        if state.core.is_some() && state.can_step && !state.finished && state.step()? {
            return Ok(true);
        }
        state.finished = true;
        Ok(false)
    }

    /// The next values, or `None` at the end (`next(it)`). The first call returns the values at
    /// the current position.
    pub fn next_values(&self) -> Option<Result<Vec<NdArray>>> {
        let mut state = match self.lock() {
            Ok(state) => state,
            Err(e) => return Some(Err(e)),
        };
        state.next_values()
    }

    /// Go back to the start of the range (`it.reset()`). Allocates the buffers if
    /// [`DELAY_BUFALLOC`](super::IterFlags::DELAY_BUFALLOC) is set.
    pub fn reset(&self) -> Result<()> {
        let mut state = self.lock()?;
        state.core_mut()?.reset()?;
        state.restart();
        state.can_get_multi_index = true;
        state.reset_child()
    }

    /// An independent iterator with the same position and options (`it.copy()`). Both have the
    /// same operands. An iterator from [`nested_iters`](super::nested_iters) loses the
    /// connection to the inner ones.
    pub fn copy(&self) -> Result<NdIter> {
        let (core, started, finished) = {
            let state = self.lock()?;
            (state.core()?.duplicate()?, state.started, state.finished)
        };
        let mut new = State::new(core);
        // Not `?`: the new iterator must not write anything back.
        if let Err(e) = new.check_step() {
            new.core = None;
            return Err(e);
        }
        (new.started, new.finished) = (started, finished);
        Ok(Self::from_state(new))
    }

    /// Write back what is still in buffers or temporary copies, and let go of the operands
    /// (`it.close()`). Afterwards the iterator is of no use. Closing it again does nothing.
    pub fn close(&self) -> Result<()> {
        let (core, child) = {
            let mut state = self.lock()?;
            (state.core.take(), state.child.take())
        };
        let result = core.map_or(Ok(()), |mut core| State::finish(&mut core));
        drop(child);
        result
    }

    /// Remove an axis from the iteration, and start again (`it.remove_axis(i)`). Needs
    /// [`MULTI_INDEX`](super::IterFlags::MULTI_INDEX).
    pub fn remove_axis(&self, axis: isize) -> Result<()> {
        let mut state = self.lock()?;
        // See `unchecked`: more than one axis may have to go.
        let too_large = state.core()?.size < 0;
        state.core_mut()?.remove_axis(axis)?;
        let result = state.check_step();
        if !too_large {
            result?;
        }
        state.restart();
        Ok(())
    }

    /// Stop tracking a multi-index, and start again (`it.remove_multi_index()`). This allows
    /// to merge axes.
    pub fn remove_multi_index(&self) -> Result<()> {
        let mut state = self.lock()?;
        let result = state.core_mut()?.remove_multi_index();
        state.check_step()?;
        state.restart();
        // NumPy does not look at the result and has the error show up later.
        result
    }

    /// Set [`EXTERNAL_LOOP`](super::IterFlags::EXTERNAL_LOOP), and start again
    /// (`it.enable_external_loop()`).
    pub fn enable_external_loop(&self) -> Result<()> {
        let mut state = self.lock()?;
        state.core_mut()?.enable_external_loop()?;
        state.check_step()?;
        state.restart();
        Ok(())
    }

    /// Calls `f(pointers, strides, count)` for every step from the current one to the end: the
    /// fast way through large operands, like the loops that use the C API. The arguments are the
    /// position of the first element of each operand, the distances in bytes between elements,
    /// and their number, which is 1 without
    /// [`EXTERNAL_LOOP`](super::IterFlags::EXTERNAL_LOOP).
    ///
    /// The pointers are valid until `f` returns. Other methods of this iterator fail while `f`
    /// is running.
    pub fn run(&self, mut f: impl FnMut(&[*mut u8], &[isize], usize) -> Result<()>) -> Result<()> {
        let mut state = self.lock()?;
        if state.finished {
            return Ok(());
        }
        state.with_values()?;
        if !state.can_step {
            return state.core()?.check_step();
        }
        state.started = true;
        loop {
            let core = state.core()?;
            let external = core.flags.contains(ItFlags::EXLOOP);
            let count = if external { core.inner_size() as usize } else { 1 };
            f(core.data_ptrs(), core.inner_strides(), count)?;
            if !state.step()? {
                state.finished = true;
                return Ok(());
            }
        }
    }

    // ------------------------------------------------------------------ //
    // Position
    // ------------------------------------------------------------------ //

    /// Is the iteration over (`it.finished`)?
    pub fn finished(&self) -> bool {
        self.lock().is_ok_and(|state| state.core.is_some() && state.finished)
    }

    /// Position in C or Fortran order (`it.index`), if it is tracked.
    pub fn index(&self) -> Result<isize> {
        let state = self.lock()?;
        let core = state.current()?;
        if !core.flags.contains(ItFlags::HASINDEX) {
            bail!(Value, "Iterator does not have an index");
        }
        Ok(core.flat_index())
    }

    /// Go to a position in C or Fortran order (`it.index = i`).
    pub fn set_index(&self, index: isize) -> Result<()> {
        self.goto(|core| {
            if !core.flags.contains(ItFlags::HASINDEX) {
                bail!(Value, "Iterator does not have an index");
            }
            core.goto_index(index)
        })
    }

    /// Index along each axis (`it.multi_index`), if it is tracked.
    pub fn multi_index(&self) -> Result<MultiIndex> {
        let state = self.lock()?;
        let core = state.current()?;
        if !core.flags.contains(ItFlags::HASMULTIINDEX) {
            bail!(Value, "Iterator is not tracking a multi-index");
        }
        if core.flags.contains(ItFlags::DELAYBUF) {
            return Err(buffer::delayed());
        }
        if !state.can_get_multi_index {
            // Nested in another iterator, which has allocated the buffers.
            bail!(Value, "Iterator is in an invalid state");
        }
        Ok(core.multi_index())
    }

    /// Go to an index (`it.multi_index = index`).
    pub fn set_multi_index(&self, index: &[isize]) -> Result<()> {
        self.goto(|core| {
            if !core.flags.contains(ItFlags::HASMULTIINDEX) {
                bail!(Value, "Iterator is not tracking a multi-index");
            }
            if index.len() != core.ndim {
                bail!(Value, "Wrong number of indices");
            }
            core.goto_multi_index(index)
        })
    }

    /// Position in the order of the iterator (`it.iterindex`).
    pub fn iterindex(&self) -> Result<isize> {
        Ok(self.lock()?.current()?.iterindex())
    }

    /// Go to a position in the order of the iterator (`it.iterindex = i`).
    pub fn set_iterindex(&self, index: isize) -> Result<()> {
        self.goto(|core| core.goto_iterindex(index))
    }

    fn goto(&self, f: impl FnOnce(&mut Core) -> Result<()>) -> Result<()> {
        let mut state = self.lock()?;
        let core = state.core_mut()?;
        f(core)?;
        let empty = core.is_empty();
        (state.started, state.finished) = (empty, empty);
        state.can_get_multi_index = true;
        state.reset_child()
    }

    /// First and last position plus one, in the order of the iterator (`it.iterrange`).
    pub fn iterrange(&self) -> Result<(isize, isize)> {
        let state = self.lock()?;
        let core = state.core()?;
        Ok((core.start, core.end))
    }

    /// Restrict the iteration to a range, and go to its start (`it.iterrange = (start, end)`).
    /// Needs [`RANGED`](super::IterFlags::RANGED).
    pub fn set_iterrange(&self, start: isize, end: isize) -> Result<()> {
        let mut state = self.lock()?;
        let core = state.core_mut()?;
        core.set_range(start, end)?;
        let empty = start >= end || core.is_empty();
        (state.started, state.finished) = (empty, empty);
        state.can_get_multi_index = true;
        state.reset_child()
    }

    // ------------------------------------------------------------------ //
    // Properties
    // ------------------------------------------------------------------ //

    fn get<T>(&self, f: impl FnOnce(&Core) -> T) -> Result<T> {
        Ok(f(self.lock()?.core()?))
    }
    fn has(&self, flag: ItFlags) -> Result<bool> {
        self.get(|core| core.flags.contains(flag))
    }

    /// Number of elements (`it.itersize`), or -1 if there are too many to count.
    pub fn itersize(&self) -> Result<isize> {
        self.get(|core| core.size)
    }
    /// Number of axes (`it.ndim`). Axes may have been merged unless a multi-index is tracked.
    pub fn ndim(&self) -> Result<usize> {
        self.get(|core| core.ndim)
    }
    /// Number of operands (`it.nop`).
    pub fn nop(&self) -> Result<usize> {
        self.get(Core::nop)
    }
    /// Shape (`it.shape`): that of the operands after broadcasting if a multi-index is tracked,
    /// otherwise the lengths of the merged axes, the fastest one first.
    pub fn shape(&self) -> Result<Dims> {
        Ok(self.lock()?.current()?.shape())
    }
    /// The arrays that are iterated over (`it.operands`): those that were passed in, their
    /// temporary copies, and the outputs that were allocated.
    pub fn operands(&self) -> Result<Vec<NdArray>> {
        self.get(|core| core.ops.iter().map(|op| op.array().clone()).collect())
    }
    /// Where each of the [`operands`](NdIter::operands) comes from.
    pub fn op_origins(&self) -> Result<Vec<OpOrigin>> {
        self.get(|core| core.ops.iter().map(|op| op.origin).collect())
    }
    /// Which operands are temporary copies that [`close`](NdIter::close) has to write back.
    /// While that is the case, NumPy has the flag `WRITEABLE` of the original arrays removed.
    pub fn has_writeback(&self) -> Result<Vec<bool>> {
        self.get(|core| core.ops.iter().map(|op| op.writeback.is_some()).collect())
    }
    /// Dtypes of the values (`it.dtypes`), which differ from those of the operands if there are
    /// buffers.
    pub fn dtypes(&self) -> Result<Vec<DType>> {
        self.get(|core| core.ops.iter().map(|op| op.dtype().clone()).collect())
    }
    /// Views of the operands with the axes of the iterator (`it.itviews`), which must not be
    /// buffered. In C order they go through the elements like the iterator.
    pub fn itviews(&self) -> Result<Vec<NdArray>> {
        let state = self.lock()?;
        let core = state.core()?;
        (0..core.nop()).map(|i| itview(core, i)).collect()
    }

    /// Do the buffers wait for the first [`reset`](NdIter::reset)
    /// (`it.has_delayed_bufalloc`)?
    pub fn has_delayed_bufalloc(&self) -> Result<bool> {
        self.has(ItFlags::DELAYBUF)
    }
    /// Is an index in C or Fortran order tracked (`it.has_index`)?
    pub fn has_index(&self) -> Result<bool> {
        self.has(ItFlags::HASINDEX)
    }
    /// Is a multi-index tracked (`it.has_multi_index`)?
    pub fn has_multi_index(&self) -> Result<bool> {
        self.has(ItFlags::HASMULTIINDEX)
    }
    /// Do the values have one dimension (`NpyIter_HasExternalLoop`)?
    pub fn has_external_loop(&self) -> Result<bool> {
        self.has(ItFlags::EXLOOP)
    }
    /// Does the iteration need the Python interpreter in NumPy (`it.iterationneedsapi`)?
    pub fn iterationneedsapi(&self) -> Result<bool> {
        self.get(Core::needs_api)
    }

    /// Print the inner state (`it.debug_print()`), see [`NdIter::debug_text`].
    pub fn debug_print(&self) -> Result<()> {
        print!("{}", self.debug_text()?);
        Ok(())
    }
    /// What `it.debug_print()` prints: NumPy's format with the state of this implementation.
    /// The differences are addresses and names of functions.
    pub fn debug_text(&self) -> Result<String> {
        let state = self.lock()?;
        Ok(match &state.core {
            Some(core) => debug::dump(core, &*state as *const State as usize),
            None => "Iterator: (nil)\n".to_owned(),
        })
    }

    // ------------------------------------------------------------------ //
    // C API
    // ------------------------------------------------------------------ //

    /// Is there a function that goes to the next step (`NpyIter_GetIterNext`)? Fails for
    /// iterators with too many elements.
    pub fn check_iternext(&self) -> Result<()> {
        self.lock()?.check_step()
    }
    /// Is the iterator buffered (`NpyIter_IsBuffered`)?
    pub fn is_buffered(&self) -> Result<bool> {
        self.has(ItFlags::BUFFER)
    }
    /// Is [`GROWINNER`](super::IterFlags::GROWINNER) set (`NpyIter_IsGrowInner`)?
    pub fn is_grow_inner(&self) -> Result<bool> {
        self.has(ItFlags::GROWINNER)
    }
    /// Must values be converted, so that the iterator needs its buffers
    /// (`NpyIter_RequiresBuffering`)?
    pub fn requires_buffering(&self) -> Result<bool> {
        self.get(|core| {
            core.flags.contains(ItFlags::BUFFER)
                && core.ops.iter().any(|op| op.flags.contains(OpItFlags::CAST))
        })
    }
    /// Elements per buffer (`NpyIter_GetBufferSize`), or zero.
    pub fn buffer_size(&self) -> Result<usize> {
        self.get(|core| core.buffers.as_ref().map_or(0, |b| b.capacity as usize))
    }
    /// Which operands are read (`NpyIter_GetReadFlags`)?
    pub fn read_flags(&self) -> Result<Vec<bool>> {
        self.get(|core| core.ops.iter().map(|op| op.flags.contains(OpItFlags::READ)).collect())
    }
    /// Which operands are written (`NpyIter_GetWriteFlags`)?
    pub fn write_flags(&self) -> Result<Vec<bool>> {
        self.get(|core| core.ops.iter().map(|op| op.flags.contains(OpItFlags::WRITE)).collect())
    }
    /// Addresses of the current values (`NpyIter_GetDataPtrArray`), valid until the next
    /// step.
    pub fn data_ptrs(&self) -> Result<Vec<*mut u8>> {
        self.get(|core| core.data_ptrs().to_vec())
    }
    /// Addresses of the operands at the first position (`NpyIter_GetInitialDataPtrArray`).
    pub fn initial_data_ptrs(&self) -> Result<Vec<*mut u8>> {
        self.get(|core| core.reset_ptrs[..core.nop()].to_vec())
    }
    /// Distances in bytes between the values of a step (`NpyIter_GetInnerStrideArray`).
    pub fn inner_strides(&self) -> Result<Vec<isize>> {
        self.get(|core| core.inner_strides().to_vec())
    }
    /// Number of values of a step (`NpyIter_GetInnerLoopSizePtr`) with an external loop.
    pub fn inner_loop_size(&self) -> Result<usize> {
        self.get(|core| core.inner_size() as usize)
    }
    /// Strides of the operands along an axis (`NpyIter_GetAxisStrideArray`): one of the
    /// multi-index, or without that the fastest one for 0.
    pub fn axis_strides(&self, axis: isize) -> Result<Vec<isize>> {
        let state = self.lock()?;
        let (core, nop) = (state.core()?, state.core()?.nop());
        if axis < 0 || axis >= core.ndim as isize {
            bail!(Value, "axis out of bounds in iterator GetStrideAxisArray");
        }
        let found = if core.flags.contains(ItFlags::HASMULTIINDEX) {
            (0..core.ndim).find(|&d| core.original_axis(d, core.ndim).0 == axis)
        } else {
            Some(axis as usize)
        };
        match found {
            Some(d) => Ok(core.axis_strides(d)[..nop].to_vec()),
            None => bail!(Runtime, "internal error in iterator perm"),
        }
    }
    /// Is this the first time that the current elements of a reduced operand appear
    /// (`NpyIter_IsFirstVisit`)? Then they still have to be initialised.
    pub fn is_first_visit(&self, operand: usize) -> Result<bool> {
        let state = self.lock()?;
        let core = state.core()?;
        Ok(core.is_first_visit(Self::operand(core, operand as isize)?))
    }
    /// Strides of a new array for elements of `itemsize` bytes in the order of the iterator
    /// (`NpyIter_CreateCompatibleStrides`). Needs
    /// [`MULTI_INDEX`](super::IterFlags::MULTI_INDEX) and
    /// [`DONT_NEGATE_STRIDES`](super::IterFlags::DONT_NEGATE_STRIDES).
    pub fn create_compatible_strides(&self, itemsize: usize) -> Result<Strides> {
        let state = self.lock()?;
        let core = state.core()?;
        if !core.flags.contains(ItFlags::HASMULTIINDEX) {
            bail!(
                Runtime,
                "Iterator CreateCompatibleStrides may only be called \
                 if a multi-index is being tracked"
            );
        }
        let mut out: Strides = smallvec![0; core.ndim];
        let mut stride = itemsize as isize;
        for d in 0..core.ndim {
            let (axis, backwards) = core.original_axis(d, core.ndim);
            if backwards {
                bail!(
                    Runtime,
                    "Iterator CreateCompatibleStrides may only be called \
                     if DONT_NEGATE_STRIDES was used to prevent reverse iteration of an axis"
                );
            }
            out[axis as usize] = stride;
            stride = stride.wrapping_mul(core.axes[d].len);
        }
        Ok(out)
    }
    /// Start again with other first elements (`NpyIter_ResetBasePointers`), which is what
    /// [`nested_iters`](super::nested_iters) does for the inner iterators.
    ///
    /// # Safety
    /// From each new address, the iterator must reach only elements of the operand.
    pub unsafe fn reset_base_pointers(&self, base: &[*mut u8]) -> Result<()> {
        let mut state = self.lock()?;
        let core = state.core_mut()?;
        if base.len() != core.nop() {
            bail!(Value, "there must be one pointer per operand");
        }
        // SAFETY: that is up to the caller.
        unsafe { core.reset_base_ptrs(base)? };
        state.restart();
        state.reset_child()
    }

    /// Connect an iterator to the next inner one, and let that start at the current position.
    pub(super) fn set_child(&self, child: NdIter) -> Result<()> {
        let mut state = self.lock()?;
        state.child = Some(child);
        state.reset_first_child()
    }
}

impl State {
    fn values(&self) -> Result<Vec<NdArray>> {
        self.current()?;
        let core = self.with_values()?;
        let external = core.flags.contains(ItFlags::EXLOOP) as usize;
        Ok((0..core.nop()).map(|i| value(core, i, external)).collect())
    }

    fn next_values(&mut self) -> Option<Result<Vec<NdArray>>> {
        if self.core.is_none() || !self.can_step || self.finished {
            return None;
        }
        if self.started {
            match self.core_mut().and_then(Core::next) {
                Ok(true) => {}
                Ok(false) => {
                    self.finished = true;
                    return None;
                }
                Err(e) => {
                    self.finished = true;
                    return Some(Err(e));
                }
            }
            if let Err(e) = self.reset_child() {
                return Some(Err(e));
            }
        }
        self.started = true;
        Some(self.values())
    }

    /// Like `reset_child`, but only for the next iterator.
    fn reset_first_child(&mut self) -> Result<()> {
        let Some(child) = &self.child else { return Ok(()) };
        let ptrs = self.core()?.data_ptrs();
        let mut child = child.lock()?;
        // SAFETY: as in `reset_child`.
        unsafe { child.core_mut()?.reset_base_ptrs(ptrs) }
    }
}

/// `NpyIter_GetIterView`
fn itview(core: &Core, op: usize) -> Result<NdArray> {
    if core.flags.contains(ItFlags::BUFFER) {
        bail!(Value, "cannot provide an iterator view when buffering is enabled");
    }
    let o = &core.ops[op];
    let axes = (0..core.ndim).rev();
    let shape: Dims = axes.clone().map(|d| core.axes[d].len as usize).collect();
    let strides: Strides = axes.map(|d| core.stride(d, op)).collect();
    let (array, writeable) = (o.array(), o.flags.contains(OpItFlags::WRITE));
    checked_nbytes(&shape, array.itemsize())?;
    if core.void && core.size != 0 {
        bail!(Value, "cannot provide an iterator view of an operand without elements");
    }
    // SAFETY: these are the elements that the iterator reaches.
    Ok(unsafe {
        NdArray::from_raw_parts(
            array.storage().clone(),
            core.reset_ptrs[op],
            array.dtype().clone(),
            shape,
            strides,
            writeable,
        )
    })
}

impl Iterator for NdIter {
    type Item = Result<Vec<NdArray>>;
    /// See [`NdIter::next_values`].
    #[inline]
    fn next(&mut self) -> Option<Result<Vec<NdArray>>> {
        self.next_values()
    }
}

impl std::fmt::Debug for NdIter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let mut out = f.debug_struct("NdIter");
        match self.lock() {
            Err(_) => out.field("busy", &true),
            Ok(state) => match &state.core {
                None => out.field("closed", &true),
                Some(core) => out
                    .field("nop", &core.nop())
                    .field("shape", &core.shape())
                    .field("iterindex", &core.iterindex())
                    .field("finished", &state.finished),
            },
        };
        out.finish()
    }
}
