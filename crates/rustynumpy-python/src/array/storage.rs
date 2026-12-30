//! The parts of an array object that can be replaced while it is in use.
//!
//! Python code can run in the middle of an operation, and other threads while it goes on without
//! the interpreter lock. When such code gives an array another shape, dtype or size, the operation
//! still uses what the array had before:
//!
//! * The shape, the strides and the dtype object are released when all calls that are running have
//!   returned, see [`crate::support::calls`].
//! * The memory of the elements is only released if the one who asks is the only one that knows the
//!   array. Otherwise, the array keeps it for as long as it lives. This is also what views,
//!   iterators and buffers need, which remember the address of the memory for longer than a call.
//!
//! Most of the time nobody uses the memory, though there are other references to the array, which
//! could be attributes for example. For this reason, arrays count the objects that remember the
//! address. Only if there are any, or if other calls are running, somebody can know it.

use super::{ArrayObject, memory};
use crate::prelude::*;
use crate::support::CALLS;
use pyo3::exceptions::{PyMemoryError, PyValueError};
use rustynumpy_core::Element;
use rustynumpy_core::alloc::Allocated;
use rustynumpy_core::shape::Resize;
use rustynumpy_core::vstring::Binding;
use std::ffi::c_int;
use std::ptr::null_mut;

const _: () = assert!(rustynumpy_core::MAXDIMS <= u8::MAX as usize);

/// What this implementation adds to NumPy's struct for arrays. All zeros are a valid value.
pub struct Storage {
    /// How many objects remember the address of the memory. Stays at the largest value, if it ever
    /// gets there.
    pins: u32,
    /// Whether somebody has got a buffer of the array or the address as a number. They keep the array
    /// alive, but do not tell when they are done.
    is_exported: bool,
    /// Rank at allocation. A native caller can change the public nd.
    pub(super) axes_rank: u8,
    /// Exact size of the allocation, independent of changes to the C
    /// metadata. The sentinel keeps larger capacities in Extra.
    small_capacity: u16,
    /// Only if there is anything unusual.
    extra: Option<Box<Extra>>,
}

#[derive(Default)]
struct Extra {
    /// Size in bytes for blocks too large for the inline field.
    capacity: usize,
    /// What has to live as long as the array.
    kept: Vec<Py<PyAny>>,
    strings: Option<Binding>,
}

/// The shape and the strides of an array object, in a block of their own.
pub struct Axes {
    ndim: usize,
    /// First the lengths, then the strides. Null if there are no axes.
    block: *mut isize,
}

// SAFETY: this is only used and released by threads that have the interpreter lock.
unsafe impl Send for Axes {}

impl Axes {
    #[inline]
    pub fn new(shape: &[isize], strides: &[isize]) -> PyResult<Axes> {
        debug_assert_eq!(shape.len(), strides.len());
        let ndim = shape.len();
        if ndim > rustynumpy_core::MAXDIMS {
            return Err(PyValueError::new_err("too many dimensions"));
        }
        if ndim == 0 {
            let block = null_mut();
            return Ok(Axes { ndim, block });
        }
        // SAFETY: the block has room for both slices.
        unsafe {
            let block = memory::raw::axes(ndim);
            if block.is_null() {
                return Err(PyMemoryError::new_err(()));
            }
            block.copy_from_nonoverlapping(shape.as_ptr(), ndim);
            block
                .add(ndim)
                .copy_from_nonoverlapping(strides.as_ptr(), ndim);
            Ok(Axes { ndim, block })
        }
    }

    /// NumPy keeps the dimensions and strides at the same address on a
    /// same-rank resize. In particular scipy.spatial._qhull caches a shape
    /// pointer while it grows the coplanar array. An outstanding Rust call
    /// may instead still be using a snapshot of the old layout.
    unsafe fn resized(self, array: *mut ArrayObject) {
        // SAFETY: resize has exclusive access if there are no other
        // active calls. Both blocks hold the same number of axes.
        unsafe {
            if self.ndim == (*array).nd as usize
                && self.ndim == usize::from((*array).storage.axes_rank)
                && !CALLS.others_are_running()
            {
                if self.ndim != 0 {
                    (*array)
                        .dimensions
                        .copy_from_nonoverlapping(self.block, 2 * self.ndim);
                }
            } else {
                release_part(self.exchange(array));
            }
        }
    }

    /// Gives them to an array object, and returns those it had before.
    ///
    /// # Safety
    /// A valid array object, whose memory they describe.
    #[inline]
    pub unsafe fn exchange(self, array: *mut ArrayObject) -> Axes {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let strides = match self.ndim {
                0 => null_mut(),
                ndim => self.block.add(ndim),
            };
            let former = Axes {
                ndim: usize::from((*array).storage.axes_rank),
                block: (*array).dimensions,
            };
            (*array).storage.axes_rank = self.ndim as u8;
            (*array).nd = self.ndim as c_int;
            (*array).dimensions = self.block;
            (*array).strides = strides;
            std::mem::forget(self);
            former
        }
    }
}

impl Drop for Axes {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the block is ours, or null.
        unsafe { memory::raw::free_axes(self.block, self.ndim) }
    }
}

/// Releases something that an array had before. If other calls are running, they may still use it.
pub fn release_part(part: impl Send + 'static) {
    if CALLS.others_are_running() {
        CALLS.release_later(part);
    }
}

/// Changes a pin count, if an object is an array.
///
/// # Safety
/// A live object.
#[inline]
unsafe fn count_pin(object: *mut ffi::PyObject, change: i32) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if ffi::PyObject_TypeCheck(object, super::ARRAY_TYPE.as_ptr()) != 0 {
            let pins = &raw mut (*object.cast::<ArrayObject>()).storage.pins;
            if *pins != u32::MAX {
                *pins = (*pins).wrapping_add_signed(change);
            }
        }
    }
}

/// A reference to the object that owns some memory, for whoever remembers the address for longer
/// than a call. If it is an array, the memory stays valid as long as this lives, no matter what
/// happens to the array.
pub struct Pinned<T = PyArray>(Py<T>);

impl<T> Pinned<T> {
    pub fn new(owner: &Bound<'_, T>) -> Pinned<T> {
        // SAFETY: a live object. This is undone when the reference is dropped.
        unsafe { count_pin(owner.as_ptr(), 1) };
        Pinned(owner.clone().unbind())
    }

    #[inline]
    pub fn bind<'py>(&self, py: Python<'py>) -> &Bound<'py, T> {
        self.0.bind(py)
    }

    pub fn clone_ref(&self, py: Python<'_>) -> Pinned<T> {
        Pinned::new(self.bind(py))
    }

    /// Becomes a plain pointer, which [`Pinned::from_ptr`] takes back.
    pub fn into_ptr(self) -> *mut ffi::PyObject {
        std::mem::ManuallyDrop::new(self).0.as_ptr()
    }

    /// Forgets the address, and gives the reference to the caller.
    pub fn unpin(self) -> *mut ffi::PyObject {
        // SAFETY: the reference is still there.
        unsafe { count_pin(self.0.as_ptr(), -1) };
        self.into_ptr()
    }
}

impl Pinned<PyAny> {
    /// # Safety
    /// The pointer must be null, or come from [`Pinned::into_ptr`] and not be used afterwards.
    pub unsafe fn from_ptr(py: Python<'_>, ptr: *mut ffi::PyObject) -> Option<Pinned<PyAny>> {
        // SAFETY: guaranteed by the caller.
        unsafe { Bound::from_owned_ptr_or_opt(py, ptr) }.map(|owner| Pinned(owner.unbind()))
    }
}

impl<T> Drop for Pinned<T> {
    #[inline]
    fn drop(&mut self) {
        // SAFETY: the reference is still there. Objects are only released by threads that have the
        // interpreter lock.
        unsafe { count_pin(self.0.as_ptr(), -1) };
    }
}

/// Notes that somebody outside of this extension gets the address of an array's memory.
pub fn note_export(array: &Arr<'_>) {
    // SAFETY: a live array.
    unsafe { (*array.as_array_ptr()).storage.is_exported = true };
}

/// Lets an object live as long as an array.
pub fn keep(array: &Arr<'_>, object: Py<PyAny>) {
    // SAFETY: a live array. Nobody else looks at this part of it.
    let extra = unsafe { &mut (*array.as_array_ptr()).storage.extra };
    extra.get_or_insert_default().kept.push(object);
}

/// Transfers ownership with the block. A view pins the owner instead.
pub(super) fn set_strings(array: &Arr<'_>, strings: Binding) {
    // SAFETY: the array is still under construction, with the GIL held.
    let extra = unsafe { &mut (*array.as_array_ptr()).storage.extra };
    extra.get_or_insert_default().strings = Some(strings);
}

/// # Safety
/// Only during deallocation, after clearing references and before freeing
/// the block. Its address can immediately be reused by another thread.
pub(super) unsafe fn release_strings(array: *mut ArrayObject) {
    // SAFETY: guaranteed by the caller.
    if let Some(extra) = unsafe { &mut (*array).storage.extra } {
        drop(extra.strings.take());
    }
}

/// Releases what an array has kept.
///
/// # Safety
/// Only during deallocation.
pub unsafe fn release_kept(array: *mut ArrayObject) {
    // SAFETY: guaranteed by the caller.
    let extra = unsafe { (*array).storage.extra.take() };
    drop(extra);
}

/// The size of the block of memory of an array.
fn capacity(array: &Arr<'_>, nbytes: usize) -> usize {
    // SAFETY: a live array.
    unsafe { allocated_bytes(array.as_array_ptr()).max(nbytes) }
}

/// # Safety
/// A live array whose storage has not been released.
pub(super) unsafe fn allocated_bytes(array: *mut ArrayObject) -> usize {
    // SAFETY: the storage is live.
    let storage = unsafe { &(*array).storage };
    match storage.small_capacity {
        u16::MAX => storage.extra.as_ref().expect("large allocation").capacity,
        size => usize::from(size),
    }
}

pub(super) fn set_capacity(array: &Arr<'_>, capacity: usize) {
    // SAFETY: a live array. Nobody else looks at this part of it.
    let storage = unsafe { &mut (*array.as_array_ptr()).storage };
    storage.small_capacity = u16::try_from(capacity).unwrap_or(u16::MAX);
    if storage.small_capacity == u16::MAX {
        storage.extra.get_or_insert_default().capacity = capacity;
    }
}

/// Exchanges the sizes of the blocks of two arrays, which exchange their memory.
pub fn swap_capacity(a: &Arr<'_>, b: &Arr<'_>) {
    let (for_b, for_a) = (capacity(a, 0), capacity(b, 0));
    set_capacity(a, for_a);
    set_capacity(b, for_b);
    // Move the string bindings with the blocks, leaving pins and kept
    // objects on their original arrays. The arrays may be identical.
    let take = |array: &Arr<'_>| {
        // SAFETY: one short exclusive borrow at a time under the GIL.
        let extra = unsafe { &mut (*array.as_array_ptr()).storage.extra };
        extra.as_mut().and_then(|e| e.strings.take())
    };
    let (first, second) = (take(a), take(b));
    if let Some(strings) = first {
        set_strings(b, strings);
    }
    if let Some(strings) = second {
        set_strings(a, strings);
    }
}

/// Whether nobody but the function that has called a method of an array can use the array: there are
/// no other references than one on its stack and maybe one of its variables.
fn belongs_to_caller(array: &Arr<'_>) -> bool {
    // SAFETY: a live object.
    match unsafe { ffi::Py_REFCNT(array.as_ptr()) } {
        1 => true,
        // Since Python 3.14, the reference on the stack may not be counted.
        2 => cfg!(not(Py_3_14)) && is_variable_of_caller(array).unwrap_or(false),
        _ => false,
    }
}

/// An array together with the layout that it had when it was converted or checked.
///
/// Python code that runs later, for example to convert the next argument, may change the array.
/// Its memory stays until the call has ended, so the layout can be used until then.
pub struct Checked<'py> {
    pub array: Arr<'py>,
    pub layout: RawArray,
}

impl<'py> Checked<'py> {
    pub fn new(array: Arr<'py>) -> Checked<'py> {
        let layout = array.raw().detached();
        Checked { array, layout }
    }

    /// # Safety
    /// The array must have been contiguous, aligned and of type `T` when it was checked.
    pub unsafe fn elements<T: Element>(&self) -> &[T] {
        // SAFETY: guaranteed by the caller.
        unsafe { std::slice::from_raw_parts(self.layout.data.cast(), self.layout.size()) }
    }
}

/// Whether the innermost Python function has a variable that refers to an object.
pub fn is_variable_of_caller(obj: &Obj<'_>) -> PyResult<bool> {
    let py = obj.py();
    // SAFETY: the frame waits for the current call to return. The functions return new references.
    unsafe {
        let frame = ffi::PyEval_GetFrame();
        if frame.is_null() {
            return Ok(false);
        }
        let code = Bound::from_owned_ptr(py, ffi::PyFrame_GetCode(frame).cast());
        for names in [
            intern!(py, "co_varnames"),
            intern!(py, "co_cellvars"),
            intern!(py, "co_freevars"),
        ] {
            for name in code.getattr(names)?.cast::<PyTuple>()? {
                let value = ffi::PyFrame_GetVar(frame, name.as_ptr());
                match Bound::from_owned_ptr_or_opt(py, value) {
                    Some(value) if value.is(obj) => return Ok(true),
                    Some(_) => {}
                    // The variable has no value yet.
                    None => ffi::PyErr_Clear(),
                }
            }
        }
        let globals = Bound::from_owned_ptr(py, ffi::PyFrame_GetGlobals(frame));
        let globals = globals.cast::<PyDict>()?;
        Ok(globals.iter().any(|(_, value)| value.is(obj)))
    }
}

/// Whether somebody can know the address of an array's memory, and still use it.
fn is_known(array: &Arr<'_>) -> bool {
    // SAFETY: a live array.
    let storage = unsafe { &(*array.as_array_ptr()).storage };
    let can_be_known = storage.pins > 0 || storage.is_exported;
    (can_be_known || CALLS.others_are_running()) && !belongs_to_caller(array)
}

/// Releases an array that has got the memory which another one had before.
pub fn retire(array: &Arr<'_>, former: Arr<'_>) {
    if is_known(array) {
        keep(array, former.into_any().unbind());
    }
}

const NOT_ALONE: &str = "cannot resize an array that references or is referenced\n\
    by another object in this way.\n\
    Use the np.resize function to get a new resized copy or\n \
    set refcheck=False to disable this check";

/// Fails if there are other references to an array than those of the function that wants to resize
/// it, as far as one can tell.
fn check_references(array: &Arr<'_>) -> PyResult<()> {
    // SAFETY: a live array.
    let (count, pins) = unsafe {
        let pins = (*array.as_array_ptr()).storage.pins;
        (ffi::Py_REFCNT(array.as_ptr()), pins)
    };
    let expected = if cfg!(Py_3_14) { 1 } else { 2 };
    let message = match count {
        count if count <= expected && pins == 0 => return Ok(()),
        2 if pins == 0 => {
            "cannot resize an array that may be referenced by another object.\n\
             It is possible that this is a false positive.\n\
             If you are sure that the array is uniquely referenced, set refcheck=False."
        }
        _ => NOT_ALONE,
    };
    Err(PyValueError::new_err(message))
}

/// Changes the shape and size of an array in place, which moves its memory
/// (`PyArray_Resize_int`). New elements are zero.
pub fn resize(array: &Arr<'_>, shape: &[isize], refcheck: bool) -> PyResult<()> {
    let mut raw = array.raw().detached();
    let resize = Resize::new(&raw, shape).or_raise()?;
    let obj = array.as_array_ptr();
    let axes = Axes::new(&resize.shape, &resize.strides)?;
    if resize.moves_memory() {
        // SAFETY: a live array.
        if unsafe { !(*obj).base.is_null() || !(*obj).weakreflist.is_null() } {
            return Err(PyValueError::new_err(NOT_ALONE));
        }
        if refcheck {
            check_references(array)?;
        }
        let is_known = is_known(array);
        if is_known || raw.dtype.has_refs() {
            return replace_memory(array, raw, &resize, axes, is_known);
        }
        // SAFETY: nobody else uses the memory, and its original allocator is still alive. The array gets to know its new place, also after an error.
        unsafe {
            let resized = resize.run(&mut raw, |data, size| {
                memory::resize_data(array.py(), obj, data, size)
            });
            (*obj).data = raw.data;
            resized.or_raise()?;
        }
        set_capacity(array, resize.nbytes().max(1));
    } else {
        resize.describe(&mut raw);
    }
    // SAFETY: the array has this layout now.
    unsafe {
        (*obj).flags = raw.flags.0 as _;
        axes.resized(obj);
    }
    Ok(())
}

/// Resizes an array whose old memory cannot be released before the array has its final state, or as
/// long as the array lives if somebody can know the address.
///
/// In the second case the elements stay where they are as long as there is room for them. If they
/// need more memory they get much more, so that an array that grows step by step does not leave a
/// block behind for every step.
fn replace_memory(
    array: &Arr<'_>,
    mut raw: RawArray,
    resize: &Resize,
    axes: Axes,
    is_known: bool,
) -> PyResult<()> {
    let obj = array.as_array_ptr();
    let itemsize = raw.itemsize();
    let has_refs = raw.dtype.has_refs();
    let (old, new) = (raw.nbytes(), resize.nbytes());
    let block = capacity(array, old);
    let new_block = |nbytes: usize| {
        let shape = [(nbytes / itemsize) as isize];
        let allocated = Allocated::uninit(&shape, raw.dtype.clone(), Order::C).or_raise()?;
        let new = PyArray::wrap_allocated(array.py(), allocated, None, None)?;
        if let Some(info) = raw.dtype.vstring_info() {
            // SAFETY: this is a private, zeroed block, before any strings
            // have moved. Keep the old offsets valid in both allocations.
            unsafe {
                let extra = &mut (*new.as_array_ptr()).storage.extra;
                if let Some(binding) = extra.as_mut().and_then(|e| e.strings.as_mut()) {
                    binding.use_arena_of(info);
                }
            }
        }
        Ok::<_, PyErr>(new)
    };
    // Elements with references are moved, so that there is always one array that owns them. Zeros
    // are valid elements of their dtypes, so that nobody finds anything invalid in the old place.
    let moved = |from: *mut u8, to: *mut u8, nbytes: usize| {
        // SAFETY: only called for two blocks that have this size.
        unsafe {
            to.copy_from_nonoverlapping(from, nbytes);
            if has_refs {
                from.write_bytes(0, nbytes);
            }
        }
    };
    // This gets what the array does not need any more.
    let mut former = None;
    let mut size = block;
    if !is_known || new > block {
        let other = if is_known && new < block + block / 2 {
            new_block(2 * block).or_else(|_| new_block(new))?
        } else {
            new_block(new)?
        };
        let former_axes = Axes::new(&[(old / itemsize) as isize], &[itemsize as isize])?;
        size = other.size() * itemsize;
        moved(raw.data, other.data(), old.min(new));
        // SAFETY: the other array gets the old memory with all elements that are left in it.
        unsafe {
            let holder = other.as_array_ptr();
            std::ptr::swap(&raw mut (*holder).data, &raw mut raw.data);
            std::ptr::swap(&raw mut (*holder).mem_handler, &raw mut (*obj).mem_handler);
            former_axes.exchange(holder);
        }
        swap_capacity(array, &other);
        former = Some(other);
    } else if new < old && has_refs {
        let surplus = new_block(old - new)?;
        moved(raw.data.wrapping_add(new), surplus.data(), old - new);
        former = Some(surplus);
    }
    // SAFETY: there is room for the new elements, and the array gets to know its layout.
    let filled = unsafe {
        let filled = resize.fill_added(&raw);
        resize.describe(&mut raw);
        (*obj).data = raw.data;
        (*obj).flags = raw.flags.0 as _;
        axes.resized(obj);
        filled
    };
    set_capacity(array, size.max(1));
    // Releasing elements can run Python code, which finds the array as it is from now on.
    match former {
        Some(former) if is_known => keep(array, former.into_any().unbind()),
        former => drop(former),
    }
    filled.or_raise()
}
