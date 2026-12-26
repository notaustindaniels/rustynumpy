//! `numpy.ndarray`: its instances, and how other parts of the extension make and read them
//! (`_core/src/multiarray/arrayobject.c`, `PyArray_NewFromDescr_int` in `ctors.c`).
//!
//! An instance holds a core [`NdArray`], which is itself a handle, and next to it what only Python
//! can see: the base object, the dtype object and weak references. Three rules keep that apart from
//! the running of Python code:
//!
//! * [`extract`] and [`Array::handle`] give a handle of your own. It stays valid whatever happens to
//!   the object, and it is what any function uses that might call Python.
//! * [`Array::borrow`] is for looking at the array in place, which has to end before Python code
//!   runs: assignments to `a.shape` and the like fail as long as it lasts.
//! * Writing starts with [`require_writeable`], which knows about views with a warning.

pub mod attributes;
pub mod buffer;
pub mod calculation;
pub mod compare;
pub mod convert;
pub mod flags;
pub mod lookup;
pub mod make;
pub mod methods;
pub mod number;
pub mod pickle;
pub mod select;
pub mod sequence;
pub mod shape;
pub mod text;
pub mod wrap;

use std::cell::{Cell, Ref, RefCell};
use std::mem::offset_of;
use std::ptr;

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::warnings::Category;

use crate::dtype;
use crate::runtime::{
    Object, OrRaise, Payload, Slot, StaticType, TypeBuilder, hooks, slot, types, warnings,
};

pub use make::{create, keep_dtype_object, new, new_like, scalar_or_array, view_of};
pub use wrap::wrap_result;

/// What an instance of `numpy.ndarray` holds.
pub struct Array {
    handle: RefCell<NdArray>,
    /// `a.base`, or null. Its memory is kept alive by the handle, this is only for the eye and for
    /// results that have to be written back.
    base: Cell<*mut ffi::PyObject>,
    /// `a.dtype`, or null as long as nobody asked for it.
    descr: Cell<*mut ffi::PyObject>,
    /// What the buffers point to that `a` has exported. They live as long as the array.
    exports: RefCell<Option<Box<buffer::Exports>>>,
    weakrefs: Cell<*mut ffi::PyObject>,
}

/// `numpy.ndarray`
pub static NDARRAY: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.ndarray")
        .instances_of::<Array>()
        .subclassable()
        .flags(ffi::Py_TPFLAGS_SEQUENCE)
        .slots(SLOTS)
        .slots(number::OPERATORS)
        .slots(number::UNARY)
        .slots(number::SLOTS)
        .slots(sequence::SLOTS)
        .slots(buffer::SLOTS)
        .methods(methods::METHODS)
        .methods(methods::FORWARDED)
        .properties(attributes::PROPERTIES)
        .build(py)
});

static SLOTS: &[Slot] = &[
    slot::tp_new(make::tp_new),
    slot::tp_repr(text::repr),
    slot::tp_str(text::str),
    slot::tp_richcompare(compare::rich_compare),
    slot::tp_hash_not_implemented(),
    slot::tp_iter(sequence::iter),
];

// SAFETY: the type is made with `instances_of`, and `Cell` has the layout of what it holds.
unsafe impl Payload for Array {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &NDARRAY;
    const WEAKREFS: Option<usize> = Some(offset_of!(Array, weakrefs));
}

/// Tell the runtime about arrays.
pub fn install() {
    hooks::DISCOVER_DTYPE.set(crate::coerce::scalar::dtype_of);
    hooks::ARRAY_NDIM.set(|object| types::data::<Array>(object).map(|a| a.borrow().ndim()));
    hooks::ARRAY_HANDLE.set(extract);
    hooks::ARRAY_OBJECT.set(make::new);
    hooks::ARRAY_HANDLER.set(|object| {
        let owns = types::data::<Array>(object)
            .is_some_and(|a| a.borrow().flags().contains(ArrayFlags::OWNDATA));
        match owns {
            true => crate::module::functions::current_handler(object.py()).map(Some),
            false => Ok(None),
        }
    });
}

/// `isinstance(object, numpy.ndarray)` (`PyArray_Check`)
#[inline]
pub fn is_array(object: &Object<'_>) -> bool {
    NDARRAY.is_instance(object)
}

/// `type(object) is numpy.ndarray` (`PyArray_CheckExact`)
#[inline]
pub fn is_exact(object: &Object<'_>) -> bool {
    NDARRAY.is_exact(object)
}

/// A handle to the elements of an array, `None` for other objects.
#[inline]
pub fn extract(object: &Object<'_>) -> Option<NdArray> {
    types::data::<Array>(object).map(Array::handle)
}

/// The instance behind the first argument of a method.
#[inline]
pub(crate) fn this<'a>(slf: &'a Object<'_>) -> &'a Array {
    match types::data(slf) {
        Some(array) => array,
        None => unreachable!("Python checks the type of `self`"),
    }
}

impl Array {
    #[inline(always)]
    fn from_handle(handle: NdArray) -> Array {
        Array {
            handle: RefCell::new(handle),
            base: Cell::new(ptr::null_mut()),
            descr: Cell::new(ptr::null_mut()),
            exports: RefCell::default(),
            weakrefs: Cell::new(ptr::null_mut()),
        }
    }

    /// A handle to the same elements, independent of what happens to this object.
    #[inline]
    pub fn handle(&self) -> NdArray {
        self.borrow().clone()
    }

    /// The array in place. The borrow must end before Python code can run.
    #[inline]
    pub fn borrow(&self) -> Ref<'_, NdArray> {
        if dtype::renames::happened() {
            self.adopt_names();
        }
        self.handle.borrow()
    }

    /// [`Array::borrow`], unless that takes more than a look.
    #[inline]
    fn try_borrow(&self) -> Option<Ref<'_, NdArray>> {
        if dtype::renames::happened() { None } else { self.handle.try_borrow().ok() }
    }

    /// Follow the dtype object, whose `names` somebody may have changed.
    #[cold]
    fn adopt_names(&self) {
        let new = dtype::renames::current(self.handle.borrow().dtype());
        if let Some(new) = new
            && let Ok(mut handle) = self.handle.try_borrow_mut()
        {
            *handle = handle.clone().with_dtype(new);
        }
    }

    /// Change the handle without running Python code.
    pub(crate) fn update<R>(&self, change: impl FnOnce(&mut NdArray) -> R) -> R {
        change(&mut self.handle.borrow_mut())
    }

    /// Let the object stand for another array, for example of another dtype.
    pub(crate) fn replace(&self, handle: NdArray) {
        let old = self.handle.replace(handle);
        // This can release objects, which runs Python code.
        drop(old);
    }

    /// `a.base`
    pub fn base<'py>(&self, py: Python<'py>) -> Option<Object<'py>> {
        // SAFETY: null or an object that this instance owns.
        unsafe { Bound::from_borrowed_ptr_or_opt(py, self.base.get()) }
    }

    fn replace_base(&self, py: Python<'_>, base: Option<Object<'_>>) {
        let new = base.map_or(ptr::null_mut(), Bound::into_ptr);
        let old = self.base.replace(new);
        // SAFETY: null or a reference that the field owned.
        drop(unsafe { Bound::from_owned_ptr_or_opt(py, old) });
    }

    /// `a.dtype`: the same object each time, and the same for views and their base.
    pub fn dtype_object<'py>(&self, py: Python<'py>) -> PyResult<Object<'py>> {
        // SAFETY: null or an object that this instance owns.
        if let Some(known) = unsafe { Bound::from_borrowed_ptr_or_opt(py, self.descr.get()) } {
            return Ok(known);
        }
        let own = self.borrow().dtype().clone();
        let base = self.base(py);
        let object = match base.as_ref().and_then(types::data::<Array>) {
            Some(base) if base.borrow().dtype().is_copy_of(&own) => base.dtype_object(py)?,
            _ => dtype::object(py, &own)?,
        };
        if self.borrow().dtype().is_same(&own) {
            self.set_dtype_object(&object);
        }
        Ok(object)
    }

    /// Remember the object for the dtype of the array, which it must stand for.
    fn set_dtype_object(&self, object: &Object<'_>) {
        let old = self.descr.replace(object.clone().into_ptr());
        // SAFETY: null or a reference that the field owned.
        drop(unsafe { Bound::from_owned_ptr_or_opt(object.py(), old) });
    }

    fn forget_dtype_object(&self, py: Python<'_>) {
        let old = self.descr.replace(ptr::null_mut());
        // SAFETY: as above.
        drop(unsafe { Bound::from_owned_ptr_or_opt(py, old) });
    }

    /// Are there references to the array that do not count for `sys.getrefcount`?
    fn has_weakrefs(&self) -> bool {
        !self.weakrefs.get().is_null()
    }
}

impl Drop for Array {
    fn drop(&mut self) {
        if self.base.get().is_null() && self.descr.get().is_null() {
            return;
        }
        // SAFETY: a payload is only dropped as part of its Python object.
        let py = unsafe { Python::assume_attached() };
        if self.borrow().flags().contains(ArrayFlags::WRITEBACKIFCOPY)
            && let Some(base) = self.base(py)
        {
            write_back_late(self, &base);
        }
        self.replace_base(py, None);
        self.forget_dtype_object(py);
    }
}

/// Somebody forgot [`resolve_writeback`].
#[cold]
fn write_back_late(array: &Array, original: &Object<'_>) {
    let py = original.py();
    for result in [warn_missing_writeback(py), write_back(array, original)] {
        if let Err(error) = result {
            let place = pyo3::types::PyString::new(py, "array_dealloc");
            error.write_unraisable(py, Some(&place));
        }
    }
}

fn warn_missing_writeback(py: Python<'_>) -> PyResult<()> {
    warnings::warn(
        py,
        Category::Runtime,
        "WRITEBACKIFCOPY detected in clearing of array.  Required call to \
         PyArray_ResolveWritebackIfCopy or PyArray_DiscardWritebackIfCopy is missing.",
    )
}

/// Give up everything the array refers to (`clear_array_attributes`), before `__setstate__` fills it
/// again.
fn clear(slf: &Object<'_>) -> PyResult<()> {
    let py = slf.py();
    let array = this(slf);
    if let Some(base) = array.base(py)
        && array.borrow().flags().contains(ArrayFlags::WRITEBACKIFCOPY)
    {
        warn_missing_writeback(py)?;
        write_back(array, &base)?;
    }
    array.replace_base(py, None);
    array.forget_dtype_object(py);
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// the base object

/// Say which object the memory of a new array belongs to (`PyArray_SetBaseObject`). Chains of views
/// are shortened: the base is the first object that is not an array, has another type or owns its
/// data.
#[inline]
pub fn set_base<'py>(array: &Object<'py>, base: Object<'py>) -> PyResult<()> {
    let py = array.py();
    let own = this(array);
    if !own.base.get().is_null() {
        return Err(PyValueError::new_err(
            "Cannot set the NumPy array 'base' dependency more than once",
        ));
    }
    let mut found = base;
    while !found.is(array)
        && let Some(data) = types::data::<Array>(&found)
    {
        let flags = data.borrow().flags();
        if flags.contains(ArrayFlags::WARN_ON_WRITE) {
            own.update(|a| a.set_flag(ArrayFlags::WARN_ON_WRITE, true));
        }
        if flags.contains(ArrayFlags::OWNDATA) {
            break;
        }
        match data.base(py) {
            Some(next) if next.get_type().is(array.get_type()) => found = next,
            _ => break,
        }
    }
    if found.is(array) {
        return Err(PyValueError::new_err(
            "Cannot create a circular NumPy array 'base' dependency",
        ));
    }
    own.replace_base(py, Some(found));
    Ok(())
}

/// Could the array be made writeable (`_IsWriteable`)? It can if it has no base or a base that is
/// writeable; if the memory belongs to something else, that has to agree.
fn may_become_writeable(array: &Array, py: Python<'_>) -> bool {
    let mut base = array.base(py);
    if array.borrow().flags().contains(ArrayFlags::OWNDATA) {
        return true;
    }
    loop {
        let Some(object) = base else { return true };
        let Some(data) = types::data::<Array>(&object) else {
            return buffer::is_writeable(&object);
        };
        let flags = data.borrow().flags();
        if flags.contains(ArrayFlags::WRITEABLE) {
            return true;
        }
        base = data.base(py);
        if base.is_none() || flags.contains(ArrayFlags::OWNDATA) {
            return false;
        }
    }
}

// ---------------------------------------------------------------------------------------------
// writing

/// Fails if the array is read-only; call it before writing to `array` (`PyArray_FailUnlessWriteable`).
/// `what` is how the message calls it. Take the handle to write to after this.
#[inline]
pub fn require_writeable(array: &Object<'_>, what: &str) -> PyResult<()> {
    let flags = this(array).borrow().flags();
    if !flags.contains(ArrayFlags::WRITEABLE) {
        return Err(PyValueError::new_err(format!("{what} is read-only")));
    }
    if flags.contains(ArrayFlags::WARN_ON_WRITE) { might_be_written(array) } else { Ok(()) }
}

/// Issue the warning for results of `broadcast_arrays`, once for all arrays with the same memory
/// (`array_might_be_written`).
#[cold]
fn might_be_written(array: &Object<'_>) -> PyResult<()> {
    let py = array.py();
    warnings::warn(
        py,
        Category::Deprecation,
        "Numpy has detected that you (may be) writing to an array with\n\
         overlapping memory from np.broadcast_arrays. If this is intentional\n\
         set the WRITEABLE flag True or make a copy immediately before writing.",
    )?;
    let mut next = Some(array.clone());
    while let Some(object) = next {
        let Some(data) = types::data::<Array>(&object) else { break };
        data.update(|a| a.set_flag(ArrayFlags::WARN_ON_WRITE, false));
        next = data.base(py);
    }
    Ok(())
}

/// Make `copy`, an array without base, a stand-in for `original`: [`resolve_writeback`] copies it back
/// (`PyArray_SetWritebackIfCopyBase`). Until then the original is read-only.
pub fn set_writeback_base(copy: &Object<'_>, original: &Object<'_>) -> PyResult<()> {
    let data = this(copy);
    if !data.base.get().is_null() {
        return Err(PyValueError::new_err(
            "Cannot set array with existing base to WRITEBACKIFCOPY",
        ));
    }
    require_writeable(original, "WRITEBACKIFCOPY base")?;
    // Not `set_base`: chains stay as they are.
    data.replace_base(copy.py(), Some(original.clone()));
    data.update(|a| a.set_flag(ArrayFlags::WRITEBACKIFCOPY, true));
    this(original).update(|a| _ = a.force_writeable(false));
    Ok(())
}

/// Copy an array from [`set_writeback_base`] back to its original. Does nothing and returns false for
/// other arrays (`PyArray_ResolveWritebackIfCopy`).
pub fn resolve_writeback(copy: &Object<'_>) -> PyResult<bool> {
    let data = this(copy);
    let flagged = data.borrow().flags().contains(ArrayFlags::WRITEBACKIFCOPY);
    match data.base(copy.py()) {
        Some(base) if flagged => write_back(data, &base).map(|()| true),
        _ => Ok(false),
    }
}

/// Forget the original without copying back (`PyArray_DiscardWritebackIfCopy`).
pub fn discard_writeback(copy: &Object<'_>) {
    let data = this(copy);
    let flagged = data.borrow().flags().contains(ArrayFlags::WRITEBACKIFCOPY);
    if flagged && let Some(base) = data.base(copy.py()) {
        release_original(data, &base);
    }
}

fn release_original(data: &Array, original: &Object<'_>) -> Option<NdArray> {
    let handle = types::data::<Array>(original).map(|original| {
        original.update(|a| _ = a.force_writeable(true));
        original.handle()
    });
    data.update(|a| a.set_flag(ArrayFlags::WRITEBACKIFCOPY, false));
    data.replace_base(original.py(), None);
    handle
}

fn write_back(data: &Array, original: &Object<'_>) -> PyResult<()> {
    let copy = data.handle();
    match release_original(data, original) {
        Some(target) => target.assign(&copy).or_raise(),
        None => Ok(()),
    }
}
