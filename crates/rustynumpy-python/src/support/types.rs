//! Statically allocated type objects.

use crate::prelude::*;
use pyo3::impl_::trampoline::{self, MethodDef};
use std::cell::UnsafeCell;
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// Storage for a type object that is filled in when the module is imported.
///
/// NumPy's array, scalar and dtype types have fixed C layouts and unusual base
/// class combinations, so they are built directly rather than with `#[pyclass]`.
/// `T` is the C struct of the type object itself; instances of a metaclass
/// append fields to `PyTypeObject`.
#[repr(transparent)]
pub struct StaticType<T = ffi::PyTypeObject>(UnsafeCell<MaybeUninit<T>>);

// SAFETY: written once during module initialisation, afterwards managed by the
// interpreter under its own locking rules.
unsafe impl<T> Sync for StaticType<T> {}

impl<T> StaticType<T> {
    pub const fn new() -> StaticType<T> {
        const { assert!(size_of::<T>() >= size_of::<ffi::PyTypeObject>()) };
        StaticType(UnsafeCell::new(MaybeUninit::zeroed()))
    }

    #[inline]
    pub const fn as_ptr(&self) -> *mut ffi::PyTypeObject {
        self.0.get().cast()
    }

    /// The whole struct, including the fields a metaclass added.
    #[inline]
    pub const fn as_struct_ptr(&self) -> *mut T {
        self.0.get().cast()
    }

    /// Borrows the type object of a native extension without copying it.
    ///
    /// # Safety
    /// The object at ptr must have layout T, be ready and stay alive for
    /// the rest of the process. The caller must never call ready on it.
    pub unsafe fn from_ptr(ptr: *mut T) -> &'static Self {
        // SAFETY: StaticType is transparent over the mutable type storage.
        unsafe { &*ptr.cast::<Self>() }
    }

    pub fn bind<'py>(&self, py: Python<'py>) -> Bound<'py, PyType> {
        // SAFETY: called after `ready`, when this is a valid immortal type.
        unsafe { Bound::from_borrowed_ptr(py, self.as_ptr().cast()).cast_into_unchecked() }
    }

    /// Whether an object has this type or one that is derived from it. Unlike with `isinstance`,
    /// objects cannot pretend that they do by means of `__class__`.
    #[inline]
    pub fn is_type_of(&self, obj: &Obj<'_>) -> bool {
        // SAFETY: a live object. Types that are not ready yet are not the base of any other.
        unsafe { ffi::PyObject_TypeCheck(obj.as_ptr(), self.as_ptr()) != 0 }
    }

    /// Fills in the type and hands it to `PyType_Ready`. The closure sets the
    /// slots it needs; everything else is inherited from `tp_base`.
    ///
    /// # Safety
    /// The slots must agree with the basic size and with each other. Must run
    /// only once.
    pub unsafe fn ready(
        &self,
        py: Python<'_>,
        name: *const std::ffi::c_char,
        basicsize: usize,
        fill: impl FnOnce(&mut ffi::PyTypeObject),
    ) -> PyResult<()> {
        let ptr = self.as_ptr();
        // SAFETY: nobody else can see the type before it is ready.
        unsafe {
            (*ptr).ob_base.ob_base = ffi::PyObject_HEAD_INIT;
            (*ptr).tp_name = name;
            (*ptr).tp_basicsize = basicsize as isize;
            (*ptr).tp_flags = ffi::Py_TPFLAGS_DEFAULT;
            fill(&mut *ptr);
            if ffi::PyType_Ready(ptr) < 0 {
                return Err(PyErr::fetch(py));
            }
        }
        Ok(())
    }
}

/// The layout of objects that hold a Rust value and nothing else.
///
/// Types made for it need `size_of::<Instance<T>>()` as their basic size and
/// [`Instance::dealloc`] as `tp_dealloc`. Python code can run at almost any time, so
/// values that change belong into a `Cell` or `RefCell`.
#[repr(C)]
pub struct Instance<T> {
    ob_base: ffi::PyObject,
    value: T,
}

impl<T> Instance<T> {
    /// Where the value is in the object, for types that point to parts of it.
    pub const OFFSET: usize = std::mem::offset_of!(Self, value);

    /// Creates an instance of `ty`.
    ///
    /// # Safety
    /// `ty` must be a type for this layout.
    pub unsafe fn create<'py>(ty: &Bound<'py, PyType>, value: T) -> PyResult<Obj<'py>> {
        // SAFETY: the value is written before anyone can see the object.
        unsafe {
            let ptr = ty.as_ptr().cast::<ffi::PyTypeObject>();
            let alloc = (*ptr).tp_alloc.expect("types have tp_alloc");
            let obj = alloc(ptr, 0);
            if obj.is_null() {
                return Err(PyErr::fetch(ty.py()));
            }
            (&raw mut (*obj.cast::<Instance<T>>()).value).write(value);
            Ok(Bound::from_owned_ptr(ty.py(), obj))
        }
    }

    /// The value inside an object.
    ///
    /// # Safety
    /// `obj` must be an instance of a type for this layout.
    #[inline]
    pub unsafe fn value<'a>(obj: &'a Obj<'_>) -> &'a T {
        // SAFETY: guaranteed by the caller.
        unsafe { Self::value_of(obj.as_ptr()) }
    }

    /// The value inside an object that is given by its address.
    ///
    /// # Safety
    /// As for [`Instance::value`], and the object must live as long as the reference.
    #[inline]
    pub unsafe fn value_of<'a>(ptr: *mut ffi::PyObject) -> &'a T {
        // SAFETY: set by `create`, and there until the object is deallocated.
        unsafe { &(*ptr.cast::<Instance<T>>()).value }
    }

    /// The value inside an object that nobody else can see any more.
    pub fn value_mut(&mut self) -> &mut T {
        &mut self.value
    }

    /// For `tp_dealloc` of types without a garbage collector header.
    ///
    /// # Safety
    /// `slf` must be an instance without any references.
    pub unsafe fn dealloc(_py: Python<'_>, slf: *mut ffi::PyObject) {
        // SAFETY: nobody else can see the object any more.
        unsafe {
            (&raw mut (*slf.cast::<Instance<T>>()).value).drop_in_place();
            let free = (*ffi::Py_TYPE(slf)).tp_free.expect("types have tp_free");
            free(slf.cast());
        }
    }
}

/// An attribute that holds a reference to a Python object and can be replaced. It has the
/// layout of `PyObject *`.
#[repr(transparent)]
pub struct Field(UnsafeCell<Py<PyAny>>);

impl Field {
    pub fn new(value: Obj<'_>) -> Field {
        Field(UnsafeCell::new(value.unbind()))
    }

    pub fn none(py: Python<'_>) -> Field {
        Field(UnsafeCell::new(py.None()))
    }

    #[inline]
    pub fn get<'py>(&self, py: Python<'py>) -> Obj<'py> {
        // SAFETY: all accesses happen while the thread is attached to the
        // interpreter, and taking a new reference runs no other code.
        unsafe { (*self.0.get()).bind(py).clone() }
    }

    pub fn set(&self, value: Obj<'_>) {
        // SAFETY: as above. The old value is only released once the new one is
        // in place, because that can run any code.
        let old = unsafe { std::mem::replace(&mut *self.0.get(), value.unbind()) };
        drop(old);
    }
}

/// Values of [`Instance`]s that take part in garbage collection.
pub trait Collect {
    /// All references to other objects.
    fn fields(&self) -> SmallVec<[&Field; 8]>;
}

impl<T: Collect> Instance<T> {
    /// Fills in the slots for garbage collection and deallocation.
    pub fn collect(t: &mut ffi::PyTypeObject) {
        t.tp_flags |= ffi::Py_TPFLAGS_HAVE_GC;
        t.tp_traverse = Some(Self::traverse);
        t.tp_clear = Some(trampoline::inquiry::<Clear<T>>);
        t.tp_dealloc = Some(Self::dealloc_collected);
    }

    unsafe extern "C" fn traverse(
        slf: *mut ffi::PyObject,
        visit: ffi::visitproc,
        arg: *mut c_void,
    ) -> c_int {
        // SAFETY: called by the garbage collector on an instance.
        unsafe {
            let value = &(*slf.cast::<Instance<T>>()).value;
            value
                .fields()
                .iter()
                .map(|field| visit((*field.0.get()).as_ptr(), arg))
                .find(|&result| result != 0)
                .unwrap_or(0)
        }
    }

    unsafe extern "C" fn dealloc_collected(slf: *mut ffi::PyObject) {
        // SAFETY: called on an instance without any references.
        unsafe { trampoline::inquiry::<Dealloc<T>>(slf) };
    }
}

/// Breaks reference cycles. Attributes become `None`, as in Cython.
struct Clear<T>(PhantomData<T>);

impl<T: Collect> MethodDef<trampoline::inquiry::Func> for Clear<T> {
    const METH: trampoline::inquiry::Func = |py, slf| {
        // SAFETY: called by the garbage collector on an instance.
        let value = unsafe { &(*slf.cast::<Instance<T>>()).value };
        for field in value.fields() {
            field.set(py.None().into_bound(py));
        }
        Ok(0)
    };
}

struct Dealloc<T>(PhantomData<T>);

impl<T: Collect> MethodDef<trampoline::inquiry::Func> for Dealloc<T> {
    const METH: trampoline::inquiry::Func = |py, slf| {
        // SAFETY: called on an instance without any references.
        unsafe {
            ffi::PyObject_GC_UnTrack(slf.cast());
            Instance::<T>::dealloc(py, slf);
        }
        Ok(0)
    };
}

/// Whether `obj`'s type is exactly `ty`.
#[inline]
pub fn check_exact<T>(obj: &Obj<'_>, ty: &StaticType<T>) -> bool {
    // SAFETY: only compares addresses.
    unsafe { ffi::Py_TYPE(obj.as_ptr()) == ty.as_ptr() }
}

/// `Py_TYPE(obj)->tp_name`, which NumPy's messages print with `%s`.
pub fn type_name_of(obj: &Obj<'_>) -> String {
    py_type_name(&obj.get_type())
}

/// `tp_name` of a type: qualified for static types, bare for Python classes.
pub fn py_type_name(ty: &Bound<'_, PyType>) -> String {
    // SAFETY: a type object always has a valid name.
    unsafe {
        let name = (*ty.as_ptr().cast::<ffi::PyTypeObject>()).tp_name;
        std::ffi::CStr::from_ptr(name)
            .to_string_lossy()
            .into_owned()
    }
}
