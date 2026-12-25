//! Statically allocated type objects.

use crate::prelude::*;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;

/// Storage for a type object that is filled in when the module is imported.
///
/// NumPy's array, scalar and dtype types have fixed C layouts and unusual base
/// class combinations, so they are built directly rather than with `#[pyclass]`.
/// `T` is the C struct of the type object itself; instances of a metaclass
/// append fields to `PyTypeObject`.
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

    pub fn bind<'py>(&self, py: Python<'py>) -> Bound<'py, PyType> {
        // SAFETY: called after `ready`, when this is a valid immortal type.
        unsafe { Bound::from_borrowed_ptr(py, self.as_ptr().cast()).cast_into_unchecked() }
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
        std::ffi::CStr::from_ptr(name).to_string_lossy().into_owned()
    }
}
