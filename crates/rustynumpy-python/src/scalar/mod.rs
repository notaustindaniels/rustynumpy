//! Array scalars: `numpy.generic` and its subclasses.
//!
//! The struct layouts are NumPy's. `float64` and `complex128` also inherit from
//! Python's `float` and `complex`, whose instances look the same in memory, and
//! `str_`/`bytes_` extend `str`/`bytes`.

pub mod api;
pub mod math;
pub mod methods;
pub mod new;
pub mod types;

use crate::prelude::*;
use crate::support::StaticType;
use rustynumpy::dtype::DatetimeMeta;
use std::ffi::{c_char, c_int, c_void};

/// Numeric scalars.
#[repr(C)]
pub struct ScalarObject<T> {
    pub ob_base: ffi::PyObject,
    pub obval: T,
}

/// `datetime64` and `timedelta64`.
#[repr(C)]
pub struct DatetimeScalarObject {
    pub ob_base: ffi::PyObject,
    pub obval: i64,
    pub obmeta: DatetimeMeta,
}

/// `str_`.
#[repr(C)]
pub struct UnicodeScalarObject {
    pub base: ffi::PyUnicodeObject,
    /// UCS4 copy made for the buffer protocol, from `PyMem`, or null.
    pub obval: *mut u32,
    pub buffer_fmt: *mut c_char,
}

/// `void`. `ob_size` is the item size.
#[repr(C)]
pub struct VoidScalarObject {
    pub ob_base: ffi::PyVarObject,
    pub obval: *mut u8,
    pub descr: *mut ffi::PyObject,
    pub flags: c_int,
    /// The array this scalar is a view into, or null if it owns `obval`.
    pub base: *mut ffi::PyObject,
    pub buffer_info: *mut c_void,
}

/// `object_`, which only exists as a type: creating one returns the object.
#[repr(C)]
pub struct ObjectScalarObject {
    pub ob_base: ffi::PyObject,
    pub obval: *mut ffi::PyObject,
}

pub static GENERIC: StaticType = StaticType::new();
pub static NUMBER: StaticType = StaticType::new();
pub static INTEGER: StaticType = StaticType::new();
pub static SIGNED_INTEGER: StaticType = StaticType::new();
pub static UNSIGNED_INTEGER: StaticType = StaticType::new();
pub static INEXACT: StaticType = StaticType::new();
pub static FLOATING: StaticType = StaticType::new();
pub static COMPLEX_FLOATING: StaticType = StaticType::new();
pub static FLEXIBLE: StaticType = StaticType::new();
pub static CHARACTER: StaticType = StaticType::new();

/// The concrete scalar types, indexed by type number.
pub static TYPES: [StaticType; TypeNum::NTYPES_LEGACY] =
    [const { StaticType::new() }; TypeNum::NTYPES_LEGACY];

/// The scalar type of a type number; `StringDType` elements are plain `str`.
#[inline]
pub fn type_for(num: TypeNum) -> *mut ffi::PyTypeObject {
    match num {
        TypeNum::VString => &raw mut ffi::PyUnicode_Type,
        num => TYPES[num as usize].as_ptr(),
    }
}

/// The type number whose scalar type is exactly `ty`.
pub fn exact_typenum(ty: *mut ffi::PyTypeObject) -> Option<TypeNum> {
    TYPES.iter().position(|t| t.as_ptr() == ty).map(|i| TypeNum::ALL[i])
}

/// The type number of an array scalar, looking through user-defined subclasses
/// (`_typenum_fromtypeobj`).
pub fn typenum_of(obj: &Obj<'_>) -> Option<TypeNum> {
    // SAFETY: all pointers are valid types.
    unsafe {
        let ty = ffi::Py_TYPE(obj.as_ptr());
        if let Some(num) = exact_typenum(ty) {
            return Some(num);
        }
        if ffi::PyType_IsSubtype(ty, GENERIC.as_ptr()) == 0 {
            return None;
        }
        TYPES
            .iter()
            .position(|t| ffi::PyType_IsSubtype(ty, t.as_ptr()) != 0)
            .map(|i| TypeNum::ALL[i])
    }
}

/// Whether an object is an array scalar (`PyArray_IsScalar(obj, Generic)`).
#[inline]
pub fn is_scalar(obj: &Obj<'_>) -> bool {
    // SAFETY: valid pointers.
    unsafe { ffi::PyObject_TypeCheck(obj.as_ptr(), GENERIC.as_ptr()) != 0 }
}

/// Address of the value inside a scalar object (`scalar_value`). For `bytes_`
/// it is the character buffer, for `void` the data it views. Not for `str_`.
///
/// # Safety
/// `num` must be the scalar's type number.
pub unsafe fn value_ptr(obj: *mut ffi::PyObject, num: TypeNum) -> *mut u8 {
    // SAFETY: the type number determines the layout.
    unsafe {
        match num {
            TypeNum::String => ffi::PyBytes_AsString(obj).cast::<u8>(),
            TypeNum::Void => (*obj.cast::<VoidScalarObject>()).obval,
            // All other values directly follow the header; 16 bytes is enough
            // alignment for each of them.
            _ => (&raw mut (*obj.cast::<ScalarObject<i64>>()).obval).cast(),
        }
    }
}

/// Reads the value of a numeric scalar.
///
/// # Safety
/// `T` must be the representation of the scalar's type.
#[inline]
pub unsafe fn value<T: Copy>(obj: &Obj<'_>) -> T {
    // SAFETY: guaranteed by the caller.
    unsafe { (*obj.as_ptr().cast::<ScalarObject<T>>()).obval }
}

/// Creates a scalar of a numeric type.
pub fn new_scalar<T: rustynumpy::Element>(py: Python<'_>, value: T) -> Obj<'_> {
    if T::TYPE == TypeNum::Bool {
        // SAFETY: a bool is one byte.
        let truth = unsafe { *(&raw const value).cast::<u8>() != 0 };
        return types::bool_singleton(py, truth);
    }
    // SAFETY: allocates an instance and fills in its only field.
    unsafe {
        let ty = TYPES[T::TYPE as usize].as_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        assert!(!ptr.is_null(), "out of memory allocating a scalar");
        (&raw mut (*ptr.cast::<ScalarObject<T>>()).obval).write(value);
        Bound::from_owned_ptr(py, ptr)
    }
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    types::init(py)
}
