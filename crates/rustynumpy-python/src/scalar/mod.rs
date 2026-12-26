//! Array scalars: `numpy.generic` and its subclasses.
//!
//! The struct layouts are NumPy's. `float64` and `complex128` also inherit from
//! Python's `float` and `complex`, whose instances look the same in memory, and
//! `str_`/`bytes_` extend `str`/`bytes`.

pub mod api;
pub mod hash;
pub mod math;
pub mod methods;
pub mod new;
pub mod text;
pub mod types;

use crate::descr::user::{Hooks, from_scalar_type};
use crate::prelude::*;
use crate::support::StaticType;
use pyo3::exceptions::PyTypeError;
use rustynumpy_core::dtype::DatetimeMeta;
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

/// The array scalar type of a builtin type other than `StringDType`.
#[inline]
pub fn builtin_type(num: TypeNum) -> &'static StaticType {
    &TYPES[num.index().expect("a builtin type")]
}

/// The scalar type of a type number; `StringDType` elements are plain `str`. Null for
/// user-defined types without one.
#[inline]
pub fn type_for(num: TypeNum) -> *mut ffi::PyTypeObject {
    match num {
        TypeNum::VString => &raw mut ffi::PyUnicode_Type,
        TypeNum::User(class) => Hooks::of(class).scalar_type_ptr(),
        num => builtin_type(num).as_ptr(),
    }
}

/// The builtin type whose scalar type is exactly `ty` (`get_typeobj_idx`).
#[inline]
pub fn builtin_typenum(ty: *mut ffi::PyTypeObject) -> Option<TypeNum> {
    let position = TYPES.iter().position(|t| t.as_ptr() == ty)?;
    Some(TypeNum::ALL[position])
}

/// The type number whose scalar type is exactly `ty`, including user-defined types.
pub fn exact_typenum(ty: *mut ffi::PyTypeObject) -> Option<TypeNum> {
    builtin_typenum(ty).or_else(|| from_scalar_type(ty))
}

/// [`typenum_of`] for the methods of scalars. A class that derives from an abstract scalar type and
/// another class has them as well, but no dtype.
pub fn typenum_for_method(slf: &Obj<'_>) -> PyResult<TypeNum> {
    typenum_of(slf).ok_or_else(|| {
        let class = slf.get_type();
        PyTypeError::new_err(format!("there is no dtype for scalars of {class:?}"))
    })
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
        let builtin = TYPES
            .iter()
            .position(|t| ffi::PyType_IsSubtype(ty, t.as_ptr()) != 0);
        match builtin {
            Some(i) => Some(TypeNum::ALL[i]),
            // User-defined scalar types can extend each other: the closest one counts.
            None => (0..ffi::PyTuple_Size((*ty).tp_mro))
                .map(|i| ffi::PyTuple_GetItem((*ty).tp_mro, i).cast())
                .find_map(from_scalar_type),
        }
    }
}

/// Whether an object is an array scalar (`PyArray_IsScalar(obj, Generic)`).
#[inline]
pub fn is_scalar(obj: &Obj<'_>) -> bool {
    GENERIC.is_type_of(obj)
}

/// Address of the value inside a scalar object (`scalar_value`). For `bytes_`
/// it is the character buffer, for `void` the data it views. Not for `str_`.
/// Never null.
///
/// # Safety
/// `num` must be the scalar's type number.
pub unsafe fn value_ptr(obj: *mut ffi::PyObject, num: TypeNum) -> *mut u8 {
    // SAFETY: the type number determines the layout.
    unsafe {
        match num {
            TypeNum::String => ffi::PyBytes_AsString(obj).cast::<u8>(),
            TypeNum::Void => {
                // Without elements there may be no memory.
                let data = std::ptr::NonNull::new((*obj.cast::<VoidScalarObject>()).obval);
                data.unwrap_or(std::ptr::NonNull::dangling()).as_ptr()
            }
            TypeNum::User(class) => {
                let header = obj.cast::<u8>().add(size_of::<ffi::PyObject>());
                header.add(header.align_offset(class.default_dtype().alignment()))
            }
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
pub fn new_scalar<T: rustynumpy_core::Element>(py: Python<'_>, value: T) -> Obj<'_> {
    if T::TYPE == TypeNum::Bool {
        // SAFETY: a bool is one byte.
        let truth = unsafe { *(&raw const value).cast::<u8>() != 0 };
        return types::bool_singleton(py, truth);
    }
    // SAFETY: allocates an instance and fills in its only field.
    unsafe {
        let ty = builtin_type(T::TYPE).as_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        assert!(!ptr.is_null(), "out of memory allocating a scalar");
        (&raw mut (*ptr.cast::<ScalarObject<T>>()).obval).write(value);
        Bound::from_owned_ptr(py, ptr)
    }
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    types::init(py)
}
