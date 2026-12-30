//! NumPy 2.5.3's two public C API capsules. Slot numbers are part of the ABI.
//!
//! All pointers in the exported tables have process lifetime. An extension can
//! cache the result of PyCapsule_GetPointer even after deleting the module.
//! Adapters accepting Python objects run inside a counted call, including
//! when a downstream extension calls us directly (see support/calls.rs).

use crate::prelude::*;
use crate::{array, descr, iter, scalar, ufunc};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::dtype::{DTypeClass, DatetimeMeta};
use std::ffi::{CStr, c_char, c_int, c_void};
use std::ptr::null_mut;

type Object = *mut ffi::PyObject;
type Ptr = *mut c_void;

mod boundary;
pub(crate) use boundary::{boundary, casting};

/// Register C functions in their positions in __multiarray_api.h or __ufunc_api.h.
macro_rules! slots {
    ($table:ident, $($slot:literal => $function:path),+ $(,)?) => {{
        $(
            debug_assert!($table[$slot].is_null(), "duplicate C API entry {}", $slot);
            $table[$slot] = $function as *const () as Ptr;
        )+
    }};
}

mod arrays;
mod datetime;
mod elements;
mod io;
mod iterator;
pub(crate) mod legacy;
mod loops;
mod metadata;
mod methods;
pub(crate) use methods::{
    Aux, Context as MethodContext, Loop as ExternalLoop, OwnedAux, StridedLoop, method_object,
    native_loop,
};
pub(crate) mod modern;
mod neighborhood;
mod operations;
mod reductions;
pub(crate) mod strings;
mod ufuncs;

pub fn add_to_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = m.py();
    let mut a = [null_mut::<c_void>(); 379];
    let mut u = [null_mut::<c_void>(); 49];
    types(py, &mut a)?;
    slots!(a,
        362 => modern::initialize,
        0 => version, 210 => endianness, 211 => feature_version,
        369 => item_data, 370 => item_data, 371 => item_data,
        372 => item_data, 373 => item_data, 374 => item_data,
        375 => time_meta, 376 => time_meta, 377 => time_value, 378 => time_value,
    );
    arrays::install(&mut a);
    datetime::install(&mut a);
    metadata::install(&mut a);
    neighborhood::install(py, &mut a)?;
    elements::install(py, &mut a)?;
    legacy::install(&mut a);
    operations::install(&mut a);
    reductions::install(&mut a);
    strings::install(&mut a);
    io::install(&mut a);
    iterator::install(&mut a);
    u[0] = ufunc::UFUNC_TYPE.as_ptr().cast();
    slots!(u, 48 => item_data);
    loops::install(&mut u);
    methods::install(py, &mut u)?;
    ufuncs::install(&mut u);
    m.setattr("_ARRAY_API", capsule(py, a)?)?;
    m.setattr("_UFUNC_API", capsule(py, u)?)
}

fn capsule<const N: usize>(py: Python<'_>, table: [Ptr; N]) -> PyResult<Obj<'_>> {
    let ptr = Box::leak(Box::new(table)).as_mut_ptr().cast();
    // SAFETY: import_array and import_umath expect unnamed capsules.
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyCapsule_New(ptr, std::ptr::null(), None)) }
}

fn types(py: Python<'_>, a: &mut [Ptr]) -> PyResult<()> {
    use crate::scalar as s;
    use TypeNum::*;
    a[2] = array::ARRAY_TYPE.as_ptr().cast();
    a[3] = descr::DESCR_TYPE.as_ptr().cast();
    a[5] = iter::flatiter::TYPE.as_ptr().cast();
    a[6] = iter::broadcast::TYPE.as_ptr().cast();
    a[8] = s::type_for(Bool).cast();
    a[9] = s::types::bool_singleton(py, false).as_ptr().cast();
    for (i, ty) in [
        &s::GENERIC,
        &s::NUMBER,
        &s::INTEGER,
        &s::SIGNED_INTEGER,
        &s::UNSIGNED_INTEGER,
        &s::INEXACT,
        &s::FLOATING,
        &s::COMPLEX_FLOATING,
        &s::FLEXIBLE,
        &s::CHARACTER,
    ]
    .iter()
    .enumerate()
    {
        a[10 + i] = ty.as_ptr().cast();
    }
    for (i, ty) in [
        Byte,
        Short,
        Int,
        Long,
        LongLong,
        UByte,
        UShort,
        UInt,
        ULong,
        ULongLong,
        Float,
        Double,
        LongDouble,
        CFloat,
        CDouble,
        CLongDouble,
        Object,
        String,
        Unicode,
        Void,
    ]
    .into_iter()
    .enumerate()
    {
        a[20 + i] = s::type_for(ty).cast();
    }
    // PyTimeIntegerArrType_Type is a reserved, unready type in NumPy.
    static TIME_INTEGER: crate::support::StaticType = crate::support::StaticType::new();
    a[214] = TIME_INTEGER.as_ptr().cast();
    a[215] = s::type_for(Datetime).cast();
    a[216] = s::type_for(Timedelta).cast();
    a[217] = s::type_for(Half).cast();
    a[218] = iter::nditer::TYPE.as_ptr().cast();
    a[292] = Box::into_raw(Box::new(Casting::SameKind as i32)).cast();
    a[306] = Box::into_raw(Box::new(array::memory::default_handler(py)?.as_ptr())).cast();

    // _public_dtype_api_table.h, including platform-dependent integer aliases.
    a[320] = descr::DTYPE_META.as_ptr().cast();
    for (i, ty) in [
        Bool,
        Byte,
        UByte,
        Short,
        UShort,
        Int,
        UInt,
        Long,
        ULong,
        LongLong,
        ULongLong,
        TypeNum::INT8,
        TypeNum::UINT8,
        TypeNum::INT16,
        TypeNum::UINT16,
        TypeNum::INT32,
        TypeNum::UINT32,
        TypeNum::INT64,
        TypeNum::UINT64,
        TypeNum::INTP,
        TypeNum::UINTP,
        Half,
        Float,
        Double,
        LongDouble,
        CFloat,
        CDouble,
        CLongDouble,
        String,
        Unicode,
        Datetime,
        Timedelta,
        Object,
        Void,
    ]
    .into_iter()
    .enumerate()
    {
        a[321 + i] = descr::class_storage(DTypeClass::Num(ty)).as_ptr().cast();
    }
    for i in 0..3 {
        a[355 + i] = descr::PYTHON_CLASSES[i].as_ptr().cast();
        a[366 + i] = descr::ABSTRACT_CLASSES[i].as_ptr().cast();
    }
    a[358] = a[340];
    a[359] = descr::class_storage(DTypeClass::Num(VString))
        .as_ptr()
        .cast();
    Ok(())
}

extern "C" fn version() -> u32 {
    0x0200_0000
}
extern "C" fn feature_version() -> u32 {
    0x16
}
extern "C" fn endianness() -> c_int {
    if cfg!(target_endian = "little") { 1 } else { 2 }
}

// The accessor slots introduced for the opaque ABI point just past PyObject_HEAD.
extern "C" fn item_data(obj: Object) -> Ptr {
    obj.wrapping_add(1).cast()
}

unsafe extern "C" fn time_meta(obj: Object) -> DatetimeMeta {
    // SAFETY: scalar with NumPy's datetime or timedelta layout.
    unsafe { (*obj.cast::<scalar::DatetimeScalarObject>()).obmeta }
}

unsafe extern "C" fn time_value(obj: Object) -> i64 {
    // SAFETY: as above.
    unsafe { (*obj.cast::<scalar::DatetimeScalarObject>()).obval }
}

// Private helpers for the C entry points below. Non-null pointers supplied
// by their callers must refer to live objects for the duration of the call.
pub(crate) fn optional(py: Python<'_>, ptr: Object) -> Option<Obj<'_>> {
    // SAFETY: the C client supplies either NULL or a live borrowed pointer.
    unsafe { Bound::from_borrowed_ptr_or_opt(py, ptr) }
}

pub(crate) fn object(py: Python<'_>, ptr: Object) -> PyResult<Obj<'_>> {
    // SAFETY: the C client owns a live reference.
    unsafe { Bound::from_borrowed_ptr_or_opt(py, ptr) }.ok_or_else(null_error)
}

fn owned(py: Python<'_>, ptr: Object) -> PyResult<Obj<'_>> {
    // SAFETY: caller transfers one strong reference.
    unsafe { Bound::from_owned_ptr_or_opt(py, ptr) }.ok_or_else(null_error)
}

fn null_error() -> PyErr {
    pyo3::exceptions::PySystemError::new_err("NULL object passed to NumPy C API")
}

fn array(py: Python<'_>, ptr: Object) -> PyResult<Arr<'_>> {
    Ok(object(py, ptr)?.cast_into::<PyArray>()?)
}

fn descr(py: Python<'_>, ptr: Object) -> PyResult<Descr<'_>> {
    let descr = object(py, ptr)?.cast_into::<PyDescr>()?;
    sync_size(&descr)?;
    Ok(descr)
}

fn take_descr(py: Python<'_>, ptr: Object) -> PyResult<Descr<'_>> {
    let descr = owned(py, ptr)?.cast_into::<PyDescr>()?;
    sync_size(&descr)?;
    Ok(descr)
}

/// PyDataType_SET_ELSIZE writes directly into a fresh, flexible descriptor.
/// Import that change before the first array adopts it. Never resize the
/// elements of an existing array, or a builtin singleton, under its users.
fn sync_size(descr: &Descr<'_>) -> PyResult<()> {
    let dt = descr.dtype();
    // SAFETY: a live descriptor. C callers must own any mutable instance.
    let size = unsafe { (*descr.as_descr_ptr()).elsize };
    if dt.itemsize() as isize == size {
        return Ok(());
    }
    if size < 0
        || !dt.num().is_flexible()
        || !matches!(dt.detail(), rustynumpy_core::dtype::Detail::Plain)
        || descr.is_used()
        || dt.ptr_eq(DType::builtin_ref(dt.num()))
        || (dt.num() == TypeNum::Unicode && size % 4 != 0)
    {
        return Err(PyValueError::new_err("invalid itemsize for dtype"));
    }
    descr.replace_dtype(dt.with_itemsize(size as usize));
    Ok(())
}

fn num(id: c_int) -> PyResult<TypeNum> {
    TypeNum::from_number(id).ok_or_else(|| PyTypeError::new_err("data type not understood"))
}

fn order(value: c_int) -> PyResult<Order> {
    Ok(match value {
        -1 => Order::Any,
        0 => Order::C,
        1 => Order::F,
        2 => Order::Keep,
        _ => return Err(PyValueError::new_err("invalid order")),
    })
}

/// C permits a NULL pointer for empty sequences. Rust slices do not.
unsafe fn slice<'a, T>(ptr: *const T, count: usize) -> &'a [T] {
    if count == 0 {
        return &[];
    }
    // SAFETY: caller guarantees count initialized entries.
    unsafe { std::slice::from_raw_parts(ptr, count) }
}

unsafe fn shape<'a>(ptr: *const isize, count: c_int) -> PyResult<&'a [isize]> {
    if !(0..=64).contains(&count) || (count != 0 && ptr.is_null()) {
        return Err(PyValueError::new_err(
            "number of dimensions must be within [0, 64]",
        ));
    }
    // SAFETY: an array of nd npy_intp values supplied by the caller.
    Ok(unsafe { slice(ptr, count as usize) })
}

fn text(ptr: *const c_char) -> PyResult<String> {
    if ptr.is_null() {
        return Err(null_error());
    }
    // SAFETY: all text arguments to the API are NUL-terminated.
    Ok(unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned())
}
