//! The memory of scalars (`_core/include/numpy/arrayscalars.h`), and how it is given out and taken
//! back (`gentype_alloc`, `void_dealloc`, `unicode_arrtype_dealloc` in
//! `_core/src/multiarray/scalartypes.c.src`).
//!
//! The structures begin like those of the Python types that some scalars are derived from, and like
//! those in NumPy's header, which compiled packages read directly.

use std::cell::{Cell, OnceCell};
use std::ffi::{CString, c_char, c_int, c_void};
use std::ptr;

use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::PyType;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::dtype::{DType, DateTimeMeta, DateTimeUnit, TypeNum};
use rustynumpy_core::element::{Element, c64, c128, f16};

use super::types;
use crate::runtime::call::ffi_call_unraisable;
use crate::runtime::{Object, OrRaise, Slot, StaticType};

// ---------------------------------------------------------------------------------------------
// numbers

/// A number or a `numpy.bool`. For `f64` and `c128` this is a `PyFloatObject` or a
/// `PyComplexObject`.
#[repr(C)]
pub struct Number<T> {
    head: ffi::PyObject,
    value: T,
}

/// A builtin type of numbers: several can have the same Rust type.
pub trait Kind: Copy + 'static {
    type Value: Element;
    const NUM: TypeNum;
    const CLASS: &'static StaticType;
}

macro_rules! kinds {
    ($($name:ident($value:ty) = $class:ident;)*) => {$(
        #[doc = concat!("The type behind [`types::", stringify!($class), "`].")]
        #[derive(Clone, Copy)]
        pub struct $name;
        impl Kind for $name {
            type Value = $value;
            const NUM: TypeNum = TypeNum::$name;
            const CLASS: &'static StaticType = &types::$class;
        }
    )*};
}

kinds! {
    Bool(bool) = BOOL;
    Byte(i8) = INT8;
    UByte(u8) = UINT8;
    Short(i16) = INT16;
    UShort(u16) = UINT16;
    Int(i32) = INT32;
    UInt(u32) = UINT32;
    Long(i64) = INT64;
    ULong(u64) = UINT64;
    LongLong(i64) = LONGLONG;
    ULongLong(u64) = ULONGLONG;
    Half(f16) = FLOAT16;
    Float(f32) = FLOAT32;
    Double(f64) = FLOAT64;
    LongDouble(f64) = LONGDOUBLE;
    CFloat(c64) = COMPLEX64;
    CDouble(c128) = COMPLEX128;
    CLongDouble(c128) = CLONGDOUBLE;
}

/// Run code for the [`Kind`] that belongs to a type number, or `$other` for types that are neither
/// numbers nor `bool`.
macro_rules! for_kind {
    ($num:expr, $kind:ident => $body:expr, _ => $other:expr $(,)?) => {
        $crate::scalars::layout::for_kind!(@match $num, $kind, $body, $other;
            Bool Byte UByte Short UShort Int UInt Long ULong LongLong ULongLong
            Half Float Double LongDouble CFloat CDouble CLongDouble)
    };
    (@match $num:expr, $kind:ident, $body:expr, $other:expr; $($name:ident)*) => {
        match $num {
            $(::rustynumpy_core::dtype::TypeNum::$name => {
                type $kind = $crate::scalars::layout::$name;
                $body
            })*
            _ => $other,
        }
    };
}
pub(crate) use for_kind;

/// A new scalar of a type of numbers, or one of the two instances of `numpy.bool`.
#[inline]
pub fn make<K: Kind>(py: Python<'_>, value: K::Value) -> PyResult<Object<'_>> {
    if K::NUM == TypeNum::Bool {
        // SAFETY: `Value` is `bool` here.
        return boolean(py, unsafe { bool::read((&raw const value).cast()) });
    }
    let mut class = K::CLASS.as_ptr();
    if class.is_null() {
        class = K::CLASS.get(py)?.as_type_ptr();
    }
    // SAFETY: the class is ready.
    unsafe {
        let new = new_raw::<K>(class, value);
        if new.is_null() { Err(no_memory(py)) } else { Ok(Bound::from_owned_ptr(py, new)) }
    }
}

/// A new reference to a new scalar, or null without an exception if there is no memory.
///
/// # Safety
/// The thread must be attached to the interpreter. `class` must be the type of `K`, which must not be
/// `numpy.bool`.
#[inline(always)]
pub(super) unsafe fn new_raw<K: Kind>(
    class: *mut ffi::PyTypeObject,
    value: K::Value,
) -> *mut ffi::PyObject {
    // SAFETY: the memory has the size that instances of the class have, and is filled in before
    // anybody sees it.
    unsafe {
        let new = ffi::PyObject_Malloc(size_of::<Number<K::Value>>()).cast::<Number<K::Value>>();
        if !new.is_null() {
            ffi::PyObject_Init(new.cast(), class);
            (&raw mut (*new).value).write(value);
        }
        new.cast()
    }
}

/// A new instance of a subclass of a type of numbers.
pub fn make_as<'py, K: Kind>(class: &Bound<'py, PyType>, value: K::Value) -> PyResult<Object<'py>> {
    if K::CLASS.as_ptr() == class.as_type_ptr() {
        return make::<K>(class.py(), value);
    }
    let made = allocate(class, 0)?;
    // SAFETY: instances of subclasses begin like those of the class.
    unsafe {
        K::Value::write((&raw mut (*made.as_ptr().cast::<Number<K::Value>>()).value).cast(), value)
    };
    Ok(made)
}

/// The value of a scalar.
///
/// # Safety
/// The object must be an instance of `K::CLASS`.
#[inline(always)]
pub unsafe fn value<K: Kind>(object: *mut ffi::PyObject) -> K::Value {
    // SAFETY: the caller promises the type.
    unsafe { K::Value::read((&raw const (*object.cast::<Number<K::Value>>()).value).cast()) }
}

/// The address of the value of a scalar.
///
/// # Safety
/// As for [`value`].
pub unsafe fn address<K: Kind>(object: *mut ffi::PyObject) -> *const u8 {
    // SAFETY: the caller promises the type.
    unsafe { (&raw const (*object.cast::<Number<K::Value>>()).value).cast() }
}

/// The value if the object is an instance of `K::CLASS`.
#[inline]
pub fn value_of<K: Kind>(object: &Object<'_>) -> Option<K::Value> {
    // SAFETY: the type was checked.
    K::CLASS.is_instance(object).then(|| unsafe { value::<K>(object.as_ptr()) })
}

/// An element of an array whose bytes are in the opposite order.
///
/// # Safety
/// `at` must be the address of an element of the type.
pub unsafe fn read_swapped<K: Kind>(at: *const u8) -> K::Value {
    let mut bytes = [0u8; 16];
    let size = size_of::<K::Value>();
    let part = if K::NUM.is_complex() { size / 2 } else { size };
    // SAFETY: at most 16 bytes, which the caller promises.
    unsafe { bytes.as_mut_ptr().copy_from_nonoverlapping(at, size) };
    bytes[..size].chunks_exact_mut(part).for_each(<[u8]>::reverse);
    // SAFETY: enough bytes for the type.
    unsafe { K::Value::read(bytes.as_ptr()) }
}

/// The address of `[numpy.False_, numpy.True_]`, which C code finds in NumPy's API.
pub fn booleans(py: Python<'_>) -> PyResult<*mut Number<bool>> {
    /// The address as a number, as pointers cannot be shared between threads.
    static BOTH: PyOnceLock<usize> = PyOnceLock::new();
    let address = BOTH.get_or_try_init(py, || {
        let class = types::BOOL.get(py)?.as_type_ptr();
        let new = |value| Number { head: ffi::PyObject_HEAD_INIT, value };
        let both = Box::into_raw(Box::new([new(false), new(true)])).cast::<Number<bool>>();
        for i in 0..2 {
            // SAFETY: new memory. The reference that the objects have from the start is never given
            // up, so that they live as long as the process; the type does, too.
            unsafe { (&raw mut (*both.add(i)).head.ob_type).write(class) };
        }
        Ok::<_, PyErr>(both as usize)
    })?;
    Ok(*address as *mut Number<bool>)
}

/// `numpy.True_` or `numpy.False_`
#[inline]
pub fn boolean(py: Python<'_>, value: bool) -> PyResult<Object<'_>> {
    // SAFETY: one of the two objects, which live forever.
    unsafe { Ok(Bound::from_borrowed_ptr(py, booleans(py)?.add(value as usize).cast())) }
}

// ---------------------------------------------------------------------------------------------
// dates and times

/// A `numpy.datetime64` or `numpy.timedelta64`.
#[repr(C)]
pub struct DateTime {
    head: ffi::PyObject,
    value: i64,
    /// `PyArray_DatetimeMetaData`
    unit: c_int,
    num: c_int,
}

/// A new `numpy.datetime64` or `numpy.timedelta64`.
pub fn make_datetime<'py>(
    py: Python<'py>,
    class: &StaticType,
    value: i64,
    meta: DateTimeMeta,
) -> PyResult<Object<'py>> {
    let made = allocate(&class.get(py)?, 0)?;
    let new = made.as_ptr().cast::<DateTime>();
    // SAFETY: a new instance of the type.
    unsafe {
        (*new).value = value;
        (*new).unit = meta.base as c_int;
        (*new).num = meta.num;
    }
    Ok(made)
}

/// The address of the value of an instance of one of the two types, or null.
pub fn datetime_address(object: &Object<'_>) -> *const u8 {
    if !types::DATETIME64.is_instance(object) && !types::TIMEDELTA64.is_instance(object) {
        return ptr::null();
    }
    // SAFETY: instances of both types begin with the structure.
    unsafe { (&raw const (*object.as_ptr().cast::<DateTime>()).value).cast() }
}

/// The value and the units of an instance of one of the two types.
pub fn datetime_of(object: &Object<'_>) -> Option<(TypeNum, i64, DateTimeMeta)> {
    use DateTimeUnit::*;
    const UNITS: [DateTimeUnit; 15] = [Y, M, W, W, D, H, Min, S, Ms, Us, Ns, Ps, Fs, As, Generic];
    let num = if types::DATETIME64.is_instance(object) {
        TypeNum::DateTime
    } else if types::TIMEDELTA64.is_instance(object) {
        TypeNum::TimeDelta
    } else {
        return None;
    };
    // SAFETY: instances of both types and their subclasses begin with the structure.
    let scalar = unsafe { &*object.as_ptr().cast::<DateTime>() };
    let base = UNITS.get(scalar.unit as usize).copied().unwrap_or(Generic);
    // A subclass can make instances whose fields are all zero.
    Some((num, scalar.value, DateTimeMeta::new(base, scalar.num.max(1))))
}

// ---------------------------------------------------------------------------------------------
// text

/// A `numpy.str_`: a Python string that keeps its text for the buffer protocol once somebody has
/// asked for it.
#[repr(C)]
pub struct Text {
    head: ffi::PyUnicodeObject,
    /// The code points, allocated with `PyMem_Malloc`, or null.
    points: Cell<*mut u32>,
    /// The format of the buffer, allocated in the same way, or null.
    format: Cell<*mut c_char>,
}

/// A copy of `items` in Python's memory.
fn keep<T: Copy>(py: Python<'_>, items: &[T]) -> PyResult<*mut T> {
    // SAFETY: new memory of the size of the items.
    unsafe {
        let new = ffi::PyMem_Malloc(size_of_val(items).max(1)).cast::<T>();
        if new.is_null() {
            return Err(no_memory(py));
        }
        new.copy_from_nonoverlapping(items.as_ptr(), items.len());
        Ok(new)
    }
}

impl Text {
    /// The structure behind a `numpy.str_`.
    ///
    /// # Safety
    /// The object must be an instance of the type.
    pub unsafe fn of<'a>(object: &'a Object<'_>) -> &'a Text {
        // SAFETY: the caller promises the type.
        unsafe { &*object.as_ptr().cast() }
    }

    /// The address of the code points, and of the format of a buffer of them.
    pub fn exported(&self, object: &Object<'_>) -> PyResult<(*mut u32, *mut c_char, usize)> {
        let py = object.py();
        let length = object.len()?;
        if self.points.get().is_null() {
            // SAFETY: a string, and memory for its characters and a zero.
            unsafe {
                let points = ffi::PyUnicode_AsUCS4Copy(object.as_ptr());
                if points.is_null() {
                    return Err(PyErr::fetch(py));
                }
                self.points.set(points);
            }
        }
        if self.format.get().is_null() {
            let format = CString::new(format!("{length}w"))?;
            let format = format.as_bytes_with_nul().iter().map(|&b| b as c_char);
            self.format.set(keep(py, &format.collect::<Vec<_>>())?);
        }
        Ok((self.points.get(), self.format.get(), length))
    }
}

// ---------------------------------------------------------------------------------------------
// void

/// A `numpy.void`: some bytes of its own, or an element with fields in an array.
#[repr(C)]
pub struct Void {
    /// The size is that of the element in bytes.
    head: ffi::PyVarObject,
    data: *mut u8,
    /// The `numpy.dtype`, as an owned reference.
    dtype: *mut ffi::PyObject,
    /// `NPY_ARRAY_*`
    flags: c_int,
    /// The array that the element is part of, or null.
    base: *mut ffi::PyObject,
    /// Room for NumPy's private data: null, or the scalar itself after [`Void::toggle_overwritten`].
    private: Cell<*mut c_void>,
    /// The element as an array without dimensions. This is what keeps `data` alive.
    element: NdArray,
    /// The format of the buffer, once somebody has asked for it.
    format: OnceCell<CString>,
}

/// A new instance of `class`, which must be derived from `numpy.void`. The array without dimensions
/// becomes its memory; `base` is the array object it is an element of, which `scalar.base` shows.
pub fn make_void<'py>(
    class: &Bound<'py, PyType>,
    element: NdArray,
    dtype: Object<'py>,
    base: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    // An element shows the flags of the whole array, except that its memory is not its own.
    let flags = match base {
        Some(array) => {
            let mut flags = crate::array::this(array).borrow().flags();
            flags.remove(ArrayFlags::OWNDATA);
            flags
        }
        // Nobody else has this memory.
        None => element.flags() | ArrayFlags::OWNDATA,
    };
    void_with_flags(class, element, dtype, base, flags)
}

/// `class(itemsize)` for a class derived from `numpy.void`: an element without fields. Its flags do
/// not say that it is contiguous, as in NumPy.
pub fn void_of_zeros<'py>(class: &Bound<'py, PyType>, itemsize: usize) -> PyResult<Object<'py>> {
    let dtype = DType::void(itemsize);
    let element = NdArray::zeros((), &dtype).or_raise()?;
    let flags = ArrayFlags::ALIGNED | ArrayFlags::WRITEABLE | ArrayFlags::OWNDATA;
    void_with_flags(class, element, crate::dtype::object(class.py(), &dtype)?, None, flags)
}

fn void_with_flags<'py>(
    class: &Bound<'py, PyType>,
    element: NdArray,
    dtype: Object<'py>,
    base: Option<&Object<'py>>,
    flags: ArrayFlags,
) -> PyResult<Object<'py>> {
    debug_assert_eq!(element.ndim(), 0);
    let made = allocate(class, 0)?;
    let new = made.as_ptr().cast::<Void>();
    // SAFETY: a new instance: nothing of it has been filled in but the head.
    unsafe {
        (&raw mut (*new).head.ob_size).write(element.itemsize() as isize);
        (&raw mut (*new).data).write(element.data_ptr());
        (&raw mut (*new).dtype).write(dtype.into_ptr());
        (&raw mut (*new).flags).write(flags.bits() as c_int);
        (&raw mut (*new).base).write(base.map_or(ptr::null_mut(), |base| base.clone().into_ptr()));
        (&raw mut (*new).private).write(Cell::new(ptr::null_mut()));
        (&raw mut (*new).format).write(OnceCell::new());
        (&raw mut (*new).element).write(element);
    }
    Ok(made)
}

impl Void {
    /// The structure behind a `numpy.void`; `None` for other objects.
    pub fn of<'a>(object: &'a Object<'_>) -> Option<&'a Void> {
        // SAFETY: instances are only made by [`void_with_flags`]. The type was checked.
        types::VOID.is_instance(object).then(|| unsafe { &*object.as_ptr().cast() })
    }
    /// The element as an array without dimensions.
    pub fn element(&self) -> &NdArray {
        &self.element
    }
    pub fn dtype<'py>(&self, py: Python<'py>) -> Object<'py> {
        // SAFETY: a reference that the scalar owns.
        unsafe { Bound::from_borrowed_ptr(py, self.dtype) }
    }
    pub fn base<'py>(&self, py: Python<'py>) -> Option<Object<'py>> {
        // SAFETY: null, or a reference that the scalar owns.
        unsafe { Bound::from_borrowed_ptr_or_opt(py, self.base) }
    }
    pub fn flags(&self) -> ArrayFlags {
        ArrayFlags::from_bits_truncate(self.flags as u32)
    }
    /// Mark a scalar as one whose class in C made it too small, so that something else is where
    /// NumPy keeps the format of the buffer, or remove the mark. Only a test does this. Returns
    /// false if the format was asked for before.
    pub fn toggle_overwritten(&self) -> bool {
        if self.format.get().is_some() {
            return false;
        }
        self.private.set(match self.is_overwritten() {
            true => ptr::null_mut(),
            false => ptr::from_ref(self).cast_mut().cast(),
        });
        true
    }
    pub fn is_overwritten(&self) -> bool {
        !self.private.get().is_null()
    }
    /// The format of the buffer, which `make` provides at first.
    pub fn format(&self, make: impl FnOnce() -> PyResult<CString>) -> PyResult<*const c_char> {
        if let Some(known) = self.format.get() {
            return Ok(known.as_ptr());
        }
        let made = make()?;
        Ok(self.format.get_or_init(|| made).as_ptr())
    }
}

// ---------------------------------------------------------------------------------------------
// allocation

/// A new instance full of zeros, with room for `items` items for types with an item size.
pub fn allocate<'py>(class: &Bound<'py, PyType>, items: usize) -> PyResult<Object<'py>> {
    let raw = class.as_type_ptr();
    // SAFETY: a type, whose own function allocates.
    unsafe {
        let new = match (*raw).tp_alloc {
            Some(alloc) => alloc(raw, items as isize),
            None => ffi::PyType_GenericAlloc(raw, items as isize),
        };
        Bound::from_owned_ptr_or_err(class.py(), new)
    }
}

#[cold]
fn no_memory(py: Python<'_>) -> PyErr {
    // SAFETY: sets an exception.
    unsafe { ffi::PyErr_NoMemory() };
    PyErr::fetch(py)
}

/// `tp_alloc`: scalars take no part in garbage collection.
unsafe extern "C" fn alloc(class: *mut ffi::PyTypeObject, items: isize) -> *mut ffi::PyObject {
    // SAFETY: Python passes a type and a length that is not negative.
    unsafe {
        let (basic, item) = ((*class).tp_basicsize as usize, (*class).tp_itemsize as usize);
        let size = (items as usize)
            .checked_add(1)
            .and_then(|n| n.checked_mul(item))
            .and_then(|n| n.checked_add(basic));
        let new = match size {
            Some(size) if size <= isize::MAX as usize => ffi::PyObject_Malloc(size),
            _ => ptr::null_mut(),
        };
        let (Some(size), false) = (size, new.is_null()) else {
            return ffi::PyErr_NoMemory();
        };
        new.cast::<u8>().write_bytes(0, size);
        match item {
            0 => ffi::PyObject_Init(new.cast(), class),
            _ => ffi::PyObject_InitVar(new.cast(), class, items).cast(),
        }
    }
}

/// Free the memory of an instance. Python takes care of the reference to types made by Python code.
///
/// # Safety
/// Nobody may use the object afterwards.
unsafe fn free(object: *mut ffi::PyObject) {
    // SAFETY: the caller has the last reference to a valid object.
    unsafe {
        let class = ffi::Py_TYPE(object);
        if let Some(free) = (*class).tp_free {
            free(object.cast());
        }
    }
}

/// `tp_dealloc` of numbers, dates and `bytes`.
unsafe extern "C" fn dealloc(object: *mut ffi::PyObject) {
    // SAFETY: Python calls this for the last reference.
    unsafe { free(object) }
}

unsafe extern "C" fn dealloc_text(object: *mut ffi::PyObject) {
    // SAFETY: Python calls this for the last reference; the object is a `numpy.str_`.
    unsafe {
        let text = &*object.cast::<Text>();
        ffi::PyMem_Free(text.points.get().cast());
        ffi::PyMem_Free(text.format.get().cast());
        if let Some(dealloc) = ffi::PyUnicode_Type.tp_dealloc {
            dealloc(object);
        }
    }
}

unsafe extern "C" fn dealloc_void(object: *mut ffi::PyObject) {
    // SAFETY: Python calls this for the last reference; the object is a `numpy.void`. If it has no
    // dtype, it was never filled in.
    unsafe {
        ffi_call_unraisable(|_| {
            let void = object.cast::<Void>();
            let dtype = (*void).dtype;
            if !dtype.is_null() {
                ptr::drop_in_place(&raw mut (*void).element);
                ptr::drop_in_place(&raw mut (*void).format);
                ffi::Py_XDECREF((*void).base);
                ffi::Py_DECREF(dtype);
            }
            free(object);
            Ok(())
        })
    }
}

unsafe extern "C" fn dealloc_object(object: *mut ffi::PyObject) {
    // SAFETY: Python calls this for the last reference; the object is a `numpy.object_`.
    unsafe {
        super::object::clear(object);
        free(object);
    }
}

const fn memory(dealloc: unsafe extern "C" fn(*mut ffi::PyObject)) -> [Slot; 2] {
    // SAFETY: the signatures are those of the slots.
    unsafe {
        [
            Slot::raw(ffi::Py_tp_alloc, alloc as *mut c_void),
            Slot::raw(ffi::Py_tp_dealloc, dealloc as *mut c_void),
        ]
    }
}

/// Slots of types whose instances own nothing.
pub static PLAIN_MEMORY: [Slot; 2] = memory(dealloc);
/// Slots of `numpy.str_`.
pub static TEXT_MEMORY: [Slot; 2] = memory(dealloc_text);
/// Slots of `numpy.object_`.
pub static OBJECT_MEMORY: [Slot; 2] = memory(dealloc_object);
/// Slots of `numpy.void`.
pub static VOID_MEMORY: [Slot; 2] = memory(dealloc_void);
