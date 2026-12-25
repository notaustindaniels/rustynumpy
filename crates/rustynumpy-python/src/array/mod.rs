//! `numpy.ndarray` objects.
//!
//! [`ArrayObject`] has the layout of NumPy's `PyArrayObject_fields`. Methods and
//! attributes live in the submodules, named after the C files they come from.

pub mod assign;
pub mod buffer;
pub mod coercion;
pub mod convert;
pub mod converter;
pub mod creation;
pub mod ctors;
pub mod dlpack;
pub mod element;
pub mod flags;
pub mod getset;
pub mod interface;
pub mod memory;
pub mod methods;
pub mod number;
pub mod object;
pub mod pickle;
pub mod shape;
pub mod wrap;

use crate::prelude::*;
use crate::support::{StaticType, leak_table};
use rustynumpy::alloc::Buffer;
use rustynumpy::refs;
use std::ffi::{c_int, c_void};
use std::ptr::null_mut;

/// An `ndarray` instance.
#[repr(C)]
pub struct ArrayObject {
    pub ob_base: ffi::PyObject,
    pub data: *mut u8,
    pub nd: c_int,
    /// `nd` lengths followed by `nd` strides in one `PyMem` block, or null for
    /// 0-d arrays.
    pub dimensions: *mut isize,
    pub strides: *mut isize,
    /// The object that keeps the memory alive if the array does not own it.
    pub base: *mut ffi::PyObject,
    pub descr: *mut ffi::PyObject,
    pub flags: c_int,
    pub weakreflist: *mut ffi::PyObject,
    pub buffer_info: *mut c_void,
    /// The memory policy the data was allocated with; null for the default.
    pub mem_handler: *mut ffi::PyObject,
}

pub static ARRAY_TYPE: StaticType = StaticType::new();

/// Rust's view of an `ndarray` or an instance of a subclass.
#[repr(transparent)]
pub struct PyArray(PyAny);

impl pyo3::types::DerefToPyAny for PyArray {}
// SAFETY: the type object is initialised before any array can exist.
unsafe impl PyTypeInfo for PyArray {
    #[inline]
    fn type_object_raw(_py: Python<'_>) -> *mut ffi::PyTypeObject {
        ARRAY_TYPE.as_ptr()
    }
}

/// Accessors for array objects (the `PyArray_*` macros).
///
/// The slices borrow from the array object. Python code can change an array's
/// shape, so copy them before calling back into the interpreter if they are
/// needed afterwards.
pub trait ArrayMethods<'py>: Sized {
    fn as_array_ptr(&self) -> *mut ArrayObject;
    fn ndim(&self) -> usize;
    /// Lengths of the axes.
    fn dims(&self) -> &[isize];
    /// Byte steps between elements along each axis.
    fn strides(&self) -> &[isize];
    fn data(&self) -> *mut u8;
    /// The `dtype` object.
    fn descr(&self) -> &Descr<'py>;
    /// The engine dtype.
    fn dtype(&self) -> &DType;
    fn flags(&self) -> ArrayFlags;
    /// Number of elements.
    fn size(&self) -> usize;
    fn itemsize(&self) -> usize;
    fn base(&self) -> Option<&Obj<'py>>;
    /// The array in the form engine functions take.
    fn raw(&self) -> RawArray;

    fn set_flag(&self, flag: ArrayFlags, on: bool);
    /// Recomputes the contiguity and alignment flags (`PyArray_UpdateFlags`).
    fn update_flags(&self);
    /// Fails if the array cannot be written to (`PyArray_FailUnlessWriteable`);
    /// `name` appears in the message, e.g. "assignment destination".
    fn require_writeable(&self, name: &str) -> PyResult<()>;
    /// Whether the type is exactly `ndarray`.
    fn is_base_class(&self) -> bool;
}

impl<'py> ArrayMethods<'py> for Arr<'py> {
    #[inline]
    fn as_array_ptr(&self) -> *mut ArrayObject {
        self.as_ptr().cast()
    }

    #[inline]
    fn ndim(&self) -> usize {
        // SAFETY: a valid array object.
        unsafe { (*self.as_array_ptr()).nd as usize }
    }

    #[inline]
    fn dims(&self) -> &[isize] {
        // SAFETY: `dimensions` holds `nd` values if `nd > 0`.
        unsafe {
            match self.ndim() {
                0 => &[],
                nd => std::slice::from_raw_parts((*self.as_array_ptr()).dimensions, nd),
            }
        }
    }

    #[inline]
    fn strides(&self) -> &[isize] {
        // SAFETY: as for `dims`.
        unsafe {
            match self.ndim() {
                0 => &[],
                nd => std::slice::from_raw_parts((*self.as_array_ptr()).strides, nd),
            }
        }
    }

    #[inline]
    fn data(&self) -> *mut u8 {
        // SAFETY: a valid array object.
        unsafe { (*self.as_array_ptr()).data }
    }

    #[inline]
    fn descr(&self) -> &Descr<'py> {
        // SAFETY: the array owns a reference to its dtype object. The result
        // borrows the field itself, which must not be reassigned meanwhile.
        unsafe { Bound::ref_from_ptr(self.py(), &(*self.as_array_ptr()).descr).cast_unchecked() }
    }

    #[inline]
    fn dtype(&self) -> &DType {
        self.descr().dtype()
    }

    #[inline]
    fn flags(&self) -> ArrayFlags {
        // SAFETY: a valid array object.
        ArrayFlags(unsafe { (*self.as_array_ptr()).flags } as _)
    }

    #[inline]
    fn size(&self) -> usize {
        self.dims().iter().product::<isize>() as usize
    }

    #[inline]
    fn itemsize(&self) -> usize {
        self.dtype().itemsize()
    }

    #[inline]
    fn base(&self) -> Option<&Obj<'py>> {
        // SAFETY: null or a reference the array owns.
        unsafe {
            let base = &(*self.as_array_ptr()).base;
            if base.is_null() { None } else { Some(Bound::ref_from_ptr(self.py(), base)) }
        }
    }

    #[inline]
    fn raw(&self) -> RawArray {
        RawArray {
            data: self.data(),
            shape: Dims::from_slice(self.dims()),
            strides: Dims::from_slice(self.strides()),
            dtype: self.dtype().clone(),
            flags: self.flags(),
        }
    }

    #[inline]
    fn set_flag(&self, flag: ArrayFlags, on: bool) {
        let mut flags = self.flags();
        flags.set(flag, on);
        // SAFETY: a valid array object.
        unsafe { (*self.as_array_ptr()).flags = flags.0 as c_int };
    }

    fn update_flags(&self) {
        let mut raw = self.raw();
        raw.update_flags();
        // SAFETY: a valid array object.
        unsafe { (*self.as_array_ptr()).flags = raw.flags.0 as c_int };
    }

    fn require_writeable(&self, name: &str) -> PyResult<()> {
        object::require_writeable(self, name)
    }

    #[inline]
    fn is_base_class(&self) -> bool {
        crate::support::check_exact(self.as_any(), &ARRAY_TYPE)
    }
}

/// How to create an array object around memory. See [`new_array`].
pub struct NewArray<'a, 'py> {
    /// The class to instantiate; `None` is `ndarray`.
    pub subtype: Option<&'a Bound<'py, PyType>>,
    /// Flags to start with. Contiguity and alignment are always computed.
    pub flags: ArrayFlags,
    /// Keeps the memory alive (`arr.base`). Must be `None` for owned memory.
    pub base: Option<Obj<'py>>,
    /// What `__array_finalize__` receives.
    pub finalize: Option<&'a Obj<'py>>,
}

impl Default for NewArray<'_, '_> {
    fn default() -> Self {
        NewArray { subtype: None, flags: ArrayFlags::WRITEABLE, base: None, finalize: None }
    }
}

/// Creates an array object from its parts: the second half of
/// `PyArray_NewFromDescr_int`.
///
/// The dtype is used exactly as given. Subarray dtypes and strings of length 0
/// are the business of [`ctors::new_from_descr`].
///
/// # Safety
/// `data` must be valid for the shape, strides and dtype. If `flags` contains
/// `OWNDATA` it must be a block from the C allocator that nobody else owns;
/// otherwise `base` must keep it alive.
pub unsafe fn new_array<'py>(
    descr: &Descr<'py>,
    shape: &[isize],
    strides: &[isize],
    data: *mut u8,
    how: NewArray<'_, 'py>,
) -> PyResult<Arr<'py>> {
    let py = descr.py();
    let nd = shape.len();
    let subtype = how.subtype.map_or(ARRAY_TYPE.as_ptr(), |t| t.as_type_ptr());
    // SAFETY: the fields are set before anything can fail or run Python code,
    // so that dropping the object is always valid.
    let array: Arr<'py> = unsafe {
        let alloc = (*subtype).tp_alloc.expect("types have tp_alloc");
        let ptr = alloc(subtype, 0);
        if ptr.is_null() {
            return Err(PyErr::fetch(py));
        }
        let obj = ptr.cast::<ArrayObject>();
        (*obj).data = data;
        (*obj).nd = 0;
        (*obj).dimensions = null_mut();
        (*obj).strides = null_mut();
        (*obj).base = null_mut();
        (*obj).descr = descr.clone().into_ptr();
        (*obj).flags = how.flags.0 as c_int;
        (*obj).weakreflist = null_mut();
        (*obj).buffer_info = null_mut();
        (*obj).mem_handler = null_mut();
        let array = Bound::from_owned_ptr(py, ptr).cast_into_unchecked::<PyArray>();
        set_dims(&array, shape, strides)?;
        array
    };
    array.update_flags();
    if let Some(base) = how.base {
        set_base_object(&array, base)?;
    }
    if !array.is_base_class() {
        call_array_finalize(&array, how.finalize)?;
    }
    Ok(array)
}

/// Replaces the shape and strides of an array object without checks.
///
/// # Safety
/// The new layout must be valid for the array's memory. No slice from `dims()`
/// or `strides()` may be in use.
pub unsafe fn set_dims(array: &Arr<'_>, shape: &[isize], strides: &[isize]) -> PyResult<()> {
    debug_assert_eq!(shape.len(), strides.len());
    let obj = array.as_array_ptr();
    let nd = shape.len();
    // SAFETY: the block has room for both slices, which may alias the old one.
    unsafe {
        let block = if nd == 0 {
            null_mut()
        } else {
            let block = ffi::PyMem_Malloc(2 * nd * size_of::<isize>()).cast::<isize>();
            if block.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            std::ptr::copy_nonoverlapping(shape.as_ptr(), block, nd);
            std::ptr::copy_nonoverlapping(strides.as_ptr(), block.add(nd), nd);
            block
        };
        let old = std::mem::replace(&mut (*obj).dimensions, block);
        (*obj).strides = if nd == 0 { null_mut() } else { block.add(nd) };
        (*obj).nd = nd as c_int;
        ffi::PyMem_Free(old.cast());
    }
    Ok(())
}

/// Calls `__array_finalize__` unless it is the inherited no-op or `None`-like.
pub fn call_array_finalize<'py>(array: &Arr<'py>, obj: Option<&Obj<'py>>) -> PyResult<()> {
    let py = array.py();
    let func = array.get_type().getattr(intern!(py, "__array_finalize__"))?;
    static INHERITED: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let inherited = INHERITED.get_or_try_init(py, || {
        ARRAY_TYPE.bind(py).getattr(intern!(py, "__array_finalize__")).map(Bound::unbind)
    })?;
    if func.is(inherited) {
        return Ok(());
    }
    match obj {
        Some(obj) => func.call1((array, obj))?,
        None => func.call1((array, py.None()))?,
    };
    Ok(())
}

/// Records what keeps an array's memory alive (`PyArray_SetBaseObject`). Chains
/// of views collapse to the owner of the data.
pub fn set_base_object<'py>(array: &Arr<'py>, base: Obj<'py>) -> PyResult<()> {
    use pyo3::exceptions::PyValueError;
    if array.base().is_some() {
        return Err(PyValueError::new_err("Cannot set the NumPy array 'base' dependency more than once"));
    }
    let mut base = base;
    while !base.is(array)
        && let Ok(view) = base.cast::<PyArray>()
    {
        if view.flags().contains(ArrayFlags::WARN_ON_WRITE) {
            array.set_flag(ArrayFlags::WARN_ON_WRITE, true);
        }
        if view.flags().contains(ArrayFlags::OWNDATA) {
            break;
        }
        match view.base() {
            Some(next) if next.get_type().is(array.get_type()) => {
                let next = next.clone();
                base = next;
            }
            _ => break,
        }
    }
    if base.is(array) {
        return Err(PyValueError::new_err("Cannot create a circular NumPy array 'base' dependency"));
    }
    // SAFETY: the array takes over the reference.
    unsafe { (*array.as_array_ptr()).base = base.into_ptr() };
    Ok(())
}

impl PyArray {
    /// Wraps an engine allocation, which the array takes over.
    pub fn from_allocated<'py>(py: Python<'py>, array: Allocated) -> PyResult<Arr<'py>> {
        PyArray::from_allocated_as(py, array, None, None)
    }

    /// Like [`PyArray::from_allocated`] for a subclass; `finalize` is passed to
    /// `__array_finalize__`.
    pub fn from_allocated_as<'py>(
        py: Python<'py>,
        array: Allocated,
        subtype: Option<&Bound<'py, PyType>>,
        finalize: Option<&Obj<'py>>,
    ) -> PyResult<Arr<'py>> {
        let descr = PyDescr::from_dtype(py, &array.raw().dtype);
        let (raw, buffer) = array.into_parts();
        let flags = ArrayFlags::WRITEABLE | ArrayFlags::OWNDATA;
        // SAFETY: the block comes from the C allocator and is handed over.
        unsafe {
            new_array(
                &descr,
                &raw.shape,
                &raw.strides,
                Buffer::into_raw(buffer),
                NewArray { subtype, flags, base: None, finalize },
            )
        }
    }

    /// A view of other memory with `base` keeping it alive.
    ///
    /// # Safety
    /// `raw` must describe memory that stays valid as long as `base` lives.
    pub unsafe fn from_raw<'py>(
        raw: &RawArray,
        base: &Obj<'py>,
        subtype: Option<&Bound<'py, PyType>>,
        finalize: Option<&Obj<'py>>,
    ) -> PyResult<Arr<'py>> {
        let descr = PyDescr::from_dtype(base.py(), &raw.dtype);
        let flags = raw.flags & ArrayFlags::WRITEABLE;
        // SAFETY: guaranteed by the caller.
        unsafe {
            new_array(
                &descr,
                &raw.shape,
                &raw.strides,
                raw.data,
                NewArray { subtype, flags, base: Some(base.clone()), finalize },
            )
        }
    }

    /// `np.empty(shape, dtype)`. Object elements are null, which reads as `None`.
    pub fn empty<'py>(py: Python<'py>, shape: &[isize], dtype: &DType, order: Order) -> PyResult<Arr<'py>> {
        PyArray::from_allocated(py, Allocated::uninit(shape, dtype.clone(), order).or_raise()?)
    }

    /// `np.zeros(shape, dtype)`.
    pub fn zeros<'py>(py: Python<'py>, shape: &[isize], dtype: &DType, order: Order) -> PyResult<Arr<'py>> {
        PyArray::from_allocated(py, Allocated::zeros(shape, dtype.clone(), order).or_raise()?)
    }
}

unsafe fn dealloc(py: Python<'_>, ptr: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone; everything the array owns is released
    // exactly once.
    unsafe {
        let obj = ptr.cast::<ArrayObject>();
        if !(*obj).weakreflist.is_null() {
            ffi::PyObject_ClearWeakRefs(ptr);
        }
        object::release_buffer_info(obj);
        if !(*obj).base.is_null() {
            // Keep the array alive while a pending write-back runs.
            object::discard_or_resolve_writeback(py, obj);
            ffi::Py_XDECREF(std::mem::replace(&mut (*obj).base, null_mut()));
        }
        if (*obj).flags & ArrayFlags::OWNDATA.0 as c_int != 0 && !(*obj).data.is_null() {
            let descr = Borrowed::from_ptr(py, (*obj).descr).cast_unchecked::<PyDescr>();
            if descr.dtype().has_refs() {
                let nd = (*obj).nd as usize;
                let (shape, strides) = match nd {
                    0 => (&[][..], &[][..]),
                    _ => (
                        std::slice::from_raw_parts((*obj).dimensions, nd),
                        std::slice::from_raw_parts((*obj).strides, nd),
                    ),
                };
                refs::clear(&RawArray::new((*obj).data, shape, strides, descr.dtype().clone(), true));
            }
            memory::free_data(py, obj);
        }
        ffi::PyMem_Free((*obj).dimensions.cast());
        ffi::Py_XDECREF((*obj).mem_handler);
        ffi::Py_XDECREF((*obj).descr);
        let free = (*ffi::Py_TYPE(ptr)).tp_free.expect("types have tp_free");
        free(ptr.cast());
    }
}

/// Creates the `ndarray` type.
pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once per process; slots match the struct layout.
    unsafe {
        ARRAY_TYPE.ready(py, qualified!(".ndarray"), size_of::<ArrayObject>(), |t| {
            t.tp_flags = ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_BASETYPE | ffi::Py_TPFLAGS_SEQUENCE;
            t.tp_dealloc = Some(slot!(dealloc dealloc));
            t.tp_new = Some(slot!(new object::new));
            t.tp_repr = Some(slot!(unary PyArray, object::repr));
            t.tp_str = Some(slot!(unary PyArray, object::str));
            t.tp_iter = Some(slot!(unary PyArray, object::iter));
            t.tp_richcompare = Some(slot!(richcompare PyArray, object::richcompare));
            // Defining comparison without a hash makes the type unhashable.
            t.tp_hash = Some(ffi::PyObject_HashNotImplemented);
            t.tp_weaklistoffset = std::mem::offset_of!(ArrayObject, weakreflist) as isize;
            t.tp_as_number = leak_table([number::table()]);
            t.tp_as_buffer = leak_table([ffi::PyBufferProcs {
                bf_getbuffer: Some(slot!(getbuffer PyArray, buffer::array_getbuffer)),
                bf_releasebuffer: None,
            }]);
            t.tp_as_sequence = leak_table([ffi::PySequenceMethods {
                sq_length: Some(slot!(len PyArray, object::len)),
                sq_item: Some(slot!(item PyArray, crate::index::mapping::item)),
                sq_contains: Some(slot!(contains PyArray, object::contains)),
                ..std::mem::zeroed()
            }]);
            t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                mp_length: Some(slot!(len PyArray, object::len)),
                mp_subscript: Some(slot!(subscript PyArray, crate::index::mapping::subscript)),
                mp_ass_subscript: Some(slot!(assign PyArray, crate::index::mapping::assign_subscript)),
            }]);
            t.tp_methods = methods::table();
            t.tp_getset = getset::table();
        })
    }
}
