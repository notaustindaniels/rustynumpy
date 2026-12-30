//! `numpy.ndarray` objects.
//!
//! [`ArrayObject`] has the layout of NumPy's `PyArrayObject_fields`. Methods and
//! attributes live in the submodules, named after the C files they come from.

pub mod assign;
pub mod buffer;
pub mod coercion;
pub mod compare;
pub mod concatenate;
pub mod convert;
pub mod converter;
pub mod creation;
pub mod ctors;
pub mod dlpack;
pub mod element;
pub mod file;
pub mod flags;
pub mod getset;
pub mod interface;
pub mod memory;
pub mod methods;
pub mod number;
pub mod object;
pub mod pickle;
pub mod shape;
pub mod storage;
pub mod temporary;
pub mod wrap;

pub use storage::Pinned;

use crate::docs;
use crate::prelude::*;
use crate::support::docs::document;
use crate::support::{StaticType, leak_table, release};
use rustynumpy_core::alloc::{Buffer, allocation_size};
use rustynumpy_core::raw::View;
use rustynumpy_core::refs;
use std::ffi::{c_int, c_void};
use std::marker::PhantomData;
use std::ptr::null_mut;
use storage::{Axes, Storage, release_part};

/// An `ndarray` instance.
#[repr(C)]
pub struct ArrayObject {
    pub ob_base: ffi::PyObject,
    pub data: *mut u8,
    pub nd: c_int,
    /// `nd` lengths followed by `nd` strides in one `PyMem_RawMalloc` block, or null for
    /// 0-d arrays.
    pub dimensions: *mut isize,
    pub strides: *mut isize,
    /// The object that keeps the memory alive if the array does not own it.
    pub base: *mut ffi::PyObject,
    pub descr: *mut ffi::PyObject,
    pub flags: c_int,
    pub weakreflist: *mut ffi::PyObject,
    pub buffer_info: *mut c_void,
    /// The memory policy that owns the data. Null for views and external blocks.
    pub mem_handler: *mut ffi::PyObject,
    /// NumPy's struct ends before this.
    storage: Storage,
}

pub static ARRAY_TYPE: StaticType = StaticType::new();

/// What an array object looks like to the engine: a [`RawArray`] that cannot be used
/// for longer than the reference to the object that keeps the memory alive.
pub struct Raw<'a> {
    raw: RawArray,
    _array: PhantomData<&'a ArrayObject>,
}

impl Raw<'_> {
    /// Gives up the connection to the array. Something else has to keep it alive.
    pub fn detached(self) -> RawArray {
        self.raw
    }
}

impl std::ops::Deref for Raw<'_> {
    type Target = RawArray;

    #[inline]
    fn deref(&self) -> &RawArray {
        &self.raw
    }
}

impl std::borrow::Borrow<RawArray> for Raw<'_> {
    fn borrow(&self) -> &RawArray {
        &self.raw
    }
}

impl std::ops::DerefMut for Raw<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut RawArray {
        &mut self.raw
    }
}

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
/// Python code can change an array, but everything that these functions return stays valid until
/// the current call from Python returns. The same holds for the memory of the elements. Code that
/// goes on after Python code has run needs to take care that the parts belong together, though:
/// [`raw`](ArrayMethods::raw) has all of them.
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
    fn raw(&self) -> Raw<'_>;
    /// The same without copies of its parts. The rules of `dims` and `descr` hold for it, too.
    fn layout(&self) -> View<'_>;

    fn set_flag(&self, flag: ArrayFlags, on: bool);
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
        // SAFETY: the array owns a reference to its dtype object. The result borrows the field
        // itself, which may get another dtype object while it is in use.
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
            if base.is_null() {
                None
            } else {
                Some(Bound::ref_from_ptr(self.py(), base))
            }
        }
    }

    #[inline]
    fn raw(&self) -> Raw<'_> {
        let raw = RawArray {
            data: self.data(),
            shape: Dims::from_slice(self.dims()),
            strides: Dims::from_slice(self.strides()),
            dtype: self.dtype().clone(),
            flags: self.flags(),
        };
        Raw {
            raw,
            _array: PhantomData,
        }
    }

    #[inline]
    fn layout(&self) -> View<'_> {
        View {
            data: self.data(),
            shape: self.dims(),
            strides: self.strides(),
            dtype: self.dtype(),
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

    fn require_writeable(&self, name: &str) -> PyResult<()> {
        object::require_writeable(self, name)
    }

    #[inline]
    fn is_base_class(&self) -> bool {
        crate::support::check_exact(self.as_any(), &ARRAY_TYPE)
    }
}

/// What an array object has besides the description of its memory. See
/// [`new_array`].
#[derive(Default)]
pub struct NewArray<'a, 'py> {
    /// The class to instantiate; `None` is `ndarray`.
    pub subtype: Option<&'a Bound<'py, PyType>>,
    /// Keeps the memory alive (`arr.base`). Must be `None` for owned memory.
    pub base: Option<Obj<'py>>,
    /// What `__array_finalize__` receives.
    pub finalize: Option<&'a Obj<'py>>,
}

/// Creates an array object for existing memory: the second half of
/// `PyArray_NewFromDescr_int`.
///
/// `descr` is the object for the dtype of the memory, which is used exactly as
/// given. Subarray dtypes and strings of length 0 are the business of
/// [`ctors::allocate`] and [`ctors::view_memory`].
///
/// Views may not have more bytes than fit into an address either, even if their strides
/// are 0 or another axis is empty.
///
/// # Safety
/// The memory must be valid for the shape, strides and dtype. If its flags
/// contain `OWNDATA` it must be a block from the C allocator that nobody else
/// owns; otherwise `base` must keep it alive.
pub unsafe fn new_array<'a, 'py>(
    descr: &Descr<'py>,
    memory: impl Into<View<'a>>,
    how: NewArray<'_, 'py>,
) -> PyResult<Arr<'py>> {
    // SAFETY: forwarded.
    unsafe { new_array_object(descr, memory.into(), how, None) }
}

/// # Safety
/// See [`new_array`].
unsafe fn new_array_object<'py>(
    descr: &Descr<'py>,
    memory: View<'_>,
    how: NewArray<'_, 'py>,
    buffer: Option<Buffer>,
) -> PyResult<Arr<'py>> {
    let py = descr.py();
    let finalized = if buffer.is_some() && memory.dtype.num().is_user() {
        crate::capi::modern::finalize(descr)?
    } else {
        None
    };
    let descr = finalized.as_ref().unwrap_or(descr);
    let size = allocation_size(memory.shape, memory.dtype.itemsize()).or_raise()?;
    let subtype = how.subtype.map_or(ARRAY_TYPE.as_ptr(), |t| t.as_type_ptr());
    // SAFETY: the fields are set before anything can fail or run Python code,
    // so that dropping the object is always valid.
    let array: Arr<'py> = unsafe {
        let alloc = (*subtype).tp_alloc.expect("types have tp_alloc");
        let ptr = alloc(subtype, 0);
        if ptr.is_null() {
            let err = PyErr::fetch(py);
            if buffer.is_some() && memory.dtype.has_refs() {
                refs::clear(&RawArray::new(
                    memory.data,
                    memory.shape,
                    memory.strides,
                    memory.dtype.clone(),
                    true,
                ));
            }
            return Err(err);
        }
        let obj = ptr.cast::<ArrayObject>();
        // The memory of new objects is zero, which is right for the other fields.
        (*obj).data = memory.data;
        descr.note_use();
        (*obj).descr = descr.clone().into_ptr();
        (*obj).flags = memory.flags.0 as c_int;
        let array = Bound::from_owned_ptr(py, ptr).cast_into_unchecked::<PyArray>();
        (*obj).mem_handler = match buffer {
            Some(mut block) => {
                let bytes = block.size();
                if let Some(strings) = block.take_strings() {
                    storage::set_strings(&array, strings);
                }
                let (data, policy) = block.into_raw_parts();
                debug_assert_eq!(data, memory.data);
                if let Some(policy) = policy {
                    storage::set_capacity(&array, bytes.max(1));
                    memory::take_policy(py, policy)
                } else {
                    null_mut()
                }
            }
            None => null_mut(),
        };
        Axes::new(memory.shape, memory.strides)?.exchange(obj);
        array
    };
    if memory.flags.contains(ArrayFlags::OWNDATA) {
        memory::track(py, memory.data, size);
    }
    if let Some(base) = how.base {
        set_base_object(&array, base)?;
    }
    if !array.is_base_class() {
        call_array_finalize(&array, how.finalize)?;
    }
    Ok(array)
}

/// Replaces the shape, strides and flags of an array object by those of another
/// description of its memory.
///
/// # Safety
/// The new layout must be valid for the array's memory. The caller may not use slices from
/// `dims()` or `strides()` afterwards.
pub unsafe fn set_layout(array: &Arr<'_>, layout: &RawArray) -> PyResult<()> {
    let axes = Axes::new(&layout.shape, &layout.strides)?;
    // SAFETY: guaranteed by the caller.
    unsafe {
        let obj = array.as_array_ptr();
        (*obj).flags = layout.flags.0 as c_int;
        release_part(axes.exchange(obj));
    }
    Ok(())
}

/// Calls `__array_finalize__` unless it is the inherited no-op or `None`-like.
pub fn call_array_finalize<'py>(array: &Arr<'py>, obj: Option<&Obj<'py>>) -> PyResult<()> {
    let py = array.py();
    let func = array
        .get_type()
        .getattr(intern!(py, "__array_finalize__"))?;
    static INHERITED: pyo3::sync::PyOnceLock<Py<PyAny>> = pyo3::sync::PyOnceLock::new();
    let inherited = INHERITED.get_or_try_init(py, || {
        ARRAY_TYPE
            .bind(py)
            .getattr(intern!(py, "__array_finalize__"))
            .map(Bound::unbind)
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
        return Err(PyValueError::new_err(
            "Cannot set the NumPy array 'base' dependency more than once",
        ));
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
        return Err(PyValueError::new_err(
            "Cannot create a circular NumPy array 'base' dependency",
        ));
    }
    // SAFETY: the array has no base yet.
    unsafe { set_base(array, &base) };
    Ok(())
}

/// Sets the base of an array, and nothing else.
///
/// # Safety
/// The array must not have a base.
unsafe fn set_base(array: &Arr<'_>, base: &Obj<'_>) {
    // SAFETY: the array takes over the reference.
    unsafe { (*array.as_array_ptr()).base = Pinned::new(base).into_ptr() };
}

/// Takes the base away from an array.
///
/// # Safety
/// `array` must be an array object, which may be about to be released. Nobody may need the base any
/// more.
unsafe fn take_base(py: Python<'_>, array: *mut ArrayObject) -> Option<Pinned<PyAny>> {
    // SAFETY: the array gives up its reference.
    unsafe {
        let base = std::mem::replace(&mut (*array).base, null_mut());
        Pinned::from_ptr(py, base)
    }
}

/// Exchanges the memory of two arrays along with its description. Their classes and
/// attributes stay. If somebody can know the old memory of one of them, the other array has to
/// be [kept](storage::retire).
pub fn swap_contents(a: &Arr<'_>, b: &Arr<'_>) {
    storage::swap_capacity(a, b);
    let (a, b) = (a.as_array_ptr(), b.as_array_ptr());
    macro_rules! swap {
        ($($field:ident)*) => {{ $(std::ptr::swap(&raw mut (*a).$field, &raw mut (*b).$field);)* }};
    }
    // SAFETY: both are valid before and after.
    unsafe {
        swap!(data nd dimensions strides base descr flags mem_handler);
        std::ptr::swap(
            &raw mut (*a).storage.axes_rank,
            &raw mut (*b).storage.axes_rank,
        );
    }
}

/// Replaces the dtype object of an array.
///
/// # Safety
/// The new dtype must describe the array's memory. The caller may not use the old one afterwards.
pub unsafe fn set_descr(array: &Arr<'_>, descr: &Descr<'_>) {
    // SAFETY: the array owns the reference that is replaced.
    unsafe {
        descr.note_use();
        let field = &raw mut (*array.as_array_ptr()).descr;
        let former = std::mem::replace(&mut *field, descr.clone().into_ptr());
        release_part(Bound::from_owned_ptr(array.py(), former).unbind());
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
            object::finish_writeback(py, obj);
            if let Some(base) = take_base(py, obj) {
                release(base.unpin());
            }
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
                refs::clear(&RawArray::new(
                    (*obj).data,
                    shape,
                    strides,
                    descr.dtype().clone(),
                    true,
                ));
            }
            storage::release_strings(obj);
            memory::free_data(py, obj);
        }
        storage::release_kept(obj);
        memory::raw::free_axes((*obj).dimensions, usize::from((*obj).storage.axes_rank));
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
            t.tp_flags =
                ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_BASETYPE | ffi::Py_TPFLAGS_SEQUENCE;
            t.tp_dealloc = Some(slot!(dealloc dealloc));
            t.tp_new = Some(slot!(new object::new));
            t.tp_repr = Some(slot!(unary PyArray, object::repr));
            t.tp_str = Some(slot!(unary PyArray, object::str));
            t.tp_iter = Some(slot!(unary PyArray, object::iter));
            // Without a hash, this makes the type unhashable.
            t.tp_richcompare = Some(slot!(richcompare PyArray, compare::richcompare));
            t.tp_weaklistoffset = std::mem::offset_of!(ArrayObject, weakreflist) as isize;
            t.tp_as_number = leak_table([number::table()]);
            t.tp_as_buffer = leak_table([ffi::PyBufferProcs {
                bf_getbuffer: Some(slot!(getbuffer PyArray, buffer::array_getbuffer)),
                bf_releasebuffer: None,
            }]);
            t.tp_as_sequence = leak_table([ffi::PySequenceMethods {
                sq_length: Some(slot!(len PyArray, object::len)),
                sq_concat: Some(slot!(binary concatenate::concat)),
                sq_item: Some(slot!(item PyArray, crate::index::mapping::item)),
                sq_ass_item: Some(slot!(assign_item PyArray, crate::index::mapping::assign_item)),
                sq_contains: Some(slot!(contains PyArray, crate::index::select::contains)),
                ..std::mem::zeroed()
            }]);
            t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                mp_length: Some(slot!(len PyArray, object::len)),
                mp_subscript: Some(slot!(subscript PyArray, crate::index::mapping::subscript)),
                mp_ass_subscript: Some(
                    slot!(assign PyArray, crate::index::mapping::assign_subscript),
                ),
            }]);
            t.tp_methods = document(methods::table(), docs::NDARRAY);
            t.tp_getset = getset::table();
        })
    }
}
