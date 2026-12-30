//! `numpy.dtype` objects and their classes.
//!
//! A Python `dtype` wraps one engine [`DType`]. The two are kept in one-to-one
//! correspondence: [`PyDescr::from_dtype`] returns the existing object while it is
//! alive, so identity survives trips through the engine.

pub mod construct;
pub mod meta;
pub mod methods;
pub mod user;

use crate::array::storage::release_part;
use crate::capi::{modern, strings::StringFields};
use crate::casting::no_instance_error;
use crate::prelude::*;
use crate::support::docs::{document, document_attributes};
use crate::support::{StaticType, leak_table, slots};
use crate::{docs, scalar};
use rustynumpy_core::dtype::{
    DTypeClass, DatetimeMeta, DatetimeUnit, Detail, Extension, ItemFlags,
};
use std::any::Any;
use std::cell::OnceCell;
use std::ffi::{CStr, c_char, c_int, c_void};
use std::mem::{ManuallyDrop, offset_of};
use std::ptr::null_mut;
use user::Hooks;

/// A dtype instance. The common PyArray_Descr prefix is followed by
/// the layout specific to this dtype, then the private Rust state.
#[repr(C)]
pub struct DescrObject {
    pub ob_base: ffi::PyObject,
    pub typeobj: *mut ffi::PyTypeObject,
    pub kind: u8,
    pub type_char: u8,
    pub byteorder: u8,
    former_flags: u8,
    pub type_num: c_int,
    pub flags: u64,
    pub elsize: isize,
    pub alignment: isize,
    /// The metadata dict, owned, or null.
    pub metadata: *mut ffi::PyObject,
    pub hash: ffi::Py_hash_t,
    reserved_null: [*mut c_void; 2],
    details: Details,
    /// What the engine works with; the fields above are derived from it.
    inner: ManuallyDrop<DType>,
    /// Whether an array has had this object as its dtype. The size and the type of its elements
    /// must not change any more.
    is_used: bool,
}

#[repr(C)]
union Details {
    legacy: ManuallyDrop<LegacyFields>,
    string: ManuallyDrop<StringFields>,
}

impl Details {
    /// # Safety
    /// The descriptor must be a legacy datetime or timedelta.
    unsafe fn datetime(&self) -> Option<&DatetimeAux> {
        // SAFETY: the caller checked the active union member.
        unsafe { self.legacy.c_metadata.as_deref() }
    }
}

#[repr(C)]
struct LegacyFields {
    subarray: Option<Box<Subarray>>,
    /// Cached `dtype.fields` dict and `dtype.names` tuple, owned, or null until
    /// first needed.
    pub fields: *mut ffi::PyObject,
    pub names: *mut ffi::PyObject,
    c_metadata: Option<Box<DatetimeAux>>,
}

impl DescrObject {
    /// # Safety
    /// A complete, live descriptor being replaced or destroyed under the GIL.
    unsafe fn detach_host(obj: *mut Self) {
        // SAFETY: only the active engine dtype still points to this object.
        // An old, unspecialized dtype could now have a new Python owner.
        unsafe {
            let mut dtype: &DType = &(*obj).inner;
            if dtype.num().is_datetime()
                && let Some(aux) = (*obj).details.datetime()
                && let Some(resolved) = aux.initialized.as_ref().and_then(OnceCell::get)
            {
                dtype = resolved;
            }
            dtype.host_slot().set(null_mut());
        }
    }

    /// # Safety
    /// This must be a live StringDType descriptor.
    pub(crate) unsafe fn string_fields(&self) -> &StringFields {
        // SAFETY: the caller checked type_num.
        unsafe { &self.details.string }
    }

    /// # Safety
    /// Called once when replacing or destroying the layout. A fresh object
    /// starts with a zero-filled legacy tail, with all caches empty.
    unsafe fn take_details(obj: *mut Self) -> [*mut ffi::PyObject; 2] {
        // SAFETY: type_num selects the currently initialized union member.
        unsafe {
            if (*obj).type_num == TypeNum::VString.number() {
                let previous = ManuallyDrop::take(&mut (*obj).details.string);
                release_part(previous.allocator);
                [null_mut(), null_mut()]
            } else {
                let previous = ManuallyDrop::take(&mut (*obj).details.legacy);
                if let Some(old) = previous.c_metadata {
                    release_part(old);
                }
                if let Some(old) = previous.subarray {
                    release_part(old);
                }
                [previous.fields, previous.names]
            }
        }
    }
}

/// PyArray_ArrayDescr. Nullable boxes occupy exactly one pointer, just as
/// the two optional allocations in the legacy descriptor do in C.
#[repr(C)]
struct Subarray {
    base: ManuallyDrop<Py<PyDescr>>,
    shape: Py<PyTuple>,
}

impl Drop for Subarray {
    fn drop(&mut self) {
        // The last reference to the next descriptor may in turn release
        // another base. Drain long chains through the same bounded queue
        // as object arrays. This also covers delayed release_part calls.
        // SAFETY: the interpreter lock is held while retiring the C fields.
        // Take exactly the reference stored by sync_fields.
        unsafe {
            crate::support::release(ManuallyDrop::take(&mut self.base).into_ptr());
        }
    }
}

/// PyArray_DatetimeDTypeMetaData starts with a cloneable NpyAuxData.
#[repr(C)]
struct DatetimeAux {
    free: unsafe extern "C" fn(*mut Self),
    clone_aux: unsafe extern "C" fn(*const Self) -> *mut Self,
    reserved: [usize; 2],
    // C extensions write these as two integers. Do not expose a Rust
    // discriminant to unchecked writes through the public metadata pointer.
    meta: [c_int; 2],
    // Rust-only tail. Present only on fresh copies handed to a C caller.
    initialized: Option<OnceCell<DType>>,
}

impl DatetimeAux {
    fn new(meta: [c_int; 2]) -> Self {
        Self {
            free: Self::free,
            clone_aux: Self::clone_aux,
            reserved: [0; 2],
            meta,
            initialized: None,
        }
    }

    /// Some callers (including Arrow) initialize the unit immediately
    /// after allocating an array, through PyDataType_C_METADATA. Publish a
    /// new immutable engine dtype once, keeping the original alive for any
    /// extant Rust borrows. Both have exactly the same storage and ownership.
    unsafe fn resolved<'a>(&'a self, original: &'a DType, obj: *mut DescrObject) -> &'a DType {
        let Some(slot) = &self.initialized else {
            return original;
        };
        if let Some(dtype) = slot.get() {
            return dtype;
        }
        let [code, count] = self.meta;
        let Some(unit) = DatetimeUnit::ALL.into_iter().find(|u| *u as c_int == code) else {
            return original;
        };
        let meta = DatetimeMeta::new(unit, count);
        if count <= 0 || original.datetime_meta() == Some(meta) {
            return original;
        }
        slot.get_or_init(|| {
            let dtype = original.with_datetime_meta(meta);
            // SAFETY: called with the GIL for a newly allocated descriptor.
            // The old engine dtype stays alive but no longer denotes obj.
            unsafe {
                original.host_slot().set(null_mut());
                dtype.host_slot().set(obj.cast());
                (*obj).hash = -1;
            }
            dtype
        })
    }

    unsafe extern "C" fn free(ptr: *mut Self) {
        // SAFETY: NPY_AUXDATA_FREE receives the owned copy made by clone_aux.
        unsafe { drop(Box::from_raw(ptr)) }
    }

    unsafe extern "C" fn clone_aux(ptr: *const Self) -> *mut Self {
        // SAFETY: the source belongs to a live descriptor or its caller.
        Box::into_raw(Box::new(Self::new(unsafe { (*ptr).meta })))
    }
}

/// A class of dtypes such as `Float64DType` (`PyArray_DTypeMeta`).
#[repr(C)]
pub struct DTypeMetaObject {
    pub ob_base: ffi::PyHeapTypeObject,
    pub singleton: *mut DescrObject,
    pub type_num: c_int,
    pub scalar_type: *mut ffi::PyTypeObject,
    pub flags: u64,
    /// The engine's name for the class, or null for abstract classes. NumPy has a table of
    /// functions here (`dt_slots`).
    pub(crate) class: *const DTypeClass,
    reserved: [*mut c_void; 3],
}

/// `NPY_DTYPE_FLAGS`.
pub const DT_LEGACY: u64 = 1 << 0;
pub const DT_ABSTRACT: u64 = 1 << 1;
pub const DT_PARAMETRIC: u64 = 1 << 2;
pub const DT_NUMERIC: u64 = 1 << 3;

/// `numpy._DTypeMeta`.
pub static DTYPE_META: StaticType = StaticType::new();
/// `numpy.dtype`, itself an (abstract) instance of the metaclass.
pub static DESCR_TYPE: StaticType<DTypeMetaObject> = StaticType::new();
/// `_IntegerAbstractDType`, `_FloatAbstractDType`, `_ComplexAbstractDType`.
pub static ABSTRACT_CLASSES: [StaticType<DTypeMetaObject>; 3] = [const { StaticType::new() }; 3];
/// `_PyLongDType`, `_PyFloatDType`, `_PyComplexDType`.
pub static PYTHON_CLASSES: [StaticType<DTypeMetaObject>; 3] = [const { StaticType::new() }; 3];
/// The concrete classes in the order of [`TypeNum::ALL`].
pub static CLASSES: [StaticType<DTypeMetaObject>; TypeNum::ALL.len()] =
    [const { StaticType::new() }; TypeNum::ALL.len()];

/// Rust's view of a `dtype` object.
#[repr(transparent)]
pub struct PyDescr(PyAny);

impl pyo3::types::DerefToPyAny for PyDescr {}
// SAFETY: the type object is initialised before any `PyDescr` can exist.
unsafe impl PyTypeInfo for PyDescr {
    #[inline]
    fn type_object_raw(_py: Python<'_>) -> *mut ffi::PyTypeObject {
        DESCR_TYPE.as_ptr()
    }
}

/// What the Python side attaches to an engine dtype through [`DType::ext`].
#[derive(Default)]
pub struct HostData {
    /// Overrides the scalar type, as in `np.dtype((np.record, [...]))`.
    pub typeobj: Option<Py<PyType>>,
    /// The `metadata` dict.
    pub metadata: Option<Py<PyAny>>,
    /// `np.dtype('c')`, which is `S1` with another type character.
    pub is_char: bool,
}

impl Extension for HostData {
    fn type_name(&self) -> Option<String> {
        let ty = self.typeobj.as_ref()?;
        // The engine may be working without the interpreter lock.
        Python::attach(|py| {
            let module = ty.bind(py).getattr("__module__").ok()?;
            Some(format!("{module}.{}", ty.bind(py).name().ok()?))
        })
    }
}

impl HostData {
    pub fn of(dtype: &DType) -> Option<&HostData> {
        (&**dtype.ext()? as &dyn Any).downcast_ref()
    }

    pub fn duplicate(&self, py: Python<'_>) -> HostData {
        HostData {
            typeobj: self.typeobj.as_ref().map(|t| t.clone_ref(py)),
            metadata: self.metadata.as_ref().map(|m| m.clone_ref(py)),
            is_char: self.is_char,
        }
    }

    /// Attaches this data to a dtype, or removes any if there is none.
    pub fn attach(self, dtype: &DType) -> DType {
        let empty = self.typeobj.is_none() && self.metadata.is_none() && !self.is_char;
        dtype.with_ext(if empty {
            None
        } else {
            Some(std::sync::Arc::new(self))
        })
    }
}

/// The storage of a dtype class.
pub fn class_storage(class: DTypeClass) -> &'static StaticType<DTypeMetaObject> {
    match class {
        DTypeClass::Num(TypeNum::User(class)) => Hooks::of(class).class,
        DTypeClass::Num(num) => &CLASSES[num.index().expect("a builtin type")],
        DTypeClass::PyInt => &PYTHON_CLASSES[0],
        DTypeClass::PyFloat => &PYTHON_CLASSES[1],
        DTypeClass::PyComplex => &PYTHON_CLASSES[2],
    }
}

/// The Python class object of a dtype class, e.g. `np.dtypes.Float64DType`.
pub fn class_object<'py>(py: Python<'py>, class: DTypeClass) -> Bound<'py, PyType> {
    class_storage(class).bind(py)
}

/// The engine's name for a Python dtype class. `None` for `np.dtype` itself, the
/// abstract classes, and anything that is not a dtype class.
pub fn class_of_object(ty: &Obj<'_>) -> Option<DTypeClass> {
    if !is_dtype_class(ty) {
        return None;
    }
    let ty = ty.as_ptr().cast::<DTypeMetaObject>();
    // SAFETY: all instances of the metaclass are made here, as Python code can neither create
    // nor subclass them. The pointer is null or lives forever.
    unsafe { (*ty).class.as_ref().copied() }
}

/// A class that only stands for the classes derived from it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AbstractClass {
    Integer,
    Float,
    Complex,
    /// `np.dtype` itself.
    Any,
}

impl AbstractClass {
    /// `None` if `ty` is no abstract class.
    pub fn from_object(ty: &Obj<'_>) -> Option<AbstractClass> {
        [Self::Integer, Self::Float, Self::Complex, Self::Any]
            .into_iter()
            .find(|class| class.storage().as_ptr().cast() == ty.as_ptr())
    }

    fn storage(self) -> &'static StaticType<DTypeMetaObject> {
        match self {
            Self::Any => &DESCR_TYPE,
            class => &ABSTRACT_CLASSES[class as usize],
        }
    }

    pub fn object<'py>(self, py: Python<'py>) -> Bound<'py, PyType> {
        self.storage().bind(py)
    }

    /// The dtype for values of `dtype` that are cast to this class, which is the same if it is an
    /// instance (`PyArray_CastDescrToDType`).
    pub fn adapt(self, py: Python<'_>, dtype: &DType) -> PyResult<DType> {
        let own = class_storage(DTypeClass::Num(dtype.num())).as_ptr();
        // SAFETY: both classes are complete.
        if unsafe { ffi::PyType_IsSubtype(own, self.storage().as_ptr()) } != 0 {
            return Ok(dtype.clone());
        }
        Err(no_instance_error(dtype, &self.object(py)))
    }
}

/// Whether an object is a dtype class (an instance of `_DTypeMeta`).
pub fn is_dtype_class(obj: &Obj<'_>) -> bool {
    DTYPE_META.is_type_of(obj)
}

impl PyDescr {
    /// The `dtype` object for an engine dtype, creating it if none is alive.
    pub fn from_dtype<'py>(py: Python<'py>, dtype: &DType) -> Descr<'py> {
        let existing = dtype.host_slot().get().cast::<ffi::PyObject>();
        if !existing.is_null() {
            // SAFETY: the slot is reset when the object dies.
            return unsafe { Bound::from_borrowed_ptr(py, existing).cast_into_unchecked() };
        }
        // Usually the base already has an owner. A byte-order change can
        // create a completely new chain. Populate those slots bottom up
        // so sync_fields only ever needs the immediate parent.
        if dtype.has_subarray() {
            let mut parents = Vec::new();
            let mut inner = dtype;
            while let Some((base, _)) = inner.subarray_info()
                && base.host_slot().get().is_null()
            {
                parents.push(inner);
                inner = base;
            }
            if !parents.is_empty() {
                let mut owned = Self::from_dtype(py, inner);
                for parent in parents.into_iter().rev() {
                    owned = Self::from_dtype(py, parent);
                }
                return owned;
            }
        }
        if let Some(own) = dtype.user()
            && let Some(d) = modern::original(py, own, dtype)
        {
            return d;
        }
        let class = class_storage(DTypeClass::Num(dtype.num())).as_ptr();
        // SAFETY: allocates an instance of a ready type and initialises every
        // field before anyone can see it.
        unsafe {
            let ptr = ffi::PyType_GenericAlloc(class, 0);
            assert!(!ptr.is_null(), "out of memory allocating a dtype");
            let obj = ptr.cast::<DescrObject>();
            (*obj).hash = -1;
            (&raw mut (*obj).inner).write(ManuallyDrop::new(dtype.clone()));
            sync_fields(py, obj);
            dtype.host_slot().set(ptr.cast());
            let descr = Bound::from_owned_ptr(py, ptr).cast_into_unchecked();
            cache_fields(&descr);
            descr
        }
    }

    /// A private copy that an extension may finish initializing before
    /// publishing its result. Never enable this on shared dtype singletons.
    pub(crate) fn copy_for_c<'py>(py: Python<'py>, dtype: &DType) -> Descr<'py> {
        let copy = Self::from_dtype(py, &dtype.duplicate());
        if dtype.num().is_datetime() {
            // SAFETY: a fresh temporal descriptor owns its legacy metadata.
            unsafe {
                let legacy = &mut (*copy.as_descr_ptr()).details.legacy;
                if let Some(aux) = &mut legacy.c_metadata {
                    aux.initialized = Some(OnceCell::new());
                }
            }
        }
        copy
    }

    /// The singleton for a type number (`PyArray_DescrFromType`).
    pub fn builtin(py: Python<'_>, num: TypeNum) -> Descr<'_> {
        PyDescr::from_dtype(py, DType::builtin_ref(num))
    }
}

/// The public field accessors in NumPy headers read the pointers directly.
/// Populate the caches once the object is fully linked to its engine dtype.
/// Arbitrary Python field titles may raise while hashing. Leave such a cache
/// empty for the usual fallible Python accessor to retry.
fn cache_fields(descr: &Descr<'_>) {
    if descr.dtype().any_fields().is_some() {
        let _ = methods::names_tuple(descr);
        let _ = methods::fields_dict(descr);
    }
}

/// Fills the C-visible fields from `inner` and empties the cached ones. Returns the references to
/// Python objects that were there before.
///
/// # Safety
/// `obj` must be an allocated dtype object whose `inner` is initialised.
unsafe fn sync_fields(py: Python<'_>, obj: *mut DescrObject) -> [Option<Py<PyAny>>; 4] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let dtype: &DType = &(*obj).inner;
        let host = HostData::of(dtype);
        let typeobj = match host.and_then(|h| h.typeobj.as_ref()) {
            Some(ty) => ty.as_ptr().cast(),
            None => scalar::type_for(dtype.num()),
        };
        ffi::Py_XINCREF(typeobj.cast());
        let metadata = host
            .and_then(|h| h.metadata.as_ref())
            .map_or(null_mut(), |m| m.clone_ref(py).into_ptr());
        let [fields, names] = DescrObject::take_details(obj);
        let former: [*mut ffi::PyObject; 4] = [
            std::mem::replace(&mut (*obj).typeobj, typeobj).cast(),
            std::mem::replace(&mut (*obj).metadata, metadata),
            fields,
            names,
        ];
        (*obj).kind = dtype.kind();
        (*obj).type_char = if host.is_some_and(|h| h.is_char) {
            b'c'
        } else {
            dtype.char()
        };
        (*obj).byteorder = dtype.byteorder().char();
        (*obj).type_num = dtype.num().number();
        (*obj).flags = visible_flags(dtype).0;
        (*obj).elsize = dtype.itemsize() as isize;
        (*obj).alignment = dtype.alignment() as isize;
        (*obj).hash = -1;
        let aux = dtype
            .datetime_meta()
            .map(|meta| Box::new(DatetimeAux::new([meta.unit as c_int, meta.num])));
        let subarray = dtype.subarray_info().map(|(base, shape)| {
            Box::new(Subarray {
                base: ManuallyDrop::new(PyDescr::from_dtype(py, base).unbind()),
                shape: PyTuple::new(py, shape.iter())
                    .expect("subarray shape")
                    .unbind(),
            })
        });
        (*obj).details = if let Some(info) = dtype.vstring_info() {
            Details {
                string: ManuallyDrop::new(StringFields::new(info)),
            }
        } else {
            Details {
                legacy: ManuallyDrop::new(LegacyFields {
                    subarray,
                    fields: null_mut(),
                    names: null_mut(),
                    c_metadata: aux,
                }),
            }
        };
        former.map(|part| Bound::from_owned_ptr_or_opt(py, part).map(Bound::unbind))
    }
}

/// `dtype.flags`
fn visible_flags(dtype: &DType) -> ItemFlags {
    match dtype.detail() {
        Detail::VString(_) => dtype
            .flags()
            .without(ItemFlags::NEEDS_PYAPI)
            .with(ItemFlags::USE_GETITEM | ItemFlags::USE_SETITEM),
        _ => dtype.flags(),
    }
}

/// Accessors for `dtype` objects.
pub trait DescrMethods<'py> {
    fn as_descr_ptr(&self) -> *mut DescrObject;

    /// The engine dtype behind this object.
    fn dtype(&self) -> &DType;

    /// Changes what this object describes, for the few attributes that can be
    /// assigned (`dtype.names = ...`). Arrays sharing the object follow along, so that the new
    /// dtype must fit their memory if the object [is used](DescrMethods::is_used).
    fn replace_dtype(&self, dtype: DType);

    /// Whether arrays may have this dtype object.
    fn is_used(&self) -> bool;

    /// To be called for the dtype object of every array.
    fn note_use(&self);

    /// The scalar type, `dtype.type`. Must not be called for user-defined dtypes, which can be
    /// without one.
    fn typeobj(&self) -> Bound<'py, PyType>;
}

impl<'py> DescrMethods<'py> for Descr<'py> {
    #[inline]
    fn as_descr_ptr(&self) -> *mut DescrObject {
        self.as_ptr().cast()
    }

    #[inline]
    fn dtype(&self) -> &DType {
        if let Some(value) = modern::engine_dtype(self) {
            return value;
        }
        // SAFETY: from_dtype initializes these fields. The legacy metadata
        // belongs to this descriptor and resolution needs the GIL.
        unsafe {
            let obj = self.as_descr_ptr();
            let original = &(*obj).inner;
            if original.num().is_datetime()
                && let Some(aux) = (*obj).details.datetime()
            {
                return aux.resolved(original, obj);
            }
            original
        }
    }

    fn replace_dtype(&self, dtype: DType) {
        assert!(
            !modern::external(self.get_type_ptr()),
            "immutable native DType"
        );
        let obj = self.as_descr_ptr();
        // SAFETY: we hold the interpreter lock. The former dtype stays there for those who have a
        // reference from `dtype()`, and nothing is released before the object is complete.
        unsafe {
            DescrObject::detach_host(obj);
            dtype.host_slot().set(obj.cast());
            let former = std::mem::replace(&mut (*obj).inner, ManuallyDrop::new(dtype));
            let parts = sync_fields(self.py(), obj);
            cache_fields(self);
            release_part((ManuallyDrop::into_inner(former), parts));
        }
    }

    #[inline]
    fn is_used(&self) -> bool {
        if modern::external(self.get_type_ptr()) {
            return true;
        }
        // SAFETY: a live object.
        unsafe { (*self.as_descr_ptr()).is_used }
    }

    #[inline]
    fn note_use(&self) {
        if modern::external(self.get_type_ptr()) {
            return;
        }
        // SAFETY: a live object.
        unsafe {
            let obj = self.as_descr_ptr();
            (*obj).is_used = true;
            if (*obj).type_num == TypeNum::VString.number() {
                (&mut (*obj).details.string).array_owned = 1;
            }
        }
    }

    fn typeobj(&self) -> Bound<'py, PyType> {
        // SAFETY: a type that the object owns.
        unsafe {
            Bound::from_borrowed_ptr(self.py(), (*self.as_descr_ptr()).typeobj.cast())
                .cast_into_unchecked()
        }
    }
}

/// A tuple of `dtype` objects.
pub fn to_tuple<'py>(py: Python<'py>, dtypes: &[DType]) -> PyResult<Bound<'py, PyTuple>> {
    PyTuple::new(py, dtypes.iter().map(|d| PyDescr::from_dtype(py, d)))
}

// A native DType calls the base tp_new directly, often with NULL args.
// The regular Python argument tuple trampoline cannot handle that convention.
unsafe extern "C" fn dtype_new(
    cls: *mut ffi::PyTypeObject,
    args: *mut ffi::PyObject,
    kwargs: *mut ffi::PyObject,
) -> *mut ffi::PyObject {
    // SAFETY: CPython supplied a ready subtype, or a registered native
    // constructor is asking for the common descriptor prefix.
    unsafe {
        if cls != DESCR_TYPE.as_ptr() && modern::external(cls) {
            let meta = cls.cast::<DTypeMetaObject>();
            let obj = (*cls).tp_alloc.expect("ready DType")(cls, 0).cast::<DescrObject>();
            if !obj.is_null() {
                (*obj).typeobj = (*meta).scalar_type;
                ffi::Py_XINCREF((*obj).typeobj.cast());
                (*obj).type_num = -1;
                (*obj).flags = 0x60;
                (*obj).byteorder = b'|';
                (*obj).elsize = -1;
                (*obj).hash = -1;
            }
            return obj.cast();
        }
        let new = slot!(new construct::dtype_new);
        new(cls, args, kwargs)
    }
}

unsafe fn dealloc(_py: Python<'_>, ptr: *mut ffi::PyObject) {
    // SAFETY: the last reference is gone; everything the object owns is
    // released exactly once.
    unsafe {
        let obj = ptr.cast::<DescrObject>();
        if modern::external(ffi::Py_TYPE(ptr)) {
            ffi::Py_XDECREF((*obj).typeobj.cast());
            ffi::Py_XDECREF((*obj).metadata);
            (*ffi::Py_TYPE(ptr)).tp_free.expect("types have tp_free")(ptr.cast());
            return;
        }
        DescrObject::detach_host(obj);
        ffi::Py_XDECREF((*obj).typeobj.cast());
        ffi::Py_XDECREF((*obj).metadata);
        for part in DescrObject::take_details(obj) {
            ffi::Py_XDECREF(part);
        }
        ManuallyDrop::drop(&mut (*obj).inner);
        let free = (*ffi::Py_TYPE(ptr)).tp_free.expect("types have tp_free");
        free(ptr.cast());
    }
}

/// The kind of a member that is `None` if there is no object, for abstract classes and
/// user-defined dtypes without a type. With its successor, that would be an `AttributeError`.
#[allow(deprecated)]
const OBJECT_OR_NONE: c_int = ffi::_Py_T_OBJECT;

/// Creates the metaclass, `np.dtype` and the concrete classes with their
/// singletons. The scalar types must exist already.
pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once per process; slots match the struct layouts.
    unsafe {
        DTYPE_META.ready(
            py,
            qualified!("._DTypeMeta"),
            size_of::<DTypeMetaObject>(),
            |t| {
                t.tp_base = &raw mut ffi::PyType_Type;
                t.tp_doc = docs::DTYPE_META.as_ptr();
                t.tp_new = Some(slot!(new meta::new));
                t.tp_getset = getset!(PyType {
                    "_abstract" => meta::is_abstract;
                    "_legacy" => meta::is_legacy;
                    "_parametric" => meta::is_parametric;
                    "_is_numeric" => meta::is_numeric;
                });
                t.tp_members = leak_table([
                    ffi::PyMemberDef {
                        name: c"type".as_ptr(),
                        type_code: OBJECT_OR_NONE,
                        offset: offset_of!(DTypeMetaObject, scalar_type) as isize,
                        flags: ffi::Py_READONLY,
                        doc: c"scalar type corresponding to the DType.".as_ptr(),
                    },
                    std::mem::zeroed(),
                ]);
            },
        )?;
        DESCR_TYPE.ready(
            py,
            qualified!(".dtype"),
            offset_of!(DescrObject, details),
            |t| {
                t.ob_base.ob_base.ob_type = DTYPE_META.as_ptr();
                t.tp_flags |= ffi::Py_TPFLAGS_BASETYPE;
                t.tp_dealloc = Some(slot!(dealloc dealloc));
                t.tp_new = Some(dtype_new);
                t.tp_repr = Some(slot!(unary PyDescr, methods::repr));
                t.tp_str = Some(slot!(unary PyDescr, methods::str));
                t.tp_hash = Some(slot!(hash PyDescr, methods::hash));
                t.tp_richcompare = Some(slot!(richcompare PyDescr, methods::richcompare));
                let methods = methods!(PyDescr {} positional {
                "__reduce__" => methods::reduce,
                "__setstate__" => methods::setstate,
                "newbyteorder" => methods::newbyteorder,
            } class { "__class_getitem__" => methods::class_getitem });
                t.tp_methods = document(methods, docs::DTYPE);
                let member = |name: &'static CStr, type_code, offset: usize| ffi::PyMemberDef {
                    name: name.as_ptr(),
                    type_code,
                    offset: offset as isize,
                    flags: ffi::Py_READONLY,
                    doc: std::ptr::null(),
                };
                t.tp_members = leak_table([
                    member(c"type", OBJECT_OR_NONE, offset_of!(DescrObject, typeobj)),
                    member(c"kind", ffi::Py_T_CHAR, offset_of!(DescrObject, kind)),
                    member(c"char", ffi::Py_T_CHAR, offset_of!(DescrObject, type_char)),
                    member(c"num", ffi::Py_T_INT, offset_of!(DescrObject, type_num)),
                    member(
                        c"byteorder",
                        ffi::Py_T_CHAR,
                        offset_of!(DescrObject, byteorder),
                    ),
                    member(
                        c"itemsize",
                        ffi::Py_T_PYSSIZET,
                        offset_of!(DescrObject, elsize),
                    ),
                    member(
                        c"alignment",
                        ffi::Py_T_PYSSIZET,
                        offset_of!(DescrObject, alignment),
                    ),
                    member(
                        c"flags",
                        ffi::Py_T_ULONGLONG,
                        offset_of!(DescrObject, flags),
                    ),
                    std::mem::zeroed(),
                ]);
                t.tp_getset = getset!(PyDescr {
                    "subdtype" => methods::subdtype;
                    "descr" => methods::descr;
                    "str" => methods::typestr;
                    "name" => methods::name;
                    "base" => methods::base;
                    "shape" => methods::shape;
                    "ndim" => methods::ndim;
                    "isbuiltin" => methods::isbuiltin;
                    "isnative" => methods::isnative;
                    "isalignedstruct" => methods::isalignedstruct;
                    "fields" => methods::fields;
                    "metadata" => methods::metadata;
                    "names" => methods::names, set methods::set_names;
                    "hasobject" => methods::hasobject;
                });
                t.tp_as_number = leak_table([ffi::PyNumberMethods {
                    nb_bool: Some(slot!(truth PyDescr, methods::truth)),
                    ..std::mem::zeroed()
                }]);
                t.tp_as_sequence = leak_table([ffi::PySequenceMethods {
                    sq_length: Some(slot!(len PyDescr, methods::len)),
                    sq_repeat: Some(slot!(item PyDescr, methods::repeat)),
                    ..std::mem::zeroed()
                }]);
                t.tp_as_mapping = leak_table([ffi::PyMappingMethods {
                    mp_length: Some(slot!(len PyDescr, methods::len)),
                    mp_subscript: Some(slot!(subscript PyDescr, methods::subscript)),
                    ..std::mem::zeroed()
                }]);
            },
        )?;
        (*DESCR_TYPE.as_struct_ptr()).type_num = -1;
        (*DESCR_TYPE.as_struct_ptr()).flags = DT_ABSTRACT;

        let names = [
            qualified!(".dtypes._IntegerAbstractDType"),
            qualified!(".dtypes._FloatAbstractDType"),
            qualified!(".dtypes._ComplexAbstractDType"),
        ];
        for (class, name) in ABSTRACT_CLASSES.iter().zip(names) {
            ready_class(
                py,
                class,
                None,
                name,
                DESCR_TYPE.as_ptr(),
                DT_ABSTRACT,
                |_| {},
            )?;
        }
        let names = [
            (
                qualified!(".dtypes._PyLongDType"),
                &raw mut ffi::PyLong_Type,
            ),
            (
                qualified!(".dtypes._PyFloatDType"),
                &raw mut ffi::PyFloat_Type,
            ),
            (
                qualified!(".dtypes._PyComplexDType"),
                &raw mut ffi::PyComplex_Type,
            ),
        ];
        let own = [
            DTypeClass::PyInt,
            DTypeClass::PyFloat,
            DTypeClass::PyComplex,
        ];
        for (i, (class, (name, scalar_type))) in PYTHON_CLASSES.iter().zip(names).enumerate() {
            let base = ABSTRACT_CLASSES[i].as_ptr();
            ready_class(py, class, Some(own[i]), name, base, 0, |_| {})?;
            (*class.as_struct_ptr()).scalar_type = scalar_type;
        }
        for (i, &num) in TypeNum::ALL.iter().enumerate() {
            let class = &CLASSES[i];
            let name = format!("{}.dtypes.{}\0", package!(), DTypeClass::Num(num));
            let name: &'static str = Box::leak(name.into_boxed_str());
            let base = match num {
                _ if num.is_integer() => ABSTRACT_CLASSES[0].as_ptr(),
                _ if num.is_float() => ABSTRACT_CLASSES[1].as_ptr(),
                _ if num.is_complex() => ABSTRACT_CLASSES[2].as_ptr(),
                _ => DESCR_TYPE.as_ptr(),
            };
            let mut flags = if num == TypeNum::VString {
                0
            } else {
                DT_LEGACY
            };
            if num.is_flexible() || num.is_datetime() || num == TypeNum::VString {
                flags |= DT_PARAMETRIC;
            }
            if num.is_number() || num.is_bool() {
                flags |= DT_NUMERIC;
            }
            let name = name.as_ptr().cast::<c_char>();
            ready_class(
                py,
                class,
                Some(DTypeClass::Num(num)),
                name,
                base,
                flags,
                |t| {
                    if num == TypeNum::VString {
                        let attributes = getset!(PyDescr {
                            "na_object" => methods::na_object, set slots::readonly;
                            "coerce" => methods::coerce, set slots::readonly;
                        });
                        t.tp_getset = document_attributes(attributes, docs::STRING_DTYPE);
                        let methods = methods!(PyDescr {} none {
                            "__reduce__" => methods::reduce_string_dtype,
                        });
                        t.tp_methods = document(methods, docs::STRING_DTYPE_METHODS);
                    }
                },
            )?;
            let meta = class.as_struct_ptr();
            (*meta).type_num = num.number();
            (*meta).scalar_type = scalar::type_for(num);
            if num != TypeNum::VString {
                (*meta).singleton = PyDescr::builtin(py, num).into_ptr().cast();
            }
        }
    }
    Ok(())
}

/// Creates a class of dtypes. `own` is its name in the engine, unless it is abstract, and `fill`
/// sets additional slots.
///
/// # Safety
/// Has to be called once for every class, with a ready base and a name that lives forever.
unsafe fn ready_class(
    py: Python<'_>,
    class: &'static StaticType<DTypeMetaObject>,
    own: Option<DTypeClass>,
    name: *const c_char,
    base: *mut ffi::PyTypeObject,
    flags: u64,
    fill: impl FnOnce(&mut ffi::PyTypeObject),
) -> PyResult<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        class.ready(py, name, size_of::<DescrObject>(), |t| {
            t.ob_base.ob_base.ob_type = DTYPE_META.as_ptr();
            t.tp_base = base;
            t.tp_new = Some(slot!(new construct::class_new));
            fill(t);
        })?;
        let meta = class.as_struct_ptr();
        (*meta).type_num = -1;
        (*meta).flags = flags;
        if let Some(own) = own {
            (*meta).class = Box::leak(Box::new(own));
        }
    }
    Ok(())
}

/// `np.dtype('c')`: single bytes for which strings are sequences.
pub fn is_char(dtype: &DType) -> bool {
    HostData::of(dtype).is_some_and(|host| host.is_char)
}

/// Whether a class is one of `ctypes`' types.
pub fn is_ctypes_type(ty: &Bound<'_, PyType>) -> PyResult<bool> {
    imported!(ty.py(), "._core._internal", "npy_ctypes_check")?
        .call1((ty,))?
        .is_truthy()
}
