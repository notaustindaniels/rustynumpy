//! Types: how they are made ([`TypeBuilder`], [`StaticType`]) and the memory of their instances
//! ([`Instance`], [`Payload`]).
//!
//! NumPy's types are C structures filled in at compile time. Ours are made with
//! `PyType_FromMetaclass` when the module that needs them starts, and look the same from Python:
//! they are immutable, their `__module__` is the one in the name, and `add_docstring` works.

use std::any::TypeId;
use std::ffi::{CStr, c_int, c_uint, c_ulong, c_void};
use std::mem::offset_of;
use std::ptr;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Mutex, MutexGuard};

use pyo3::exceptions::{PyRuntimeError, PySystemError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyString, PyType};

use super::call::{self, Args, Object, ffi_call_unraisable};
use super::defs::{Member, Method, Property, Slot};

/// Describes a type. The name includes the module: `numpy.ndarray`.
pub struct TypeBuilder<'a, 'py> {
    name: &'static CStr,
    doc: Option<&'static CStr>,
    flags: c_ulong,
    basicsize: usize,
    itemsize: usize,
    /// The size of the head and the type of the payload, for `instances_of`.
    layout: Option<(usize, TypeId)>,
    bases: Vec<Bound<'py, PyType>>,
    metaclass: Option<Bound<'py, PyType>>,
    slots: Vec<ffi::PyType_Slot>,
    methods: Vec<&'a [Method]>,
    properties: Vec<&'a [Property]>,
    members: Vec<&'a [Member]>,
    weakref_offset: Option<usize>,
    dict_offset: Option<usize>,
    vectorcall_offset: Option<usize>,
    vectorcall: Option<ffi::vectorcallfunc>,
    attributes: Vec<(&'static str, Object<'py>)>,
}

impl<'a, 'py> TypeBuilder<'a, 'py> {
    /// A final, immutable type derived from `object`.
    pub fn new(name: &'static CStr) -> Self {
        TypeBuilder {
            name,
            doc: None,
            flags: ffi::Py_TPFLAGS_DEFAULT | ffi::Py_TPFLAGS_IMMUTABLETYPE,
            basicsize: 0,
            itemsize: 0,
            layout: None,
            bases: Vec::new(),
            metaclass: None,
            slots: Vec::new(),
            methods: Vec::new(),
            properties: Vec::new(),
            members: Vec::new(),
            weakref_offset: None,
            dict_offset: None,
            vectorcall_offset: None,
            vectorcall: None,
            attributes: Vec::new(),
        }
    }

    /// Without this the docstring is `None` and can be set once with `add_docstring`.
    pub fn doc(mut self, doc: &'static CStr) -> Self {
        self.doc = Some(doc);
        self
    }
    /// Python code may derive from the type.
    pub fn subclassable(self) -> Self {
        self.flags(ffi::Py_TPFLAGS_BASETYPE)
    }
    /// `cannot create 'X' instances`: for types with `tp_new == NULL` in NumPy.
    pub fn not_instantiable(self) -> Self {
        self.flags(ffi::Py_TPFLAGS_DISALLOW_INSTANTIATION)
    }
    /// Add flags (`ffi::Py_TPFLAGS_SEQUENCE` and so on).
    pub fn flags(mut self, flags: c_ulong) -> Self {
        self.flags |= flags;
        self
    }
    /// Python code may set attributes of the type.
    pub fn mutable(mut self) -> Self {
        self.flags &= !ffi::Py_TPFLAGS_IMMUTABLETYPE;
        self
    }
    /// Size of the instances in bytes; 0 (the default) means that of the first base.
    pub fn size(mut self, basicsize: usize, itemsize: usize) -> Self {
        (self.basicsize, self.itemsize) = (basicsize, itemsize);
        self
    }
    /// Instances are `Instance<T>`: sets the size, deallocation, and what `T` says about weak
    /// references, the dictionary, vectorcalls and garbage collection.
    ///
    /// Not for types whose instances are themselves types: give those a `size` only.
    pub fn instances_of<T: Payload>(mut self) -> Self {
        const { assert!(align_of::<Instance<T>>() <= 16, "Python aligns objects to 16 bytes") };
        self.basicsize = size_of::<Instance<T>>();
        self.layout = Some((size_of::<T::Head>(), TypeId::of::<T>()));
        let data = offset_of!(Instance<T>, data);
        self.weakref_offset = T::WEAKREFS.map(|o| data + o);
        self.dict_offset = T::DICT.map(|o| data + o);
        self.vectorcall_offset = T::VECTORCALL.map(|o| data + o);
        self = self.raw_slot(ffi::Py_tp_dealloc, dealloc::<T> as *mut c_void);
        if T::GC {
            self.flags |= ffi::Py_TPFLAGS_HAVE_GC;
            self = self
                .raw_slot(ffi::Py_tp_traverse, traverse::<T> as *mut c_void)
                .raw_slot(ffi::Py_tp_clear, clear::<T> as *mut c_void);
        }
        self
    }
    /// Add a base. Without any it is `object`.
    pub fn base(mut self, base: &Bound<'py, PyType>) -> Self {
        self.bases.push(base.clone());
        self
    }
    /// The type of the type. By default the metaclass of the first base.
    pub fn metaclass(mut self, metaclass: &Bound<'py, PyType>) -> Self {
        self.metaclass = Some(metaclass.clone());
        self
    }
    pub fn slots(mut self, slots: &[Slot]) -> Self {
        for s in slots {
            self = self.raw_slot(s.id, s.function);
        }
        self
    }
    fn raw_slot(mut self, slot: c_int, pfunc: *mut c_void) -> Self {
        self.slots.push(ffi::PyType_Slot { slot, pfunc });
        self
    }
    pub fn methods(mut self, methods: &'a [Method]) -> Self {
        self.methods.push(methods);
        self
    }
    pub fn properties(mut self, properties: &'a [Property]) -> Self {
        self.properties.push(properties);
        self
    }
    pub fn members(mut self, members: &'a [Member]) -> Self {
        self.members.push(members);
        self
    }
    /// Put an object into the `__dict__` of the type.
    pub fn attribute(mut self, name: &'static str, value: Object<'py>) -> Self {
        self.attributes.push((name, value));
        self
    }
    /// The function that runs for `Type(...)` instead of `tp_new` and `tp_init`. Give the type a
    /// `tp_new` as well: that is what subclasses use.
    pub fn vectorcall<F>(mut self, function: F) -> Self
    where
        F: for<'b, 'p> Fn(&'b Object<'p>, Args<'b, 'p>) -> PyResult<Object<'p>> + Copy,
    {
        let _ = function;
        self.vectorcall = Some(call::vectorcall::<F>);
        self
    }

    /// Make the type.
    pub fn build(mut self, py: Python<'py>) -> PyResult<Bound<'py, PyType>> {
        // The descriptors keep pointers to the definitions, and `add_docstring` writes to them.
        // Types live as long as the process, so the copies made here are never freed.
        let methods: Vec<_> = self.methods.iter().copied().flatten().map(Method::raw).collect();
        if !methods.is_empty() {
            let table = leak(methods, ffi::PyMethodDef::zeroed());
            self = self.raw_slot(ffi::Py_tp_methods, table as *mut c_void);
        }
        let props: Vec<_> = self.properties.iter().copied().flatten().map(Property::raw).collect();
        if !props.is_empty() {
            let table = leak(props, ffi::PyGetSetDef::default());
            self = self.raw_slot(ffi::Py_tp_getset, table as *mut c_void);
        }
        let members: Vec<_> = self.members.iter().copied().flatten().map(Member::raw).collect();
        if !members.is_empty() {
            let table = leak(members, ffi::PyMemberDef::default());
            self = self.raw_slot(ffi::Py_tp_members, table as *mut c_void);
        }
        if let Some(doc) = self.doc {
            self = self.raw_slot(ffi::Py_tp_doc, doc.as_ptr() as *mut c_void);
        }
        self.slots.push(ffi::PyType_Slot::default());
        if let Some((head, payload)) = self.layout {
            for base in &self.bases {
                // SAFETY: a type that is ready.
                let size = unsafe { (*base.as_type_ptr()).tp_basicsize } as usize;
                // The payload must not lie on top of anything but the same payload.
                if size > head && payload_of(base) != Some(payload) {
                    return Err(PySystemError::new_err(format!(
                        "the instances of {:?} have no room for those of {base}",
                        self.name
                    )));
                }
            }
        }

        let mut spec = ffi::PyType_Spec {
            name: self.name.as_ptr(),
            basicsize: self.basicsize as c_int,
            itemsize: self.itemsize as c_int,
            flags: self.flags as c_uint,
            slots: self.slots.as_mut_ptr(),
        };
        let bases = if self.bases.is_empty() {
            None
        } else {
            Some(pyo3::types::PyTuple::new(py, &self.bases)?)
        };
        let metaclass = self
            .metaclass
            .or_else(|| self.bases.first().map(|b| b.as_any().get_type()))
            .unwrap_or_else(|| py.get_type::<PyType>());
        // SAFETY: `spec` and everything it points to are valid; the metaclass is a type and its
        // `tp_new` is only changed while this thread holds the GIL.
        unsafe {
            let meta = metaclass.as_type_ptr();
            // Python refuses metaclasses with a `tp_new` of their own, because it does not call
            // it. Those of `_DTypeMeta` and the like only exist to raise an error.
            let meta_new = (*meta).tp_new;
            (*meta).tp_new = ffi::PyType_Type.tp_new;
            // `numpy.flexible` cannot be derived from in Python, but `numpy.character` does.
            let closed: Vec<_> = self
                .bases
                .iter()
                .map(|base| base.as_type_ptr())
                .filter(|base| ffi::PyType_HasFeature(*base, ffi::Py_TPFLAGS_BASETYPE) == 0)
                .collect();
            closed.iter().for_each(|base| add_flags(*base, ffi::Py_TPFLAGS_BASETYPE));
            let made = ffi::PyType_FromMetaclass(
                meta,
                ptr::null_mut(),
                &mut spec,
                bases.as_ref().map_or(ptr::null_mut(), |b| b.as_ptr()),
            );
            (*meta).tp_new = meta_new;
            closed.iter().for_each(|base| remove_flags(*base, ffi::Py_TPFLAGS_BASETYPE));
            let made = Bound::from_owned_ptr_or_err(py, made)?.cast_into_unchecked::<PyType>();
            // Not through special members, which would show up in the type's `__dict__`.
            let raw = made.as_type_ptr();
            if let Some(offset) = self.weakref_offset {
                (*raw).tp_weaklistoffset = offset as isize;
            }
            if let Some(offset) = self.dict_offset {
                (*raw).tp_dictoffset = offset as isize;
            }
            if let Some(offset) = self.vectorcall_offset {
                (*raw).tp_vectorcall_offset = offset as isize;
                add_flags(raw, ffi::Py_TPFLAGS_HAVE_VECTORCALL);
            }
            if let Some(function) = self.vectorcall {
                (*raw).tp_vectorcall = Some(function);
            }
            if !self.attributes.is_empty() {
                let dict = Bound::from_borrowed_ptr_or_err(py, (*raw).tp_dict)?;
                for (name, value) in &self.attributes {
                    dict.set_item(PyString::intern(py, name), value)?;
                }
            }
            ffi::PyType_Modified(raw);
            if let Some((_, payload)) = self.layout {
                payloads().push((raw as usize, payload));
            }
            Ok(made)
        }
    }
}

/// The types made with `instances_of`, by address, and what their instances hold.
fn payloads() -> MutexGuard<'static, Vec<(usize, TypeId)>> {
    static PAYLOADS: Mutex<Vec<(usize, TypeId)>> = Mutex::new(Vec::new());
    PAYLOADS.lock().unwrap_or_else(|e| e.into_inner())
}

fn payload_of(ty: &Bound<'_, PyType>) -> Option<TypeId> {
    let address = ty.as_type_ptr() as usize;
    // The last one, should a type have gone away and another one got its memory.
    payloads().iter().rev().find(|(made, _)| *made == address).map(|(_, payload)| *payload)
}

/// A copy of `items` and an end marker that lives forever.
fn leak<T>(mut items: Vec<T>, end: T) -> *mut T {
    items.push(end);
    Box::leak(items.into_boxed_slice()).as_mut_ptr()
}

#[cfg(not(Py_GIL_DISABLED))]
unsafe fn add_flags(ty: *mut ffi::PyTypeObject, flags: c_ulong) {
    unsafe { (*ty).tp_flags |= flags };
}
#[cfg(Py_GIL_DISABLED)]
unsafe fn add_flags(ty: *mut ffi::PyTypeObject, flags: c_ulong) {
    unsafe { (*ty).tp_flags.fetch_or(flags as _, Ordering::Relaxed) };
}

#[cfg(not(Py_GIL_DISABLED))]
unsafe fn remove_flags(ty: *mut ffi::PyTypeObject, flags: c_ulong) {
    unsafe { (*ty).tp_flags &= !flags };
}
#[cfg(Py_GIL_DISABLED)]
unsafe fn remove_flags(ty: *mut ffi::PyTypeObject, flags: c_ulong) {
    unsafe { (*ty).tp_flags.fetch_and(!(flags as _), Ordering::Relaxed) };
}

/// A type of the extension: made on first use, then kept for the life of the process.
///
/// ```ignore
/// pub static NDARRAY: StaticType = StaticType::new(|py| {
///     TypeBuilder::new(c"numpy.ndarray").instances_of::<Array>().slots(SLOTS).build(py)
/// });
/// ```
pub struct StaticType {
    made: AtomicPtr<ffi::PyTypeObject>,
    build: for<'py> fn(Python<'py>) -> PyResult<Bound<'py, PyType>>,
}

impl StaticType {
    pub const fn new(build: for<'py> fn(Python<'py>) -> PyResult<Bound<'py, PyType>>) -> Self {
        StaticType { made: AtomicPtr::new(ptr::null_mut()), build }
    }

    /// The type. `build` runs at the first call; an error is returned and the next call tries again.
    pub fn get<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyType>> {
        let made = self.as_ptr();
        if !made.is_null() {
            // SAFETY: a type that lives forever.
            return Ok(unsafe { PyType::from_borrowed_type_ptr(py, made) });
        }
        let ty = (self.build)(py)?;
        // Building may have run Python code that asked for the same type.
        let kept = self.made.compare_exchange(
            ptr::null_mut(),
            ty.as_type_ptr(),
            Ordering::AcqRel,
            Ordering::Acquire,
        );
        match kept {
            Ok(_) => {
                // `made` owns a reference that is never given back.
                let _ = ty.clone().into_ptr();
                Ok(ty)
            }
            Err(other) => Ok(unsafe { PyType::from_borrowed_type_ptr(py, other) }),
        }
    }

    /// The type, or null before the first [`StaticType::get`].
    #[inline]
    pub fn as_ptr(&self) -> *mut ffi::PyTypeObject {
        self.made.load(Ordering::Acquire)
    }
    /// `type(object) is Type`
    #[inline]
    pub fn is_exact(&self, object: &Object<'_>) -> bool {
        // SAFETY: every object has a type.
        unsafe { ffi::Py_TYPE(object.as_ptr()) == self.as_ptr() }
    }
    /// `isinstance(object, Type)`, without asking `__instancecheck__` or `__class__`.
    #[inline]
    pub fn is_instance(&self, object: &Object<'_>) -> bool {
        let ty = self.as_ptr();
        // SAFETY: `ty` is a type if it is not null.
        unsafe {
            ffi::Py_TYPE(object.as_ptr()) == ty
                || (!ty.is_null() && ffi::PyType_IsSubtype(ffi::Py_TYPE(object.as_ptr()), ty) != 0)
        }
    }
}

/// The Rust value inside of the instances of a type.
///
/// # Safety
/// `CLASS` must be built with `instances_of::<Self>()` (or a type with the same layout), and the
/// offsets must be those of fields of `Self` with the type that is named.
pub unsafe trait Payload: Sized + 'static {
    /// The start of the object: `ffi::PyObject`, `ffi::PyVarObject`, or the C structure of the
    /// Python type it derives from.
    type Head: 'static;
    /// The type whose instances hold this value.
    const CLASS: &'static StaticType;
    /// Offset of a `*mut ffi::PyObject`, null at first: instances can be referenced weakly.
    const WEAKREFS: Option<usize> = None;
    /// Offset of a `*mut ffi::PyObject`, null at first: instances have a `__dict__`.
    const DICT: Option<usize> = None;
    /// Offset of an `Option<ffi::vectorcallfunc>` (see [`call::vectorcall`]): calls use it. The
    /// type needs a `tp_call`, usually [`vectorcall_call`].
    const VECTORCALL: Option<usize> = None;
    /// Instances take part in garbage collection; implement `traverse` and `clear`.
    const GC: bool = false;

    /// Show every object that this value owns to the collector.
    fn traverse(&self, visit: &mut Visit) {
        let _ = visit;
    }
    /// Drop the references that can be part of a cycle.
    fn clear(&self) {}
}

/// `tp_call` of types with [`Payload::VECTORCALL`].
pub const fn vectorcall_call() -> Slot {
    // SAFETY: the signature is that of `tp_call`.
    unsafe { Slot::raw(ffi::Py_tp_call, ffi::PyVectorcall_Call as *mut c_void) }
}

/// The memory of an instance.
#[repr(C)]
pub struct Instance<T: Payload> {
    head: T::Head,
    data: T,
}

impl<T: Payload> Instance<T> {
    /// Offset of the payload in the object, for [`Member`].
    pub const DATA: usize = offset_of!(Instance<T>, data);
}

/// Make an instance of `T::CLASS` or, with `cls`, of a subclass (what `tp_new` receives).
#[inline(always)]
pub fn new_instance<'py, T: Payload>(
    py: Python<'py>,
    cls: Option<&Bound<'py, PyType>>,
    data: T,
) -> PyResult<Object<'py>> {
    let class = T::CLASS.get(py)?;
    let ty = match cls {
        Some(cls) => {
            assert!(cls.is(&class) || is_subtype(cls, &class), "not a subclass");
            cls.as_type_ptr()
        }
        None => class.as_type_ptr(),
    };
    // SAFETY: `ty` has room for an `Instance<T>`; `tp_alloc` zeroes the memory and cannot run
    // Python code after making the object known to the collector.
    unsafe {
        let Some(alloc) = (*ty).tp_alloc else {
            return Err(PyRuntimeError::new_err("the type cannot be instantiated"));
        };
        let object = alloc(ty, 0);
        let object = Bound::from_owned_ptr_or_err(py, object)?;
        (&raw mut (*(object.as_ptr() as *mut Instance<T>)).data).write(data);
        Ok(object)
    }
}

fn is_subtype(a: &Bound<'_, PyType>, b: &Bound<'_, PyType>) -> bool {
    // SAFETY: both are types.
    unsafe { ffi::PyType_IsSubtype(a.as_type_ptr(), b.as_type_ptr()) != 0 }
}

/// The payload of `object` if it is an instance of `T::CLASS`.
#[inline]
pub fn data<'a, T: Payload>(object: &'a Object<'_>) -> Option<&'a T> {
    if T::CLASS.is_instance(object) {
        // SAFETY: just checked.
        Some(unsafe { data_unchecked(object) })
    } else {
        None
    }
}

/// The payload of `object`.
///
/// # Safety
/// `object` must be an instance of `T::CLASS`, as the `self` of its methods is.
#[inline]
pub unsafe fn data_unchecked<'a, T: Payload>(object: &'a Object<'_>) -> &'a T {
    unsafe { &(*(object.as_ptr() as *const Instance<T>)).data }
}

/// `tp_dealloc` for instances with a payload.
///
/// # Safety
/// To be called by Python only.
unsafe extern "C" fn dealloc<T: Payload>(slf: *mut ffi::PyObject) {
    unsafe {
        ffi_call_unraisable(|_| {
            let ty = ffi::Py_TYPE(slf);
            if T::GC {
                ffi::PyObject_GC_UnTrack(slf as *mut c_void);
            }
            let data = &raw mut (*(slf as *mut Instance<T>)).data;
            if let Some(offset) = T::WEAKREFS
                && !(*data.byte_add(offset).cast::<*mut ffi::PyObject>()).is_null()
            {
                ffi::PyObject_ClearWeakRefs(slf);
            }
            if let Some(offset) = T::DICT {
                let slot = data.byte_add(offset).cast::<*mut ffi::PyObject>();
                let dict = slot.replace(ptr::null_mut());
                ffi::Py_XDECREF(dict);
            }
            ptr::drop_in_place(data);
            if let Some(free) = (*ty).tp_free {
                free(slf as *mut c_void);
            }
            // Instances of heap types own a reference to their type.
            ffi::Py_DECREF(ty as *mut ffi::PyObject);
            Ok(())
        })
    }
}

/// The collector's visitor.
pub struct Visit {
    visit: ffi::visitproc,
    arg: *mut c_void,
    result: c_int,
}

impl Visit {
    /// # Safety
    /// The pointer must be null or an object that the visited value owns.
    pub unsafe fn raw(&mut self, object: *mut ffi::PyObject) {
        if self.result == 0 && !object.is_null() {
            self.result = unsafe { (self.visit)(object, self.arg) };
        }
    }
    pub fn object<T>(&mut self, object: &Py<T>) {
        // SAFETY: a live object.
        unsafe { self.raw(object.as_ptr()) }
    }
}

unsafe extern "C" fn traverse<T: Payload>(
    slf: *mut ffi::PyObject,
    visit: ffi::visitproc,
    arg: *mut c_void,
) -> c_int {
    // SAFETY: the collector passes a live instance. Nothing here touches reference counts, and a
    // panic aborts, as unwinding through C would.
    unsafe {
        let mut visit = Visit { visit, arg, result: 0 };
        visit.raw(ffi::Py_TYPE(slf) as *mut ffi::PyObject);
        let data = &raw const (*(slf as *const Instance<T>)).data;
        if let Some(offset) = T::DICT {
            visit.raw(*data.byte_add(offset).cast::<*mut ffi::PyObject>());
        }
        (*data).traverse(&mut visit);
        visit.result
    }
}

unsafe extern "C" fn clear<T: Payload>(slf: *mut ffi::PyObject) -> c_int {
    unsafe {
        ffi_call_unraisable(|_| {
            let data = &raw mut (*(slf as *mut Instance<T>)).data;
            if let Some(offset) = T::DICT {
                let slot = data.byte_add(offset).cast::<*mut ffi::PyObject>();
                ffi::Py_XDECREF(slot.replace(ptr::null_mut()));
            }
            (*data).clear();
            Ok(())
        });
    }
    0
}
