//! Public DTypeMeta specifications. Native descriptor instances may have
//! arbitrary data following PyArray_Descr. Keep the Rust parameters outside
//! those objects and own the exact native instance for the life of an array.

use super::elements::ArrFuncs;
use super::*;
use crate::descr::user::{Hooks, is_python_scalar};
use crate::descr::{DT_LEGACY, DT_NUMERIC, DT_PARAMETRIC, DTypeMetaObject};
use crate::support::{CALLS, StaticType, foreign};
use pyo3::exceptions::PyRuntimeError;
use rustynumpy_core::dtype::user::{self, HostFunctions, Layout, Resolved, UserClass, UserType};
use rustynumpy_core::dtype::{ByteOrder, ItemFlags};
use rustynumpy_core::transfer::{LoopFlags, Transfer};
use rustynumpy_core::ufunc::{ArrayMethod, LoopRequest};
use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

#[repr(C)]
pub(super) struct Spec {
    scalar: *mut ffi::PyTypeObject,
    flags: c_int,
    casts: *const *const methods::Spec,
    slots: *const ffi::PyType_Slot,
    base: *mut ffi::PyTypeObject,
}

type Unary = unsafe extern "C" fn(Object) -> Object;
type Binary = unsafe extern "C" fn(Object, Object) -> Object;
type IsKnown = unsafe extern "C" fn(Object, *mut ffi::PyTypeObject) -> c_int;
type Get = unsafe extern "C" fn(Object, *const u8) -> Object;
type Set = unsafe extern "C" fn(Object, Object, *mut u8) -> c_int;
type Constant = unsafe extern "C" fn(Object, c_int, Ptr) -> c_int;
type Traverse =
    unsafe extern "C" fn(Ptr, Object, *mut u8, isize, isize, *mut methods::Aux) -> c_int;
type GetTraverse = unsafe extern "C" fn(
    Ptr,
    Object,
    c_int,
    isize,
    *mut Option<Traverse>,
    *mut *mut methods::Aux,
    *mut u32,
) -> c_int;

#[derive(Default)]
struct Slots {
    discover: Option<Binary>,
    known: Option<IsKnown>,
    default: Option<Unary>,
    common_dtype: Option<Binary>,
    common_instance: Option<Binary>,
    canonical: Option<Unary>,
    set: Option<Set>,
    get: Option<Get>,
    clear: Option<GetTraverse>,
    fill_zero: Option<GetTraverse>,
    finalize: Option<Unary>,
    constant: Option<Constant>,
}

struct Registration {
    ty: &'static StaticType<DTypeMetaObject>,
    slots: Slots,
    flags: u64,
    own: OnceLock<UserType>,
    funcs: UnsafeCell<ArrFuncs>,
}

// SAFETY: the class and function pointers never move and stay valid forever.
// Only registration under the GIL changes the legacy table. Other threads
// can access the immutable native callback pointers.
unsafe impl Sync for Registration {}
unsafe impl Send for Registration {}

static ANY: AtomicBool = AtomicBool::new(false);
static REGISTRY: LazyLock<RwLock<HashMap<usize, &'static Registration>>> =
    LazyLock::new(|| RwLock::new(HashMap::new()));

#[inline]
fn find(ty: *mut ffi::PyTypeObject) -> Option<&'static Registration> {
    if !ANY.load(Ordering::Acquire) {
        return None;
    }
    REGISTRY
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&(ty as usize))
        .copied()
}

fn registration(own: UserType) -> Option<&'static Registration> {
    find(Hooks::of(own).class.as_ptr())
}

pub(crate) fn external(ty: *mut ffi::PyTypeObject) -> bool {
    find(ty).is_some_and(|r| r.flags & DT_LEGACY == 0)
}

pub(super) fn table(ty: *mut ffi::PyTypeObject) -> Option<*mut ArrFuncs> {
    Some(find(ty)?.funcs.get())
}

pub(crate) fn engine_dtype<'a>(d: &'a Descr<'_>) -> Option<&'a DType> {
    let r = find(d.get_type_ptr())?;
    if r.flags & DT_LEGACY != 0 {
        return None;
    }
    let own = r.own.get().expect("registered native dtype");
    let base = own.default_dtype();
    if base.host_slot().get() == d.as_ptr().cast() {
        return Some(base);
    }
    // SAFETY: the external subtype writes these fields before giving the
    // object to NumPy. Its registered loops support this instance layout.
    let instance = unsafe {
        let obj = d.as_descr_ptr();
        let size = (*obj).elsize;
        let align = (*obj).alignment.max(1);
        assert!(size > 0, "native DType did not set its element size");
        base.with_user_layout(Arc::new(d.clone().unbind()), size as usize, align as usize)
    };
    // SAFETY: the instance holds a strong reference to this exact descriptor.
    unsafe {
        instance.host_slot().set(d.as_ptr().cast());
    }
    // As for replace_dtype, callers may borrow during the current counted
    // call and must clone the DType for persistent state. In particular the
    // descriptor does not own a DType that itself owns the descriptor.
    let value = Box::new(instance);
    let ptr = &raw const *value;
    CALLS.release_later(value);
    // SAFETY: the allocation remains pinned through every active call.
    Some(unsafe { &*ptr })
}

pub(crate) fn original<'py>(py: Python<'py>, own: UserType, d: &DType) -> Option<Descr<'py>> {
    if registration(own)?.flags & DT_LEGACY != 0 {
        return None;
    }
    let instance = d.user_params()?.downcast_ref::<Py<PyDescr>>()?;
    Some(instance.bind(py).clone())
}

fn checked<'py>(py: Python<'py>, r: &Registration, ptr: Object) -> PyResult<Descr<'py>> {
    // SAFETY: a DType callback transfers ownership or raises an exception.
    let value = unsafe { Bound::from_owned_ptr_or_err(py, ptr) }?;
    if value.get_type_ptr() != r.ty.as_ptr() {
        return Err(PyTypeError::new_err(
            "DType callback returned a descriptor of the wrong class",
        ));
    }
    Ok(value.cast_into()?)
}

impl Registration {
    fn default<'py>(&self, py: Python<'py>) -> PyResult<Descr<'py>> {
        let ty = self.ty.as_ptr().cast();
        let ptr = match self.slots.default {
            // SAFETY: the API promises the callback accepts its class.
            Some(f) => unsafe { f(ty) },
            // SAFETY: a ready callable DType.
            None => unsafe { ffi::PyObject_CallNoArgs(ty) },
        };
        checked(py, self, ptr)
    }
}

pub(super) fn default_descr(py: Python<'_>, obj: Object) -> Option<PyResult<Descr<'_>>> {
    let r = find(obj.cast())?;
    if r.flags & DT_LEGACY != 0 {
        return None;
    }
    Some(r.default(py))
}

/// A finalizer can put per-array state in a fresh instance, but cannot
/// change the layout of a buffer that is already allocated.
pub(crate) fn finalize<'py>(d: &Descr<'py>) -> PyResult<Option<Descr<'py>>> {
    let Some(r) = find(d.get_type_ptr()) else {
        return Ok(None);
    };
    let Some(f) = r.slots.finalize else {
        return Ok(None);
    };
    // SAFETY: called once for owned storage with a live source descriptor.
    let value = checked(d.py(), r, unsafe { f(d.as_ptr()) })?;
    if d.dtype().itemsize() != value.dtype().itemsize()
        || d.dtype().alignment() != value.dtype().alignment()
    {
        return Err(PyValueError::new_err(
            "DType finalization changed the element layout",
        ));
    }
    Ok(Some(value))
}

pub(super) fn canonical(dtype: &DType) -> Result<DType, Error> {
    let Some(r) = dtype.user().and_then(registration) else {
        return Ok(dtype.to_native());
    };
    let Some(f) = r.slots.canonical else {
        return Ok(dtype.to_native());
    };
    Python::attach(|py| {
        let d = PyDescr::from_dtype(py, dtype);
        // SAFETY: the canonicalizer receives an instance of its own class.
        let result = checked(py, r, unsafe { f(d.as_ptr()) }).map_err(foreign)?;
        Ok(if result.is(&d) {
            dtype.clone()
        } else {
            result.dtype().clone()
        })
    })
}

pub(crate) fn finfo(descr: &Descr<'_>, info: &Obj<'_>) -> PyResult<bool> {
    let Some(f) = find(descr.get_type_ptr()).and_then(|r| r.slots.constant) else {
        return Ok(false);
    };
    let mut buf = vec![0u8; descr.dtype().itemsize().max(size_of::<isize>())];
    for (id, name) in [
        (4, "max"),
        (5, "min"),
        (9, "_radix"),
        (10, "eps"),
        (11, "smallest_normal"),
        (12, "smallest_subnormal"),
        (65536, "nmant"),
        (65537, "minexp"),
        (65538, "maxexp"),
        (65539, "precision"),
    ] {
        // SAFETY: writable storage for either an unaligned element or npy_intp.
        let ret = unsafe { f(descr.as_ptr(), id, buf.as_mut_ptr().cast()) };
        if ret < 0 {
            return Err(PyErr::fetch(descr.py()));
        }
        if ret == 0 {
            return Err(PyValueError::new_err(format!(
                "data type {} not compatible with finfo",
                descr.repr()?
            )));
        }
        if id >= 65536 {
            info.setattr(
                name,
                isize::from_ne_bytes(buf[..size_of::<isize>()].try_into().unwrap()),
            )?;
        } else {
            // SAFETY: the registered callback initialized an element of descr.
            let value = unsafe { scalar::api::from_memory(buf.as_ptr(), descr, None)? };
            info.setattr(name, value)?;
        }
    }
    Ok(true)
}

pub(crate) fn known(own: UserType, ty: *mut ffi::PyTypeObject) -> Option<bool> {
    let r = registration(own)?;
    let f = r.slots.known?;
    // SAFETY: both classes are alive for the discovery call.
    Some(unsafe { f(r.ty.as_ptr().cast(), ty) } > 0)
}

pub(crate) fn discover(own: UserType, obj: &Obj<'_>) -> Option<PyResult<DType>> {
    let r = registration(own)?;
    let f = r.slots.discover?;
    // SAFETY: a borrowed Python value and registered class.
    let ptr = unsafe { f(r.ty.as_ptr().cast(), obj.as_ptr()) };
    Some(checked(obj.py(), r, ptr).map(|d| d.dtype().clone()))
}

unsafe fn getitem<'py>(py: Python<'py>, dtype: &DType, ptr: *const u8) -> PyResult<Obj<'py>> {
    let d = PyDescr::from_dtype(py, dtype);
    let f = registration(dtype.user().unwrap())
        .unwrap()
        .slots
        .get
        .unwrap();
    // SAFETY: the caller supplies a readable element of this DType.
    unsafe { Bound::from_owned_ptr_or_err(py, f(d.as_ptr(), ptr)) }
}

unsafe fn setitem(dtype: &DType, value: &Obj<'_>, ptr: *mut u8) -> PyResult<()> {
    let py = value.py();
    let d = PyDescr::from_dtype(py, dtype);
    let f = registration(dtype.user().unwrap())
        .unwrap()
        .slots
        .set
        .unwrap();
    // SAFETY: the caller supplies a writable element of this DType.
    if unsafe { f(d.as_ptr(), value.as_ptr(), ptr) } < 0 {
        return Err(PyErr::fetch(py));
    }
    Ok(())
}

struct Native {
    name: String,
    hooks: Hooks,
    r: &'static Registration,
    kind: u8,
    code: u8,
    callbacks: HostFunctions,
}

impl UserClass for Native {
    fn name(&self) -> &str {
        &self.name
    }
    fn is_legacy(&self) -> bool {
        self.r.flags & DT_LEGACY != 0
    }
    fn is_numeric(&self) -> bool {
        self.r.flags & DT_NUMERIC != 0
    }
    fn is_parametric(&self) -> bool {
        self.r.flags & DT_PARAMETRIC != 0
    }
    fn kind(&self) -> u8 {
        self.kind
    }
    fn char(&self) -> u8 {
        self.code
    }
    fn host(&self) -> Option<&(dyn std::any::Any + Send + Sync)> {
        Some(&self.hooks)
    }
    fn host_functions(&self) -> &HostFunctions {
        &self.callbacks
    }
    unsafe fn fill_zero(
        &self,
        dtype: &DType,
        data: *mut u8,
        stride: isize,
        n: usize,
        aligned: bool,
    ) -> Result<(), Error> {
        let Some(get) = self.r.slots.fill_zero else {
            return Ok(());
        };
        Python::attach(|py| -> PyResult<()> {
            let d = PyDescr::from_dtype(py, dtype);
            let mut func = None;
            let mut aux = null_mut();
            // NPY_METH_NO_FLOATINGPOINT_ERRORS. Do not release the GIL
            // during construction even if the traversal permits it.
            let mut flags = 1 << 1;
            // SAFETY: d owns the exact descriptor. All outputs are live
            // for the call. NumPy reserves the null context for future use.
            let status = unsafe {
                get(
                    null_mut(),
                    d.as_ptr(),
                    aligned.into(),
                    stride,
                    &mut func,
                    &mut aux,
                    &mut flags,
                )
            };
            if status < 0 {
                return Err(methods::failed(py, "cannot get DType zero-fill loop"));
            }
            let aux = methods::OwnedAux(aux);
            // A null loop requests the already zeroed allocation.
            if let Some(fill) = func {
                // SAFETY: these are the exact new elements, descriptor,
                // stride and auxiliary data for which we obtained the loop.
                let result =
                    unsafe { fill(null_mut(), d.as_ptr(), data, n as isize, stride, aux.0) };
                if result < 0 {
                    return Err(methods::failed(py, "DType zero-fill loop failed"));
                }
            }
            Ok(())
        })
        .map_err(foreign)
    }
    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        if other == DTypeClass::Num(own) {
            return Some(other);
        }
        let f = self.r.slots.common_dtype?;
        Python::attach(|py| {
            let b = descr::class_storage(other).as_ptr().cast();
            // SAFETY: both classes are ready and owned by their registries.
            let result =
                unsafe { Bound::from_owned_ptr_or_err(py, f(self.r.ty.as_ptr().cast(), b)) }
                    .ok()?;
            descr::class_of_object(&result)
        })
    }
    fn common_instance(&self, a: &DType, b: &DType) -> Result<DType, Error> {
        let Some(f) = self.r.slots.common_instance else {
            return Ok(a.clone());
        };
        Python::attach(|py| {
            let a = PyDescr::from_dtype(py, a);
            let b = PyDescr::from_dtype(py, b);
            // SAFETY: two instances whose classes are the registered DType.
            let ptr = unsafe { f(a.as_ptr(), b.as_ptr()) };
            checked(py, self.r, ptr)
                .map(|d| d.dtype().clone())
                .map_err(foreign)
        })
    }
}

struct MethodCast(ArrayMethod);
impl user::Cast for MethodCast {
    fn casting(&self) -> Casting {
        self.0.casting
    }
    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved, Error> {
        let (res, offset) =
            methods::resolve_with_offset(&self.0, &[Some(from.clone()), to.cloned()])?;
        Ok(Resolved {
            from: res.dtypes[0].clone(),
            to: res.dtypes[1].clone(),
            safety: res.casting,
            view_offset: offset,
        })
    }
    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>, Error> {
        Ok(Box::new(NativeTransfer {
            method: self.0.clone(),
            dtypes: [from.clone(), to.clone()],
        }))
    }
}

struct NativeTransfer {
    method: ArrayMethod,
    dtypes: [DType; 2],
}
impl Transfer for NativeTransfer {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<(), Error> {
        let aligned = [(src.addr(), ss), (dst.addr(), ds)]
            .iter()
            .zip(&self.dtypes)
            .all(|(&(ptr, stride), d)| (ptr | stride as usize).is_multiple_of(d.alignment()));
        let request = LoopRequest {
            dtypes: &self.dtypes,
            aligned,
            steps: &[Some(ss), Some(ds)],
        };
        let bound = (self.method.bind)(&self.method, &request)?;
        // SAFETY: the transfer is bound to the exact layouts and strides.
        unsafe {
            bound.call(
                &self.method,
                &self.dtypes,
                &[src.cast_mut(), dst],
                &[n as isize],
                &[ss, ds],
            )
        }
    }
    fn flags(&self) -> LoopFlags {
        self.method.flags
    }
}

unsafe fn parse(
    mut cur: *const ffi::PyType_Slot,
) -> PyResult<(Slots, ArrFuncs, *mut legacy::Prototype)> {
    let mut slots = Slots::default();
    let mut proto = null_mut();
    let mut funcs = elements::functions::<24>();
    funcs.copyswap = null_mut();
    funcs.copyswapn = null_mut();
    // SAFETY: callers provide a terminated list, using the signatures and
    // the three-entry sort arrays in dtype_api.h.
    unsafe {
        if !cur.is_null() && (*cur).slot == 2047 {
            proto = (*cur).pfunc.cast::<legacy::Prototype>();
            let p = proto.as_ref().ok_or_else(null_error)?;
            if let Some(table) = p.funcs.as_ref() {
                funcs = std::ptr::read(table);
            }
            cur = cur.add(1);
        }
        while !cur.is_null() && (*cur).slot != 0 {
            let id = (*cur).slot;
            let f = (*cur).pfunc;
            if f.is_null() {
                return Err(null_error());
            }
            match id {
                1 => slots.discover = Some(std::mem::transmute::<Ptr, Binary>(f)),
                2 => slots.known = Some(std::mem::transmute::<Ptr, IsKnown>(f)),
                3 => slots.default = Some(std::mem::transmute::<Ptr, Unary>(f)),
                4 => slots.common_dtype = Some(std::mem::transmute::<Ptr, Binary>(f)),
                5 => slots.common_instance = Some(std::mem::transmute::<Ptr, Binary>(f)),
                6 => slots.canonical = Some(std::mem::transmute::<Ptr, Unary>(f)),
                7 => slots.set = Some(std::mem::transmute::<Ptr, Set>(f)),
                8 => slots.get = Some(std::mem::transmute::<Ptr, Get>(f)),
                9 => slots.clear = Some(std::mem::transmute::<Ptr, GetTraverse>(f)),
                10 => slots.fill_zero = Some(std::mem::transmute::<Ptr, GetTraverse>(f)),
                11 => slots.finalize = Some(std::mem::transmute::<Ptr, Unary>(f)),
                12 => slots.constant = Some(std::mem::transmute::<Ptr, Constant>(f)),
                2049 => funcs.getitem = f,
                2050 => funcs.setitem = f,
                2051 => funcs.copyswapn = f,
                2052 => funcs.copyswap = f,
                2053 => funcs.compare = f,
                2054 => funcs.argmax = f,
                2055 => funcs.dotfunc = f,
                2056 => funcs.scanfunc = f,
                2057 => funcs.fromstr = f,
                2058 => funcs.nonzero = f,
                2059 => funcs.fill = f,
                2060 => funcs.fillwithscalar = f,
                2061 => funcs.sort = f.cast::<[Ptr; 3]>().read(),
                2062 => funcs.argsort = f.cast::<[Ptr; 3]>().read(),
                2070 => funcs.argmin = f,
                _ => {
                    return Err(PyRuntimeError::new_err(format!(
                        "Invalid slot with value {id} passed in."
                    )));
                }
            }
            cur = cur.add(1);
        }
    }
    Ok((slots, funcs, proto))
}

pub(super) unsafe extern "C" fn initialize(meta: *mut DTypeMetaObject, spec: *const Spec) -> c_int {
    boundary(-1, |py| {
        let ty = meta.cast::<ffi::PyTypeObject>();
        let class = object(py, ty.cast())?;
        if !descr::is_dtype_class(&class) {
            return Err(PyRuntimeError::new_err(
                "Expected a ready DTypeMeta instance",
            ));
        }
        // SAFETY: the caller provides a ready, writable DTypeMeta instance
        // and a specification whose arrays live through the registration.
        unsafe {
            let spec = spec.as_ref().ok_or_else(null_error)?;
            if !(*meta).class.is_null() || find(ty).is_some() {
                return Err(PyRuntimeError::new_err("DType already registered"));
            }
            if spec.scalar.is_null() || ffi::PyType_Check(spec.scalar.cast()) == 0 {
                return Err(PyTypeError::new_err(
                    "A DType must provide a scalar type object",
                ));
            }
            if spec.flags & !14 != 0 {
                return Err(PyRuntimeError::new_err("invalid DType flags specified"));
            }
            if spec.casts.is_null() {
                return Err(PyRuntimeError::new_err(
                    "DType must provide a cast between its own instances",
                ));
            }
            let (slots, mut funcs, proto) = parse(spec.slots)?;
            let legacy = !proto.is_null();
            let flags = spec.flags as u64 | if legacy { DT_LEGACY } else { 0 };
            if slots.get.is_none() || slots.set.is_none() {
                return Err(PyRuntimeError::new_err(
                    "A DType must provide a getitem/setitem",
                ));
            }
            if !legacy {
                if slots.canonical.is_none() {
                    return Err(PyRuntimeError::new_err(
                        "A DType must provide an ensure_canonical implementation.",
                    ));
                }
                if (*ty).tp_basicsize < (*descr::DESCR_TYPE.as_ptr()).tp_basicsize
                    || (*ty).tp_new.map(|f| f as usize)
                        == (*descr::DESCR_TYPE.as_ptr()).tp_new.map(|f| f as usize)
                {
                    return Err(PyTypeError::new_err(
                        "A custom DType must define a constructor for its own instances",
                    ));
                }
                if (*ty).tp_repr.map(|f| f as usize)
                    == (*descr::DESCR_TYPE.as_ptr()).tp_repr.map(|f| f as usize)
                    || (*ty).tp_str.map(|f| f as usize)
                        == (*descr::DESCR_TYPE.as_ptr()).tp_str.map(|f| f as usize)
                {
                    return Err(PyTypeError::new_err(
                        "A custom DType must implement both __repr__ and __str__",
                    ));
                }
            }
            if flags & DT_PARAMETRIC != 0
                && (legacy || slots.common_instance.is_none() || slots.discover.is_none())
            {
                return Err(PyRuntimeError::new_err(
                    "Parametric DType must define a common-instance and descriptor discovery function!",
                ));
            }
            let callbacks = legacy::callbacks(&mut funcs);
            ffi::Py_INCREF(ty.cast());
            ffi::Py_INCREF(spec.scalar.cast());
            let ty_ref = StaticType::from_ptr(meta);
            let scalar = StaticType::from_ptr(spec.scalar);
            let r: &'static Registration = Box::leak(Box::new(Registration {
                ty: ty_ref,
                slots,
                flags,
                own: OnceLock::new(),
                funcs: UnsafeCell::new(funcs),
            }));
            (*meta).scalar_type = spec.scalar;
            (*meta).flags = flags;
            (*meta).type_num = -1;
            REGISTRY
                .write()
                .unwrap_or_else(|e| e.into_inner())
                .insert(ty as usize, r);
            ANY.store(true, Ordering::Release);

            let (layout, kind, code) = if let Some(p) = proto.as_ref() {
                if !p.metadata.is_null() || !p.aux.is_null() || p.itemsize <= 0 || p.flags & 5 != 0
                {
                    return Err(PyValueError::new_err(
                        "expected a fixed-size legacy descriptor without references or metadata",
                    ));
                }
                (*ty).tp_basicsize = size_of::<descr::DescrObject>() as isize;
                (*ty).tp_new = Some(slot!(new descr::construct::class_new));
                ffi::PyType_Modified(ty);
                (
                    Layout {
                        itemsize: p.itemsize as usize,
                        alignment: p.alignment.max(1) as usize,
                        flags: ItemFlags(p.flags.into()),
                        byteorder: if p.order == b'|' {
                            ByteOrder::NotApplicable
                        } else {
                            ByteOrder::Native
                        },
                        params: None,
                    },
                    p.kind,
                    p.code,
                )
            } else {
                let d = r.default(py)?;
                let obj = d.as_descr_ptr();
                let size = usize::try_from((*obj).elsize)
                    .map_err(|_| PyValueError::new_err("invalid itemsize for DType"))?;
                let layout = Layout {
                    itemsize: size,
                    alignment: (*obj).alignment.max(1) as usize,
                    flags: ItemFlags((*obj).flags),
                    byteorder: ByteOrder::NotApplicable,
                    params: Some(Arc::new(d.unbind())),
                };
                (layout, (*obj).kind, (*obj).type_char)
            };
            if layout.flags.contains(ItemFlags::REFCOUNT) && r.slots.clear.is_none() {
                return Err(PyTypeError::new_err(
                    "a reference-owning DType must provide a clear loop",
                ));
            }
            let hooks = Hooks {
                class: ty_ref,
                scalar_type: Some(scalar),
                getitem,
                setitem,
                knows: is_python_scalar,
            };
            let name = CStr::from_ptr((*ty).tp_name).to_string_lossy().into_owned();
            let num = user::register(
                Native {
                    name,
                    hooks,
                    r,
                    kind,
                    code,
                    callbacks,
                },
                layout,
            )
            .or_raise()?;
            let TypeNum::User(own) = num else {
                unreachable!()
            };
            r.own.set(own).unwrap();
            (*meta).class = Box::leak(Box::new(DTypeClass::Num(num)));
            if legacy {
                (*meta).type_num = num.number();
                (*proto).id = num.number();
                legacy::publish(own, r.funcs.get())?;
                (*meta).singleton = PyDescr::builtin(py, num).into_ptr().cast();
            } else {
                let d = own.default_dtype();
                d.host_slot()
                    .set(original(py, own, d).unwrap().as_ptr().cast());
            }
            if (*spec.scalar).tp_flags & ffi::Py_TPFLAGS_HEAPTYPE != 0 {
                scalar
                    .bind(py)
                    .setattr("__associated_array_dtype__", &class)?;
            }
            let mut cur = spec.casts;
            let mut within = false;
            while !(*cur).is_null() {
                let method = methods::parse(py, *cur, None, Some(DTypeClass::Num(num)))?;
                let [DTypeClass::Num(from), DTypeClass::Num(to)] = method.classes.as_slice() else {
                    return Err(PyTypeError::new_err("a cast requires two concrete DTypes"));
                };
                let (from, to) = (*from, *to);
                if method.nin != 1 || method.nout != 1 || (from != num && to != num) {
                    return Err(PyTypeError::new_err("a cast must involve the new DType"));
                }
                within |= from == to;
                user::add_cast(from, to, MethodCast(method)).or_raise()?;
                cur = cur.add(1);
            }
            if !within {
                return Err(PyRuntimeError::new_err(
                    "DType must provide a cast between its own instances",
                ));
            }
        }
        Ok(0)
    })
}
