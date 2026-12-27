//! Registration of fixed-size legacy dtypes defined in native extensions.
//! A 1.x descriptor prototype is input, never an instance of the 2.x type.

use super::elements::{ArrFuncs, get_funcs};
use super::*;
use crate::descr::user::{Hooks, create_class, is_python_scalar};
use crate::support::{StaticType, foreign};
use rustynumpy_core::dtype::user::{
    self, Cast, ElementFns, HostFunctions, Layout, LegacyCast, LegacyClass, Resolved, UserType,
};
use rustynumpy_core::dtype::{ByteOrder, ItemFlags};
use rustynumpy_core::transfer::{LoopFlags, Transfer};
use std::collections::HashMap;
use std::ffi::CString;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicPtr, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

const FIRST: usize = 256;
const END: usize = 2056; // NPY_VSTRING
static COUNT: AtomicI32 = AtomicI32::new(0);
static TABLES: [AtomicPtr<ArrFuncs>; END - FIRST] =
    [const { AtomicPtr::new(null_mut()) }; END - FIRST];

pub(super) fn install(a: &mut [Ptr]) {
    a[7] = COUNT.as_ptr().cast();
    slots!(a, 192 => register, 193 => register_cast, 194 => can_cast);
}

pub(crate) fn count(class: UserType) {
    COUNT.store(class.number() + 1 - FIRST as i32, Ordering::Release);
}

pub(super) fn registered(id: usize) -> Option<*mut ArrFuncs> {
    let ptr = TABLES.get(id.checked_sub(FIRST)?)?.load(Ordering::Acquire);
    (!ptr.is_null()).then_some(ptr)
}

#[repr(C)]
pub(super) struct Prototype {
    pub(super) base: ffi::PyObject,
    pub(super) scalar: *mut ffi::PyTypeObject,
    pub(super) kind: u8,
    pub(super) code: u8,
    pub(super) order: u8,
    pub(super) flags: u8,
    pub(super) id: c_int,
    pub(super) itemsize: c_int,
    pub(super) alignment: c_int,
    pub(super) subarray: Ptr,
    pub(super) fields: Object,
    pub(super) names: Object,
    pub(super) funcs: *mut ArrFuncs,
    pub(super) metadata: Object,
    pub(super) aux: Ptr,
    pub(super) hash: isize,
}

type GetItem = unsafe extern "C" fn(*const u8, Object) -> Object;
type SetItem = unsafe extern "C" fn(Object, *mut u8, Object) -> c_int;
type Swap = unsafe extern "C" fn(*mut u8, *const u8, c_int, Object);
type Compare = unsafe extern "C" fn(*const u8, *const u8, Object) -> c_int;
type Nonzero = unsafe extern "C" fn(*const u8, Object) -> u8;
type Extreme = unsafe extern "C" fn(*const u8, isize, *mut isize, Object) -> c_int;
type Fill = unsafe extern "C" fn(*mut u8, isize, Object) -> c_int;
type Dot = unsafe extern "C" fn(*const u8, isize, *const u8, isize, *mut u8, isize, Object);
type Convert = unsafe extern "C" fn(*const u8, *mut u8, isize, Object, Object);

// These adapters are bound only for the corresponding non-null slots.
// The extension supplies the signatures in ndarraytypes.h.
macro_rules! callback {
    ($class:expr, $field:ident, $ty:ty) => {{
        let ptr = registered($class.number() as usize)
            .or_else(|| modern::table(Hooks::of($class).class.as_ptr()))
            .expect("registered dtype");
        std::mem::transmute::<Ptr, $ty>((*ptr).$field)
    }};
}

unsafe fn getitem<'py>(py: Python<'py>, dtype: &DType, value: *const u8) -> PyResult<Obj<'py>> {
    let ctx = PyArray::empty(py, &[], dtype, Order::C)?;
    // SAFETY: the element is valid and the callback returns an owned reference.
    unsafe {
        let get = callback!(dtype.user().unwrap(), getitem, GetItem);
        Bound::from_owned_ptr_or_err(py, get(value, ctx.as_ptr()))
    }
}

unsafe fn setitem(dtype: &DType, obj: &Obj<'_>, dst: *mut u8) -> PyResult<()> {
    let py = obj.py();
    let ctx = PyArray::empty(py, &[], dtype, Order::C)?;
    // SAFETY: the destination is writable for one element.
    unsafe {
        let set = callback!(dtype.user().unwrap(), setitem, SetItem);
        if set(obj.as_ptr(), dst, ctx.as_ptr()) < 0 {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(())
}

fn context<T>(class: UserType, call: impl FnOnce(Object) -> T) -> Result<T, Error> {
    Python::attach(|py| {
        // Native callbacks expect an array carrying the dtype and its
        // byte order, even when only an element pointer is available.
        let a = PyArray::empty(py, &[], class.default_dtype(), Order::C).map_err(foreign)?;
        let result = call(a.as_ptr());
        if PyErr::occurred(py) {
            return Err(foreign(PyErr::fetch(py)));
        }
        Ok(result)
    })
}

unsafe fn compare(class: UserType, x: *const u8, y: *const u8) -> std::cmp::Ordering {
    // SAFETY: the engine supplies two native, aligned elements.
    context(class, |a| unsafe {
        callback!(class, compare, Compare)(x, y, a)
    })
    .unwrap_or(0)
    .cmp(&0)
}
unsafe fn nonzero(class: UserType, x: *const u8) -> bool {
    // SAFETY: one readable element.
    context(class, |a| unsafe {
        callback!(class, nonzero, Nonzero)(x, a)
    })
    .unwrap_or(0)
        != 0
}
unsafe fn swap(class: UserType, x: *mut u8) {
    // SAFETY: NULL source means in-place byteswap.
    let _ = context(class, |a| unsafe {
        callback!(class, copyswap, Swap)(x, std::ptr::null(), 1, a)
    });
}
unsafe fn extreme<const MAX: bool>(class: UserType, data: *const u8, n: usize) -> usize {
    let mut index = 0;
    // SAFETY: the input is contiguous and the output index writable.
    let _ = context(class, |a| unsafe {
        let f = if MAX {
            callback!(class, argmax, Extreme)
        } else {
            callback!(class, argmin, Extreme)
        };
        f(data, n as isize, &mut index, a)
    });
    (index as usize).min(n.saturating_sub(1))
}
unsafe fn fill(class: UserType, data: *mut u8, n: usize) -> Result<(), Error> {
    // SAFETY: contiguous, with the first two elements initialized.
    let rc = context(class, |a| unsafe {
        callback!(class, fill, Fill)(data, n as isize, a)
    })?;
    if rc < 0 {
        return Err(Error::runtime("dtype fill failed"));
    }
    Ok(())
}
unsafe fn dot(
    class: UserType,
    x: *const u8,
    sx: isize,
    y: *const u8,
    sy: isize,
    dst: *mut u8,
    n: usize,
) -> Result<(), Error> {
    // SAFETY: the two strided inputs and output have this dtype.
    context(class, |a| unsafe {
        callback!(class, dotfunc, Dot)(x, sx, y, sy, dst, n as isize, a)
    })
}

unsafe extern "C" fn default_nonzero(data: *const u8, ctx: Object) -> u8 {
    if ctx.is_null() {
        return 0;
    }
    // SAFETY: the context holds the descriptor of the readable element.
    unsafe {
        let d = (*ctx.cast::<array::ArrayObject>())
            .descr
            .cast::<descr::DescrObject>();
        slice(data, (*d).elsize as usize)
            .iter()
            .any(|&b| b != 0)
            .into()
    }
}

unsafe extern "C" fn default_copyswapn(
    dst: *mut u8,
    ds: isize,
    src: *const u8,
    ss: isize,
    n: isize,
    swap: c_int,
    ctx: Object,
) {
    if ctx.is_null() {
        return;
    }
    // SAFETY: each of n elements is valid for the required copy or swap.
    unsafe {
        let d = (*ctx.cast::<array::ArrayObject>())
            .descr
            .cast::<descr::DescrObject>();
        let copy = std::mem::transmute::<Ptr, Swap>((*get_funcs(d)).copyswap);
        for i in 0..n {
            let src = if src.is_null() {
                src
            } else {
                src.offset(i * ss)
            };
            copy(dst.offset(i * ds), src, swap, ctx);
        }
    }
}

pub(super) fn callbacks(f: &mut ArrFuncs) -> HostFunctions {
    let callbacks = HostFunctions {
        compare: (!f.compare.is_null()).then_some(compare),
        nonzero: (!f.nonzero.is_null()).then_some(nonzero),
        swap: (!f.copyswap.is_null()).then_some(swap),
        argmin: (!f.argmin.is_null()).then_some(extreme::<false>),
        argmax: (!f.argmax.is_null()).then_some(extreme::<true>),
        fill: (!f.fill.is_null()).then_some(fill),
        dot: (!f.dotfunc.is_null()).then_some(dot),
    };
    if f.nonzero.is_null() {
        f.nonzero = default_nonzero as *const () as Ptr;
    }
    if f.copyswapn.is_null() {
        f.copyswapn = default_copyswapn as *const () as Ptr;
    }
    callbacks
}

pub(super) fn publish(own: UserType, funcs: *mut ArrFuncs) -> PyResult<()> {
    let i = own.number() as usize;
    let slot = TABLES
        .get(i - FIRST)
        .ok_or_else(|| PyValueError::new_err("Too many user defined dtypes registered"))?;
    slot.store(funcs, Ordering::Release);
    count(own);
    Ok(())
}

unsafe extern "C" fn register(proto: *mut Prototype) -> c_int {
    boundary(-1, |py| {
        // SAFETY: the caller supplies a valid writable PyArray_DescrProto.
        let p = unsafe { proto.as_mut() }.ok_or_else(null_error)?;
        if p.id >= FIRST as c_int && TypeNum::from_number(p.id).is_some_and(TypeNum::is_user) {
            return Ok(p.id);
        }
        p.id = -1;
        if COUNT.load(Ordering::Acquire) as usize >= END - FIRST {
            return Err(PyValueError::new_err(
                "Too many user defined dtypes registered",
            ));
        }
        if p.itemsize <= 0 {
            return Err(PyValueError::new_err(
                "cannot register a flexible data-type",
            ));
        }
        if p.scalar.is_null() {
            return Err(PyValueError::new_err("missing typeobject"));
        }
        let required = || PyValueError::new_err("a required array function is missing.");
        // SAFETY: the caller initializes this table before registration.
        let f = unsafe { p.funcs.as_mut() }.ok_or_else(required)?;
        if f.copyswap.is_null() || f.getitem.is_null() || f.setitem.is_null() {
            return Err(required());
        }
        let callbacks = callbacks(f);
        let layout = Layout {
            itemsize: p.itemsize as usize,
            alignment: p.alignment.max(1) as usize,
            flags: ItemFlags(u64::from(p.flags)),
            byteorder: if p.order == b'|' {
                ByteOrder::NotApplicable
            } else {
                ByteOrder::Native
            },
            params: None,
        };
        // SAFETY: hold the user-provided ready type for the registry's lifetime.
        let scalar = unsafe {
            ffi::Py_INCREF(p.scalar.cast());
            StaticType::from_ptr(p.scalar)
        };
        let name = scalar.bind(py).name()?.to_str()?.to_owned();
        let hooks = Hooks {
            class: Box::leak(Box::new(StaticType::new())),
            scalar_type: Some(scalar),
            getitem,
            setitem,
            knows: is_python_scalar,
        };
        let class = LegacyClass::new(&name, p.kind, p.code, ElementFns::NONE)
            .with_host(Arc::new(hooks))
            .with_host_functions(callbacks);
        let typename = CString::new(format!(
            "{}.dtype[{name}]",
            rustynumpy_core::package::name()
        ))?;
        // SAFETY: callbacks are for the layout in the prototype and have
        // process lifetime. Copy the table rather than retaining the prototype.
        unsafe {
            let ty = user::register(class, layout).or_raise()?;
            let id = ty.number();
            let funcs = Box::into_raw(Box::new(std::ptr::read(f)));
            TABLES[id as usize - FIRST].store(funcs, Ordering::Release);
            p.id = id;
            let d = create_class(py, ty, typename.into_raw(), |_| {})?;
            for (to, &func) in (*funcs).cast.iter().enumerate() {
                if !func.is_null() {
                    add_conversion(ty, num(to as i32)?, Some(func), false)?;
                }
            }
            if !(*funcs).cancastto.is_null() {
                let mut ptr = (*funcs).cancastto.cast::<c_int>();
                while *ptr != 25 {
                    add_conversion(ty, num(*ptr)?, None, true)?;
                    ptr = ptr.add(1);
                }
            }
            drop(d);
            Ok(id)
        }
    })
}

/// RegisterCanCast and RegisterCastFunc are independent, in either order.
struct Conversion {
    from: TypeNum,
    to: TypeNum,
    callback: AtomicPtr<c_void>,
    safe: AtomicBool,
}
type Registry = HashMap<(TypeNum, TypeNum), &'static Conversion>;
static CASTS: LazyLock<Mutex<Registry>> = LazyLock::new(|| Mutex::new(HashMap::new()));

fn add_conversion(from: TypeNum, to: TypeNum, func: Option<Ptr>, safe: bool) -> PyResult<()> {
    if from == to
        || [from, to]
            .iter()
            .any(|t| matches!(t, TypeNum::Object | TypeNum::Void))
    {
        // The engine already supplies casts to and from object/void, using
        // the element callbacks and preserving all reference ownership.
        return Ok(());
    }
    if !from.is_user() && !to.is_user() {
        return Ok(());
    }
    let mut registry = CASTS.lock().unwrap_or_else(|e| e.into_inner());
    let cast = *registry.entry((from, to)).or_insert_with(|| {
        Box::leak(Box::new(Conversion {
            from,
            to,
            callback: AtomicPtr::new(null_mut()),
            safe: AtomicBool::new(false),
        }))
    });
    if safe {
        cast.safe.store(true, Ordering::Release);
    }
    if let Some(func) = func
        && cast.callback.swap(func, Ordering::AcqRel).is_null()
    {
        // SAFETY: the installed vector unary function takes this pair of
        // types. The engine asks the adapter for its own alignment needs.
        unsafe { user::add_cast(from, to, cast) }.or_raise()?;
    }
    Ok(())
}

impl Cast for &'static Conversion {
    fn casting(&self) -> Casting {
        LegacyCast::rule(self.from, self.to, self.safe.load(Ordering::Acquire))
    }
    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved, Error> {
        Ok(Resolved {
            from: from.to_native(),
            to: to.map_or_else(|| self.to.into(), DType::to_native),
            safety: self.casting(),
            view_offset: None,
        })
    }
    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>, Error> {
        // SAFETY: added to the registry after installing the typed callback.
        let convert =
            unsafe { std::mem::transmute::<Ptr, Convert>(self.callback.load(Ordering::Acquire)) };
        Ok(Box::new(VectorCast {
            from: from.clone(),
            to: to.clone(),
            convert,
        }))
    }
}

struct VectorCast {
    from: DType,
    to: DType,
    convert: Convert,
}
impl Transfer for VectorCast {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<(), Error> {
        Python::attach(|py| {
            let a = PyArray::empty(py, &[], &self.from, Order::C).map_err(foreign)?;
            let b = PyArray::empty(py, &[], &self.to, Order::C).map_err(foreign)?;
            let contiguous =
                ss == self.from.itemsize() as isize && ds == self.to.itemsize() as isize;
            let mut i = 0isize;
            while i < n as isize {
                let count = if contiguous { n as isize } else { 1 };
                // SAFETY: aligned live runs negotiated by the engine. The
                // legacy function accepts contiguous blocks only.
                unsafe {
                    (self.convert)(
                        src.offset(i * ss),
                        dst.offset(i * ds),
                        count,
                        a.as_ptr(),
                        b.as_ptr(),
                    )
                };
                if PyErr::occurred(py) {
                    return Err(foreign(PyErr::fetch(py)));
                }
                i += count;
            }
            Ok(())
        })
    }
    fn flags(&self) -> LoopFlags {
        LoopFlags::NEEDS_HOST
    }
}

fn target(id: c_int) -> PyResult<TypeNum> {
    TypeNum::from_number(id)
        .filter(|n| n.is_legacy())
        .ok_or_else(|| PyTypeError::new_err("invalid type number."))
}

unsafe extern "C" fn register_cast(obj: Object, id: c_int, f: Ptr) -> c_int {
    boundary(-1, |py| {
        let d = descr(py, obj)?;
        let to = target(id)?;
        if f.is_null() {
            return Err(null_error());
        }
        add_conversion(d.dtype().num(), to, Some(f), false)?;
        // SAFETY: under the GIL, the table is permanent. The first 21
        // slots have dedicated fields. Later slots live in a Python dict.
        unsafe {
            let funcs = get_funcs(d.as_descr_ptr());
            if id < 21 {
                (*funcs).cast[id as usize] = f;
            } else {
                if (*funcs).castdict.is_null() {
                    (*funcs).castdict = PyDict::new(py).into_ptr();
                }
                let capsule = Bound::from_owned_ptr_or_err(
                    py,
                    ffi::PyCapsule_New(f, std::ptr::null(), None),
                )?;
                object(py, (*funcs).castdict)?.set_item(id, capsule)?;
            }
        }
        Ok(0)
    })
}

unsafe extern "C" fn can_cast(obj: Object, id: c_int, scalar: c_int) -> c_int {
    boundary(-1, |py| {
        let d = descr(py, obj)?;
        let from = d.dtype().num();
        let to = target(id)?;
        if !from.is_user() && !to.is_user() {
            return Err(PyValueError::new_err(
                "At least one of the types provided to RegisterCanCast must be user-defined.",
            ));
        }
        if !(-1..6).contains(&scalar) {
            return Err(PyValueError::new_err("invalid scalar kind"));
        }
        if scalar == -1 {
            add_conversion(from, to, None, true)?;
        }
        // SAFETY: the cast lists are immutable once published, terminated
        // with NPY_NOTYPE. Old lists can be owned by a static prototype.
        unsafe {
            let f = get_funcs(d.as_descr_ptr());
            let slot = if scalar == -1 {
                &raw mut (*f).cancastto
            } else {
                if (*f).cancastscalarkindto.is_null() {
                    (*f).cancastscalarkindto =
                        Box::into_raw(Box::new([null_mut::<c_void>(); 6])).cast();
                }
                (*f).cancastscalarkindto.cast::<Ptr>().add(scalar as usize)
            };
            let mut old = (*slot).cast::<c_int>();
            let mut list = Vec::new();
            if !old.is_null() {
                while *old != 25 {
                    if *old == id {
                        return Ok(0);
                    }
                    list.push(*old);
                    old = old.add(1);
                }
            }
            list.extend([id, 25]);
            slot.write(Box::into_raw(list.into_boxed_slice()).cast());
        }
        Ok(0)
    })
}
