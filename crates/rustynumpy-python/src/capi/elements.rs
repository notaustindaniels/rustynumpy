//! Legacy dtype element access via PyDataType_GetArrFuncs.

use super::*;
use crate::array::element;
use rustynumpy_core::{refs, transfer};

mod hooks;

pub(super) fn install(py: Python<'_>, a: &mut [Ptr]) -> PyResult<()> {
    slots!(a, 42 => incref, 43 => decref, 120 => item_incref, 121 => item_decref,
        195 => init_funcs, 365 => get_funcs);
    hooks::cast_dicts(py)
}

// The first 21 cast pointers are ABI-frozen, including for types added later.
// Keep the NULL optional hooks in the same positions as PyArray_ArrFuncs.
#[repr(C)]
pub(super) struct ArrFuncs {
    pub(super) cast: [Ptr; 21],
    pub(super) getitem: Ptr,
    pub(super) setitem: Ptr,
    pub(super) copyswapn: Ptr,
    pub(super) copyswap: Ptr,
    pub(super) compare: Ptr,
    pub(super) argmax: Ptr,
    pub(super) dotfunc: Ptr,
    pub(super) scanfunc: Ptr,
    pub(super) fromstr: Ptr,
    pub(super) nonzero: Ptr,
    pub(super) fill: Ptr,
    pub(super) fillwithscalar: Ptr,
    pub(super) sort: [Ptr; 3],
    pub(super) argsort: [Ptr; 3],
    pub(super) castdict: Object,
    pub(super) scalarkind: Ptr,
    pub(super) cancastscalarkindto: Ptr,
    pub(super) cancastto: Ptr,
    pub(super) unused: [Ptr; 3],
    pub(super) argmin: Ptr,
}

unsafe extern "C" fn init_funcs(out: *mut ArrFuncs) {
    // SAFETY: a writable PyArray_ArrFuncs supplied by a C caller.
    unsafe {
        out.write_bytes(0, 1);
    }
}

pub(super) fn functions<const N: usize>() -> ArrFuncs {
    // SAFETY: optional callbacks all default to null.
    let mut f: ArrFuncs = unsafe { std::mem::zeroed() };
    f.getitem = getitem::<N> as *const () as Ptr;
    f.setitem = setitem::<N> as *const () as Ptr;
    f.copyswap = copyswap::<N> as *const () as Ptr;
    f.copyswapn = copyswapn::<N> as *const () as Ptr;
    f.nonzero = nonzero::<N> as *const () as Ptr;
    f.fillwithscalar = fillwithscalar::<N> as *const () as Ptr;
    f
}

fn builtin<const N: usize>() -> ArrFuncs {
    let mut f = functions::<N>();
    hooks::configure::<N>(&mut f);
    f
}

pub(super) unsafe extern "C" fn get_funcs(dt: *const descr::DescrObject) -> *mut ArrFuncs {
    struct Tables(std::cell::UnsafeCell<[ArrFuncs; 25]>);
    // SAFETY: registration writes are serialized by the GIL. Callbacks that
    // can be used without the GIL are immutable after initialization.
    unsafe impl Sync for Tables {}
    unsafe impl Send for Tables {}
    static TABLES: std::sync::LazyLock<Tables> = std::sync::LazyLock::new(|| {
        Tables(std::cell::UnsafeCell::new([
            builtin::<0>(),
            builtin::<1>(),
            builtin::<2>(),
            builtin::<3>(),
            builtin::<4>(),
            builtin::<5>(),
            builtin::<6>(),
            builtin::<7>(),
            builtin::<8>(),
            builtin::<9>(),
            builtin::<10>(),
            builtin::<11>(),
            builtin::<12>(),
            builtin::<13>(),
            builtin::<14>(),
            builtin::<15>(),
            builtin::<16>(),
            builtin::<17>(),
            builtin::<18>(),
            builtin::<19>(),
            builtin::<20>(),
            builtin::<21>(),
            builtin::<22>(),
            builtin::<23>(),
            builtin::<24>(),
        ]))
    });
    // SAFETY: a live descriptor, readable even without the interpreter lock.
    let i = unsafe { (*dt).type_num } as usize;
    if let Some(funcs) = super::legacy::registered(i) {
        return funcs;
    }
    if i == usize::MAX {
        // SAFETY: a live descriptor.
        if let Some(ptr) = modern::table(unsafe { ffi::Py_TYPE(dt.cast_mut().cast()) }) {
            return ptr;
        }
    }
    TABLES.0.get().cast::<ArrFuncs>().wrapping_add(i.min(24))
}

fn maybe_array(py: Python<'_>, a: Object) -> PyResult<Option<Arr<'_>>> {
    if a.is_null() {
        Ok(None)
    } else {
        array(py, a).map(Some)
    }
}

fn dt<'a, const N: usize>(a: Option<&'a Arr<'_>>) -> &'a DType {
    match a {
        Some(arr) => arr.dtype(),
        None => DType::builtin_ref(TypeNum::ALL[N]),
    }
}

unsafe extern "C" fn getitem<const N: usize>(ptr: *const u8, obj: Object) -> Object {
    boundary(null_mut(), |py| {
        let a = maybe_array(py, obj)?;
        // SAFETY: one readable element, possibly unaligned or byte-swapped.
        Ok(unsafe { element::getitem_of(py, dt::<N>(a.as_ref()), ptr, a.as_ref())? }.into_ptr())
    })
}
unsafe extern "C" fn setitem<const N: usize>(value: Object, ptr: *mut u8, obj: Object) -> c_int {
    boundary(-1, |py| {
        let a = maybe_array(py, obj)?;
        // SAFETY: one writable element of the selected dtype.
        unsafe {
            element::setitem(dt::<N>(a.as_ref()), &object(py, value)?, ptr)?;
        }
        Ok(0)
    })
}

unsafe extern "C" fn nonzero<const N: usize>(ptr: *const u8, obj: Object) -> u8 {
    boundary(0, |py| {
        let a = maybe_array(py, obj)?;
        let test = rustynumpy_core::select::NonzeroTest::new(dt::<N>(a.as_ref())).or_raise()?;
        // SAFETY: one initialized value of the element dtype.
        Ok(unsafe { test.test(ptr) }.or_raise()?.into())
    })
}

unsafe extern "C" fn copyswap<const N: usize>(
    dst: *mut u8,
    src: *const u8,
    swap: c_int,
    a: Object,
) {
    unsafe {
        copyswapn::<N>(dst, 0, src, 0, 1, swap, a);
    }
}

unsafe extern "C" fn copyswapn<const N: usize>(
    dst: *mut u8,
    ds: isize,
    src: *const u8,
    ss: isize,
    n: isize,
    swap: c_int,
    obj: Object,
) {
    boundary((), |py| {
        let a = maybe_array(py, obj)?;
        let dtype = dt::<N>(a.as_ref());
        if !src.is_null() {
            for i in 0..n {
                // SAFETY: the caller provided n arguments of the dtype.
                unsafe {
                    transfer::copy_element(
                        dtype,
                        src.wrapping_offset(i * ss),
                        dst.wrapping_offset(i * ds),
                    );
                }
            }
        }
        if swap != 0 {
            let dst = RawArray::new(dst, &[n], &[ds], dtype.clone(), true);
            unsafe {
                transfer::swap_in_place(&dst).or_raise()?;
            }
        }
        Ok(())
    });
}

unsafe extern "C" fn fillwithscalar<const N: usize>(
    dst: *mut u8,
    n: isize,
    item: *const u8,
    obj: Object,
) -> c_int {
    boundary(-1, |py| {
        let a = maybe_array(py, obj)?;
        let dtype = dt::<N>(a.as_ref());
        for i in 0..n.max(0) as usize {
            unsafe {
                transfer::copy_element(dtype, item, dst.add(i * dtype.itemsize()));
            }
        }
        Ok(0)
    })
}

unsafe fn adjust(dt: &DType, item: *mut u8, add: bool) {
    for (offset, num) in refs::owners(dt) {
        if num == TypeNum::Object {
            // SAFETY: PyArray_Item_[X]INCREF operates on existing object
            // references without changing the bits stored in the element.
            unsafe {
                let ptr = item.add(offset).cast::<Object>().read_unaligned();
                if add {
                    ffi::Py_XINCREF(ptr);
                } else {
                    ffi::Py_XDECREF(ptr);
                }
            }
        }
    }
}

fn adjust_array(arr: &Arr<'_>, add: bool) -> PyResult<c_int> {
    let raw = arr.raw();
    if raw.dtype.has_refs() {
        element::for_each(&raw, |ptr| {
            unsafe {
                adjust(&raw.dtype, ptr, add);
            }
            Ok(())
        })?;
    }
    Ok(0)
}

unsafe extern "C" fn incref(obj: Object) -> c_int {
    boundary(-1, |py| adjust_array(&array(py, obj)?, true))
}
unsafe extern "C" fn decref(obj: Object) -> c_int {
    boundary(-1, |py| adjust_array(&array(py, obj)?, false))
}
unsafe extern "C" fn item_incref(item: *mut u8, d: Object) {
    boundary((), |py| {
        unsafe {
            adjust(descr(py, d)?.dtype(), item, true);
        }
        Ok(())
    })
}
unsafe extern "C" fn item_decref(item: *mut u8, d: Object) {
    boundary((), |py| {
        unsafe {
            adjust(descr(py, d)?.dtype(), item, false);
        }
        Ok(())
    })
}
