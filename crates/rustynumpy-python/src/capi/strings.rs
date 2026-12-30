//! StringDType's allocator API. Each lock keeps the descriptor's arena
//! accessible for both array elements and independent packed values.
//! None of these functions require the GIL.

use super::*;
use crate::descr::DescrObject;
use rustynumpy_core::vstring::{Missing, PackedStorage, VString, VStringInfo};
use std::sync::{Condvar, Mutex};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a, 313 => load, 314 => pack, 315 => pack_null,
        316 => acquire, 317 => acquire_many, 318 => release, 319 => release_many);
}

#[derive(Default)]
pub(crate) struct Allocator {
    storage: PackedStorage,
    busy: Mutex<bool>,
    ready: Condvar,
}

impl Allocator {
    fn acquire(&self) {
        let busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        let mut busy = self
            .ready
            .wait_while(busy, |b| *b)
            .unwrap_or_else(|e| e.into_inner());
        *busy = true;
    }

    fn release(&self) {
        *self.busy.lock().unwrap_or_else(|e| e.into_inner()) = false;
        self.ready.notify_one();
    }
}

#[repr(C)]
struct StaticString {
    size: usize,
    buf: *const u8,
}

impl StaticString {
    fn from_bytes(data: &[u8]) -> Self {
        Self {
            size: data.len(),
            buf: data.as_ptr(),
        }
    }

    fn null() -> Self {
        Self {
            size: 0,
            buf: std::ptr::null(),
        }
    }
}

/// The part of PyArray_StringDTypeObject following PyArray_Descr.
#[repr(C)]
pub(crate) struct StringFields {
    na_object: Object,
    coerce: u8,
    has_nan_na: u8,
    has_string_na: u8,
    pub(crate) array_owned: u8,
    default_string: StaticString,
    na_name: StaticString,
    pub(crate) allocator: Box<Allocator>,
}

impl StringFields {
    pub(crate) fn new(info: &VStringInfo) -> Self {
        let missing = info.missing();
        let is_str = matches!(missing, Missing::Str { .. });
        Self {
            // Borrowed from the descriptor's immutable VStringInfo.
            na_object: missing
                .object()
                .map_or(null_mut(), |obj| obj.as_ptr().cast()),
            coerce: info.coerce().into(),
            has_nan_na: matches!(missing, Missing::NanLike(_)).into(),
            has_string_na: is_str.into(),
            array_owned: 0,
            default_string: if is_str {
                StaticString::from_bytes(info.default_string().as_bytes())
            } else {
                StaticString::null()
            },
            na_name: if info.has_missing() {
                StaticString::from_bytes(info.missing_name().as_bytes())
            } else {
                StaticString::null()
            },
            allocator: Box::new(Allocator {
                storage: info.packed_storage(),
                ..Allocator::default()
            }),
        }
    }
}

unsafe extern "C" fn load(
    lock: *const Allocator,
    item: *const u8,
    out: *mut StaticString,
) -> c_int {
    if lock.is_null() || item.is_null() || out.is_null() {
        return -1;
    }
    // SAFETY: the caller owns the allocator lock and keeps the element alive.
    unsafe {
        match (*lock).storage.bytes(item) {
            Err(_) => -1,
            Ok(Some(s)) => {
                out.write(StaticString::from_bytes(s));
                0
            }
            Ok(None) => {
                out.write(StaticString::null());
                1
            }
        }
    }
}

unsafe extern "C" fn pack(
    lock: *const Allocator,
    item: *mut u8,
    bytes: *const u8,
    len: usize,
) -> c_int {
    if lock.is_null()
        || item.is_null()
        || (len != 0 && bytes.is_null())
        || len > isize::MAX as usize
    {
        return -1;
    }
    // SAFETY: the caller supplies len readable bytes. Copy before replacing
    // the value, so that the bytes can even refer to this element itself.
    let data = unsafe { slice(bytes, len) };
    let Ok(value) = VString::pack(data) else {
        return -1;
    };
    // SAFETY: the caller has exclusive access, and transfers the new value.
    unsafe { (*lock).storage.store(item, value) };
    0
}

unsafe extern "C" fn pack_null(lock: *const Allocator, item: *mut u8) -> c_int {
    if lock.is_null() || item.is_null() {
        return -1;
    }
    // SAFETY: the caller has exclusive access to this initialized element.
    unsafe { (*lock).storage.store(item, VString::MISSING) };
    0
}

type Lock = *const Allocator;
unsafe fn allocator(d: *const DescrObject) -> Lock {
    // SAFETY: the descriptor stays alive until release. No GIL needed to
    // read the immutable type number or the allocator address.
    unsafe {
        if d.is_null() || (*d).type_num != TypeNum::VString.number() {
            return std::ptr::null();
        }
        &*(*d).string_fields().allocator
    }
}

unsafe extern "C" fn acquire(d: *const DescrObject) -> Lock {
    // SAFETY: the caller owns a descriptor.
    unsafe {
        let ptr = allocator(d);
        if let Some(lock) = ptr.as_ref() {
            lock.acquire();
        }
        ptr
    }
}

unsafe extern "C" fn acquire_many(n: usize, descrs: *const *const DescrObject, out: *mut Lock) {
    // SAFETY: both arrays contain n entries and the descriptors stay live.
    let locks = unsafe {
        for (i, &d) in slice(descrs, n).iter().enumerate() {
            out.add(i).write(allocator(d));
        }
        slice(out, n)
    };
    // Increasing address order avoids deadlocks, including when two calls
    // request the same set in opposite orders. Repeated locks are taken once.
    let mut last = 0;
    while let Some(next) = locks.iter().copied().filter(|p| p.addr() > last).min() {
        // SAFETY: a non-null allocator of one of the live descriptors.
        unsafe { (*next).acquire() };
        last = next.addr();
    }
}

unsafe extern "C" fn release(ptr: Lock) {
    // SAFETY: null or a live lock held by this caller.
    if let Some(lock) = unsafe { ptr.as_ref() } {
        lock.release();
    }
}

unsafe extern "C" fn release_many(n: usize, locks: *const Lock) {
    // SAFETY: n slots filled in by acquire_many.
    let locks = unsafe { slice(locks, n) };
    for (i, &ptr) in locks.iter().enumerate() {
        if !locks[..i].contains(&ptr) {
            // SAFETY: the first appearance of this address.
            unsafe { release(ptr) };
        }
    }
}
