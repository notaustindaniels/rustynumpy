//! The C structure through which bit generators are used (`random/include/bitgen.h`), and drawing
//! from it with the lock held.

use std::cell::Cell;
use std::ffi::{CStr, c_void};
use std::ptr;

use pyo3::exceptions::{PyAttributeError, PyValueError};
use pyo3::ffi;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_random::BitSource;

use super::cell::ObjectCell;
use crate::runtime::Object;
use crate::runtime::types::Visit;

/// `bitgen_t`. Compiled code outside of this library gets a pointer to it from the attribute
/// `capsule` of a bit generator, and gives us its own the same way.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BitGen {
    pub state: *mut c_void,
    pub next_uint64: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
    pub next_uint32: Option<unsafe extern "C" fn(*mut c_void) -> u32>,
    pub next_double: Option<unsafe extern "C" fn(*mut c_void) -> f64>,
    pub next_raw: Option<unsafe extern "C" fn(*mut c_void) -> u64>,
}

/// The name of capsules with a [`BitGen`].
pub const CAPSULE_NAME: &CStr = c"BitGenerator";

impl BitGen {
    pub const EMPTY: BitGen = BitGen {
        state: ptr::null_mut(),
        next_uint64: None,
        next_uint32: None,
        next_double: None,
        next_raw: None,
    };

    /// The functions for a generator at an address.
    pub fn of<B: BitSource>(state: *mut B) -> BitGen {
        // SAFETY (for all four): `state` is the pointer in the structure, see `Bits::new`.
        unsafe extern "C" fn next_uint64<B: BitSource>(state: *mut c_void) -> u64 {
            unsafe { (*state.cast::<B>()).next_u64() }
        }
        unsafe extern "C" fn next_uint32<B: BitSource>(state: *mut c_void) -> u32 {
            unsafe { (*state.cast::<B>()).next_u32() }
        }
        unsafe extern "C" fn next_double<B: BitSource>(state: *mut c_void) -> f64 {
            // The conversion from an integer keeps the upper half of the register of the result,
            // so it waits for whatever used that register before: usually the logarithm of the
            // draw before this one. With a cleared register, draws overlap in the processor.
            #[cfg(target_arch = "x86_64")]
            // SAFETY: only clears a register, which is declared.
            unsafe {
                std::arch::asm!("xorps xmm0, xmm0", out("xmm0") _, options(nomem, nostack, preserves_flags));
            }
            unsafe { (*state.cast::<B>()).next_double() }
        }
        unsafe extern "C" fn next_raw<B: BitSource>(state: *mut c_void) -> u64 {
            unsafe { (*state.cast::<B>()).next_raw() }
        }
        BitGen {
            state: state.cast(),
            next_uint64: Some(next_uint64::<B>),
            next_uint32: Some(next_uint32::<B>),
            next_double: Some(next_double::<B>),
            next_raw: Some(next_raw::<B>),
        }
    }
}

/// The functions of a [`BitGen`] as a source of random bits.
#[derive(Clone, Copy)]
pub struct Bits {
    state: *mut c_void,
    next_uint64: unsafe extern "C" fn(*mut c_void) -> u64,
    next_uint32: unsafe extern "C" fn(*mut c_void) -> u32,
    next_double: unsafe extern "C" fn(*mut c_void) -> f64,
    next_raw: unsafe extern "C" fn(*mut c_void) -> u64,
}

impl Bits {
    /// `None` if there are no functions: the bit generator was not initialised.
    ///
    /// # Safety
    /// The functions must accept `state`, and it must stay valid while the result is used.
    pub unsafe fn new(bitgen: &BitGen) -> Option<Bits> {
        Some(Bits {
            state: bitgen.state,
            next_uint64: bitgen.next_uint64?,
            next_uint32: bitgen.next_uint32?,
            next_double: bitgen.next_double?,
            next_raw: bitgen.next_raw?,
        })
    }
}

// SAFETY (for all four): `Bits::new` demands a state that the functions accept.
impl BitSource for Bits {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        unsafe { (self.next_uint64)(self.state) }
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        unsafe { (self.next_uint32)(self.state) }
    }
    #[inline]
    fn next_double(&mut self) -> f64 {
        unsafe { (self.next_double)(self.state) }
    }
    #[inline]
    fn next_raw(&mut self) -> u64 {
        unsafe { (self.next_raw)(self.state) }
    }
}

/// `with lock:`
///
/// The interpreter keeps other threads from running during a draw anyway. The lock matters for
/// code that holds it for several calls, and for functions that run Python code in between.
pub fn with_lock<R>(lock: &Object<'_>, body: impl FnOnce() -> PyResult<R>) -> PyResult<R> {
    let py = lock.py();
    let special = |name: &Bound<'_, pyo3::types::PyString>| match lock.get_type().hasattr(name)? {
        true => Ok(()),
        false => Err(PyAttributeError::new_err(name.clone().unbind())),
    };
    let (enter, exit) = (intern!(py, "__enter__"), intern!(py, "__exit__"));
    if let Err(error) = lock.call_method0(enter) {
        special(exit)?;
        special(enter)?;
        return Err(error);
    }
    /// Gives the lock back should the body panic.
    struct Release<'a, 'py>(Option<&'a Object<'py>>);
    impl Drop for Release<'_, '_> {
        fn drop(&mut self) {
            if let Some(lock) = self.0 {
                let none = lock.py().None();
                let exit = intern!(lock.py(), "__exit__");
                let _ = lock.call_method1(exit, (&none, &none, &none));
            }
        }
    }
    let mut release = Release(Some(lock));
    let result = body();
    release.0 = None;
    match result {
        Ok(value) => {
            let none = py.None();
            lock.call_method1(exit, (&none, &none, &none))?;
            Ok(value)
        }
        Err(error) => {
            let traceback = error.traceback(py);
            let given = PyTuple::new(
                py,
                [
                    error.get_type(py).into_any(),
                    error.value(py).clone().into_any(),
                    traceback.map_or_else(|| py.None().into_bound(py), Bound::into_any),
                ],
            )?;
            lock.call_method1(exit, given)?;
            Err(error)
        }
    }
}

/// The bit generator of a `Generator` or `RandomState`.
pub struct Source {
    bitgen: Cell<BitGen>,
    /// `_bit_generator`, which Python code may replace: that has no effect on the draws.
    pub bit_generator: ObjectCell,
    /// Keep the memory of `bitgen` alive.
    owner: ObjectCell,
    capsule: ObjectCell,
    lock: ObjectCell,
}

impl Source {
    /// Without a bit generator, as after `Generator.__new__`.
    pub const fn empty() -> Source {
        Source {
            bitgen: Cell::new(BitGen::EMPTY),
            bit_generator: ObjectCell::empty(),
            owner: ObjectCell::empty(),
            capsule: ObjectCell::empty(),
            lock: ObjectCell::empty(),
        }
    }

    /// Use a bit generator: any object with the attributes `capsule` and `lock`. `invalid` is the
    /// message for one that was not initialised.
    pub fn attach(&self, bit_generator: &Object<'_>, invalid: &'static str) -> PyResult<()> {
        let py = bit_generator.py();
        let capsule = bit_generator.getattr(intern!(py, "capsule"))?;
        // SAFETY: both functions accept any object, and this name stands for a `bitgen_t`. A null
        // pointer is no valid capsule.
        let bitgen = unsafe {
            if ffi::PyCapsule_IsValid(capsule.as_ptr(), CAPSULE_NAME.as_ptr()) == 0 {
                return Err(PyValueError::new_err(invalid));
            }
            *ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE_NAME.as_ptr()).cast::<BitGen>()
        };
        let lock = bit_generator.getattr(intern!(py, "lock"))?;
        // The old generator goes last, because that can run Python code.
        self.bitgen.set(bitgen);
        let old = (self.owner.get(py), self.capsule.get(py));
        self.owner.set(py, Some(bit_generator.clone()));
        self.capsule.set(py, Some(capsule));
        self.lock.set(py, Some(lock));
        self.bit_generator.set(py, Some(bit_generator.clone()));
        drop(old);
        Ok(())
    }

    /// `self.lock`
    pub fn lock<'py>(&self, py: Python<'py>) -> Object<'py> {
        self.lock.or_none(py)
    }

    /// `with self.lock:`, for code that can fail or run Python code.
    pub fn locked<R>(
        &self,
        py: Python<'_>,
        body: impl FnOnce(&mut Bits) -> PyResult<R>,
    ) -> PyResult<R> {
        let lock = self.lock.or_none(py);
        // Should another bit generator take its place in the meantime.
        let _owner = (self.owner.get(py), self.capsule.get(py));
        with_lock(&lock, || {
            // SAFETY: the owner of the memory is alive.
            match unsafe { Bits::new(&self.bitgen.get()) } {
                Some(mut bits) => body(&mut bits),
                None => Err(PyValueError::new_err("the bit generator was not initialized")),
            }
        })
    }

    /// Draw with the lock held.
    #[inline]
    pub fn draw<R>(&self, py: Python<'_>, body: impl FnOnce(&mut Bits) -> R) -> PyResult<R> {
        self.locked(py, |bits| Ok(body(bits)))
    }

    pub fn traverse(&self, visit: &mut Visit) {
        for cell in [&self.bit_generator, &self.owner, &self.capsule, &self.lock] {
            cell.traverse(visit);
        }
    }

    pub fn clear(&self) {
        self.bitgen.set(BitGen::EMPTY);
        for cell in [&self.bit_generator, &self.owner, &self.capsule, &self.lock] {
            cell.clear();
        }
    }
}
