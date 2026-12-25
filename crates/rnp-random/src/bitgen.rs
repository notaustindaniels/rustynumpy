//! The interface between bit generators and distributions.
//!
//! Ported from `numpy/_core/include/numpy/random/bitgen.h` (`bitgen_t`) and the
//! conversion helper in `numpy/random/_common.pxd`.

use std::ffi::c_void;

use crate::seed_sequence::SeedSequence;

/// A source of random bits.
///
/// Every distribution in this crate is generic over this trait, exactly as
/// NumPy's C functions work on any `bitgen_t`. The four methods are independent
/// streams of the same state: a generator with 64-bit output serves
/// [`next_u32`](BitGen::next_u32) by splitting one output in two and buffering
/// the upper half, and the other three methods ignore that buffer.
pub trait BitGen {
    /// The next 64 random bits.
    fn next_u64(&mut self) -> u64;
    /// The next 32 random bits.
    fn next_u32(&mut self) -> u32;
    /// The next double, uniform on `[0, 1)` with 53 random bits.
    fn next_f64(&mut self) -> f64;
    /// The next native output of the generator, zero-extended to 64 bits.
    fn next_raw(&mut self) -> u64;
}

macro_rules! forward_bitgen {
    ($t:ty) => {
        impl<B: BitGen + ?Sized> BitGen for $t {
            #[inline]
            fn next_u64(&mut self) -> u64 {
                (**self).next_u64()
            }
            #[inline]
            fn next_u32(&mut self) -> u32 {
                (**self).next_u32()
            }
            #[inline]
            fn next_f64(&mut self) -> f64 {
                (**self).next_f64()
            }
            #[inline]
            fn next_raw(&mut self) -> u64 {
                (**self).next_raw()
            }
        }
    };
}

forward_bitgen!(&mut B);
forward_bitgen!(Box<B>);

/// A bit generator that can be seeded from a [`SeedSequence`], like the classes
/// of `numpy.random`.
pub trait SeedableBitGen: BitGen + Sized {
    /// Name of the class in `numpy.random`.
    const NAME: &'static str;

    /// Creates the generator in the state that
    /// `numpy.random.<NAME>(seed_sequence)` starts in.
    fn from_seed_sequence(seed: &SeedSequence) -> Self;
}

/// Maps 64 random bits to a double on `[0, 1)` using the upper 53 bits.
#[inline]
pub fn uint64_to_double(rnd: u64) -> f64 {
    // The shifted value fits i64, whose conversion is a single instruction.
    ((rnd >> 11) as i64 as f64) * (1.0 / 9007199254740992.0)
}

/// Implements [`BitGen`] for a generator with 64-bit output that has a `next`
/// method and the fields `has_uint32` and `uinteger`.
macro_rules! impl_bitgen_64 {
    ($name:ty) => {
        impl $crate::bitgen::BitGen for $name {
            #[inline]
            fn next_u64(&mut self) -> u64 {
                self.next()
            }

            #[inline]
            fn next_u32(&mut self) -> u32 {
                if self.has_uint32 != 0 {
                    self.has_uint32 = 0;
                    return self.uinteger;
                }
                let next = self.next();
                self.has_uint32 = 1;
                self.uinteger = (next >> 32) as u32;
                next as u32
            }

            #[inline]
            fn next_f64(&mut self) -> f64 {
                $crate::bitgen::uint64_to_double(self.next())
            }

            #[inline]
            fn next_raw(&mut self) -> u64 {
                self.next()
            }
        }
    };
}
pub(crate) use impl_bitgen_64;

/// Signature of the integer producing members of `bitgen_t`.
pub type NextUint64Fn = unsafe extern "C" fn(state: *mut c_void) -> u64;
/// Signature of `bitgen_t.next_uint32`.
pub type NextUint32Fn = unsafe extern "C" fn(state: *mut c_void) -> u32;
/// Signature of `bitgen_t.next_double`.
pub type NextDoubleFn = unsafe extern "C" fn(state: *mut c_void) -> f64;

/// NumPy's `bitgen_t`: a state pointer plus four C callbacks.
///
/// The layout is identical to the C struct, so a pointer to a `CBitGen` can be
/// placed in a `"BitGenerator"` capsule, and the pointer found in such a capsule
/// can be read with [`CBitGen::from_ptr`].
///
/// Copies share one state. The type is neither `Send` nor `Sync` because
/// nothing here serialises access to that state; NumPy does it with the
/// generator's lock.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct CBitGen {
    state: *mut c_void,
    next_uint64: NextUint64Fn,
    next_uint32: NextUint32Fn,
    next_double: NextDoubleFn,
    next_raw: NextUint64Fn,
}

impl CBitGen {
    /// Bundles a state pointer with its callbacks.
    ///
    /// # Safety
    /// For as long as the value or a copy of it is used, each callback must be
    /// safe to call with `state` from the calling thread, and must not unwind.
    pub unsafe fn new(
        state: *mut c_void,
        next_uint64: NextUint64Fn,
        next_uint32: NextUint32Fn,
        next_double: NextDoubleFn,
        next_raw: NextUint64Fn,
    ) -> CBitGen {
        CBitGen {
            state,
            next_uint64,
            next_uint32,
            next_double,
            next_raw,
        }
    }

    /// Exposes a Rust generator through C callbacks.
    ///
    /// # Safety
    /// `generator` must point to a live `G` that does not move and is not
    /// accessed in any other way while a call through the result is running.
    pub unsafe fn from_generator<G: BitGen>(generator: *mut G) -> CBitGen {
        // SAFETY (all four): `new`'s contract makes the caller pass a pointer
        // that is valid and unaliased for the duration of the call.
        unsafe extern "C" fn next_uint64<G: BitGen>(state: *mut c_void) -> u64 {
            unsafe { (*state.cast::<G>()).next_u64() }
        }
        unsafe extern "C" fn next_uint32<G: BitGen>(state: *mut c_void) -> u32 {
            unsafe { (*state.cast::<G>()).next_u32() }
        }
        unsafe extern "C" fn next_double<G: BitGen>(state: *mut c_void) -> f64 {
            unsafe { (*state.cast::<G>()).next_f64() }
        }
        unsafe extern "C" fn next_raw<G: BitGen>(state: *mut c_void) -> u64 {
            unsafe { (*state.cast::<G>()).next_raw() }
        }
        CBitGen {
            state: generator.cast(),
            next_uint64: next_uint64::<G>,
            next_uint32: next_uint32::<G>,
            next_double: next_double::<G>,
            next_raw: next_raw::<G>,
        }
    }

    /// Copies the `bitgen_t` that `ptr` points to, for example the pointer held
    /// by a `"BitGenerator"` capsule. Returns `None` if a callback is null.
    ///
    /// # Safety
    /// `ptr` must point to a readable, initialised `bitgen_t` whose non-null
    /// callbacks satisfy the contract of [`CBitGen::new`].
    pub unsafe fn from_ptr(ptr: *const c_void) -> Option<CBitGen> {
        #[repr(C)]
        struct Raw {
            state: *mut c_void,
            next_uint64: Option<NextUint64Fn>,
            next_uint32: Option<NextUint32Fn>,
            next_double: Option<NextDoubleFn>,
            next_raw: Option<NextUint64Fn>,
        }
        // SAFETY: the caller guarantees a readable `bitgen_t`; `Raw` has that
        // layout and accepts null callbacks.
        let raw = unsafe { ptr.cast::<Raw>().read() };
        Some(CBitGen {
            state: raw.state,
            next_uint64: raw.next_uint64?,
            next_uint32: raw.next_uint32?,
            next_double: raw.next_double?,
            next_raw: raw.next_raw?,
        })
    }

    /// The opaque state pointer handed to every callback.
    pub fn state_ptr(&self) -> *mut c_void {
        self.state
    }

    /// The `next_uint64` callback.
    pub fn next_uint64_fn(&self) -> NextUint64Fn {
        self.next_uint64
    }

    /// The `next_uint32` callback.
    pub fn next_uint32_fn(&self) -> NextUint32Fn {
        self.next_uint32
    }

    /// The `next_double` callback.
    pub fn next_double_fn(&self) -> NextDoubleFn {
        self.next_double
    }

    /// The `next_raw` callback.
    pub fn next_raw_fn(&self) -> NextUint64Fn {
        self.next_raw
    }
}

impl BitGen for CBitGen {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        // SAFETY: every constructor requires callbacks that are safe to call
        // with `state`.
        unsafe { (self.next_uint64)(self.state) }
    }
    #[inline]
    fn next_u32(&mut self) -> u32 {
        // SAFETY: as in `next_u64`.
        unsafe { (self.next_uint32)(self.state) }
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        // SAFETY: as in `next_u64`.
        unsafe { (self.next_double)(self.state) }
    }
    #[inline]
    fn next_raw(&mut self) -> u64 {
        // SAFETY: as in `next_u64`.
        unsafe { (self.next_raw)(self.state) }
    }
}
