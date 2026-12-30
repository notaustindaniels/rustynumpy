//! Access to the CPU's floating point exception flags.
//!
//! NumPy reports `divide by zero`, `overflow`, `underflow` and `invalid value`
//! by clearing the hardware flags before an inner loop and reading them back
//! afterwards. Rust offers no portable API for that, so this module talks to
//! MXCSR (x86-64) or FPSR (AArch64) directly. Other targets fall back to a
//! thread-local software register, which still records explicit `raise` calls.
//!
//! The `asm!` blocks deliberately omit `nomem`: they act as compiler barriers,
//! so element stores that precede [`get`] are complete before the flags are read
//! and loads that follow [`clear`] are not hoisted above it.

use core::hint::black_box;

/// A set of floating point exception flags, numbered like NumPy's `NPY_FPE_*`.
#[derive(Clone, Copy, PartialEq, Eq, Default, Debug)]
pub struct FpFlags(pub u32);

impl FpFlags {
    pub const NONE: FpFlags = FpFlags(0);
    pub const DIVIDE_BY_ZERO: FpFlags = FpFlags(1);
    pub const OVERFLOW: FpFlags = FpFlags(2);
    pub const UNDERFLOW: FpFlags = FpFlags(4);
    pub const INVALID: FpFlags = FpFlags(8);
    pub const ALL: FpFlags = FpFlags(15);

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }

    #[inline]
    pub const fn contains(self, other: FpFlags) -> bool {
        self.0 & other.0 == other.0
    }

    #[inline]
    pub const fn union(self, other: FpFlags) -> FpFlags {
        FpFlags(self.0 | other.0)
    }
}

impl core::ops::BitOr for FpFlags {
    type Output = FpFlags;
    #[inline]
    fn bitor(self, rhs: FpFlags) -> FpFlags {
        self.union(rhs)
    }
}

impl core::ops::BitOrAssign for FpFlags {
    #[inline]
    fn bitor_assign(&mut self, rhs: FpFlags) {
        *self = self.union(rhs);
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod imp {
    use super::FpFlags;
    use core::arch::asm;

    // MXCSR status bits.
    const IE: u32 = 1 << 0;
    const ZE: u32 = 1 << 2;
    const OE: u32 = 1 << 3;
    const UE: u32 = 1 << 4;
    const STATUS: u32 = 0x3f;

    #[inline]
    fn read() -> u32 {
        let mut csr: u32 = 0;
        // SAFETY: stores the 32-bit MXCSR register to a live stack slot.
        unsafe { asm!("stmxcsr [{}]", in(reg) &raw mut csr, options(nostack, preserves_flags)) };
        csr
    }

    #[inline]
    fn write(csr: u32) {
        // SAFETY: only status bits of a value read from MXCSR are modified, so
        // rounding mode and exception masks keep the values Rust relies on.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &raw const csr, options(nostack)) };
    }

    #[inline]
    pub fn get() -> FpFlags {
        let mut csr = read();
        if crate::NATIVE_EXTENDED {
            let status: u16;
            // SAFETY: the x87 status word uses the same flag positions as
            // MXCSR. The instruction writes only the AX register.
            unsafe { asm!("fnstsw ax",out("ax") status,options(nostack,preserves_flags)) };
            csr |= u32::from(status);
        }
        FpFlags(
            ((csr & ZE != 0) as u32)
                | ((csr & OE != 0) as u32) << 1
                | ((csr & UE != 0) as u32) << 2
                | ((csr & IE != 0) as u32) << 3,
        )
    }

    #[inline]
    pub fn clear() {
        let csr = read();
        if csr & STATUS != 0 {
            write(csr & !STATUS);
        }
        if crate::NATIVE_EXTENDED {
            // SAFETY: clear x87 exception status without changing its
            // precision, rounding mode, registers or exception masks.
            unsafe { asm!("fnclex", options(nostack, preserves_flags)) };
        }
    }

    #[inline]
    pub fn raise(flags: FpFlags) {
        let mut csr = read();
        let before = csr;
        if flags.contains(FpFlags::DIVIDE_BY_ZERO) {
            csr |= ZE;
        }
        if flags.contains(FpFlags::OVERFLOW) {
            csr |= OE;
        }
        if flags.contains(FpFlags::UNDERFLOW) {
            csr |= UE;
        }
        if flags.contains(FpFlags::INVALID) {
            csr |= IE;
        }
        if csr != before {
            write(csr);
        }
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod imp {
    use super::FpFlags;
    use core::arch::asm;

    // FPSR cumulative exception bits.
    const IOC: u64 = 1 << 0;
    const DZC: u64 = 1 << 1;
    const OFC: u64 = 1 << 2;
    const UFC: u64 = 1 << 3;
    const STATUS: u64 = 0x9f;

    #[inline]
    fn read() -> u64 {
        let fpsr: u64;
        // SAFETY: reads a status register.
        unsafe { asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack, preserves_flags)) };
        fpsr
    }

    #[inline]
    fn write(fpsr: u64) {
        // SAFETY: only cumulative exception bits are changed.
        unsafe { asm!("msr fpsr, {}", in(reg) fpsr, options(nostack)) };
    }

    #[inline]
    pub fn get() -> FpFlags {
        let s = read();
        FpFlags(
            ((s & DZC != 0) as u32)
                | ((s & OFC != 0) as u32) << 1
                | ((s & UFC != 0) as u32) << 2
                | ((s & IOC != 0) as u32) << 3,
        )
    }

    #[inline]
    pub fn clear() {
        let s = read();
        if s & STATUS != 0 {
            write(s & !STATUS);
        }
    }

    #[inline]
    pub fn raise(flags: FpFlags) {
        let mut s = read();
        if flags.contains(FpFlags::DIVIDE_BY_ZERO) {
            s |= DZC;
        }
        if flags.contains(FpFlags::OVERFLOW) {
            s |= OFC;
        }
        if flags.contains(FpFlags::UNDERFLOW) {
            s |= UFC;
        }
        if flags.contains(FpFlags::INVALID) {
            s |= IOC;
        }
        write(s);
    }
}

/// Without access to the flags of the processor, only those of [`raise`] exist. Miri does not
/// know them either.
#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod imp {
    use super::FpFlags;
    use std::cell::Cell;

    thread_local!(static FLAGS: Cell<u32> = const { Cell::new(0) });

    pub fn get() -> FpFlags {
        FpFlags(FLAGS.with(Cell::get))
    }
    pub fn clear() {
        FLAGS.with(|f| f.set(0));
    }
    pub fn raise(flags: FpFlags) {
        FLAGS.with(|f| f.set(f.get() | flags.0));
    }
}

/// Reads the pending exception flags without clearing them.
#[inline]
pub fn get() -> FpFlags {
    imp::get()
}

/// Clears all pending exception flags.
#[inline]
pub fn clear() {
    imp::clear()
}

/// Reads the pending exception flags, then clears them.
#[inline]
pub fn take() -> FpFlags {
    let flags = imp::get();
    if !flags.is_empty() {
        imp::clear();
    }
    flags
}

/// Marks exceptions as having occurred. Never traps.
#[inline]
pub fn raise(flags: FpFlags) {
    imp::raise(flags)
}

/// Makes `flags`, usually from an earlier call of [`get`], the only pending ones.
#[inline]
pub fn restore(flags: FpFlags) {
    if get() != flags {
        clear();
        raise(flags);
    }
}

/// Reads the pending flags once `value` has been computed
/// (`npy_get_floatstatus_barrier`).
///
/// [`get`] is only ordered against memory accesses. A result that still lives in
/// a register has no such tie, so the compiler may compute it after the flags
/// were read. Loops that store their results through a pointer do not need this.
#[inline]
pub fn get_barrier<T: ?Sized>(value: &T) -> FpFlags {
    black_box(value);
    imp::get()
}

/// Reads and clears the pending flags once `value` has been computed
/// (`npy_clear_floatstatus_barrier`).
#[inline]
pub fn take_barrier<T: ?Sized>(value: &T) -> FpFlags {
    black_box(value);
    take()
}

/// Runs `f` with clear flags and returns its result with the flags it raised.
///
/// The compiler can neither start evaluating `f` early nor finish it late. Flags
/// raised by `f` stay pending; flags pending before the call are lost.
#[inline]
pub fn capture<R>(f: impl FnOnce() -> R) -> (R, FpFlags) {
    clear();
    // Hiding the closure hides what it captured, so nothing in it can have been
    // computed ahead of `clear`.
    let result = black_box(f)();
    let flags = get_barrier(&result);
    (result, flags)
}

/// Runs `f`, discarding the flags it raises and keeping those pending before.
///
/// Loops over functions that never raise anything still need this, or a [`clear`]
/// at the end as in NumPy. Vectorised code raises `invalid` when it compares a NaN
/// with `<` or `>`, or when it computes both sides of a branch.
#[inline]
pub fn suppress<R>(f: impl FnOnce() -> R) -> R {
    let before = get();
    let result = f();
    black_box(&result);
    restore(before);
    result
}

#[inline]
pub fn raise_divide_by_zero() {
    raise(FpFlags::DIVIDE_BY_ZERO)
}

#[inline]
pub fn raise_overflow() {
    raise(FpFlags::OVERFLOW)
}

#[inline]
pub fn raise_underflow() {
    raise(FpFlags::UNDERFLOW)
}

#[inline]
pub fn raise_invalid() {
    raise(FpFlags::INVALID)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hardware_flags_are_visible() {
        clear();
        assert_eq!(get(), FpFlags::NONE);
        black_box(black_box(1.0f64) / black_box(0.0));
        assert_eq!(take(), FpFlags::DIVIDE_BY_ZERO);
        assert_eq!(get(), FpFlags::NONE);
        black_box(black_box(0.0f64) / black_box(0.0));
        assert_eq!(take(), FpFlags::INVALID);
        black_box(black_box(1e300f64) * black_box(1e300));
        assert_eq!(take(), FpFlags::OVERFLOW);
        black_box(black_box(1e-300f64) * black_box(1e-300));
        assert_eq!(take(), FpFlags::UNDERFLOW);
    }

    #[test]
    fn capture_isolates_the_closure() {
        raise_overflow();
        let (a, b) = (1.0f64, 0.0f64);
        let (q, flags) = capture(|| a / b);
        assert_eq!((q, flags), (f64::INFINITY, FpFlags::DIVIDE_BY_ZERO));
        let (q, flags) = capture(|| a + b);
        assert_eq!((q, flags), (1.0, FpFlags::NONE));
        raise_invalid();
        assert_eq!(take_barrier(&q), FpFlags::INVALID);
        assert_eq!(get_barrier(&q), FpFlags::NONE);
    }

    #[test]
    fn suppress_keeps_only_what_was_pending() {
        clear();
        raise_overflow();
        let q = suppress(|| black_box(1.0f64) / black_box(0.0));
        assert_eq!((q, take()), (f64::INFINITY, FpFlags::OVERFLOW));
    }

    #[test]
    fn restore_replaces_what_is_pending() {
        clear();
        raise_invalid();
        restore(FpFlags::OVERFLOW | FpFlags::UNDERFLOW);
        assert_eq!(get(), FpFlags::OVERFLOW | FpFlags::UNDERFLOW);
        restore(FpFlags::NONE);
        assert_eq!(get(), FpFlags::NONE);
    }

    #[test]
    fn raise_accumulates() {
        clear();
        raise_invalid();
        raise_overflow();
        assert_eq!(take(), FpFlags::INVALID | FpFlags::OVERFLOW);
    }
}
