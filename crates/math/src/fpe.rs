//! Hardware floating point status flags (`npy_get_floatstatus` and friends in
//! `npymath/ieee754.cpp`, `common/float_status.hpp`).
//!
//! Every thread has its own flags. They are *sticky*: the CPU sets them when an
//! operation divides by zero, overflows, underflows or is invalid, and they stay set
//! until somebody clears them. A loop is therefore checked as a whole:
//!
//! ```
//! use rustynumpy_math::fpe::{self, FpFlags};
//!
//! fpe::clear();
//! let x = std::hint::black_box([1.0f64, 0.0]);
//! let mut quotients = [0.0f64; 2];
//! for (q, x) in quotients.iter_mut().zip(x) {
//!     *q = 1.0 / x;
//! }
//! std::hint::black_box(&mut quotients);
//! assert_eq!(fpe::take(), FpFlags::DIVIDE);
//! ```
//!
//! The compiler does not know that arithmetic has this side effect. Three rules keep
//! the flags meaningful:
//!
//! * [`clear`], [`get`] and [`raise`] are barriers for memory: loads and stores of a loop
//!   over array memory stay on their side, and with them the arithmetic in between.
//!   Results that live in registers only can still move; [`with`] pins them.
//! * Arithmetic on constants is done at compile time and sets nothing. Code that means
//!   to report an error uses [`raise`] instead of computing `inf - inf`.
//! * Vectorised comparisons may set [`FpFlags::INVALID`] for NaNs although the scalar form
//!   does not. Loops of comparisons, `maximum`, `sign`, ... end with [`clear`], as NumPy's do.

#[cfg(all(any(target_arch = "x86_64", target_arch = "aarch64"), not(miri)))]
use std::arch::asm;
use std::fmt;
use std::hint::black_box;
use std::ops::{BitOr, BitOrAssign};

/// A set of floating point errors, with NumPy's bit values (`NPY_FPE_*`).
#[derive(Clone, Copy, Default, PartialEq, Eq, Hash)]
pub struct FpFlags(u8);

impl FpFlags {
    /// No error.
    pub const EMPTY: FpFlags = FpFlags(0);
    /// A finite number was divided by zero, or a function has a pole at its argument.
    pub const DIVIDE: FpFlags = FpFlags(1);
    /// A finite result is too large for the type.
    pub const OVERFLOW: FpFlags = FpFlags(2);
    /// A nonzero result is so small that it lost precision.
    pub const UNDERFLOW: FpFlags = FpFlags(4);
    /// The operation has no meaningful result.
    pub const INVALID: FpFlags = FpFlags(8);
    /// All four errors.
    pub const ALL: FpFlags = FpFlags(15);

    /// The flags as an integer, as passed to `np.seterrcall` handlers.
    pub const fn bits(self) -> u8 {
        self.0
    }
    /// Flags from their integer value; unknown bits are dropped.
    pub const fn from_bits_truncate(bits: u8) -> FpFlags {
        FpFlags(bits & 15)
    }
    /// True if every flag of `other` is set.
    pub const fn contains(self, other: FpFlags) -> bool {
        self.0 & other.0 == other.0
    }
    /// True if a flag of `other` is set.
    pub const fn intersects(self, other: FpFlags) -> bool {
        self.0 & other.0 != 0
    }
    /// The flags set in either operand.
    pub const fn union(self, other: FpFlags) -> FpFlags {
        FpFlags(self.0 | other.0)
    }
    /// The flags that are set here but not in `other`.
    pub const fn difference(self, other: FpFlags) -> FpFlags {
        FpFlags(self.0 & !other.0)
    }
    /// True if no flag is set.
    pub const fn is_empty(self) -> bool {
        self.0 == 0
    }
}

impl BitOr for FpFlags {
    type Output = FpFlags;
    fn bitor(self, other: FpFlags) -> FpFlags {
        self.union(other)
    }
}

impl BitOrAssign for FpFlags {
    fn bitor_assign(&mut self, other: FpFlags) {
        *self = self.union(other);
    }
}

impl fmt::Debug for FpFlags {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let names = [
            (FpFlags::DIVIDE, "DIVIDE"),
            (FpFlags::OVERFLOW, "OVERFLOW"),
            (FpFlags::UNDERFLOW, "UNDERFLOW"),
            (FpFlags::INVALID, "INVALID"),
        ];
        let mut set = names.iter().filter(|(flag, _)| self.contains(*flag)).map(|(_, name)| *name);
        f.write_str(set.next().unwrap_or("EMPTY"))?;
        set.try_for_each(|name| write!(f, " | {name}"))
    }
}

/// Clears the flags of this thread.
#[inline]
pub fn clear() {
    take();
}

/// The flags raised on this thread since they were last cleared.
#[inline]
pub fn get() -> FpFlags {
    status::get()
}

/// Reads the flags and clears them.
#[inline]
pub fn take() -> FpFlags {
    // Writing the status register is much slower than reading it.
    let flags = status::get();
    if !flags.is_empty() {
        status::clear();
    }
    flags
}

/// Sets flags, in addition to those already set. Does nothing for [`FpFlags::EMPTY`].
#[inline]
pub fn raise(flags: FpFlags) {
    if !flags.is_empty() {
        status::raise(flags);
    }
}

/// Runs `f` and returns its result with the errors it raised. The flags that were set
/// before are still set afterwards; those raised by `f` are not added to them.
#[inline]
pub fn with<R>(f: impl FnOnce() -> R) -> (R, FpFlags) {
    let before = take();
    // `black_box` makes the inputs unknown before `f` runs, and forces the result into
    // memory after it, so that the arithmetic cannot leave this function.
    let result = black_box(black_box(f)());
    let raised = take();
    raise(before);
    (result, raised)
}

/// Keeps arithmetic with a number inside the branch that contains this call.
///
/// ```
/// use rustynumpy_math::fpe::{self, FpFlags, guarded};
///
/// let square_unless_small = |x: f64| if x > 1e-150 { guarded(x) * x } else { 0.0 };
/// let (y, raised) = fpe::with(|| square_unless_small(1e-200));
/// assert_eq!((y, raised), (0.0, FpFlags::EMPTY));
/// ```
///
/// To the compiler it is harmless to compute both sides of an `if` and select one, but if
/// the condition was there to avoid an error, its flag is raised after all. The number that
/// this function returns only exists inside the branch.
#[inline(always)]
pub fn guarded<F: Pin>(x: F) -> F {
    x.pin()
}

/// Numbers that [`guarded`] accepts.
pub trait Pin: Copy {
    /// The number itself; the compiler does not know that.
    fn pin(self) -> Self;
    /// The number itself; to the compiler it depends on `other`, so that arithmetic with it
    /// cannot be combined with the arithmetic that produced `other`.
    fn pin_after(self, other: Self) -> Self;
}

macro_rules! pin {
    ($($t:ident)*) => {$(
        impl Pin for $t {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            #[inline(always)]
            fn pin(mut self) -> $t {
                // SAFETY: does nothing. Without the option `pure` it is not executed on
                // paths where the source does not.
                unsafe {
                    asm!("/* {} */", inout(xmm_reg) self, options(nomem, nostack, preserves_flags));
                }
                self
            }
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            #[inline(always)]
            fn pin_after(mut self, other: $t) -> $t {
                // SAFETY: does nothing.
                unsafe {
                    asm!("/* {} {} */", inout(xmm_reg) self, in(xmm_reg) other,
                         options(nomem, nostack, preserves_flags));
                }
                self
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            #[inline(always)]
            fn pin(mut self) -> $t {
                // SAFETY: as above.
                unsafe {
                    asm!("/* {:v} */", inout(vreg) self, options(nomem, nostack, preserves_flags));
                }
                self
            }
            #[cfg(all(target_arch = "aarch64", not(miri)))]
            #[inline(always)]
            fn pin_after(mut self, other: $t) -> $t {
                // SAFETY: does nothing.
                unsafe {
                    asm!("/* {:v} {:v} */", inout(vreg) self, in(vreg) other,
                         options(nomem, nostack, preserves_flags));
                }
                self
            }
            #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
            #[inline(always)]
            fn pin_after(self, other: $t) -> $t {
                black_box((self, other)).0
            }
            #[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
            #[inline(always)]
            fn pin(self) -> $t {
                black_box(self)
            }
        }
    )*};
}
pin!(f32 f64);

// None of the `asm!` blocks below says `nomem`: the compiler has to assume that they read
// and write any memory it does not own exclusively, so it can move neither the loads
// nor the stores of a loop over array memory across them. Arithmetic is ordered through
// the loads that feed it and the stores that consume it. `preserves_flags` is absent as
// well: that is what permits changing the exception flags. Rounding mode and exception
// masks, which Rust requires to be left alone, are written back unchanged.

#[cfg(all(target_arch = "x86_64", not(miri)))]
mod status {
    //! SSE arithmetic reports in MXCSR; the x87 status word matters too because glibc
    //! still raises some errors there. Both have the same layout in their low six bits.

    use super::FpFlags;
    use std::arch::asm;

    /// Invalid, zero divide, overflow, underflow; neither denormal (2) nor inexact (32).
    const MASK: u32 = 0b01_1101;

    fn read() -> (u32, u16) {
        let mut mxcsr = 0u32;
        let x87: u16;
        // SAFETY: stores four bytes into `mxcsr` and the status word into a register.
        unsafe {
            asm!("stmxcsr [{}]", "fnstsw ax", in(reg) &mut mxcsr, out("ax") x87, options(nostack));
        }
        (mxcsr, x87)
    }

    fn write_mxcsr(value: u32) {
        // SAFETY: `value` comes from `read`, so that no reserved bit is set, and differs
        // in exception flags only.
        unsafe { asm!("ldmxcsr [{}]", in(reg) &value, options(nostack)) };
    }

    #[inline]
    pub fn get() -> FpFlags {
        let (mxcsr, x87) = read();
        let bits = mxcsr | x87 as u32;
        // Hardware: invalid 1, zero divide 4, overflow 8, underflow 16.
        FpFlags((bits >> 2 & 7 | (bits & 1) << 3) as u8)
    }

    #[inline]
    pub fn clear() {
        let (mxcsr, x87) = read();
        if x87 as u32 & MASK != 0 {
            // SAFETY: resets the x87 exception flags and nothing else.
            unsafe { asm!("fnclex", options(nostack)) };
        }
        write_mxcsr(mxcsr & !MASK);
    }

    #[inline]
    pub fn raise(flags: FpFlags) {
        let bits = flags.0 as u32;
        write_mxcsr(read().0 | (bits & 7) << 2 | bits >> 3);
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
mod status {
    //! FPSR: invalid 1, zero divide 2, overflow 4, underflow 8.

    use super::FpFlags;
    use std::arch::asm;

    fn read() -> u64 {
        let fpsr: u64;
        // SAFETY: reading the status register has no side effect.
        unsafe { asm!("mrs {}, fpsr", out(reg) fpsr, options(nostack)) };
        fpsr
    }

    fn write(fpsr: u64) {
        // SAFETY: the value comes from `read` and differs in exception flags only.
        unsafe { asm!("msr fpsr, {}", in(reg) fpsr, options(nostack)) };
    }

    #[inline]
    pub fn get() -> FpFlags {
        let bits = read();
        FpFlags((bits >> 1 & 7 | (bits & 1) << 3) as u8)
    }

    #[inline]
    pub fn clear() {
        write(read() & !15);
    }

    #[inline]
    pub fn raise(flags: FpFlags) {
        let bits = flags.0 as u64;
        write(read() | (bits & 7) << 1 | bits >> 3);
    }
}

#[cfg(any(miri, not(any(target_arch = "x86_64", target_arch = "aarch64"))))]
mod status {
    //! No access to the hardware flags: only errors reported through `raise` are seen.

    use super::FpFlags;
    use std::cell::Cell;

    thread_local! {
        static FLAGS: Cell<FpFlags> = const { Cell::new(FpFlags::EMPTY) };
    }

    pub fn get() -> FpFlags {
        FLAGS.get()
    }

    pub fn clear() {
        FLAGS.set(FpFlags::EMPTY);
    }

    pub fn raise(flags: FpFlags) {
        FLAGS.set(FLAGS.get() | flags);
    }
}
