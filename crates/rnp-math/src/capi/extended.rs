//! Incoming long double arguments and returns for the public math functions.
//! See extended/abi.rs for the opposite direction (outgoing calls to libm).
//! An ordinary Rust function works on pointers while these small adapters
//! implement the target's long double and complex long double conventions.

use crate::{CLongDouble, LongDouble};

#[inline]
pub(super) unsafe fn scalar(ptr: *const LongDouble, i: usize) -> LongDouble {
    #[cfg(target_arch = "x86_64")]
    {
        // C may leave the six padding bytes uninitialized.
        let mut bytes = [0u8; 16];
        // SAFETY: the wrapper only requests argument components in its signature.
        unsafe {
            std::ptr::copy_nonoverlapping(ptr.add(i).cast::<u8>(), bytes.as_mut_ptr(), 10);
        }
        LongDouble::from_ne_bytes(bytes)
    }
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: all sixteen bytes belong to a single argument register.
        unsafe { ptr.add(i).read() }
    }
}

#[inline]
pub(super) unsafe fn pair(ptr: *const LongDouble, i: usize) -> CLongDouble {
    // SAFETY: complex arguments consist of two consecutive scalar components.
    unsafe { CLongDouble::new(scalar(ptr, 2 * i), scalar(ptr, 2 * i + 1)) }
}

macro_rules! evaluate {
    (real, $op:path, $p:ident, $out:ident, $extra:ident) => {
        $out.write($op(extended::scalar($p, 0)))
    };
    (real2, $op:path, $p:ident, $out:ident, $extra:ident) => {
        $out.write($op(extended::scalar($p, 0), extended::scalar($p, 1)))
    };
    (magnitude, $op:path, $p:ident, $out:ident, $extra:ident) => {
        $out.write($op(extended::pair($p, 0)))
    };
    (complex, $op:path, $p:ident, $out:ident, $extra:ident) => {
        $out.cast::<crate::CLongDouble>()
            .write($op(extended::pair($p, 0)))
    };
    (complex2, $op:path, $p:ident, $out:ident, $extra:ident) => {
        $out.cast::<crate::CLongDouble>()
            .write($op(extended::pair($p, 0), extended::pair($p, 1)))
    };
    (split, $op:path, $p:ident, $out:ident, $extra:ident) => {{
        let (a, b) = $op(extended::scalar($p, 0));
        $out.write(a);
        $extra.write(b);
    }};
    (divmod, $op:path, $p:ident, $out:ident, $extra:ident) => {{
        let (a, b) = $op(extended::scalar($p, 0), extended::scalar($p, 1));
        $out.write(a);
        $extra.write(b);
    }};
}

#[cfg(target_arch = "x86_64")]
macro_rules! imaginary {
    (complex) => {
        "fld tbyte ptr [rsp+16]"
    };
    (complex2) => {
        "fld tbyte ptr [rsp+16]"
    };
    ($real:ident) => {
        ""
    };
}

#[cfg(target_arch = "aarch64")]
macro_rules! imaginary {
    (complex) => {
        "ldr q1, [sp, #96]"
    };
    (complex2) => {
        "ldr q1, [sp, #96]"
    };
    ($real:ident) => {
        ""
    };
}

macro_rules! long {
    ($name:ident, $kind:ident, $op:path) => {
        mod $name {
            use super::*;
            use crate::LongDouble;

            unsafe extern "C" fn compute(args: *const LongDouble, out: *mut LongDouble, _extra: *mut LongDouble) {
                // SAFETY: the native entry point forwards its arguments,
                // a 32-byte result area and the optional output pointer.
                unsafe { evaluate!($kind, $op, args, out, _extra) }
            }

            #[unsafe(no_mangle)]
            #[unsafe(naked)]
            unsafe extern "C" fn $name() {
                // SysV AMD64 passes long doubles on the stack. RDI holds
                // the optional pointer. Return real in ST0, imaginary in ST1.
                #[cfg(target_arch = "x86_64")]
                core::arch::naked_asm!(
                    "sub rsp,40",
                    "mov rdx,rdi",
                    "lea rdi,[rsp+48]",
                    "mov rsi,rsp",
                    "call {compute}",
                    imaginary!($kind),
                    "fld tbyte ptr [rsp]",
                    "add rsp,40",
                    "ret",
                    compute = sym compute,
                );
                // AAPCS64 uses one vector register per component. X0 holds
                // the optional pointer, X30 the return address.
                #[cfg(target_arch = "aarch64")]
                core::arch::naked_asm!(
                    "stp x29,x30,[sp,#-112]!",
                    "mov x2,x0",
                    "add x0,sp,#16",
                    "stp q0,q1,[x0]",
                    "stp q2,q3,[x0,#32]",
                    "add x1,sp,#80",
                    "bl {compute}",
                    "ldr q0,[sp,#80]",
                    imaginary!($kind),
                    "ldp x29,x30,[sp],#112",
                    "ret",
                    compute = sym compute,
                );
            }
        }
    };
}
