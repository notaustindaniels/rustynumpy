//! C long double by value. Rust has no stable primitive with either ABI.
//! SysV x86-64 uses memory for arguments and the x87 stack for returns.
//! AAPCS64 uses the whole SIMD register (two for a complex number).
//! Pass pointers across the Rust boundary, then marshal exactly once.

use super::{CLongDouble as Complex, LongDouble as Real};
use core::arch::{asm, naked_asm};
use core::ffi::c_char;

// These three bridges save the return address and result pointer outside
// the outgoing arguments. Only caller-saved registers are clobbered. Each
// argument slot contains a valid scalar, even for a shorter signature.
#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn real_call(_f: *const (), _in: *const Real, _out: *mut Real) {
    naked_asm!(
        "push rdx",
        "sub rsp,48",
        "movdqu xmm0,[rsi]",
        "movdqu xmm1,[rsi+16]",
        "movdqu xmm2,[rsi+32]",
        "movdqu [rsp],xmm0",
        "movdqu [rsp+16],xmm1",
        "movdqu [rsp+32],xmm2",
        "call rdi",
        "add rsp,48",
        "pop rdx",
        "fstp tbyte ptr [rdx]",
        "ret"
    );
}

#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn real_call(_f: *const (), _in: *const Real, _out: *mut Real) {
    naked_asm!(
        "stp x30,x2,[sp,#-16]!",
        "ldp q0,q1,[x1]",
        "ldr q2,[x1,#32]",
        "blr x0",
        "ldp x30,x2,[sp],#16",
        "str q0,[x2]",
        "ret"
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn complex_call(_f: *const (), _in: *const Complex, _out: *mut Complex) {
    naked_asm!(
        "push rdx",
        "sub rsp,64",
        "movdqu xmm0,[rsi]",
        "movdqu xmm1,[rsi+16]",
        "movdqu xmm2,[rsi+32]",
        "movdqu xmm3,[rsi+48]",
        "movdqu [rsp],xmm0",
        "movdqu [rsp+16],xmm1",
        "movdqu [rsp+32],xmm2",
        "movdqu [rsp+48],xmm3",
        "call rdi",
        "add rsp,64",
        "pop rdx",
        "fstp tbyte ptr [rdx]",
        "fstp tbyte ptr [rdx+16]",
        "ret"
    );
}

#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn complex_call(_f: *const (), _in: *const Complex, _out: *mut Complex) {
    naked_asm!(
        "stp x30,x2,[sp,#-16]!",
        "ldp q0,q1,[x1]",
        "ldp q2,q3,[x1,#32]",
        "blr x0",
        "ldp x30,x2,[sp],#16",
        "stp q0,q1,[x2]",
        "ret"
    );
}

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn parse_call(
    _s: *const c_char,
    _end: *mut *mut c_char,
    _out: *mut Real,
    _f: *const (),
    _locale: *mut core::ffi::c_void,
) {
    naked_asm!(
        "push rdx",
        "mov rdx,r8",
        "call rcx",
        "pop rdx",
        "fstp tbyte ptr [rdx]",
        "ret"
    );
}

#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn parse_call(
    _s: *const c_char,
    _end: *mut *mut c_char,
    _out: *mut Real,
    _f: *const (),
    _locale: *mut core::ffi::c_void,
) {
    naked_asm!(
        "stp x30,x2,[sp,#-16]!",
        "mov x2,x4",
        "blr x3",
        "ldp x30,x2,[sp],#16",
        "str q0,[x2]",
        "ret"
    );
}

pub(super) unsafe fn real(f: *const (), x: Real, y: Real, z: Real) -> Real {
    let mut out = Real::default();
    // SAFETY: the caller supplied a one-, two- or three-argument libm function.
    unsafe { real_call(f, [x, y, z].as_ptr(), &mut out) };
    out
}

pub(super) unsafe fn complex(f: *const (), x: Complex, y: Complex) -> Complex {
    let mut out = Complex::default();
    // SAFETY: the caller supplied a unary or binary complex libm function.
    unsafe { complex_call(f, [x, y].as_ptr(), &mut out) };
    out
}

pub(super) fn parse(s: &core::ffi::CStr) -> (Real, usize) {
    use core::ffi::c_void;
    use std::sync::OnceLock;

    unsafe extern "C" {
        fn newlocale(mask: i32, name: *const c_char, base: *mut c_void) -> *mut c_void;
        fn strtold_l();
        fn strtold();
    }
    struct Locale(*mut c_void);
    // SAFETY: newlocale creates a separate, immutable locale object. We
    // never mutate, install or free this process-lifetime C locale.
    unsafe impl Sync for Locale {}
    // SAFETY: the locale is not associated with a particular thread.
    unsafe impl Send for Locale {}
    static C_LOCALE: OnceLock<Locale> = OnceLock::new();
    let locale = C_LOCALE.get_or_init(|| {
        // A zero mask initializes every category to the POSIX default.
        // SAFETY: valid constant name and no previous locale to modify.
        Locale(unsafe { newlocale(0, c"C".as_ptr(), core::ptr::null_mut()) })
    });
    let function = if locale.0.is_null() {
        strtold as *const ()
    } else {
        strtold_l as *const ()
    };
    let mut end = core::ptr::null_mut();
    let mut out = Real::default();
    // SAFETY: strtold accepts a terminated C string, stores an end pointer
    // in that string and returns one long double.
    unsafe {
        parse_call(s.as_ptr(), &mut end, &mut out, function, locale.0);
        (out, end.offset_from(s.as_ptr()) as usize)
    }
}

#[cfg(target_arch = "x86_64")]
macro_rules! arithmetic {
    ($name:ident,$op:literal,$builtin:ident) => {
        #[inline]
        pub(super) fn $name(x:Real,y:Real)->Real {
            let mut out=Real::default();
            // SAFETY: two 80-bit loads, one operation and a store, with
            // no net stack use. Each pointer refers to a full scalar.
            unsafe{asm!(
                "fld tbyte ptr [{x}]", "fld tbyte ptr [{y}]", $op, "fstp tbyte ptr [{out}]",
                x=in(reg) &x,y=in(reg) &y,out=in(reg) &mut out,
                out("st(0)") _,out("st(1)") _,options(nostack,preserves_flags)
            )};
            out
        }
    }
}

// compiler_builtins also defines these symbols. Its software operations
// return the correct values but do not update FPSR. Request the system
// runtime's symbols on glibc so np.errstate sees the same flags as C.
#[cfg(target_arch = "aarch64")]
macro_rules! quad {
    ($builtin:ident) => {
        unsafe extern "C" {
            #[cfg(all(target_env = "gnu", not(target_feature = "crt-static")))]
            #[link_name = concat!(stringify!($builtin), "@GCC_3.0")]
            fn $builtin();
            #[cfg(any(not(target_env = "gnu"), target_feature = "crt-static"))]
            fn $builtin();
        }
    };
}

#[cfg(target_arch = "aarch64")]
macro_rules! arithmetic {
    ($name:ident,$op:literal,$builtin:ident) => {
        #[inline]
        pub(super) fn $name(x: Real, y: Real) -> Real {
            quad!($builtin);
            // SAFETY: libgcc implements these binary128 operations with
            // the same two-argument ABI as the long double libm functions.
            unsafe { real($builtin as *const (), x, y, Real::default()) }
        }
    };
}
arithmetic!(add, "faddp st(1),st(0)", __addtf3);
arithmetic!(sub, "fsubp st(1),st(0)", __subtf3);
arithmetic!(mul, "fmulp st(1),st(0)", __multf3);
arithmetic!(div, "fdivp st(1),st(0)", __divtf3);

#[cfg(target_arch = "x86_64")]
macro_rules! narrow {
    ($name:ident,$t:ty,$op:literal,$builtin:ident,$reg:literal) => {
        #[inline]
        pub(super) fn $name(x:Real)->$t {
            let mut out=0.0;
            // SAFETY: x87 rounds once directly to the destination width.
            unsafe{asm!(
                "fld tbyte ptr [{x}]",$op,
                x=in(reg) &x,out=in(reg) &mut out,
                out("st(0)") _,options(nostack,preserves_flags)
            )};
            out
        }
    }
}

#[cfg(target_arch = "aarch64")]
macro_rules! narrow {
    ($name:ident,$t:ty,$op:literal,$builtin:ident,$reg:literal) => {
        #[inline]
        pub(super) fn $name(x:Real)->$t {
            quad!($builtin);
            let result:$t;
            // SAFETY: binary128 in Q0, scalar result in S0 or D0.
            unsafe{asm!("ldr q0,[{x}]", "blr {f}",x=in(reg) &x,f=in(reg) $builtin as *const (),
                lateout("v0") result,clobber_abi("C"))};
            result
        }
    }
}
narrow!(to_f64, f64, "fstp qword ptr [{out}]", __trunctfdf2, "d0");
narrow!(to_f32, f32, "fstp dword ptr [{out}]", __trunctfsf2, "s0");

#[cfg(target_arch = "x86_64")]
#[unsafe(naked)]
unsafe extern "C" fn print_call(
    _s: *mut u8,
    _n: usize,
    _fmt: *const c_char,
    _digits: i32,
    _x: *const Real,
    _f: *const (),
) -> i32 {
    naked_asm!(
        "sub rsp,24",
        "movdqu xmm0,[r8]",
        "movdqu [rsp],xmm0",
        "xor eax,eax",
        "call r9",
        "add rsp,24",
        "ret"
    );
}
#[cfg(target_arch = "aarch64")]
#[unsafe(naked)]
unsafe extern "C" fn print_call(
    _s: *mut u8,
    _n: usize,
    _fmt: *const c_char,
    _digits: i32,
    _x: *const Real,
    _f: *const (),
) -> i32 {
    naked_asm!("ldr q0,[x4]", "br x5");
}

pub(super) fn print(x: Real, digits: i32, scientific: bool) -> String {
    unsafe extern "C" {
        fn snprintf();
    }
    let fmt = if scientific { c"%.*Le" } else { c"%.*Lg" };
    let mut buf = vec![0u8; digits as usize + 32];
    // SAFETY: the format describes an int and a long double; snprintf
    // can write at most the capacity supplied.
    let n = unsafe {
        print_call(
            buf.as_mut_ptr(),
            buf.len(),
            fmt.as_ptr(),
            digits,
            &x,
            snprintf as *const (),
        )
    };
    buf.truncate(n.max(0) as usize);
    String::from_utf8_lossy(&buf).into_owned()
}
