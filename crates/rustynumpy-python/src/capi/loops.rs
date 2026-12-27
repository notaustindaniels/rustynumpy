//! The generic inner loops in __ufunc_api.h. These receive a scalar callback
//! as their data pointer. Numeric callbacks may run without the GIL.

use super::*;
use rustynumpy_core::math::f16 as Half;

pub(super) fn install(u: &mut [Ptr]) {
    slots!(u,
        4 => real::<f32, f64, false>,
        5 => real::<f64, f64, false>,
        6 => real::<f32, f32, false>,
        7 => extended::<false>,
        8 => complex::<f32, f64, false>,
        9 => complex::<f32, f32, false>,
        10 => complex::<f64, f64, false>,
        11 => complex::<Extended, Extended, false>,
        12 => objects::<1, false>,
        13 => real::<f32, f64, true>,
        14 => real::<f32, f32, true>,
        15 => real::<f64, f64, true>,
        16 => extended::<true>,
        17 => complex::<f32, f64, true>,
        18 => complex::<f64, f64, true>,
        19 => complex::<f32, f32, true>,
        20 => complex::<Extended, Extended, true>,
        21 => objects::<2, false>,
        22 => objects::<1, true>,
        23 => objects::<2, true>,
        24 => pyfunc,
        33 => real::<Half, Half, false>,
        34 => real::<Half, f32, false>,
        35 => real::<Half, f64, false>,
        36 => real::<Half, Half, true>,
        37 => real::<Half, f32, true>,
        38 => real::<Half, f64, true>,
    );
}

trait Convert<T>: Copy {
    fn widen(self) -> T;
    fn narrow(value: T) -> Self;
}

impl<T: Copy> Convert<T> for T {
    fn widen(self) -> T {
        self
    }
    fn narrow(value: T) -> Self {
        value
    }
}

impl Convert<f32> for Half {
    fn widen(self) -> f32 {
        self.to_f32()
    }
    fn narrow(value: f32) -> Self {
        Self::from_f32(value)
    }
}
impl Convert<f64> for Half {
    fn widen(self) -> f64 {
        self.to_f64()
    }
    fn narrow(value: f64) -> Self {
        Self::from_f64(value)
    }
}
impl Convert<f64> for f32 {
    fn widen(self) -> f64 {
        self as f64
    }
    fn narrow(value: f64) -> Self {
        value as f32
    }
}

/// Do the arithmetic in bytes so negative, zero and non-unit strides work.
#[inline]
unsafe fn at(args: *mut *mut u8, steps: *const isize, k: usize, i: isize) -> *mut u8 {
    // SAFETY: the iteration contract gives a base and stride per operand.
    unsafe { (*args.add(k)).wrapping_offset((*steps.add(k)).wrapping_mul(i)) }
}

unsafe extern "C" fn real<S: Convert<T>, T: Copy, const BINARY: bool>(
    args: *mut *mut u8,
    dims: *const isize,
    steps: *const isize,
    func: Ptr,
) {
    // SAFETY: the slot specifies exactly the type and arity of func. All
    // inputs are loaded before writing an aliased output.
    unsafe {
        for i in 0..*dims {
            let get = |k| at(args, steps, k, i).cast::<S>().read_unaligned().widen();
            let value = if BINARY {
                let f: unsafe extern "C" fn(T, T) -> T = std::mem::transmute(func);
                f(get(0), get(1))
            } else {
                let f: unsafe extern "C" fn(T) -> T = std::mem::transmute(func);
                f(get(0))
            };
            at(args, steps, 1 + BINARY as usize, i)
                .cast::<S>()
                .write_unaligned(S::narrow(value));
        }
    }
}

unsafe extern "C" fn complex<S: Convert<T>, T: Copy + Default, const BINARY: bool>(
    args: *mut *mut u8,
    dims: *const isize,
    steps: *const isize,
    func: Ptr,
) {
    // SAFETY: complex callbacks use pointers to pairs of real components
    // and assign both components of the output.
    unsafe {
        for i in 0..*dims {
            let get = |k| {
                at(args, steps, k, i)
                    .cast::<[S; 2]>()
                    .read_unaligned()
                    .map(S::widen)
            };
            let mut a = get(0);
            let mut out = [T::default(); 2];
            if BINARY {
                let f: unsafe extern "C" fn(*mut T, *mut T, *mut T) = std::mem::transmute(func);
                let mut b = get(1);
                f(a.as_mut_ptr(), b.as_mut_ptr(), out.as_mut_ptr());
            } else {
                let f: unsafe extern "C" fn(*mut T, *mut T) = std::mem::transmute(func);
                f(a.as_mut_ptr(), out.as_mut_ptr());
            }
            at(args, steps, 1 + BINARY as usize, i)
                .cast::<[S; 2]>()
                .write_unaligned(out.map(S::narrow));
        }
    }
}

#[cfg(any(windows, all(target_arch = "aarch64", target_vendor = "apple")))]
type Extended = f64;
#[cfg(any(windows, all(target_arch = "aarch64", target_vendor = "apple")))]
use real64::extended;
#[cfg(any(windows, all(target_arch = "aarch64", target_vendor = "apple")))]
mod real64 {
    use super::*;
    pub(super) unsafe extern "C" fn extended<const BINARY: bool>(
        args: *mut *mut u8,
        dims: *const isize,
        steps: *const isize,
        func: Ptr,
    ) {
        // SAFETY: long double and double have identical ABIs here.
        unsafe { real::<f64, f64, BINARY>(args, dims, steps, func) }
    }
}

#[cfg(not(any(windows, all(target_arch = "aarch64", target_vendor = "apple"))))]
use extended_abi::{Extended, extended};
#[cfg(not(any(windows, all(target_arch = "aarch64", target_vendor = "apple"))))]
mod extended_abi {
    use super::*;

    #[repr(C, align(16))]
    #[derive(Clone, Copy, Default)]
    pub(super) struct Extended([u8; 16]);

    pub(super) unsafe extern "C" fn extended<const BINARY: bool>(
        args: *mut *mut u8,
        dims: *const isize,
        steps: *const isize,
        func: Ptr,
    ) {
        // SAFETY: operands are platform long doubles. With a unary callback
        // the second argument is ignored by the C calling convention.
        unsafe {
            for i in 0..*dims {
                call(
                    func,
                    at(args, steps, 0, i),
                    at(args, steps, BINARY as usize, i),
                    at(args, steps, 1 + BINARY as usize, i),
                );
            }
        }
    }

    // The x86-64 SysV ABI passes 80-bit scalars in 16-byte stack slots and
    // returns in ST(0). Rust has no scalar type with this calling convention.
    #[cfg(target_arch = "x86_64")]
    #[unsafe(naked)]
    unsafe extern "C" fn call(_func: Ptr, _x: *const u8, _y: *const u8, _out: *mut u8) {
        core::arch::naked_asm!(
            "push rcx",
            "sub rsp, 32",
            "movdqu xmm0, [rsi]",
            "movdqu xmm1, [rdx]",
            "movdqu [rsp], xmm0",
            "movdqu [rsp+16], xmm1",
            "call rdi",
            "add rsp, 32",
            "pop rcx",
            "fstp tbyte ptr [rcx]",
            "ret"
        );
    }

    // AAPCS64 passes IEEE binary128 in the full vector registers.
    #[cfg(target_arch = "aarch64")]
    #[unsafe(naked)]
    unsafe extern "C" fn call(_func: Ptr, _x: *const u8, _y: *const u8, _out: *mut u8) {
        core::arch::naked_asm!(
            "stp x30, x3, [sp, #-16]!",
            "ldr q0, [x1]",
            "ldr q1, [x2]",
            "blr x0",
            "ldp x30, x3, [sp], #16",
            "str q0, [x3]",
            "ret"
        );
    }
}

unsafe fn read_object<'py>(py: Python<'py>, ptr: *const u8) -> Obj<'py> {
    // SAFETY: a borrowed, possibly uninitialized (NULL) object element.
    unsafe { Bound::from_borrowed_ptr_or_opt(py, ptr.cast::<Object>().read_unaligned()) }
        .unwrap_or_else(|| py.None().into_bound(py))
}

unsafe fn replace_object(ptr: *mut u8, value: Obj<'_>) {
    // SAFETY: replace the pointer before releasing the previous value.
    unsafe {
        let old = ptr.cast::<Object>().read_unaligned();
        ptr.cast::<Object>().write_unaligned(value.into_ptr());
        ffi::Py_XDECREF(old);
    }
}

unsafe extern "C" fn objects<const N: usize, const METHOD: bool>(
    args: *mut *mut u8,
    dims: *const isize,
    steps: *const isize,
    func: Ptr,
) {
    boundary((), |py| {
        // SAFETY: N input pointers and one output pointer. Object callbacks
        // borrow their inputs and return a new reference, or NULL on error.
        unsafe {
            for i in 0..*dims {
                let get = |k| read_object(py, at(args, steps, k, i));
                let a = get(0);
                let result = if METHOD {
                    let name = CStr::from_ptr(func.cast());
                    if N == 1 {
                        let method = a.getattr(name);
                        if !method.as_ref().is_ok_and(|m| m.is_callable()) {
                            let err = PyTypeError::new_err(format!(
                                "loop of ufunc does not support argument {i} of type {} which has no callable {} method",
                                a.get_type().name()?,
                                name.to_string_lossy()
                            ));
                            err.set_cause(py, method.err());
                            return Err(err);
                        }
                        method?.call0()?
                    } else {
                        a.call_method1(name, (get(1),))?
                    }
                } else {
                    let ret = if N == 1 {
                        let f: ffi::unaryfunc = std::mem::transmute(func);
                        f(a.as_ptr())
                    } else {
                        let f: ffi::binaryfunc = std::mem::transmute(func);
                        f(a.as_ptr(), get(1).as_ptr())
                    };
                    Bound::from_owned_ptr_or_err(py, ret)?
                };
                replace_object(at(args, steps, N, i), result);
            }
        }
        Ok(())
    })
}

#[repr(C)]
struct PyFuncData {
    nin: c_int,
    nout: c_int,
    callable: Object,
}

unsafe extern "C" fn pyfunc(
    args: *mut *mut u8,
    dims: *const isize,
    steps: *const isize,
    data: Ptr,
) {
    boundary((), |py| {
        // SAFETY: PyUFunc_PyFuncData and its callable outlive this invocation.
        unsafe {
            let data = &*data.cast::<PyFuncData>();
            let nin = data.nin as usize;
            let nout = data.nout as usize;
            let callable = object(py, data.callable)?;
            for i in 0..*dims {
                let inputs =
                    PyTuple::new(py, (0..nin).map(|k| read_object(py, at(args, steps, k, i))))?;
                let result = callable.call1(inputs)?;
                if nout == 1 {
                    replace_object(at(args, steps, nin, i), result);
                } else if nout == 0 && result.is_none() {
                    continue;
                } else if let Ok(items) = result.cast::<PyTuple>()
                    && items.len() == nout
                {
                    for (k, value) in items.iter().enumerate() {
                        replace_object(at(args, steps, nin + k, i), value);
                    }
                } else {
                    break;
                }
            }
        }
        Ok(())
    })
}
