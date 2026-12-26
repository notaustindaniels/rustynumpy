//! `npy_*`, `format_float_OSprintf_g` and questions about the machine: the math functions of
//! `npymath`, and the C library's own (`_core/src/multiarray/_multiarray_tests.c.src`).

use std::ffi::{CStr, c_char, c_int};

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyString;
use rustynumpy_core::NdArray;
use rustynumpy_core::args::Casting;
use rustynumpy_core::cast::{self, cast_info};
use rustynumpy_core::dtype::{DType, DTypeClass, TypeNum};
use rustynumpy_core::element::{Element, c64, c128};
use rustynumpy_math::{cmath, real};

use crate::parse_tuple;
use crate::runtime::args::{number, required};
use crate::runtime::{Method, Object, OrRaise};
use crate::{array, coerce};

/// The first element of what `PyArray_FROMANY(object, dtype, 0, 0, NPY_ARRAY_CARRAY_RO)` makes of an
/// object: arrays are cast only if that is safe.
fn first<T: Element>(object: &Object<'_>, dtype: &DType) -> PyResult<T> {
    if let Some(given) = array::extract(object) {
        let info = cast_info(given.dtype(), dtype).or_raise()?;
        if !info.is_some_and(|cast| Casting::Safe.allows(&cast)) {
            let scalar = given.ndim() == 0;
            return Err(cast::cast_error(given.dtype(), dtype, Casting::Safe, scalar)).or_raise();
        }
    }
    let array = coerce::to_array(object, Some(dtype))?;
    if array.size() == 0 {
        return Err(PyValueError::new_err("the function needs an element"));
    }
    // SAFETY: the array has an element, which is of this type.
    Ok(unsafe { T::read(array.data_ptr()) })
}

/// A function of one number: `types` are the characters of the dtypes of argument and result.
fn call<'py, A: Element, R: Element>(
    args: &Object<'py>,
    (from, to): (TypeNum, TypeNum),
    f: impl Fn(A) -> R,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"O", z: required());
    let result = f(first::<A>(&z, &DTypeClass::Concrete(from).default_dtype())?);
    array::new(
        args.py(),
        NdArray::from_elem(result).with_dtype(DTypeClass::Concrete(to).default_dtype()),
    )
}

macro_rules! functions {
    ($($constant:ident $name:literal $from:ident $to:ident $a:ty => $f:expr;)*) => {$(
        #[doc = $name]
        pub const $constant: Method = Method::varargs(
            match CStr::from_bytes_with_nul(concat!($name, "\0").as_bytes()) {
                Ok(name) => name,
                Err(_) => panic!("a name without zeros"),
            },
            |_, args| call::<$a, _>(args, (TypeNum::$from, TypeNum::$to), $f),
        );
    )*};
}

functions! {
    CABSF "npy_cabsf" CFloat Float c64 => cmath::cabs;
    CABS "npy_cabs" CDouble Double c128 => cmath::cabs;
    CABSL "npy_cabsl" CLongDouble LongDouble c128 => cmath::cabs;
    CARGF "npy_cargf" CFloat Float c64 => cmath::carg;
    CARG "npy_carg" CDouble Double c128 => cmath::carg;
    CARGL "npy_cargl" CLongDouble LongDouble c128 => cmath::carg;
    LOG10F "npy_log10f" Float Float f32 => real::log10;
    LOG10 "npy_log10" Double Double f64 => real::log10;
    LOG10L "npy_log10l" LongDouble LongDouble f64 => real::log10;
    COSHF "npy_coshf" Float Float f32 => real::cosh;
    COSH "npy_cosh" Double Double f64 => real::cosh;
    COSHL "npy_coshl" LongDouble LongDouble f64 => real::cosh;
    SINHF "npy_sinhf" Float Float f32 => real::sinh;
    SINH "npy_sinh" Double Double f64 => real::sinh;
    SINHL "npy_sinhl" LongDouble LongDouble f64 => real::sinh;
    TANF "npy_tanf" Float Float f32 => real::tan;
    TAN "npy_tan" Double Double f64 => real::tan;
    TANL "npy_tanl" LongDouble LongDouble f64 => real::tan;
    TANHF "npy_tanhf" Float Float f32 => real::tanh;
    TANH "npy_tanh" Double Double f64 => real::tanh;
    TANHL "npy_tanhl" LongDouble LongDouble f64 => real::tanh;
}

unsafe extern "C" {
    /// Python's name for `snprintf`, which is a function in the library on all systems.
    fn PyOS_snprintf(text: *mut c_char, size: usize, format: *const c_char, ...) -> c_int;
}

/// `format_float_OSprintf_g(val, precision)`: the digits of `printf("%.*g", precision, val)`.
///
/// NumPy looks at the type of the scalar first. Here all of them can be a C `double`.
pub const OS_PRINTF_G: Method = Method::varargs(c"format_float_OSprintf_g", |slf, args| {
    parse_tuple!(args, c"Oi:format_float_OSprintf_g", value: required(), precision: number(0i32));
    if precision < 0 {
        return Err(PyTypeError::new_err("precision must be non-negative"));
    }
    let value: f64 = value.extract()?;
    let mut text = [0u8; 1024];
    // SAFETY: the size is that of the buffer, and the arguments are those the format asks for.
    let text = unsafe {
        PyOS_snprintf(text.as_mut_ptr().cast(), text.len(), c"%.*g".as_ptr(), precision, value);
        CStr::from_ptr(text.as_ptr().cast())
    };
    Ok(PyString::new(slf.py(), &text.to_string_lossy()).into_any())
});

/// `get_struct_alignments()`: alignment and size of three structures in C
pub const STRUCT_ALIGNMENTS: Method = Method::varargs(c"get_struct_alignments", |slf, _| {
    #[repr(C)]
    struct Struct1(u8, c64);
    #[repr(C)]
    struct Struct2(u32, c64);
    #[repr(C)]
    struct Struct3(u8, Struct1);
    fn of<T>() -> (usize, usize) {
        (align_of::<T>(), size_of::<T>())
    }
    let all = (of::<Struct1>(), of::<Struct2>(), of::<Struct3>());
    Ok(all.into_pyobject(slf.py())?.into_any())
});

/// `get_fpu_mode()`: changes of it by one test would show in others.
pub const FPU_MODE: Method = Method::varargs(c"get_fpu_mode", |slf, args| {
    parse_tuple!(args, c"",);
    let py = slf.py();
    match control_word() {
        Some(word) => Ok(word.into_pyobject(py)?.into_any()),
        None => Ok(py.None().into_bound(py)),
    }
})
.doc(
    c"get_fpu_mode()\n\nGet the current FPU control word, in a platform-dependent format.\n\
      Returns None if not implemented on current platform.",
);

/// The control word of the x87 unit.
fn control_word() -> Option<u16> {
    #[cfg(target_arch = "x86_64")]
    {
        let mut word = 0u16;
        // SAFETY: every x86-64 processor has the instruction, which writes two bytes.
        unsafe { std::arch::asm!("fnstcw word ptr [{}]", in(reg) &raw mut word, options(nostack)) };
        Some(word)
    }
    #[cfg(not(target_arch = "x86_64"))]
    None
}
