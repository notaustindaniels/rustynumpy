//! Functions of the C library, and facts about the machine and the compiler
//! (`npy_math.h`).

use super::arguments::unpack;
use crate::array::ctors::as_array_of;
use crate::array::element;
use crate::prelude::*;
use crate::scalar;
use crate::scalar::api::{Number, number_of};
use crate::support::convert::parsed_int;
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::math::{c64, c128, cmath, real};
use std::ffi::CStr;

/// Applies `f` to the first element of an array and returns a 0-d array.
fn apply<'py, T: Copy, R: Copy>(
    py: Python<'py>,
    args: &Args<'_, 'py>,
    name: &str,
    (from, to): (TypeNum, TypeNum),
    f: impl FnOnce(T) -> R,
) -> PyResult<Obj<'py>> {
    let [x] = unpack(args, name)?;
    let x = as_array_of(x, &DType::builtin(from), ArrayFlags::CARRAY_RO)?;
    if x.size() == 0 {
        return Err(PyValueError::new_err("the array has no elements"));
    }
    let result = PyArray::empty(py, &[], &DType::builtin(to), Order::C)?;
    // SAFETY: `T` and `R` represent the dtypes, and both arrays have an element.
    unsafe {
        let value = f(element::load(x.dtype(), x.data()));
        element::store(result.dtype(), value, result.data());
    }
    Ok(result.into_any())
}

macro_rules! math_functions {
    ($($function:ident => $name:literal, $from:ident as $t:ty => $to:ident, $f:path;)*) => {$(
        pub fn $function<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
            let types = (TypeNum::$from, TypeNum::$to);
            apply::<$t, _>(py, args, $name, types, $f)
        }
    )*};
}

math_functions! {
    cabsf => "npy_cabsf", CFloat as c64 => Float, cmath::absolute;
    cabs => "npy_cabs", CDouble as c128 => Double, cmath::absolute;
    cabsl => "npy_cabsl", CLongDouble as rustynumpy_core::math::CLongDouble => LongDouble, cmath::absolute;
    cargf => "npy_cargf", CFloat as c64 => Float, cmath::arg;
    carg => "npy_carg", CDouble as c128 => Double, cmath::arg;
    cargl => "npy_cargl", CLongDouble as rustynumpy_core::math::CLongDouble => LongDouble, cmath::arg;
    log10f => "npy_log10f", Float as f32 => Float, real::log10;
    log10 => "npy_log10", Double as f64 => Double, real::log10;
    log10l => "npy_log10l", LongDouble as rustynumpy_core::math::LongDouble => LongDouble, real::log10;
    coshf => "npy_coshf", Float as f32 => Float, real::cosh;
    cosh => "npy_cosh", Double as f64 => Double, real::cosh;
    coshl => "npy_coshl", LongDouble as rustynumpy_core::math::LongDouble => LongDouble, real::cosh;
    sinhf => "npy_sinhf", Float as f32 => Float, real::sinh;
    sinh => "npy_sinh", Double as f64 => Double, real::sinh;
    sinhl => "npy_sinhl", LongDouble as rustynumpy_core::math::LongDouble => LongDouble, real::sinh;
    tanf => "npy_tanf", Float as f32 => Float, real::tan;
    tan => "npy_tan", Double as f64 => Double, real::tan;
    tanl => "npy_tanl", LongDouble as rustynumpy_core::math::LongDouble => LongDouble, real::tan;
    tanhf => "npy_tanhf", Float as f32 => Float, real::tanh;
    tanh => "npy_tanh", Double as f64 => Double, real::tanh;
    tanhl => "npy_tanhl", LongDouble as rustynumpy_core::math::LongDouble => LongDouble, real::tanh;
}

/// `format_float_OSprintf_g(val, precision)`: the C library's own opinion on how
/// to print a float, to check `np.format_float_*` against.
pub fn printf_g<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [value, precision] = args.exactly("format_float_OSprintf_g")?;
    let precision = parsed_int(precision)?;
    if precision < 0 {
        return Err(PyTypeError::new_err("precision must be non-negative"));
    }
    let number = scalar::typenum_of(value).and_then(|num| number_of(value, num));
    let value = match number {
        Some(Number::Float(value)) => value,
        _ => value.extract::<f64>()?,
    };
    let mut text = [0u8; 1024];
    // SAFETY: the format takes a precision and a `double`. Whatever does not fit into
    // the buffer is cut off.
    unsafe {
        libc::snprintf(
            text.as_mut_ptr().cast(),
            text.len(),
            c"%.*g".as_ptr(),
            precision,
            value,
        );
    }
    let text = CStr::from_bytes_until_nul(&text).unwrap_or_default();
    Ok(PyString::new(py, &text.to_string_lossy()).into_any())
}

/// The control word of the x87 unit, or `None` on other machines.
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
fn control_word() -> Option<u16> {
    let mut word = 0u16;
    // SAFETY: only stores the control word in the variable.
    unsafe {
        std::arch::asm!(
            "fnstcw word ptr [{}]",
            in(reg) &raw mut word,
            options(nostack, preserves_flags)
        );
    }
    Some(word)
}

#[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
fn control_word() -> Option<u16> {
    None
}

pub fn fpu_mode<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [] = unpack(args, "get_fpu_mode")?;
    Ok(control_word().into_pyobject(py)?)
}

// Only the layouts of these are of interest.

#[allow(dead_code)]
#[repr(C)]
struct ByteAndComplex(u8, c64);

#[allow(dead_code)]
#[repr(C)]
struct IntAndComplex(u32, c64);

#[allow(dead_code)]
#[repr(C)]
struct ByteAndStruct(u8, ByteAndComplex);

/// The alignments and sizes of three structs, to compare with those of
/// `np.dtype(…, align=True)`.
pub fn struct_alignments<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("get_struct_alignments")?;
    let layout = |layout: std::alloc::Layout| (layout.align(), layout.size());
    let result = (
        layout(std::alloc::Layout::new::<ByteAndComplex>()),
        layout(std::alloc::Layout::new::<IntAndComplex>()),
        layout(std::alloc::Layout::new::<ByteAndStruct>()),
    );
    Ok(result.into_pyobject(py)?.into_any())
}
