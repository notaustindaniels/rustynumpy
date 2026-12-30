//! Loops for `ufunc.at`, which combine chosen elements of an array with values, one after
//! the other (`@TYPE@_@kind@_indexed` in several files).

use super::extremum::{quiet_signal, single_extremum};
use super::isa::instance;
use crate::math::int::{self, Int};
use crate::math::{Float, cmath, fpstatus, half_ops, real};
use crate::ufunc::Kernel;
use std::ffi::{c_int, c_long, c_short, c_uint, c_ulong, c_ushort};

/// The loop for [`ArrayMethod::indexed`](crate::ufunc::ArrayMethod::indexed) of a ufunc, for
/// a type string such as `"dd->d"`. Only the simplest arithmetic has one.
pub fn get(ufunc: &str, types: &str) -> Option<Kernel> {
    let &[a, b, b'-', b'>', result] = types.as_bytes() else {
        return None;
    };
    if a != b || a != result {
        return None;
    }
    match a {
        b'b' => integers::<i8>(ufunc),
        b'B' => integers::<u8>(ufunc),
        b'h' => integers::<c_short>(ufunc),
        b'H' => integers::<c_ushort>(ufunc),
        b'i' => integers::<c_int>(ufunc),
        b'I' => integers::<c_uint>(ufunc),
        b'l' => integers::<c_long>(ufunc),
        b'L' => integers::<c_ulong>(ufunc),
        b'q' => integers::<i64>(ufunc),
        b'Q' => integers::<u64>(ufunc),
        b'e' => halves(ufunc),
        b'f' => floats::<f32>(ufunc),
        b'g' => floats::<rnp_math::LongDouble>(ufunc),
        b'd' => floats::<f64>(ufunc),
        b'F' => complex_numbers::<f32>(ufunc),
        b'G' => complex_numbers::<rnp_math::LongDouble>(ufunc),
        b'D' => complex_numbers::<f64>(ufunc),
        _ => None,
    }
}

fn integers<T: Int>(ufunc: &str) -> Option<Kernel> {
    Some(match ufunc {
        "add" => apply(|a: T, b| a.wrapping_add(b)),
        "subtract" => apply(|a: T, b| a.wrapping_sub(b)),
        "multiply" => apply(|a: T, b| a.wrapping_mul(b)),
        "floor_divide" => apply(int::floor_divide::<T>),
        "maximum" | "fmax" => apply(int::maximum::<T>),
        "minimum" | "fmin" => apply(int::minimum::<T>),
        _ => return None,
    })
}

fn halves(ufunc: &str) -> Option<Kernel> {
    Some(match ufunc {
        "add" => apply(half_ops::add),
        "subtract" => apply(half_ops::subtract),
        "multiply" => apply(half_ops::multiply),
        "divide" => apply(half_ops::divide),
        "floor_divide" => apply(half_ops::floor_divide),
        "maximum" => apply(half_ops::maximum),
        "minimum" => apply(half_ops::minimum),
        "fmax" => apply(half_ops::fmax),
        "fmin" => apply(half_ops::fmin),
        _ => return None,
    })
}

/// Arm's FMAX and FMIN raise invalid on signalling NaNs only. A genuine
/// extended long double uses an ordered comparison on both platforms.
#[cfg(target_arch = "aarch64")]
pub(crate) fn native_extremum(name: &str, types: &str) -> Option<Kernel> {
    let types = match types {
        "gg->g" if !rnp_math::NATIVE_EXTENDED => "dd->d",
        other => other,
    };
    Some(match (name, types) {
        ("maximum", "ff->f") => apply(indexed_extremum::<f32, true, false, true>),
        ("minimum", "ff->f") => apply(indexed_extremum::<f32, false, false, true>),
        ("maximum", "dd->d") => apply(indexed_extremum::<f64, true, false, true>),
        ("minimum", "dd->d") => apply(indexed_extremum::<f64, false, false, true>),
        _ => return None,
    })
}

fn floats<T: Float>(ufunc: &str) -> Option<Kernel> {
    Some(match ufunc {
        "add" => apply(|a: T, b| a + b),
        "subtract" => apply(|a: T, b| a - b),
        "multiply" => apply(|a: T, b| a * b),
        "divide" => apply(|a: T, b| a / b),
        "floor_divide" => apply(real::floor_divide::<T>),
        "maximum" => apply(indexed_extremum::<T, true, false, false>),
        "minimum" => apply(indexed_extremum::<T, false, false, false>),
        "fmax" => apply(indexed_extremum::<T, true, true, false>),
        "fmin" => apply(indexed_extremum::<T, false, true, false>),
        _ => return None,
    })
}

/// Indexed loops keep the floating-point flags of each scalar operation.
/// SSE comparisons and ordered long double comparisons signal for quiet
/// NaNs too. Arm's FMAX and FMIN and the C fmax/fmin only signal for sNaN.
#[inline(always)]
fn indexed_extremum<T: Float, const MAX: bool, const IGNORE_NAN: bool, const NEON: bool>(
    a: T,
    b: T,
) -> T {
    if a.is_nan() || b.is_nan() {
        if !IGNORE_NAN && !NEON {
            fpstatus::raise_invalid();
        } else {
            if let Some(nan) = quiet_signal(a, b) {
                fpstatus::raise_invalid();
                return nan;
            }
            return if a.is_nan() == IGNORE_NAN { b } else { a };
        }
    }
    // The Arm wheel passes the new value first to fmaxl/fminl in
    // indexed loops. The order is observable for signed zero ties.
    if cfg!(target_arch = "aarch64") && IGNORE_NAN && size_of::<T>() > 8 {
        single_extremum::<T, MAX, IGNORE_NAN>(b, a)
    } else {
        single_extremum::<T, MAX, IGNORE_NAN>(a, b)
    }
}

fn complex_numbers<T: Float>(ufunc: &str) -> Option<Kernel> {
    Some(match ufunc {
        "add" => apply(cmath::add::<T>),
        "subtract" => apply(cmath::subtract::<T>),
        "multiply" => apply(cmath::multiply::<T>),
        _ => return None,
    })
}

fn apply<T: Copy, F: Fn(T, T) -> T + Copy + 'static>(_: F) -> Kernel {
    run::<T, F>
}

/// # Safety
/// As for a [`Kernel`], and as described at
/// [`ArrayMethod::indexed`](crate::ufunc::ArrayMethod::indexed).
unsafe fn run<T: Copy, F: Fn(T, T) -> T + Copy + 'static>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
) {
    let f = instance::<F>();
    for i in 0..dims[0] {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let index = args[1].wrapping_offset(i * steps[1]).cast::<isize>().read();
            let index = if index < 0 { index + dims[1] } else { index };
            let element = args[0].wrapping_offset(index * steps[0]).cast::<T>();
            let value = args[2].wrapping_offset(i * steps[2]).cast::<T>().read();
            element.write(f(element.read(), value));
        }
    }
}
