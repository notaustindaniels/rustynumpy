//! Loops for `ufunc.at`, which combine chosen elements of an array with values, one after
//! the other (`@TYPE@_@kind@_indexed` in several files).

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

fn floats<T: Float>(ufunc: &str) -> Option<Kernel> {
    Some(match ufunc {
        "add" => apply(|a: T, b| a + b),
        "subtract" => apply(|a: T, b| a - b),
        "multiply" => apply(|a: T, b| a * b),
        "divide" => apply(|a: T, b| a / b),
        "floor_divide" => apply(real::floor_divide::<T>),
        "maximum" => apply(|a: T, b| ordered(a, b, real::maximum)),
        "minimum" => apply(|a: T, b| ordered(a, b, real::minimum)),
        "fmax" => apply_quietly(real::fmax::<T>),
        "fmin" => apply_quietly(real::fmin::<T>),
        _ => return None,
    })
}

/// Raises the flag for a comparison with a NaN. All other loops for maxima and minima hide it.
#[inline(always)]
fn ordered<T: Float>(a: T, b: T, f: impl Fn(T, T) -> T) -> T {
    if a.is_nan() || b.is_nan() {
        fpstatus::raise_invalid();
    }
    f(a, b)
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

/// Like [`apply`] for functions that never raise a flag. The instructions that the compiler
/// chooses for them may do.
fn apply_quietly<T: Copy, F: Fn(T, T) -> T + Copy + 'static>(_: F) -> Kernel {
    |args, dims, steps| {
        // SAFETY: forwarded from the caller.
        fpstatus::suppress(|| unsafe { run::<T, F>(args, dims, steps) })
    }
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
