//! Loops for `complex64` and `complex128`.
//!
//! Ported from the complex sections of `loops.c.src`, `loops_arithm_fp.dispatch.c.src`
//! and `loops_unary_complex.dispatch.c.src`. The functions for single numbers are in
//! [`crate::math::cmath`]. Products, squares and magnitudes of arrays round differently and
//! come from [`crate::math::simd`].

use super::drive::{
    Column, broadcast_value, custom, fill, independent, is_reduction, map, map_in_order, quiet,
    repeating, zip, zip_commutative, zip_in_order,
};
use super::int::copy;
use super::isa::{self, Body, Selected, avx2, plain};
use super::pairwise;
use super::vector::has_vector_strides;
use crate::math::simd::{self, Level};
use crate::math::{Complex, Float, c64, c128, cmath, fpstatus};
use std::hint::black_box;

/// The functions of [`simd`] for complex numbers with parts of this type. Strides are in
/// bytes.
pub(super) trait Part: Float {
    const MULTIPLY: unsafe fn(
        *const Complex<Self>,
        isize,
        *const Complex<Self>,
        isize,
        *mut Complex<Self>,
        isize,
        usize,
    );
    const SQUARE: unsafe fn(*const Complex<Self>, isize, *mut Complex<Self>, isize, usize);
    const ABSOLUTE: unsafe fn(*const Complex<Self>, isize, *mut Self, isize, usize);
}

impl Part for f32 {
    const MULTIPLY: unsafe fn(*const c64, isize, *const c64, isize, *mut c64, isize, usize) =
        simd::multiply_c64_strided;
    const SQUARE: unsafe fn(*const c64, isize, *mut c64, isize, usize) = simd::square_c64_strided;
    const ABSOLUTE: unsafe fn(*const c64, isize, *mut f32, isize, usize) =
        simd::absolute_c64_strided;
}

impl Part for f64 {
    const MULTIPLY: unsafe fn(*const c128, isize, *const c128, isize, *mut c128, isize, usize) =
        simd::multiply_c128_strided;
    const SQUARE: unsafe fn(*const c128, isize, *mut c128, isize, usize) =
        simd::square_c128_strided;
    const ABSOLUTE: unsafe fn(*const c128, isize, *mut f64, isize, usize) =
        simd::absolute_c128_strided;
}

/// `np.add`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn add<T: Float>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // SAFETY: forwarded from the caller. The accumulator of a reduction is not one of the
    // elements that are added to it.
    unsafe {
        if !is_reduction(args, steps) {
            return repeating::<Complex<T>, _>(zip_commutative(cmath::add::<T>))
                .run::<0>(args, dims, steps);
        }
        let acc = args[0].cast::<Complex<T>>();
        let items = Column::<Complex<T>>::new(args[1], steps[1], dims[0] as usize);
        *acc = if steps[1] % size_of::<Complex<T>>() as isize != 0 {
            items.fold(*acc, cmath::add::<T>)
        } else if let Some(items) = items.as_slice() {
            *acc + pairwise::complex_sum_slice(items)
        } else {
            *acc + pairwise::complex_sum(items.len(), |i| items.get(i))
        };
    }
}

/// `np.multiply`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn multiply<T: Part>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0] as usize;
    let (a, b) = (
        (args[0].cast_const(), steps[0]),
        (args[1].cast_const(), steps[1]),
    );
    let r = (args[2], steps[2]);
    // SAFETY: forwarded from the caller.
    let number = unsafe {
        broadcast_value::<Complex<T>, Complex<T>>(a, r, n)
            .or_else(|| broadcast_value::<Complex<T>, Complex<T>>(b, r, n))
    };
    // SAFETY: forwarded from the caller.
    unsafe {
        repeating::<Complex<T>, _>(custom!(multiply_arrays::<T: Part>)).run::<0>(args, dims, steps);
    }

    // If one operand is a single number, NumPy also multiplies it by the `1 + 1j` that it puts
    // into the unused part of its last vector. This raises flags, although the result is lost.
    let width = match simd::level() {
        Level::Baseline => 16,
        Level::X86V3 | Level::X86V4 => 32,
    };
    let is_vectorised = r.1 != 0
        && independent::<Complex<T>, Complex<T>>(a, r, n)
        && independent::<Complex<T>, Complex<T>>(b, r, n)
        && has_vector_strides::<T>(width, &[a.1, b.1], r.1);
    if let Some(number) = number
        && is_vectorised
        && !n.is_multiple_of(width / size_of::<Complex<T>>())
    {
        black_box(cmath::multiply(
            black_box(number),
            Complex::new(T::ONE, T::ONE),
        ));
    }
}

/// The products of [`multiply`].
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn multiply_arrays<T: Part>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (a, b) = (args[0].cast_const().cast(), args[1].cast_const().cast());
    let (n, r) = (dims[0] as usize, args[2].cast());
    // SAFETY: forwarded from the caller.
    unsafe { T::MULTIPLY(a, steps[0], b, steps[1], r, steps[2], n) }
}

/// `np.square`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn square<T: Part>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (z, r) = (args[0].cast_const().cast(), args[1].cast());
    // SAFETY: forwarded from the caller.
    unsafe { T::SQUARE(z, steps[0], r, steps[1], dims[0] as usize) }
}

/// `np.absolute`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn absolute<T: Part>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0] as usize;
    let (z, r) = ((args[0].cast_const(), steps[0]), (args[1], steps[1]));
    // SAFETY: forwarded from the caller.
    unsafe { T::ABSOLUTE(z.0.cast(), z.1, r.0.cast(), r.1, n) };
    // The same conditions as in the function.
    let width = match simd::level() {
        Level::Baseline => 16,
        Level::X86V3 => 32,
        Level::X86V4 => 64,
    };
    let is_vectorised =
        independent::<Complex<T>, T>(z, r, n) && has_vector_strides::<T>(width, &[z.1], r.1);
    if is_vectorised {
        // Those loops leave no flags behind, not even those that were raised before.
        fpstatus::clear();
    }
}

/// The loop of a ufunc whose inputs are all of type `Complex<T>`.
pub(super) fn get<T: Part>(ufunc: &str) -> Option<Selected> {
    Some(match ufunc {
        "multiply" => plain(custom!(multiply::<T: Part>)).math(isa::AVX2),
        "square" => plain(custom!(square::<T: Part>)).math(isa::AVX2),
        "absolute" => plain(custom!(absolute::<T: Part>)).math(isa::AVX512),
        _ => return common::<T>(ufunc),
    })
}

pub(super) fn extended(ufunc: &str) -> Option<Selected> {
    use rnp_math::LongDouble as L;
    Some(match ufunc {
        "multiply" => plain(zip_in_order(cmath::multiply::<L>)),
        "square" => plain(map_in_order(cmath::square::<L>)),
        "absolute" => plain(map_in_order(cmath::absolute::<L>)),
        _ => return common::<L>(ufunc),
    })
}

fn common<T: Float>(ufunc: &str) -> Option<Selected> {
    Some(match ufunc {
        "add" => avx2(custom!(add::<T: Float>)),
        "subtract" => avx2(repeating::<Complex<T>, _>(zip(cmath::subtract::<T>))),
        "divide" => plain(zip_in_order(cmath::divide::<T>)),
        "reciprocal" => plain(map_in_order(cmath::reciprocal::<T>)),
        "power" | "float_power" => plain(zip_in_order(cmath::power::<T>)),
        "_ones_like" => plain(fill(|| Complex::new(T::ONE, T::ZERO))),
        "positive" => copy::<Complex<T>>(),
        "conjugate" => avx2(map(cmath::conjugate::<T>)),
        "negative" => avx2(map(cmath::negative::<T>)),
        "_arg" => plain(map_in_order(cmath::arg::<T>)),
        "sign" => plain(map_in_order(cmath::sign::<T>)),
        "maximum" => plain(quiet(zip_in_order(cmath::maximum::<T>))),
        "minimum" => plain(quiet(zip_in_order(cmath::minimum::<T>))),
        "fmax" => plain(quiet(zip_in_order(cmath::fmax::<T>))),
        "fmin" => plain(quiet(zip_in_order(cmath::fmin::<T>))),
        "equal" => plain(zip_in_order(|a, b| cmath::equal::<T>(a, b) as u8)),
        "not_equal" => plain(zip_in_order(|a, b| cmath::not_equal::<T>(a, b) as u8)),
        "less" => plain(zip_in_order(|a, b| cmath::less::<T>(a, b) as u8)),
        "less_equal" => plain(zip_in_order(|a, b| cmath::less_equal::<T>(a, b) as u8)),
        "greater" => plain(zip_in_order(|a, b| cmath::greater::<T>(a, b) as u8)),
        "greater_equal" => plain(zip_in_order(|a, b| cmath::greater_equal::<T>(a, b) as u8)),
        "logical_and" => plain(zip_in_order(|a, b| cmath::logical_and::<T>(a, b) as u8)),
        "logical_or" => plain(zip_in_order(|a, b| cmath::logical_or::<T>(a, b) as u8)),
        "logical_xor" => plain(zip_in_order(|a, b| cmath::logical_xor::<T>(a, b) as u8)),
        "logical_not" => plain(map_in_order(|z| cmath::logical_not::<T>(z) as u8)),
        "isnan" => plain(quiet(map_in_order(|z| cmath::isnan::<T>(z) as u8))),
        "isinf" => plain(quiet(map_in_order(|z| cmath::isinf::<T>(z) as u8))),
        "isfinite" => plain(quiet(map_in_order(|z| cmath::isfinite::<T>(z) as u8))),
        "rint" => avx2(map(cmath::rint::<T>)),
        "sqrt" => plain(map_in_order(cmath::sqrt::<T>)),
        "exp" => plain(map_in_order(cmath::exp::<T>)),
        "exp2" => plain(map_in_order(cmath::exp2::<T>)),
        "expm1" => plain(map_in_order(cmath::expm1::<T>)),
        "log" => plain(map_in_order(cmath::log::<T>)),
        "log2" => plain(map_in_order(cmath::log2::<T>)),
        "log10" => plain(map_in_order(cmath::log10::<T>)),
        "log1p" => plain(map_in_order(cmath::log1p::<T>)),
        "sin" => plain(map_in_order(cmath::sin::<T>)),
        "cos" => plain(map_in_order(cmath::cos::<T>)),
        "tan" => plain(map_in_order(cmath::tan::<T>)),
        "arcsin" => plain(map_in_order(cmath::arcsin::<T>)),
        "arccos" => plain(map_in_order(cmath::arccos::<T>)),
        "arctan" => plain(map_in_order(cmath::arctan::<T>)),
        "sinh" => plain(map_in_order(cmath::sinh::<T>)),
        "cosh" => plain(map_in_order(cmath::cosh::<T>)),
        "tanh" => plain(map_in_order(cmath::tanh::<T>)),
        "arcsinh" => plain(map_in_order(cmath::arcsinh::<T>)),
        "arccosh" => plain(map_in_order(cmath::arccosh::<T>)),
        "arctanh" => plain(map_in_order(cmath::arctanh::<T>)),
        _ => return None,
    })
}
