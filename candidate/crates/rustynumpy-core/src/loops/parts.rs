//! The loops of the ufuncs `real` and `imag`, ported from `real_imag_ufuncs.cpp`.

use super::drive::{custom, unary_in_order};
use super::isa::avx2;
use super::object;
use crate::dtype::{ByteOrderChange, DType, TypeNum};
use crate::error::Result;
use crate::flags::Casting;
use crate::ufunc::{ArrayMethod, LoopFlags, LoopFn, Resolution, Ufunc};
use smallvec::smallvec;

/// Adds the methods of `real` or `imag`, if the ufunc is one of them.
pub(super) fn register(ufunc: &mut Ufunc) {
    let (single, double, long, object) = match &*ufunc.name {
        "real" => (
            real::<u32>(),
            real::<u64>(),
            real::<rnp_math::LongDouble>(),
            object::real(),
        ),
        "imag" => (
            imag::<u32>(),
            imag::<u64>(),
            imag::<rnp_math::LongDouble>(),
            object::imag(),
        ),
        _ => return,
    };
    for (complex, real, func) in [
        (TypeNum::CFloat, TypeNum::Float, single),
        (TypeNum::CDouble, TypeNum::Double, double),
        (TypeNum::CLongDouble, TypeNum::LongDouble, long),
    ] {
        let (name, flags) = ("generic_real_imag_loop", LoopFlags::NO_FP_ERRORS);
        let method = ArrayMethod::simple(name, 1, &[complex, real], func, flags);
        let method = ArrayMethod {
            casting: Casting::No,
            resolve,
            ..method
        };
        // SAFETY: the loops copy one half of a complex number, whatever its byte order is.
        unsafe { ufunc.add_method(method) };
    }
    let (types, flags) = (
        [TypeNum::Object; 2],
        LoopFlags::NO_FP_ERRORS | LoopFlags::NEEDS_HOST,
    );
    let method = ArrayMethod::simple("object_real_imag_loop", 1, &types, object, flags);
    let method = ArrayMethod {
        casting: Casting::No,
        ..method
    };
    // SAFETY: the loops are for objects.
    unsafe { ufunc.add_method(method) };
}

/// `complex_to_real_resolve_descriptors`. The loops only copy bits, so the byte order can
/// stay as it is.
fn resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    let complex = given[0]
        .clone()
        .unwrap_or_else(|| method.classes[0].default_dtype());
    let mut real = method.classes[1].default_dtype();
    if complex.is_swapped() {
        real = real.new_byteorder(ByteOrderChange::Swap);
    }
    Ok(Resolution {
        dtypes: smallvec![complex, real],
        casting: Casting::No,
    })
}

/// `extract_complex_part_loop` for real parts of the size of `U`.
fn real<U: Copy + 'static>() -> LoopFn {
    avx2(custom!(copy_real::<U: Copy>)).func
}

/// `extract_complex_part_loop` for imaginary parts of the size of `U`.
fn imag<U: Copy + 'static>() -> LoopFn {
    avx2(custom!(copy_imag::<U: Copy>)).func
}

/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn copy_real<U: Copy>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let real = (args[0].cast_const(), steps[0]);
    // SAFETY: forwarded from the caller.
    unsafe { copy::<U>(real, (args[1], steps[1]), dims[0] as usize) }
}

/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn copy_imag<U: Copy>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    // It comes after the real part.
    let imag = (args[0].wrapping_add(size_of::<U>()).cast_const(), steps[0]);
    // SAFETY: forwarded from the caller.
    unsafe { copy::<U>(imag, (args[1], steps[1]), dims[0] as usize) }
}

/// # Safety
/// The operands must be valid for `n` elements with the given strides.
#[inline(always)]
unsafe fn copy<U: Copy>(from: (*const u8, isize), to: (*mut u8, isize), n: usize) {
    let size = size_of::<U>() as isize;
    // SAFETY: guaranteed by the caller.
    unsafe {
        if from.1 == 2 * size && to.1 == size {
            // The compiler vectorises this if it knows the strides.
            unary_in_order((from.0, 2 * size), (to.0, size), n, |x: U| x);
        } else {
            unary_in_order(from, to, n, |x: U| x);
        }
    }
}
