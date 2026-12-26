//! The ufuncs `real` and `imag` (`umath/real_imag_ufuncs.cpp`).
//!
//! They exist for complex numbers and objects only. NumPy finds these loops through a promoter
//! that asks the dtype class for them; here they are registered with the ufunc, so an exact
//! match does the same, and all other classes have no loop either way. `ndarray.real` and
//! `ndarray.imag` of complex arrays are views and need no loop.

use super::call;
use crate::dtype::{ByteOrder, DTypeClass, TypeNum};
use crate::element::Element;
use crate::error::Result;
use crate::object::{self, ObjectRef};
use crate::scalar::Scalar;
use crate::ufunc::{LoopCtx, LoopDef, LoopFlags, ResolveArgs, Resolved, UFuncBuilder};

/// Copies a part of each complex number, in whatever byte order.
unsafe fn complex_part<T: Element, const IMAG: bool>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let part = args[0].wrapping_add(if IMAG { size_of::<T>() } else { 0 });
    let copy = call(|x: T| x);
    // SAFETY: both parts of a complex number have the size of `T`.
    unsafe { copy(ctx, &[part, args[1]], dims, steps) }
}

/// The attribute of each object. An object without it is real.
unsafe fn object_part<const IMAG: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let rt = object::runtime();
    for i in 0..dims[0] as isize {
        // SAFETY: both operands hold `dims[0]` objects.
        unsafe {
            let x = ObjectRef::load(args[0].wrapping_offset(i * steps[0]));
            let part = match rt.get_attr(&x, if IMAG { "imag" } else { "real" })? {
                Some(part) => part,
                None if IMAG => rt.from_scalar(&Scalar::I64(0))?,
                None => x,
            };
            ObjectRef::store(part, args[1].wrapping_offset(i * steps[1]));
        }
    }
    Ok(())
}

/// The part has the byte order of the complex number, so that it could be a view.
fn keep_byte_order(args: &ResolveArgs) -> Result<Resolved> {
    let complex = args.given[0].clone().unwrap_or_else(|| args.def.types[0].default_dtype());
    let part = args.def.types[1].default_dtype();
    let order = if complex.is_swapped() { ByteOrder::Swapped } else { ByteOrder::Native };
    Ok(Resolved::new([complex, part.with_byteorder(order)]))
}

pub(super) fn register<const IMAG: bool>(b: &mut UFuncBuilder) {
    use TypeNum::{CDouble, CFloat, CLongDouble, Double, Float, LongDouble, Object};
    let loops = [
        (CFloat, Float, complex_part::<u32, IMAG> as crate::ufunc::LoopFn),
        (CDouble, Double, complex_part::<u64, IMAG>),
        (CLongDouble, LongDouble, complex_part::<u64, IMAG>),
    ];
    for (complex, part, func) in loops {
        let types = [complex, part].map(DTypeClass::Concrete);
        b.method(LoopDef::new(types, func).resolve(keep_byte_order).flags(LoopFlags::NO_FPE));
    }
    let objects = [Object, Object].map(DTypeClass::Concrete);
    b.method(LoopDef::new(objects, object_part::<IMAG>).flags(LoopFlags::NO_FPE));
}
