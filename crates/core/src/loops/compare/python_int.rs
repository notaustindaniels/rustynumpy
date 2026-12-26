//! Comparisons of integer arrays with Python integers of any size
//! (`special_integer_comparisons.cpp`).

use std::cmp::Ordering;

use smallvec::SmallVec;

use super::compare;
use super::order::{EQ, GE, GT, LE, LT, NE, operator};
use crate::dtype::{ClassPattern, DType, DTypeClass, TypeNum};
use crate::error::Result;
use crate::operand::WeakScalar;
use crate::pyint::PyInt;
use crate::ufunc::{
    Classes, LoopCtx, LoopDef, LoopFlags, LoopFn, ResolveArgs, ResolveFn, Resolved, UFunc,
    UFuncBuilder,
};
use crate::with_integer_type;

const PYTHON_INT: DTypeClass = DTypeClass::PyInt;

/// All results are the same.
unsafe fn fill<const VALUE: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (out, step) = (args[2], steps[2]);
    unsafe {
        if step == 1 {
            out.write_bytes(VALUE as u8, dims[0]);
        } else {
            for i in 0..dims[0] as isize {
                *out.wrapping_offset(i * step) = VALUE as u8;
            }
        }
    }
    Ok(())
}

/// Where a number is relative to all values of an integer type; `Equal` if it is one of them.
fn position(value: &PyInt, num: TypeNum) -> Ordering {
    macro_rules! range {
        ($T:ty) => {
            // The smallest value fits an `i64` for every type, the largest one an `u64`.
            if value.cmp_i64(<$T>::MIN as i64).is_lt() {
                Ordering::Less
            } else if value.cmp_u64(<$T>::MAX as u64).is_gt() {
                Ordering::Greater
            } else {
                Ordering::Equal
            }
        };
    }
    with_integer_type!(num, T => range!(T), _ => Ordering::Equal)
}

/// Dtypes of the loop, and if the number is out of range a kernel that knows the answer
/// (`resolve_descriptors_with_scalars`, `get_loop`).
fn resolve<const OP: u8>(args: &ResolveArgs) -> Result<Resolved> {
    let number = (args.def.types[0] != PYTHON_INT) as usize;
    let array = args.def.types[1 - number];
    let mut dtypes = [array.default_dtype(), array.default_dtype(), DType::BOOL];
    let side = match (args.scalars[number], array.type_num()) {
        (Some(WeakScalar::Int(value)), Some(num)) => position(value, num),
        _ => Ordering::Equal,
    };
    if side.is_eq() {
        return Ok(Resolved::new(dtypes));
    }
    // The value does not fit the dtype of the array. (NumPy keeps it as an object, but nobody
    // looks at it.)
    dtypes[number] = DType::BOOL;
    let mut resolved = Resolved::new(dtypes);
    let (first, second) =
        if number == 0 { (side, Ordering::Equal) } else { (Ordering::Equal, side) };
    resolved.func = Some(match operator::<Ordering, OP>(first, second) {
        true => fill::<true>,
        false => fill::<false>,
    });
    Ok(resolved)
}

/// Two numbers are compared by Python.
fn promoter(
    _: &UFunc,
    _: &[Option<DTypeClass>],
    _: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let object = Some(TypeNum::Object.into());
    Ok(Some(SmallVec::from_slice(&[object, object, Some(TypeNum::Bool.into())])))
}

pub(super) fn register<const OP: u8>(b: &mut UFuncBuilder) {
    use TypeNum::*;
    const { assert!(matches!(OP, EQ | NE | LT | LE | GT | GE)) };
    let bool = DTypeClass::from(Bool);
    for num in [Byte, UByte, Short, UShort, Int, UInt, Long, ULong, LongLong, ULongLong] {
        let func: LoopFn = with_integer_type!(num, T => compare::<T, OP>(), _ => unreachable!());
        let resolve: ResolveFn = resolve::<OP>;
        for types in [[num.into(), PYTHON_INT, bool], [PYTHON_INT, num.into(), bool]] {
            b.method(LoopDef::new(types, func).resolve(resolve).flags(LoopFlags::NO_FPE));
        }
    }
    b.promoter([PYTHON_INT, PYTHON_INT, bool].map(ClassPattern::Is), promoter);
}
