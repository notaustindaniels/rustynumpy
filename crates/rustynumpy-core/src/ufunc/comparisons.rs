//! Comparisons of integer arrays with Python integers
//! (`special_integer_comparisons.cpp`).
//!
//! `int8_array < 1000` must not fail although 1000 is no `int8`: a Python
//! integer that the array's dtype cannot hold compares like a number beyond all
//! values of that dtype.

use super::{ArrayMethod, ClassPattern, InspectFn, Literal, LoopFlags, LoopFn, Resolution, Ufunc};
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::Result;
use crate::flags::Casting;
use smallvec::{SmallVec, smallvec};

const BOOL: DTypeClass = DTypeClass::Num(TypeNum::Bool);
const OBJECT: DTypeClass = DTypeClass::Num(TypeNum::Object);
const PY_INT: DTypeClass = DTypeClass::PyInt;

const INTEGERS: [TypeNum; 10] = [
    TypeNum::Byte,
    TypeNum::UByte,
    TypeNum::Short,
    TypeNum::UShort,
    TypeNum::Int,
    TypeNum::UInt,
    TypeNum::Long,
    TypeNum::ULong,
    TypeNum::LongLong,
    TypeNum::ULongLong,
];

pub(super) fn register(ufunc: &mut Ufunc) {
    // The parameters are the results of `x op scalar` for scalars smaller and
    // larger than all values of the array's dtype.
    let inspect: InspectFn = match &*ufunc.name {
        "equal" => inspect::<false, false>,
        "not_equal" => inspect::<true, true>,
        "less" | "less_equal" => inspect::<false, true>,
        "greater" | "greater_equal" => inspect::<true, false>,
        _ => return,
    };
    for num in INTEGERS {
        let class = DTypeClass::Num(num);
        let func = ufunc
            .method_for(&[class, class, BOOL])
            .and_then(|method| method.func);
        for classes in [[class, PY_INT, BOOL], [PY_INT, class, BOOL]] {
            let method = ArrayMethod {
                flags: LoopFlags::NO_FP_ERRORS,
                resolve,
                func,
                inspect: Some(inspect),
                ..ArrayMethod::new("templated_pyint_to_integers_comparisons", 2, &classes)
            };
            // SAFETY: the loop compares elements of the dtype that `resolve` gives to both.
            unsafe { ufunc.add_method(method) };
        }
    }
    // Two Python integers are compared by Python.
    let pattern = [
        ClassPattern::Class(PY_INT),
        ClassPattern::Class(PY_INT),
        ClassPattern::Class(BOOL),
    ];
    ufunc.add_promoter(&pattern, |_, _, _| {
        Ok(Some(smallvec![OBJECT, OBJECT, BOOL]))
    });
}

/// The position of the scalar, and the type of the array.
fn roles(method: &ArrayMethod) -> (usize, TypeNum) {
    match method.classes[..] {
        [DTypeClass::Num(num), ..] => (1, num),
        [_, DTypeClass::Num(num), ..] => (0, num),
        _ => unreachable!("one operand is an array"),
    }
}

/// Both operands are compared as elements of the array's dtype.
fn resolve(method: &ArrayMethod, _given: &[Option<DType>]) -> Result<Resolution> {
    let dtype = DType::builtin(roles(method).1);
    let dtypes: SmallVec<_> = smallvec![dtype.clone(), dtype, DType::boolean()];
    Ok(Resolution {
        dtypes,
        casting: Casting::No,
    })
}

fn inspect<const SMALLER: bool, const LARGER: bool>(
    method: &ArrayMethod,
    scalars: &[Option<&Literal>],
) -> Option<LoopFn> {
    let (position, num) = roles(method);
    let mut range = scalars[position]?.compared_to_range(num);
    if position == 0 {
        // `scalar op x` is `x` compared the other way round.
        range = -range;
    }
    let answer = match range {
        0 => return None,
        ..0 => SMALLER,
        _ => LARGER,
    };
    Some(LoopFn::Kernel(if answer { fill::<1> } else { fill::<0> }))
}

/// # Safety
/// See [`super::Kernel`]; the output is boolean.
unsafe fn fill<const RESULT: u8>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let (mut out, step) = (args[2], steps[2]);
    if step == 1 {
        // SAFETY: the output has `dims[0]` contiguous elements.
        unsafe { out.write_bytes(RESULT, dims[0] as usize) };
        return;
    }
    for _ in 0..dims[0] {
        // SAFETY: `out` stays within the output.
        unsafe { out.write(RESULT) };
        out = out.wrapping_offset(step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ufunc::registry;

    /// The constant answer of `ufunc(int8, scalar)` or `ufunc(scalar, int8)`.
    fn answer(ufunc: &str, scalar: i128, scalar_first: bool) -> Option<u8> {
        let int8 = DTypeClass::Num(TypeNum::Byte);
        let classes = if scalar_first {
            [PY_INT, int8, BOOL]
        } else {
            [int8, PY_INT, BOOL]
        };
        let method = registry::get(ufunc)
            .unwrap()
            .method_for(&classes)
            .unwrap()
            .clone();
        let literal = Literal::int(scalar);
        let scalars = if scalar_first {
            [Some(&literal), None]
        } else {
            [None, Some(&literal)]
        };
        let Some(LoopFn::Kernel(kernel)) = method.inspect.unwrap()(&method, &scalars) else {
            return None;
        };
        let mut out = [2_u8; 3];
        let args = [std::ptr::null_mut(), std::ptr::null_mut(), out.as_mut_ptr()];
        // SAFETY: only the output is used.
        unsafe { kernel(&args, &[2], &[0, 0, 2]) };
        assert_eq!((out[1], out[0]), (2, out[2]));
        Some(out[0])
    }

    #[test]
    fn scalars_out_of_range_have_an_answer() {
        assert_eq!(answer("less", 127, false), None);
        assert_eq!(answer("less", 128, false), Some(1));
        assert_eq!(answer("less", -129, false), Some(0));
        assert_eq!(answer("less", 128, true), Some(0));
        assert_eq!(answer("greater_equal", 300, true), Some(1));
        assert_eq!(answer("greater", -300, false), Some(1));
        assert_eq!(answer("equal", 300, false), Some(0));
        assert_eq!(answer("not_equal", -300, true), Some(1));
    }
}
