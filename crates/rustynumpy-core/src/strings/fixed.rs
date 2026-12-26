//! The string ufuncs for `S` and `U` (`umath/string_ufuncs.cpp`).
//!
//! The inner loops are in [`rnp_text::strings::loops`], except for those of the
//! comparisons. What is left is to find the sizes of the results, which they leave
//! to the caller for the most part.

use super::compare::comparison_loop;
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Casting;
use crate::ufunc::{ArrayMethod, LoopCtx, LoopData, LoopFlags, LoopFn, Resolution, Ufunc};
use rnp_text::strings::loops::{
    CompareOp, LoopSpec, OperandKind, SizeRule, StringLoop, loop_specs,
};
use smallvec::SmallVec;
use std::sync::Arc;

/// Adds the loops for `S` and `U` to a built-in ufunc.
pub(super) fn register(ufunc: &mut Ufunc) {
    for mut spec in loop_specs() {
        if spec.ufunc != ufunc.name {
            continue;
        }
        spec.inner_loop = inner_loop(&spec);
        let classes: SmallVec<[DTypeClass; 6]> =
            spec.operands.iter().map(|&kind| class(kind)).collect();
        let mut flags = LoopFlags::NO_FP_ERRORS;
        if matches!(spec.ufunc, "multiply" | "_expandtabs_length") {
            // Strings that would be too long are left out, and the loop goes on.
            flags |= LoopFlags::DEFERS_ERRORS;
        }
        let method = ArrayMethod {
            flags,
            resolve,
            func: Some(LoopFn::Strided(run)),
            data: Some(Arc::new(spec)),
            ..ArrayMethod::new(spec.method, spec.nin, &classes)
        };
        // SAFETY: the table has the operands of each loop, and `run` respects their sizes.
        unsafe { ufunc.add_method(method) };
    }
}

fn inner_loop(spec: &LoopSpec) -> StringLoop {
    let operator = (0..6)
        .filter_map(CompareOp::from_py)
        .find(|op| op.ufunc_name() == spec.ufunc);
    match (operator, spec.operands[0]) {
        (Some(op), OperandKind::Unicode) => comparison_loop::<u32>(op),
        (Some(op), _) => comparison_loop::<u8>(op),
        (None, _) => spec.inner_loop,
    }
}

/// The dtype class of an operand.
pub(super) fn class(kind: OperandKind) -> DTypeClass {
    DTypeClass::Num(match kind {
        OperandKind::Bytes => TypeNum::String,
        OperandKind::Unicode => TypeNum::Unicode,
        OperandKind::VString => TypeNum::VString,
        OperandKind::Int64 => TypeNum::INT64,
        OperandKind::UInt64 => TypeNum::UINT64,
        OperandKind::Intp => TypeNum::INTP,
        OperandKind::Bool => TypeNum::Bool,
    })
}

fn spec(data: Option<&LoopData>) -> &LoopSpec {
    data.and_then(|data| data.downcast_ref())
        .expect("all methods for fixed-width strings have it")
}

/// The `resolve_descriptors` functions. Results have the metadata of the first
/// string.
fn resolve(method: &ArrayMethod, given: &[Option<DType>]) -> Result<Resolution> {
    let spec = spec(method.data.as_ref());
    let mut dtypes: SmallVec<[DType; 4]> = given
        .iter()
        .zip(&method.classes)
        .map(|(given, class)| match given {
            Some(dtype) => dtype.to_native(),
            None => class.default_dtype(),
        })
        .collect();
    let given: SmallVec<[Option<usize>; 6]> = given
        .iter()
        .map(|dtype| dtype.as_ref().map(DType::itemsize))
        .collect();
    match spec.sizes {
        SizeRule::Sum => {
            let size = dtypes[0].itemsize() + dtypes[1].itemsize();
            if size > i32::MAX as usize {
                return Err(Error::type_(format!(
                    "addition result string of length {size} is too large to store inside array."
                )));
            }
            dtypes[2] = dtypes[0].with_itemsize(size);
        }
        SizeRule::LikeFirst | SizeRule::LikeFirstWithoutOut => {
            spec.resolve_elsizes(&given)?;
            dtypes[spec.nin] = dtypes[0].clone();
        }
        SizeRule::Inputs | SizeRule::OutRequired(..) | SizeRule::PartitionOutRequired => {
            spec.resolve_elsizes(&given)?;
        }
    }
    Ok(Resolution {
        dtypes,
        casting: Casting::No,
    })
}

/// # Safety
/// See [`StridedLoop`](crate::ufunc::StridedLoop).
unsafe fn run(ctx: &LoopCtx<'_>, args: &[*mut u8], dims: &[isize], steps: &[isize]) -> Result<()> {
    let itemsizes: SmallVec<[usize; 6]> = ctx.dtypes.iter().map(DType::itemsize).collect();
    // SAFETY: both have the same contract, except that this one lets elements of an
    // output be read as other elements of an input later, which the loops allow for
    // by going through them in order.
    unsafe { (spec(ctx.data).inner_loop)(args, dims, steps, &itemsizes) }.map_err(Error::from)
}
