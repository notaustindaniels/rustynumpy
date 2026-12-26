//! Promoters of the numeric ufuncs (`logical_ufunc_promoter` in
//! `dispatching.cpp`). Those for strings belong to [`crate::strings`].

use super::{ClassPattern, Ufunc};
use crate::dtype::{DTypeClass, TypeNum};
use crate::error::Result;
use smallvec::SmallVec;

const BOOL: DTypeClass = DTypeClass::Num(TypeNum::Bool);
const OBJECT: DTypeClass = DTypeClass::Num(TypeNum::Object);

pub(super) fn register(ufunc: &mut Ufunc) {
    if matches!(&*ufunc.name, "logical_and" | "logical_or" | "logical_xor") {
        ufunc.add_promoter(&[ClassPattern::AnyDType; 3], promote_logical);
    }
}

/// The logical ufuncs can use `??->?` for everything that casts to bool. Only if
/// objects are involved, and the output is not given as something else, they use
/// the object loop, whose results may be any object.
fn promote_logical(
    _: &Ufunc,
    classes: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<SmallVec<[DTypeClass; 4]>>> {
    let has_object = signature
        .iter()
        .zip(classes)
        .any(|(fixed, class)| fixed.or(*class) == Some(OBJECT));
    let force_object = has_object && classes[2].is_none_or(|class| class == OBJECT);
    let default = if force_object { OBJECT } else { BOOL };
    Ok(Some(
        signature
            .iter()
            .map(|fixed| fixed.unwrap_or(default))
            .collect(),
    ))
}
