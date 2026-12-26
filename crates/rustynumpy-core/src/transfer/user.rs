//! Casts from and to user-defined dtypes.
//!
//! Their loops only have to work for dtypes that they choose themselves, and for aligned
//! elements. Others are converted in up to three steps (`define_cast_for_descrs`).

use super::steps::Steps;
use super::{LoopFlags, Request, Transfer};
use crate::dtype::{DType, cast_info, user};
use crate::error::{Error, Result};

/// The cast between two dtypes at least one of which is user-defined, and none `object` or
/// `void`.
pub(super) fn find(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let Request {
        src, dst, aligned, ..
    } = *request;
    let Some(cast) = user::find_cast(src.num(), dst.num()) else {
        return Err(Error::type_(format!(
            "Cannot cast data from {src} to {dst}."
        )));
    };
    let resolved = cast.resolve(src, Some(dst))?;
    let main = cast.transfer(&resolved.from, &resolved.to)?;
    let must_wrap = !aligned && !main.flags().contains(LoopFlags::UNALIGNED_OK);
    let is_within_class = src.num() == dst.num();
    let step = |from: &DType, to: &DType| -> Result<Option<Box<dyn Transfer>>> {
        if !must_wrap {
            let is_view = || cast_info(from, to).is_some_and(|info| info.view_offset == Some(0));
            if from.ptr_eq(to) || is_view() {
                return Ok(None);
            }
            if is_within_class {
                // This would look for steps for the steps.
                return Err(Error::runtime(format!(
                    "Required internal cast from {from:?} to {to:?} was not done in a single step \
                     (a secondary cast must currently be between instances of the same DType class \
                     and such a cast must currently return the input descriptors unmodified)."
                )));
            }
        }
        super::find(&Request {
            src: from,
            dst: to,
            src_stride: None,
            dst_stride: None,
            ..*request
        })
        .map(Some)
    };
    if must_wrap && is_within_class {
        return Err(Error::runtime(format!(
            "The cast between instances of {} has to support unaligned elements.",
            crate::dtype::DTypeClass::Num(src.num()).repr()
        )));
    }
    let before = step(src, &resolved.from)?;
    let after = step(&resolved.to, dst)?;
    if before.is_none() && after.is_none() {
        return Ok(main);
    }
    let sizes = (resolved.from.itemsize(), resolved.to.itemsize());
    Ok(Box::new(Steps {
        before,
        main,
        after,
        sizes,
        any_alignment: must_wrap,
    }))
}
