//! Casts from and to user-defined dtypes.
//!
//! Their loops only have to work for dtypes that they choose themselves, and for aligned
//! elements. Others are converted in up to three steps (`define_cast_for_descrs`).

use super::{BLOCK, LoopFlags, Request, Transfer};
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

struct Steps {
    before: Option<Box<dyn Transfer>>,
    main: Box<dyn Transfer>,
    after: Option<Box<dyn Transfer>>,
    /// Those of the elements of the main step.
    sizes: (usize, usize),
    /// Whether the main step only gets to see the buffers.
    any_alignment: bool,
}

/// Aligned room for elements.
fn buffer(count: usize, size: usize) -> Vec<u128> {
    vec![0; (count * size).div_ceil(size_of::<u128>())]
}

/// `_strided_to_strided_multistep_cast`
impl Transfer for Steps {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let room = BLOCK.min(n);
        let room_for = |step: &Option<_>, size| buffer(if step.is_some() { room } else { 0 }, size);
        let mut from = room_for(&self.before, self.sizes.0);
        let mut to = room_for(&self.after, self.sizes.1);
        for start in (0..n).step_by(BLOCK) {
            let count = BLOCK.min(n - start);
            // SAFETY: the caller vouches for the runs, and the buffers have room for `room`
            // elements, which are plain data.
            unsafe {
                let mut src = (src.offset(start as isize * ss), ss);
                let dst = (dst.offset(start as isize * ds), ds);
                if let Some(before) = &self.before {
                    let buffer = (from.as_mut_ptr().cast::<u8>(), self.sizes.0 as isize);
                    before.run(src.0, src.1, buffer.0, buffer.1, count)?;
                    src = (buffer.0, buffer.1);
                }
                match &self.after {
                    None => self.main.run(src.0, src.1, dst.0, dst.1, count)?,
                    Some(after) => {
                        let buffer = (to.as_mut_ptr().cast::<u8>(), self.sizes.1 as isize);
                        self.main.run(src.0, src.1, buffer.0, buffer.1, count)?;
                        after.run(buffer.0, buffer.1, dst.0, dst.1, count)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        let others = [&self.before, &self.after];
        let all = others.into_iter().flatten().map(|step| step.flags());
        let combined = all.fold(self.main.flags(), |a, b| {
            (a | b) & LoopFlags::NEEDS_HOST
                | a & b & (LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK)
        });
        match self.any_alignment {
            true => combined | LoopFlags::UNALIGNED_OK,
            false => combined,
        }
    }
}
