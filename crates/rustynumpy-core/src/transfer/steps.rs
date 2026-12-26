//! Casts through temporary elements (`define_cast_for_descrs`).

use super::{BLOCK, LoopFlags, Transfer};
use crate::error::Result;

/// A cast whose loop does not work for the dtypes as they are, or not for the alignment of the
/// elements. Those of the main step must be plain data.
pub(super) struct Steps {
    pub(super) before: Option<Box<dyn Transfer>>,
    pub(super) main: Box<dyn Transfer>,
    pub(super) after: Option<Box<dyn Transfer>>,
    /// Those of the elements of the main step.
    pub(super) sizes: (usize, usize),
    /// Whether the main step only gets to see the buffers.
    pub(super) any_alignment: bool,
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
