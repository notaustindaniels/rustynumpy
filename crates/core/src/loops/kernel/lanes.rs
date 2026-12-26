//! Which operands NumPy's vector loops accept (`umath/loops_utils.h.src`,
//! `common/simd/simd.h`).
//!
//! It matters where the vector loop rounds differently from the scalar one, as in
//! products and absolute values of complex numbers: everything else gives the same result on
//! every path.

use super::CpuLevel;

/// Do the `n` elements at `p` and at `q` lie in the way of each other
/// (`is_mem_overlap`)? Operands that cover the same range do not: that is an operation in
/// place.
#[inline(always)]
pub fn is_mem_overlap(p: *mut u8, p_step: isize, q: *mut u8, q_step: isize, n: usize) -> bool {
    let range = |p: *mut u8, step: isize| {
        let last = p.wrapping_offset(step.wrapping_mul(n as isize - 1));
        if step < 0 { (last as usize, p as usize) } else { (p as usize, last as usize) }
    };
    let ((p_first, p_last), (q_first, q_last)) = (range(p, p_step), range(q, q_step));
    let same = p_first == q_first && p_last == q_last;
    !(same || p_first > q_last || q_first > p_last)
}

/// Distance in parts of `PART` bytes. NumPy divides without sign, so a step backwards
/// becomes a huge one, and is refused where there is a limit.
#[inline(always)]
fn parts<const PART: usize>(step: isize) -> usize {
    step as usize / PART
}

/// Can the vector loop of this level read operands with this step (`npyv_loadable_stride`)?
/// `PART` is the size of a real number.
#[inline(always)]
pub fn loadable_stride<const PART: usize>(level: CpuLevel, step: isize) -> bool {
    match level {
        CpuLevel::V4 => parts::<PART>(step) <= i32::MAX as usize / 16,
        CpuLevel::V3 if PART == 4 => parts::<PART>(step) <= i32::MAX as usize / 8,
        _ => true,
    }
}

/// Can the vector loop of this level write operands with this step
/// (`npyv_storable_stride`)?
#[inline(always)]
pub fn storable_stride<const PART: usize>(level: CpuLevel, step: isize) -> bool {
    level != CpuLevel::V4 || parts::<PART>(step) <= i32::MAX as usize / 16
}
