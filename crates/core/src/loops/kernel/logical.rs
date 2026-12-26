//! `logical_and` and `logical_or`, whose reductions stop as soon as the result
//! is known (`loops_logical.dispatch.cpp`, `loops_utils.h.src`).

use std::marker::PhantomData;
use std::mem::size_of;

use super::{Kernel, is_reduction, run_binary, select};
use crate::cast::CastTo;
use crate::element::Element;
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn};

/// Is there an element whose truth value is `WANTED`? Contiguous elements are
/// looked at in blocks of 64 bytes.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
unsafe fn contains<T: Element + CastTo<bool>, const WANTED: bool>(
    p: *const u8,
    s: isize,
    n: usize,
) -> bool {
    let z = size_of::<T>();
    let mut i = 0;
    unsafe {
        if s == z as isize {
            let block = 64 / z;
            while i + block <= n {
                let mut found = false;
                for k in 0..block {
                    found |= T::read(p.add((i + k) * z)).cast_to() == WANTED;
                }
                if found {
                    return true;
                }
                i += block;
            }
        }
        while i < n {
            if T::read(p.wrapping_offset(i as isize * s)).cast_to() == WANTED {
                return true;
            }
            i += 1;
        }
    }
    false
}

/// Is any of `n` elements true? Inline this into a [`Kernel`].
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
pub unsafe fn any<T: Element + CastTo<bool>>(p: *const u8, s: isize, n: usize) -> bool {
    unsafe { contains::<T, true>(p, s, n) }
}
/// Are all of `n` elements true? Inline this into a [`Kernel`].
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
pub unsafe fn all<T: Element + CastTo<bool>>(p: *const u8, s: isize, n: usize) -> bool {
    unsafe { !contains::<T, false>(p, s, n) }
}

pub(crate) struct Logical<T, const OR: bool>(PhantomData<T>);
impl<T: Element + CastTo<bool>, const OR: bool> Kernel for Logical<T, OR> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = |x: T, y: T| if OR { x.cast_to() | y.cast_to() } else { x.cast_to() & y.cast_to() };
        unsafe {
            if is_reduction(args, steps) {
                let (a, b, o, sb, n) = (args[0], args[1], args[2], steps[1], dims[0]);
                // The first operand is the result so far, a bool.
                let acc = bool::read(a);
                if acc != OR {
                    bool::write(o, if OR { any::<T>(b, sb, n) } else { all::<T>(b, sb, n) });
                } else {
                    bool::write(o, acc);
                }
            } else {
                run_binary(f, c, args, dims, steps)?;
            }
        }
        Ok(())
    }
}

/// Kernel of `logical_and`: `T, T -> bool`. In a reduction the first operand is a
/// bool.
pub fn logical_and<T: Element + CastTo<bool>>() -> LoopFn {
    select::<Logical<T, false>>()
}
/// Kernel of `logical_or`: `T, T -> bool`. In a reduction the first operand is a
/// bool.
pub fn logical_or<T: Element + CastTo<bool>>() -> LoopFn {
    select::<Logical<T, true>>()
}

#[cfg(test)]
mod tests {
    use super::super::{CpuLevel, select_at};
    use super::*;
    use crate::ufunc::test_ctx;

    #[test]
    fn reductions_find_the_deciding_element() {
        let ctx = test_ctx();
        for level in [CpuLevel::Base, CpuLevel::V2, CpuLevel::V3, CpuLevel::V4] {
            let or = select_at::<Logical<f64, true>>(level);
            let and = select_at::<Logical<f64, false>>(level);
            for n in [0usize, 1, 7, 8, 9, 63, 64, 65] {
                for at in (0..n).step_by(5).map(Some).chain([None]) {
                    for s in [1usize, 2] {
                        let (mut v, mut w) = (vec![0.0f64; 2 * n], vec![f64::NAN; 2 * n]);
                        if let Some(i) = at {
                            (v[i * s], w[i * s]) = (0.5, -0.0);
                        }
                        let go = |f: LoopFn, start: bool, v: &[f64]| {
                            let mut acc = start;
                            let o = &mut acc as *mut bool as *mut u8;
                            let args = [o, v.as_ptr() as *mut u8, o];
                            unsafe { f(&ctx, &args, &[n], &[0, 8 * s as isize, 0]) }.unwrap();
                            acc
                        };
                        assert_eq!(go(or, false, &v), at.is_some());
                        assert!(go(or, true, &v));
                        assert_eq!(go(and, true, &w), at.is_none());
                        assert!(!go(and, false, &w));
                    }
                }
            }
        }
    }
}
