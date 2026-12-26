//! Arithmetic on half precision numbers (`HALF_*` in `umath/loops.c.src`).
//!
//! It is done in single precision. NumPy converts one number at a time; here blocks of
//! them are converted, which gives the same results and errors.

use std::marker::PhantomData;

use rustynumpy_math::half::{f16_to_f32_raw, f32_to_f16_raw, from_f32, to_f32};

use crate::element::{Element, f16};
use crate::error::Result;
use crate::loops::kernel::lanes::is_mem_overlap;
use crate::loops::kernel::{Kernel, conjure, select};
use crate::ufunc::{LoopCtx, LoopFn};

/// Elements converted at a time.
const BLOCK: usize = 128;
const SIZE: isize = size_of::<f16>() as isize;

/// -1, 0 or 1; NaN for NaN.
#[inline(always)]
pub(super) fn sign(x: f16) -> f16 {
    let bits = x.to_bits();
    let magnitude = bits & 0x7fff;
    let one = f16::ONE.to_bits() | bits & 0x8000;
    let sign = if magnitude == 0 { 0 } else { one };
    f16::from_bits(if magnitude > f16::INFINITY.to_bits() { bits } else { sign })
}

/// The next `n <= BLOCK` elements in single precision; a single number for step 0.
///
/// # Safety
/// `p` must be readable for `n` elements at this step, which is 0 or `SIZE`.
#[inline(always)]
unsafe fn load(p: *const u8, step: isize, n: usize, to: &mut [f32; BLOCK]) {
    unsafe {
        if step == 0 {
            to[..n].fill(to_f32(f16::read(p)));
        } else {
            f16_to_f32_raw(p.cast(), to.as_mut_ptr(), n);
        }
    }
}

struct HalfUnary<F>(PhantomData<F>);
impl<F: Fn(f32) -> f32 + Copy + 'static> Kernel for HalfUnary<F> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = conjure::<F>();
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if sa == SIZE && so == SIZE && !is_mem_overlap(a, sa, o, so, n) {
                let (mut x, mut r) = ([0.0f32; BLOCK], [0.0f32; BLOCK]);
                for start in (0..n).step_by(BLOCK) {
                    let m = BLOCK.min(n - start);
                    let offset = start as isize * SIZE;
                    load(a.offset(offset), SIZE, m, &mut x);
                    for (r, x) in r[..m].iter_mut().zip(&x[..m]) {
                        *r = f(*x);
                    }
                    f32_to_f16_raw(r.as_ptr(), o.offset(offset).cast(), m);
                }
                return Ok(());
            }
            for i in 0..n as isize {
                let x = to_f32(f16::read(a.wrapping_offset(i * sa)));
                f16::write(o.wrapping_offset(i * so), from_f32(f(x)));
            }
        }
        Ok(())
    }
}

/// A reduction rounds to half precision only at its end.
struct HalfBinary<F>(PhantomData<F>);
impl<F: Fn(f32, f32) -> f32 + Copy + 'static> Kernel for HalfBinary<F> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = conjure::<F>();
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        let (sa, sb, so) = (steps[0], steps[1], steps[2]);
        let packed = |step: isize| step == 0 || step == SIZE;
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if a == o && sa == 0 && so == 0 {
                let mut acc = to_f32(f16::read(a));
                for i in 0..n as isize {
                    acc = f(acc, to_f32(f16::read(b.wrapping_offset(i * sb))));
                }
                f16::write(o, from_f32(acc));
                return Ok(());
            }
            if so == SIZE
                && packed(sa)
                && packed(sb)
                && !is_mem_overlap(a, sa, o, so, n)
                && !is_mem_overlap(b, sb, o, so, n)
            {
                let mut x = [0.0f32; BLOCK];
                let (mut y, mut r) = (x, x);
                for start in (0..n).step_by(BLOCK) {
                    let m = BLOCK.min(n - start);
                    let start = start as isize;
                    load(a.offset(start * sa), sa, m, &mut x);
                    load(b.offset(start * sb), sb, m, &mut y);
                    for ((r, x), y) in r[..m].iter_mut().zip(&x[..m]).zip(&y[..m]) {
                        *r = f(*x, *y);
                    }
                    f32_to_f16_raw(r.as_ptr(), o.offset(start * so).cast(), m);
                }
                return Ok(());
            }
            for i in 0..n as isize {
                let x = to_f32(f16::read(a.wrapping_offset(i * sa)));
                let y = to_f32(f16::read(b.wrapping_offset(i * sb)));
                f16::write(o.wrapping_offset(i * so), from_f32(f(x, y)));
            }
        }
        Ok(())
    }
}

pub(super) fn unary<F: Fn(f32) -> f32 + Copy + 'static>(_: F) -> LoopFn {
    select::<HalfUnary<F>>()
}
pub(super) fn binary<F: Fn(f32, f32) -> f32 + Copy + 'static>(_: F) -> LoopFn {
    select::<HalfBinary<F>>()
}
