//! `np.clip`, ported from `clip.cpp`.

use super::drive::{self, custom};
use super::isa::avx512;
use crate::math::{Complex, Float, cmath, f16, fpstatus, half_ops, int, real};
use crate::ufunc::LoopFn;

/// A type that has a `clip` loop.
trait Clip: Copy + 'static {
    /// `min(max(x, lo), hi)`
    fn clip(self, lo: Self, hi: Self) -> Self;

    /// Whether the value makes the result NaN wherever it is used as a bound.
    #[inline(always)]
    fn is_nan_bound(self) -> bool {
        false
    }

    /// The same for bounds that are not NaN and do not change along the loop. NumPy has
    /// a different formula for this case, which matters for signed zeros.
    #[inline(always)]
    fn clip_constant(self, lo: Self, hi: Self) -> Self {
        self.clip(lo, hi)
    }
}

macro_rules! impl_clip {
    ($($t:ty: $clip:path;)*) => {$(
        impl Clip for $t {
            #[inline(always)]
            fn clip(self, lo: $t, hi: $t) -> $t {
                $clip(self, lo, hi)
            }
        }
    )*};
}

impl_clip! {
    i8: int::clip;
    u8: int::clip;
    i16: int::clip;
    u16: int::clip;
    i32: int::clip;
    u32: int::clip;
    i64: int::clip;
    u64: int::clip;
    f16: half_ops::clip;
}

impl<T: Float> Clip for Complex<T> {
    #[inline(always)]
    fn clip(self, lo: Self, hi: Self) -> Self {
        cmath::clip(self, lo, hi)
    }
}

macro_rules! impl_clip_float {
    ($($t:ty)*) => {$(
        impl Clip for $t {
            #[inline(always)]
            fn clip(self, lo: $t, hi: $t) -> $t {
                real::clip(self, lo, hi)
            }

            #[inline(always)]
            fn is_nan_bound(self) -> bool {
                self.is_nan()
            }

            #[inline(always)]
            fn clip_constant(self, lo: $t, hi: $t) -> $t {
                let x = if self < lo { lo } else { self };
                if x > hi { hi } else { x }
            }
        }
    )*};
}

impl_clip_float!(f32 f64);
rnp_math::extended_only! { impl_clip_float!(rnp_math::LongDouble); }

/// The loop for operands of the type with this character code.
pub(super) fn get(code: u8) -> Option<LoopFn> {
    use std::ffi::{c_int, c_long, c_uint, c_ulong};
    Some(match code {
        b'?' | b'B' => kernel::<u8>(),
        b'b' => kernel::<i8>(),
        b'h' => kernel::<i16>(),
        b'H' => kernel::<u16>(),
        b'i' => kernel::<c_int>(),
        b'I' => kernel::<c_uint>(),
        b'l' => kernel::<c_long>(),
        b'L' => kernel::<c_ulong>(),
        b'q' => kernel::<i64>(),
        b'Q' => kernel::<u64>(),
        b'e' => kernel::<f16>(),
        b'f' => kernel::<f32>(),
        b'g' => kernel::<rnp_math::LongDouble>(),
        b'd' => kernel::<f64>(),
        b'F' => kernel::<Complex<f32>>(),
        b'G' => kernel::<rnp_math::CLongDouble>(),
        b'D' => kernel::<Complex<f64>>(),
        _ => return None,
    })
}

fn kernel<T: Clip>() -> LoopFn {
    avx512(custom!(clip::<T: Clip>))
}

/// `_npy_clip`
///
/// # Safety
/// As for a [`Kernel`](crate::ufunc::Kernel).
#[inline(always)]
unsafe fn clip<T: Clip>(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    let n = dims[0] as usize;
    let (x, r) = ((args[0].cast_const(), steps[0]), (args[3], steps[3]));
    // SAFETY: forwarded from the caller.
    unsafe {
        if steps[1] == 0 && steps[2] == 0 && n != 0 {
            let (lo, hi) = (args[1].cast::<T>().read(), args[2].cast::<T>().read());
            if lo.is_nan_bound() || hi.is_nan_bound() {
                let nan = if lo.is_nan_bound() { lo } else { hi };
                drive::unary(x, r, n, |_: T| nan);
            } else {
                drive::unary(x, r, n, |x: T| x.clip_constant(lo, hi));
            }
        } else {
            for i in 0..n as isize {
                let at = |k: usize| args[k].wrapping_offset(i * steps[k]).cast::<T>();
                at(3).write(at(0).read().clip(at(1).read(), at(2).read()));
            }
        }
    }
    fpstatus::clear();
}
