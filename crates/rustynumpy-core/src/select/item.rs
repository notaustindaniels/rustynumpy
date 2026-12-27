//! Reading single numbers from memory that may be unaligned or byte-swapped.

use crate::math::{Complex, f16};
use crate::sort_kernels::Datetime64;

/// Numbers whose byte order can be reversed. The parts of a complex number are
/// reversed separately.
pub(super) trait Swap: Copy {
    fn swapped(self) -> Self;
}

macro_rules! swap_integers {
    ($($t:ty),*) => {$(
        impl Swap for $t {
            #[inline(always)]
            fn swapped(self) -> Self {
                self.swap_bytes()
            }
        }
    )*};
}
swap_integers!(i8, u8, i16, u16, i32, u32, i64, u64);

macro_rules! swap_floats {
    ($($t:ty),*) => {$(
        impl Swap for $t {
            #[inline(always)]
            fn swapped(self) -> Self {
                <$t>::from_bits(self.to_bits().swap_bytes())
            }
        }
    )*};
}
swap_floats!(f16, f32, f64);
rnp_math::extended_only! {
    impl Swap for rnp_math::LongDouble {
        fn swapped(self)->Self {self.swap_storage()}
    }
}

impl Swap for Datetime64 {
    #[inline(always)]
    fn swapped(self) -> Self {
        Datetime64(self.0.swap_bytes())
    }
}

impl<T: Swap> Swap for Complex<T> {
    #[inline(always)]
    fn swapped(self) -> Self {
        Complex {
            re: self.re.swapped(),
            im: self.im.swapped(),
        }
    }
}

/// Reads the number at `p`, which need not be aligned and is in the opposite byte
/// order if `SWAP` is set.
///
/// # Safety
/// `p` must point to a readable `T`.
#[inline(always)]
pub(super) unsafe fn load<T: Swap, const SWAP: bool>(p: *const u8) -> T {
    // SAFETY: guaranteed by the caller.
    let value = unsafe { p.cast::<T>().read_unaligned() };
    if SWAP { value.swapped() } else { value }
}
