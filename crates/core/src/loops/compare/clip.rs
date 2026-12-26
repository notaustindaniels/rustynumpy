//! The ufunc `clip` (`umath/clip.cpp`).

use std::marker::PhantomData;
use std::mem::size_of;

use super::super::kernel::{Kernel, select};
use super::order::{GT, LT, Ordered, maximum, minimum, plain_less};
use crate::element::{Element, c64, c128, f16};
use crate::error::Result;
use crate::ufunc::{LoopCtx, UFuncBuilder};

/// A type with bounds.
trait Clip: Ordered {
    /// `min` and `max` are checked for NaN once if they are the same for all elements.
    const FLOAT: bool = false;
    /// The larger number. A NaN in either operand is propagated.
    fn at_least(self, min: Self) -> Self;
    fn at_most(self, max: Self) -> Self;
}

macro_rules! clip {
    (integer $($t:ident)*) => {$(
        impl Clip for $t {
            #[inline(always)]
            fn at_least(self, min: $t) -> $t { if self > min { self } else { min } }
            #[inline(always)]
            fn at_most(self, max: $t) -> $t { if self < max { self } else { max } }
        }
    )*};
    (float $($t:ident)*) => {$(
        impl Clip for $t {
            const FLOAT: bool = true;
            #[inline(always)]
            fn at_least(self, min: $t) -> $t { if self.is_nan() | (self > min) { self } else { min } }
            #[inline(always)]
            fn at_most(self, max: $t) -> $t { if self.is_nan() | (self < max) { self } else { max } }
        }
    )*};
    (complex $($t:ident)*) => {$(
        impl Clip for $t {
            #[inline(always)]
            fn at_least(self, min: $t) -> $t {
                if Ordered::is_nan(self) | plain_less(min, self) { self } else { min }
            }
            #[inline(always)]
            fn at_most(self, max: $t) -> $t {
                if Ordered::is_nan(self) | plain_less(self, max) { self } else { max }
            }
        }
    )*};
}
clip!(integer bool i8 u8 i16 u16 i32 u32 i64 u64);
clip!(float f32 f64);
clip!(complex c64 c128);
// Of equal halves the first one wins.
impl Clip for f16 {
    #[inline(always)]
    fn at_least(self, min: f16) -> f16 {
        maximum(self, min)
    }
    #[inline(always)]
    fn at_most(self, max: f16) -> f16 {
        minimum(self, max)
    }
}

/// `o[i] = f(a[i])` for `i < n`, in order.
///
/// # Safety
/// Both operands must be valid for `n` elements at their steps.
#[inline(always)]
unsafe fn map<T: Element>(
    a: *const u8,
    sa: isize,
    o: *mut u8,
    so: isize,
    n: usize,
    f: impl Fn(T) -> T,
) {
    let z = size_of::<T>();
    unsafe {
        if sa == z as isize && so == z as isize {
            if a == o {
                // The compiler sees that the operands are the same.
                for i in 0..n {
                    T::write(o.add(i * z), f(T::read(o.add(i * z))));
                }
            } else {
                for i in 0..n {
                    T::write(o.add(i * z), f(T::read(a.add(i * z))));
                }
            }
        } else {
            for i in 0..n as isize {
                T::write(o.wrapping_offset(i * so), f(T::read(a.wrapping_offset(i * sa))));
            }
        }
    }
}

struct Clipped<T>(PhantomData<T>);
impl<T: Clip> Kernel for Clipped<T> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, lo, hi, o, n) = (args[0], args[1], args[2], args[3], dims[0]);
        let (sa, slo, shi, so) = (steps[0], steps[1], steps[2], steps[3]);
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if slo == 0 && shi == 0 && n > 0 {
                let (min, max) = (T::read(lo), T::read(hi));
                if !T::FLOAT {
                    map(a, sa, o, so, n, |x: T| x.at_least(min).at_most(max));
                } else if min.is_nan() || max.is_nan() {
                    let nan = if min.is_nan() { min } else { max };
                    map(a, sa, o, so, n, |_: T| nan);
                } else {
                    // The comparisons are false for NaN. Of two zeros the element stays.
                    map(a, sa, o, so, n, |x: T| {
                        let x = if T::holds::<{ LT }>(x, min) { min } else { x };
                        if T::holds::<{ GT }>(x, max) { max } else { x }
                    });
                }
            } else if [sa, slo, shi, so] == [size_of::<T>() as isize; 4] {
                for i in (0..n).map(|i| i * size_of::<T>()) {
                    let (min, max) = (T::read(lo.add(i)), T::read(hi.add(i)));
                    T::write(o.add(i), T::read(a.add(i)).at_least(min).at_most(max));
                }
            } else {
                for i in 0..n as isize {
                    let x = T::read(a.wrapping_offset(i * sa));
                    let min = T::read(lo.wrapping_offset(i * slo));
                    let max = T::read(hi.wrapping_offset(i * shi));
                    T::write(o.wrapping_offset(i * so), x.at_least(min).at_most(max));
                }
            }
        }
        rustynumpy_math::fpe::clear();
        Ok(())
    }
}

pub(super) fn register(b: &mut UFuncBuilder) {
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$({
            let func = select::<Clipped<$t>>();
            $(b.row($row, func);)*
        })*};
    }
    rows! {
        bool "???->?"; i8 "bbb->b"; u8 "BBB->B"; i16 "hhh->h"; u16 "HHH->H"; i32 "iii->i";
        u32 "III->I"; i64 "lll->l" "qqq->q"; u64 "LLL->L" "QQQ->Q"; f16 "eee->e"; f32 "fff->f";
        f64 "ddd->d" "ggg->g"; c64 "FFF->F"; c128 "DDD->D" "GGG->G";
    }
}
