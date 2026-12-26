//! `power` and `float_power` (`@TYPE@_power` in `loops.c.src` and
//! `loops_umath_fp.dispatch.c.src`, `nc_pow` in `funcs.inc.src`).

use std::marker::PhantomData;
use std::mem::size_of;

use rustynumpy_math::{cmath, real};

use super::super::basic::{half_from_f32, half_to_f32};
use super::super::kernel::{Binary, Kernel, Unary, binary, select};
use crate::dtype::{DTypeClass, TypeNum};
use crate::element::{Element, c64, c128, f16};
use crate::err;
use crate::error::{Error, Result};
use crate::ufunc::{LoopCtx, LoopDef, LoopFlags, LoopFn, UFuncBuilder};

/// Integers with the arithmetic of C, which wraps around.
trait Wrapping: Element {
    const ONE: Self;
    fn times(self, other: Self) -> Self;
    /// `None` if negative.
    fn as_exponent(self) -> Option<u64>;
}
macro_rules! wrapping {
    ($($t:ident)*) => {$(
        impl Wrapping for $t {
            const ONE: $t = 1;
            #[inline(always)]
            fn times(self, other: $t) -> $t {
                self.wrapping_mul(other)
            }
            #[inline(always)]
            fn as_exponent(self) -> Option<u64> {
                u64::try_from(self).ok()
            }
        }
    )*};
}
wrapping!(i8 u8 i16 u16 i32 u32 i64 u64);

/// `base**exponent` by repeated squaring.
#[inline(always)]
fn raise<T: Wrapping>(mut base: T, exponent: u64) -> T {
    let mut out = if exponent & 1 != 0 { base } else { T::ONE };
    let mut rest = exponent >> 1;
    while rest > 0 {
        base = base.times(base);
        if rest & 1 != 0 {
            out = out.times(base);
        }
        rest >>= 1;
    }
    out
}

#[cold]
fn negative_exponent() -> Error {
    err!(Value, "Integers to negative integer powers are not allowed.")
}

/// Operands, count and steps of a loop: what a [`Kernel`] gets.
type Call<'a> = (&'a LoopCtx<'a>, &'a [*mut u8], &'a [usize], &'a [isize]);

/// Apply `f` to the first operand of a binary loop; the second one is not looked at.
///
/// # Safety
/// As for [`LoopFn`].
#[inline(always)]
unsafe fn to_first<T: Element, F: Fn(T) -> T + Copy + 'static>(_: F, call: Call) -> Result<()> {
    let (ctx, args, dims, steps) = call;
    unsafe { Unary::<T, T, F>::run(ctx, &[args[0], args[2]], dims, &[steps[0], steps[2]]) }
}

/// Elements that are raised to the same power together, for the sake of vector instructions.
const BLOCK: usize = 64;

/// The first operand to a power that is the same for all elements.
///
/// # Safety
/// As for [`LoopFn`].
#[inline(always)]
unsafe fn constant_exponent<T: Wrapping>(exponent: u64, call: Call) -> Result<()> {
    match exponent {
        0 => return unsafe { to_first(|_: T| T::ONE, call) },
        1 => return unsafe { to_first(|x: T| x, call) },
        2 => return unsafe { to_first(|x: T| x.times(x), call) },
        _ => {}
    }
    let (_, args, dims, steps) = call;
    let (a, o, n) = (args[0], args[2], dims[0]);
    let z = size_of::<T>();
    let (from, to, bytes) = (a as usize, o as usize, n * z);
    let mut done = 0;
    // An accumulation needs the result of the element before.
    let apart = from == to || from + bytes <= to || to + bytes <= from;
    if steps[0] == z as isize && steps[2] == z as isize && apart {
        while done + BLOCK <= n {
            let mut base = [T::ONE; BLOCK];
            let mut out = [T::ONE; BLOCK];
            for (i, x) in base.iter_mut().enumerate() {
                *x = unsafe { T::read(a.add((done + i) * z)) };
            }
            if exponent & 1 != 0 {
                out = base;
            }
            let mut rest = exponent >> 1;
            while rest > 0 {
                for x in &mut base {
                    *x = x.times(*x);
                }
                if rest & 1 != 0 {
                    for (r, x) in out.iter_mut().zip(&base) {
                        *r = r.times(*x);
                    }
                }
                rest >>= 1;
            }
            for (i, r) in out.iter().enumerate() {
                unsafe { T::write(o.add((done + i) * z), *r) };
            }
            done += BLOCK;
        }
    }
    for i in done as isize..n as isize {
        unsafe {
            let x = T::read(a.wrapping_offset(i * steps[0]));
            T::write(o.wrapping_offset(i * steps[2]), raise(x, exponent));
        }
    }
    Ok(())
}

/// `power` of integers. The results in front of a negative exponent have been written when
/// the error is returned.
struct IntegerPower<T>(PhantomData<T>);
impl<T: Wrapping> Kernel for IntegerPower<T> {
    #[inline(always)]
    unsafe fn run(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        if n == 0 {
            return Ok(());
        }
        unsafe {
            if steps[1] == 0 {
                let exponent = T::read(b).as_exponent().ok_or_else(negative_exponent)?;
                return constant_exponent::<T>(exponent, (ctx, args, dims, steps));
            }
            for i in 0..n as isize {
                let x = T::read(a.wrapping_offset(i * steps[0]));
                let y = T::read(b.wrapping_offset(i * steps[1]));
                let exponent = y.as_exponent().ok_or_else(negative_exponent)?;
                T::write(o.wrapping_offset(i * steps[2]), raise(x, exponent));
            }
        }
        Ok(())
    }
}

/// `power` of `f32` and `f64`. If the exponent has step 0, some values have short cuts that
/// give other results than the function `pow`: the root of `-inf` is not a number.
struct FloatPower<T>(PhantomData<T>);
impl<T: real::Float + Element> Kernel for FloatPower<T> {
    #[inline(always)]
    unsafe fn run(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        /// `Binary` needs the type of the closure, not its value.
        #[inline(always)]
        unsafe fn each<T: Element, F: Fn(T, T) -> T + Copy + 'static>(
            _: F,
            (ctx, args, dims, steps): Call,
        ) -> Result<()> {
            unsafe { Binary::<T, T, T, F>::run(ctx, args, dims, steps) }
        }
        let call = (ctx, args, dims, steps);
        unsafe {
            if steps[1] == 0 && dims[0] > 0 {
                let y = T::read(args[1]).to_f64();
                if y == -1.0 {
                    return to_first(|x: T| T::from_f64(1.0) / x, call);
                } else if y == 0.0 {
                    return to_first(|_: T| T::from_f64(1.0), call);
                } else if y == 0.5 {
                    return to_first(|x: T| x.c_sqrt(), call);
                } else if y == 1.0 {
                    return to_first(|x: T| x, call);
                } else if y == 2.0 {
                    return to_first(|x: T| x * x, call);
                }
            }
            each(|x: T, y: T| T::c_pow(x, y), call)
        }
    }
}

fn pow_f64() -> LoopFn {
    binary(|x: f64, y: f64| real::pow(x, y))
}
fn pow_c128() -> LoopFn {
    binary(|x: c128, y: c128| cmath::cpow(x, y))
}

pub(super) fn register(b: &mut UFuncBuilder) {
    use TypeNum::*;
    let mut row = |num: TypeNum, func, flags| {
        b.row_def(LoopDef::new([DTypeClass::Concrete(num); 3], func).flags(flags));
    };
    macro_rules! integers {
        ($($t:ident $num:ident),*) => {$(
            row($num, select::<IntegerPower<$t>>(), LoopFlags::LATE_ERRORS);
        )*};
    }
    integers!(i8 Byte, u8 UByte, i16 Short, u16 UShort, i32 Int, u32 UInt, i64 Long, u64 ULong,
        i64 LongLong, u64 ULongLong);
    row(Float, select::<FloatPower<f32>>(), LoopFlags::EXACT_RUNS);
    row(Double, select::<FloatPower<f64>>(), LoopFlags::EXACT_RUNS);
    let half = |x: f16, y: f16| half_from_f32(real::pow(half_to_f32(x), half_to_f32(y)));
    b.row("ee->e", binary(half));
    // `longdouble` has the representation of `double`, but no short cuts.
    b.row("gg->g", pow_f64());
    b.row("FF->F", binary(|x: c64, y: c64| cmath::cpow(x, y)));
    b.row("DD->D", pow_c128());
    b.row("GG->G", pow_c128());
}

/// `float_power` has no short cuts for certain exponents either.
pub(super) fn register_float_power(b: &mut UFuncBuilder) {
    b.row("dd->d", pow_f64());
    b.row("gg->g", pow_f64());
    b.row("DD->D", pow_c128());
    b.row("GG->G", pow_c128());
}
