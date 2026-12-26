//! Division, remainder, sign, absolute value and other arithmetic on numbers
//! (`umath/loops.c.src`, `loops_autovec.dispatch.c.src`, `loops_unary.dispatch.c.src`,
//! `loops_unary_fp.dispatch.c.src`, `loops_arithm_fp.dispatch.c.src`).
//!
//! What needs more than a formula for one element is in modules of its own: integer
//! division, half precision, and products, squares and absolute values of complex numbers.

pub(super) mod complex;
mod half;
mod int;
pub(crate) mod invariant;

use std::marker::PhantomData;
use std::ops::{Div, Mul, Neg};

use rustynumpy_math::{cmath, fpe, real};

use super::kernel::{Kernel, Unary, binary, conjure, ordered, select, unary};
use crate::element::{Complex, Element, f16};
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn, UFuncBuilder};
use int::Int;

/// `(p, q) = f(a, b)`
struct TwoOutputs<T, F>(PhantomData<(T, F)>);
impl<T: Element, F: Fn(T, T) -> (T, T) + Copy + 'static> Kernel for TwoOutputs<T, F> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = conjure::<F>();
        let (a, b, p, q) = (args[0], args[1], args[2], args[3]);
        let (sa, sb, sp, sq) = (steps[0], steps[1], steps[2], steps[3]);
        for i in 0..dims[0] as isize {
            unsafe {
                let x = T::read(a.wrapping_offset(i * sa));
                let y = T::read(b.wrapping_offset(i * sb));
                let (first, second) = f(x, y);
                T::write(p.wrapping_offset(i * sp), first);
                T::write(q.wrapping_offset(i * sq), second);
            }
        }
        Ok(())
    }
}
fn two_outputs<T: Element, F: Fn(T, T) -> (T, T) + Copy + 'static>(_: F) -> LoopFn {
    select::<TwoOutputs<T, F>>()
}

/// Unary kernel that clears the floating point flags at its end, those raised before it
/// included, as NumPy's does.
struct Quiet<T, F>(PhantomData<(T, F)>);
impl<T: Element, F: Fn(T) -> T + Copy + 'static> Kernel for Quiet<T, F> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        unsafe { Unary::<T, T, F>::run(c, args, dims, steps)? };
        fpe::clear();
        Ok(())
    }
}
fn quiet<T: Element, F: Fn(T) -> T + Copy + 'static>(_: F) -> LoopFn {
    select::<Quiet<T, F>>()
}

fn integer<T: Int>(ufunc: &str, b: &mut UFuncBuilder, c: char) {
    let (one, two) = (format!("{c}->{c}"), format!("{c}{c}->{c}"));
    match ufunc {
        "absolute" => b.row(&one, unary(|x: T| x.magnitude())),
        "conjugate" | "positive" => b.row(&one, unary(|x: T| x)),
        "divmod" => b.row(&format!("{c}{c}->{c}{c}"), int::divmod::<T>()),
        "floor_divide" => b.row(&two, int::floor_divide::<T>()),
        "negative" => b.row(&one, unary(|x: T| T::ZERO.minus(x))),
        "_ones_like" => b.row(&one, unary(|_: T| T::ONE)),
        "reciprocal" => b.row(&one, int::reciprocal::<T>()),
        "remainder" => b.row(&two, int::remainder::<T>()),
        "sign" => b.row(&one, unary(|x: T| x.signum())),
        "square" => b.row(&one, unary(|x: T| x.times(x))),
        _ => return,
    };
}

/// `f32` and `f64`
trait Float:
    Element + real::Real + PartialOrd + Mul<Output = Self> + Div<Output = Self> + From<f32>
{
}
impl Float for f32 {}
impl Float for f64 {}

fn float<T: Float>(ufunc: &str, b: &mut UFuncBuilder, c: char) {
    let (one, two) = (format!("{c}->{c}"), format!("{c}{c}->{c}"));
    match ufunc {
        "absolute" => b.row(&one, quiet(real::absolute::<T>)),
        "conjugate" | "positive" => b.row(&one, unary(|x: T| x)),
        "divide" => b.row(&two, ordered(|x: T, y: T| x / y)),
        "divmod" => b.row(&format!("{c}{c}->{c}{c}"), two_outputs(real::divmod::<T>)),
        "floor_divide" => b.row(&two, ordered(real::floor_divide::<T>)),
        "negative" => b.row(&one, quiet(real::negative::<T>)),
        "_ones_like" => b.row(&one, unary(|_: T| T::from(1.0))),
        "reciprocal" => b.row(&one, unary(|x: T| T::from(1.0) / x)),
        "remainder" => b.row(&two, ordered(real::remainder::<T>)),
        "sign" => b.row(&one, quiet(real::sign::<T>)),
        "square" => b.row(&one, unary(|x: T| x * x)),
        _ => return,
    };
}

fn half_precision(ufunc: &str, b: &mut UFuncBuilder) {
    match ufunc {
        // These do not calculate, so they raise no errors either.
        "absolute" => b.row("e->e", unary(real::absolute::<f16>)),
        "conjugate" | "positive" => b.row("e->e", unary(|x: f16| x)),
        "negative" => b.row("e->e", unary(real::negative::<f16>)),
        "_ones_like" => b.row("e->e", unary(|_: f16| f16::ONE)),
        "sign" => b.row("e->e", unary(half::sign)),

        "divide" => b.row("ee->e", half::binary(|x, y| x / y)),
        "reciprocal" => b.row("e->e", half::unary(|x| 1.0 / x)),
        "square" => b.row("e->e", half::unary(|x| x * x)),
        "divmod" => b.row("ee->ee", two_outputs(real::divmod::<f16>)),
        "floor_divide" => b.row("ee->e", ordered(real::floor_divide::<f16>)),
        "remainder" => b.row("ee->e", ordered(real::remainder::<f16>)),
        _ => return,
    };
}

/// `extended`: the type is `clongdouble`, for which NumPy has only the portable loops.
fn complex_numbers<T>(ufunc: &str, b: &mut UFuncBuilder, real: char, extended: bool)
where
    T: Float + Neg<Output = T> + complex::Part + real::Float,
    Complex<T>: Element,
{
    let c = real.to_ascii_uppercase();
    let one = format!("{c}->{c}");
    match ufunc {
        "absolute" => {
            b.row_reading_ahead(&format!("{c}->{real}"), complex::absolute::<T>(extended))
        }
        "conjugate" => b.row(&one, unary(|z: Complex<T>| Complex::new(z.re, -z.im))),
        "divide" => b.row(&format!("{c}{c}->{c}"), binary(cmath::divide::<T>)),
        "negative" => b.row(&one, unary(|z: Complex<T>| Complex::new(-z.re, -z.im))),
        "_ones_like" => {
            b.row(&one, unary(|_: Complex<T>| Complex::new(T::from(1.0), T::from(0.0))))
        }
        "positive" => b.row(&one, unary(|z: Complex<T>| z)),
        "reciprocal" => b.row(&one, complex::reciprocal::<T>()),
        "sign" => b.row(&one, unary(cmath::sign::<T>)),
        "square" => b.row_reading_ahead(&one, complex::square::<T>(extended)),
        _ => return,
    };
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    match ufunc {
        "absolute" => {
            b.row("?->?", unary(|x: bool| x));
        }
        "_ones_like" => {
            b.row("?->?", unary(|_: bool| true));
        }
        "conjugate" | "divide" | "divmod" | "floor_divide" | "negative" | "positive"
        | "reciprocal" | "remainder" | "sign" | "square" => {}
        _ => return,
    }
    integer::<i8>(ufunc, b, 'b');
    integer::<u8>(ufunc, b, 'B');
    integer::<i16>(ufunc, b, 'h');
    integer::<u16>(ufunc, b, 'H');
    integer::<i32>(ufunc, b, 'i');
    integer::<u32>(ufunc, b, 'I');
    integer::<i64>(ufunc, b, 'l');
    integer::<u64>(ufunc, b, 'L');
    integer::<i64>(ufunc, b, 'q');
    integer::<u64>(ufunc, b, 'Q');
    half_precision(ufunc, b);
    float::<f32>(ufunc, b, 'f');
    float::<f64>(ufunc, b, 'd');
    complex_numbers::<f32>(ufunc, b, 'f', false);
    complex_numbers::<f64>(ufunc, b, 'd', false);
    // `longdouble` has the representation of `double`.
    float::<f64>(ufunc, b, 'g');
    complex_numbers::<f64>(ufunc, b, 'g', true);
}
