//! Elementary functions, rounding and floating point inspection (`loops_umath_fp`,
//! `loops_exponent_log`, `loops_hyperbolic`, `loops_trigonometric`, `loops_half`,
//! `loops_unary_fp`, `loops_unary_fp_le`, `loops_modulo`, `loops_autovec`, `loops.c.src` and
//! `funcs.inc.src` in `umath/`, at NumPy's baseline CPU level).
//!
//! At that level the transcendental functions are those of the C library, called for one element
//! after the other. The layout of the operands therefore never influences the results.

mod real_imag;

use std::marker::PhantomData;

use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::{cmath, real};

use super::kernel::{CpuLevel, Kernel, Unary, binary, conjure, cpu_level, select, unary};
use crate::element::{Element, c64, c128, f16};
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn, UFuncBuilder};

/// Loop over a function that has to be called for every element, so that there is nothing to
/// gain from compiling it for several CPU levels.
unsafe fn each<A: Element, O: Element, F: Fn(A) -> O + Copy>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let f = conjure::<F>();
    let (mut a, mut o) = (args[0], args[1]);
    for _ in 0..dims[0] {
        // SAFETY: the operands are valid for `dims[0]` elements.
        unsafe { O::write(o, f(A::read(a))) };
        a = a.wrapping_offset(steps[0]);
        o = o.wrapping_offset(steps[1]);
    }
    Ok(())
}
fn call<A: Element, O: Element, F: Fn(A) -> O + Copy>(_: F) -> LoopFn {
    each::<A, O, F>
}

/// [`each`] for two operands.
unsafe fn each_pair<A: Element, B: Element, O: Element, F: Fn(A, B) -> O + Copy>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let f = conjure::<F>();
    let (mut a, mut b, mut o) = (args[0], args[1], args[2]);
    for _ in 0..dims[0] {
        // SAFETY: the operands are valid for `dims[0]` elements.
        unsafe { O::write(o, f(A::read(a), B::read(b))) };
        a = a.wrapping_offset(steps[0]);
        b = b.wrapping_offset(steps[1]);
        o = o.wrapping_offset(steps[2]);
    }
    Ok(())
}
fn call2<A: Element, B: Element, O: Element, F: Fn(A, B) -> O + Copy>(_: F) -> LoopFn {
    each_pair::<A, B, O, F>
}

/// [`each`] for two results.
unsafe fn each_two_out<A: Element, O: Element, P: Element, F: Fn(A) -> (O, P) + Copy>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let f = conjure::<F>();
    let (mut a, mut o, mut p) = (args[0], args[1], args[2]);
    for _ in 0..dims[0] {
        // SAFETY: the operands are valid for `dims[0]` elements.
        unsafe {
            let (first, second) = f(A::read(a));
            O::write(o, first);
            P::write(p, second);
        }
        a = a.wrapping_offset(steps[0]);
        o = o.wrapping_offset(steps[1]);
        p = p.wrapping_offset(steps[2]);
    }
    Ok(())
}
fn call_two_out<A: Element, O: Element, P: Element, F: Fn(A) -> (O, P) + Copy>(_: F) -> LoopFn {
    each_two_out::<A, O, P, F>
}

/// The same answer for every number: no integer is infinite.
unsafe fn constant<const ANSWER: bool>(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (o, step) = (args[1], steps[1]);
    // SAFETY: the output is valid for `dims[0]` elements.
    unsafe {
        if step == 1 {
            o.write_bytes(ANSWER as u8, dims[0]);
        } else {
            for i in 0..dims[0] as isize {
                bool::write(o.wrapping_offset(i * step), ANSWER);
            }
        }
    }
    Ok(())
}

/// [`Unary`] for `isnan`, `isinf`, `isfinite` and `signbit`. As in NumPy it ends without any
/// error, which also discards those of the conversion of the operand in a buffer.
///
/// NumPy's loops for `float` and `double` have a bug that is not reproduced: if the elements of
/// `out=` are not contiguous, they set only four or two of 16 elements, to the answers for
/// others. Our outputs that are new are not always visited in the order of their memory, so
/// some of their elements would stay uninitialised.
struct Question<A, F>(PhantomData<(A, F)>);
impl<A: Element, F: Fn(A) -> bool + Copy + 'static> Kernel for Question<A, F> {
    #[inline(always)]
    unsafe fn run(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        // SAFETY: the same operands.
        unsafe { Unary::<A, bool, F>::run(ctx, args, dims, steps)? };
        fpe::clear();
        Ok(())
    }
}
fn question<A: Element, F: Fn(A) -> bool + Copy + 'static>(_: F) -> LoopFn {
    select::<Question<A, F>>()
}

/// Remainder of a division truncated towards zero. That by zero is reported and gives 0; the
/// smallest integer is a multiple of -1 although the quotient is out of range.
trait IntegerFmod: Element {
    fn fmod(self, divisor: Self) -> Self;
}
macro_rules! integer_fmod {
    ($($t:ident)*) => {$(
        impl IntegerFmod for $t {
            #[inline(always)]
            fn fmod(self, divisor: $t) -> $t {
                if divisor == 0 {
                    fpe::raise(FpFlags::DIVIDE);
                    0
                } else {
                    self.wrapping_rem(divisor)
                }
            }
        }
    )*};
}
integer_fmod!(i8 u8 i16 u16 i32 u32 i64 u64);

/// Does the kernel for this process have instructions that round to an integer (SSE4.1)?
/// Without them `f64::floor` is a function call and the formulas of `real` are faster.
fn rounds_in_hardware() -> bool {
    cfg!(all_cpu_levels) && cpu_level() >= CpuLevel::V2
}

const BOOL_AND_INTEGERS: [char; 11] = ['?', 'b', 'B', 'h', 'H', 'i', 'I', 'l', 'L', 'q', 'Q'];

/// Rows of `isnan`, `isinf` or `isfinite` for types that have only finite numbers.
fn finite_types<const ANSWER: bool>(b: &mut UFuncBuilder) {
    for t in BOOL_AND_INTEGERS {
        b.row(&format!("{t}->?"), constant::<ANSWER>);
    }
}

/// Rows of `floor`, `ceil` or `trunc` for types that have only integers.
fn integral_types(b: &mut UFuncBuilder) {
    // A `bool` is copied as a byte, like any other number.
    for (types, kernel) in [
        ("?bB", unary(|x: u8| x)),
        ("hH", unary(|x: u16| x)),
        ("iI", unary(|x: u32| x)),
        ("lLqQ", unary(|x: u64| x)),
    ] {
        for t in types.chars() {
            b.row(&format!("{t}->{t}"), kernel);
        }
    }
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    // `longdouble` has the representation of `double`.

    /// Rows of a function of the C library, with its complex version if there is one.
    macro_rules! functions {
        ($real:ident $(, $complex:ident)?) => {{
            b.row("e->e", call(real::$real::<f16>));
            b.row("f->f", call(real::$real::<f32>));
            b.row("d->d", call(real::$real::<f64>));
            b.row("g->g", call(real::$real::<f64>));
            $(
                b.row("F->F", call(cmath::$complex::<f32>));
                b.row("D->D", call(cmath::$complex::<f64>));
                b.row("G->G", call(cmath::$complex::<f64>));
            )?
        }};
    }
    /// Rows for all real types, with `$make` choosing the kind of loop.
    macro_rules! reals {
        ($make:ident, $types:literal, $f:ident) => {{
            let row = |t: char| $types.replace('x', &t.to_string());
            b.row(&row('e'), $make(real::$f::<f16>));
            b.row(&row('f'), $make(real::$f::<f32>));
            b.row(&row('d'), $make(real::$f::<f64>));
            b.row(&row('g'), $make(real::$f::<f64>));
        }};
    }
    /// Rows of a function that rounds to an integer.
    macro_rules! rounding {
        ($real:ident, $method:ident) => {{
            let (f, d) = if rounds_in_hardware() {
                (unary(|x: f32| x.$method()), unary(|x: f64| x.$method()))
            } else {
                (unary(real::$real::<f32>), unary(real::$real::<f64>))
            };
            b.row("e->e", call(real::$real::<f16>));
            b.row("f->f", f);
            b.row("d->d", d);
            b.row("g->g", d);
        }};
    }
    macro_rules! integers {
        ($($t:ident $row:literal),*) => {{
            $(b.row($row, call2(<$t as IntegerFmod>::fmod));)*
        }};
    }
    /// Rows of a question about a complex number.
    macro_rules! complex_question {
        ($f:ident) => {{
            b.row("F->?", question(cmath::$f::<f32>));
            b.row("D->?", question(cmath::$f::<f64>));
            b.row("G->?", question(cmath::$f::<f64>));
        }};
    }

    match ufunc {
        "exp" => functions!(exp, cexp),
        "exp2" => functions!(exp2, cexp2),
        "expm1" => functions!(expm1, cexpm1),
        "log" => functions!(log, clog),
        "log2" => functions!(log2, clog2),
        "log10" => functions!(log10, clog10),
        "log1p" => functions!(log1p, clog1p),
        "sin" => functions!(sin, csin),
        "cos" => functions!(cos, ccos),
        "tan" => functions!(tan, ctan),
        "arcsin" => functions!(asin, casin),
        "arccos" => functions!(acos, cacos),
        "arctan" => functions!(atan, catan),
        "sinh" => functions!(sinh, csinh),
        "cosh" => functions!(cosh, ccosh),
        "tanh" => functions!(tanh, ctanh),
        "arcsinh" => functions!(asinh, casinh),
        "arccosh" => functions!(acosh, cacosh),
        "arctanh" => functions!(atanh, catanh),
        "cbrt" => functions!(cbrt),
        "sqrt" => {
            functions!(sqrt, csqrt);
            // The CPU does several at a time.
            b.row("f->f", unary(real::sqrt::<f32>));
            b.row("d->d", unary(real::sqrt::<f64>));
            b.row("g->g", unary(real::sqrt::<f64>));
        }

        "floor" => {
            integral_types(b);
            rounding!(floor, floor);
        }
        "ceil" => {
            integral_types(b);
            rounding!(ceil, ceil);
        }
        "trunc" => {
            integral_types(b);
            rounding!(trunc, trunc);
        }
        "rint" => {
            rounding!(rint, round_ties_even);
            b.row("F->F", unary(|z: c64| cmath::rint(z)));
            b.row("D->D", unary(|z: c128| cmath::rint(z)));
            b.row("G->G", unary(|z: c128| cmath::rint(z)));
        }

        "fabs" => reals!(unary, "x->x", absolute),
        "degrees" | "rad2deg" => reals!(unary, "x->x", rad2deg),
        "radians" | "deg2rad" => reals!(unary, "x->x", deg2rad),
        "spacing" => reals!(call, "x->x", spacing),
        "copysign" => reals!(binary, "xx->x", copysign),
        "nextafter" => reals!(call2, "xx->x", nextafter),
        "heaviside" => reals!(call2, "xx->x", heaviside),
        "hypot" => reals!(call2, "xx->x", hypot),
        "arctan2" => reals!(call2, "xx->x", atan2),
        "logaddexp" => reals!(call2, "xx->x", logaddexp),
        "logaddexp2" => reals!(call2, "xx->x", logaddexp2),
        "fmod" => {
            reals!(call2, "xx->x", fmod);
            integers!(i8 "bb->b", u8 "BB->B", i16 "hh->h", u16 "HH->H", i32 "ii->i", u32 "II->I",
                i64 "ll->l", u64 "LL->L", i64 "qq->q", u64 "QQ->Q");
        }

        "modf" => reals!(call_two_out, "x->xx", modf),
        "frexp" => reals!(call_two_out, "x->xi", frexp),
        "ldexp" => {
            reals!(call2, "xi->x", ldexp);
            reals!(call2, "xl->x", ldexp_i64);
        }

        "signbit" => reals!(question, "x->?", signbit),
        "isnan" => {
            finite_types::<false>(b);
            reals!(question, "x->?", isnan);
            complex_question!(isnan);
        }
        "isinf" => {
            finite_types::<false>(b);
            reals!(question, "x->?", isinf);
            complex_question!(isinf);
        }
        "isfinite" => {
            finite_types::<true>(b);
            reals!(question, "x->?", isfinite);
            complex_question!(isfinite);
        }

        "_arg" => {
            b.row("F->f", call(cmath::carg::<f32>));
            b.row("D->d", call(cmath::carg::<f64>));
            b.row("G->g", call(cmath::carg::<f64>));
        }
        "real" => real_imag::register::<false>(b),
        "imag" => real_imag::register::<true>(b),
        _ => {}
    }
}
