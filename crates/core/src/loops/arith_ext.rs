//! Power, shifts, bitwise operations, gcd and lcm on numbers (`loops.c.src`,
//! `loops_autovec.dispatch.c.src`, `loops_umath_fp.dispatch.c.src`, and the integer
//! functions of `npy_math_internal.h.src`).

mod operator;
mod power;

use std::marker::PhantomData;

use rustynumpy_math::fpe;
use rustynumpy_math::real::Integer;

use super::kernel::{Binary, Kernel, binary, logical_and, logical_or, reorderable, select, unary};
use crate::element::Element;
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn, UFuncBuilder};

/// `left_shift`. Without AVX2 the compiler shifts by means of floating point conversions,
/// which raise errors that nobody should see. NumPy has the same problem, and `CLEARS` all
/// errors in the loops of four types, those of the conversion of the operands included.
struct LeftShift<K, const CLEARS: bool>(PhantomData<K>);
impl<K: Kernel, const CLEARS: bool> Kernel for LeftShift<K, CLEARS> {
    #[inline(always)]
    unsafe fn run(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let before = if CLEARS { fpe::FpFlags::EMPTY } else { fpe::get() };
        unsafe { K::run(ctx, args, dims, steps)? };
        if fpe::get() != before {
            fpe::clear();
            fpe::raise(before);
        }
        Ok(())
    }
}
fn left_shift<T: Element, const CLEARS: bool>(f: impl Fn(T, T) -> T + Copy + 'static) -> LoopFn {
    fn of<T: Element, F: Fn(T, T) -> T + Copy + 'static, const CLEARS: bool>(_: F) -> LoopFn {
        select::<LeftShift<Binary<T, T, T, F>, CLEARS>>()
    }
    of::<T, _, CLEARS>(f)
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    /// Rows of all integer types with the same kernel.
    macro_rules! integers {
        (reorderable $op:tt) => {
            integers!(@same reorderable, |x, y| x $op y)
        };
        (binary $method:ident) => {
            integers!(@same binary, |x, y| Integer::$method(x, y))
        };
        (@same $kernel:ident, |$x:ident, $y:ident| $body:expr) => {
            integers!(@same $kernel, |$x, $y| $body, i8 "bb->b", u8 "BB->B", i16 "hh->h",
                u16 "HH->H", i32 "ii->i", u32 "II->I", i64 "ll->l", u64 "LL->L", i64 "qq->q",
                u64 "QQ->Q")
        };
        (@same $kernel:ident, |$x:ident, $y:ident| $body:expr, $($t:ident $row:literal),*) => {{
            $(b.row($row, $kernel(|$x: $t, $y: $t| -> $t { $body }));)*
        }};
    }
    macro_rules! integers_unary {
        (|$x:ident| $body:expr, $($t:ident $row:literal),*) => {{
            $(b.row($row, unary(|$x: $t| $body));)*
        }};
    }
    match ufunc {
        "bitwise_and" => {
            b.row("??->?", logical_and::<bool>());
            integers!(reorderable &);
        }
        "bitwise_or" => {
            b.row("??->?", logical_or::<bool>());
            integers!(reorderable |);
        }
        "bitwise_xor" => {
            b.row("??->?", reorderable(|x: bool, y: bool| x ^ y));
            integers!(reorderable ^);
        }
        "invert" => {
            b.row("?->?", unary(|x: bool| !x));
            integers_unary!(|x| !x, i8 "b->b", u8 "B->B", i16 "h->h", u16 "H->H", i32 "i->i",
                u32 "I->I", i64 "l->l", u64 "L->L", i64 "q->q", u64 "Q->Q");
        }
        "bitwise_count" => integers_unary!(|x| Integer::popcount(x), i8 "b->B", u8 "B->B",
            i16 "h->B", u16 "H->B", i32 "i->B", u32 "I->B", i64 "l->B", u64 "L->B", i64 "q->B",
            u64 "Q->B"),
        "left_shift" => {
            macro_rules! rows {
                ($($t:ident $clears:literal $row:literal),*) => {{
                    $(b.row($row, left_shift::<$t, $clears>(|x, y| x.lshift(y)));)*
                }};
            }
            rows!(i8 false "bb->b", u8 false "BB->B", i16 false "hh->h", u16 false "HH->H",
                i32 true "ii->i", u32 true "II->I", i64 true "ll->l", u64 true "LL->L",
                i64 false "qq->q", u64 false "QQ->Q");
        }
        "right_shift" => integers!(binary rshift),
        "gcd" => integers!(binary gcd),
        "lcm" => integers!(binary lcm),
        "power" => power::register(b),
        "float_power" => power::register_float_power(b),
        _ => {}
    }
}
