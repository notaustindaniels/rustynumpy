//! Ufunc loops for `datetime64` and `timedelta64` (`loops.c.src`, `loops_autovec.dispatch.c.src`,
//! `clip.cpp`).
//!
//! The type resolvers see to it that all operands have the same unit, so both types are plain
//! integers here, the smallest of which is [`NAT`].

use std::hint::black_box;
use std::marker::PhantomData;

use rustynumpy_math::fpe::{self, FpFlags};

use super::calendar::NAT;
use crate::cast::CastTo;
use crate::dtype::{DTypeClass, TypeNum};
use crate::element::Element;
use crate::error::{Error, Result};
use crate::loops::arith::invariant::Upto;
use crate::loops::kernel::{Kernel, binary, is_reduction, reorderable, select, unary};
use crate::ufunc::{LoopCtx, LoopDef, LoopFlags, UFuncBuilder};

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    macro_rules! rows {
        ($($row:literal $func:expr),* $(,)?) => {{ $(b.row($row, $func);)* }};
    }
    /// A function that treats both types alike.
    macro_rules! both {
        ($ones:literal $twos:literal $func:expr) => {{
            let func = $func;
            rows! { $ones func, $twos func }
        }};
    }
    match ufunc {
        "negative" => rows! { "m->m" unary(|a: i64| a.wrapping_neg()) },
        "positive" => rows! { "m->m" unary(|a: i64| a) },
        "absolute" => rows! { "m->m" unary(|a: i64| a.wrapping_abs()) },
        "sign" => rows! { "m->d" unary(|a: i64| match a {
            NAT => f64::NAN,
            _ => a.signum() as f64,
        }) },
        "isnat" | "isnan" => both!("M->?" "m->?" unary(|a: i64| a == NAT)),
        "isfinite" => both!("M->?" "m->?" unary(|a: i64| a != NAT)),
        "isinf" => both!("M->?" "m->?" unary(|_: i64| false)),
        "_ones_like" => both!("M->M" "m->m" unary(|_: i64| 1i64)),

        // If one number is larger than the other one, that one alone can be not-a-time.
        "equal" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a == b) & (a != NAT))),
        "not_equal" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a != b) | (a == NAT))),
        "less" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a < b) & (a != NAT))),
        "less_equal" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a <= b) & (a != NAT))),
        "greater" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a > b) & (b != NAT))),
        "greater_equal" => both!("MM->?" "mm->?" binary(|a: i64, b: i64| (a >= b) & (b != NAT))),

        "maximum" => both!("MM->M" "mm->m" reorderable(maximum)),
        // Not-a-time is the smallest number.
        "minimum" => both!("MM->M" "mm->m" reorderable(|a: i64, b: i64| a.min(b))),
        "fmax" => both!("MM->M" "mm->m" reorderable(|a: i64, b: i64| a.max(b))),
        "fmin" => both!("MM->M" "mm->m" reorderable(|a: i64, b: i64| {
            // This makes not-a-time the largest number.
            a.wrapping_sub(1).min(b.wrapping_sub(1)).wrapping_add(1)
        })),
        "clip" => both!("MMM->M" "mmm->m" select::<Clip>()),

        "add" => rows! {
            "Mm->M" select::<Checked<AddToDate>>(),
            "mM->M" select::<Checked<AddDate>>(),
            "mm->m" select::<Checked<Add>>(),
        },
        "subtract" => rows! {
            "Mm->M" select::<Checked<SubtractFromDate>>(),
            "MM->m" select::<Checked<SubtractDates>>(),
            "mm->m" select::<Checked<Subtract>>(),
        },
        "multiply" => rows! {
            "mq->m" select::<Checked<MultiplyByInt>>(),
            "qm->m" select::<Checked<MultiplyInt>>(),
            "md->m" binary(|a: i64, b: f64| in_floats(a, |a| a * b)),
            "dm->m" binary(|a: f64, b: i64| in_floats(b, |b| a * b)),
        },
        "divide" | "floor_divide" => {
            let types = [TypeNum::TimeDelta, TypeNum::LongLong, TypeNum::TimeDelta];
            let by_int = LoopDef::new(types.map(DTypeClass::Concrete), select::<DivideByInt>());
            b.row_def(by_int.flags(LoopFlags::EXACT_RUNS));
            rows! {
                "md->m" binary(|a: i64, b: f64| in_floats(a, |a| a / b)),
            }
            if ufunc == "divide" {
                rows! { "mm->d" binary(|a: i64, b: i64| to_float(a) / to_float(b)) }
            } else {
                rows! { "mm->q" select::<FloorDivide>() }
            }
        }
        "remainder" => rows! { "mm->m" binary(|a: i64, b: i64| floor_divmod(a, b, false).1) },
        "divmod" => rows! { "mm->qm" select::<DivMod>() },
        _ => {}
    }
}

#[inline(always)]
fn maximum(a: i64, b: i64) -> i64 {
    if (a == NAT) | (b == NAT) { NAT } else { a.max(b) }
}

/// The number as a float. NaN stands for not-a-time: calculations with it raise no errors.
#[inline(always)]
fn to_float(a: i64) -> f64 {
    if a == NAT { f64::NAN } else { a as f64 }
}

/// A timedelta calculated as a float. A result that is not finite becomes not-a-time, and so
/// does one out of range, which raises INVALID.
#[inline(always)]
fn in_floats(a: i64, f: impl Fn(f64) -> f64) -> i64 {
    if a == NAT {
        return NAT;
    }
    let v = f(a as f64);
    // Conversions one by one are faster than vectors that are taken apart for them. The black
    // box keeps the compiler from making those.
    if v.is_finite() { v.cast_to() } else { black_box(NAT) }
}

/// Quotient, rounded down, and remainder, which has the sign of the divisor. `quotient`: is
/// the quotient used? That makes not-a-time an invalid operand.
#[inline(always)]
fn floor_divmod(a: i64, b: i64, quotient: bool) -> (i64, i64) {
    if (a == NAT) | (b == NAT) {
        if quotient {
            fpe::raise(FpFlags::INVALID);
        }
        return (0, NAT);
    }
    if b == 0 {
        fpe::raise(FpFlags::DIVIDE);
        return (0, NAT);
    }
    let (q, r) = (a / b, a % b);
    if (a > 0) == (b > 0) || r == 0 { (q, r) } else { (q - 1, r + b) }
}

struct Clip;
impl Kernel for Clip {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        for i in 0..dims[0] as isize {
            // SAFETY: the operands are valid for `dims[0]` elements at their steps.
            unsafe {
                let read = |op: usize| i64::read(args[op].wrapping_offset(i * steps[op]));
                let v = maximum(read(0), read(1)).min(read(2));
                i64::write(args[3].wrapping_offset(i * steps[3]), v);
            }
        }
        Ok(())
    }
}

/// An operation on two numbers that can overflow.
trait Op: 'static {
    const OVERFLOW: &'static str;
    /// `None` on overflow.
    fn apply(a: i64, b: i64) -> Option<i64>;
}

macro_rules! ops {
    ($($name:ident($a:ident, $b:ident) => $nat:expr, $result:expr, $message:literal;)*) => {$(
        struct $name;
        impl Op for $name {
            const OVERFLOW: &'static str = concat!("Overflow in ", $message);
            #[inline(always)]
            fn apply($a: i64, $b: i64) -> Option<i64> {
                if $nat {
                    return Some(NAT);
                }
                // A result that looks like not-a-time is no result.
                $result.filter(|r| *r != NAT)
            }
        }
    )*};
}
ops! {
    AddToDate(a, b) => (a == NAT) | (b == NAT), a.checked_add(b),
        "datetime64 + timedelta64 addition";
    AddDate(a, b) => (a == NAT) | (b == NAT), a.checked_add(b),
        "timedelta64 + datetime64 addition";
    Add(a, b) => (a == NAT) | (b == NAT), a.checked_add(b),
        "timedelta64 + timedelta64 addition";
    SubtractFromDate(a, b) => (a == NAT) | (b == NAT), a.checked_sub(b),
        "datetime64 - timedelta64 subtraction";
    SubtractDates(a, b) => (a == NAT) | (b == NAT), a.checked_sub(b),
        "datetime64 - datetime64 subtraction";
    Subtract(a, b) => (a == NAT) | (b == NAT), a.checked_sub(b),
        "timedelta64 - timedelta64 subtraction";
    MultiplyByInt(a, b) => a == NAT, a.checked_mul(b), "timedelta64 * int64 multiplication";
    MultiplyInt(a, b) => b == NAT, a.checked_mul(b), "int64 * timedelta64 multiplication";
}

#[cold]
fn overflow(message: &'static str) -> Error {
    crate::err!(Overflow, "{message}")
}

/// Loop of an [`Op`]. It ends at the first overflow, with the results before it written.
struct Checked<O>(PhantomData<O>);
impl<O: Op> Kernel for Checked<O> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let n = dims[0] as isize;
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if is_reduction(args, steps) {
                let (mut acc, mut failed) = (i64::read(args[0]), false);
                for i in 0..n {
                    match O::apply(acc, i64::read(args[1].wrapping_offset(i * steps[1]))) {
                        Some(v) => acc = v,
                        None => {
                            failed = true;
                            break;
                        }
                    }
                }
                i64::write(args[2], acc);
                return if failed { Err(overflow(O::OVERFLOW)) } else { Ok(()) };
            }
            if n > 0 && steps[0] == steps[2] && args[2] == args[0].wrapping_offset(steps[0]) {
                // `accumulate`: every result is the next operand, which is faster to keep than
                // to read again.
                let mut acc = i64::read(args[0]);
                for i in 0..n {
                    let b = i64::read(args[1].wrapping_offset(i * steps[1]));
                    let Some(v) = O::apply(acc, b) else { return Err(overflow(O::OVERFLOW)) };
                    i64::write(args[2].wrapping_offset(i * steps[2]), v);
                    acc = v;
                }
                return Ok(());
            }
            for i in 0..n {
                let a = i64::read(args[0].wrapping_offset(i * steps[0]));
                let b = i64::read(args[1].wrapping_offset(i * steps[1]));
                let Some(v) = O::apply(a, b) else { return Err(overflow(O::OVERFLOW)) };
                i64::write(args[2].wrapping_offset(i * steps[2]), v);
            }
        }
        Ok(())
    }
}

/// Divides many numbers by the same one, which is neither 0 nor [`NAT`], rounding towards 0.
#[derive(Clone, Copy)]
struct Divisor {
    value: i64,
    /// `None` for 1 and -1.
    magnitude: Option<Upto<u64>>,
}

impl Divisor {
    #[inline(always)]
    fn new(value: i64) -> Divisor {
        let magnitude = value.unsigned_abs();
        Divisor { value, magnitude: (magnitude > 1).then(|| Upto::new(magnitude)) }
    }
    #[inline(always)]
    fn quotient(self, n: i64) -> i64 {
        let q = match self.magnitude {
            Some(by) => by.quotient::<false>(n.unsigned_abs()),
            None => n.unsigned_abs(),
        } as i64;
        let sign = (n ^ self.value) >> 63;
        (q ^ sign).wrapping_sub(sign)
    }
}

/// `o[i] = f(a[i])` for the elements of the first operand.
///
/// # Safety
/// As for [`LoopFn`](crate::ufunc::LoopFn).
#[inline(always)]
unsafe fn map(args: &[*mut u8], n: usize, steps: &[isize], f: impl Fn(i64) -> i64) {
    for i in 0..n as isize {
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            let a = i64::read(args[0].wrapping_offset(i * steps[0]));
            i64::write(args[2].wrapping_offset(i * steps[2]), f(a));
        }
    }
}

struct DivideByInt;
impl Kernel for DivideByInt {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let n = dims[0];
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if steps[1] != 0 {
                for i in 0..n as isize {
                    let a = i64::read(args[0].wrapping_offset(i * steps[0]));
                    let b = i64::read(args[1].wrapping_offset(i * steps[1]));
                    // NumPy reports a division by zero only if all divisors are the same.
                    let v = if (a == NAT) | (b == 0) { NAT } else { a / b };
                    i64::write(args[2].wrapping_offset(i * steps[2]), v);
                }
                return Ok(());
            }
            if n == 0 {
                return Ok(());
            }
            match i64::read(args[1]) {
                0 => {
                    fpe::raise(FpFlags::DIVIDE);
                    map(args, n, steps, |_| NAT);
                }
                // Not-a-time is a number here.
                NAT => map(args, n, steps, |a| if a == NAT { NAT } else { 0 }),
                b => {
                    let divisor = Divisor::new(b);
                    map(args, n, steps, |a| if a == NAT { NAT } else { divisor.quotient(a) });
                }
            }
        }
        Ok(())
    }
}

struct FloorDivide;
impl Kernel for FloorDivide {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let n = dims[0];
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if steps[1] != 0 {
                for i in 0..n as isize {
                    let a = i64::read(args[0].wrapping_offset(i * steps[0]));
                    let b = i64::read(args[1].wrapping_offset(i * steps[1]));
                    let v = floor_divmod(a, b, true).0;
                    i64::write(args[2].wrapping_offset(i * steps[2]), v);
                }
                return Ok(());
            }
            if n == 0 {
                return Ok(());
            }
            match i64::read(args[1]) {
                b @ (0 | NAT) => {
                    // The dividends do not matter.
                    fpe::raise(if b == 0 { FpFlags::DIVIDE } else { FpFlags::INVALID });
                    map(args, n, steps, |_| 0);
                }
                b => {
                    let divisor = Divisor::new(b);
                    map(args, n, steps, |a| {
                        if a == NAT {
                            fpe::raise(FpFlags::INVALID);
                            return 0;
                        }
                        let q = divisor.quotient(a);
                        let round = ((a > 0) != (b > 0)) & (q.wrapping_mul(b) != a);
                        q - round as i64
                    });
                }
            }
        }
        Ok(())
    }
}

struct DivMod;
impl Kernel for DivMod {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        for i in 0..dims[0] as isize {
            // SAFETY: the operands are valid for `dims[0]` elements at their steps.
            unsafe {
                let a = i64::read(args[0].wrapping_offset(i * steps[0]));
                let b = i64::read(args[1].wrapping_offset(i * steps[1]));
                let (q, r) = floor_divmod(a, b, true);
                i64::write(args[2].wrapping_offset(i * steps[2]), q);
                i64::write(args[3].wrapping_offset(i * steps[3]), r);
            }
        }
        Ok(())
    }
}
