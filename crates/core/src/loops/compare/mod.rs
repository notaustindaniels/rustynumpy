//! Comparisons, logical functions, minimum, maximum and clip on numbers
//! (`loops_comparison.dispatch.c.src`, `loops_logical.dispatch.cpp`,
//! `loops_minmax.dispatch.c.src`, `loops_autovec.dispatch.c.src`, `loops.c.src`).

mod clip;
mod order;
mod python_int;

use std::marker::PhantomData;
use std::mem::size_of;

use rustynumpy_math::fpe::{self, FpFlags};

use super::kernel::{
    Binary, Kernel, Logical, binary, conjure, float_extremum, interleaved, is_reduction,
    logical_and, logical_or, reorderable, run_binary, select, unary,
};
use crate::cast::CastTo;
use crate::element::{Element, c64, c128, f16};
use crate::error::Result;
use crate::ufunc::{LoopCtx, LoopFn, UFuncBuilder};
use order::{
    EQ, GE, GT, LE, LT, NE, Ordered, fmax, fmin, maximum, minimum, signed_unsigned, wins_fmax,
    wins_fmin, wins_maximum, wins_minimum,
};

/// `K`, whose floating point errors mean nothing. NumPy's loops end by clearing the flags,
/// which forgets the errors of the buffered casts before them, too.
struct Quiet<K>(PhantomData<K>);
impl<K: Kernel> Kernel for Quiet<K> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let done = unsafe { K::run(c, args, dims, steps) };
        fpe::clear();
        done
    }
}

/// Ordered comparisons that report "invalid" for NaN, as C does. Vector instructions may
/// raise it for the wrong elements, so the kernel decides on its own.
struct Signaling<T, F, const OP: u8>(PhantomData<(T, F)>);
impl<T, F, const OP: u8> Kernel for Signaling<T, F, OP>
where
    T: Ordered,
    F: Fn(T, T) -> bool + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        /// Elements that are checked and compared at once: their operands stay in the cache.
        const CHUNK: usize = 256;
        let before = fpe::get();
        let mut invalid = false;
        let mut i = 0;
        while i < dims[0] {
            let n = CHUNK.min(dims[0] - i);
            let at = |k: usize| args[k].wrapping_offset(i as isize * steps[k]);
            let args = [at(0), at(1), at(2)];
            // SAFETY: the operands are valid for `dims[0]` elements at their steps.
            unsafe {
                invalid |= any_invalid::<T>(args[0], steps[0], args[1], steps[1], n);
                Binary::<T, T, bool, F>::run(c, &args, &[n], steps)?;
            }
            i += n;
        }
        fpe::clear();
        fpe::raise(if invalid { before | FpFlags::INVALID } else { before });
        Ok(())
    }
}

/// # Safety
/// Both operands must be readable for `n` elements at their steps.
#[inline(always)]
unsafe fn any_invalid<T: Ordered>(
    a: *const u8,
    sa: isize,
    b: *const u8,
    sb: isize,
    n: usize,
) -> bool {
    let z = size_of::<T>();
    // A wider type than `bool` is faster to combine.
    let mut invalid = 0u32;
    unsafe {
        if sa == z as isize && sb == z as isize {
            for i in (0..n).map(|i| i * z) {
                invalid |= T::is_invalid(T::read(a.add(i)), T::read(b.add(i))) as u32;
            }
        } else if sa == z as isize && sb == 0 && n > 0 {
            let y = T::read(b);
            for i in (0..n).map(|i| i * z) {
                invalid |= T::is_invalid(T::read(a.add(i)), y) as u32;
            }
        } else if sa == 0 && sb == z as isize && n > 0 {
            let x = T::read(a);
            for i in (0..n).map(|i| i * z) {
                invalid |= T::is_invalid(x, T::read(b.add(i))) as u32;
            }
        } else {
            for i in 0..n as isize {
                let x = T::read(a.wrapping_offset(i * sa));
                invalid |= T::is_invalid(x, T::read(b.wrapping_offset(i * sb))) as u32;
            }
        }
    }
    invalid != 0
}

/// `x OP y` for two elements of a type.
fn compare<T: Ordered, const OP: u8>() -> LoopFn {
    fn quiet<T: Element, F: Fn(T, T) -> bool + Copy + 'static>(_: F) -> LoopFn {
        select::<Quiet<Binary<T, T, bool, F>>>()
    }
    fn signaling<T: Ordered, const OP: u8, F: Fn(T, T) -> bool + Copy + 'static>(_: F) -> LoopFn {
        select::<Signaling<T, F, OP>>()
    }
    let holds = |x: T, y: T| T::holds::<OP>(x, y);
    if T::SIGNALS && !matches!(OP, EQ | NE) {
        return signaling::<T, OP, _>(holds);
    }
    if T::CLEARS_FLAGS { quiet(holds) } else { binary(holds) }
}

/// The rows of a comparison.
fn comparison<const OP: u8>(b: &mut UFuncBuilder) {
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$({
            let func = compare::<$t, OP>();
            $(b.row($row, func);)*
        })*};
    }
    rows! {
        bool "??->?"; i8 "bb->?"; u8 "BB->?"; i16 "hh->?"; u16 "HH->?"; i32 "ii->?"; u32 "II->?";
        i64 "ll->?" "qq->?"; u64 "LL->?" "QQ->?";
        f16 "ee->?"; f32 "ff->?"; f64 "dd->?" "gg->?"; c64 "FF->?"; c128 "DD->?" "GG->?";
    }
    b.row("qQ->?", binary(|x: i64, y: u64| signed_unsigned::<OP>(x, y)));
    // `y OP x` is `x OP' y` with the mirrored operation.
    b.row(
        "Qq->?",
        match OP {
            EQ => binary(|x: u64, y: i64| signed_unsigned::<EQ>(y, x)),
            NE => binary(|x: u64, y: i64| signed_unsigned::<NE>(y, x)),
            LT => binary(|x: u64, y: i64| signed_unsigned::<GT>(y, x)),
            LE => binary(|x: u64, y: i64| signed_unsigned::<GE>(y, x)),
            GT => binary(|x: u64, y: i64| signed_unsigned::<LT>(y, x)),
            _ => binary(|x: u64, y: i64| signed_unsigned::<LE>(y, x)),
        },
    );
    python_int::register::<OP>(b);
}

/// The first operand if `F` holds, else the second one. A reduction combines the elements
/// one by one.
struct Pick<T, F>(PhantomData<(T, F)>);
impl<T: Element, F: Fn(T, T) -> bool + Copy + 'static> Kernel for Pick<T, F> {
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let f = conjure::<F>();
        // SAFETY: the operands are valid for `dims[0]` elements at their steps.
        unsafe {
            if is_reduction(args, steps) {
                let acc = T::read(args[0]);
                let acc = match size_of::<T>() {
                    2 => reduce::<T, 32>(acc, args[1], steps[1], dims[0], f),
                    8 => reduce::<T, 16>(acc, args[1], steps[1], dims[0], f),
                    _ => reduce::<T, 8>(acc, args[1], steps[1], dims[0], f),
                };
                T::write(args[2], acc);
            } else {
                let better = |x: T, y: T| if conjure::<F>()(x, y) { x } else { y };
                run_binary(better, c, args, dims, steps)?;
            }
        }
        Ok(())
    }
}

/// The element that wins against all before it and is not beaten later. Most blocks do not
/// contain a better one, which takes no scalar steps to find out.
///
/// # Safety
/// `p + i * s` must be readable for `i < n`.
#[inline(always)]
unsafe fn reduce<T: Element, const L: usize>(
    mut acc: T,
    p: *const u8,
    s: isize,
    n: usize,
    wins: impl Fn(T, T) -> bool,
) -> T {
    let at = |i: usize| unsafe { T::read(p.wrapping_offset(i as isize * s)) };
    let mut i = 0;
    while i < n {
        let end = if n - i >= L { i + L } else { n };
        if end - i == L {
            let mut beaten = 0u32;
            if s == size_of::<T>() as isize {
                for k in 0..L {
                    // SAFETY: as above.
                    beaten |=
                        !wins(acc, unsafe { T::read(p.add((i + k) * size_of::<T>())) }) as u32;
                }
            } else {
                for k in 0..L {
                    beaten |= !wins(acc, at(i + k)) as u32;
                }
            }
            if beaten == 0 {
                i = end;
                continue;
            }
        }
        for k in i..end {
            let x = at(k);
            acc = if wins(acc, x) { acc } else { x };
        }
        i = end;
    }
    acc
}

fn pick<T: Element, F: Fn(T, T) -> bool + Copy + 'static>(_: F) -> LoopFn {
    select::<Pick<T, F>>()
}
fn quiet_pick<T: Element, F: Fn(T, T) -> bool + Copy + 'static>(_: F) -> LoopFn {
    select::<Quiet<Pick<T, F>>>()
}

/// The same for `longdouble`, which differs from `double` in the zero that wins. `S` folds
/// the runs of a reduction; `F` does all the rest.
struct LongPick<S, F>(PhantomData<(S, F)>);
impl<S, F> Kernel for LongPick<S, F>
where
    S: Fn(f64, f64) -> f64 + Copy + 'static,
    F: Fn(f64, f64) -> f64 + Copy + 'static,
{
    #[inline(always)]
    unsafe fn run(c: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        if !is_reduction(args, steps) {
            return unsafe { Binary::<f64, f64, f64, F>::run(c, args, dims, steps) };
        }
        let (step, f) = (conjure::<S>(), conjure::<F>());
        unsafe {
            let acc = interleaved(f64::read(args[0]), args[1], steps[1], dims[0], step, f);
            f64::write(args[2], acc);
        }
        Ok(())
    }
}
fn long_pick<S, F>(_: S, _: F) -> LoopFn
where
    S: Fn(f64, f64) -> f64 + Copy + 'static,
    F: Fn(f64, f64) -> f64 + Copy + 'static,
{
    select::<Quiet<LongPick<S, F>>>()
}

/// The rows of `maximum` or `minimum` for integers, which `fmax` and `fmin` share.
fn integer_extremum<const MAX: bool>(b: &mut UFuncBuilder) {
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$({
            let func = if MAX {
                reorderable(|x: $t, y: $t| x.max(y))
            } else {
                reorderable(|x: $t, y: $t| x.min(y))
            };
            $(b.row($row, func);)*
        })*};
    }
    b.row("??->?", if MAX { logical_or::<bool>() } else { logical_and::<bool>() });
    rows! {
        i8 "bb->b"; u8 "BB->B"; i16 "hh->h"; u16 "HH->H"; i32 "ii->i"; u32 "II->I";
        i64 "ll->l" "qq->q"; u64 "LL->L" "QQ->Q";
    }
}

/// `logical_and` or (`OR`) `logical_or`.
fn and_or<const OR: bool>(b: &mut UFuncBuilder) {
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$({
            let func = select::<Logical<$t, OR>>();
            $(b.row($row, func);)*
        })*};
    }
    rows! {
        bool "??->?"; i8 "bb->?"; u8 "BB->?"; i16 "hh->?"; u16 "HH->?"; i32 "ii->?"; u32 "II->?";
        i64 "ll->?" "qq->?"; u64 "LL->?" "QQ->?"; f16 "ee->?"; c64 "FF->?"; c128 "DD->?" "GG->?";
    }
    b.row("ff->?", select::<Quiet<Logical<f32, OR>>>());
    for row in ["dd->?", "gg->?"] {
        b.row(row, select::<Quiet<Logical<f64, OR>>>());
    }
}

fn xor(b: &mut UFuncBuilder) {
    fn func<T: Element + CastTo<bool>>() -> LoopFn {
        binary(|x: T, y: T| x.cast_to() != y.cast_to())
    }
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$( $(b.row($row, func::<$t>());)* )*};
    }
    rows! {
        bool "??->?"; i8 "bb->?"; u8 "BB->?"; i16 "hh->?"; u16 "HH->?"; i32 "ii->?"; u32 "II->?";
        i64 "ll->?" "qq->?"; u64 "LL->?" "QQ->?"; f16 "ee->?"; f32 "ff->?"; f64 "dd->?" "gg->?";
        c64 "FF->?"; c128 "DD->?" "GG->?";
    }
}

fn not(b: &mut UFuncBuilder) {
    fn func<T: Element + CastTo<bool>>() -> LoopFn {
        unary(|x: T| !x.cast_to())
    }
    macro_rules! rows {
        ($($t:ident $($row:literal)*;)*) => {$( $(b.row($row, func::<$t>());)* )*};
    }
    rows! {
        bool "?->?"; i8 "b->?"; u8 "B->?"; i16 "h->?"; u16 "H->?"; i32 "i->?"; u32 "I->?";
        i64 "l->?" "q->?"; u64 "L->?" "Q->?"; f16 "e->?"; f32 "f->?"; f64 "d->?" "g->?";
        c64 "F->?"; c128 "D->?" "G->?";
    }
}

/// See [`loops`](crate::loops).
pub(crate) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    match ufunc {
        "equal" => comparison::<EQ>(b),
        "not_equal" => comparison::<NE>(b),
        "less" => comparison::<LT>(b),
        "less_equal" => comparison::<LE>(b),
        "greater" => comparison::<GT>(b),
        "greater_equal" => comparison::<GE>(b),
        "logical_and" => and_or::<false>(b),
        "logical_or" => and_or::<true>(b),
        "logical_xor" => xor(b),
        "logical_not" => not(b),
        "maximum" => {
            integer_extremum::<true>(b);
            b.row("ee->e", pick(wins_maximum::<f16>));
            b.row("ff->f", float_extremum::<f32, true, true>());
            b.row("dd->d", float_extremum::<f64, true, true>());
            b.row("gg->g", long_pick(maximum::<f64>, maximum::<f64>));
            b.row("FF->F", quiet_pick(wins_maximum::<c64>));
            b.row("DD->D", quiet_pick(wins_maximum::<c128>));
            b.row("GG->G", quiet_pick(wins_maximum::<c128>));
        }
        "minimum" => {
            integer_extremum::<false>(b);
            b.row("ee->e", pick(wins_minimum::<f16>));
            b.row("ff->f", float_extremum::<f32, false, true>());
            b.row("dd->d", float_extremum::<f64, false, true>());
            b.row("gg->g", long_pick(minimum::<f64>, minimum::<f64>));
            b.row("FF->F", quiet_pick(wins_minimum::<c64>));
            b.row("DD->D", quiet_pick(wins_minimum::<c128>));
            b.row("GG->G", quiet_pick(wins_minimum::<c128>));
        }
        "fmax" => {
            integer_extremum::<true>(b);
            b.row("ee->e", pick(wins_fmax::<f16>));
            b.row("ff->f", float_extremum::<f32, true, false>());
            b.row("dd->d", float_extremum::<f64, true, false>());
            b.row("gg->g", long_pick(fmax::<f64>, |x, y| fmax(y, x)));
            b.row("FF->F", quiet_pick(wins_fmax::<c64>));
            b.row("DD->D", quiet_pick(wins_fmax::<c128>));
            b.row("GG->G", quiet_pick(wins_fmax::<c128>));
        }
        "fmin" => {
            integer_extremum::<false>(b);
            b.row("ee->e", pick(wins_fmin::<f16>));
            b.row("ff->f", float_extremum::<f32, false, false>());
            b.row("dd->d", float_extremum::<f64, false, false>());
            b.row("gg->g", long_pick(|x, y| fmin(y, x), fmin::<f64>));
            b.row("FF->F", quiet_pick(wins_fmin::<c64>));
            b.row("DD->D", quiet_pick(wins_fmin::<c128>));
            b.row("GG->G", quiet_pick(wins_fmin::<c128>));
        }
        "clip" => clip::register(b),
        _ => {}
    }
}
