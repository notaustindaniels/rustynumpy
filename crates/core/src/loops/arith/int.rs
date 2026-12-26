//! Division, remainder and reciprocal of integers (`loops_arithmetic.dispatch.c.src`,
//! `loops_modulo.dispatch.c.src`, `loops_autovec.dispatch.c.src`).
//!
//! Quotients are rounded down, and a remainder has the sign of the divisor, as in Python.
//! Division by 0 gives 0 and DIVIDE. `MIN // -1` gives `MIN` and OVERFLOW.
//!
//! NumPy divides one number at a time, except by a constant. Here quotients of up to 32 bits
//! are calculated in floating point, which is exact and can be vectorised.

use std::marker::PhantomData;
use std::mem::size_of;
use std::ops::BitOr;

use rustynumpy_math::fpe::{self, FpFlags};

use super::invariant::{Full, Upto, Word};
use crate::element::Element;
use crate::error::Result;
use crate::loops::kernel::{CpuLevel, Kernel, cpu_level, select};
use crate::ufunc::{LoopCtx, LoopFn};

/// Integers that can be divided.
pub(super) trait Int: Element + Ord + Default + BitOr<Output = Self> {
    /// The unsigned type of the same size.
    type Unsigned: Word;
    const SIGNED: bool;
    const ZERO: Self;
    const ONE: Self;
    const MIN: Self;
    /// What C makes of `1.0 / 0`.
    const INVERSE_OF_ZERO: Self;
    /// [`Int::quotient`] is faster than the CPU's instruction.
    const VECTORISED: bool;
    fn plus(self, other: Self) -> Self;
    fn minus(self, other: Self) -> Self;
    fn times(self, other: Self) -> Self;
    /// Absolute value; `MIN` for `MIN`.
    fn magnitude(self) -> Self;
    fn signum(self) -> Self;
    /// `ONE` if true
    fn from_bool(x: bool) -> Self;
    /// `-1`, or `ONE` if unsigned
    fn minus_one() -> Self;
    fn to_unsigned(self) -> Self::Unsigned;
    fn from_unsigned(x: Self::Unsigned) -> Self;
    /// -1 for negative numbers, else 0
    fn sign_mask(self) -> Self;
    fn xor(self, other: Self) -> Self;
    /// Quotient, rounded towards zero, and remainder.
    ///
    /// `d` must not be 0, nor -1 if `self` is `MIN`: that is a panic.
    fn divide(self, d: Self) -> (Self, Self);
    /// Quotient, rounded towards zero, by floating point arithmetic.
    ///
    /// # Safety
    /// As for [`Int::divide`], and `VECTORISED`.
    unsafe fn quotient(self, d: Self) -> Self;
}

macro_rules! int {
    ($($t:ident $unsigned:ident $signed:literal $inverse_of_zero:expr, $float:ident $via:ident $vectorised:literal;)*) => {$(
        impl Int for $t {
            type Unsigned = $unsigned;
            const SIGNED: bool = $signed;
            const ZERO: $t = 0;
            const ONE: $t = 1;
            const MIN: $t = $t::MIN;
            const INVERSE_OF_ZERO: $t = $inverse_of_zero;
            const VECTORISED: bool = $vectorised;
            #[inline(always)]
            fn plus(self, other: $t) -> $t {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn minus(self, other: $t) -> $t {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn times(self, other: $t) -> $t {
                self.wrapping_mul(other)
            }
            #[inline(always)]
            #[allow(unused_comparisons)]
            fn magnitude(self) -> $t {
                if self < 0 { self.wrapping_neg() } else { self }
            }
            #[inline(always)]
            #[allow(unused_comparisons)]
            fn signum(self) -> $t {
                ((self > 0) as $t).wrapping_sub((self < 0) as $t)
            }
            #[inline(always)]
            fn from_bool(x: bool) -> $t {
                x as $t
            }
            #[inline(always)]
            fn minus_one() -> $t {
                if $signed { (0 as $t).wrapping_sub(1) } else { 1 }
            }
            #[inline(always)]
            fn to_unsigned(self) -> $unsigned {
                self as $unsigned
            }
            #[inline(always)]
            fn from_unsigned(x: $unsigned) -> $t {
                x as $t
            }
            #[inline(always)]
            #[allow(unused_comparisons)]
            fn sign_mask(self) -> $t {
                (0 as $t).wrapping_sub((self < 0) as $t)
            }
            #[inline(always)]
            fn xor(self, other: $t) -> $t {
                self ^ other
            }
            #[inline(always)]
            fn divide(self, d: $t) -> ($t, $t) {
                (self / d, self % d)
            }
            #[inline(always)]
            unsafe fn quotient(self, d: $t) -> $t {
                // SAFETY: the quotient of the numbers is in range. The mantissa has more
                // bits than the numbers, so rounding cannot reach the next integer.
                unsafe { (self as $float / d as $float).to_int_unchecked::<$via>() as $t }
            }
        }
    )*};
}
int! {
    i8 u8 true 0, f32 i32 true;
    u8 u8 false 0, f32 i32 true;
    i16 u16 true 0, f32 i32 true;
    u16 u16 false 0, f32 i32 true;
    i32 u32 true i32::MIN, f64 i32 true;
    u32 u32 false 0, f64 u32 true;
    i64 u64 true i64::MIN, f64 i64 false;
    u64 u64 false 0, f64 u64 false;
}

/// What happened in a loop, as numbers that are not 0 if it did: those can be collected in
/// vectors.
#[derive(Clone, Copy, Default)]
struct Errors<T> {
    zero: T,
    overflow: T,
}
impl<T: Int> Errors<T> {
    #[inline(always)]
    fn is_empty(self) -> bool {
        self.zero | self.overflow == T::ZERO
    }
    #[inline(always)]
    fn raise(self) {
        if !self.is_empty() {
            let zero = if self.zero != T::ZERO { FpFlags::DIVIDE } else { FpFlags::EMPTY };
            let overflow =
                if self.overflow != T::ZERO { FpFlags::OVERFLOW } else { FpFlags::EMPTY };
            fpe::raise(zero | overflow);
        }
    }
}

/// Quotient and remainder of truncating division to those of division that rounds down.
#[inline(always)]
fn round_down<T: Int>((q, r): (T, T), d: T) -> (T, T) {
    let adjust = T::SIGNED && r != T::ZERO && r.xor(d) < T::ZERO;
    if adjust { (q.minus(T::ONE), r.plus(d)) } else { (q, r) }
}

/// `divmod(n, d)`
#[inline(always)]
fn divide_one<T: Int>(n: T, d: T, errors: &mut Errors<T>) -> (T, T) {
    if d == T::ZERO {
        errors.zero = T::ONE;
        (T::ZERO, T::ZERO)
    } else if T::SIGNED && d == T::minus_one() && n == T::MIN {
        errors.overflow = T::ONE;
        (n, T::ZERO)
    } else {
        round_down(n.divide(d), d)
    }
}

/// [`divide_one`] without branches.
#[inline(always)]
fn divide_lane<T: Int>(n: T, d: T, errors: &mut Errors<T>) -> (T, T) {
    let zero = d == T::ZERO;
    let overflow = T::SIGNED && d == T::minus_one() && n == T::MIN;
    errors.zero = errors.zero | T::from_bool(zero);
    errors.overflow = errors.overflow | T::from_bool(overflow);
    // The quotient that comes out is right for an overflow.
    let divisor = if zero | overflow { T::ONE } else { d };
    // SAFETY: `divisor` is neither 0, nor -1 for `MIN`.
    let q = unsafe { n.quotient(divisor) };
    let (q, r) = round_down((q, n.minus(q.times(divisor))), divisor);
    (if zero { T::ZERO } else { q }, r)
}

const FLOOR_DIVIDE: u8 = 0;
const REMAINDER: u8 = 1;
const DIVMOD: u8 = 2;

/// From this length on it pays to prepare the division by a constant.
const MIN_LENGTH: usize = 12;

/// `HALVES`: see `Word::high_product_of_halves`.
struct Divide<T, const OP: u8, const HALVES: bool>(PhantomData<T>);
impl<T: Int, const OP: u8, const HALVES: bool> Kernel for Divide<T, OP, HALVES> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, b, o, n) = (args[0], args[1], args[2], dims[0]);
        let (sa, sb, so) = (steps[0], steps[1], steps[2]);
        let (p, sp) = if OP == DIVMOD { (args[3], steps[3]) } else { (o, so) };
        let size = size_of::<T>() as isize;
        let out = Output::<T, OP> { o, p, element: PhantomData };
        let mut errors = Errors::default();
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if OP != DIVMOD && a == o && sa == 0 && so == 0 {
                let mut acc = T::read(a);
                for i in 0..n as isize {
                    let d = T::read(b.wrapping_offset(i * sb));
                    let (q, r) = divide_one(acc, d, &mut errors);
                    acc = if OP == REMAINDER { r } else { q };
                }
                T::write(o, acc);
            } else if so == size && sp == size && n >= MIN_LENGTH && sa == size && sb == 0 {
                by_constant::<T, OP, HALVES>(a, T::read(b), out, n, &mut errors);
            } else if so == size
                && sp == size
                && n >= MIN_LENGTH
                && T::VECTORISED
                && sb == size
                && (sa == 0 || sa == size)
            {
                let before = fpe::get();
                if sa == 0 {
                    let x = T::read(a);
                    for i in 0..n {
                        let d = T::read(b.add(i * size_of::<T>()));
                        out.write(i, divide_lane(x, d, &mut errors));
                    }
                } else {
                    for i in 0..n {
                        let x = T::read(a.add(i * size_of::<T>()));
                        let d = T::read(b.add(i * size_of::<T>()));
                        out.write(i, divide_lane(x, d, &mut errors));
                    }
                }
                if fpe::get() != before {
                    // The compiler may divide by a 0 as well and ignore the result, and its
                    // conversions to `u32` are invalid operations for large numbers.
                    fpe::clear();
                    fpe::raise(before);
                }
            } else {
                for i in 0..n as isize {
                    let x = T::read(a.wrapping_offset(i * sa));
                    let d = T::read(b.wrapping_offset(i * sb));
                    let (q, r) = divide_one(x, d, &mut errors);
                    T::write(o.wrapping_offset(i * so), if OP == REMAINDER { r } else { q });
                    if OP == DIVMOD {
                        T::write(p.wrapping_offset(i * sp), r);
                    }
                }
            }
        }
        if OP == REMAINDER {
            // `MIN % -1` is 0 without a complaint.
            errors.overflow = T::ZERO;
        }
        errors.raise();
        Ok(())
    }
}

/// Contiguous outputs. `p` counts for `divmod` only.
#[derive(Clone, Copy)]
struct Output<T, const OP: u8> {
    o: *mut u8,
    p: *mut u8,
    element: PhantomData<T>,
}
impl<T: Int, const OP: u8> Output<T, OP> {
    /// # Safety
    /// The outputs must have more than `i` elements.
    #[inline(always)]
    unsafe fn write(self, i: usize, (q, r): (T, T)) {
        let at = i * size_of::<T>();
        unsafe {
            T::write(self.o.add(at), if OP == REMAINDER { r } else { q });
            if OP == DIVMOD {
                T::write(self.p.add(at), r);
            }
        }
    }
}

/// Divide `n` contiguous numbers by `d`.
///
/// # Safety
/// `a` must be readable and `out` writable for `n` elements.
#[inline(always)]
unsafe fn by_constant<T: Int, const OP: u8, const HALVES: bool>(
    a: *const u8,
    d: T,
    out: Output<T, OP>,
    n: usize,
    errors: &mut Errors<T>,
) {
    unsafe {
        if d == T::ZERO {
            errors.zero = T::ONE;
            each(a, out, n, |_| (T::ZERO, T::ZERO));
        } else if !T::SIGNED {
            let inverse = Full::new(d.to_unsigned());
            each(a, out, n, |x| {
                let q = T::from_unsigned(inverse.quotient::<HALVES>(x.to_unsigned()));
                (q, x.minus(q.times(d)))
            });
        } else if d == T::ONE {
            each(a, out, n, |x| (x, T::ZERO));
        } else if d == T::minus_one() {
            let mut overflow = T::ZERO;
            for i in 0..n {
                let x = T::read(a.add(i * size_of::<T>()));
                overflow = overflow | T::from_bool(x == T::MIN);
                out.write(i, (T::ZERO.minus(x), T::ZERO));
            }
            errors.overflow = overflow;
        } else if d > T::ZERO {
            // For negative numbers, `floor(x / d) = !(!x / d)`.
            let inverse = Upto::new(d.to_unsigned());
            each(a, out, n, |x| {
                let sign = x.sign_mask();
                let q = inverse.quotient::<HALVES>(x.xor(sign).to_unsigned());
                let q = T::from_unsigned(q).xor(sign);
                (q, x.minus(q.times(d)))
            });
        } else {
            // The same for `-x / -d`. `-MIN` does not exist, but its bits are those of an
            // unsigned number that `Upto` still divides.
            let inverse = Upto::new(T::ZERO.minus(d).to_unsigned());
            each(a, out, n, |x| {
                let sign = T::ZERO.minus(T::from_bool(x > T::ZERO));
                let q = inverse.quotient::<HALVES>(T::ZERO.minus(x).xor(sign).to_unsigned());
                let q = T::from_unsigned(q).xor(sign);
                (q, x.minus(q.times(d)))
            });
        }
    }
}

/// `out[i] = f(a[i])`
///
/// # Safety
/// `a` must be readable and `out` writable for `n` elements.
#[inline(always)]
unsafe fn each<T: Int, const OP: u8>(
    a: *const u8,
    out: Output<T, OP>,
    n: usize,
    f: impl Fn(T) -> (T, T),
) {
    for i in 0..n {
        unsafe { out.write(i, f(T::read(a.add(i * size_of::<T>())))) };
    }
}

/// The integer part of `1.0 / x`, which is 0 for all but three numbers. For 0 it raises DIVIDE,
/// and INVALID for the conversion of the infinite quotient.
struct Reciprocal<T>(PhantomData<T>);
impl<T: Int> Kernel for Reciprocal<T> {
    #[inline(always)]
    unsafe fn run(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        let (a, o, sa, so, n) = (args[0], args[1], steps[0], steps[1], dims[0]);
        let size = size_of::<T>() as isize;
        let mut any_zero = T::ZERO;
        let mut invert = |x: T| {
            any_zero = any_zero | T::from_bool(x == T::ZERO);
            let one = x == T::ONE || T::SIGNED && x == T::minus_one();
            let inverse = if one { x } else { T::ZERO };
            if x == T::ZERO { T::INVERSE_OF_ZERO } else { inverse }
        };
        // SAFETY: the operands are valid for `n` elements at their steps.
        unsafe {
            if sa == size && so == size {
                for i in 0..n {
                    let at = i * size_of::<T>();
                    T::write(o.add(at), invert(T::read(a.add(at))));
                }
            } else {
                for i in 0..n as isize {
                    let x = T::read(a.wrapping_offset(i * sa));
                    T::write(o.wrapping_offset(i * so), invert(x));
                }
            }
        }
        if any_zero != T::ZERO {
            fpe::raise(FpFlags::DIVIDE | FpFlags::INVALID);
        }
        Ok(())
    }
}

fn division<T: Int, const OP: u8>() -> LoopFn {
    // Vectors of 64-bit numbers pay from 256 bits on.
    if T::Unsigned::BITS == 64 && cpu_level() >= CpuLevel::V3 {
        select::<Divide<T, OP, true>>()
    } else {
        select::<Divide<T, OP, false>>()
    }
}
pub(super) fn floor_divide<T: Int>() -> LoopFn {
    division::<T, FLOOR_DIVIDE>()
}
pub(super) fn remainder<T: Int>() -> LoopFn {
    division::<T, REMAINDER>()
}
pub(super) fn divmod<T: Int>() -> LoopFn {
    division::<T, DIVMOD>()
}
pub(super) fn reciprocal<T: Int>() -> LoopFn {
    select::<Reciprocal<T>>()
}
