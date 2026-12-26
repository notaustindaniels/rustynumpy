//! Arithmetic on single numbers, with the errors it causes (`@name@_ctype_@oper@` in
//! `_core/src/umath/scalarmath.c.src`).
//!
//! Integers wrap around and say so themselves; for floats the processor keeps track.

use std::ffi::c_int;

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::element::{Element, c64, c128, f16};
use rustynumpy_math::fpe::{self, FpFlags};
use rustynumpy_math::{cmath, half, real};

use crate::runtime::Object;

/// A number of any type.
#[derive(Clone, Copy)]
pub(super) enum Loose {
    Signed(i64),
    Unsigned(u64),
    Real(f64),
    Complex(f64, f64),
}

impl Loose {
    #[inline(always)]
    pub(super) fn into_value<T: Arithmetic>(self) -> T {
        T::from_loose(self)
    }
}

/// The value of a number or a `bool` without its type.
pub(super) trait Loosen {
    fn loosen(self) -> Loose;
}

impl Loosen for bool {
    fn loosen(self) -> Loose {
        Loose::Signed(self.into())
    }
}

/// What all numbers can do.
pub(super) trait Arithmetic: Element + Loosen {
    /// The type of `abs(x)`.
    type Absolute;
    /// The nearest number of this type. Only for conversions without loss.
    fn from_loose(number: Loose) -> Self;
    fn add(self, other: Self) -> (Self, FpFlags);
    fn subtract(self, other: Self) -> (Self, FpFlags);
    fn multiply(self, other: Self) -> (Self, FpFlags);
    /// `None` for an integer to a negative power.
    fn power(self, exponent: Self) -> Option<(Self, FpFlags)>;
    fn negative(self) -> (Self, FpFlags);
    fn absolute(self) -> (Self::Absolute, FpFlags);
    fn is_nonzero(self) -> bool;
    /// `op` is one of `Py_EQ` and so on.
    fn compare(self, other: Self, op: c_int) -> bool;

    /// An `int` or a `float` as an operand, if it fits and there is nothing to report.
    fn quick_int(_number: i64) -> Option<Self> {
        None
    }
    fn quick_float(_number: f64) -> Option<Self> {
        None
    }
    /// The result, if it is clear without a look at the processor's flags that there was no error.
    fn quick_add(self, _other: Self) -> Option<Self> {
        None
    }
    fn quick_subtract(self, _other: Self) -> Option<Self> {
        None
    }
    fn quick_multiply(self, _other: Self) -> Option<Self> {
        None
    }
    fn quick_divide(self, _other: Self) -> Option<Self> {
        None
    }
    fn quick_negative(self) -> Option<Self> {
        None
    }
}

/// Division with a remainder, which has the sign of the divisor.
pub(super) trait Division: Arithmetic {
    fn floor_divide(self, other: Self) -> (Self, FpFlags);
    fn remainder(self, other: Self) -> (Self, FpFlags);
    fn divmod(self, other: Self) -> ((Self, Self), FpFlags);
}

/// Division without a remainder.
pub(super) trait Fraction: Arithmetic {
    fn divide(self, other: Self) -> (Self, FpFlags);
}

pub(super) trait Integer: Division {
    fn lshift(self, count: Self) -> (Self, FpFlags);
    fn rshift(self, count: Self) -> (Self, FpFlags);
    fn and(self, other: Self) -> (Self, FpFlags);
    fn or(self, other: Self) -> (Self, FpFlags);
    fn xor(self, other: Self) -> (Self, FpFlags);
    fn invert(self) -> (Self, FpFlags);
    fn to_double(self) -> f64;
}

/// `a <op> b` in the order of the type.
#[inline(always)]
fn ordered<T: PartialOrd>(a: T, b: T, op: c_int) -> bool {
    match op {
        ffi::Py_EQ => a == b,
        ffi::Py_NE => a != b,
        ffi::Py_LT => a < b,
        ffi::Py_LE => a <= b,
        ffi::Py_GT => a > b,
        _ => a >= b,
    }
}

#[inline(always)]
fn overflow<T>((result, overflows): (T, bool)) -> (T, FpFlags) {
    (result, if overflows { FpFlags::OVERFLOW } else { FpFlags::EMPTY })
}

/// The result of an operation that reported no error.
#[inline(always)]
pub(super) fn without_error<T>((result, flags): (T, FpFlags)) -> Option<T> {
    flags.is_empty().then_some(result)
}

/// A result that cannot fail.
#[inline(always)]
fn fine<T>(result: T) -> (T, FpFlags) {
    (result, FpFlags::EMPTY)
}

macro_rules! integers {
    ($($t:ident $loose:ident($wide:ident);)*) => {$(
        impl Loosen for $t {
            #[inline(always)]
            fn loosen(self) -> Loose {
                Loose::$loose(self as $wide)
            }
        }

        impl Arithmetic for $t {
            type Absolute = $t;
            #[inline(always)]
            fn from_loose(number: Loose) -> $t {
                match number {
                    Loose::Signed(number) => number as $t,
                    Loose::Unsigned(number) => number as $t,
                    Loose::Real(number) | Loose::Complex(number, _) => number as $t,
                }
            }
            #[inline(always)]
            fn add(self, other: $t) -> ($t, FpFlags) {
                overflow(self.overflowing_add(other))
            }
            #[inline(always)]
            fn subtract(self, other: $t) -> ($t, FpFlags) {
                overflow(self.overflowing_sub(other))
            }
            #[inline(always)]
            fn multiply(self, other: $t) -> ($t, FpFlags) {
                overflow(self.overflowing_mul(other))
            }
            fn power(self, exponent: $t) -> Option<($t, FpFlags)> {
                let mut rest = u64::try_from(exponent).ok()?;
                // Unlike a product, a power that is too large is no error.
                let (mut base, mut result) = (self, 1 as $t);
                while rest > 0 {
                    if rest & 1 != 0 {
                        result = result.wrapping_mul(base);
                    }
                    base = base.wrapping_mul(base);
                    rest >>= 1;
                }
                Some(fine(result))
            }
            #[inline(always)]
            fn negative(self) -> ($t, FpFlags) {
                overflow(self.overflowing_neg())
            }
            #[inline(always)]
            fn absolute(self) -> ($t, FpFlags) {
                #[allow(unused_comparisons)]
                if self < 0 { self.negative() } else { fine(self) }
            }
            #[inline(always)]
            fn is_nonzero(self) -> bool {
                self != 0
            }
            #[inline(always)]
            fn compare(self, other: $t, op: c_int) -> bool {
                ordered(self, other, op)
            }
            #[inline(always)]
            fn quick_int(number: i64) -> Option<$t> {
                number.try_into().ok()
            }
            #[inline(always)]
            fn quick_add(self, other: $t) -> Option<$t> {
                self.checked_add(other)
            }
            #[inline(always)]
            fn quick_subtract(self, other: $t) -> Option<$t> {
                self.checked_sub(other)
            }
            #[inline(always)]
            fn quick_multiply(self, other: $t) -> Option<$t> {
                self.checked_mul(other)
            }
            #[inline(always)]
            fn quick_negative(self) -> Option<$t> {
                self.checked_neg()
            }
        }

        impl Division for $t {
            #[inline]
            fn floor_divide(self, other: $t) -> ($t, FpFlags) {
                if other == 0 {
                    return (0, FpFlags::DIVIDE);
                }
                let (quotient, overflows) = self.overflowing_div(other);
                let rest = self.wrapping_rem(other);
                #[allow(unused_comparisons)]
                let down = rest != 0 && (rest < 0) != (other < 0);
                overflow((quotient - down as $t, overflows))
            }
            #[inline]
            fn remainder(self, other: $t) -> ($t, FpFlags) {
                if other == 0 {
                    return (0, FpFlags::DIVIDE);
                }
                let rest = self.wrapping_rem(other);
                #[allow(unused_comparisons)]
                let down = rest != 0 && (rest < 0) != (other < 0);
                fine(if down { rest + other } else { rest })
            }
            #[inline]
            fn divmod(self, other: $t) -> (($t, $t), FpFlags) {
                let ((quotient, a), (rest, b)) = (self.floor_divide(other), self.remainder(other));
                ((quotient, rest), a | b)
            }
        }

        impl Integer for $t {
            #[inline(always)]
            fn lshift(self, count: $t) -> ($t, FpFlags) {
                fine(real::lshift(self, count))
            }
            #[inline(always)]
            fn rshift(self, count: $t) -> ($t, FpFlags) {
                fine(real::rshift(self, count))
            }
            #[inline(always)]
            fn and(self, other: $t) -> ($t, FpFlags) {
                fine(self & other)
            }
            #[inline(always)]
            fn or(self, other: $t) -> ($t, FpFlags) {
                fine(self | other)
            }
            #[inline(always)]
            fn xor(self, other: $t) -> ($t, FpFlags) {
                fine(self ^ other)
            }
            #[inline(always)]
            fn invert(self) -> ($t, FpFlags) {
                fine(!self)
            }
            #[inline(always)]
            fn to_double(self) -> f64 {
                self as f64
            }
        }
    )*};
}

integers! {
    i8 Signed(i64);
    u8 Unsigned(u64);
    i16 Signed(i64);
    u16 Unsigned(u64);
    i32 Signed(i64);
    u32 Unsigned(u64);
    i64 Signed(i64);
    u64 Unsigned(u64);
}

/// The result of a float operation if it had no error. Overflow, a division by zero and an invalid
/// operation give an infinity or NaN, and underflow a number near the ones with less precision. Those
/// results also come about without an error, so that they need another look.
macro_rules! settled {
    ($t:ty, $result:expr) => {{
        let result: $t = $result;
        let size = result.abs();
        if size > <$t>::MIN_POSITIVE && size < <$t>::INFINITY { Some(result) } else { unsettled() }
    }};
}

/// The operation will be done again, so that the errors of this attempt must not be left behind.
#[cold]
#[inline(never)]
fn unsettled<T>() -> Option<T> {
    fpe::take();
    None
}

/// The short cuts of [`Arithmetic`] for floats. All integers up to `$exact` are numbers of the type.
macro_rules! quick_floats {
    ($t:ty, $exact:expr) => {
        #[inline(always)]
        fn quick_int(number: i64) -> Option<$t> {
            (number.unsigned_abs() <= $exact).then_some(number as $t)
        }
        #[inline(always)]
        fn quick_float(number: f64) -> Option<$t> {
            if size_of::<$t>() == size_of::<f64>() || number == 0.0 {
                return Some(number as $t);
            }
            settled!($t, number as $t)
        }
        #[inline(always)]
        fn quick_add(self, other: $t) -> Option<$t> {
            settled!($t, real::add(self, other))
        }
        #[inline(always)]
        fn quick_subtract(self, other: $t) -> Option<$t> {
            settled!($t, real::subtract(self, other))
        }
        #[inline(always)]
        fn quick_multiply(self, other: $t) -> Option<$t> {
            settled!($t, real::multiply(self, other))
        }
        #[inline(always)]
        fn quick_divide(self, other: $t) -> Option<$t> {
            settled!($t, real::divide(self, other))
        }
        #[inline(always)]
        fn quick_negative(self) -> Option<$t> {
            Some(real::negative(self))
        }
    };
}

macro_rules! floats {
    ($($t:ident: $from:expr, $to:expr, $half_zero:expr, $only_divmod:literal, { $($quick:item)* };)*) => {$(
        impl Loosen for $t {
            #[inline(always)]
            fn loosen(self) -> Loose {
                let to: fn($t) -> f64 = $to;
                Loose::Real(to(self))
            }
        }

        impl Arithmetic for $t {
            type Absolute = $t;
            #[inline(always)]
            fn from_loose(number: Loose) -> $t {
                let from: fn(f64) -> $t = $from;
                match number {
                    Loose::Signed(number) => from(number as f64),
                    Loose::Unsigned(number) => from(number as f64),
                    Loose::Real(number) | Loose::Complex(number, _) => from(number),
                }
            }
            #[inline(always)]
            fn add(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| real::add(self, other))
            }
            #[inline(always)]
            fn subtract(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| real::subtract(self, other))
            }
            #[inline(always)]
            fn multiply(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| real::multiply(self, other))
            }
            fn power(self, exponent: $t) -> Option<($t, FpFlags)> {
                Some(fpe::with(|| real::pow(self, exponent)))
            }
            #[inline(always)]
            fn negative(self) -> ($t, FpFlags) {
                fine(real::negative(self))
            }
            #[inline(always)]
            fn absolute(self) -> ($t, FpFlags) {
                fine(real::absolute(self))
            }
            #[inline(always)]
            fn is_nonzero(self) -> bool {
                let to: fn($t) -> f64 = $to;
                to(self) != 0.0
            }
            #[inline(always)]
            fn compare(self, other: $t, op: c_int) -> bool {
                let to: fn($t) -> f64 = $to;
                ordered(to(self), to(other), op)
            }
            $($quick)*
        }

        impl Division for $t {
            fn floor_divide(self, other: $t) -> ($t, FpFlags) {
                let is_zero: fn($t) -> bool = $half_zero;
                match is_zero(other) {
                    true => fpe::with(|| real::floor_divide(self, other)),
                    false => fpe::with(|| real::divmod(self, other).0),
                }
            }
            fn remainder(self, other: $t) -> ($t, FpFlags) {
                match $only_divmod {
                    true => fpe::with(|| real::divmod(self, other).1),
                    false => fpe::with(|| real::remainder(self, other)),
                }
            }
            fn divmod(self, other: $t) -> (($t, $t), FpFlags) {
                fpe::with(|| real::divmod(self, other))
            }
        }

        impl Fraction for $t {
            #[inline(always)]
            fn divide(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| real::divide(self, other))
            }
        }
    )*};
}

floats! {
    // For half precision, the remainder also raises the error of the division, and -0 is no zero.
    f16: half::from_f64, half::to_f64, |divisor| divisor.to_bits() == 0, true, {};
    f32: |number| number as f32, |number| number as f64, |_| true, false,
        { quick_floats! { f32, 1 << f32::MANTISSA_DIGITS } };
    // All integers become the nearest number.
    f64: |number| number, |number| number, |_| true, false,
        { quick_floats! { f64, u64::MAX } };
}

macro_rules! complex_numbers {
    ($($t:ident($part:ident);)*) => {$(
        impl Loosen for $t {
            #[inline(always)]
            fn loosen(self) -> Loose {
                Loose::Complex(self.re as f64, self.im as f64)
            }
        }

        impl Arithmetic for $t {
            type Absolute = $part;
            #[inline(always)]
            fn from_loose(number: Loose) -> $t {
                match number {
                    Loose::Signed(number) => $t::new(number as $part, 0.0),
                    Loose::Unsigned(number) => $t::new(number as $part, 0.0),
                    Loose::Real(number) => $t::new(number as $part, 0.0),
                    Loose::Complex(re, im) => $t::new(re as $part, im as $part),
                }
            }
            fn add(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| $t::new(self.re + other.re, self.im + other.im))
            }
            fn subtract(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| $t::new(self.re - other.re, self.im - other.im))
            }
            fn multiply(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| cmath::multiply(self, other))
            }
            fn power(self, exponent: $t) -> Option<($t, FpFlags)> {
                Some(fpe::with(|| cmath::cpow(self, exponent)))
            }
            fn negative(self) -> ($t, FpFlags) {
                fine($t::new(-self.re, -self.im))
            }
            fn absolute(self) -> ($part, FpFlags) {
                // Errors are not looked at.
                fine(cmath::cabs(self))
            }
            fn is_nonzero(self) -> bool {
                self.re != 0.0 || self.im != 0.0
            }
            /// By the real parts, and by the others if those are equal.
            fn compare(self, other: $t, op: c_int) -> bool {
                match self.re == other.re {
                    true => ordered(self.im, other.im, op),
                    false => ordered(self.re, other.re, op),
                }
            }
        }

        impl Fraction for $t {
            fn divide(self, other: $t) -> ($t, FpFlags) {
                fpe::with(|| cmath::divide(self, other))
            }
        }
    )*};
}

complex_numbers! {
    c64(f32);
    c128(f64);
}

/// `int(number)`. The messages for long doubles are other ones.
pub(super) fn float_to_int(py: Python<'_>, number: f64, long: bool) -> PyResult<Object<'_>> {
    if long && number.is_nan() {
        return Err(PyValueError::new_err("cannot convert longdouble NaN to integer"));
    }
    if long && number.is_infinite() {
        return Err(PyOverflowError::new_err("cannot convert longdouble infinity to integer"));
    }
    // SAFETY: the call returns a new reference or sets an exception.
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyLong_FromDouble(number)) }
}
