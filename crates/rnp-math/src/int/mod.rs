//! Element operations behind NumPy's ufuncs for the integer types.
//!
//! Ported from the integer sections of `umath/loops.c.src`,
//! `umath/loops_modulo.dispatch.c.src`, `umath/loops_arithmetic.dispatch.c.src`,
//! `umath/loops_autovec.dispatch.c.src`, `npymath/npy_math_internal.h.src` and
//! `umath/fast_loop_macros.h`. Functions are named after the ufuncs, like those for
//! real numbers in [`crate::real`].
//!
//! Arithmetic wraps around silently, as it does for arrays. Python's operators on
//! NumPy *scalars* report overflow; [`scalar`] has the functions for those.
//!
//! Division by zero gives 0 and raises `divide by zero`. Dividing the most negative
//! value by -1 raises `overflow`. Nothing else raises a floating point flag, except for
//! the oddity described at [`reciprocal`].
//!
//! Signed and unsigned 64-bit integers have no common type that holds both, so there are
//! functions to compare them by their mathematical value: [`less_i64_u64`] and so on.
//! With the `u64` on the left use the mirrored one: `a < b` is `greater_i64_u64(b, a)`.

pub mod divisor;
pub mod scalar;

use crate::fpstatus::{self, FpFlags};
use core::fmt::{self, Debug, Display};
use core::hash::Hash;
use core::ops::{BitAnd, BitAndAssign, BitOr, BitOrAssign, BitXor, BitXorAssign, Not};

/// The integer types NumPy has loops for: `i8` to `i64` and `u8` to `u64`.
///
/// This holds the primitives that generic code needs. NumPy's operations are free
/// functions in [`crate::int`].
pub trait Int:
    Copy
    + Default
    + Eq
    + Ord
    + Hash
    + Debug
    + Display
    + Send
    + Sync
    + 'static
    + BitAnd<Output = Self>
    + BitOr<Output = Self>
    + BitXor<Output = Self>
    + BitAndAssign
    + BitOrAssign
    + BitXorAssign
    + Not<Output = Self>
{
    /// The unsigned type of the same size.
    type Unsigned: Int<Unsigned = Self::Unsigned>;

    const ZERO: Self;
    const ONE: Self;
    const MIN: Self;
    const MAX: Self;
    /// The size in bits.
    const BITS: u32;
    const SIGNED: bool;

    fn wrapping_add(self, b: Self) -> Self;
    fn wrapping_sub(self, b: Self) -> Self;
    fn wrapping_mul(self, b: Self) -> Self;
    fn wrapping_neg(self) -> Self;
    /// The result modulo `2**BITS` and whether that differs from the exact one.
    fn overflowing_add(self, b: Self) -> (Self, bool);
    /// The result modulo `2**BITS` and whether that differs from the exact one.
    fn overflowing_sub(self, b: Self) -> (Self, bool);
    /// The result modulo `2**BITS` and whether that differs from the exact one.
    fn overflowing_mul(self, b: Self) -> (Self, bool);
    /// Division truncating towards zero; `MIN / -1` is `MIN`. Panics if `b` is zero.
    fn wrapping_div(self, b: Self) -> Self;
    /// The remainder of [`Self::wrapping_div`]; `MIN % -1` is 0. Panics if `b` is zero.
    fn wrapping_rem(self, b: Self) -> Self;
    /// Shifts left by `n % BITS`.
    fn wrapping_shl(self, n: u32) -> Self;
    /// Shifts right by `n % BITS`, copying the sign bit if signed.
    fn wrapping_shr(self, n: u32) -> Self;
    /// The magnitude, which always fits the unsigned type.
    fn unsigned_abs(self) -> Self::Unsigned;
    /// The upper half of the exact product, which has twice the width.
    fn mul_high(self, b: Self) -> Self;
    fn count_ones(self) -> u32;
    fn trailing_zeros(self) -> u32;
    fn leading_zeros(self) -> u32;
    /// Reinterprets the bits as the unsigned type.
    fn to_unsigned(self) -> Self::Unsigned;
    /// Reinterprets the bits of the unsigned type.
    fn from_unsigned(x: Self::Unsigned) -> Self;
    /// Sign or zero extends to 64 bits.
    fn to_u64_wrapping(self) -> u64;
    /// Keeps the low bits.
    fn from_u64_wrapping(x: u64) -> Self;
    fn to_i128(self) -> i128;
    /// Converts to the nearest `f64`, ties to even.
    fn to_f64(self) -> f64;
}

macro_rules! impl_int {
    ($($t:ident $u:ident $wide:ident $signed:literal |$x:ident| $abs:expr;)*) => {$(
        impl Int for $t {
            type Unsigned = $u;
            const ZERO: $t = 0;
            const ONE: $t = 1;
            const MIN: $t = $t::MIN;
            const MAX: $t = $t::MAX;
            const BITS: u32 = $t::BITS;
            const SIGNED: bool = $signed;

            impl_int!(@forward $t: wrapping_add wrapping_sub wrapping_mul wrapping_div wrapping_rem);
            impl_int!(@overflowing $t: overflowing_add overflowing_sub overflowing_mul);

            #[inline(always)]
            fn wrapping_neg(self) -> $t { <$t>::wrapping_neg(self) }
            #[inline(always)]
            fn wrapping_shl(self, n: u32) -> $t { <$t>::wrapping_shl(self, n) }
            #[inline(always)]
            fn wrapping_shr(self, n: u32) -> $t { <$t>::wrapping_shr(self, n) }
            #[inline(always)]
            fn unsigned_abs(self) -> $u { let $x = self; $abs }
            #[inline(always)]
            fn mul_high(self, b: $t) -> $t { ((self as $wide * b as $wide) >> $t::BITS) as $t }
            #[inline(always)]
            fn count_ones(self) -> u32 { <$t>::count_ones(self) }
            #[inline(always)]
            fn trailing_zeros(self) -> u32 { <$t>::trailing_zeros(self) }
            #[inline(always)]
            fn leading_zeros(self) -> u32 { <$t>::leading_zeros(self) }
            #[inline(always)]
            fn to_unsigned(self) -> $u { self as $u }
            #[inline(always)]
            fn from_unsigned(x: $u) -> $t { x as $t }
            #[inline(always)]
            fn to_u64_wrapping(self) -> u64 { self as u64 }
            #[inline(always)]
            fn from_u64_wrapping(x: u64) -> $t { x as $t }
            #[inline(always)]
            fn to_i128(self) -> i128 { self as i128 }
            #[inline(always)]
            fn to_f64(self) -> f64 { self as f64 }
        }
    )*};
    (@forward $t:ident: $($method:ident)*) => {$(
        #[inline(always)]
        fn $method(self, b: $t) -> $t { <$t>::$method(self, b) }
    )*};
    (@overflowing $t:ident: $($method:ident)*) => {$(
        #[inline(always)]
        fn $method(self, b: $t) -> ($t, bool) { <$t>::$method(self, b) }
    )*};
}

impl_int! {
    i8 u8 i16 true |x| x.unsigned_abs();
    i16 u16 i32 true |x| x.unsigned_abs();
    i32 u32 i64 true |x| x.unsigned_abs();
    i64 u64 i128 true |x| x.unsigned_abs();
    u8 u8 u16 false |x| x;
    u16 u16 u32 false |x| x;
    u32 u32 u64 false |x| x;
    u64 u64 u128 false |x| x;
}

/// Raises the flags that a scalar operation returned, and gives its value.
#[inline(always)]
fn raising<T>((value, flags): (T, FpFlags)) -> T {
    if !flags.is_empty() {
        raise(flags);
    }
    value
}

#[cold]
#[inline(never)]
fn raise(flags: FpFlags) {
    fpstatus::raise(flags);
}

/// `np.add`, wrapping around.
#[inline]
pub fn add<T: Int>(a: T, b: T) -> T {
    a.wrapping_add(b)
}

/// `np.subtract`, wrapping around.
#[inline]
pub fn subtract<T: Int>(a: T, b: T) -> T {
    a.wrapping_sub(b)
}

/// `np.multiply`, wrapping around.
#[inline]
pub fn multiply<T: Int>(a: T, b: T) -> T {
    a.wrapping_mul(b)
}

/// `np.floor_divide`: the quotient rounded towards negative infinity.
///
/// `x // 0` is 0 and raises `divide by zero`; `MIN // -1` is `MIN` and raises
/// `overflow`. [`divisor::Divisor`] is much faster if `b` is the same for many `a`.
#[inline]
pub fn floor_divide<T: Int>(a: T, b: T) -> T {
    raising(scalar::floor_divide(a, b))
}

/// `np.remainder`: the remainder of [`floor_divide`], with the sign of `b`.
///
/// `x % 0` is 0 and raises `divide by zero`; `MIN % -1` is 0 and raises nothing.
#[inline]
pub fn remainder<T: Int>(a: T, b: T) -> T {
    raising(scalar::remainder(a, b))
}

/// `np.divmod`: [`floor_divide`] and [`remainder`] in one step.
#[inline]
pub fn divmod<T: Int>(a: T, b: T) -> (T, T) {
    raising(scalar::divmod(a, b))
}

/// `np.fmod`: C's remainder, with the sign of `a`.
///
/// `fmod(x, 0)` is 0 and raises `divide by zero`; `fmod(MIN, -1)` is 0 and raises
/// nothing.
#[inline]
pub fn fmod<T: Int>(a: T, b: T) -> T {
    if b == T::ZERO {
        raise(FpFlags::DIVIDE_BY_ZERO);
        return T::ZERO;
    }
    a.wrapping_rem(b)
}

/// The exponent of an integer power was negative.
///
/// NumPy raises `ValueError` with the text this displays, also for arrays: the loop
/// stops at the first such element.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NegativePower;

impl Display for NegativePower {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Integers to negative integer powers are not allowed.")
    }
}

impl core::error::Error for NegativePower {}

/// `np.power`, wrapping around. Fails for negative exponents, whatever the base.
#[inline]
pub fn power<T: Int>(a: T, b: T) -> Result<T, NegativePower> {
    if b < T::ZERO {
        return Err(NegativePower);
    }
    Ok(wrapping_power(a, b))
}

/// Square-and-multiply for a non-negative exponent.
#[inline]
fn wrapping_power<T: Int>(mut a: T, mut b: T) -> T {
    if b == T::ZERO || a == T::ONE {
        return T::ONE;
    }
    if b == T::ONE.wrapping_add(T::ONE) {
        return a.wrapping_mul(a);
    }
    let mut out = if b & T::ONE == T::ONE { a } else { T::ONE };
    b = b.wrapping_shr(1);
    while b > T::ZERO {
        a = a.wrapping_mul(a);
        if b & T::ONE == T::ONE {
            out = out.wrapping_mul(a);
        }
        b = b.wrapping_shr(1);
    }
    out
}

/// `np.gcd`: the greatest common divisor of the magnitudes; `gcd(0, 0)` is 0.
///
/// Wraps around if the result is `-MIN`, as in `gcd(MIN, 0)`.
#[inline]
pub fn gcd<T: Int>(a: T, b: T) -> T {
    T::from_unsigned(unsigned_gcd(a.unsigned_abs(), b.unsigned_abs()))
}

/// Stein's algorithm: the result is unique, so there is no need for the divisions of
/// Euclid's.
#[inline]
fn unsigned_gcd<U: Int>(mut a: U, mut b: U) -> U {
    if a == U::ZERO {
        return b;
    }
    if b == U::ZERO {
        return a;
    }
    let shift = (a | b).trailing_zeros();
    a = a.wrapping_shr(a.trailing_zeros());
    loop {
        b = b.wrapping_shr(b.trailing_zeros());
        if a > b {
            (a, b) = (b, a);
        }
        b = b.wrapping_sub(a);
        if b == U::ZERO {
            return a.wrapping_shl(shift);
        }
    }
}

/// `np.lcm`: the least common multiple of the magnitudes, wrapping around. It is 0 if
/// either argument is.
#[inline]
pub fn lcm<T: Int>(a: T, b: T) -> T {
    let (a, b) = (a.unsigned_abs(), b.unsigned_abs());
    let gcd = unsigned_gcd(a, b);
    if gcd == T::Unsigned::ZERO {
        return T::ZERO;
    }
    T::from_unsigned(a.wrapping_div(gcd).wrapping_mul(b))
}

/// `np.left_shift`. Counts that are negative or not less than the width give 0.
#[inline]
pub fn left_shift<T: Int>(a: T, b: T) -> T {
    // A negative count is a huge unsigned one.
    let n = b.to_u64_wrapping();
    if n < T::BITS as u64 {
        a.wrapping_shl(n as u32)
    } else {
        T::ZERO
    }
}

/// `np.right_shift`, copying the sign bit if signed. Counts that are negative or not
/// less than the width shift everything out, which leaves 0, or -1 for negative `a`.
#[inline]
pub fn right_shift<T: Int>(a: T, b: T) -> T {
    let n = b.to_u64_wrapping();
    if n < T::BITS as u64 {
        a.wrapping_shr(n as u32)
    } else if a < T::ZERO {
        !T::ZERO
    } else {
        T::ZERO
    }
}

/// `np.bitwise_count`: the number of ones in the magnitude of `x`.
#[inline]
pub fn bitwise_count<T: Int>(x: T) -> u8 {
    x.unsigned_abs().count_ones() as u8
}

/// `np.negative`, wrapping around.
#[inline]
pub fn negative<T: Int>(x: T) -> T {
    x.wrapping_neg()
}

/// `np.absolute`. The magnitude of `MIN` wraps around to `MIN`.
#[inline]
pub fn absolute<T: Int>(x: T) -> T {
    T::from_unsigned(x.unsigned_abs())
}

/// `np.sign`: -1, 0 or 1.
#[inline]
pub fn sign<T: Int>(x: T) -> T {
    if x > T::ZERO {
        T::ONE
    } else if x < T::ZERO {
        !T::ZERO
    } else {
        T::ZERO
    }
}

/// `np.square`, wrapping around.
#[inline]
pub fn square<T: Int>(x: T) -> T {
    x.wrapping_mul(x)
}

/// `np.reciprocal`: `1 / x` truncated, so 1 and -1 map to themselves and everything
/// else to 0.
///
/// For zero NumPy converts an infinity to the integer type, which C leaves undefined.
/// This gives what NumPy gives on x86-64, on every platform: `MIN` for `i32` and
/// `i64`, 0 for the others, raising `divide by zero` and `invalid`.
#[inline]
pub fn reciprocal<T: Int>(x: T) -> T {
    if x == T::ZERO {
        raise(FpFlags::DIVIDE_BY_ZERO | FpFlags::INVALID);
        return if T::SIGNED && T::BITS >= 32 {
            T::MIN
        } else {
            T::ZERO
        };
    }
    if x == T::ONE || (T::SIGNED && x == !T::ZERO) {
        x
    } else {
        T::ZERO
    }
}

/// `np.maximum` and `np.fmax`.
#[inline]
pub fn maximum<T: Int>(a: T, b: T) -> T {
    if a > b { a } else { b }
}

/// `np.minimum` and `np.fmin`.
#[inline]
pub fn minimum<T: Int>(a: T, b: T) -> T {
    if a < b { a } else { b }
}

/// `np.clip`: `min` first, then `max`, so `max` wins if the bounds are reversed.
#[inline]
pub fn clip<T: Int>(x: T, min: T, max: T) -> T {
    minimum(maximum(x, min), max)
}

// Comparisons of signed with unsigned 64-bit integers by their mathematical value.
//
// Converting either side to a common type would lose information, so NumPy has
// dedicated loops (`LONGLONG_qQ_bool_less` and so on).
macro_rules! mixed_comparisons {
    ($($(#[$doc:meta])* $name:ident $negative:literal $op:tt;)*) => {$(
        $(#[$doc])*
        #[inline]
        pub fn $name(a: i64, b: u64) -> bool {
            if a < 0 { $negative } else { (a as u64) $op b }
        }
    )*};
}

mixed_comparisons! {
    /// `a == b` for a signed and an unsigned integer.
    equal_i64_u64 false ==;
    /// `a != b` for a signed and an unsigned integer.
    not_equal_i64_u64 true !=;
    /// `a < b` for a signed and an unsigned integer.
    less_i64_u64 true <;
    /// `a <= b` for a signed and an unsigned integer.
    less_equal_i64_u64 true <=;
    /// `a > b` for a signed and an unsigned integer.
    greater_i64_u64 false >;
    /// `a >= b` for a signed and an unsigned integer.
    greater_equal_i64_u64 false >=;
}

/// Three-way comparison of a signed and an unsigned integer.
#[inline]
pub fn cmp_i64_u64(a: i64, b: u64) -> core::cmp::Ordering {
    if a < 0 {
        core::cmp::Ordering::Less
    } else {
        (a as u64).cmp(&b)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn powers_wrap_around() {
        assert_eq!(power(3i32, 4), Ok(81));
        assert_eq!(power(-3i8, 5), Ok((-243i32) as i8));
        assert_eq!(power(7u32, 0), Ok(1));
        assert_eq!(power(0i64, 0), Ok(1));
        assert_eq!(power(2u64, 64), Ok(0));
        // An exponent whose top bit is set.
        assert_eq!(power(3u8, 200), Ok(3u32.wrapping_pow(200) as u8));
        assert_eq!(power(1i16, -1), Err(NegativePower));
        assert_eq!(
            NegativePower.to_string(),
            "Integers to negative integer powers are not allowed."
        );
    }

    #[test]
    fn order_of_signed_and_unsigned_integers() {
        let (a, b) = ([i64::MIN, -1, 0, 1, i64::MAX], [0, 1, 1 << 63, u64::MAX]);
        for (a, b) in a.iter().flat_map(|&a| b.map(|b| (a, b))) {
            assert_eq!(cmp_i64_u64(a, b), (a as i128).cmp(&(b as i128)), "{a}, {b}");
        }
    }
}
