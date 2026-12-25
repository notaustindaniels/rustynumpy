//! Integer helpers (`npy_gcd`, `npy_lcm`, `npy_lshift`, `npy_rshift` and `npy_popcount`
//! in `npy_math_internal.h.src`).

/// The integer types of arrays, `i8` to `u64`.
pub trait Integer: Copy + Ord + std::fmt::Debug + 'static {
    /// Greatest common divisor of the magnitudes; `gcd(0, x)` is `|x|`. The result wraps
    /// if it is the magnitude of the smallest signed number.
    fn gcd(self, other: Self) -> Self;
    /// Least common multiple of the magnitudes, wrapping on overflow; 0 if one is 0.
    fn lcm(self, other: Self) -> Self;
    /// `self << count`, where every bit is lost if `count` is negative or not below the width.
    fn lshift(self, count: Self) -> Self;
    /// `self >> count`. If `count` is negative or not below the width, only the sign is left:
    /// -1 for negative numbers, otherwise 0.
    fn rshift(self, count: Self) -> Self;
    /// Number of ones in the binary representation of the magnitude.
    fn popcount(self) -> u8;
}

macro_rules! unsigned {
    ($($t:ident)*) => {$(
        impl Integer for $t {
            #[inline]
            fn gcd(self, other: $t) -> $t {
                let (mut a, mut b) = (self, other);
                while a != 0 {
                    (a, b) = (b % a, a);
                }
                b
            }
            #[inline]
            fn lcm(self, other: $t) -> $t {
                match self.gcd(other) {
                    0 => 0,
                    gcd => (self / gcd).wrapping_mul(other),
                }
            }
            #[inline(always)]
            fn lshift(self, count: $t) -> $t {
                if (count as u64) < $t::BITS as u64 { self << count } else { 0 }
            }
            #[inline(always)]
            fn rshift(self, count: $t) -> $t {
                if (count as u64) < $t::BITS as u64 { self >> count } else { 0 }
            }
            #[inline(always)]
            fn popcount(self) -> u8 {
                self.count_ones() as u8
            }
        }
    )*};
}
unsigned!(u8 u16 u32 u64);

macro_rules! signed {
    ($($t:ident)*) => {$(
        impl Integer for $t {
            #[inline]
            fn gcd(self, other: $t) -> $t {
                self.unsigned_abs().gcd(other.unsigned_abs()) as $t
            }
            #[inline]
            fn lcm(self, other: $t) -> $t {
                self.unsigned_abs().lcm(other.unsigned_abs()) as $t
            }
            #[inline(always)]
            fn lshift(self, count: $t) -> $t {
                if (count as u64) < $t::BITS as u64 { self << count } else { 0 }
            }
            #[inline(always)]
            fn rshift(self, count: $t) -> $t {
                // Shifting by one less than the width leaves copies of the sign bit.
                if (count as u64) < $t::BITS as u64 { self >> count } else { self >> ($t::BITS - 1) }
            }
            #[inline(always)]
            fn popcount(self) -> u8 {
                self.unsigned_abs().count_ones() as u8
            }
        }
    )*};
}
signed!(i8 i16 i32 i64);

/// See [`Integer::gcd`].
#[inline]
pub fn gcd<T: Integer>(a: T, b: T) -> T {
    a.gcd(b)
}

/// See [`Integer::lcm`].
#[inline]
pub fn lcm<T: Integer>(a: T, b: T) -> T {
    a.lcm(b)
}

/// See [`Integer::lshift`].
#[inline(always)]
pub fn lshift<T: Integer>(a: T, count: T) -> T {
    a.lshift(count)
}

/// See [`Integer::rshift`].
#[inline(always)]
pub fn rshift<T: Integer>(a: T, count: T) -> T {
    a.rshift(count)
}

/// See [`Integer::popcount`].
#[inline(always)]
pub fn popcount<T: Integer>(a: T) -> u8 {
    a.popcount()
}
