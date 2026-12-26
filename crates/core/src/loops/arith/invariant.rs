//! Division of many integers by the same one with a multiplication (`common/simd/intdiv.h`,
//! after T. Granlund and P. L. Montgomery, "Division by invariant integers using
//! multiplication").

use std::hint::black_box;

/// Unsigned integer of `BITS` bits.
pub(crate) trait Word: Copy {
    const BITS: u32;
    /// Upper half of the full product.
    fn high_product(self, other: Self) -> Self;
    /// The lower and the upper half of the bits.
    fn halves(self) -> (Self, Self);
    /// Upper half of the product with the number that has these halves. Vectors can multiply
    /// no more than 32 bits by 32.
    fn high_product_of_halves(self, halves: (Self, Self)) -> Self;
    /// Wrapping difference.
    fn minus(self, other: Self) -> Self;
    /// Wrapping sum.
    fn plus(self, other: Self) -> Self;
    /// `self >> count` for `count < BITS`.
    fn shr(self, count: u32) -> Self;
    fn to_u128(self) -> u128;
    /// The lower bits.
    fn from_u128(x: u128) -> Self;
}
macro_rules! word {
    ($($t:ident $wide:ident)*) => {$(
        impl Word for $t {
            const BITS: u32 = $t::BITS;
            #[inline(always)]
            fn high_product(self, other: $t) -> $t {
                ((self as $wide * other as $wide) >> $t::BITS) as $t
            }
            #[inline(always)]
            fn halves(self) -> ($t, $t) {
                (self & ($t::MAX >> ($t::BITS / 2)), self >> ($t::BITS / 2))
            }
            #[inline(always)]
            fn high_product_of_halves(self, (c, d): ($t, $t)) -> $t {
                let (a, b) = self.halves();
                let middle = b.wrapping_mul(c).wrapping_add(a.wrapping_mul(c).halves().1);
                let other = a.wrapping_mul(d).wrapping_add(middle.halves().0);
                b.wrapping_mul(d).wrapping_add(middle.halves().1).wrapping_add(other.halves().1)
            }
            #[inline(always)]
            fn minus(self, other: $t) -> $t {
                self.wrapping_sub(other)
            }
            #[inline(always)]
            fn plus(self, other: $t) -> $t {
                self.wrapping_add(other)
            }
            #[inline(always)]
            fn shr(self, count: u32) -> $t {
                self.wrapping_shr(count)
            }
            fn to_u128(self) -> u128 {
                self as u128
            }
            fn from_u128(x: u128) -> $t {
                x as $t
            }
        }
    )*};
}
word!(u8 u16 u16 u32 u32 u64 u64 u128);

/// Smallest `l` with `2**l >= d`, for `d > 0`.
fn ceil_log2(d: u128) -> u32 {
    u128::BITS - (d - 1).leading_zeros()
}

/// One factor of many products.
#[derive(Clone, Copy)]
struct Factor<U> {
    whole: U,
    halves: (U, U),
}
impl<U: Word> Factor<U> {
    fn new(factor: u128) -> Factor<U> {
        let whole = U::from_u128(factor);
        // If the compiler knew what the halves are of, it would replace the products by a
        // single one, which cannot be vectorised.
        Factor { whole, halves: black_box(whole.halves()) }
    }
    #[inline(always)]
    fn high_product<const HALVES: bool>(self, x: U) -> U {
        if HALVES { x.high_product_of_halves(self.halves) } else { x.high_product(self.whole) }
    }
}

/// Divides numbers that use all bits.
#[derive(Clone, Copy)]
pub(super) struct Full<U> {
    /// The lower bits of `2**(BITS + l) / divisor`, rounded up: one more bit is set above
    /// them.
    factor: Factor<U>,
    first: u32,
    second: u32,
}
impl<U: Word> Full<U> {
    /// `divisor` must not be 0.
    pub fn new(divisor: U) -> Full<U> {
        let d = divisor.to_u128();
        let l = ceil_log2(d);
        let factor = (((1 << l) - d) << U::BITS) / d + 1;
        Full { factor: Factor::new(factor), first: l.min(1), second: l.saturating_sub(1) }
    }
    #[inline(always)]
    pub fn quotient<const HALVES: bool>(self, n: U) -> U {
        let t = self.factor.high_product::<HALVES>(n);
        // The sum of `t` and `n` may need another bit.
        t.plus(n.minus(t).shr(self.first)).shr(self.second)
    }
}

/// Divides numbers up to `2**(BITS - 1)`, which takes less work.
#[derive(Clone, Copy)]
pub(crate) struct Upto<U> {
    factor: Factor<U>,
    shift: u32,
}
impl<U: Word> Upto<U> {
    /// `2 <= divisor <= 2**(BITS - 1)`
    pub fn new(divisor: U) -> Upto<U> {
        let d = divisor.to_u128();
        debug_assert!(d >= 2 && d <= 1 << (U::BITS - 1));
        let l = ceil_log2(d);
        // `2**(l - 1) < d`, so this has `BITS` bits. It is too large by less than
        // `d <= 2**l` parts in `2**(BITS - 1 + l)`, too little to reach the next integer.
        let factor = (1u128 << (U::BITS - 1 + l)).div_ceil(d);
        Upto { factor: Factor::new(factor), shift: l - 1 }
    }
    #[inline(always)]
    pub fn quotient<const HALVES: bool>(self, n: U) -> U {
        self.factor.high_product::<HALVES>(n).shr(self.shift)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_bytes() {
        for d in 1..=255u8 {
            let full = Full::new(d);
            assert!((0..=255u8).all(|n| full.quotient::<false>(n) == n / d), "{d}");
            if (2..=128).contains(&d) {
                let upto = Upto::new(d);
                assert!((0..=128u8).all(|n| upto.quotient::<true>(n) == n / d), "{d}");
            }
        }
    }

    /// Numbers next to multiples of the divisor and to the limits.
    #[test]
    fn critical_numbers() {
        macro_rules! check {
            ($($t:ident)*) => {$({
                let half = 1 << ($t::BITS - 1);
                let powers = (0..$t::BITS).flat_map(|k| {
                    let p: $t = 1 << k;
                    [p.wrapping_sub(1), p, p | 1, p | p / 2, p / 3 * 2]
                });
                let divisors = powers.chain([$t::MAX, $t::MAX - 1, 7, 10, 641]);
                for d in divisors.filter(|d| *d != 0) {
                    let (full, max) = (Full::new(d), $t::MAX / d);
                    let near = [0, 1, 2, max / 2, max - max.min(1), max, half / d];
                    for m in near.map(|q| q.wrapping_mul(d)) {
                        for n in [m, m.wrapping_sub(1), m.wrapping_add(1), half, half - 1, $t::MAX] {
                            assert_eq!(full.quotient::<false>(n), n / d, "{n} / {d}");
                            assert_eq!(full.quotient::<true>(n), n / d, "{n} / {d}");
                            if d >= 2 && d <= half && n <= half {
                                let upto = Upto::new(d);
                                assert_eq!(upto.quotient::<false>(n), n / d, "{n} / {d}");
                                assert_eq!(upto.quotient::<true>(n), n / d, "{n} / {d}");
                            }
                        }
                    }
                }
            })*};
        }
        check!(u16 u32 u64);
    }
}
