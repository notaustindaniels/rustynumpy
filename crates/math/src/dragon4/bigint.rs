//! Unsigned integers for [`super::generate`]: the `BigInt_*` helpers of `multiarray/dragon4.c`.

use std::cmp::Ordering;

/// Arithmetic the digit generator needs. `u128` serves numbers of ordinary magnitude,
/// [`BigInt`] all others.
pub(super) trait Num: Clone {
    fn from_u64(v: u64) -> Self;
    fn shl(&mut self, bits: u32);
    fn mul_pow10(&mut self, exponent: u32);
    fn mul10(&mut self);
    fn double(&self) -> Self;
    fn sum(&self, other: &Self) -> Self;
    fn compare(&self, other: &Self) -> Ordering;
    fn is_zero(&self) -> bool;
    /// Bits by which numerator and denominator must be shifted before [`Num::div_rem_digit`].
    fn division_shift(&self) -> u32;
    /// Divide by `divisor`, keep the remainder and return the quotient, which must be below 10.
    fn div_rem_digit(&mut self, divisor: &Self) -> u8;
}

impl Num for u128 {
    fn from_u64(v: u64) -> Self {
        v as u128
    }
    fn shl(&mut self, bits: u32) {
        *self <<= bits;
    }
    fn mul_pow10(&mut self, exponent: u32) {
        *self *= 10u128.pow(exponent);
    }
    #[inline]
    fn mul10(&mut self) {
        *self *= 10;
    }
    #[inline]
    fn double(&self) -> Self {
        self << 1
    }
    #[inline]
    fn sum(&self, other: &Self) -> Self {
        self + other
    }
    #[inline]
    fn compare(&self, other: &Self) -> Ordering {
        self.cmp(other)
    }
    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }
    fn division_shift(&self) -> u32 {
        0
    }
    #[inline]
    fn div_rem_digit(&mut self, divisor: &Self) -> u8 {
        // Estimate from the highest 60 bits of the divisor. This never overshoots, and undershoots
        // by more than one only if the divisor is tiny.
        let shift = 68u32.saturating_sub(divisor.leading_zeros());
        let mut quotient = (*self >> shift) as u64 / ((divisor >> shift) as u64 + 1);
        *self -= divisor * quotient as u128;
        while *self >= *divisor {
            *self -= divisor;
            quotient += 1;
        }
        quotient as u8
    }
}

/// 32-bit blocks needed for any `f64`: the longest intermediate value is a subnormal's
/// numerator times 10^324, about 1140 bits; the rest is headroom for carries.
const BLOCKS: usize = 40;

/// Little-endian blocks; `blocks[len - 1]` is never zero.
#[derive(Clone)]
pub(super) struct BigInt {
    len: usize,
    blocks: [u32; BLOCKS],
}

/// 10^(8 << i)
const POW10_BIG: [&[u32]; 6] = [
    &[100000000],
    &[0x6fc10000, 0x002386f2],
    &[0x00000000, 0x85acef81, 0x2d6d415b, 0x000004ee],
    &[0x00000000, 0x00000000, 0xbf6a1f01, 0x6e38ed64, 0xdaa797ed, 0xe93ff9f4, 0x00184f03],
    &[
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x2e953e01, 0x03df9909, 0x0f1538fd,
        0x2374e42f, 0xd3cff5ec, 0xc404dc08, 0xbccdb0da, 0xa6337f19, 0xe91f2603, 0x0000024e,
    ],
    &[
        0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000, 0x00000000,
        0x00000000, 0x982e7c01, 0xbed3875b, 0xd8d99f72, 0x12152f87, 0x6bde50c6, 0xcf4a6e70,
        0xd595d80f, 0x26b2716e, 0xadc666b0, 0x1d153624, 0x3c42d35a, 0x63ff540e, 0xcc5573c0,
        0x65f9ef17, 0x55bc28f2, 0x80dcc7f7, 0xf46eeddc, 0x5fdcefce, 0x000553f7,
    ],
];

impl BigInt {
    fn digits(&self) -> &[u32] {
        &self.blocks[..self.len]
    }

    fn push_carry(&mut self, carry: u32) {
        if carry != 0 {
            self.blocks[self.len] = carry;
            self.len += 1;
        }
    }

    fn trim(&mut self) {
        while self.len > 0 && self.blocks[self.len - 1] == 0 {
            self.len -= 1;
        }
    }

    fn mul_small(&mut self, factor: u32) {
        let mut carry = 0u64;
        for block in &mut self.blocks[..self.len] {
            let product = *block as u64 * factor as u64 + carry;
            *block = product as u32;
            carry = product >> 32;
        }
        self.push_carry(carry as u32);
    }

    fn mul_blocks(&mut self, factor: &[u32]) {
        let mut result = [0u32; BLOCKS];
        for (i, &multiplier) in factor.iter().enumerate() {
            if multiplier == 0 {
                continue;
            }
            let mut carry = 0u64;
            for (out, &block) in result[i..].iter_mut().zip(self.digits()) {
                let product = *out as u64 + block as u64 * multiplier as u64 + carry;
                *out = product as u32;
                carry = product >> 32;
            }
            if carry != 0 {
                result[i + self.len] = carry as u32;
            }
        }
        self.blocks = result;
        self.len = (self.len + factor.len()).min(BLOCKS);
        self.trim();
    }

    /// `self -= other * factor`; the result must not be negative.
    fn sub_product(&mut self, other: &Self, factor: u32) {
        let (mut borrow, mut carry) = (0u64, 0u64);
        for (block, &o) in self.blocks.iter_mut().zip(other.digits()) {
            let product = o as u64 * factor as u64 + carry;
            carry = product >> 32;
            let difference =
                (*block as u64).wrapping_sub(product & 0xffff_ffff).wrapping_sub(borrow);
            borrow = (difference >> 32) & 1;
            *block = difference as u32;
        }
        self.trim();
    }
}

impl Num for BigInt {
    fn from_u64(v: u64) -> Self {
        let mut blocks = [0; BLOCKS];
        blocks[0] = v as u32;
        blocks[1] = (v >> 32) as u32;
        let mut n = BigInt { len: 2, blocks };
        n.trim();
        n
    }

    fn shl(&mut self, bits: u32) {
        if self.len == 0 {
            return;
        }
        let (whole, part) = ((bits / 32) as usize, bits % 32);
        if whole > 0 {
            self.blocks.copy_within(..self.len, whole);
            self.blocks[..whole].fill(0);
            self.len += whole;
        }
        if part > 0 {
            let mut carry = 0;
            for block in &mut self.blocks[whole..self.len] {
                let v = *block;
                *block = v << part | carry;
                carry = v >> (32 - part);
            }
            self.push_carry(carry);
        }
    }

    fn mul_pow10(&mut self, exponent: u32) {
        if exponent & 7 != 0 {
            self.mul_small(10u32.pow(exponent & 7));
        }
        for (i, power) in POW10_BIG.iter().enumerate() {
            if exponent >> (3 + i) & 1 != 0 {
                self.mul_blocks(power);
            }
        }
        debug_assert!(exponent < 8 << POW10_BIG.len());
    }

    fn mul10(&mut self) {
        self.mul_small(10);
    }

    fn double(&self) -> Self {
        let mut out = self.clone();
        out.shl(1);
        out
    }

    fn sum(&self, other: &Self) -> Self {
        let (long, short) = if self.len < other.len { (other, self) } else { (self, other) };
        let mut out = long.clone();
        let mut carry = 0u64;
        for (i, block) in out.blocks[..long.len].iter_mut().enumerate() {
            if i >= short.len && carry == 0 {
                break;
            }
            let sum =
                *block as u64 + if i < short.len { short.blocks[i] as u64 } else { 0 } + carry;
            *block = sum as u32;
            carry = sum >> 32;
        }
        out.push_carry(carry as u32);
        out
    }

    fn compare(&self, other: &Self) -> Ordering {
        self.len
            .cmp(&other.len)
            .then_with(|| self.digits().iter().rev().cmp(other.digits().iter().rev()))
    }

    fn is_zero(&self) -> bool {
        self.len == 0
    }

    /// The highest block of the denominator must lie in 8..=429496729: large enough to
    /// estimate quotients from it, and small enough that ten times a remainder has no more
    /// blocks than the denominator.
    fn division_shift(&self) -> u32 {
        let high = self.blocks[self.len - 1];
        if (8..=429496729).contains(&high) { 0 } else { (32 + 27 - high.ilog2()) % 32 }
    }

    fn div_rem_digit(&mut self, divisor: &Self) -> u8 {
        debug_assert!(self.len <= divisor.len);
        if self.len < divisor.len {
            return 0;
        }
        // The estimate undershoots by at most one.
        let last = divisor.len - 1;
        let mut quotient = self.blocks[last] / (divisor.blocks[last] + 1);
        if quotient != 0 {
            self.sub_product(divisor, quotient);
        }
        if self.compare(divisor).is_ge() {
            self.sub_product(divisor, 1);
            quotient += 1;
        }
        quotient as u8
    }
}
