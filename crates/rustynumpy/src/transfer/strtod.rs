//! The floating point flags that reading numbers leaves behind.
//!
//! CPython's `float()` ends up in `_Py_dg_strtod` (`dtoa.c`). It begins with an
//! approximation from up to 16 digits, which it multiplies by powers of ten. For some
//! of the numbers that are out of range, the last product overflows or underflows,
//! whereas others are sorted out beforehand. NumPy reports these flags when it casts
//! strings to numbers.

use crate::math::fpstatus;
use rnp_format::parse::python::{Literal, float_from_ucs4};

/// 2^53
const TWO_53: f64 = 9_007_199_254_740_992.0;

const POWERS: [f64; 16] = [
    1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12, 1e13, 1e14, 1e15,
];

/// 10 to the power of 16, 32, 64 and 128.
const LARGE: [f64; 4] = [1e16, 1e32, 1e64, 1e128];
const SMALL: [f64; 4] = [1e-16, 1e-32, 1e-64, 1e-128];

/// Whether [`raise_flags`] can have an effect for a number that was read from a text of
/// this length.
#[inline]
pub(super) fn may_have_flags(value: f64, len: usize) -> bool {
    (value == 0.0 || value.is_infinite()) && len >= "1e-341".len()
}

/// Raises the flags for the numbers in a text that `float()` or `complex()` accepted.
#[cold]
pub(super) fn raise_flags(text: impl Iterator<Item = u32>) {
    let mut number = Number::default();
    let mut last = 0;
    for c in text {
        match u8::try_from(c) {
            Ok(b'_') => {}
            Ok(b'.') => number.in_fraction = true,
            Ok(b'e' | b'E') => number.exponent = Some(0),
            Ok(b'+') if last == b'e' => {}
            Ok(b'-') if last == b'e' => number.is_small = true,
            Ok(c @ b'0'..=b'9') => number.push(c - b'0'),
            // Between the parts of a complex number, or at the end.
            Ok(_) => std::mem::take(&mut number).raise(),
            // Decimal digits of all scripts count.
            Err(_) => match float_from_ucs4(&[c], Literal::Python) {
                Ok(digit) => number.push(digit as u8),
                Err(_) => std::mem::take(&mut number).raise(),
            },
        }
        last = u8::try_from(c).map_or(0, |c| c.to_ascii_lowercase());
    }
    number.raise();
}

/// The parts of a decimal number.
#[derive(Default)]
struct Number {
    /// The first 16 digits, not counting zeros at the start.
    digits: u64,
    /// How many digits there are after these zeros.
    count: i64,
    /// The same without zeros at the end.
    significant: i64,
    /// How many digits there are after the point.
    fraction: i64,
    in_fraction: bool,
    /// The digits of the exponent.
    exponent: Option<i64>,
    /// Whether the exponent is negative.
    is_small: bool,
}

impl Number {
    fn push(&mut self, digit: u8) {
        if let Some(exponent) = &mut self.exponent {
            *exponent = (*exponent * 10 + i64::from(digit)).min(1 << 40);
            return;
        }
        self.fraction += i64::from(self.in_fraction);
        if self.count > 0 || digit > 0 {
            if self.count < 16 {
                self.digits = self.digits * 10 + u64::from(digit);
            }
            self.count += 1;
            if digit > 0 {
                self.significant = self.count;
            }
        }
    }

    fn raise(self) {
        if self.significant == 0 {
            return;
        }
        let exponent = self.exponent.unwrap_or(0);
        let exponent = if self.is_small { -exponent } else { exponent };
        // The number is about `start * 10^power`.
        let used = self.significant.min(16);
        let zeros = self.count.min(16) - used;
        let start = (self.digits / 10u64.pow(zeros as u32)) as f64;
        let power = exponent - self.fraction + self.count - used;
        // Less has no effect, and beyond that there are no computations.
        let limit = if power > 0 { 320 } else { 512 };
        let size = power.unsigned_abs();
        if !(256..limit).contains(&size) {
            return;
        }
        let first = POWERS[(size % 16) as usize];
        let (start, factors) = if power > 0 {
            (start * first, &LARGE)
        } else {
            (start / first, &SMALL)
        };
        let factors = (4..).zip(factors).filter(|(bit, _)| size >> bit & 1 == 1);
        let product = factors.fold(start, |product, (_, factor)| product * factor);
        if power > 0 {
            if (product / TWO_53 * 1e256).is_infinite() {
                fpstatus::raise_overflow();
            }
        } else if product * (TWO_53 * TWO_53 * 1e-256) < f64::MIN_POSITIVE {
            // The factor is there for numbers that are merely subnormal.
            fpstatus::raise_underflow();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::math::fpstatus::FpFlags;

    #[test]
    fn numbers_out_of_range() {
        let flags = |text: &str| {
            fpstatus::clear();
            raise_flags(text.chars().map(u32::from));
            fpstatus::take()
        };
        for text in [
            "4.940656e324",
            "123456789012345678901e310",
            "-1797693134862315708145274237317043567980.7e290 ",
        ] {
            assert_eq!(flags(text), FpFlags::OVERFLOW, "{text}");
        }
        let long = format!("0.{:0400}", 1);
        for text in [
            "1e-341",
            "9e-344",
            "2.34105195100e-340",
            "1E-0511",
            " 1_0.0e-4_50 ",
            "9e-344",
            "9e-345",
            "2.34105195100e-340",
            "\u{661}e-\u{664}\u{665}\u{660}",
            "1+1e-450j",
            "(1e-450-2j)",
            &long,
        ] {
            assert_eq!(flags(text), FpFlags::UNDERFLOW, "{text}");
        }
        // Subnormal numbers and those that are known to be out of range.
        for text in [
            "1e-310",
            "1e-339",
            "9.4496460e-335",
            "1e-512",
            "0.1e-511",
            "1.7e324",
            "1e325",
            "1e99999999999999999999",
            "0e-450",
            "inf",
            "-0.0",
            "1",
        ] {
            assert_eq!(flags(text), FpFlags::NONE, "{text}");
        }
    }
}
