//! Python integers: `i64` as long as the value fits, [`BigInt`] beyond.

use std::cmp::Ordering;
use std::fmt;

use num_bigint::BigInt;
use num_traits::ToPrimitive;

use crate::error::{Error, Result};

/// An integer of any size.
///
/// The representation is normalised (values that fit an `i64` are stored as
/// one), so `==` and `Hash` compare values.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct PyInt(Repr);

#[derive(Clone, PartialEq, Eq, Hash)]
enum Repr {
    Small(i64),
    /// Outside of the range of `i64`.
    Big(Box<BigInt>),
}

impl PyInt {
    /// The value, if it fits an `i64`.
    #[inline]
    pub fn as_i64(&self) -> Option<i64> {
        match &self.0 {
            Repr::Small(v) => Some(*v),
            Repr::Big(_) => None,
        }
    }
    /// The value, if it fits a `u64`.
    pub fn as_u64(&self) -> Option<u64> {
        match &self.0 {
            Repr::Small(v) => u64::try_from(*v).ok(),
            Repr::Big(b) => b.to_u64(),
        }
    }
    pub fn to_bigint(&self) -> BigInt {
        match &self.0 {
            Repr::Small(v) => BigInt::from(*v),
            Repr::Big(b) => (**b).clone(),
        }
    }
    pub fn is_negative(&self) -> bool {
        match &self.0 {
            Repr::Small(v) => *v < 0,
            Repr::Big(b) => b.sign() == num_bigint::Sign::Minus,
        }
    }
    pub fn is_zero(&self) -> bool {
        self.0 == Repr::Small(0)
    }
    /// `float(self)`, rounded to nearest even.
    pub fn to_f64(&self) -> Result<f64> {
        match &self.0 {
            Repr::Small(v) => Ok(*v as f64),
            Repr::Big(b) => {
                big_to_f64(b).ok_or_else(|| Error::overflow("int too large to convert to float"))
            }
        }
    }
    /// Compare with a fixed-size integer.
    pub fn cmp_i64(&self, other: i64) -> Ordering {
        match &self.0 {
            Repr::Small(v) => v.cmp(&other),
            Repr::Big(_) if self.is_negative() => Ordering::Less,
            Repr::Big(_) => Ordering::Greater,
        }
    }
    /// Compare with a fixed-size unsigned integer.
    pub fn cmp_u64(&self, other: u64) -> Ordering {
        match self.as_u64() {
            Some(v) => v.cmp(&other),
            None if self.is_negative() => Ordering::Less,
            None => Ordering::Greater,
        }
    }
}

/// `num-bigint` truncates; Python rounds to nearest, ties to even. `None` if the
/// result is not finite.
fn big_to_f64(b: &BigInt) -> Option<f64> {
    let mag = b.magnitude();
    let shift = mag.bits().saturating_sub(64);
    if shift > 960 {
        return None; // at least 2**1024
    }
    let mut top = (mag >> shift).to_u64()?;
    // Keep a sticky bit, so that the conversion below rounds once and correctly.
    if shift > 0 && mag.trailing_zeros().is_some_and(|z| z < shift) {
        top |= 1;
    }
    let v = top as f64 * f64::from_bits((1023 + shift) << 52);
    let v = if b.sign() == num_bigint::Sign::Minus { -v } else { v };
    v.is_finite().then_some(v)
}

impl From<BigInt> for PyInt {
    fn from(v: BigInt) -> PyInt {
        match v.to_i64() {
            Some(small) => PyInt(Repr::Small(small)),
            None => PyInt(Repr::Big(Box::new(v))),
        }
    }
}
macro_rules! from_small {
    ($($t:ty),*) => {$(
        impl From<$t> for PyInt {
            #[inline]
            fn from(v: $t) -> PyInt { PyInt(Repr::Small(v as i64)) }
        }
    )*};
}
from_small!(i8, u8, i16, u16, i32, u32, i64, isize);
macro_rules! from_large {
    ($($t:ty),*) => {$(
        impl From<$t> for PyInt {
            #[inline]
            fn from(v: $t) -> PyInt {
                match i64::try_from(v) {
                    Ok(small) => PyInt(Repr::Small(small)),
                    Err(_) => PyInt(Repr::Big(Box::new(BigInt::from(v)))),
                }
            }
        }
    )*};
}
from_large!(u64, usize, i128, u128);

/// Decimal digits, like Python's `str`.
impl fmt::Display for PyInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.0 {
            Repr::Small(v) => fmt::Display::fmt(v, f),
            Repr::Big(b) => fmt::Display::fmt(b, f),
        }
    }
}
impl fmt::Debug for PyInt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(self, f)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn values_are_normalised() {
        assert_eq!(PyInt::from(BigInt::from(5)), PyInt::from(5i32));
        assert_eq!(PyInt::from(5u64), PyInt::from(5usize));
        let big = PyInt::from(u64::MAX);
        assert_eq!((big.as_i64(), big.as_u64()), (None, Some(u64::MAX)));
        assert_eq!(big.cmp_i64(i64::MAX), Ordering::Greater);
        assert_eq!(big.cmp_u64(u64::MAX), Ordering::Equal);
        assert_eq!(PyInt::from(i128::MIN).cmp_u64(0), Ordering::Less);
        assert_eq!(PyInt::from(-1).cmp_u64(0), Ordering::Less);
        assert_eq!(big.to_string(), "18446744073709551615");
    }

    #[test]
    fn conversion_to_float_rounds_to_even() {
        let p = |k: u32| BigInt::from(1) << k;
        let f = |b: BigInt| PyInt::from(b).to_f64().unwrap();
        let two_to = |n: u32| (1u128 << n) as f64;
        assert_eq!(f(p(100) + 1), two_to(100));
        // Ties go to the even neighbour, unless a lower bit is set.
        assert_eq!(f(p(100) + p(47)), two_to(100));
        assert_eq!(f(p(100) + p(47) + 1), two_to(100) + two_to(48));
        assert_eq!(f(-(p(100) + p(48) + p(47))), -(two_to(100) + two_to(49)));
        assert_eq!(f(p(1024) - p(971)), f64::MAX);
        let e = PyInt::from(p(1024) - 1).to_f64().unwrap_err();
        assert_eq!(e.message(), "int too large to convert to float");
        assert!(PyInt::from(p(5000)).to_f64().is_err());
    }
}
