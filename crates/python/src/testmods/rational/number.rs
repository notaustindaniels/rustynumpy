//! Fractions of 32 bit integers: the arithmetic of `_core/src/umath/_rational_tests.c`.
//!
//! NumPy reports errors through Python's error indicator and goes on. Here every function gets a
//! [`Faults`], which keeps the first error. Two of NumPy's checks for overflow depend on signed
//! overflow, which C does not define, and compilers remove them; [`Rational::abs`], [`gcd`] and
//! [`lcm`] wrap around without an error like the library that is distributed.

use std::cmp::Ordering;
use std::fmt;

use rustynumpy_core::error::{Error, ErrorKind, Result};

/// The first error of a calculation.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Faults(Option<Fault>);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Fault {
    Overflow,
    ZeroDivide,
}

impl Faults {
    fn overflow(&mut self) {
        self.0.get_or_insert(Fault::Overflow);
    }
    fn zero_divide(&mut self) {
        self.0.get_or_insert(Fault::ZeroDivide);
    }
    /// The first error, if there was one.
    pub fn check(self) -> Result<()> {
        let (kind, text) = match self.0 {
            None => return Ok(()),
            Some(Fault::Overflow) => (ErrorKind::Overflow, "overflow in rational arithmetic"),
            Some(Fault::ZeroDivide) => {
                (ErrorKind::ZeroDivision, "zero divide in rational arithmetic")
            }
        };
        Err(Error::new(kind, text))
    }
    /// Note an overflow if a smaller integer type cannot hold `value`.
    pub fn check_fits<T: TryFrom<i32>>(&mut self, value: i32) {
        if T::try_from(value).is_err() {
            self.overflow();
        }
    }
    /// Quotient that is rounded towards zero. Memory that was no fraction can have a denominator
    /// of zero, for which NumPy crashes.
    fn quotient(&mut self, a: i64, b: i64) -> i64 {
        if b == 0 {
            self.zero_divide();
            return 0;
        }
        a.wrapping_div(b)
    }
}

/// The greatest common divisor of the absolute values.
pub fn gcd(x: i64, y: i64) -> i64 {
    let (mut x, mut y) = (x.wrapping_abs(), y.wrapping_abs());
    if x < y {
        (x, y) = (y, x);
    }
    while y != 0 {
        (x, y) = (y, x.wrapping_rem(y));
    }
    x
}

/// The least common multiple, or 0 if one of the numbers is 0.
pub fn lcm(x: i64, y: i64) -> i64 {
    if x == 0 || y == 0 {
        return 0;
    }
    x.wrapping_div(gcd(x, y)).wrapping_mul(y).wrapping_abs()
}

/// A fraction in lowest terms.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct Rational {
    /// The numerator.
    pub n: i32,
    /// The denominator minus one, so that zeroed memory is the number zero.
    pub less: i32,
}

impl Rational {
    pub fn denominator(self) -> i32 {
        self.less.wrapping_add(1)
    }
    fn wide(self) -> (i64, i64) {
        (self.n.into(), self.denominator().into())
    }

    /// A whole number (`make_rational_int`).
    pub fn from_int(n: i64, faults: &mut Faults) -> Rational {
        if i32::try_from(n).is_err() {
            faults.overflow();
        }
        Rational { n: n as i32, less: 0 }
    }
    /// `n / d` (`make_rational_slow`).
    pub fn new(n: i64, d: i64, faults: &mut Faults) -> Rational {
        if d == 0 {
            faults.zero_divide();
            return Rational::default();
        }
        let g = gcd(n, d);
        let (n, d) = (n.wrapping_div(g), d.wrapping_div(g));
        let (Ok(mut small), Ok(mut below)) = (i32::try_from(n), i32::try_from(d)) else {
            faults.overflow();
            return Rational { n: n as i32, less: 0 };
        };
        if below <= 0 {
            below = below.wrapping_neg();
            small = negative(small, faults);
        }
        Rational { n: small, less: below.wrapping_sub(1) }
    }
    /// `n / d` for a positive `d` (`make_rational_fast`).
    fn positive(n: i64, d: i64, faults: &mut Faults) -> Rational {
        let g = gcd(n, d);
        let (n, d) = (faults.quotient(n, g), faults.quotient(d, g));
        let r = Rational { n: n as i32, less: d.wrapping_sub(1) as i32 };
        if i64::from(r.n) != n || i64::from(r.denominator()) != d {
            faults.overflow();
        }
        r
    }

    pub fn neg(self, faults: &mut Faults) -> Rational {
        Rational { n: negative(self.n, faults), less: self.less }
    }
    pub fn add(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((n, d), (m, e)) = (self.wide(), other.wide());
        Rational::positive((n * e).wrapping_add(d * m), d * e, faults)
    }
    pub fn sub(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((n, d), (m, e)) = (self.wide(), other.wide());
        Rational::positive((n * e).wrapping_sub(d * m), d * e, faults)
    }
    pub fn mul(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((n, d), (m, e)) = (self.wide(), other.wide());
        Rational::positive(n * m, d * e, faults)
    }
    pub fn div(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((n, d), (m, e)) = (self.wide(), other.wide());
        Rational::new(n * e, d * m, faults)
    }
    /// `self // other`
    pub fn floor_div(self, other: Rational, faults: &mut Faults) -> Rational {
        let whole = self.div(other, faults).floor(faults);
        Rational::from_int(whole, faults)
    }
    /// `self % other`
    pub fn rem(self, other: Rational, faults: &mut Faults) -> Rational {
        let whole = self.floor_div(other, faults);
        let product = other.mul(whole, faults);
        self.sub(product, faults)
    }
    pub fn abs(self) -> Rational {
        Rational { n: self.n.wrapping_abs(), less: self.less }
    }
    pub fn floor(self, faults: &mut Faults) -> i64 {
        let (n, d) = self.wide();
        if n >= 0 { faults.quotient(n, d) } else { -faults.quotient(-n + d - 1, d) }
    }
    pub fn ceil(self, faults: &mut Faults) -> i64 {
        -self.neg(faults).floor(faults)
    }
    /// The nearest whole number, for halves the one further away from zero.
    pub fn rint(self, faults: &mut Faults) -> i64 {
        let d = self.denominator();
        let half = if self.n < 0 { d.wrapping_neg() } else { d };
        faults.quotient(2 * i64::from(self.n) + i64::from(half), 2 * i64::from(d))
    }
    /// `int(self)`: rounded towards zero.
    pub fn trunc(self, faults: &mut Faults) -> i32 {
        let (n, d) = self.wide();
        faults.quotient(n, d) as i32
    }
    pub fn sign(self) -> i64 {
        self.n.signum().into()
    }
    /// `1 / self`
    pub fn reciprocal(self, faults: &mut Faults) -> Rational {
        if self.n == 0 {
            faults.zero_divide();
            return Rational::default();
        }
        let (mut n, mut d) = (self.denominator(), self.n);
        if d <= 0 {
            (d, n) = (negative(d, faults), n.wrapping_neg());
        }
        Rational { n, less: d.wrapping_sub(1) }
    }
    pub fn to_f64(self) -> f64 {
        f64::from(self.n) / f64::from(self.denominator())
    }
    pub fn is_true(self) -> bool {
        self.n != 0
    }
}

fn negative(n: i32, faults: &mut Faults) -> i32 {
    n.checked_neg().unwrap_or_else(|| {
        faults.overflow();
        n
    })
}

impl PartialOrd for Rational {
    fn partial_cmp(&self, other: &Rational) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
/// The parts of a fraction are unique, so that this agrees with `==`.
impl Ord for Rational {
    fn cmp(&self, other: &Rational) -> Ordering {
        let ((n, d), (m, e)) = (self.wide(), other.wide());
        (n * e).cmp(&(m * d))
    }
}

/// `1/2`
impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.denominator() {
            1 => write!(f, "{}", self.n),
            d => write!(f, "{}/{d}", self.n),
        }
    }
}
