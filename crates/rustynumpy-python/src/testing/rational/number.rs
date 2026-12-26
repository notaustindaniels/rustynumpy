//! Fractions with 32 bits for each of the two numbers.
//!
//! Like in C, calculations go on after an error. The caller looks at the [`Faults`] when
//! everything is done.

use rustynumpy_core::error::ErrorKind;
use rustynumpy_core::{Error, Result};

/// What went wrong in a series of calculations. Only the first problem is reported.
#[derive(Default)]
pub struct Faults(Option<Fault>);

#[derive(Clone, Copy)]
enum Fault {
    Overflow,
    ZeroDivision,
}

impl Faults {
    fn raise(&mut self, fault: Fault) {
        self.0.get_or_insert(fault);
    }

    pub fn overflow(&mut self) {
        self.raise(Fault::Overflow);
    }

    pub fn check(&self) -> Result<()> {
        let (kind, message) = match self.0 {
            None => return Ok(()),
            Some(Fault::Overflow) => (ErrorKind::Overflow, "overflow in rational arithmetic"),
            Some(Fault::ZeroDivision) => (
                ErrorKind::ZeroDivision,
                "zero divide in rational arithmetic",
            ),
        };
        Err(Error::new(kind, message))
    }
}

/// A fraction in lowest terms.
///
/// Arrays can have any bits as elements. Fractions whose denominator is not positive have no
/// meaning, but do no harm either.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Rational {
    pub n: i32,
    /// The denominator less one, so that zeroed memory is the number zero.
    pub less: i32,
}

fn absolute(x: i64, faults: &mut Faults) -> i64 {
    x.checked_abs().unwrap_or_else(|| {
        faults.overflow();
        x
    })
}

pub fn gcd(x: i64, y: i64, faults: &mut Faults) -> i64 {
    let (x, y) = (absolute(x, faults), absolute(y, faults));
    let (mut x, mut y) = (x.max(y), x.min(y));
    while y != 0 {
        (x, y) = (y, x.wrapping_rem(y));
    }
    x
}

pub fn lcm(x: i64, y: i64, faults: &mut Faults) -> i64 {
    if x == 0 || y == 0 {
        return 0;
    }
    let x = x.wrapping_div(gcd(x, y, faults));
    let (multiple, overflow) = x.overflowing_mul(y);
    if overflow {
        faults.overflow();
    }
    absolute(multiple, faults)
}

impl Rational {
    pub fn integer(n: i64, faults: &mut Faults) -> Rational {
        if i32::try_from(n).is_err() {
            faults.overflow();
        }
        Rational {
            n: n as i32,
            less: 0,
        }
    }

    /// `n / d` for any numbers (`make_rational_slow` and `make_rational_fast`).
    pub fn new(n: i64, d: i64, faults: &mut Faults) -> Rational {
        if d == 0 {
            faults.raise(Fault::ZeroDivision);
            return Rational::default();
        }
        let divisor = gcd(n, d, faults);
        let (mut n, mut d) = (n.wrapping_div(divisor), d.wrapping_div(divisor));
        if d < 0 {
            (n, d) = (n.wrapping_neg(), d.wrapping_neg());
        }
        if i32::try_from(n).is_err() || i32::try_from(d).is_err() {
            faults.overflow();
        }
        Rational {
            n: n as i32,
            less: d.wrapping_sub(1) as i32,
        }
    }

    pub fn d(self) -> i64 {
        i64::from(self.less) + 1
    }

    fn parts(self) -> (i64, i64) {
        (self.n.into(), self.d())
    }

    pub fn negative(self, faults: &mut Faults) -> Rational {
        let n = self.n.checked_neg().unwrap_or_else(|| {
            faults.overflow();
            self.n
        });
        Rational { n, ..self }
    }

    pub fn absolute(self, faults: &mut Faults) -> Rational {
        if self.n < 0 {
            self.negative(faults)
        } else {
            self
        }
    }

    // The products are below 2**62, and sums of two of them below 2**63.

    pub fn add(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Rational::new((a * d).wrapping_add(b * c), b * d, faults)
    }

    pub fn subtract(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Rational::new((a * d).wrapping_sub(b * c), b * d, faults)
    }

    pub fn multiply(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Rational::new(a * c, b * d, faults)
    }

    pub fn divide(self, other: Rational, faults: &mut Faults) -> Rational {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        Rational::new(a * d, b * c, faults)
    }

    /// `f(numerator, denominator)` as an integer.
    fn rounded(self, faults: &mut Faults, f: impl FnOnce(i64, i64) -> i64) -> Rational {
        let (n, d) = self.parts();
        if d == 0 {
            faults.raise(Fault::ZeroDivision);
            return Rational::default();
        }
        Rational::integer(f(n, d), faults)
    }

    pub fn floor(self, faults: &mut Faults) -> Rational {
        self.rounded(faults, |n, d| match n >= 0 {
            true => n / d,
            false => -((-n + d - 1) / d),
        })
    }

    pub fn ceil(self, faults: &mut Faults) -> Rational {
        self.negative(faults).floor(faults).negative(faults)
    }

    pub fn trunc(self, faults: &mut Faults) -> Rational {
        self.rounded(faults, |n, d| n / d)
    }

    /// The nearest integer, and that further away from zero if there are two.
    pub fn rint(self, faults: &mut Faults) -> Rational {
        self.rounded(faults, |n, d| {
            (2 * n + if n < 0 { -d } else { d }) / (2 * d)
        })
    }

    pub fn floor_divide(self, other: Rational, faults: &mut Faults) -> Rational {
        self.divide(other, faults).floor(faults)
    }

    pub fn remainder(self, other: Rational, faults: &mut Faults) -> Rational {
        let quotient = self.floor_divide(other, faults);
        self.subtract(other.multiply(quotient, faults), faults)
    }

    pub fn square(self, faults: &mut Faults) -> Rational {
        self.multiply(self, faults)
    }

    pub fn reciprocal(self, faults: &mut Faults) -> Rational {
        let (n, d) = self.parts();
        Rational::new(d, n, faults)
    }

    pub fn sign(self) -> Rational {
        Rational {
            n: self.n.signum(),
            less: 0,
        }
    }

    pub fn is_below(self, other: Rational) -> bool {
        let ((a, b), (c, d)) = (self.parts(), other.parts());
        a * d < c * b
    }

    /// The integer part.
    pub fn to_integer(self, faults: &mut Faults) -> i64 {
        self.trunc(faults).n.into()
    }

    pub fn to_float(self) -> f64 {
        f64::from(self.n) / self.d() as f64
    }

    pub fn is_zero(self) -> bool {
        self.n == 0
    }

    /// Without -1, which stands for an error.
    pub fn hash(self) -> isize {
        let hash = self
            .n
            .wrapping_mul(131071)
            .wrapping_add(self.less.wrapping_mul(524287));
        if hash == -1 { 2 } else { hash as isize }
    }
}

/// Reads an integer after optional white space, like `sscanf` with `%ld`, and returns the rest.
/// Numbers that are too large become the largest there is.
fn read_integer(text: &[u8]) -> Option<(i64, &[u8])> {
    let text = skip_space(text);
    let (is_negative, digits) = match text {
        [b'-', rest @ ..] => (true, rest),
        [b'+', rest @ ..] => (false, rest),
        _ => (false, text),
    };
    let len = digits.iter().take_while(|c| c.is_ascii_digit()).count();
    if len == 0 {
        return None;
    }
    let value = digits[..len].iter().fold(0_i64, |value, digit| {
        let digit = i64::from(digit - b'0');
        let value = value.saturating_mul(10);
        if is_negative {
            value.saturating_sub(digit)
        } else {
            value.saturating_add(digit)
        }
    });
    Some((value, &digits[len..]))
}

fn skip_space(text: &[u8]) -> &[u8] {
    let is_space = |c: &u8| matches!(c, b' ' | b'\t'..=b'\r');
    let len = text.iter().take_while(|c| is_space(c)).count();
    &text[len..]
}

/// Reads `3/4` or `3`. If the text is something else, the error has the part that is to blame.
pub fn parse<'a>(text: &'a [u8], faults: &mut Faults) -> std::result::Result<Rational, &'a [u8]> {
    let (n, rest) = read_integer(text).ok_or(text)?;
    let (number, rest) = match rest {
        [b'/', rest @ ..] => match read_integer(rest) {
            Some((d, rest)) if d > 0 => (Rational::new(n, d, faults), rest),
            _ => return Err(text),
        },
        _ => (Rational::integer(n, faults), rest),
    };
    if skip_space(rest).is_empty() {
        Ok(number)
    } else {
        Err(rest)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const LARGE: i32 = i32::MAX;

    fn number(n: i64, d: i64) -> Rational {
        let mut faults = Faults::default();
        let number = Rational::new(n, d, &mut faults);
        faults.check().unwrap();
        number
    }

    /// The result, unless there was an error.
    fn run<T>(f: impl FnOnce(&mut Faults) -> T) -> std::result::Result<T, ErrorKind> {
        let mut faults = Faults::default();
        let result = f(&mut faults);
        faults
            .check()
            .map(|()| result)
            .map_err(|error| error.kind())
    }

    #[test]
    fn fractions_are_reduced() {
        for ((n, d), expected) in [
            ((6, 4), (3, 1)),
            ((-6, 4), (-3, 1)),
            ((6, -4), (-3, 1)),
            ((-6, -4), (3, 1)),
            ((0, -7), (0, 0)),
            ((i64::MIN / 2, 1 << 62), (-1, 0)),
        ] {
            let Rational { n, less } = number(n, d);
            assert_eq!((n, less), expected);
        }
        assert_eq!(
            run(|f| Rational::new(1, 0, f)),
            Err(ErrorKind::ZeroDivision)
        );
        assert_eq!(
            run(|f| Rational::new(1 << 31, 1, f)),
            Err(ErrorKind::Overflow)
        );
        assert_eq!(
            run(|f| Rational::new(1, 1 << 31, f)),
            Err(ErrorKind::Overflow)
        );
        assert_eq!(
            run(|f| Rational::new(i64::MIN, 3, f)),
            Err(ErrorKind::Overflow)
        );
    }

    #[test]
    fn arithmetic() {
        let (a, b) = (number(1, 2), number(-2, 3));
        assert_eq!(run(|f| a.add(b, f)), Ok(number(-1, 6)));
        assert_eq!(run(|f| a.subtract(b, f)), Ok(number(7, 6)));
        assert_eq!(run(|f| a.multiply(b, f)), Ok(number(-1, 3)));
        assert_eq!(run(|f| a.divide(b, f)), Ok(number(-3, 4)));
        assert_eq!(run(|f| a.floor_divide(b, f)), Ok(number(-1, 1)));
        assert_eq!(run(|f| a.remainder(b, f)), Ok(number(-1, 6)));
        assert_eq!(run(|f| b.reciprocal(f)), Ok(number(-3, 2)));
        assert_eq!(run(|f| b.square(f)), Ok(number(4, 9)));
        assert!(b.is_below(a) && !a.is_below(b) && !a.is_below(a));
        assert_eq!((a.to_float(), b.sign()), (0.5, number(-1, 1)));
        let zero = number(0, 1);
        assert_eq!(run(|f| a.divide(zero, f)), Err(ErrorKind::ZeroDivision));
        assert_eq!(run(|f| zero.reciprocal(f)), Err(ErrorKind::ZeroDivision));
        let large = number(LARGE.into(), 1);
        assert_eq!(run(|f| large.add(large, f)), Err(ErrorKind::Overflow));
        assert_eq!(run(|f| large.multiply(large, f)), Err(ErrorKind::Overflow));
        let lowest = number(i32::MIN.into(), 1);
        assert_eq!(run(|f| lowest.absolute(f)), Err(ErrorKind::Overflow));
    }

    #[test]
    fn rounding() {
        type Round = fn(Rational, &mut Faults) -> Rational;
        let functions: [Round; 4] = [
            Rational::floor,
            Rational::ceil,
            Rational::trunc,
            Rational::rint,
        ];
        for ((n, d), expected) in [
            ((7, 2), [3, 4, 3, 4]),
            ((-7, 2), [-4, -3, -3, -4]),
            ((4, 3), [1, 2, 1, 1]),
            ((-5, 3), [-2, -1, -1, -2]),
            ((4, 1), [4; 4]),
            ((-4, 1), [-4; 4]),
        ] {
            let results = functions.map(|round| run(|f| round(number(n, d), f)).unwrap().n);
            assert_eq!(results, expected, "{n}/{d}");
        }
    }

    #[test]
    fn meaningless_bits_do_no_harm() {
        let odd = [
            Rational { n: 1, less: -1 },
            Rational { n: 0, less: -1 },
            Rational { n: -5, less: -4 },
            Rational {
                n: i32::MIN,
                less: i32::MIN,
            },
            Rational {
                n: i32::MIN,
                less: LARGE,
            },
            Rational {
                n: LARGE,
                less: LARGE,
            },
            Rational::default(),
        ];
        let faults = &mut Faults::default();
        for a in odd {
            for f in [
                Rational::floor,
                Rational::ceil,
                Rational::trunc,
                Rational::rint,
            ] {
                f(a, faults);
            }
            a.reciprocal(faults);
            a.to_integer(faults);
            a.to_float();
            a.hash();
            a.sign();
            for b in odd {
                a.is_below(b);
                for f in [
                    Rational::add,
                    Rational::subtract,
                    Rational::multiply,
                    Rational::divide,
                    Rational::remainder,
                ] {
                    f(a, b, faults);
                }
            }
        }
    }

    #[test]
    fn divisors() {
        assert_eq!(run(|f| gcd(-12, 18, f)), Ok(6));
        assert_eq!(run(|f| gcd(0, -5, f)), Ok(5));
        assert_eq!(run(|f| gcd(i64::MIN, -1, f)), Err(ErrorKind::Overflow));
        assert_eq!(
            run(|f| gcd(i64::MIN, i64::MIN, f)),
            Err(ErrorKind::Overflow)
        );
        assert_eq!(run(|f| lcm(-4, 6, f)), Ok(12));
        assert_eq!(run(|f| lcm(0, 6, f)), Ok(0));
        assert_eq!(run(|f| lcm(i64::MAX, 2, f)), Err(ErrorKind::Overflow));
        assert_eq!(run(|f| lcm(i64::MIN, -1, f)), Err(ErrorKind::Overflow));
    }

    #[test]
    fn literals() {
        let read = |text: &'static str| {
            run(|f| parse(text.as_bytes(), f)).map(|result| result.map_err(<[u8]>::escape_ascii))
        };
        let fine = |text| read(text).unwrap().unwrap();
        for text in ["3/4", " +3/ 4\n", "6/8 "] {
            assert_eq!(fine(text), number(3, 4), "{text}");
        }
        assert_eq!(fine("-3\t"), number(-3, 1));
        let blamed = |text| read(text).unwrap().unwrap_err().to_string();
        assert_eq!(blamed("3/4x"), "x");
        assert_eq!(blamed("3 x"), " x");
        for text in ["", "x", "-", "- 3", "3/", "3/0", "3/-1", "3/x"] {
            assert_eq!(blamed(text), text);
        }
        assert_eq!(
            read("99999999999999999999").unwrap_err(),
            ErrorKind::Overflow
        );
        assert_eq!(
            read("-99999999999999999999").unwrap_err(),
            ErrorKind::Overflow
        );
        assert_eq!(
            read("1/99999999999999999999").unwrap_err(),
            ErrorKind::Overflow
        );
    }
}
