//! How two numbers compare: the operators of C, `npy_half_lt` and its relatives, and the
//! macros for complex numbers in `loops.c.src`.

use crate::element::{Complex, Element, c64, c128, f16};

pub const EQ: u8 = 0;
pub const NE: u8 = 1;
pub const LT: u8 = 2;
pub const LE: u8 = 3;
pub const GT: u8 = 4;
pub const GE: u8 = 5;

/// `x OP y`
#[inline(always)]
pub fn operator<T: PartialOrd, const OP: u8>(x: T, y: T) -> bool {
    match OP {
        EQ => x == y,
        NE => x != y,
        LT => x < y,
        LE => x <= y,
        GT => x > y,
        _ => x >= y,
    }
}

/// A number type with comparisons.
pub trait Ordered: Element {
    /// NumPy's loops forget all floating point errors, because comparisons raise "invalid"
    /// for NaN. Loops for halves and complex numbers do not.
    const CLEARS_FLAGS: bool = false;
    /// Do `<`, `<=`, `>` and `>=` leave the errors that [`Ordered::is_invalid`] describes?
    const SIGNALS: bool = false;
    /// `x OP y`
    fn holds<const OP: u8>(x: Self, y: Self) -> bool;
    /// Does an ordered comparison of these values raise the floating point error "invalid"?
    fn is_invalid(_x: Self, _y: Self) -> bool {
        false
    }
    fn is_nan(self) -> bool {
        false
    }
}

macro_rules! ordered {
    (exact $($t:ident)*) => {$(
        impl Ordered for $t {
            #[inline(always)]
            fn holds<const OP: u8>(x: $t, y: $t) -> bool { operator::<$t, OP>(x, y) }
        }
    )*};
    (float $($t:ident)*) => {$(
        impl Ordered for $t {
            const CLEARS_FLAGS: bool = true;
            #[inline(always)]
            fn holds<const OP: u8>(x: $t, y: $t) -> bool { operator::<$t, OP>(x, y) }
            #[inline(always)]
            fn is_nan(self) -> bool { <$t>::is_nan(self) }
        }
    )*};
}
ordered!(exact bool i8 u8 i16 u16 i32 u32 i64 u64);
ordered!(float f32 f64);

/// An integer that is ordered like the number, with one zero.
#[inline(always)]
fn half_key(x: f16) -> i16 {
    let bits = x.to_bits() as i16;
    let magnitude = bits & 0x7fff;
    if bits < 0 { -magnitude } else { magnitude }
}
impl Ordered for f16 {
    #[inline(always)]
    fn holds<const OP: u8>(x: f16, y: f16) -> bool {
        let nan = Ordered::is_nan(x) | Ordered::is_nan(y);
        let holds = operator::<i16, OP>(half_key(x), half_key(y));
        if OP == NE { holds | nan } else { holds & !nan }
    }
    #[inline(always)]
    fn is_nan(self) -> bool {
        self.to_bits() & 0x7fff > 0x7c00
    }
}

macro_rules! complex {
    ($($c:ident $t:ident)*) => {$(
        impl Ordered for $c {
            const SIGNALS: bool = true;
            #[inline(always)]
            fn holds<const OP: u8>(x: $c, y: $c) -> bool {
                // The real parts decide, unless they are equal or an imaginary part is NaN.
                let real = |first: bool| first & !x.im.is_nan() & !y.im.is_nan();
                let imag = (x.re == y.re) & operator::<$t, OP>(x.im, y.im);
                match OP {
                    EQ => (x.re == y.re) & (x.im == y.im),
                    NE => (x.re != y.re) | (x.im != y.im),
                    LT | LE => real(x.re < y.re) | imag,
                    _ => real(x.re > y.re) | imag,
                }
            }
            #[inline(always)]
            fn is_invalid(x: $c, y: $c) -> bool {
                // The imaginary parts are compared only if the real parts are equal.
                let imag = (x.re == y.re) & (x.im.is_nan() | y.im.is_nan());
                x.re.is_nan() | y.re.is_nan() | imag
            }
            #[inline(always)]
            fn is_nan(self) -> bool { self.re.is_nan() | self.im.is_nan() }
        }
    )*};
}
complex!(c64 f32 c128 f64);

/// `x OP y` of the exact values.
#[inline(always)]
pub fn signed_unsigned<const OP: u8>(x: i64, y: u64) -> bool {
    if x < 0 { operator::<i64, OP>(x, 0) } else { operator::<u64, OP>(x as u64, y) }
}

/// Is `x` the larger number of the two, or a NaN? Of equal numbers it is the first one, as
/// for all below.
#[inline(always)]
pub fn wins_maximum<T: Ordered>(x: T, y: T) -> bool {
    x.is_nan() | T::holds::<GE>(x, y)
}
#[inline(always)]
pub fn wins_minimum<T: Ordered>(x: T, y: T) -> bool {
    x.is_nan() | T::holds::<LE>(x, y)
}
/// Is `x` the larger number? A NaN wins only if both are.
#[inline(always)]
pub fn wins_fmax<T: Ordered>(x: T, y: T) -> bool {
    y.is_nan() | T::holds::<GE>(x, y)
}
#[inline(always)]
pub fn wins_fmin<T: Ordered>(x: T, y: T) -> bool {
    y.is_nan() | T::holds::<LE>(x, y)
}

#[inline(always)]
pub fn maximum<T: Ordered>(x: T, y: T) -> T {
    if wins_maximum(x, y) { x } else { y }
}
#[inline(always)]
pub fn minimum<T: Ordered>(x: T, y: T) -> T {
    if wins_minimum(x, y) { x } else { y }
}
#[inline(always)]
pub fn fmax<T: Ordered>(x: T, y: T) -> T {
    if wins_fmax(x, y) { x } else { y }
}
#[inline(always)]
pub fn fmin<T: Ordered>(x: T, y: T) -> T {
    if wins_fmin(x, y) { x } else { y }
}

/// Lexicographic comparison that does not look for NaN (`PyArray_CLT`, `PyArray_CGT`).
#[inline(always)]
pub fn plain_less<T: PartialOrd>(x: Complex<T>, y: Complex<T>) -> bool {
    ((x.re == y.re) & (x.im < y.im)) | (x.re < y.re)
}
