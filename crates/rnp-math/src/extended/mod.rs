//! The native C long double on x86-64 SysV and Linux AArch64.
//!
//! The memory representation is the platform ABI. Bit operations in Rust
//! use an implicit leading one on both platforms, making the positive
//! finite bit patterns successive integers even across binades.

mod abi;

use crate::libm::CMath;
use crate::{Complex, Float, fpstatus};
use core::cmp::Ordering;
use core::ffi::CStr;
use core::iter::{Product, Sum};
use core::{fmt, ops};

#[cfg(target_arch = "x86_64")]
const F: u32 = 63;
#[cfg(target_arch = "aarch64")]
const F: u32 = 112;
const BIAS: i32 = 16383;
const SIGN: u128 = 1 << (F + 15);
const INF: u128 = 0x7fff << F;
const FRACTION: u128 = (1 << F) - 1;

/// Only the first ten bytes participate in x87 arithmetic. Keep the other
/// six as explicit storage so byte swapping can preserve all 16 bytes.
/// An x87 result is always stored into an initialized destination.
#[cfg(target_arch = "x86_64")]
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct LongDouble {
    mantissa: u64,
    sign_exp: u16,
    padding: [u8; 6],
}

/// IEEE binary128, in native byte order.
#[cfg(target_arch = "aarch64")]
#[derive(Clone, Copy)]
#[repr(C, align(16))]
pub struct LongDouble(u128);

pub type CLongDouble = Complex<LongDouble>;

impl LongDouble {
    pub const FRACTION_BITS: u32 = F;
    pub const DECIMAL_DIGITS: usize = if F == 63 { 18 } else { 33 };
    pub const MIN_EXP: i32 = 1 - BIAS;
    pub const MAX_EXP: i32 = BIAS + 1;

    /// Physical storage including the x87 integer bit and unused bytes.
    pub const fn to_ne_bytes(self) -> [u8; 16] {
        // SAFETY: both representations have 16 initialized bytes and no
        // implicit padding. All bit patterns can be stored in u8.
        unsafe { core::mem::transmute(self) }
    }

    pub const fn from_ne_bytes(bytes: [u8; 16]) -> Self {
        // SAFETY: the fields are integers and byte arrays.
        unsafe { core::mem::transmute(bytes) }
    }

    pub fn swap_storage(self) -> Self {
        let mut bytes = self.to_ne_bytes();
        bytes.reverse();
        Self::from_ne_bytes(bytes)
    }

    /// An IEEE-style encoding without the explicit integer bit of x87.
    pub const fn to_bits(self) -> u128 {
        #[cfg(target_arch = "x86_64")]
        {
            ((self.sign_exp as u128) << F) | (self.mantissa as u128 & FRACTION)
        }
        #[cfg(target_arch = "aarch64")]
        {
            self.0
        }
    }

    /// Inverse of to_bits for canonical encodings.
    pub const fn from_bits(bits: u128) -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            let sign_exp = (bits >> F) as u16;
            let integer = if sign_exp & 0x7fff == 0 { 0 } else { 1 << 63 };
            Self {
                mantissa: (bits & FRACTION) as u64 | integer,
                sign_exp,
                padding: [0; 6],
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Self(bits)
        }
    }

    const fn power(exponent: i32) -> Self {
        Self::from_bits(((exponent + BIAS) as u128) << F)
    }
    const fn constant(exponent: i32, x87: u128, quad: u128) -> Self {
        Self::from_bits(Self::power(exponent).to_bits() | if F == 63 { x87 } else { quad })
    }

    pub fn from_u64(x: u64) -> Self {
        if x == 0 {
            return Self::ZERO;
        }
        let exponent = x.ilog2();
        Self::from_bits(
            Self::power(exponent as i32).to_bits() | (u128::from(x) << (F - exponent)) & FRACTION,
        )
    }

    /// Truncate without a detour through binary64. The result covers all
    /// of NumPy's signed and unsigned integer types.
    pub fn integer(self) -> Option<i128> {
        let bits = self.to_bits();
        let e = ((bits >> F) & 0x7fff) as i32 - BIAS;
        if e < 0 {
            return Some(0);
        }
        if e > 63 {
            return None;
        }
        let n = (((1 << F) | (bits & FRACTION)) >> (F - e as u32)) as i128;
        Some(if bits & SIGN != 0 { -n } else { n })
    }

    /// C number parsing, including the number of consumed bytes.
    pub fn parse_prefix(text: &CStr) -> (Self, usize) {
        abi::parse(text)
    }

    fn magnitude(self) -> u128 {
        self.to_bits() & !SIGN
    }
}

impl Default for LongDouble {
    fn default() -> Self {
        Self::ZERO
    }
}

impl PartialEq for LongDouble {
    fn eq(&self, other: &Self) -> bool {
        !self.is_nan()
            && (self.to_bits() == other.to_bits() || self.magnitude() | other.magnitude() == 0)
    }
}
impl PartialOrd for LongDouble {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        if self.is_nan() || other.is_nan() {
            return None;
        }
        let ordered = |value: Self| {
            if value.is_sign_negative() {
                SIGN - value.magnitude()
            } else {
                SIGN + value.magnitude()
            }
        };
        Some(ordered(*self).cmp(&ordered(*other)))
    }
}

impl fmt::Display for LongDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = f.precision().unwrap_or(Self::DECIMAL_DIGITS + 3).min(16384);
        f.write_str(&abi::print(*self, digits as i32, false))
    }
}
impl fmt::Debug for LongDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let text = abi::print(*self, (Self::DECIMAL_DIGITS + 3) as i32, false);
        f.write_str(&text)?;
        if self.is_finite() && !text.contains(['.', 'e']) {
            f.write_str(".0")?
        }
        Ok(())
    }
}
impl fmt::LowerExp for LongDouble {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let digits = f.precision().unwrap_or(Self::DECIMAL_DIGITS + 2).min(16384);
        f.write_str(&abi::print(*self, digits as i32, true))
    }
}

macro_rules! arithmetic {
    ($trait:ident,$name:ident,$assign:ident,$update:ident) => {
        impl ops::$trait for LongDouble {
            type Output = Self;
            #[inline]
            fn $name(self, rhs: Self) -> Self {
                abi::$name(self, rhs)
            }
        }
        impl ops::$assign for LongDouble {
            #[inline]
            fn $update(&mut self, rhs: Self) {
                *self = abi::$name(*self, rhs);
            }
        }
    };
}

arithmetic!(Add, add, AddAssign, add_assign);
arithmetic!(Sub, sub, SubAssign, sub_assign);
arithmetic!(Mul, mul, MulAssign, mul_assign);
arithmetic!(Div, div, DivAssign, div_assign);

impl ops::Rem for LongDouble {
    type Output = Self;
    fn rem(self, rhs: Self) -> Self {
        self.c_fmod(rhs)
    }
}
impl ops::Neg for LongDouble {
    type Output = Self;
    fn neg(self) -> Self {
        Self::from_bits(self.to_bits() ^ SIGN)
    }
}
impl Sum for LongDouble {
    fn sum<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ZERO, ops::Add::add)
    }
}
impl Product for LongDouble {
    fn product<I: Iterator<Item = Self>>(iter: I) -> Self {
        iter.fold(Self::ONE, ops::Mul::mul)
    }
}

macro_rules! unary {
    ($($name:ident=$func:ident),* $(,)?)=>{$(
        #[inline] fn $name(self)->Self {
            unsafe extern "C" {fn $func();}
            // SAFETY: the symbol has the long double (long double) signature.
            unsafe {abi::real($func as *const (),self,Self::ZERO,Self::ZERO)}
        }
    )*}
}
macro_rules! binary {
    ($($name:ident=$func:ident),* $(,)?)=>{$(
        #[inline] fn $name(self,rhs:Self)->Self {
            unsafe extern "C" {fn $func();}
            // SAFETY: the symbol is a binary long double function.
            unsafe {abi::real($func as *const (),self,rhs,Self::ZERO)}
        }
    )*}
}
macro_rules! complex {
    ($($name:ident=$func:ident),* $(,)?)=>{$(
        #[inline] fn $name(x:CLongDouble)->CLongDouble {
            unsafe extern "C" {fn $func();}
            // SAFETY: unary C99 long double complex function.
            unsafe {abi::complex($func as *const (),x,CLongDouble::default())}
        }
    )*}
}

impl CMath for LongDouble {
    const SIGNIFICAND_BITS: u32 = F;
    const EXPONENT_BIAS: i32 = BIAS;
    fn opaque(self) -> Self {
        core::hint::black_box(self)
    }
    fn raw_bits(self) -> u128 {
        self.to_bits()
    }
    fn from_raw_bits(bits: u128) -> Self {
        Self::from_bits(bits)
    }

    unary!(
        c_sin = sinl,
        c_cos = cosl,
        c_tan = tanl,
        c_asin = asinl,
        c_acos = acosl,
        c_atan = atanl,
        c_sinh = sinhl,
        c_cosh = coshl,
        c_tanh = tanhl,
        c_asinh = asinhl,
        c_acosh = acoshl,
        c_atanh = atanhl,
        c_exp = expl,
        c_exp2 = exp2l,
        c_expm1 = expm1l,
        c_log10 = log10l,
        c_log1p = log1pl,
        c_cbrt = cbrtl,
        c_log = logl,
        c_log2 = log2l
    );
    binary!(
        c_atan2 = atan2l,
        c_nextafter = nextafterl,
        c_pow = powl,
        c_fmod = fmodl,
        c_hypot = hypotl
    );
    complex!(
        c_cacos = cacosl,
        c_cacosh = cacoshl,
        c_casin = casinl,
        c_casinh = casinhl,
        c_catan = catanl,
        c_catanh = catanhl,
        c_ccos = ccosl,
        c_ccosh = ccoshl,
        c_cexp = cexpl,
        c_clog = clogl,
        c_csin = csinl,
        c_csinh = csinhl,
        c_csqrt = csqrtl,
        c_ctan = ctanl,
        c_ctanh = ctanhl
    );
    fn c_cpow(z: CLongDouble, w: CLongDouble) -> CLongDouble {
        unsafe extern "C" {
            fn cpowl();
        }
        // SAFETY: cpowl takes two complex operands by value.
        unsafe { abi::complex(cpowl as *const (), z, w) }
    }
}

impl Float for LongDouble {
    const ZERO: Self = Self::from_bits(0);
    const ONE: Self = Self::power(0);
    const TWO: Self = Self::power(1);
    const HALF: Self = Self::power(-1);
    const EPSILON: Self = Self::power(-(F as i32));
    const MIN_POSITIVE: Self = Self::power(1 - BIAS);
    const MAX: Self = Self::from_bits(INF - 1);
    const INFINITY: Self = Self::from_bits(INF);
    const NEG_INFINITY: Self = Self::from_bits(INF | SIGN);
    const NAN: Self = Self::from_bits(INF | (1 << (F - 1)));
    const PI: Self = Self::constant(1, 0x490fdaa22168c235, 0x921fb54442d18469898cc51701b8);
    const LN_2: Self = Self::constant(-1, 0x317217f7d1cf79ac, 0x62e42fefa39ef35793c7673007e6);
    const LN_10: Self = Self::constant(1, 0x135d8dddaaa8ac17, 0x26bb1bbb5551582dd4adac5705a6);
    const MANTISSA_DIGITS: u32 = F + 1;

    fn from_f64(x: f64) -> Self {
        let bits = x.to_bits();
        let frac = bits & ((1 << 52) - 1);
        let exp = (bits >> 52) & 0x7ff;
        let sign = u128::from(bits >> 63) << (F + 15);
        let mag = match exp {
            0 if frac == 0 => 0,
            0 => {
                let leading = frac.ilog2();
                Self::power(leading as i32 - 1074).to_bits()
                    | (u128::from(frac) << (F - leading)) & FRACTION
            }
            0x7ff => {
                if frac != 0 && frac >> 51 == 0 {
                    fpstatus::raise_invalid();
                }
                INF | (u128::from(frac) << (F - 52)) | (u128::from(frac != 0) << (F - 1))
            }
            _ => Self::power(exp as i32 - 1023).to_bits() | (u128::from(frac) << (F - 52)),
        };
        Self::from_bits(sign | mag)
    }
    fn to_f64(self) -> f64 {
        abi::to_f64(self)
    }
    fn from_f32(x: f32) -> Self {
        Self::from_f64(f64::from(x))
    }
    fn to_f32(self) -> f32 {
        abi::to_f32(self)
    }
    fn from_usize(x: usize) -> Self {
        Self::from_u64(x as u64)
    }
    fn from_i64(x: i64) -> Self {
        let result = Self::from_u64(x.unsigned_abs());
        if x < 0 { -result } else { result }
    }
    fn abs(self) -> Self {
        Self::from_bits(self.magnitude())
    }
    unary!(
        sqrt = sqrtl,
        cbrt = cbrtl,
        sin = sinl,
        cos = cosl,
        tan = tanl,
        asin = asinl,
        acos = acosl,
        atan = atanl,
        sinh = sinhl,
        cosh = coshl,
        tanh = tanhl,
        asinh = asinhl,
        acosh = acoshl,
        atanh = atanhl,
        exp = expl,
        exp2 = exp2l,
        exp_m1 = expm1l,
        ln = logl,
        ln_1p = log1pl,
        log2 = log2l,
        log10 = log10l,
        floor = floorl,
        ceil = ceill,
        trunc = truncl,
        rint = rintl
    );
    binary!(
        hypot = hypotl,
        atan2 = atan2l,
        powf = powl,
        max = fmaxl,
        min = fminl
    );
    fn sin_cos(self) -> (Self, Self) {
        (self.sin(), self.cos())
    }
    fn powi(self, e: i32) -> Self {
        self.powf(Self::from_i64(i64::from(e)))
    }
    fn copysign(self, sign: Self) -> Self {
        Self::from_bits(self.magnitude() | (sign.to_bits() & SIGN))
    }
    fn mul_add(self, a: Self, b: Self) -> Self {
        unsafe extern "C" {
            fn fmal();
        }
        // SAFETY: fmal takes three real long doubles.
        unsafe { abi::real(fmal as *const (), self, a, b) }
    }
    fn is_nan(self) -> bool {
        self.magnitude() > INF
    }
    fn is_infinite(self) -> bool {
        self.magnitude() == INF
    }
    fn is_finite(self) -> bool {
        self.magnitude() < INF
    }
    fn is_sign_negative(self) -> bool {
        self.to_bits() & SIGN != 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cmath, real};

    #[test]
    fn extended_exceptions() {
        use crate::fpstatus::{self, FpFlags};
        type L = LongDouble;
        fpstatus::clear();
        assert!((L::ONE / L::ZERO).is_infinite());
        assert_eq!(fpstatus::take(), FpFlags::DIVIDE_BY_ZERO);
        assert!((L::ZERO / L::ZERO).is_nan());
        assert_eq!(fpstatus::take(), FpFlags::INVALID);
        assert!((L::MAX * L::TWO).is_infinite());
        assert_eq!(fpstatus::take(), FpFlags::OVERFLOW);
        assert!(L::MAX.to_f64().is_infinite());
        assert_eq!(fpstatus::take(), FpFlags::OVERFLOW);
        assert!(L::MAX.to_f32().is_infinite());
        assert_eq!(fpstatus::take(), FpFlags::OVERFLOW);
        assert_eq!(L::from_bits(1) / L::TWO, L::ZERO);
        assert_eq!(fpstatus::take(), FpFlags::UNDERFLOW);
    }

    #[test]
    fn native_precision() {
        type L = LongDouble;
        assert_eq!(
            (size_of::<L>(), align_of::<L>(), size_of::<CLongDouble>()),
            (16, 16, 32)
        );
        assert_eq!(real::nextafter(L::ONE, L::TWO) - L::ONE, L::EPSILON);
        assert_eq!((L::ONE + L::EPSILON) - L::ONE, L::EPSILON);
        assert_eq!(L::TWO / L::HALF, L::from_i64(4));
        assert_eq!(L::from_u64(u64::MAX).integer(), Some(u64::MAX as i128));
        assert_eq!(L::from_i64(i64::MIN).integer(), Some(i64::MIN as i128));
        let (big, n) = L::parse_prefix(c"1.25e4000!");
        assert_eq!(n, 9);
        assert!(big.is_finite() && big > L::from_f64(f64::MAX));
        assert_eq!(real::frexp(L::power(5000)), (L::HALF, 5001));
        assert_eq!(L::from_f64(f64::from_bits(1)).to_f64().to_bits(), 1);
        assert_eq!(L::from_f64(-3.5).to_f32(), -3.5);
        assert_eq!(L::from_i64(3).mul_add(L::TWO, -L::ONE), L::from_i64(5));
        assert_eq!(
            cmath::sqrt(Complex::new(-L::ONE, L::ZERO)),
            Complex::new(L::ZERO, L::ONE)
        );
        assert_eq!(L::from_bits(1).to_bits(), 1);
        assert_eq!(L::MAX.to_bits() + 1, L::INFINITY.to_bits());
        assert!(L::PI.to_string().starts_with("3.141592653589793238"));
        assert_eq!(L::from_f64(0.5).ln(), -L::LN_2);
        assert_eq!(L::HALF.sin().to_f64(), 0.5f64.sin());
    }
}
