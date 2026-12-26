//! Complex numbers with NumPy's arithmetic semantics.
//!
//! Layout matches C's `_Complex`, NumPy's `npy_cfloat`/`npy_cdouble` and Python's
//! `Py_complex`. Multiplication is the textbook formula and division is Smith's
//! algorithm, exactly as in NumPy's `loops`, so results agree bit for bit. Ufunc loops
//! should use the functions in [`crate::cmath`], which take care of the floating point
//! exception flags too.

use crate::float::Float;
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

#[derive(Clone, Copy, PartialEq, Default, Debug)]
#[repr(C)]
pub struct Complex<T> {
    pub re: T,
    pub im: T,
}

/// NumPy's `complex64`.
#[allow(non_camel_case_types)]
pub type c64 = Complex<f32>;
/// NumPy's `complex128`.
#[allow(non_camel_case_types)]
pub type c128 = Complex<f64>;

impl<T> Complex<T> {
    #[inline]
    pub const fn new(re: T, im: T) -> Complex<T> {
        Complex { re, im }
    }
}

impl<T: Float> Complex<T> {
    pub const ZERO: Complex<T> = Complex {
        re: T::ZERO,
        im: T::ZERO,
    };
    pub const ONE: Complex<T> = Complex {
        re: T::ONE,
        im: T::ZERO,
    };
    pub const I: Complex<T> = Complex {
        re: T::ZERO,
        im: T::ONE,
    };

    #[inline]
    pub fn from_real(re: T) -> Complex<T> {
        Complex { re, im: T::ZERO }
    }

    #[inline]
    pub fn conj(self) -> Complex<T> {
        Complex {
            re: self.re,
            im: -self.im,
        }
    }

    /// Magnitude computed with `hypot`, so it neither overflows nor underflows
    /// unnecessarily.
    #[inline]
    pub fn abs(self) -> T {
        self.re.hypot(self.im)
    }

    /// Squared magnitude.
    #[inline]
    pub fn norm_sqr(self) -> T {
        self.re * self.re + self.im * self.im
    }

    /// Phase angle in radians.
    #[inline]
    pub fn arg(self) -> T {
        self.im.atan2(self.re)
    }

    #[inline]
    pub fn scale(self, k: T) -> Complex<T> {
        Complex {
            re: self.re * k,
            im: self.im * k,
        }
    }

    #[inline]
    pub fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }

    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    #[inline]
    pub fn is_infinite(self) -> bool {
        self.re.is_infinite() || self.im.is_infinite()
    }
}

impl<T: Float> Add for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn add(self, rhs: Complex<T>) -> Complex<T> {
        Complex {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl<T: Float> Sub for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn sub(self, rhs: Complex<T>) -> Complex<T> {
        Complex {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl<T: Float> Mul for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn mul(self, rhs: Complex<T>) -> Complex<T> {
        Complex {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl<T: Float> Div for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn div(self, rhs: Complex<T>) -> Complex<T> {
        let (re_abs, im_abs) = (rhs.re.abs(), rhs.im.abs());
        if re_abs >= im_abs {
            if re_abs == T::ZERO && im_abs == T::ZERO {
                // Divide by zero yields a complex inf or nan.
                return Complex {
                    re: self.re / re_abs,
                    im: self.im / re_abs,
                };
            }
            let rat = rhs.im / rhs.re;
            let scl = T::ONE / (rhs.re + rhs.im * rat);
            Complex {
                re: (self.re + self.im * rat) * scl,
                im: (self.im - self.re * rat) * scl,
            }
        } else {
            let rat = rhs.re / rhs.im;
            let scl = T::ONE / (rhs.im + rhs.re * rat);
            Complex {
                re: (self.re * rat + self.im) * scl,
                im: (self.im * rat - self.re) * scl,
            }
        }
    }
}

impl<T: Float> Mul<T> for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn mul(self, rhs: T) -> Complex<T> {
        self.scale(rhs)
    }
}

impl<T: Float> Neg for Complex<T> {
    type Output = Complex<T>;
    #[inline]
    fn neg(self) -> Complex<T> {
        Complex {
            re: -self.re,
            im: -self.im,
        }
    }
}

impl<T: Float> AddAssign for Complex<T> {
    #[inline]
    fn add_assign(&mut self, rhs: Complex<T>) {
        *self = *self + rhs;
    }
}

impl<T: Float> SubAssign for Complex<T> {
    #[inline]
    fn sub_assign(&mut self, rhs: Complex<T>) {
        *self = *self - rhs;
    }
}

impl<T: Float> MulAssign for Complex<T> {
    #[inline]
    fn mul_assign(&mut self, rhs: Complex<T>) {
        *self = *self * rhs;
    }
}

impl<T: Float> DivAssign for Complex<T> {
    #[inline]
    fn div_assign(&mut self, rhs: Complex<T>) {
        *self = *self / rhs;
    }
}

impl<T: Float> From<T> for Complex<T> {
    #[inline]
    fn from(re: T) -> Complex<T> {
        Complex::from_real(re)
    }
}

impl From<c64> for c128 {
    #[inline]
    fn from(z: c64) -> c128 {
        Complex {
            re: z.re as f64,
            im: z.im as f64,
        }
    }
}
