//! What distinguishes the six bases: the rules by which their polynomials P₀, P₁, P₂, ... follow
//! from each other. The files of the bases have them, and `algorithms` what is made of them.

use super::algorithms::{add, mul, mulx, repeated};
use crate::{Array, ArrayView};
use rustynumpy_core::Result;
use std::ops::{Add, Div, Mul, Neg, Sub};

/// The points at which a series is evaluated: an array of numbers. Or another
/// [`Series`](super::Series), which converts the series to the basis of that one.
///
/// Numbers adapt to the dtype. The operators must not fail: whoever calls the rules looks at the
/// dtypes and shapes before.
pub trait Point:
    Clone
    + Neg<Output = Self>
    + Add<Output = Self>
    + Add<f64, Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Mul<f64, Output = Self>
    + Div<f64, Output = Self>
{
}

impl Point for Array {}

/// A basis of the polynomials.
///
/// Coefficients are arrays with one dimension, or for `derivative` and `integral` with more, whose
/// first axis is that of the degrees. `n` is the number of a polynomial, as a float, since it
/// takes part in calculations. The order of the operations is that of NumPy, so that the results
/// are the same to the last digit.
pub trait Rules: Copy + Default + Send + Sync + 'static {
    /// The name of the class in NumPy.
    const CLASS: &'static str;
    /// How its polynomials are printed: `T` for `T_2(x)`. Powers have no letter.
    const LETTER: Option<&'static str>;
    /// The domain and the window that a series has if there is none given.
    const DOMAIN: [f64; 2] = [-1.0, 1.0];
    /// The largest exponent of the function that calculates powers.
    const MAXPOWER: Option<isize> = Some(16);
    /// Whether the rows and columns of the companion matrix are reversed before its eigenvalues are
    /// calculated, which makes them more precise.
    const HAS_REVERSED_COMPANION: bool = true;
    /// Whether roots are real numbers if they can be. NumPy forgets that for some bases.
    const HAS_REAL_ROOTS: bool;

    /// The coefficients of `off + scl * x`, where `scl` is not 0.
    fn line(off: ArrayView<'_>, scl: ArrayView<'_>) -> Result<Array> {
        Ok(crate::stack([off, scl], ())?)
    }

    /// P₁(x)
    fn first<P: Point>(x: P) -> P {
        x
    }

    /// What the following two functions get instead of `x`.
    fn factor<P: Point>(x: P) -> P {
        x
    }

    /// Pₙ at some points, from the two polynomials before.
    fn next(n: f64, factor: &Array, previous: &Array, before: &Array) -> Array;

    /// One step of the algorithm of Clenshaw, which removes Pₙ from a series that ends with
    /// `c Pₙ₋₂ + c0 Pₙ₋₁ + c1 Pₙ`. These are the new `c0` and `c1`.
    fn descend<P: Point>(n: f64, factor: &P, c: P, c0: P, c1: P) -> (P, P);

    /// The value of the series with these coefficients, of which there is at least one.
    fn evaluate<P: Point>(x: P, c: &[P]) -> P {
        let [rest @ .., c0, c1] = c else {
            return c[0].clone() + Self::first(x) * 0.0;
        };
        let (mut c0, mut c1) = (c0.clone(), c1.clone());
        let factor = Self::factor(x.clone());
        for (k, c) in rest.iter().enumerate().rev() {
            (c0, c1) = Self::descend((k + 2) as f64, &factor, c.clone(), c0, c1);
        }
        c0 + c1 * Self::first(x)
    }

    /// The coefficients of `x` times a series.
    fn times_x(c: &Array) -> Result<Array>;

    /// The coefficients of P₁(x) times a series `c`. `raised` are those of `x` times this series.
    fn times_first(_c: &Array, raised: Array) -> Result<Array> {
        Ok(raised)
    }

    /// The same as [`descend`](Self::descend), but `c`, `c0` and `c1` are series themselves.
    /// `raised` is `x` times `c1`.
    fn descend_series(
        n: f64,
        c: &Array,
        c0: &Array,
        c1: &Array,
        raised: &Array,
    ) -> Result<(Array, Array)>;

    /// The sum of `c(k)` times Pₖ, where the `c(k)` are series themselves.
    fn combine(
        len: usize,
        c: impl Fn(usize) -> Result<Array>,
        times_x: impl Fn(&ArrayView<'_>) -> Result<Array>,
    ) -> Result<Array> {
        let (mut c0, mut c1) = match len {
            1 => (c(0)?, crate::zeros(1, ())?),
            _ => (c(len - 2)?, c(len - 1)?),
        };
        for k in (0..len.saturating_sub(2)).rev() {
            let raised = times_x(&c1)?;
            (c0, c1) = Self::descend_series((k + 2) as f64, &c(k)?, &c0, &c1, &raised)?;
        }
        let raised = times_x(&c1)?;
        let last = Self::times_first(&c1, raised)?;
        add(&c0, &last)
    }

    /// The product of two series.
    fn multiply(c1: Array, c2: Array) -> Result<Array> {
        let (c, other) = match c1.size() > c2.size() {
            true => (c2, c1),
            false => (c1, c2),
        };
        let part = |k: usize| Ok(crate::multiply(c.get(k)?, &other)?);
        Self::combine(c.size(), part, mulx::<Self>)
    }

    /// A power of a series, with an exponent of 2 or more.
    fn power(c: &Array, exponent: isize) -> Result<Array> {
        repeated(c, exponent, mul::<Self>)
    }

    /// The quotient and the remainder of two series, of which the second one has at least two
    /// coefficients, and the first one not fewer.
    fn divide(c1: Array, c2: Array) -> Result<(Array, Array)> {
        let places = c1.size() - c2.size() + 1;
        let mut quotient = crate::zeros(places, c1.dtype())?;
        let mut rest = c1;
        for k in (0..places).rev() {
            let mut unit = vec![0.0; k + 1];
            unit[k] = 1.0;
            let product = mul::<Self>(&crate::array(unit), &c2)?;
            let factor = crate::divide(rest.get(-1)?, product.get(-1)?)?;
            rest = crate::subtract(
                rest.get(..-1)?,
                crate::multiply(&factor, product.get(..-1)?)?,
            )?;
            quotient.set(k, factor)?;
        }
        Ok((quotient, rest))
    }

    /// The derivative of a series with at least two coefficients. It has one less.
    fn derivative(c: Array) -> Result<Array>;

    /// An integral of a series. It has one coefficient more, of which the first one is not the
    /// final one.
    fn integral(c: &Array) -> Result<Array>;

    /// The matrix whose eigenvalues are the roots of a series with at least three coefficients.
    fn companion(c: &Array) -> Result<Array>;

    /// The root of a series with two coefficients.
    fn single_root(c0: ArrayView<'_>, c1: ArrayView<'_>) -> Array {
        -c0 / c1
    }
}
