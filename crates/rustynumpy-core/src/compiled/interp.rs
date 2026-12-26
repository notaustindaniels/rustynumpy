//! Piecewise linear interpolation.
//!
//! Ported from `arr_interp` and `arr_interp_complex` in `multiarray/compiled_base.c`.

use super::{elements, vector};
use crate::Element;
use crate::alloc::Allocated;
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::math::c128;
use crate::raw::RawArray;
use crate::select::convert::{Converted, check_safe_cast, convert};
use crate::select::lanes::no_memory;
use std::marker::PhantomData;

/// The part of a table that is searched first if the guess was wrong.
const LIKELY_IN_CACHE: isize = 8;

/// The last `i` with `table[i] <= x`, given that `x` is not less than the first
/// element.
fn linear_search(x: f64, table: &[f64]) -> isize {
    let rest = table[1..].iter();
    rest.take_while(|&&value| x >= value).count() as isize
}

/// The last `i` with `table[i] <= x`, -1 if there is none, and the length of the table
/// if `x` is greater than its last element.
///
/// Looks near `guess` first. If the caller passes the previous result, a sequence of
/// numbers in order is found quickly.
///
/// The table must not be empty. If it is not sorted or contains NaN, the result has no
/// meaning, but is still in the same range.
#[inline]
fn search_with_guess(x: f64, table: &[f64], guess: isize) -> isize {
    let len = table.len() as isize;
    let at = |i: isize| table[i as usize];
    if x > at(len - 1) {
        return len;
    }
    if x < at(0) {
        return -1;
    }
    if len <= 4 {
        return linear_search(x, table);
    }
    let guess = guess.clamp(1, len - 3);
    let Some(near) = table[guess as usize - 1..].first_chunk::<4>() else {
        unreachable!("the guess is one of the elements between the first and the last two");
    };
    let (mut min, mut max) = (0, len);
    if x < near[1] {
        if x < near[0] {
            max = guess - 1;
            if guess > LIKELY_IN_CACHE && x >= at(guess - LIKELY_IN_CACHE) {
                min = guess - LIKELY_IN_CACHE;
            }
        } else {
            return guess - 1;
        }
    } else if x < near[2] {
        return guess;
    } else if x < near[3] {
        return guess + 1;
    } else {
        min = guess + 2;
        if guess < len - LIKELY_IN_CACHE - 1 && x < at(guess + LIKELY_IN_CACHE) {
            max = guess + LIKELY_IN_CACHE;
        }
    }
    while min < max {
        let middle = min + (max - min) / 2;
        if x >= at(middle) {
            min = middle + 1;
        } else {
            max = middle;
        }
    }
    min - 1
}

/// A number that can be interpolated: `f64` or `c128`.
pub trait Ordinate: Element + Sealed {}

impl Ordinate for f64 {}
impl Ordinate for c128 {}

/// The arithmetic for [`Ordinate`]. Other modules cannot name this trait, so no other
/// type can have it.
pub trait Sealed: Copy {
    /// The slope between two points at a distance of `dx`.
    fn slope(from: Self, to: Self, dx: f64) -> Self;
    /// The value at `x` between two points.
    fn between(slope: Self, x: f64, xs: [f64; 2], ys: [Self; 2]) -> Self;
    /// The value for `x` if that is NaN.
    fn from_nan(x: f64) -> Self;
}

impl Sealed for f64 {
    #[inline]
    fn slope(from: f64, to: f64, dx: f64) -> f64 {
        (to - from) / dx
    }

    #[inline]
    fn between(slope: f64, x: f64, xs: [f64; 2], ys: [f64; 2]) -> f64 {
        // If the result is NaN from one side, it may not be from the other.
        let from_left = slope * (x - xs[0]) + ys[0];
        if !from_left.is_nan() {
            return from_left;
        }
        let from_right = slope * (x - xs[1]) + ys[1];
        if from_right.is_nan() && ys[0] == ys[1] {
            return ys[0];
        }
        from_right
    }

    #[inline]
    fn from_nan(x: f64) -> f64 {
        x
    }
}

impl Sealed for c128 {
    #[inline]
    fn slope(from: c128, to: c128, dx: f64) -> c128 {
        // Rounds twice, unlike the division for real numbers.
        let inverse = 1.0 / dx;
        c128 {
            re: (to.re - from.re) * inverse,
            im: (to.im - from.im) * inverse,
        }
    }

    #[inline]
    fn between(slope: c128, x: f64, xs: [f64; 2], ys: [c128; 2]) -> c128 {
        c128 {
            re: f64::between(slope.re, x, xs, ys.map(|y| y.re)),
            im: f64::between(slope.im, x, xs, ys.map(|y| y.im)),
        }
    }

    #[inline]
    fn from_nan(x: f64) -> c128 {
        c128 { re: x, im: 0.0 }
    }
}

/// Checked arguments of [`interp`], for callers that have to convert `left` and
/// `right` first. NumPy does that after looking at the arrays, and only if there is
/// something to interpolate.
///
/// `T` is the type of the result, `f64` or `c128`.
pub struct Interpolation<'a, T> {
    x: Converted<'a>,
    xp: Converted<'a>,
    fp: Converted<'a>,
    ordinate: PhantomData<T>,
}

impl<'a, T: Ordinate> Interpolation<'a, T> {
    /// Checks and converts the arrays.
    ///
    /// # Safety
    /// The arrays must be readable for as long as the result is used, and nobody may
    /// change them.
    pub unsafe fn new(
        x: &'a RawArray,
        xp: &'a RawArray,
        fp: &'a RawArray,
    ) -> Result<Interpolation<'a, T>> {
        let double = DType::of::<f64>();
        // SAFETY: guaranteed by the caller.
        let (fp, xp, x) = unsafe {
            let fp = vector(fp, &DType::of::<T>(), Casting::Safe)?;
            let xp = vector(xp, &double, Casting::Safe)?;
            check_safe_cast(x, &double)?;
            (fp, xp, convert(x, &double, true)?)
        };
        if xp.size() == 0 && x.size() != 0 {
            return Err(Error::value("array of sample points is empty"));
        }
        if fp.size() != xp.size() {
            return Err(Error::value("fp and xp are not of the same length."));
        }
        Ok(Interpolation {
            x,
            xp,
            fp,
            ordinate: PhantomData,
        })
    }

    /// Whether there is nothing to interpolate, so that `left` and `right` do not
    /// matter.
    pub fn is_empty(&self) -> bool {
        self.x.size() == 0
    }

    /// The values at all points of `x`. Those below all sample points get the value
    /// `left`, and those above them `right`. By default these are the values at the
    /// first and at the last point.
    pub fn evaluate(&self, left: Option<T>, right: Option<T>) -> Result<Allocated> {
        let out = Allocated::uninit(&self.x.shape, DType::of::<T>(), Order::C)?;
        // SAFETY: the arrays were converted to these types. The caller of `new`
        // guarantees the rest.
        let (x, xp, fp): (&[f64], &[f64], &[T]) =
            unsafe { (elements(&self.x), elements(&self.xp), elements(&self.fp)) };
        let (Some(&first), Some(&last)) = (fp.first(), fp.last()) else {
            // There are no numbers to interpolate either.
            return Ok(out);
        };
        let fill = [left.unwrap_or(first), right.unwrap_or(last)];
        let store = |i: usize, value: T| {
            // SAFETY: the output has as many elements as `x`.
            unsafe { out.data.cast::<T>().add(i).write(value) };
        };
        if let &[xp] = xp {
            for (i, &x) in x.iter().enumerate() {
                store(
                    i,
                    if x < xp {
                        fill[0]
                    } else if x > xp {
                        fill[1]
                    } else {
                        first
                    },
                );
            }
            return Ok(out);
        }

        let slope = |j: usize| T::slope(fp[j], fp[j + 1], xp[j + 1] - xp[j]);
        // Compute the slopes in advance only if there are relatively few of them.
        let mut slopes = Vec::new();
        if xp.len() <= x.len() {
            slopes
                .try_reserve_exact(xp.len() - 1)
                .map_err(|_| no_memory())?;
            slopes.extend((0..xp.len() - 1).map(slope));
        }
        let mut guess = 0;
        let mut value_at = |x: f64| {
            if x.is_nan() {
                return T::from_nan(x);
            }
            guess = search_with_guess(x, xp, guess);
            let j = guess as usize;
            let (Some(&x0), Some(&y0)) = (xp.get(j), fp.get(j)) else {
                return fill[usize::from(guess >= 0)];
            };
            let (Some(&x1), Some(&y1)) = (xp.get(j + 1), fp.get(j + 1)) else {
                return y0;
            };
            if x0 == x {
                // Interpolating could give NaN if there are infinite values.
                return y0;
            }
            let slope = if slopes.is_empty() {
                slope(j)
            } else {
                slopes[j]
            };
            T::between(slope, x, [x0, x1], [y0, y1])
        };
        for (i, &x) in x.iter().enumerate() {
            store(i, value_at(x));
        }
        Ok(out)
    }
}

/// Interpolates between the points `xp`, `fp` (`np.interp` without `period`).
///
/// `T` is `f64`, or `c128` for complex `fp`. The result has this type and the shape of
/// `x`. `xp` must be sorted, which is not checked; if it is not, the results have no
/// meaning. For `left` and `right` see [`Interpolation::evaluate`].
///
/// # Safety
/// The arrays must be readable.
pub unsafe fn interp<T: Ordinate>(
    x: &RawArray,
    xp: &RawArray,
    fp: &RawArray,
    left: Option<T>,
    right: Option<T>,
) -> Result<Allocated> {
    // SAFETY: guaranteed by the caller.
    unsafe { Interpolation::new(x, xp, fp) }?.evaluate(left, right)
}
