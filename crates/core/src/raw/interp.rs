//! `np.interp` (`arr_interp` and `arr_interp_complex` of `multiarray/compiled_base.c`,
//! `interp` of `lib/_function_base_impl.py`).

use rustynumpy_math::fpe::FpFlags;
use rustynumpy_math::real::remainder;

use super::count::{contiguous, vector};
use crate::args::Order;
use crate::array::NdArray;
use crate::create::{ArrayOpts, IntoArray, Nested, array_with, asarray};
use crate::dtype::DType;
use crate::element::{Element, c128};
use crate::error::Result;
use crate::sorting::argsort;
use crate::{bail, errstate};

/// Options of [`interp_with`].
#[derive(Clone, Debug, Default)]
pub struct InterpOpts {
    /// Result for points before `xp[0]`, instead of `fp[0]`. It must be real if `fp` is.
    pub left: Option<c128>,
    /// Result for points after the last one, instead of the last element of `fp`.
    pub right: Option<c128>,
    /// The function repeats itself after this distance. `xp` need not be sorted then, and
    /// `left` and `right` are ignored.
    pub period: Option<f64>,
    #[doc(hidden)]
    pub __more: (),
}

/// Evaluate the function that connects the points `(xp, fp)` with straight lines at `x`:
/// `np.interp(x, xp, fp)`.
///
/// `xp` must increase, which is not checked. The result has the shape of `x` and is
/// `float64`, or `complex128` if `fp` is complex.
///
/// ```
/// use rustynumpy_core::raw::interp;
/// let y = interp([0.0, 1.5, 2.72, 9.0], [1.0, 2.0, 3.0], [3.0, 2.0, 0.0])?;
/// assert_eq!(y.to_vec::<f64>()?, [3.0, 2.5, 0.5599999999999996, 0.0]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn interp(x: impl IntoArray, xp: impl IntoArray, fp: impl IntoArray) -> Result<NdArray> {
    interp_with(x, xp, fp, &InterpOpts::default())
}

/// `np.interp(x, xp, fp, left, right, period)`
pub fn interp_with(
    x: impl IntoArray,
    xp: impl IntoArray,
    fp: impl IntoArray,
    opts: &InterpOpts,
) -> Result<NdArray> {
    let (mut x, mut xp, mut fp) = (x.into_nested(), xp.into_nested(), asarray(fp)?);
    let complex = fp.dtype().num().is_complex();
    let (mut left, mut right) = (opts.left, opts.right);
    if let Some(period) = opts.period {
        if period == 0.0 {
            bail!(Value, "period must be a non-zero value");
        }
        let (points, positions);
        (points, positions, fp) = repeat(x, xp, fp, period.abs())?;
        (x, xp) = (Nested::Array(points), Nested::Array(positions));
        (left, right) = (None, None);
    }
    if complex {
        interp_complex(x, xp, fp, left, right)
    } else {
        // Whoever passes a complex number wants to hear that it cannot be used.
        let real = |v: Option<c128>| match v {
            Some(v) if v.im != 0.0 => bail!(Type, "must be real number, not complex"),
            _ => Ok(v.map(|v| v.re)),
        };
        evaluate::<f64>(x, xp, fp.into_nested(), real(left), real(right))
    }
}

/// Bring all points into one period and add one at each end.
fn repeat(x: Nested, xp: Nested, fp: NdArray, period: f64) -> Result<(NdArray, NdArray, NdArray)> {
    let fp_dtype = if fp.dtype().num().is_complex() { DType::C128 } else { DType::F64 };
    // Strings are numbers too here.
    let to = |a: Nested, dtype: DType| {
        let opts = ArrayOpts { dtype: Some(dtype), copy: None, ..Default::default() };
        array_with(a, &opts)
    };
    let (x, xp) = (to(x, DType::F64)?, to(xp, DType::F64)?);
    let fp = to(Nested::Array(fp), fp_dtype)?;
    if xp.ndim() != 1 || fp.ndim() != 1 {
        bail!(Value, "Data points must be 1-D sequences");
    }
    if xp.shape()[0] != fp.shape()[0] {
        bail!(Value, "fp and xp are not of the same length");
    }
    let wrap = |a: &NdArray| {
        errstate::checked("remainder", || {
            let wrapped: Vec<f64> = a.iter::<f64>()?.map(|v| remainder(v, period)).collect();
            NdArray::from_vec(wrapped).reshape(a.shape())
        })
    };
    let (x, xp) = (wrap(&x)?, wrap(&xp)?);
    let order = argsort(&xp, 0)?.to_vec::<i64>()?;
    let n = order.len();
    let points = xp.to_vec::<f64>()?;
    let mut sorted = Vec::with_capacity(n + 2);
    sorted.extend(order.last().map(|&i| points[i as usize] - period));
    sorted.extend(order.iter().map(|&i| points[i as usize]));
    if let Some(&i) = order.first() {
        let next = points[i as usize] + period;
        if next.is_infinite() && points[i as usize].is_finite() && period.is_finite() {
            errstate::report("add", FpFlags::OVERFLOW)?;
        }
        sorted.push(next);
    }
    fn arrange<T: Element>(fp: &NdArray, order: &[i64]) -> Result<NdArray> {
        let values = fp.to_vec::<T>()?;
        let ends = |i: Option<&i64>| i.copied().into_iter();
        let indices = ends(order.last()).chain(order.iter().copied()).chain(ends(order.first()));
        Ok(NdArray::from_vec(indices.map(|i| values[i as usize]).collect::<Vec<T>>()))
    }
    let fp = if fp.dtype().num().is_complex() {
        arrange::<c128>(&fp, &order)?
    } else {
        arrange::<f64>(&fp, &order)?
    };
    Ok((x, NdArray::from_vec(sorted), fp))
}

/// [`interp`] with complex values: `np._core.multiarray.interp_complex`.
pub fn interp_complex(
    x: impl IntoArray,
    xp: impl IntoArray,
    fp: impl IntoArray,
    left: Option<c128>,
    right: Option<c128>,
) -> Result<NdArray> {
    let (x, xp, fp) = (x.into_nested(), xp.into_nested(), fp.into_nested());
    evaluate::<c128>(x, xp, fp, Ok(left), Ok(right))
}

/// Values of the function: one number or two that do not influence each other.
trait Value: Element {
    fn slope(from: Self, to: Self, distance: f64) -> Self;
    fn nan(x: f64) -> Self;
    /// The value at a point that is `after` behind `from` and `before` in front of `to`
    /// (which makes `before` negative).
    fn between(slope: Self, from: Self, to: Self, after: f64, before: f64) -> Self;
}

impl Value for f64 {
    #[inline(always)]
    fn slope(from: f64, to: f64, distance: f64) -> f64 {
        (to - from) / distance
    }
    #[inline(always)]
    fn nan(x: f64) -> f64 {
        x
    }
    #[inline(always)]
    fn between(slope: f64, from: f64, to: f64, after: f64, before: f64) -> f64 {
        let v = slope * after + from;
        if v.is_nan() { from_other_end(slope, from, to, before) } else { v }
    }
}

/// With infinite numbers, one direction can give a NaN where the other does not.
#[cold]
fn from_other_end(slope: f64, from: f64, to: f64, before: f64) -> f64 {
    let v = slope * before + to;
    if v.is_nan() && from == to { from } else { v }
}

impl Value for c128 {
    #[inline(always)]
    fn slope(from: c128, to: c128, distance: f64) -> c128 {
        let inverse = 1.0 / distance;
        c128::new((to.re - from.re) * inverse, (to.im - from.im) * inverse)
    }
    #[inline(always)]
    fn nan(x: f64) -> c128 {
        c128::new(x, 0.0)
    }
    #[inline(always)]
    fn between(slope: c128, from: c128, to: c128, after: f64, before: f64) -> c128 {
        c128::new(
            f64::between(slope.re, from.re, to.re, after, before),
            f64::between(slope.im, from.im, to.im, after, before),
        )
    }
}

/// The elements of a contiguous array.
#[derive(Clone, Copy)]
struct Elements<'a, T> {
    p: *const T,
    n: usize,
    _array: std::marker::PhantomData<&'a NdArray>,
}

impl<'a, T: Element> Elements<'a, T> {
    /// `a` must be contiguous and have elements of type `T`.
    fn new(a: &'a NdArray) -> Self {
        assert!(a.is_c_contiguous() && a.itemsize() == size_of::<T>());
        Elements { p: a.data_ptr().cast_const().cast(), n: a.size(), _array: Default::default() }
    }
    /// # Safety
    /// `i` must be smaller than `n`.
    #[inline(always)]
    unsafe fn get(&self, i: usize) -> T {
        debug_assert!(i < self.n);
        // SAFETY: an element of the array.
        unsafe { self.p.add(i).read_unaligned() }
    }
}

/// The ends are results because NumPy converts them after it has examined the arrays, and
/// only if there is something to calculate.
fn evaluate<T: Value>(
    x: Nested,
    xp: Nested,
    fp: Nested,
    left: Result<Option<T>>,
    right: Result<Option<T>>,
) -> Result<NdArray> {
    let fp = vector(fp, &T::DTYPE)?;
    let xp = vector(xp, &DType::F64)?;
    let x = match x {
        Nested::Array(x) => contiguous(&x, &DType::F64)?,
        list => {
            let dtype = Some(DType::F64);
            array_with(list, &ArrayOpts { dtype, order: Order::C, ..Default::default() })?
        }
    };
    let (len, n) = (xp.size(), x.size());
    if len == 0 && n != 0 {
        bail!(Value, "array of sample points is empty");
    }
    if fp.size() != len {
        bail!(Value, "fp and xp are not of the same length.");
    }
    // SAFETY: the loops below write every element.
    let out = unsafe { NdArray::uninit_numbers(x.shape(), &T::DTYPE, Order::C)? };
    if n == 0 {
        return Ok(out);
    }
    let to = out.data_ptr().cast::<T>();
    let (x, xp, fp) =
        (Elements::<f64>::new(&x), Elements::<f64>::new(&xp), Elements::<T>::new(&fp));
    // SAFETY (for all of the following): `xp` and `fp` have `len > 0` elements, `x` and the
    // result have `n`, and `find` returns -1 to `len`.
    let left = left?.unwrap_or_else(|| unsafe { fp.get(0) });
    let right = right?.unwrap_or_else(|| unsafe { fp.get(len - 1) });
    if len == 1 {
        let (point, value) = unsafe { (xp.get(0), fp.get(0)) };
        for i in 0..n {
            let x = unsafe { x.get(i) };
            // NaNs get the value of the only point.
            let v = if x < point {
                left
            } else if x > point {
                right
            } else {
                value
            };
            unsafe { to.add(i).write(v) };
        }
        return Ok(out);
    }
    let slope = |j| unsafe { T::slope(fp.get(j), fp.get(j + 1), xp.get(j + 1) - xp.get(j)) };
    // Only calculate all slopes in advance if there are relatively few of them.
    let slopes: Vec<T> = if len <= n { (0..len - 1).map(slope).collect() } else { Vec::new() };
    let mut j = 0;
    for i in 0..n {
        let x = unsafe { x.get(i) };
        let v = if x.is_nan() {
            T::nan(x)
        } else {
            j = unsafe { find(x, xp, j) };
            if j == -1 {
                left
            } else if j as usize == len {
                right
            } else {
                let at = j as usize;
                unsafe {
                    // A point itself is exact, even if the slope is not finite.
                    if at == len - 1 || xp.get(at) == x {
                        fp.get(at)
                    } else {
                        let slope = if len <= n { slopes[at] } else { slope(at) };
                        let (after, before) = (x - xp.get(at), x - xp.get(at + 1));
                        T::between(slope, fp.get(at), fp.get(at + 1), after, before)
                    }
                }
            }
        };
        unsafe { to.add(i).write(v) };
    }
    Ok(out)
}

/// How far the search looks from the guess before it takes the whole array into account.
const NEAR: isize = 8;

/// `binary_search_with_guess`: the last element that is not greater than `key`, which must not
/// be a NaN. -1 if `key` is before the first, and the length if it is after the last one.
///
/// The result for arrays that are not sorted depends on the order of the comparisons, so that
/// they are the same as in NumPy.
///
/// # Safety
/// The array must have at least two elements.
#[inline(always)]
unsafe fn find(key: f64, xp: Elements<f64>, guess: isize) -> isize {
    let len = xp.n as isize;
    // SAFETY: every index below is between 0 and `len - 1`.
    let get = |i: isize| unsafe { xp.get(i as usize) };
    if key > get(len - 1) {
        return len;
    }
    if key < get(0) {
        return -1;
    }
    if len <= 4 {
        let mut i = 1;
        while i < len && key >= get(i) {
            i += 1;
        }
        return i - 1;
    }
    let (mut min, mut max) = (0, len);
    let guess = guess.min(len - 3).max(1);
    if key < get(guess) {
        if key < get(guess - 1) {
            max = guess - 1;
        } else {
            return guess - 1;
        }
        if guess > NEAR && key >= get(guess - NEAR) {
            min = guess - NEAR;
        }
    } else {
        if key < get(guess + 1) {
            return guess;
        }
        if key < get(guess + 2) {
            return guess + 1;
        }
        min = guess + 2;
        if guess < len - NEAR - 1 && key < get(guess + NEAR) {
            max = guess + NEAR;
        }
    }
    while min < max {
        let middle = min + ((max - min) >> 1);
        if key >= get(middle) {
            min = middle + 1;
        } else {
            max = middle;
        }
    }
    min - 1
}
