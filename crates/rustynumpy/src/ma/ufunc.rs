//! `np::ma::ufunc`: functions of two masked arrays as objects, with `reduce`, `outer` and
//! `accumulate`.
//!
//! ```
//! # use rustynumpy as np;
//! use np::ma::ufunc::{ADD, MAXIMUM};
//!
//! let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, true]])?;
//! assert_eq!(ADD.reduce(&m, ())?, [Some(4), None]);
//! assert_eq!(MAXIMUM.reduce(&m, 1)?, [1, 3]);
//! # Ok::<(), np::Error>(())
//! ```
//!
//! What is left out in Python is left out here, too: only the functions without a domain have
//! these methods, thus not `np::ma::divide`.

use super::{Argument, MaskedArray, MaskedLike, MaskedValue, fill_values, masks};
use crate::args::{Accumulate, Number, Operand, Reduce};
use crate::error::Result;
use crate::ufunc::{self as plain, UFunc};
use crate::{Array, ArrayLike, ArrayView, ErrMode, ErrState, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Casting;
use std::fmt;

// ---- Inside of the module

/// `np.errstate(divide="ignore", invalid="ignore")`
pub fn quietly<R>(f: impl FnOnce() -> R) -> R {
    let state = crate::geterr()
        .divide(ErrMode::Ignore)
        .invalid(ErrMode::Ignore);
    crate::errstate(state, f)
}

/// Where a function has no valid result.
pub type Domain = fn(&ArrayView<'_>) -> engine::Result<Array>;

/// `_DomainCheckInterval(low, high)`
pub fn outside(x: &ArrayView<'_>, low: f64, high: f64) -> engine::Result<Array> {
    let (is_less, is_greater) = (crate::less(x, low)?, crate::greater(x, high)?);
    Ok(crate::logical_or(is_greater, is_less)?)
}

/// `_DomainSafeDivide()`: where a quotient would be too large.
pub fn cannot_divide(a: &ArrayView<'_>, b: &ArrayView<'_>) -> engine::Result<Array> {
    crate::errstate(ErrState::all(ErrMode::Ignore), || {
        let limit = crate::multiply(crate::absolute(a)?, crate::array(f64::MIN_POSITIVE))?;
        Ok(crate::greater_equal(limit, crate::absolute(b)?)?)
    })
}

/// `a | b`, where nothing is masked if there is no mask.
fn or_mask(flags: Array, mask: Option<&Array>) -> engine::Result<Array> {
    match mask {
        Some(mask) => Ok(crate::logical_or(flags, mask)?),
        None => Ok(flags),
    }
}

/// `np.copyto(result, data, where=mask)`. The masked elements show the operand, if they can.
fn keep_masked(result: &mut Array, data: &ArrayView<'_>, mask: &Array, casting: Casting) {
    let data = Operand::Borrowed(data);
    if let Ok(mut elements) = result.elements_mut() {
        // They mean nothing, so that it does not matter if the dtype does not fit.
        let _ = calls::copy_to(&mut elements, &data, casting, Some(mask));
    }
}

/// `_MaskedUnaryOperation(ufunc, domain)`
pub fn unary(
    ufunc: &UFunc<1, 1>,
    domain: Option<Domain>,
    a: &Argument<'_>,
) -> engine::Result<MaskedArray> {
    let data = a.data();
    let mut result = quietly(|| plain::unary(ufunc, Operand::Borrowed(&data)))?;
    let mask = match domain {
        Some(domain) => {
            let is_invalid = crate::logical_not(crate::isfinite(&result)?)?;
            let is_outside = quietly(|| domain(&data))?;
            Some(or_mask(
                crate::logical_or(is_invalid, is_outside)?,
                a.mask(),
            )?)
        }
        None => a.mask().cloned(),
    };
    if result.ndim() == 0 {
        let result = single(result, mask)?;
        let mask = result.known_mask().cloned();
        return Ok(derived(result.data().clone(), mask, &[a]));
    }
    if let Some(mask) = &mask {
        keep_masked(&mut result, &data, mask, Casting::SameKind);
    }
    Ok(derived(result, mask, &[a]))
}

/// A result without dimensions, which has a mask only if it is masked.
pub fn single(result: Array, mask: Option<Array>) -> engine::Result<MaskedArray> {
    let mask = mask.map(masks::shrunk).transpose()?.flatten();
    Ok(MaskedArray::from_parts(result, mask))
}

/// `result._update_from(a)` for the first operand that is a masked array.
fn derived(data: Array, mask: Option<Array>, operands: &[&Argument<'_>]) -> MaskedArray {
    match operands.iter().find_map(|operand| operand.source()) {
        Some(source) => source.derive(data, mask),
        None => MaskedArray::from_parts(data, mask),
    }
}

/// `getmaskarray(a) | getmaskarray(b)`, if one of them has a mask.
pub fn either_mask(a: &Argument<'_>, b: &Argument<'_>) -> engine::Result<Option<Array>> {
    if a.mask().is_none() && b.mask().is_none() {
        return Ok(None);
    }
    Ok(Some(crate::logical_or(a.full_mask()?, b.full_mask()?)?))
}

/// `_MaskedBinaryOperation(ufunc)`
pub fn binary(
    ufunc: &UFunc<2, 1>,
    a: &Argument<'_>,
    b: &Argument<'_>,
) -> engine::Result<MaskedArray> {
    let (data, other) = (a.data(), b.data());
    let (x1, x2) = (Operand::Borrowed(&data), Operand::Borrowed(&other));
    let mut result = quietly(|| plain::binary(ufunc, x1, x2))?;
    let mask = either_mask(a, b)?;
    if result.ndim() == 0 {
        return single(result, mask);
    }
    if let Some(mask) = &mask {
        keep_masked(&mut result, &data, mask, Casting::Unsafe);
    }
    Ok(derived(result, mask, &[a, b]))
}

/// `_DomainedBinaryOperation(ufunc, _DomainSafeDivide())`
pub fn quotient(
    ufunc: &UFunc<2, 1>,
    a: &Argument<'_>,
    b: &Argument<'_>,
) -> engine::Result<MaskedArray> {
    let (data, other) = (a.data(), b.data());
    let (x1, x2) = (Operand::Borrowed(&data), Operand::Borrowed(&other));
    let mut result = quietly(|| plain::binary(ufunc, x1, x2))?;
    let mask = crate::logical_not(crate::isfinite(&result)?)?;
    let mask = or_mask(or_mask(mask, a.mask())?, b.mask())?;
    let mask = crate::logical_or(mask, cannot_divide(&data, &other)?)?;
    if mask.ndim() == 0 {
        return single(result, Some(mask));
    }
    let dtype = result.dtype();
    let zero = Array::zeroed(&[], &dtype)?;
    keep_masked(&mut result, &zero, &mask, Casting::Unsafe);
    if let Ok(shown) = crate::multiply(&mask, &data)
        && crate::can_cast(shown.dtype(), &dtype, crate::Casting::Safe)?
    {
        plain::update(&plain::ADD, &mut *result.elements_mut()?, shown.operand())?;
    }
    Ok(derived(result, Some(mask), &[a, b]))
}

/// `np.ma.power(a, b)`
pub fn power(a: &Argument<'_>, b: &Argument<'_>) -> engine::Result<MaskedArray> {
    let mask = either_mask(a, b)?.map(masks::shrunk).transpose()?.flatten();
    let (data, other) = (a.data(), b.data());
    let (x1, x2) = (Operand::Borrowed(&data), Operand::Borrowed(&other));
    let mut result = quietly(|| plain::binary(&plain::POWER, x1, x2))?;
    if let Some(mask) = &mask {
        result = crate::where_(mask, &data, &result)?;
    }
    let is_invalid = crate::logical_not(crate::isfinite(&result)?)?;
    let has_invalid = is_invalid.any_true()?;
    if result.ndim() == 0 {
        return single(result, Some(or_mask(is_invalid, mask.as_ref())?));
    }
    let result = match a.source() {
        Some(source) => source.derive(result, None),
        None => MaskedArray::from_parts(result, None),
    };
    if !has_invalid {
        return Ok(result.with_mask(mask));
    }
    let fill_value = result.fill()?;
    let data = masks::filled(result.data(), &is_invalid, &fill_value)?;
    let mask = or_mask(is_invalid, mask.as_ref())?;
    Ok(result.derive(data, Some(mask)))
}

// ---- The functions of NumPy

macro_rules! unary {
    ($($name:ident $UFUNC:ident $domain:expr, $(aka $($alias:ident)+)?: $doc:literal;)*) => {$(
        #[doc = concat!("`np.ma.", stringify!($name), "(a)`: ", $doc)]
        ///
        /// # Errors
        /// If there is no such operation for the dtype.
        #[track_caller]
        pub fn $name(a: impl MaskedLike) -> Result<MaskedArray> {
            Ok(unary(&plain::$UFUNC, $domain, &a.argument())?)
        }

        $($(
            #[doc = concat!("Another name of [`np::ma::", stringify!($name), "`](", stringify!($name), ").")]
            pub use self::$name as $alias;
        )+)?
    )*};
}

macro_rules! binary {
    ($($calculate:ident $name:ident $UFUNC:ident $(aka $($alias:ident)+)?: $doc:literal;)*) => {$(
        #[doc = concat!("`np.ma.", stringify!($name), "(a, b)`: ", $doc)]
        ///
        /// # Errors
        /// If the shapes do not fit together, or there is no such operation for the dtypes.
        #[track_caller]
        pub fn $name(a: impl MaskedValue, b: impl MaskedValue) -> Result<MaskedArray> {
            Ok($calculate(&plain::$UFUNC, &a.masked_value(), &b.masked_value())?)
        }

        $($(
            #[doc = concat!("Another name of [`np::ma::", stringify!($name), "`](", stringify!($name), ").")]
            pub use self::$name as $alias;
        )+)?
    )*};
}

/// The functions, which are in `np::ma`.
pub(super) mod functions {
    use super::*;

    unary! {
        absolute ABSOLUTE None, aka abs: "the absolute value of each element.";
        arccos ARCCOS Some(|x| outside(x, -1.0, 1.0)), aka acos:
            "the inverse of the cosine. Numbers outside of [-1, 1] are masked.";
        arccosh ARCCOSH Some(|x| Ok(crate::less(x, 1.0)?)), aka acosh:
            "the inverse of the hyperbolic cosine. Numbers less than 1 are masked.";
        arcsin ARCSIN Some(|x| outside(x, -1.0, 1.0)), aka asin:
            "the inverse of the sine. Numbers outside of [-1, 1] are masked.";
        arcsinh ARCSINH None, aka asinh: "the inverse of the hyperbolic sine.";
        arctan ARCTAN None, aka atan: "the inverse of the tangent.";
        arctanh ARCTANH Some(|x| outside(x, -1.0 + 1e-15, 1.0 - 1e-15)), aka atanh:
            "the inverse of the hyperbolic tangent. Numbers that are not between -1 and 1 are masked.";
        ceil CEIL None,: "the smallest integer that is not less than the element.";
        conjugate CONJUGATE None, aka conj: "the complex conjugate.";
        cos COS None,: "the cosine.";
        cosh COSH None,: "the hyperbolic cosine.";
        exp EXP None,: "the exponential function.";
        fabs FABS None,: "the absolute value as a float.";
        floor FLOOR None,: "the largest integer that is not greater than the element.";
        log LOG Some(|x| Ok(crate::less_equal(x, 0.0)?)),:
            "the natural logarithm. Numbers that are not positive are masked.";
        log10 LOG10 Some(|x| Ok(crate::less_equal(x, 0.0)?)),:
            "the logarithm to base 10. Numbers that are not positive are masked.";
        log2 LOG2 Some(|x| Ok(crate::less_equal(x, 0.0)?)),:
            "the logarithm to base 2. Numbers that are not positive are masked.";
        logical_not LOGICAL_NOT None,: "whether the element is false, which means 0.";
        negative NEGATIVE None,: "`-a`.";
        sin SIN None,: "the sine.";
        sinh SINH None,: "the hyperbolic sine.";
        sqrt SQRT Some(|x| Ok(crate::less(x, 0.0)?)),:
            "the square root. Negative numbers are masked.";
        tan TAN Some(|x| Ok(crate::less(crate::absolute(crate::cos(x)?)?, 1e-35)?)),:
            "the tangent.";
        tanh TANH None,: "the hyperbolic tangent.";
    }

    binary! {
        binary add ADD: "`a + b`.";
        binary arctan2 ARCTAN2 aka atan2: "the angle of the point `(b, a)`, from -π to π.";
        binary bitwise_and BITWISE_AND: "`a & b`.";
        binary bitwise_or BITWISE_OR: "`a | b`.";
        binary bitwise_xor BITWISE_XOR: "`a ^ b`.";
        quotient divide DIVIDE aka true_divide: "`a / b`. If `b` is 0, the result is masked.";
        binary equal EQUAL: "`a == b` for each element.";
        quotient floor_divide FLOOR_DIVIDE:
            "`a // b`: the quotient, rounded down. If `b` is 0, the result is masked.";
        quotient fmod FMOD:
            "the remainder with the sign of `a`, as in C and Rust. If `b` is 0, the result is masked.";
        binary greater GREATER: "`a > b` for each element.";
        binary greater_equal GREATER_EQUAL: "`a >= b` for each element.";
        binary hypot HYPOT: "`sqrt(a**2 + b**2)`: the hypotenuse of a right triangle.";
        binary less LESS: "`a < b` for each element.";
        binary less_equal LESS_EQUAL: "`a <= b` for each element.";
        binary logical_and LOGICAL_AND: "whether both elements are true, which means not 0.";
        binary logical_or LOGICAL_OR: "whether one of the elements is true, or both.";
        binary logical_xor LOGICAL_XOR: "whether exactly one of the elements is true.";
        binary multiply MULTIPLY: "`a * b`.";
        binary not_equal NOT_EQUAL: "`a != b` for each element.";
        quotient remainder REMAINDER:
            "`a % b` with the sign of `b`, as in Python. If `b` is 0, the result is masked. NumPy has the name `np.ma.mod`, too.";
        binary subtract SUBTRACT: "`a - b`.";
        shifted left_shift LEFT_SHIFT: "`a << b`. The mask is that of `a`.";
        shifted right_shift RIGHT_SHIFT: "`a >> b`. The mask is that of `a`.";
    }

    /// `np.ma.power(a, b)`: `a ** b`. Results that are NaN or infinite are masked.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::ma::power([4.0, -4.0], 0.5)?, [Some(2.0), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the shapes do not fit together, there is no such operation for the dtypes, or an integer
    /// has a negative exponent.
    #[doc(alias = "pow")]
    #[track_caller]
    pub fn power(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
        Ok(super::power(&a.argument(), &b.argument())?)
    }

    macro_rules! extrema {
        ($($name:ident $compare:ident $doc:literal;)*) => {$(
            #[doc = concat!("`np.ma.", stringify!($name), "(a, b)`: ", $doc)]
            ///
            /// The largest or smallest element of one array is [`max`](crate::ma::max) or
            /// [`min`](crate::ma::min).
            ///
            /// # Errors
            /// If the shapes do not fit together, or the elements cannot be compared.
            #[track_caller]
            pub fn $name(a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
                let (a, b) = (a.argument(), b.argument());
                let condition = binary(&plain::$compare, &a, &b)?;
                Ok(crate::ma::indexing::select(&condition.argument(), &a, &b)?)
            }
        )*};
    }

    extrema! {
        maximum GREATER "the larger one of two elements.";
        minimum LESS "the smaller one of two elements.";
    }

    /// `np.ma.alltrue(a, axis)`: whether all elements are true that are not masked. The axis is 0 by
    /// default; [`np::ma::all`](crate::ma::all) goes over all of them.
    ///
    /// # Errors
    /// If the axis does not exist.
    #[track_caller]
    pub fn alltrue(a: impl MaskedLike, options: impl Into<Reduce>) -> Result<MaskedArray> {
        MaskedUFunc::new(&plain::LOGICAL_AND, 1).reduce(a, options)
    }

    /// `np.ma.sometrue(a, axis)`: whether any element is true that is not masked. The axis is 0 by
    /// default; [`np::ma::any`](crate::ma::any) goes over all of them.
    ///
    /// # Errors
    /// If the axis does not exist.
    #[track_caller]
    pub fn sometrue(a: impl MaskedLike, options: impl Into<Reduce>) -> Result<MaskedArray> {
        MaskedUFunc::new(&plain::LOGICAL_OR, 0).reduce(a, options)
    }
}

/// `np.ma.left_shift(a, n)`
fn shifted(ufunc: &UFunc<2, 1>, a: &Argument<'_>, b: &Argument<'_>) -> engine::Result<MaskedArray> {
    let data = a.filled(Some(&Operand::Number(Number::Int(0))))?;
    let result = plain::binary(
        ufunc,
        Operand::Borrowed(&data),
        Operand::Borrowed(&b.data()),
    )?;
    let mask = match a.mask() {
        Some(mask) => Some(calls::broadcast_to(mask, &result.raw().shape)?.into_owned()),
        None => None,
    };
    Ok(MaskedArray::from_parts(result, mask))
}

// ---- The objects

/// A function of two masked arrays, with more methods than [`np::ma::add`](crate::ma::add) and the
/// others have. The [module](self) shows how to use it.
pub struct MaskedUFunc {
    ufunc: &'static UFunc<2, 1>,
    /// What stands for masked elements in a reduction.
    neutral: i128,
}

impl MaskedUFunc {
    const fn new(ufunc: &'static UFunc<2, 1>, neutral: i128) -> MaskedUFunc {
        MaskedUFunc { ufunc, neutral }
    }

    fn filled(&self, a: &Argument<'_>) -> engine::Result<Array> {
        a.filled(Some(&Operand::Number(Number::Int(self.neutral))))
    }

    /// `ufunc.reduce(a, axis, dtype)`: combines all elements along an axis that are not masked. This
    /// is the first axis by default. If all of them are masked, so is the result.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, true]])?;
    /// assert_eq!(np::ma::ufunc::MULTIPLY.reduce(&m, ())?, [Some(3), None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist, or for options other than `axis` and `dtype`.
    #[track_caller]
    pub fn reduce(&self, a: impl MaskedLike, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let mut options = options.into();
        options.only("reduce", &["dtype"])?;
        if options.axis.is_default() {
            options = options.axis(0);
        }
        let a = a.argument();
        let elements = self.filled(&a)?;
        let elements = crate::atleast_1d(&elements);
        let result = calls::reduce(self.ufunc.engine(), &elements, &options)?;
        let mask = match a.mask() {
            Some(mask) => {
                let axes = Reduce {
                    axis: options.axis,
                    ..Reduce::default()
                };
                Some(crate::all(crate::atleast_1d(mask), axes)?)
            }
            None => None,
        };
        match result.ndim() {
            0 => Ok(single(result, mask)?),
            _ => Ok(MaskedArray::from_parts(result, mask)),
        }
    }

    /// `ufunc.accumulate(a, axis)`: the results of all steps of [`reduce`](Self::reduce). As in
    /// NumPy, the result has no mask.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// assert_eq!(np::ma::ufunc::ADD.accumulate(&m, ())?, [1, 1, 4]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the axis does not exist.
    #[track_caller]
    pub fn accumulate(
        &self,
        a: impl MaskedLike,
        options: impl Into<Accumulate>,
    ) -> Result<MaskedArray> {
        let elements = self.filled(&a.argument())?;
        Ok(self.ufunc.accumulate(elements, options)?.into())
    }

    /// `ufunc.outer(a, b)`: combines each element of an array with each one of another one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([1, 2, 3], [false, true, false])?;
    /// let table = np::ma::ufunc::MULTIPLY.outer(&m, [1, 10])?;
    /// assert_eq!(table, [[Some(1), Some(10)], [None, None], [Some(3), Some(30)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such operation for the dtypes.
    #[track_caller]
    pub fn outer(&self, a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
        Ok(outer(self.ufunc, &a.argument(), &b.argument())?)
    }
}

fn outer(ufunc: &UFunc<2, 1>, a: &Argument<'_>, b: &Argument<'_>) -> engine::Result<MaskedArray> {
    let mut result = ufunc.outer(a.data(), b.data())?;
    if a.mask().is_none() && b.mask().is_none() {
        return Ok(result.into());
    }
    let mask = plain::LOGICAL_OR.outer(a.full_mask()?, b.full_mask()?)?;
    if result.ndim() == 0 {
        return single(result, Some(mask));
    }
    let mut shape = a.data().raw().shape.clone();
    shape.resize(result.ndim(), 1);
    let shown = a.data().reshaped(&shape)?.into_owned();
    keep_masked(&mut result, &shown, &mask, Casting::SameKind);
    Ok(MaskedArray::from_parts(result, Some(mask)))
}

impl fmt::Debug for MaskedUFunc {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Masked version of {:?}", self.ufunc)
    }
}

/// [`np::ma::maximum`](crate::ma::maximum) or [`np::ma::minimum`](crate::ma::minimum) as an object.
/// The [module](self) shows how to use it.
pub struct MaskedExtremum {
    ufunc: &'static UFunc<2, 1>,
    is_maximum: bool,
}

impl MaskedExtremum {
    /// `ufunc.reduce(a, axis)`: the largest or smallest element along an axis that is not masked.
    /// This is the first axis by default.
    ///
    /// # Errors
    /// If the axis does not exist or is empty, or for options other than `axis`.
    #[track_caller]
    pub fn reduce(&self, a: impl MaskedLike, options: impl Into<Reduce>) -> Result<MaskedArray> {
        let mut options = options.into();
        options.only("reduce", &[])?;
        if options.axis.is_default() {
            options = options.axis(0);
        }
        let a = a.argument().into_masked_array();
        let Some(mask) = a.known_mask() else {
            let result = calls::reduce(self.ufunc.engine(), a.data(), &options)?;
            return Ok(a.derive(result, None));
        };
        let fill_value = fill_values::extremum(&a.dtype(), self.is_maximum)?;
        let elements = a.filled(fill_value)?;
        let result = calls::reduce(self.ufunc.engine(), &elements, &options)?;
        let mask = crate::all(mask, options)?;
        match result.ndim() {
            0 => Ok(single(result, Some(mask))?),
            _ => Ok(a.derive(result, Some(mask))),
        }
    }

    /// `ufunc.outer(a, b)`: compares each element of an array with each one of another one.
    ///
    /// # Errors
    /// If the elements cannot be compared.
    #[track_caller]
    pub fn outer(&self, a: impl MaskedLike, b: impl MaskedLike) -> Result<MaskedArray> {
        let (a, b) = (a.argument(), b.argument());
        let mask = match (a.mask(), b.mask()) {
            (None, None) => None,
            _ => Some(plain::LOGICAL_OR.outer(a.full_mask()?, b.full_mask()?)?),
        };
        let result = self.ufunc.outer(a.filled(None)?, b.filled(None)?)?;
        Ok(MaskedArray::from_parts(result, mask))
    }
}

impl fmt::Debug for MaskedExtremum {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Masked version of {:?}", self.ufunc)
    }
}

macro_rules! objects {
    ($($NAME:ident $name:literal $neutral:literal;)*) => {$(
        #[doc = concat!("`np.ma.", $name, "`")]
        pub static $NAME: MaskedUFunc = MaskedUFunc::new(&plain::$NAME, $neutral);
    )*};
}

objects! {
    ADD "add" 0;
    ARCTAN2 "arctan2" 1;
    BITWISE_AND "bitwise_and" 0;
    BITWISE_OR "bitwise_or" 0;
    BITWISE_XOR "bitwise_xor" 0;
    EQUAL "equal" 0;
    GREATER "greater" 0;
    GREATER_EQUAL "greater_equal" 0;
    HYPOT "hypot" 0;
    LESS "less" 0;
    LESS_EQUAL "less_equal" 0;
    LOGICAL_AND "logical_and" 0;
    LOGICAL_OR "logical_or" 0;
    LOGICAL_XOR "logical_xor" 0;
    MULTIPLY "multiply" 1;
    NOT_EQUAL "not_equal" 0;
    SUBTRACT "subtract" 0;
}

/// `np.ma.maximum`
pub static MAXIMUM: MaskedExtremum = MaskedExtremum {
    ufunc: &plain::MAXIMUM,
    is_maximum: true,
};

/// `np.ma.minimum`
pub static MINIMUM: MaskedExtremum = MaskedExtremum {
    ufunc: &plain::MINIMUM,
    is_maximum: false,
};
