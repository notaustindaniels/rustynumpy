//! `np.testing`: assertions for tests of numerical programs.
//!
//! They panic with NumPy's message if the arrays differ from what they should be, at the line
//! of the caller:
//!
//! ```should_panic
//! # use rustynumpy as np;
//! let x = np::sqrt([1.0, 2.0, 3.0])?;
//! np::testing::assert_allclose(&x, [1.0, 1.414, 1.732], 1e-3); // Fine.
//! np::testing::assert_allclose(&x, [1.0, 1.414, 1.732], ());
//! // Not equal to tolerance rtol=1e-07, atol=0
//! //
//! // Mismatched elements: 2 / 3 (66.7%)
//! // Mismatch at indices:
//! //  [1]: 1.4142135623730951 (ACTUAL), 1.414 (DESIRED)
//! //  [2]: 1.7320508075688772 (ACTUAL), 1.732 (DESIRED)
//! // Max absolute difference among violations: 0.00021356
//! // Max relative difference among violations: 0.00015103
//! //  ACTUAL: array([1.      , 1.414214, 1.732051])
//! //  DESIRED: array([1.   , 1.414, 1.732])
//! # Ok::<(), np::Error>(())
//! ```
//!
//! The usual `assert_eq!(a, b)` works for arrays, too: it compares whole arrays, for which NaN
//! is not equal to NaN, and says nothing about where they differ.
//!
//! [`np::warnings::catch`](crate::warnings::catch) tells which warnings a function causes, for
//! which NumPy has `assert_warns` and `assert_no_warnings`.

mod compare;
mod ulp;

pub use ulp::*;

use crate::args::options::options;
use crate::args::{Number, Operand};
use crate::error::unwrap;
use crate::{Array, ArrayLike, ArrayView, Kind, Result, Value, calls};
use compare::*;
use rustynumpy_core::format::scalar::format_g;
use rustynumpy_core::{self as engine};

options! {
    /// Options of [`assert_equal`], [`assert_array_equal`] and [`assert_array_less`]. The message
    /// can also be given directly.
    AssertEqual from value(err_msg: &str) {
        /// `err_msg=`: text for the message of the panic.
        err_msg: into(String) = String::new();
        /// `verbose=`: whether the message shows the arrays.
        verbose: value(bool) = true;
        /// `strict=`: whether the shapes and dtypes must be the same, too. Otherwise a number is
        /// equal to an array if it is equal to each element.
        strict: flag;
    }
}

impl From<String> for AssertEqual {
    fn from(err_msg: String) -> AssertEqual {
        AssertEqual::new().err_msg(err_msg)
    }
}

options! {
    /// Options of [`assert_allclose`]. The relative tolerance can also be given directly.
    AssertAllClose from value(rtol: f64) {
        /// `rtol=`: the largest difference, as a multiple of `desired`.
        rtol: into(f64) = 1e-7;
        /// `atol=`: the largest difference, which is added to that.
        atol: into(f64) = 0.0;
        /// `equal_nan=`: whether NaN is equal to NaN.
        equal_nan: value(bool) = true;
        /// `err_msg=`: text for the message of the panic.
        err_msg: into(String) = String::new();
        /// `verbose=`: whether the message shows the arrays.
        verbose: value(bool) = true;
        /// `strict=`: whether the shapes and dtypes must be the same, too.
        strict: flag;
    }
}

options! {
    /// Options of [`assert_almost_equal`] and [`assert_array_almost_equal`]. The number of
    /// decimals can also be given directly.
    AssertAlmostEqual from integer(decimal) {
        /// `decimal=`: how many decimals have to agree.
        decimal: some_integer;
        /// `err_msg=`: text for the message of the panic.
        err_msg: into(String) = String::new();
        /// `verbose=`: whether the message shows the arrays.
        verbose: value(bool) = true;
    }
}

options! {
    /// Options of [`assert_approx_equal`]. The number of digits can also be given directly.
    AssertApproxEqual from integer(significant) {
        /// `significant=`: how many digits have to agree.
        significant: integer = 7;
        /// `err_msg=`: text for the message of the panic.
        err_msg: into(String) = String::new();
        /// `verbose=`: whether the message shows the numbers.
        verbose: value(bool) = true;
    }
}

options! {
    /// Options of [`assert_array_compare`]. The message can also be given directly.
    AssertArrayCompare from value(err_msg: &str) {
        /// `err_msg=`: text for the message of the panic.
        err_msg: into(String) = String::new();
        /// `verbose=`: whether the message shows the arrays.
        verbose: value(bool) = true;
        /// `header=`: the first line of the message.
        header: into(String) = String::new();
        /// `precision=`: the number of digits after the point when the message shows the arrays.
        precision: integer = 6;
        /// `equal_nan=`: whether NaN is equal to NaN.
        equal_nan: value(bool) = true;
        /// `equal_inf=`: whether infinities have to be equal, without asking the function.
        equal_inf: value(bool) = true;
        /// `strict=`: whether the shapes and dtypes must be the same, too.
        strict: flag;
        /// How the message calls the arrays.
        names: hidden(Names);
    }
}

/// `np.testing.assert_array_compare(comparison, x, y, ...)`: panics unless a function returns
/// `true` for all elements.
///
/// This is what the other assertions for arrays are made of. The function gets the elements of
/// both arrays that are neither NaN nor infinite, since those have to be at the same places, and
/// returns an array of `bool`.
///
/// ```
/// # use rustynumpy as np;
/// let (low, high) = (np::array([1.0, 2.0, f64::NAN]), np::array([1.0, 3.0, f64::NAN]));
/// np::testing::assert_array_compare(|x, y| np::less_equal(x, y), &low, &high, ());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the comparison fails, or shapes do not fit.
#[track_caller]
pub fn assert_array_compare(
    comparison: impl FnOnce(&ArrayView<'_>, &ArrayView<'_>) -> Result<Array>,
    x: impl Value,
    y: impl Value,
    options: impl Into<AssertArrayCompare>,
) {
    finish(compare(&x.value(), &y.value(), &options.into(), comparison));
}

/// `np.testing.assert_allclose(actual, desired, rtol, atol, ...)`: panics unless all elements are
/// almost equal, which means `abs(actual - desired) <= atol + rtol * abs(desired)`.
///
/// ```
/// # use rustynumpy as np;
/// use np::testing::{AssertAllClose, assert_allclose};
/// let x = np::array([1e-9, 1.0, 1e9]) * (1.0 + 1e-10);
/// assert_allclose(&x, [1e-9, 1.0, 1e9], ());
/// // Close to zero there has to be an absolute tolerance.
/// assert_allclose(np::sin(np::pi)?, 0, AssertAllClose::new().atol(1e-15));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the arrays differ more, have different shapes, or have NaN at different places.
#[track_caller]
pub fn assert_allclose(
    actual: impl Value,
    desired: impl Value,
    options: impl Into<AssertAllClose>,
) {
    let AssertAllClose {
        rtol,
        atol,
        equal_nan,
        err_msg,
        verbose,
        strict,
    } = options.into();
    let options = AssertArrayCompare::new()
        .header(format!(
            "Not equal to tolerance rtol={}, atol={}",
            format_g(rtol, 6),
            format_g(atol, 6)
        ))
        .err_msg(err_msg)
        .verbose(verbose)
        .equal_nan(equal_nan)
        .strict(strict);
    let is_close = |x: &ArrayView<'_>, y: &ArrayView<'_>| {
        let options = crate::IsClose::new().rtol(rtol).atol(atol);
        crate::isclose(x, y, options.equal_nan(equal_nan))
    };
    finish(compare(
        &actual.value(),
        &desired.value(),
        &options,
        is_close,
    ));
}

/// `np.testing.assert_array_equal(actual, desired, ...)`: panics unless all elements are equal.
/// NaN is equal to NaN here.
///
/// ```
/// # use rustynumpy as np;
/// use np::testing::{AssertEqual, assert_array_equal};
/// assert_array_equal(np::arange(3)?, [0, 1, 2], ());
/// // A number is compared with each element, unless this is strict.
/// assert_array_equal(np::ones(3, ())?, 1, "these should be ones");
/// assert_array_equal(np::ones(3, ())?, [1.0; 3], AssertEqual::new().strict(true));
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the arrays are not equal, or have different shapes.
#[track_caller]
pub fn assert_array_equal(
    actual: impl Value,
    desired: impl Value,
    options: impl Into<AssertEqual>,
) {
    let (actual, desired) = (actual.value(), desired.value());
    finish(array_equal(&actual, &desired, options.into()));
}

fn array_equal(actual: &Operand<'_>, desired: &Operand<'_>, options: AssertEqual) -> Outcome {
    let options = AssertArrayCompare::new()
        .header("Arrays are not equal")
        .err_msg(options.err_msg)
        .verbose(options.verbose)
        .strict(options.strict);
    compare(actual, desired, &options, |x, y| {
        Ok(calls::equal(
            &Operand::Borrowed(x),
            &Operand::Borrowed(y),
            true,
        )?)
    })
}

/// `np.testing.assert_array_less(x, y, ...)`: panics unless each element of `x` is less than that
/// of `y`.
///
/// ```
/// # use rustynumpy as np;
/// np::testing::assert_array_less([1.0, 2.0], [1.5, 2.5], ());
/// np::testing::assert_array_less([1.0, 2.0], 3, ());
/// ```
///
/// # Panics
/// If an element is not less, or the shapes differ.
#[track_caller]
pub fn assert_array_less(x: impl Value, y: impl Value, options: impl Into<AssertEqual>) {
    let options = options.into();
    let options = AssertArrayCompare {
        names: Names(["x", "y"]),
        ..AssertArrayCompare::new()
            .header("Arrays are not strictly ordered `x < y`")
            .err_msg(options.err_msg)
            .verbose(options.verbose)
            .equal_inf(false)
            .strict(options.strict)
    };
    let less = |x: &ArrayView<'_>, y: &ArrayView<'_>| crate::less(x, y);
    finish(compare(&x.value(), &y.value(), &options, less));
}

/// `np.testing.assert_equal(actual, desired, ...)`: like [`assert_array_equal`], but for two
/// numbers also the sign of zero has to be the same.
///
/// ```
/// # use rustynumpy as np;
/// use np::testing::assert_equal;
/// assert_equal(np::array([1, 2]).sum(())?, 3, ());
/// assert_equal(f64::NAN, f64::NAN, ());
/// assert_equal("abc", "abc", ());
/// assert!(std::panic::catch_unwind(|| assert_equal(0.0, -0.0, ())).is_err());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Panics
/// If the arrays or numbers are not equal.
#[track_caller]
pub fn assert_equal(actual: impl Value, desired: impl Value, options: impl Into<AssertEqual>) {
    let options = options.into();
    let (actual, desired) = (actual.value(), desired.value());
    let (x, y) = (as_view(&actual), as_view(&desired));
    if x.ndim() > 0 || y.ndim() > 0 {
        return finish(array_equal(&actual, &desired, options));
    }
    if !unwrap(is_same_scalar(&x, &y)) {
        let text = AssertArrayCompare::new().verbose(options.verbose);
        let header = "Items are not equal:";
        panic!(
            "{}",
            message(
                [shown(&actual), shown(&desired)],
                header,
                &options.err_msg,
                &text
            )
        );
    }
}

/// Whether two arrays without dimensions are equal, where NaN is equal to NaN, but 0.0 is not
/// equal to -0.0.
fn is_same_scalar(x: &ArrayView<'_>, y: &ArrayView<'_>) -> engine::Result<bool> {
    let kinds = [x.dtype().kind(), y.dtype().kind()];
    if kinds.contains(&Kind::Complex) {
        return Ok(
            is_same_scalar(&x.real()?, &y.real()?)? && is_same_scalar(&x.imag()?, &y.imag()?)?
        );
    }
    if is_time(x) && is_time(y) {
        if crate::isnat(x)?.item()? && crate::isnat(y)?.item()? {
            return Ok(kinds[0] == kinds[1]);
        }
    }
    if is_number(x) && is_number(y) {
        let (x, y) = (x.only_item::<f64>()?, y.only_item::<f64>()?);
        if x.is_nan() && y.is_nan() {
            return Ok(true);
        }
        if x == 0.0 && y == 0.0 && x.is_sign_negative() != y.is_sign_negative() {
            return Ok(false);
        }
    }
    match calls::equal(&Operand::Borrowed(x), &Operand::Borrowed(y), true) {
        Ok(is_equal) => is_equal.only_item(),
        // A string and a number, for example.
        Err(error) if error.kind() == engine::ErrorKind::Type => Ok(false),
        Err(error) => Err(error),
    }
}

/// `np.testing.assert_array_almost_equal(actual, desired, decimal, ...)`: panics unless
/// `abs(desired - actual) < 1.5 * 10**(-decimal)` for all elements. `decimal` is 6 by default.
///
/// ```
/// # use rustynumpy as np;
/// np::testing::assert_array_almost_equal([1.0, 2.33333], [1.0, 2.33339], 4);
/// ```
///
/// [`assert_allclose`] is usually better, since its tolerance fits to the size of the numbers.
///
/// # Panics
/// If the elements differ more, or the shapes are different.
#[track_caller]
pub fn assert_array_almost_equal(
    actual: impl Value,
    desired: impl Value,
    options: impl Into<AssertAlmostEqual>,
) {
    let (actual, desired) = (actual.value(), desired.value());
    finish(array_almost_equal(&actual, &desired, &options.into(), 6));
}

fn array_almost_equal(
    actual: &Operand<'_>,
    desired: &Operand<'_>,
    options: &AssertAlmostEqual,
    decimal: isize,
) -> Outcome {
    let decimal = options.decimal.unwrap_or(decimal);
    let limit = 1.5 * 10f64.powi(-decimal as i32);
    let options = AssertArrayCompare::new()
        .header(format!("Arrays are not almost equal to {decimal} decimals"))
        .err_msg(&options.err_msg)
        .verbose(options.verbose)
        .precision(decimal);
    compare(actual, desired, &options, |x, y| {
        // `y` becomes a float, since the absolute value of the smallest integer is negative.
        let dtype = calls::result_type(&[y.operand(), Operand::Number(Number::Float(1.0))])?;
        let difference = crate::absolute(crate::subtract(x, y.astype(dtype)?)?)?;
        crate::less(difference, limit)
    })
}

/// `np.testing.assert_almost_equal(actual, desired, decimal, ...)`: panics unless
/// `abs(desired - actual) < 1.5 * 10**(-decimal)`. `decimal` is 7 by default.
///
/// ```
/// # use rustynumpy as np;
/// np::testing::assert_almost_equal(2.3333333333333, 2.33333334, ());
/// np::testing::assert_almost_equal(2.33, 2.34, 1);
/// ```
///
/// Arrays are compared like [`assert_array_almost_equal`] does. [`assert_allclose`] is usually
/// better, since its tolerance fits to the size of the numbers.
///
/// # Panics
/// If the numbers differ more.
#[track_caller]
pub fn assert_almost_equal(
    actual: impl Value,
    desired: impl Value,
    options: impl Into<AssertAlmostEqual>,
) {
    let options = options.into();
    let (actual, desired) = (actual.value(), desired.value());
    let (x, y) = (as_view(&actual), as_view(&desired));
    if x.ndim() > 0 || y.ndim() > 0 {
        return finish(array_almost_equal(&actual, &desired, &options, 7));
    }
    let decimal = options.decimal.unwrap_or(7);
    if !unwrap(is_almost_same_scalar(&x, &y, decimal)) {
        let text = AssertArrayCompare::new().verbose(options.verbose);
        let header = format!("Arrays are not almost equal to {decimal} decimals");
        panic!(
            "{}",
            message(
                [shown(&actual), shown(&desired)],
                &header,
                &options.err_msg,
                &text
            )
        );
    }
}

fn is_almost_same_scalar(
    x: &ArrayView<'_>,
    y: &ArrayView<'_>,
    decimal: isize,
) -> engine::Result<bool> {
    if x.dtype().kind() == Kind::Complex || y.dtype().kind() == Kind::Complex {
        return Ok(is_almost_same_scalar(&x.real()?, &y.real()?, decimal)?
            && is_almost_same_scalar(&x.imag()?, &y.imag()?, decimal)?);
    }
    let (x, y) = (x.only_item::<f64>()?, y.only_item::<f64>()?);
    Ok(if x.is_finite() && y.is_finite() {
        (y - x).abs() < 1.5 * 10f64.powi(-decimal as i32)
    } else {
        x == y || x.is_nan() && y.is_nan()
    })
}

/// `np.testing.assert_approx_equal(actual, desired, significant, ...)`: panics unless two numbers
/// agree in so many digits, 7 by default.
///
/// ```
/// # use rustynumpy as np;
/// np::testing::assert_approx_equal(0.12345677777777e-20, 0.1234567e-20, ());
/// np::testing::assert_approx_equal(0.12345670e-20, 0.12345671e-20, 8);
/// ```
///
/// # Panics
/// If the numbers differ more.
#[track_caller]
pub fn assert_approx_equal(
    actual: impl ArrayLike,
    desired: impl ArrayLike,
    options: impl Into<AssertApproxEqual>,
) {
    let options = options.into();
    let number = |x: Operand<'_>| -> f64 { unwrap(x.into_view().only_item()) };
    let (actual, desired) = (number(actual.operand()), number(desired.operand()));
    let is_equal = if actual == desired {
        true
    } else if actual.is_finite() && desired.is_finite() {
        // Both become numbers between -10 and 10.
        let scale = 10f64.powf((0.5 * (desired.abs() + actual.abs())).log10().floor());
        (desired / scale - actual / scale).abs() < 10f64.powf(1.0 - options.significant as f64)
    } else {
        actual.is_nan() && desired.is_nan()
    };
    if !is_equal {
        let header = format!(
            "Items are not equal to {} significant digits:",
            options.significant
        );
        let numbers = [actual, desired].map(|number| Operand::Number(Number::Float(number)));
        let text = AssertArrayCompare::new().verbose(options.verbose);
        panic!(
            "{}",
            message(
                numbers.each_ref().map(shown),
                &header,
                &options.err_msg,
                &text
            )
        );
    }
}

/// `np.testing.assert_string_equal(actual, desired)`: panics unless two strings are equal, and
/// shows the lines that differ.
///
/// ```should_panic
/// # use rustynumpy as np;
/// np::testing::assert_string_equal("x = 1\ny = 2\n", "x = 1\ny = 3\n");
/// // Differences in strings:
/// // - y = 2
/// // + y = 3
/// ```
///
/// # Panics
/// If the strings differ.
#[track_caller]
pub fn assert_string_equal(actual: impl AsRef<str>, desired: impl AsRef<str>) {
    let (actual, desired) = (actual.as_ref(), desired.as_ref());
    if actual == desired {
        return;
    }
    let (actual, desired): (Vec<&str>, Vec<&str>) =
        (actual.split('\n').collect(), desired.split('\n').collect());
    let common =
        |lines: &mut dyn Iterator<Item = (&&str, &&str)>| lines.take_while(|(a, b)| a == b).count();
    let start = common(&mut actual.iter().zip(&desired));
    let (actual, desired) = (&actual[start..], &desired[start..]);
    let end = common(&mut actual.iter().rev().zip(desired.iter().rev()));
    let mut text = "Differences in strings:".to_owned();
    for (sign, lines) in [('-', actual), ('+', desired)] {
        for line in &lines[..lines.len() - end] {
            text.push_str(&format!("\n{sign} {line}"));
        }
    }
    panic!("{text}");
}
