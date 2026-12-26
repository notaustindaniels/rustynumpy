//! Checks of single objects: `assert_equal`, `assert_almost_equal` and `assert_approx_equal`.

use rustynumpy_core::args::Order;
use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pytext::{float_from_str, parse_float, parse_float_bytes, repr_bytes};
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{
    Error, ErrorKind, NdArray, Operand, Result, Scalar, bail, err, errstate, umath,
};
use rustynumpy_math::fpe::FpFlags;

use super::arrays::{check_opaque_equal, tolerance};
use super::difflib::compare_lines;
use super::item::{Item, lookup, python_type_name};
use super::message::{BuildErrMsgOpts, build_err_msg_with};
use super::pprint::pretty;
use super::text::{quoted, split_lines, strip_end};
use super::{
    ArrayAlmostEqualOpts, AssertionError, EqualOpts, check_array_almost_equal_with,
    check_array_equal_with, failure, pass,
};
use crate::statistics::scalars::{divide, multiply, subtract};

/// Are two objects equal? Lists, tuples and dicts are compared item by item, and arrays by
/// [`check_array_equal`](super::check_array_equal). NaNs are equal, but positive and negative
/// zeros are not.
///
/// ```
/// use rustynumpy_lib::testing::check_equal;
///
/// assert!(check_equal([1.0, f64::NAN], (1, f64::NAN)).is_ok());
/// let error = check_equal([4, 5], [4, 6]).unwrap_err();
/// assert_eq!(error.to_string(), "\nItems are not equal:\nitem=1\n\n ACTUAL: 5\n DESIRED: 6");
/// ```
pub fn check_equal(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
) -> Result<(), AssertionError> {
    check_equal_with(actual, desired, &EqualOpts::default())
}

/// [`check_equal`] with keyword arguments.
pub fn check_equal_with(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
    opts: &EqualOpts,
) -> Result<(), AssertionError> {
    items_equal(actual.into(), desired.into(), opts)
}

fn items_equal(actual: Item, desired: Item, opts: &EqualOpts) -> Result<()> {
    let (actual, desired) = (actual.unboxed()?, desired.unboxed()?);
    let EqualOpts { err_msg, verbose, .. } = opts;
    // Neither the lengths nor the items of containers are compared strictly.
    let nested = |prefix: String| EqualOpts {
        err_msg: format!("{prefix}{err_msg}"),
        verbose: *verbose,
        ..Default::default()
    };
    if let Item::Dict(desired) = &desired {
        let Item::Dict(actual) = &actual else { return Err(failure(actual.type_repr())) };
        items_equal(actual.len().into(), desired.len().into(), &nested(String::new()))?;
        for (key, value) in desired {
            let Some(found) = lookup(actual, key)? else { return Err(failure(key.repr()?)) };
            items_equal(found.clone(), value.clone(), &nested(format!("key={}\n", key.repr()?)))?;
        }
        return Ok(());
    }
    if let (Some(actual), Some(desired)) = (actual.sequence(), desired.sequence()) {
        items_equal(actual.len().into(), desired.len().into(), &nested(String::new()))?;
        for (i, (actual, desired)) in actual.iter().zip(desired).enumerate() {
            items_equal(actual.clone(), desired.clone(), &nested(format!("item={i}\n")))?;
        }
        return Ok(());
    }
    if matches!(actual, Item::Array(_)) || matches!(desired, Item::Array(_)) {
        if actual.is_opaque() || desired.is_opaque() {
            return check_opaque_equal(&actual, &desired, opts);
        }
        return check_array_equal_with(actual.to_array()?, desired.to_array()?, opts);
    }

    let message_opts = BuildErrMsgOpts { verbose: *verbose, ..Default::default() };
    let message = build_err_msg_with([&actual, &desired], err_msg, &message_opts)?;
    let failed = || Err(failure(message.clone()));

    if is_any_complex(&actual, &desired, Error::is_type_error)? {
        // Whatever cannot be in an array of numbers is different from all of them.
        if actual.is_opaque() || desired.is_opaque() {
            return failed();
        }
        let ((x_real, x_imag), (y_real, y_imag)) = (actual.parts()?, desired.parts()?);
        let default = EqualOpts::default();
        let equal = items_equal(x_real, y_real, &default)
            .and_then(|()| items_equal(x_imag, y_imag, &default));
        match equal {
            Err(e) if e.kind() == ErrorKind::Assertion => return failed(),
            result => result?,
        }
    }
    // A number is not equal to a list with this number.
    if desired.is_scalar() != actual.is_scalar() {
        return failed();
    }
    let is_time = |v: &Item| matches!(v, Item::Scalar(s) if s.num().is_datetime());
    if is_time(&desired)
        && is_time(&actual)
        && desired.is_nat() == Some(true)
        && actual.is_nat() == Some(true)
    {
        return if desired.type_name() == actual.type_name() { Ok(()) } else { failed() };
    }
    if let (Some(desired_is_nan), Some(actual_is_nan)) = (desired.is_nan(), actual.is_nan()) {
        if desired_is_nan && actual_is_nan {
            return Ok(());
        }
        if let (Some(x), Some(y)) = (sign_of_zero(&actual), sign_of_zero(&desired))
            && x != y
        {
            return failed();
        }
    }
    if desired.equals(&actual)? { Ok(()) } else { failed() }
}

/// `np.iscomplexobj(a) or np.iscomplexobj(b)`, but false if one of the two lists is no array.
/// `ignores` tells which errors mean the same.
fn is_any_complex(a: &Item, b: &Item, ignores: impl Fn(&Error) -> bool) -> Result<bool> {
    match a.is_complex().and_then(|is_complex| Ok(is_complex || b.is_complex()?)) {
        Err(e) if e.kind() == ErrorKind::Value || ignores(&e) => Ok(false),
        result => result,
    }
}

/// Does this zero have a minus sign? `None` for other numbers and for complex ones.
fn sign_of_zero(item: &Item) -> Option<bool> {
    match item.number()? {
        WeakScalar::Int(v) if v.is_zero() => Some(false),
        WeakScalar::Float(v) if v == 0.0 => Some(v.is_sign_negative()),
        _ => None,
    }
}

/// `np.testing.print_assert_equal`: are two objects equal? In contrast to [`check_equal`] this is
/// what `==` says, so NaNs are not equal, and arrays with several elements are a `ValueError`.
pub fn check_print_equal(
    test_string: &str,
    actual: impl Into<Item>,
    desired: impl Into<Item>,
) -> Result<(), AssertionError> {
    let (actual, desired) = (actual.into().unboxed()?, desired.into().unboxed()?);
    if actual.equals(&desired)? {
        return Ok(());
    }
    let (actual, desired) = (pretty(&actual)?, pretty(&desired)?);
    Err(failure(format!("{test_string} failed\nACTUAL: \n{actual}DESIRED: \n{desired}")))
}

/// Keyword arguments of [`check_almost_equal_with`].
#[derive(Clone, Debug)]
pub struct AlmostEqualOpts {
    /// The numbers may differ by less than `1.5 * 10**-decimal`.
    pub decimal: i32,
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the numbers if the check fails? Arrays are always shown.
    pub verbose: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for AlmostEqualOpts {
    fn default() -> Self {
        AlmostEqualOpts { decimal: 7, err_msg: String::new(), verbose: true, __more: () }
    }
}

/// Do two numbers or arrays agree to 7 decimals? They may differ by less than `1.5e-7`.
/// Prefer [`check_allclose`](super::check_allclose).
///
/// ```
/// use rustynumpy_lib::testing::{AlmostEqualOpts, check_almost_equal_with};
///
/// let opts = AlmostEqualOpts { decimal: 2, ..Default::default() };
/// assert!(check_almost_equal_with(0.123, 0.12, &opts).is_ok());
/// ```
pub fn check_almost_equal(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
) -> Result<(), AssertionError> {
    check_almost_equal_with(actual, desired, &AlmostEqualOpts::default())
}

/// [`check_almost_equal`] with keyword arguments.
pub fn check_almost_equal_with(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
    opts: &AlmostEqualOpts,
) -> Result<(), AssertionError> {
    items_almost_equal(&actual.into().unboxed()?, &desired.into().unboxed()?, opts)
}

fn items_almost_equal(actual: &Item, desired: &Item, opts: &AlmostEqualOpts) -> Result<()> {
    let AlmostEqualOpts { decimal, err_msg, verbose, __more: () } = opts;
    let failed = || {
        let opts = BuildErrMsgOpts {
            header: format!("Arrays are not almost equal to {decimal} decimals"),
            verbose: *verbose,
            ..Default::default()
        };
        Err(build_err_msg_with([actual, desired], err_msg, &opts).map_or_else(|e| e, failure))
    };
    if is_any_complex(actual, desired, |_| false)? {
        let ((x_real, x_imag), (y_real, y_imag)) = (actual.parts()?, desired.parts()?);
        let opts = AlmostEqualOpts { decimal: *decimal, ..Default::default() };
        let equal = items_almost_equal(&x_real, &y_real, &opts)
            .and_then(|()| items_almost_equal(&x_imag, &y_imag, &opts));
        match equal {
            Err(e) if e.kind() == ErrorKind::Assertion => return failed(),
            result => result?,
        }
    }
    let is_array = |v: &Item| matches!(v, Item::Array(_)) || v.sequence().is_some();
    if is_array(actual) || is_array(desired) {
        let opts = ArrayAlmostEqualOpts {
            decimal: *decimal,
            err_msg: err_msg.clone(),
            ..Default::default()
        };
        return check_array_almost_equal_with(actual.to_array()?, desired.to_array()?, &opts);
    }
    if let Some(equal) = special_equal(actual, desired) {
        return if equal? { Ok(()) } else { failed() };
    }
    let difference = difference(desired, actual)?;
    if exceeds(difference, tolerance(*decimal)?)? { failed() } else { Ok(()) }
}

/// Are NaN and infinity at the same places? `None` if both numbers are finite, or if one is no
/// number.
fn special_equal(actual: &Item, desired: &Item) -> Option<Result<bool>> {
    if desired.is_finite()? && actual.is_finite()? {
        return None;
    }
    let desired_is_nan = desired.is_nan()?;
    if desired_is_nan || actual.is_nan()? {
        return Some(Ok(desired_is_nan && actual.is_nan()?));
    }
    Some(desired.equals(actual))
}

/// `a - b`
fn difference(a: &Item, b: &Item) -> Result<Operand> {
    let is_python = |v: &Item| !matches!(v, Item::Scalar(_) | Item::Object(_));
    let is_no_number = |v: &Item| is_python(v) || v.is_numpy_text();
    if is_no_number(a) && is_no_number(b) {
        let (Some(x), Some(y)) = (a.number(), b.number()) else {
            let (a, b) = (a.type_name(), b.type_name());
            bail!(Type, "unsupported operand type(s) for -: '{a}' and '{b}'");
        };
        return subtract(x, y);
    }
    let is_object = |v: &Item| matches!(v, Item::None) || v.is_opaque();
    if is_object(a) || is_object(b) {
        let (a, b) = (python_type_name(a), python_type_name(b));
        bail!(Type, "unsupported operand type(s) for -: '{a}' and '{b}'");
    }
    let operand = |v: &Item, other: &Item| -> Result<Operand> {
        match (v, v.number(), other) {
            // Next to NumPy's numbers it is an integer.
            (Item::Bool(_), Some(v), Item::Scalar(other))
                if other.num().is_number() && !other.num().is_bool() =>
            {
                Ok(v.into())
            }
            _ => v.operand().map_or_else(|| Ok(v.to_array()?.into()), Ok),
        }
    };
    subtract(operand(a, b)?, operand(b, a)?)
}

/// `abs(v) >= np.float64(limit)`
fn exceeds(v: Operand, limit: f64) -> Result<bool> {
    let magnitude = match v {
        Operand::Weak(WeakScalar::Int(v)) => return Ok(v.to_f64()?.abs() >= limit),
        Operand::Weak(WeakScalar::Float(v)) => return Ok(v.abs() >= limit),
        Operand::Weak(WeakScalar::Complex(v)) => return Ok(v.re.hypot(v.im) >= limit),
        Operand::Array(a) => umath::absolute(a)?,
    };
    truth_value(&magnitude.rich_compare(&NdArray::from_elem(limit).into(), CmpOp::Ge)?)
}

/// Keyword arguments of [`check_approx_equal_with`].
#[derive(Clone, Debug)]
pub struct ApproxEqualOpts {
    /// Number of digits that must agree.
    pub significant: i32,
    /// Printed if the check fails.
    pub err_msg: String,
    /// Show the numbers if the check fails?
    pub verbose: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for ApproxEqualOpts {
    fn default() -> Self {
        ApproxEqualOpts { significant: 7, err_msg: String::new(), verbose: true, __more: () }
    }
}

/// Do two numbers agree to 7 significant digits? They may differ by less than `10**-6` in units
/// of the power of ten below their mean. Strings are converted to numbers.
/// Prefer [`check_allclose`](super::check_allclose).
///
/// ```
/// use rustynumpy_lib::testing::check_approx_equal;
/// assert!(check_approx_equal(0.12345677777777e-20, 0.1234567e-20).is_ok());
/// ```
pub fn check_approx_equal(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
) -> Result<(), AssertionError> {
    check_approx_equal_with(actual, desired, &ApproxEqualOpts::default())
}

/// [`check_approx_equal`] with keyword arguments.
pub fn check_approx_equal_with(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
    opts: &ApproxEqualOpts,
) -> Result<(), AssertionError> {
    let ApproxEqualOpts { significant, err_msg, verbose, __more: () } = opts;
    let (actual, desired) = (to_float(&actual.into())?, to_float(&desired.into())?);
    if desired == actual {
        return Ok(());
    }
    // NumPy's numbers, whose operators report errors as "scalar divide"
    let scalar = |v: f64| Operand::from(NdArray::from_elem(v));
    let scale = errstate::ignoring(FpFlags::INVALID, || {
        let sum = crate::statistics::scalars::add(scalar(desired.abs()), scalar(actual.abs()))?;
        umath::power(10, umath::floor(umath::log10(multiply(0.5, sum)?)?)?)
    })?;
    let desired_digits = divide(desired, &scale)?;
    let actual_digits = divide(actual, &scale)?;
    let failed = || {
        let opts = BuildErrMsgOpts {
            header: format!("Items are not equal to {significant} significant digits:"),
            verbose: *verbose,
            ..Default::default()
        };
        Err(build_err_msg_with([actual, desired], err_msg, &opts).map_or_else(|e| e, failure))
    };
    if !(desired.is_finite() && actual.is_finite()) {
        // Infinities that are equal have been handled above.
        return if desired.is_nan() && actual.is_nan() { Ok(()) } else { failed() };
    }
    let difference = subtract(desired_digits, actual_digits)?;
    let limit = umath::power(10.0, 1.0 - f64::from(*significant))?.item::<f64>()?;
    if exceeds(difference, limit)? { failed() } else { Ok(()) }
}

/// `float(item)`
fn to_float(item: &Item) -> Result<f64> {
    let item = item.clone().unboxed()?;
    let no_float = |name: &str| {
        Error::type_(format!("float() argument must be a string or a real number, not '{name}'"))
    };
    if let Item::Array(a) = &item {
        if a.ndim() > 0 {
            bail!(Type, "only 0-dimensional arrays can be converted to Python scalars");
        }
        return match a.to_scalar()? {
            Scalar::Str(v) => float_from_str(&v),
            Scalar::Bytes(v) => bytes_to_float(&v, &repr_bytes(&v)),
            v if v.num().is_complex() => Err(no_float("complex")),
            v => to_float(&v.into()),
        };
    }
    match (&item, item.number()) {
        (Item::Scalar(_), Some(WeakScalar::Complex(v))) => {
            let message = "Casting complex values to real discards the imaginary part";
            warn(Category::Complex, message)?;
            Ok(v.re)
        }
        (_, Some(WeakScalar::Complex(_))) => Err(no_float("complex")),
        (_, Some(WeakScalar::Float(v))) => Ok(v),
        (_, Some(WeakScalar::Int(v))) => v.to_f64(),
        (Item::Str(v), _) => float_from_str(&v.chars().map(u32::from).collect::<Vec<_>>()),
        (Item::Scalar(Scalar::Str(v)), _) => {
            let no_number = |repr| err!(Value, "could not convert string to float: {repr}");
            parse_float(v).map_or_else(|| Err(no_number(item.repr()?)), Ok)
        }
        (Item::Bytes(v) | Item::Scalar(Scalar::Bytes(v)), _) => bytes_to_float(v, &item.repr()?),
        (Item::Scalar(Scalar::Void(v)), _) if v.dtype().fields().is_none() => {
            let v = v.tobytes(Order::C)?;
            bytes_to_float(&v, &repr_bytes(&v))
        }
        (Item::Object(v), _) => {
            let a = NdArray::from_scalar(&Scalar::Object(v.clone()));
            a.astype(rustynumpy_core::DType::F64)?.item()
        }
        (Item::Scalar(v @ (Scalar::DateTime(ticks, _) | Scalar::TimeDelta(ticks, _))), _)
            if python_type_name(&v.into()) == "int" =>
        {
            Ok(*ticks as f64)
        }
        _ => Err(no_float(&python_type_name(&item))),
    }
}

/// `float` of `bytes` with this `repr`
fn bytes_to_float(v: &[u8], repr: &str) -> Result<f64> {
    parse_float_bytes(v).ok_or_else(|| err!(Value, "could not convert string to float: {repr}"))
}

/// Are two strings equal? The text of the error shows the lines that differ. Objects that are no
/// strings fail with the name of their type.
///
/// ```
/// use rustynumpy_lib::testing::check_string_equal;
///
/// assert!(check_string_equal("abc", "abc").is_ok());
/// let error = check_string_equal("foobar", "foobaz").unwrap_err();
/// assert_eq!(
///     error.to_string(),
///     "Differences in strings:\n- foobar?      ^\n+ foobaz?      ^"
/// );
/// ```
pub fn check_string_equal(
    actual: impl Into<Item>,
    desired: impl Into<Item>,
) -> Result<(), AssertionError> {
    let (actual, desired) = (to_string(actual.into())?, to_string(desired.into())?);
    if actual == desired {
        return Ok(());
    }
    let lines = compare_lines(&split_lines(&actual, true), &split_lines(&desired, true));
    let mut lines = lines.iter().map(String::as_str).peekable();
    let exhausted = || Error::index("pop from empty list");
    let mut differences = String::new();
    while let Some(old) = lines.next() {
        if old.starts_with("  ") {
            continue;
        }
        if !old.starts_with("- ") {
            return Err(failure(quoted(old)));
        }
        let mut change = old.to_owned();
        let mut new = lines.next().ok_or_else(exhausted)?;
        if new.starts_with("? ") {
            change.push_str(new);
            new = lines.next().ok_or_else(exhausted)?;
        }
        if !new.starts_with("+ ") {
            return Err(failure(quoted(new)));
        }
        change.push_str(new);
        if let Some(marks) = lines.next_if(|line| line.starts_with("? ")) {
            change.push_str(marks);
        }
        if new[2..] != old[2..] {
            differences.push_str(&change);
        }
    }
    if differences.is_empty() {
        return Ok(());
    }
    Err(failure(format!("Differences in strings:\n{}", strip_end(&differences))))
}

fn to_string(item: Item) -> Result<String> {
    match item.unboxed()? {
        Item::Str(v) => Ok(v),
        Item::Scalar(Scalar::Str(v)) => {
            let text: Option<String> = v.iter().map(|&c| char::from_u32(c)).collect();
            text.ok_or_else(|| Error::not_implemented("strings with surrogates"))
        }
        item => Err(failure(item.type_repr())),
    }
}

macro_rules! assertions {
    ($($name:ident = $check:ident, $with:ident = $check_with:ident($opts:ident);)*) => {$(
        #[doc = concat!("[`", stringify!($check), "`] that panics.")]
        #[track_caller]
        pub fn $name(actual: impl Into<Item>, desired: impl Into<Item>) {
            pass($check(actual, desired))
        }

        #[doc = concat!("[`", stringify!($check_with), "`] that panics.")]
        #[track_caller]
        pub fn $with(actual: impl Into<Item>, desired: impl Into<Item>, opts: &$opts) {
            pass($check_with(actual, desired, opts))
        }
    )*};
}
assertions! {
    assert_equal = check_equal, assert_equal_with = check_equal_with(EqualOpts);
    assert_almost_equal = check_almost_equal,
        assert_almost_equal_with = check_almost_equal_with(AlmostEqualOpts);
    assert_approx_equal = check_approx_equal,
        assert_approx_equal_with = check_approx_equal_with(ApproxEqualOpts);
}

/// [`check_print_equal`] that panics.
#[track_caller]
pub fn print_assert_equal(test_string: &str, actual: impl Into<Item>, desired: impl Into<Item>) {
    pass(check_print_equal(test_string, actual, desired))
}

/// [`check_string_equal`] that panics.
#[track_caller]
pub fn assert_string_equal(actual: impl Into<Item>, desired: impl Into<Item>) {
    pass(check_string_equal(actual, desired))
}
