//! Digits of a single number: `format_float_positional` and `format_float_scientific` of
//! `_core/arrayprint.py`.

use std::str::FromStr;

use rustynumpy_math::dragon4::{CutoffMode, DigitMode, Options, TrimMode};

use super::floating::{Real, c_int};
use crate::datetime::calendar::{DateTimeItem, TimeDeltaItem, datetime_item, timedelta_item};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::object;
use crate::operand::{Operand, WeakScalar};
use crate::pytext;
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// What to do with zeros at the end of the digits.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Trim {
    /// `'k'`: keep them, and the point.
    #[default]
    Keep,
    /// `'.'`: remove them, but keep the point.
    KeepPoint,
    /// `'0'`: remove all but one after the point, and add that one if it is missing.
    KeepOneZero,
    /// `'-'`: remove them and a point at the end.
    All,
}

impl FromStr for Trim {
    type Err = Error;
    fn from_str(s: &str) -> Result<Trim> {
        Ok(match s {
            "k" => Trim::Keep,
            "." => Trim::KeepPoint,
            "0" => Trim::KeepOneZero,
            "-" => Trim::All,
            // NumPy says `%100S` here, which pads the text to 100 characters.
            _ => bail!(Type, "if supplied, trim must be 'k', '.', '0' or '-' found `{s:>100}`"),
        })
    }
}

impl From<Trim> for TrimMode {
    fn from(trim: Trim) -> TrimMode {
        match trim {
            Trim::Keep => TrimMode::None,
            Trim::KeepPoint => TrimMode::Zeros,
            Trim::KeepOneZero => TrimMode::LeaveOneZero,
            Trim::All => TrimMode::DptZeros,
        }
    }
}

/// Optional arguments of [`format_float_positional_with`].
#[derive(Clone, Debug)]
pub struct FormatFloatPositionalOpts {
    /// At most that many digits.
    pub precision: Option<isize>,
    /// Print the shortest digits that identify the number. Otherwise print its exact value,
    /// rounded to `precision` digits, which must be given then.
    pub unique: bool,
    /// `precision` and `min_digits` count digits after the point, not significant digits.
    pub fractional: bool,
    pub trim: Trim,
    /// Write `+` in front of positive numbers.
    pub sign: bool,
    /// Fill up with spaces until that many characters come before the point.
    pub pad_left: Option<isize>,
    /// Fill up with spaces until that many characters come after the point.
    pub pad_right: Option<isize>,
    /// With `unique`, print at least that many digits.
    pub min_digits: Option<isize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FormatFloatPositionalOpts {
    fn default() -> Self {
        FormatFloatPositionalOpts {
            precision: None,
            unique: true,
            fractional: true,
            trim: Trim::Keep,
            sign: false,
            pad_left: None,
            pad_right: None,
            min_digits: None,
            __more: (),
        }
    }
}

/// Optional arguments of [`format_float_scientific_with`].
#[derive(Clone, Debug)]
pub struct FormatFloatScientificOpts {
    /// At most that many digits after the point.
    pub precision: Option<isize>,
    /// Print the shortest digits that identify the number. Otherwise print its exact value,
    /// rounded to `precision` digits, which must be given then.
    pub unique: bool,
    pub trim: Trim,
    /// Write `+` in front of positive numbers.
    pub sign: bool,
    /// Fill up with spaces until that many characters come before the point.
    pub pad_left: Option<isize>,
    /// Print at least that many digits of the exponent, by default 2.
    pub exp_digits: Option<isize>,
    /// With `unique`, print at least that many digits.
    pub min_digits: Option<isize>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FormatFloatScientificOpts {
    fn default() -> Self {
        FormatFloatScientificOpts {
            precision: None,
            unique: true,
            trim: Trim::Keep,
            sign: false,
            pad_left: None,
            exp_digits: None,
            min_digits: None,
            __more: (),
        }
    }
}

/// `_none_or_positive_arg`
fn positive(v: Option<isize>, name: &str) -> Result<isize> {
    match v {
        None => Ok(-1),
        Some(v) if v < 0 => Err(err!(Value, "{name} must be >= 0")),
        Some(v) => Ok(v),
    }
}

/// Convert to the dragon4 options and check the digits.
fn digits(
    (precision, min_digits): (isize, isize),
    unique: bool,
    sign: bool,
    trim: Trim,
) -> Result<Options> {
    if min_digits > 0 && precision > 0 && min_digits > precision {
        bail!(Value, "min_digits must be less than or equal to precision");
    }
    let options = Options {
        digit_mode: if unique { DigitMode::Unique } else { DigitMode::Exact },
        precision: c_int(precision)?,
        min_digits: c_int(min_digits)?,
        sign,
        trim: trim.into(),
        ..Options::default()
    };
    Ok(options)
}

/// The number as NumPy's C code reads it: floats keep their type, everything else becomes a
/// `float` if Python can do that.
///
/// Arrays without axes stand for NumPy's scalars. (Python converts such arrays to `float`, so
/// that `np.array(0.1, "f4")` has the digits of a double there.)
fn to_real(x: &Operand) -> Result<Real> {
    let a = match x {
        Operand::Weak(WeakScalar::Float(v)) => return Ok(Real::Double(*v)),
        Operand::Weak(WeakScalar::Int(v)) => return Ok(Real::Double(v.to_f64()?)),
        Operand::Weak(WeakScalar::Complex(_)) => bail!(Type, "must be real number, not complex"),
        Operand::Array(a) => a,
    };
    if a.ndim() > 0 {
        bail!(Type, "only 0-dimensional arrays can be converted to Python scalars");
    }
    let not_a_number = |name: &str| {
        Err(err!(Type, "float() argument must be a string or a real number, not '{name}'"))
    };
    Ok(match a.to_scalar()? {
        Scalar::F16(v) => Real::Half(v),
        Scalar::F32(v) => Real::Single(v),
        Scalar::F64(v) | Scalar::LongDouble(v) => Real::Double(v),
        Scalar::Object(o) => {
            let mut v = 0.0f64;
            // SAFETY: `v` is an element of this dtype.
            unsafe {
                object::runtime().store(&o, &DType::F64, std::ptr::from_mut(&mut v).cast())?;
            }
            Real::Double(v)
        }
        Scalar::Str(v) => Real::Double(pytext::float_from_str(&v)?),
        Scalar::Bytes(v) => Real::Double(pytext::float_from_bytes(&v)?),
        Scalar::VString(Some(v)) => {
            let chars: Vec<u32> = v.chars().map(u32::from).collect();
            Real::Double(pytext::float_from_str(&chars)?)
        }
        Scalar::DateTime(v, meta) => match datetime_item(v, meta)? {
            DateTimeItem::None => return not_a_number("NoneType"),
            DateTimeItem::Int(v) => Real::Double(v as f64),
            DateTimeItem::Date(_) => return not_a_number("datetime.date"),
            DateTimeItem::DateTime(_) => return not_a_number("datetime.datetime"),
        },
        Scalar::TimeDelta(v, meta) => match timedelta_item(v, meta)? {
            TimeDeltaItem::None => return not_a_number("NoneType"),
            TimeDeltaItem::Int(v) => Real::Double(v as f64),
            TimeDeltaItem::Delta(_) => return not_a_number("datetime.timedelta"),
        },
        Scalar::Void(v) if v.dtype().has_fields() => return not_a_number("tuple"),
        Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
            // SAFETY: the bytes of the element.
            let bytes = unsafe { std::slice::from_raw_parts(v.data_ptr(), v.itemsize()) };
            Real::Double(pytext::float_from_bytes(bytes)?)
        }
        Scalar::C64(v) => {
            complex_warning()?;
            Real::Double(v.re.into())
        }
        Scalar::C128(v) | Scalar::CLongDouble(v) => {
            complex_warning()?;
            Real::Double(v.re)
        }
        _ => Real::Double(a.astype(DType::F64)?.item()?),
    })
}

fn complex_warning() -> Result<()> {
    warnings::warn(Category::Complex, "Casting complex values to real discards the imaginary part")
}

/// The shortest digits of a number that identify it among the numbers of its type, without
/// exponent: `np.format_float_positional(x)`.
///
/// ```
/// use rustynumpy_core::printing::format_float_positional;
/// use rustynumpy_core::Scalar;
///
/// assert_eq!(format_float_positional(0.1).unwrap(), "0.1");
/// assert_eq!(format_float_positional(Scalar::F32(16777216.0)).unwrap(), "16777216.");
/// ```
pub fn format_float_positional(x: impl Into<Operand>) -> Result<String> {
    format_float_positional_with(x, &FormatFloatPositionalOpts::default())
}

/// `np.format_float_positional` with all options.
///
/// Raises `ValueError` for negative numbers of digits or characters, `TypeError` if `unique` is
/// off without a `precision` and for what is no real number, and `RuntimeError` for texts of
/// more than 16383 characters.
///
/// ```
/// use rustynumpy_core::printing::{FormatFloatPositionalOpts, format_float_positional_with};
///
/// let opts = FormatFloatPositionalOpts {
///     precision: Some(20),
///     unique: false,
///     ..Default::default()
/// };
/// assert_eq!(format_float_positional_with(0.1, &opts).unwrap(), "0.10000000000000000555");
/// ```
pub fn format_float_positional_with(
    x: impl Into<Operand>,
    opts: &FormatFloatPositionalOpts,
) -> Result<String> {
    let precision = positive(opts.precision, "precision")?;
    let pad_left = positive(opts.pad_left, "pad_left")?;
    let pad_right = positive(opts.pad_right, "pad_right")?;
    let min_digits = positive(opts.min_digits, "min_digits")?;
    if !opts.fractional && precision == 0 {
        bail!(Value, "precision must be greater than 0 if fractional=False");
    }
    let mut options = digits((precision, min_digits), opts.unique, opts.sign, opts.trim)?;
    options.pad_left = c_int(pad_left)?;
    options.pad_right = c_int(pad_right)?;
    options.cutoff_mode =
        if opts.fractional { CutoffMode::FractionLength } else { CutoffMode::TotalLength };
    if !opts.unique && precision < 0 {
        bail!(Type, "in non-unique mode `precision` must be supplied");
    }
    to_real(&x.into())?.positional(&options)
}

/// The shortest digits of a number that identify it among the numbers of its type, with
/// exponent: `np.format_float_scientific(x)`.
pub fn format_float_scientific(x: impl Into<Operand>) -> Result<String> {
    format_float_scientific_with(x, &FormatFloatScientificOpts::default())
}

/// `np.format_float_scientific` with all options. Fails like [`format_float_positional_with`].
///
/// ```
/// use rustynumpy_core::printing::{FormatFloatScientificOpts, format_float_scientific_with};
///
/// let opts = FormatFloatScientificOpts { exp_digits: Some(4), ..Default::default() };
/// assert_eq!(format_float_scientific_with(1.23e24, &opts).unwrap(), "1.23e+0024");
/// ```
pub fn format_float_scientific_with(
    x: impl Into<Operand>,
    opts: &FormatFloatScientificOpts,
) -> Result<String> {
    let precision = positive(opts.precision, "precision")?;
    let pad_left = positive(opts.pad_left, "pad_left")?;
    let exp_digits = positive(opts.exp_digits, "exp_digits")?;
    let min_digits = positive(opts.min_digits, "min_digits")?;
    let mut options = digits((precision, min_digits), opts.unique, opts.sign, opts.trim)?;
    options.pad_left = c_int(pad_left)?;
    options.exp_digits = c_int(exp_digits)?;
    if !opts.unique && precision < 0 {
        bail!(Type, "in non-unique mode `precision` must be supplied");
    }
    to_real(&x.into())?.scientific(&options)
}
