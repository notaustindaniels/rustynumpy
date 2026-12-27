//! Dragon4: exact and shortest decimal output of floating point numbers.
//!
//! Port of `numpy/_core/src/multiarray/dragon4.c` and `dragon4.h`, NumPy's
//! extended version of Ryan Juckett's implementation of the algorithm by Steele &
//! White and Burger & Dybvig, and of `format_float_positional` and
//! `format_float_scientific` from `numpy/_core/arrayprint.py`.
//!
//! The digit generation is written once over a small big-number interface and
//! runs on `u128` for ordinary magnitudes and on a stack allocated `BigInt` for
//! the rest.  Both give the digits of the C code.

use crate::error::{Error, ErrorKind};
use rnp_math::f16;
use std::cmp::Ordering;

/// Which digits to generate.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DigitMode {
    /// The fewest digits that tell the value apart from its neighbours.
    #[default]
    Unique,
    /// The digits of the exact value of the number, correctly rounded.
    Exact,
}

/// What [`Dragon4Options::precision`] and [`Dragon4Options::min_digits`] count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutoffMode {
    /// All significant digits (`fractional=False`).
    TotalLength,
    /// The digits after the decimal point (`fractional=True`).
    #[default]
    FractionLength,
}

/// What happens to trailing zeros and the decimal point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TrimMode {
    /// `'k'`: keep trailing zeros, keep the decimal point.
    #[default]
    None,
    /// `'0'`: trim all but the zero after the decimal point, inserting it if it
    /// is missing.
    LeaveOneZero,
    /// `'.'`: trim all trailing zeros, keep the decimal point.
    Zeros,
    /// `'-'`: trim trailing zeros and a trailing decimal point.
    DptZeros,
}

impl TrimMode {
    /// Parses the `trim` argument of the Python functions.
    ///
    /// ```
    /// use rnp_format::dragon4::TrimMode;
    /// assert_eq!(TrimMode::from_char('-'), Some(TrimMode::DptZeros));
    /// assert_eq!(TrimMode::from_char('x'), None);
    /// ```
    pub const fn from_char(trim: char) -> Option<TrimMode> {
        match trim {
            'k' => Some(TrimMode::None),
            '0' => Some(TrimMode::LeaveOneZero),
            '.' => Some(TrimMode::Zeros),
            '-' => Some(TrimMode::DptZeros),
            _ => None,
        }
    }
}

/// Precision and layout of a number (`Dragon4_Options`).
///
/// As in C, a negative number means "not set".  The default is the shortest
/// unique representation: `format_float_positional(x)` in Python.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dragon4Options {
    /// Shortest or exact digits.
    pub digit_mode: DigitMode,
    /// Meaning of `precision` and `min_digits` in positional notation.
    /// Scientific notation always counts the digits after the first one.
    pub cutoff_mode: CutoffMode,
    /// Maximum number of digits; required by [`DigitMode::Exact`].
    pub precision: i32,
    /// Minimum number of digits in [`DigitMode::Unique`].
    pub min_digits: i32,
    /// Print a `+` in front of positive numbers.
    pub sign: bool,
    /// Treatment of trailing zeros.
    pub trim: TrimMode,
    /// Pad with spaces until this many characters, including the sign, are left
    /// of the decimal point.
    pub pad_left: i32,
    /// Pad with spaces until this many characters are right of the decimal point.
    /// Only for positional notation.
    pub pad_right: i32,
    /// Pad the exponent with zeros to this many digits (at most 5).  Two digits if
    /// negative.  Only for scientific notation.
    pub exp_digits: i32,
}

impl Default for Dragon4Options {
    fn default() -> Self {
        Dragon4Options {
            digit_mode: DigitMode::Unique,
            cutoff_mode: CutoffMode::FractionLength,
            precision: -1,
            min_digits: -1,
            sign: false,
            trim: TrimMode::None,
            pad_left: -1,
            pad_right: -1,
            exp_digits: -1,
        }
    }
}

impl Dragon4Options {
    /// The options of the `str` of a floating point number: unique digits with the
    /// given treatment of zeros.
    pub(crate) const fn unique(trim: TrimMode, sign: bool) -> Dragon4Options {
        Dragon4Options {
            digit_mode: DigitMode::Unique,
            cutoff_mode: CutoffMode::TotalLength,
            precision: -1,
            min_digits: -1,
            sign,
            trim,
            pad_left: -1,
            pad_right: -1,
            exp_digits: -1,
        }
    }
}

/// Positional notation, e.g. `-12.5` (`dragon4_positional`).
///
/// Fails with a `RuntimeError` if the result would be longer than NumPy's buffer
/// of 16383 characters, and with a `TypeError` if [`DigitMode::Exact`] is used
/// without a precision.
///
/// ```
/// use rnp_format::dragon4::{DigitMode, Dragon4Options, dragon4_positional};
/// assert_eq!(dragon4_positional(0.1f32, &Dragon4Options::default()).unwrap(), "0.1");
/// let exact = Dragon4Options {
///     digit_mode: DigitMode::Exact,
///     precision: 10,
///     ..Default::default()
/// };
/// assert_eq!(dragon4_positional(0.1f32, &exact).unwrap(), "0.1000000015");
/// ```
pub fn dragon4_positional<T: Dragon4Float>(x: T, opts: &Dragon4Options) -> Result<String, Error> {
    let mut out = Vec::with_capacity(32);
    write_positional(&mut out, x, opts)?;
    Ok(into_string(out))
}

/// Scientific notation, e.g. `-1.25e+01` (`dragon4_scientific`).
///
/// Fails with a `TypeError` if [`DigitMode::Exact`] is used without a precision.
/// Unlike [`dragon4_positional`] it cuts off output that does not fit into NumPy's
/// buffer.
///
/// ```
/// use rnp_format::dragon4::{Dragon4Options, dragon4_scientific};
/// assert_eq!(dragon4_scientific(1250.0, &Dragon4Options::default()).unwrap(), "1.25e+03");
/// ```
pub fn dragon4_scientific<T: Dragon4Float>(x: T, opts: &Dragon4Options) -> Result<String, Error> {
    let mut out = Vec::with_capacity(32);
    write_scientific(&mut out, x, opts)?;
    Ok(into_string(out))
}

/// Appends the ASCII output of [`dragon4_positional`] to `out`.
///
/// What was appended before an error is unspecified.
pub fn write_positional<T: Dragon4Float>(
    out: &mut Vec<u8>,
    x: T,
    opts: &Dragon4Options,
) -> Result<(), Error> {
    check_precision(opts)?;
    match prepare(out, x, opts) {
        Some((sign, value)) => format_positional(out, &value, sign, opts),
        None => Ok(()),
    }
}

/// Appends the ASCII output of [`dragon4_scientific`] to `out`.
pub fn write_scientific<T: Dragon4Float>(
    out: &mut Vec<u8>,
    x: T,
    opts: &Dragon4Options,
) -> Result<(), Error> {
    check_precision(opts)?;
    if let Some((sign, value)) = prepare(out, x, opts) {
        format_scientific(out, &value, sign, opts);
    }
    Ok(())
}

/// Arguments of [`format_float_positional`] and [`format_float_scientific`], with
/// the defaults of the Python functions.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FormatFloatOptions {
    /// Maximum number of digits to print.
    pub precision: Option<u32>,
    /// Print the shortest unique representation, or the exact value.
    pub unique: bool,
    /// Whether the number of digits applies to the digits after the decimal point
    /// or to all significant digits.  Only for positional notation.
    pub fractional: bool,
    /// Treatment of trailing zeros.
    pub trim: TrimMode,
    /// Always print a sign.
    pub sign: bool,
    /// Pad the left side of the decimal point to this width.
    pub pad_left: Option<u32>,
    /// Pad the right side of the decimal point to this width.  Only for positional
    /// notation.
    pub pad_right: Option<u32>,
    /// Pad the exponent to this many digits.  Only for scientific notation.
    pub exp_digits: Option<u32>,
    /// Minimum number of digits to print.  Only has an effect if `unique` is set.
    pub min_digits: Option<u32>,
}

impl Default for FormatFloatOptions {
    fn default() -> Self {
        FormatFloatOptions {
            precision: None,
            unique: true,
            fractional: true,
            trim: TrimMode::None,
            sign: false,
            pad_left: None,
            pad_right: None,
            exp_digits: None,
            min_digits: None,
        }
    }
}

impl FormatFloatOptions {
    fn validate(&self, cutoff_mode: CutoffMode) -> Result<Dragon4Options, Error> {
        let int = |value: Option<u32>| match value {
            None => Ok(-1),
            // `np.format_float_*` lets the conversion to a C int fail.
            Some(value) => i32::try_from(value).map_err(|_| {
                Error::new(
                    ErrorKind::OverflowError,
                    "Python int too large to convert to C int",
                )
            }),
        };
        if let (Some(min_digits), Some(precision)) = (self.min_digits, self.precision)
            && precision > 0
            && min_digits > precision
        {
            return Err(Error::value(
                "min_digits must be less than or equal to precision",
            ));
        }
        Ok(Dragon4Options {
            digit_mode: if self.unique {
                DigitMode::Unique
            } else {
                DigitMode::Exact
            },
            cutoff_mode,
            precision: int(self.precision)?,
            min_digits: int(self.min_digits)?,
            sign: self.sign,
            trim: self.trim,
            pad_left: int(self.pad_left)?,
            pad_right: int(self.pad_right)?,
            exp_digits: int(self.exp_digits)?,
        })
    }
}

/// `numpy.format_float_positional`.
///
/// ```
/// use rnp_format::dragon4::{FormatFloatOptions, TrimMode, format_float_positional};
/// let opts = FormatFloatOptions { precision: Some(3), ..Default::default() };
/// assert_eq!(format_float_positional(std::f64::consts::PI, &opts).unwrap(), "3.142");
/// let opts = FormatFloatOptions { trim: TrimMode::DptZeros, ..Default::default() };
/// assert_eq!(format_float_positional(1000.0, &opts).unwrap(), "1000");
/// ```
pub fn format_float_positional<T: Dragon4Float>(
    x: T,
    opts: &FormatFloatOptions,
) -> Result<String, Error> {
    if !opts.fractional && opts.precision == Some(0) {
        return Err(Error::value(
            "precision must be greater than 0 if fractional=False",
        ));
    }
    let cutoff_mode = if opts.fractional {
        CutoffMode::FractionLength
    } else {
        CutoffMode::TotalLength
    };
    dragon4_positional(x, &opts.validate(cutoff_mode)?)
}

/// `numpy.format_float_scientific`.
///
/// ```
/// use rnp_format::dragon4::{FormatFloatOptions, format_float_scientific};
/// let opts = FormatFloatOptions { exp_digits: Some(4), ..Default::default() };
/// assert_eq!(format_float_scientific(1.23e24, &opts).unwrap(), "1.23e+0024");
/// ```
pub fn format_float_scientific<T: Dragon4Float>(
    x: T,
    opts: &FormatFloatOptions,
) -> Result<String, Error> {
    dragon4_scientific(x, &opts.validate(CutoffMode::TotalLength)?)
}

/// The first `count` digits of the exact value of `x`, correctly rounded, and the
/// base 10 exponent of the first one.  Trailing zeros may be missing.
pub(crate) fn exact_digits(x: f64, count: usize) -> (Vec<u8>, i32) {
    let mut out = Vec::with_capacity(count.min(32));
    let exponent = match x.decompose().class {
        Class::Finite(value) => generate_digits(
            &mut out,
            &value,
            DigitMode::Exact,
            CutoffMode::TotalLength,
            count as i32,
            -1,
            BUFFER_SIZE,
        ),
        Class::Nan | Class::Infinite => unreachable!("only finite numbers have digits"),
    };
    (out, exponent)
}

/// Size of the buffer that the C code prints into, including the final NUL.
const BUFFER_SIZE: i32 = 16384;

fn too_large() -> Error {
    Error::new(ErrorKind::RuntimeError, "Float formatting result too large")
}

fn check_precision(opts: &Dragon4Options) -> Result<(), Error> {
    if opts.digit_mode == DigitMode::Exact && opts.precision < 0 {
        return Err(Error::new(
            ErrorKind::TypeError,
            "in non-unique mode `precision` must be supplied",
        ));
    }
    Ok(())
}

pub(crate) fn into_string(ascii: Vec<u8>) -> String {
    String::from_utf8(ascii).expect("number formatting emits ASCII only")
}

use sealed::Sealed;

mod sealed {
    use super::Decomposed;

    pub trait Sealed {
        fn decompose(self) -> Decomposed;
    }
}

/// The floating point types that can be formatted: [`f16`](struct@f16), [`f32`] and [`f64`].
pub trait Dragon4Float: Copy + sealed::Sealed {}

impl Dragon4Float for f16 {}
impl Dragon4Float for f32 {}
impl Dragon4Float for f64 {}

rnp_math::extended_only! {
    impl Dragon4Float for rnp_math::LongDouble {}
    impl sealed::Sealed for rnp_math::LongDouble {
        fn decompose(self)->Decomposed {
            decompose(self.to_bits(),Self::FRACTION_BITS,15)
        }
    }
}

impl sealed::Sealed for f16 {
    #[inline]
    fn decompose(self) -> Decomposed {
        decompose(self.to_bits() as u128, 10, 5)
    }
}

impl sealed::Sealed for f32 {
    #[inline]
    fn decompose(self) -> Decomposed {
        decompose(self.to_bits() as u128, 23, 8)
    }
}

impl sealed::Sealed for f64 {
    #[inline]
    fn decompose(self) -> Decomposed {
        decompose(u128::from(self.to_bits()), 52, 11)
    }
}

/// The parts of an IEEE number.
#[derive(Clone, Copy)]
pub struct Decomposed {
    negative: bool,
    class: Class,
}

#[derive(Clone, Copy)]
enum Class {
    Nan,
    Infinite,
    Finite(Finite),
}

/// The value `mantissa * 2^exponent`.
#[derive(Clone, Copy)]
struct Finite {
    mantissa: u128,
    exponent: i32,
    /// Index of the highest set bit of the mantissa.
    mantissa_bit: u32,
    /// Whether the next larger value is twice as far away as the next smaller one.
    unequal_margins: bool,
}

/// Takes the bits of an IEEE interchange format apart, like the
/// `Dragon4_PrintFloat_IEEE_binary*` functions.
#[inline]
fn decompose(bits: u128, mantissa_bits: u32, exponent_bits: u32) -> Decomposed {
    let max_exponent = (1u128 << exponent_bits) - 1;
    let bias = (max_exponent >> 1) as i32;
    let mantissa = bits & ((1 << mantissa_bits) - 1);
    let exponent = (bits >> mantissa_bits) & max_exponent;
    let negative = bits >> (mantissa_bits + exponent_bits) != 0;
    let class = if exponent == max_exponent {
        if mantissa == 0 {
            Class::Infinite
        } else {
            Class::Nan
        }
    } else if exponent != 0 {
        Class::Finite(Finite {
            mantissa: mantissa | 1 << mantissa_bits,
            exponent: exponent as i32 - bias - mantissa_bits as i32,
            mantissa_bit: mantissa_bits,
            unequal_margins: exponent != 1 && mantissa == 0,
        })
    } else {
        Class::Finite(Finite {
            mantissa,
            exponent: 1 - bias - mantissa_bits as i32,
            mantissa_bit: 127 - (mantissa | 1).leading_zeros(),
            unequal_margins: false,
        })
    };
    Decomposed { negative, class }
}

/// Prints infinities and NaNs.  Finite values are returned with their sign.
#[inline]
fn prepare<T: Dragon4Float>(
    out: &mut Vec<u8>,
    x: T,
    opts: &Dragon4Options,
) -> Option<(Option<u8>, Finite)> {
    let Decomposed { negative, class } = x.decompose();
    let sign = if negative {
        Some(b'-')
    } else if opts.sign {
        Some(b'+')
    } else {
        None
    };
    match class {
        Class::Finite(value) => return Some((sign, value)),
        // The sign of a NaN is not shown.
        Class::Nan => out.extend_from_slice(b"nan"),
        Class::Infinite => {
            out.extend(sign);
            out.extend_from_slice(b"inf");
        }
    }
    None
}

/// Inserts `count` copies of `byte` at `index`.
fn insert_repeated(out: &mut Vec<u8>, index: usize, byte: u8, count: usize) {
    let old_len = out.len();
    out.resize(old_len + count, byte);
    out.copy_within(index..old_len, index + count);
    out[index..index + count].fill(byte);
}

fn push_repeated(out: &mut Vec<u8>, byte: u8, count: usize) {
    out.resize(out.len() + count, byte);
}

/// Positional notation: `ddddd.dddd` (`FormatPositional`).
fn format_positional(
    out: &mut Vec<u8>,
    value: &Finite,
    sign: Option<u8>,
    opts: &Dragon4Options,
) -> Result<(), Error> {
    const MAX_PRINT_LEN: i32 = BUFFER_SIZE - 1;
    let base = out.len();
    // Number of characters that still fit.
    let room = |out: &Vec<u8>| MAX_PRINT_LEN - (out.len() - base) as i32;

    out.extend(sign);
    let has_sign = sign.is_some() as i32;
    let digits_start = out.len();
    let print_exponent = generate_digits(
        out,
        value,
        opts.digit_mode,
        opts.cutoff_mode,
        opts.precision,
        opts.min_digits,
        MAX_PRINT_LEN - has_sign,
    );
    let num_digits = (out.len() - digits_start) as i32;

    let num_whole_digits;
    // The number of digits past the decimal point that have been printed.
    let mut num_fraction_digits = 0;
    if print_exponent >= 0 {
        num_whole_digits = print_exponent + 1;
        if num_digits <= num_whole_digits {
            // Add trailing zeros up to the decimal point.
            let count = num_whole_digits - num_digits;
            if count > room(out) {
                return Err(too_large());
            }
            push_repeated(out, b'0', count as usize);
        } else {
            // Insert the decimal point prior to the fraction.
            num_fraction_digits = (num_digits - num_whole_digits)
                .min(MAX_PRINT_LEN - num_whole_digits - 1 - has_sign);
            let point = digits_start + num_whole_digits as usize;
            out.truncate(point + num_fraction_digits as usize);
            out.insert(point, b'.');
        }
    } else {
        // Shift out the fraction to make room for the leading zeros.
        let zeros = (-(print_exponent + 1)).min(MAX_PRINT_LEN - 2 - has_sign);
        num_fraction_digits = num_digits.min(MAX_PRINT_LEN - 2 - zeros - has_sign);
        out.truncate(digits_start + num_fraction_digits as usize);
        insert_repeated(out, digits_start, b'0', 2 + zeros as usize);
        out[digits_start + 1] = b'.';
        num_fraction_digits += zeros;
        num_whole_digits = 1;
    }

    // Always add a decimal point, except for DptZeros mode.
    if opts.trim != TrimMode::DptZeros && num_fraction_digits == 0 && room(out) > 0 {
        out.push(b'.');
    }

    let add_digits = match opts.digit_mode {
        DigitMode::Unique => opts.min_digits,
        DigitMode::Exact => opts.precision,
    };
    let desired_fraction_digits = match opts.cutoff_mode {
        CutoffMode::TotalLength => add_digits.wrapping_sub(num_whole_digits),
        CutoffMode::FractionLength => add_digits.max(0),
    };
    match opts.trim {
        TrimMode::LeaveOneZero => {
            // If we did not print any fractional digits, add a trailing 0.
            if num_fraction_digits == 0 && room(out) > 0 {
                out.push(b'0');
                num_fraction_digits += 1;
            }
        }
        TrimMode::None => {
            if desired_fraction_digits > num_fraction_digits && room(out) > 0 {
                let count = desired_fraction_digits - num_fraction_digits;
                if count > room(out) {
                    return Err(too_large());
                }
                push_repeated(out, b'0', count as usize);
                num_fraction_digits += count;
            }
        }
        TrimMode::Zeros | TrimMode::DptZeros => {}
    }

    // When rounding, we may still end up with trailing zeros.
    if opts.trim != TrimMode::None && num_fraction_digits > 0 {
        while out.last() == Some(&b'0') {
            out.pop();
            num_fraction_digits -= 1;
        }
        if out.last() == Some(&b'.') {
            if opts.trim == TrimMode::LeaveOneZero {
                out.push(b'0');
                num_fraction_digits += 1;
            } else if opts.trim == TrimMode::DptZeros {
                out.pop();
            }
        }
    }

    if opts.pad_right >= num_fraction_digits {
        let count = opts.pad_right - num_fraction_digits;
        // If the decimal point was trimmed, a space takes its place.
        if opts.trim == TrimMode::DptZeros && num_fraction_digits == 0 && room(out) > 0 {
            out.push(b' ');
        }
        if count > room(out) {
            return Err(too_large());
        }
        push_repeated(out, b' ', count as usize);
    }
    if opts.pad_left > num_whole_digits + has_sign {
        let shift = opts.pad_left - (num_whole_digits + has_sign);
        if shift > room(out) {
            return Err(too_large());
        }
        insert_repeated(out, base, b' ', shift as usize);
    }
    Ok(())
}

/// Scientific notation: `d.dddde[sign]dd` (`FormatScientific`).
fn format_scientific(out: &mut Vec<u8>, value: &Finite, sign: Option<u8>, opts: &Dragon4Options) {
    // Room for output, including the final NUL.  Counted like in C, which decides
    // where an overlong number is cut off.
    let mut buffer_size = BUFFER_SIZE;

    let left_chars = 1 + sign.is_some() as i32;
    if opts.pad_left > left_chars {
        let count = (opts.pad_left - left_chars).min(buffer_size - 1);
        push_repeated(out, b' ', count as usize);
        buffer_size -= count;
    }
    if let Some(sign) = sign
        && buffer_size > 1
    {
        out.push(sign);
        buffer_size -= 1;
    }

    let one_more = |digits: i32| {
        if digits < 0 {
            -1
        } else {
            digits.wrapping_add(1)
        }
    };
    let mut current = out.len();
    let mut print_exponent = generate_digits(
        out,
        value,
        opts.digit_mode,
        CutoffMode::TotalLength,
        one_more(opts.precision),
        one_more(opts.min_digits),
        buffer_size,
    );
    let mut num_fraction_digits = (out.len() - current) as i32 - 1;

    // Keep the whole number as the first digit.
    if buffer_size > 1 {
        current += 1;
        buffer_size -= 1;
    }
    // Insert the decimal point prior to the fraction.
    if num_fraction_digits > 0 && buffer_size > 1 {
        num_fraction_digits = num_fraction_digits.min(buffer_size - 2);
        out.truncate(current + num_fraction_digits as usize);
        out.insert(current, b'.');
        buffer_size -= 1 + num_fraction_digits;
    } else {
        out.truncate(current);
    }

    // Always add a decimal point, except for DptZeros mode.
    if opts.trim != TrimMode::DptZeros && num_fraction_digits == 0 && buffer_size > 1 {
        out.push(b'.');
        buffer_size -= 1;
    }

    let add_digits = match opts.digit_mode {
        DigitMode::Unique => opts.min_digits,
        DigitMode::Exact => opts.precision,
    };
    match opts.trim {
        TrimMode::LeaveOneZero => {
            if num_fraction_digits == 0 && buffer_size > 1 {
                out.push(b'0');
                buffer_size -= 1;
                num_fraction_digits += 1;
            }
        }
        TrimMode::None => {
            if add_digits > num_fraction_digits {
                // C does not subtract these zeros from the buffer size.
                let count = (add_digits - num_fraction_digits).min(buffer_size - 1);
                push_repeated(out, b'0', count as usize);
                num_fraction_digits += count;
            }
        }
        TrimMode::Zeros | TrimMode::DptZeros => {}
    }

    // When rounding, we may still end up with trailing zeros.  The decimal point
    // stays, even for DptZeros.
    if opts.trim != TrimMode::None && num_fraction_digits > 0 {
        while out.last() == Some(&b'0') {
            out.pop();
            buffer_size += 1;
        }
        if opts.trim == TrimMode::LeaveOneZero && out.last() == Some(&b'.') {
            out.push(b'0');
            buffer_size -= 1;
        }
    }

    if buffer_size > 1 {
        let exp_digits = if opts.exp_digits < 0 {
            2
        } else {
            opts.exp_digits.min(5)
        } as usize;
        let mut text = [b'0'; 7];
        text[0] = b'e';
        text[1] = if print_exponent >= 0 { b'+' } else { b'-' };
        print_exponent = print_exponent.abs();
        let mut digits = [0u8; 5];
        for digit in &mut digits {
            *digit = (print_exponent % 10) as u8;
            print_exponent /= 10;
        }
        // Count back over leading zeros.
        let mut exp_size = 5;
        while exp_size > exp_digits && digits[exp_size - 1] == 0 {
            exp_size -= 1;
        }
        for (slot, digit) in text[2..].iter_mut().zip(digits[..exp_size].iter().rev()) {
            *slot = b'0' + digit;
        }
        let count = (exp_size + 2).min(buffer_size as usize - 1);
        out.extend_from_slice(&text[..count]);
    }
}

/// Appends the decimal digits of `value` to `out` and returns the base 10 exponent
/// of the first one.
///
/// `cutoff_max` and `cutoff_min` limit the number of digits as described by
/// `cutoff_mode`; negative values mean no limit.  At most `max_digits` digits are
/// produced in any case.
fn generate_digits(
    out: &mut Vec<u8>,
    value: &Finite,
    digit_mode: DigitMode,
    cutoff_mode: CutoffMode,
    cutoff_max: i32,
    cutoff_min: i32,
    max_digits: i32,
) -> i32 {
    // If the mantissa is zero, the value is zero regardless of the exponent.
    if value.mantissa == 0 {
        out.push(b'0');
        return 0;
    }

    // Estimate floor(log10(v)) + 1 such that it is correct or one too low, as in
    // "Printing Floating-Point Numbers Quickly and Accurately" by Burger and
    // Dybvig.  Subtracting 0.69 makes the estimate fail more often, which is the
    // faster case.
    let log2 = value.mantissa_bit as i32 + value.exponent;
    let mut digit_exponent = (log2 as f64 * std::f64::consts::LOG10_2 - 0.69).ceil() as i32;

    // If the digit exponent is smaller than the smallest desired digit for
    // fractional cutoff, pull the digit back into legal range at which point we
    // will round to the appropriate value.  Note that while our value for
    // digit_exponent is still an estimate, this is safe because it only increases
    // the number.  This will either correct digit_exponent to an accurate value or
    // it will clamp it above the accurate value.
    if cutoff_max >= 0 && cutoff_mode == CutoffMode::FractionLength && digit_exponent <= -cutoff_max
    {
        digit_exponent = -cutoff_max + 1;
    }

    let limits = Limits {
        digit_mode,
        cutoff_mode,
        cutoff_max,
        cutoff_min,
        max_digits,
    };
    if fits_u128(value, digit_exponent) {
        dragon4::<u128>(out, value, digit_exponent, &limits)
    } else if value.exponent < -1074 || log2 > 1023 {
        // Smallest binary128 subnormal needs 16496 bits of scale plus
        // up to 63 for normalization and five for digit generation.
        dragon4::<Fixed<260>>(out, value, digit_exponent, &limits)
    } else {
        dragon4::<BigInt>(out, value, digit_exponent, &limits)
    }
}

/// Whether [`dragon4`] can do without big integers.
///
/// All quantities of the algorithm are at most 30 times the scale, so nothing
/// overflows if the scale has no more than 122 bits.
fn fits_u128(value: &Finite, digit_exponent: i32) -> bool {
    // An upper bound for log2(10^digit_exponent).
    let power_bits = (digit_exponent.max(0) * 3402).div_euclid(1024) + 1;
    2 - value.exponent.min(0) + power_bits <= 122
        && value.mantissa_bit as i32 + 1 + value.exponent.max(0) + 2 <= 127
}

struct Limits {
    digit_mode: DigitMode,
    cutoff_mode: CutoffMode,
    cutoff_max: i32,
    cutoff_min: i32,
    max_digits: i32,
}

/// The arithmetic that Dragon4 needs.
trait Magnitude: Sized + Clone {
    fn new(value: u128) -> Self;
    /// Multiplies by `2^bits`.
    fn shift_left(&mut self, bits: u32);
    fn multiply(&mut self, factor: u64);
    fn is_zero(&self) -> bool;
    fn compare(&self, other: &Self) -> Ordering;
    /// Compares `self + addend` with `other`.
    fn compare_sum(&self, addend: &Self, other: &Self) -> Ordering;
    /// Rescales the three numbers for [`Magnitude::divide`].
    fn normalize(scale: &mut Self, value: &mut Self, margin: &mut Self);
    /// Replaces `self`, which is less than `10 * scale`, by the remainder of the
    /// division by `scale` and returns the quotient.
    fn divide(&mut self, scale: &Self) -> u8;

    fn multiply_pow10(&mut self, mut exponent: u32) {
        while exponent > 19 {
            self.multiply(POW10[19]);
            exponent -= 19;
        }
        self.multiply(POW10[exponent as usize]);
    }
}

/// The powers of ten that fit into 64 bits.
const POW10: [u64; 20] = {
    let mut powers = [1; 20];
    let mut i = 1;
    while i < 20 {
        powers[i] = powers[i - 1] * 10;
        i += 1;
    }
    powers
};

/// The algorithm proper (`Dragon4`).
///
/// It is based on Ryan Juckett's implementation, who explains it at
/// <https://www.ryanjuckett.com/printing-floating-point-numbers/>, with NumPy's
/// additions: IEEE unbiased rounding in unique mode, following Burger & Dybvig,
/// and a minimum number of digits.
fn dragon4<M: Magnitude>(
    out: &mut Vec<u8>,
    value: &Finite,
    mut digit_exponent: i32,
    limits: &Limits,
) -> i32 {
    let start = out.len();
    let is_even = value.mantissa.is_multiple_of(2);

    // We compute values in integer format by rescaling as
    //   value = scaled_value / scale
    //   margin_low = scaled_margin_low / scale
    //   margin_high = scaled_margin_high / scale
    // where the margins are 1/2 of the distance to the next floating point value
    // below and above.  An extra factor of 2, or 4 if the margins differ, makes
    // them integers.  The high margin is always 1 or 2 times the low one.
    let extra = 1 + value.unequal_margins as u32;
    let mut scaled_value = M::new(value.mantissa);
    let mut scale = M::new(1 << extra);
    let mut scaled_margin_low = M::new(1);
    if value.exponent > 0 {
        scaled_value.shift_left(value.exponent as u32 + extra);
        scaled_margin_low.shift_left(value.exponent as u32);
    } else {
        scaled_value.shift_left(extra);
        scale.shift_left(value.exponent.unsigned_abs());
    }

    // Divide the value by 10^digit_exponent.
    if digit_exponent > 0 {
        scale.multiply_pow10(digit_exponent as u32);
    } else if digit_exponent < 0 {
        scaled_value.multiply_pow10(digit_exponent.unsigned_abs());
        scaled_margin_low.multiply_pow10(digit_exponent.unsigned_abs());
    }

    if scaled_value.compare(&scale) != Ordering::Less {
        // The estimate was too low.  Increment the exponent and do not perform the
        // premultiplication for the first loop iteration.
        digit_exponent += 1;
    } else {
        scaled_value.multiply(10);
        scaled_margin_low.multiply(10);
    }

    // The exponent of the final digit to print.  The arithmetic wraps for limits
    // near the largest integer, in which case there is no limit.
    let mut cutoff_max_exponent = digit_exponent - limits.max_digits;
    if limits.cutoff_max >= 0 {
        let desired = match limits.cutoff_mode {
            CutoffMode::TotalLength => digit_exponent.wrapping_sub(limits.cutoff_max),
            CutoffMode::FractionLength => -limits.cutoff_max,
        };
        if desired < digit_exponent {
            cutoff_max_exponent = cutoff_max_exponent.max(desired);
        }
    }
    let mut cutoff_min_exponent = digit_exponent;
    if limits.cutoff_min >= 0 {
        cutoff_min_exponent = cutoff_min_exponent.min(match limits.cutoff_mode {
            CutoffMode::TotalLength => digit_exponent.wrapping_sub(limits.cutoff_min),
            CutoffMode::FractionLength => -limits.cutoff_min,
        });
    }

    let mut print_exponent = digit_exponent - 1;
    M::normalize(&mut scale, &mut scaled_value, &mut scaled_margin_low);

    let mut low = false;
    let mut high = false;
    let mut digit;
    match limits.digit_mode {
        // Print until we have reached a level of precision that uniquely
        // distinguishes this value from its neighbors.
        DigitMode::Unique => {
            let double_margin = |margin: &M| {
                value.unequal_margins.then(|| {
                    let mut margin = margin.clone();
                    margin.shift_left(1);
                    margin
                })
            };
            let mut doubled = double_margin(&scaled_margin_low);
            loop {
                digit_exponent -= 1;
                digit = scaled_value.divide(&scale);

                // Stop if we are far enough away from our neighboring values (and
                // have printed at least the requested minimum digits) or if we
                // have reached the cutoff digit.
                let scaled_margin_high = doubled.as_ref().unwrap_or(&scaled_margin_low);
                low = match scaled_value.compare(&scaled_margin_low) {
                    Ordering::Less => true,
                    Ordering::Equal => is_even,
                    Ordering::Greater => false,
                };
                high = match scaled_value.compare_sum(scaled_margin_high, &scale) {
                    Ordering::Less => false,
                    Ordering::Equal => is_even,
                    Ordering::Greater => true,
                };
                if ((low || high) && digit_exponent <= cutoff_min_exponent)
                    || digit_exponent == cutoff_max_exponent
                {
                    break;
                }

                out.push(b'0' + digit);
                scaled_value.multiply(10);
                // Once the margins exceed the scale, both conditions hold for good
                // and there is no need for the numbers to grow any further.
                if scaled_margin_low.compare(&scale) != Ordering::Greater {
                    scaled_margin_low.multiply(10);
                    doubled = double_margin(&scaled_margin_low);
                }
            }
        }
        // Print until we have exhausted all precision (i.e. all remaining digits
        // are zeros) or until we reach the desired cutoff digit.
        DigitMode::Exact => loop {
            digit_exponent -= 1;
            digit = scaled_value.divide(&scale);
            if scaled_value.is_zero() || digit_exponent == cutoff_max_exponent {
                break;
            }
            out.push(b'0' + digit);
            scaled_value.multiply(10);
        },
    }

    // Round to the closest digit by comparing the remainder with 0.5.  To do this we
    // need to convert the inequality to large integer values:
    //   compare(2 * scaled_value, scale)
    let round_down = if low == high {
        scaled_value.shift_left(1);
        match scaled_value.compare(&scale) {
            Ordering::Less => true,
            // If we are directly in the middle, round towards the even digit.
            Ordering::Equal => digit % 2 == 0,
            Ordering::Greater => false,
        }
    } else {
        low
    };

    if round_down {
        out.push(b'0' + digit);
    } else if digit < 9 {
        out.push(b'0' + digit + 1);
    } else {
        // Find the first non-nine prior digit.
        while out.len() > start && out.last() == Some(&b'9') {
            out.pop();
        }
        if out.len() == start {
            // Output 1 at the next highest exponent.
            out.push(b'1');
            print_exponent += 1;
        } else if let Some(last) = out.last_mut() {
            *last += 1;
        }
    }
    print_exponent
}

impl Magnitude for u128 {
    #[inline]
    fn new(value: u128) -> u128 {
        value
    }

    #[inline]
    fn shift_left(&mut self, bits: u32) {
        *self <<= bits;
    }

    #[inline]
    fn multiply(&mut self, factor: u64) {
        *self *= factor as u128;
    }

    #[inline]
    fn is_zero(&self) -> bool {
        *self == 0
    }

    #[inline]
    fn compare(&self, other: &u128) -> Ordering {
        self.cmp(other)
    }

    #[inline]
    fn compare_sum(&self, addend: &u128, other: &u128) -> Ordering {
        (self + addend).cmp(other)
    }

    #[inline]
    fn normalize(_: &mut u128, _: &mut u128, _: &mut u128) {}

    #[inline]
    fn divide(&mut self, scale: &u128) -> u8 {
        // Three or four conditional subtractions beat a 128 bit division.
        let mut quotient = 0;
        for bit in (0..4).rev() {
            let multiple = scale << bit;
            if *self >= multiple {
                *self -= multiple;
                quotient |= 1 << bit;
            }
        }
        quotient
    }
}

/// Number of 64 bit limbs of a [`BigInt`].
///
/// The largest numbers occur for the smallest `f64`, whose scale is 2^1076.  It is
/// multiplied by at most 2^63 to normalize it, and values can be up to 30 times as
/// large: 1144 bits, or 18 limbs.
const LIMBS: usize = 18;

type BigInt = Fixed<LIMBS>;

/// A fixed capacity unsigned integer.
#[derive(Clone)]
struct Fixed<const N: usize> {
    /// Number of limbs in use.  The highest one is not zero, and all unused limbs
    /// are.
    len: usize,
    limbs: [u64; N],
}

impl<const N: usize> Fixed<N> {
    /// Subtracts `factor * other`, which must not be larger than `self`.
    fn subtract_multiple(&mut self, other: &Self, factor: u64) {
        let mut borrow = 0;
        for (limb, &subtrahend) in self.limbs[..self.len].iter_mut().zip(&other.limbs) {
            let product = subtrahend as u128 * factor as u128 + borrow as u128;
            let (difference, underflow) = limb.overflowing_sub(product as u64);
            *limb = difference;
            borrow = (product >> 64) as u64 + underflow as u64;
        }
        debug_assert_eq!(borrow, 0);
        while self.len > 0 && self.limbs[self.len - 1] == 0 {
            self.len -= 1;
        }
    }
}

impl<const N: usize> Magnitude for Fixed<N> {
    fn new(value: u128) -> Self {
        let mut limbs = [0; N];
        limbs[0] = value as u64;
        limbs[1] = (value >> 64) as u64;
        Self {
            len: (value != 0) as usize + (limbs[1] != 0) as usize,
            limbs,
        }
    }

    fn shift_left(&mut self, bits: u32) {
        let (words, bits) = ((bits / 64) as usize, bits % 64);
        if words > 0 {
            self.limbs.copy_within(0..self.len, words);
            self.limbs[..words].fill(0);
            self.len += if self.len > 0 { words } else { 0 };
        }
        if bits > 0 {
            let mut carry = 0;
            for limb in &mut self.limbs[..self.len] {
                let shifted = *limb << bits | carry;
                carry = *limb >> (64 - bits);
                *limb = shifted;
            }
            if carry != 0 {
                self.limbs[self.len] = carry;
                self.len += 1;
            }
        }
    }

    fn multiply(&mut self, factor: u64) {
        let mut carry = 0;
        for limb in &mut self.limbs[..self.len] {
            let product = *limb as u128 * factor as u128 + carry as u128;
            *limb = product as u64;
            carry = (product >> 64) as u64;
        }
        if carry != 0 {
            self.limbs[self.len] = carry;
            self.len += 1;
        }
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.len == 0
    }

    #[inline]
    fn compare(&self, other: &Self) -> Ordering {
        self.len.cmp(&other.len).then_with(|| {
            let pairs = self.limbs[..self.len].iter().zip(&other.limbs[..self.len]);
            pairs
                .rev()
                .map(|(a, b)| a.cmp(b))
                .find(|order| order.is_ne())
                .unwrap_or(Ordering::Equal)
        })
    }

    #[inline]
    fn compare_sum(&self, addend: &Self, other: &Self) -> Ordering {
        // Looks at the difference `other - (self + addend)` from the top.  All limbs
        // that were not looked at yet amount to less than one unit of the last one
        // in either number, hence the difference is known to be negative as soon as
        // it is below 0 and to be positive as soon as it is above 1.
        let mut difference = 0i128;
        for i in (0..self.len.max(addend.len).max(other.len)).rev() {
            difference = (difference << 64) + other.limbs[i] as i128
                - self.limbs[i] as i128
                - addend.limbs[i] as i128;
            if difference < 0 {
                return Ordering::Greater;
            }
            if difference > 1 {
                return Ordering::Less;
            }
        }
        if difference == 0 {
            Ordering::Equal
        } else {
            Ordering::Less
        }
    }

    fn normalize(scale: &mut Self, value: &mut Self, margin: &mut Self) {
        // Move the highest bit of the scale to bit 59 of its limb.  This leaves room
        // for a multiplication by 10, so that the value never gets longer than the
        // scale, and it makes the estimate of the quotient accurate.
        let top_bit = 63 - scale.limbs[scale.len - 1].leading_zeros();
        let shift = (64 + 59 - top_bit) % 64;
        if shift > 0 {
            scale.shift_left(shift);
            value.shift_left(shift);
            margin.shift_left(shift);
        }
    }

    fn divide(&mut self, scale: &Self) -> u8 {
        debug_assert!(self.len <= scale.len);
        if self.len < scale.len {
            return 0;
        }
        // Estimate the quotient from the highest limbs.  As these have at least 60
        // bits, it is correct or one too low.
        let top = scale.len - 1;
        let mut quotient = self.limbs[top] / (scale.limbs[top] + 1);
        if quotient != 0 {
            self.subtract_multiple(scale, quotient);
        }
        if self.compare(scale) != Ordering::Less {
            self.subtract_multiple(scale, 1);
            quotient += 1;
        }
        quotient as u8
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::Random;

    fn finite<T: Dragon4Float>(x: T) -> Finite {
        match x.decompose().class {
            Class::Finite(value) => value,
            Class::Nan | Class::Infinite => panic!("not finite"),
        }
    }

    fn random_limits(random: &mut Random) -> Limits {
        let mut cutoff = || random.below(60) as i32 - 20;
        let (cutoff_max, cutoff_min) = (cutoff().max(-1), cutoff().max(-1));
        Limits {
            digit_mode: random.choose(&[DigitMode::Unique, DigitMode::Exact]),
            cutoff_mode: random.choose(&[CutoffMode::TotalLength, CutoffMode::FractionLength]),
            cutoff_max,
            cutoff_min,
            max_digits: BUFFER_SIZE,
        }
    }

    #[test]
    fn both_kinds_of_integers_give_the_same_digits() {
        let mut random = Random::new(1);
        let mut count = 0;
        while count < 20_000 {
            // Doubles from about 1e-20 to 1e20, some of them with few digits.
            let exponent = 1023 - 66 + random.below(132);
            let mut mantissa = random.next() >> 12;
            if random.below(3) == 0 {
                mantissa &= !0 << random.below(53);
            }
            let value = finite(f64::from_bits(exponent << 52 | mantissa));
            let limits = random_limits(&mut random);
            // Like in `generate_digits`.
            let log2 = value.mantissa_bit as i32 + value.exponent;
            let mut digit_exponent = (log2 as f64 * std::f64::consts::LOG10_2 - 0.69).ceil() as i32;
            if limits.cutoff_mode == CutoffMode::FractionLength && limits.cutoff_max >= 0 {
                digit_exponent = digit_exponent.max(1 - limits.cutoff_max);
            }
            if !fits_u128(&value, digit_exponent) {
                continue;
            }
            let (mut small, mut big) = (Vec::new(), Vec::new());
            assert_eq!(
                dragon4::<u128>(&mut small, &value, digit_exponent, &limits),
                dragon4::<BigInt>(&mut big, &value, digit_exponent, &limits),
            );
            assert_eq!(small, big, "{mantissa:x} {exponent}");
            count += 1;
        }
    }

    /// Whatever the options are, no arithmetic overflows and the output is limited.
    #[test]
    fn extreme_options() {
        let numbers = [
            i32::MIN,
            i32::MIN + 1,
            i32::MIN + BUFFER_SIZE,
            -2,
            -1,
            0,
            1,
            5,
            17,
            309,
            1074,
            BUFFER_SIZE - 3,
            BUFFER_SIZE - 2,
            BUFFER_SIZE - 1,
            BUFFER_SIZE,
            BUFFER_SIZE + 1,
            i32::MAX - BUFFER_SIZE,
            i32::MAX - 1,
            i32::MAX,
        ];
        let trims = [
            TrimMode::None,
            TrimMode::LeaveOneZero,
            TrimMode::Zeros,
            TrimMode::DptZeros,
        ];
        let values = [
            0.0,
            1.0,
            0.1,
            123456789.125,
            999.9999,
            1e16,
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::INFINITY,
            f64::NAN,
        ];
        let mut random = Random::new(7);
        for _ in 0..20_000 {
            let mut number = || {
                let usual = random.below(2) == 0;
                if usual { -1 } else { random.choose(&numbers) }
            };
            let (precision, min_digits) = (number(), number());
            let (pad_left, pad_right, exp_digits) = (number(), number(), number());
            let opts = Dragon4Options {
                digit_mode: random.choose(&[DigitMode::Unique, DigitMode::Exact]),
                cutoff_mode: random.choose(&[CutoffMode::TotalLength, CutoffMode::FractionLength]),
                precision,
                min_digits,
                sign: random.choose(&[false, true]),
                trim: random.choose(&trims),
                pad_left,
                pad_right,
                exp_digits,
            };
            let x = random.choose(&values) * random.choose(&[1.0, -1.0]);
            for result in [dragon4_positional(x, &opts), dragon4_scientific(x, &opts)] {
                let needs_precision = opts.digit_mode == DigitMode::Exact && precision < 0;
                match result {
                    Ok(text) => assert!(!needs_precision && text.len() < 2 * BUFFER_SIZE as usize),
                    Err(error) if needs_precision => {
                        assert_eq!(error.kind(), ErrorKind::TypeError);
                    }
                    Err(error) => assert_eq!(error, too_large()),
                }
            }
        }
    }

    #[test]
    fn digits_agree_with_the_standard_library() {
        let mut random = Random::new(2);
        let mut ties = 0;
        for _ in 0..20_000 {
            let x = f64::from_bits(random.next() & (i64::MAX as u64));
            if !x.is_finite() {
                continue;
            }
            // `1.25e-7` instead of `1.25e-07`.
            let short = |text: String| {
                let (digits, exponent) = text.split_once('e').unwrap();
                let exponent: i32 = exponent.parse().unwrap();
                format!("{}e{exponent}", digits.trim_end_matches('.'))
            };
            let unique = short(dragon4_scientific(x, &Dragon4Options::default()).unwrap());
            if unique != format!("{x:e}") {
                // The value is exactly between two candidates.  Unlike the shortest
                // format of the standard library, NumPy prefers the even digit then.
                let precision = unique.find('e').unwrap() - 2;
                assert_eq!(unique, format!("{x:.precision$e}"));
                ties += 1;
            }
            let precision = random.below(40) as i32;
            let exact = Dragon4Options {
                digit_mode: DigitMode::Exact,
                precision,
                ..Default::default()
            };
            let exact = dragon4_scientific(x, &exact).unwrap();
            assert_eq!(short(exact), format!("{x:.*e}", precision as usize));
        }
        assert!(ties < 20, "{ties} ties");
    }

    /// A number with the given limbs, starting with the lowest one.
    fn big(limbs: &[u64]) -> BigInt {
        let mut out = BigInt::new(0);
        for &limb in limbs.iter().rev() {
            out.shift_left(64);
            if limb != 0 {
                out.limbs[0] = limb;
                out.len = out.len.max(1);
            }
        }
        out
    }

    #[test]
    fn big_integer_arithmetic() {
        let value = |x: &BigInt| {
            assert!(x.limbs[x.len..].iter().all(|&limb| limb == 0));
            assert!(x.len == 0 || x.limbs[x.len - 1] != 0);
            assert!(x.len <= 2);
            x.limbs[0] as u128 | (x.limbs[1] as u128) << 64
        };
        let to_big = |x: u128| big(&[x as u64, (x >> 64) as u64]);
        let mut random = Random::new(3);
        for _ in 0..10_000 {
            let mut number = || {
                let bits = 1 + random.below(123);
                (random.next() as u128 | (random.next() as u128) << 64) >> (128 - bits)
            };
            let (a, b, c) = (number(), number(), number());
            let (x, y, z) = (to_big(a), to_big(b), to_big(c));
            assert_eq!(value(&x), a);
            assert_eq!(x.is_zero(), a == 0);
            assert_eq!(x.compare(&y), a.cmp(&b));
            assert_eq!(x.compare(&x), Ordering::Equal);
            assert_eq!(x.compare_sum(&y, &z), (a + b).cmp(&c));
            assert_eq!(x.compare_sum(&y, &to_big(a + b)), Ordering::Equal);
            assert_eq!(x.compare_sum(&y, &to_big(a + b + 1)), Ordering::Less);

            let factor = random.next() >> 32;
            let mut product = to_big(a >> 32);
            product.multiply(factor);
            assert_eq!(value(&product), (a >> 32) * factor as u128);
            let shift = random.below(64) as u32;
            let mut shifted = to_big(a >> 64);
            shifted.shift_left(shift);
            assert_eq!(value(&shifted), a >> 64 << shift);

            if c != 0 {
                // Division after the preparation that it needs.
                let quotient = random.below(10);
                let remainder = a % c;
                let (mut scale, mut margin) = (z, y);
                let mut dividend = to_big(c);
                dividend.multiply(quotient);
                let mut expected = to_big(remainder);
                let mut sum = to_big(0);
                sum.clone_from(&dividend);
                add(&mut sum, &expected);
                let mut unused = scale.clone();
                BigInt::normalize(&mut unused, &mut expected, &mut margin);
                let mut unused = to_big(1);
                BigInt::normalize(&mut scale, &mut sum, &mut unused);
                assert_eq!(sum.divide(&scale) as u64, quotient);
                assert_eq!(sum.compare(&expected), Ordering::Equal);
            }
        }
    }

    fn add(x: &mut BigInt, y: &BigInt) {
        let mut carry = 0;
        for i in 0..LIMBS {
            let sum = x.limbs[i] as u128 + y.limbs[i] as u128 + carry;
            x.limbs[i] = sum as u64;
            carry = sum >> 64;
        }
        x.len = LIMBS - x.limbs.iter().rev().take_while(|&&limb| limb == 0).count();
    }

    #[test]
    fn largest_and_smallest_numbers() {
        // These need all limbs of the big integers.
        let exact = |precision| Dragon4Options {
            digit_mode: DigitMode::Exact,
            precision,
            trim: TrimMode::DptZeros,
            ..Default::default()
        };
        for x in [
            f64::MAX,
            f64::MIN_POSITIVE,
            f64::from_bits(1),
            f64::MIN_POSITIVE.next_down(),
        ] {
            let text = dragon4_positional(x, &exact(1074)).unwrap();
            assert_eq!(
                text,
                format!("{x:.1074}")
                    .trim_end_matches('0')
                    .trim_end_matches('.')
            );
            assert_eq!(text.parse(), Ok(x));
        }
    }

    #[test]
    fn output_is_appended() {
        let mut out = b"x = ".to_vec();
        let opts = Dragon4Options {
            pad_left: 4,
            ..Default::default()
        };
        write_positional(&mut out, 1.5, &opts).unwrap();
        out.push(b',');
        write_scientific(&mut out, -1.5f32, &opts).unwrap();
        out.push(b',');
        write_positional(&mut out, f16::from_f64(f64::NAN), &opts).unwrap();
        assert_eq!(into_string(out), "x =    1.5,  -1.5e+00,nan");
    }
}
