//! Printing of binary floating point numbers (`multiarray/dragon4.c`).
//!
//! The digit generator is Ryan Juckett's Dragon4 as modified by NumPy (see
//! `LICENSES/dragon4.txt`), after "Printing Floating-Point Numbers Quickly and Accurately"
//! by Burger and Dybvig.
//!
//! NumPy formats into a buffer of 16 KiB and either reports an error or silently cuts the
//! text when a request does not fit. [`positional`] and [`scientific`] have no such limit;
//! [`try_positional`] and [`try_scientific`] do exactly what NumPy does.

mod bigint;

use std::fmt;

use ::half::f16;
use bigint::{BigInt, Num};

/// Which digits to produce.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum DigitMode {
    /// As few digits as identify the number among all numbers of its type (`unique=True`).
    #[default]
    Unique,
    /// The digits of the exact binary value (`unique=False`).
    Exact,
}

/// What `precision` and `min_digits` count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum CutoffMode {
    /// All significant digits (`fractional=False`).
    #[default]
    TotalLength,
    /// Digits after the decimal point (`fractional=True`).
    FractionLength,
}

/// What to do with trailing zeros and the decimal point.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TrimMode {
    /// Keep trailing zeros and the point (`trim='k'`).
    #[default]
    None,
    /// Trim all zeros but one after the point (`trim='0'`).
    LeaveOneZero,
    /// Trim trailing zeros, keep the point (`trim='.'`).
    Zeros,
    /// Trim trailing zeros and a trailing point (`trim='-'`).
    DptZeros,
}

/// Formatting options. The default is that of `dragon4_positional` and
/// `dragon4_scientific`; note that `np.format_float_positional` differs in using
/// [`CutoffMode::FractionLength`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Options {
    /// Shortest or exact digits.
    pub digit_mode: DigitMode,
    /// Only used by positional output; scientific output always counts digits after the point.
    pub cutoff_mode: CutoffMode,
    /// Print at most this many digits; negative for no limit.
    pub precision: i32,
    /// In [`DigitMode::Unique`], print at least this many digits; negative for no minimum.
    pub min_digits: i32,
    /// Print `+` in front of positive numbers.
    pub sign: bool,
    /// Treatment of trailing zeros and the point.
    pub trim: TrimMode,
    /// Fill with spaces until this many characters, sign included, precede the point.
    pub pad_left: i32,
    /// Fill with spaces until this many characters follow the point (positional only).
    pub pad_right: i32,
    /// Minimum number of digits of the exponent, at most 5; negative means 2 (scientific only).
    pub exp_digits: i32,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            digit_mode: DigitMode::Unique,
            cutoff_mode: CutoffMode::TotalLength,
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

/// NumPy's `RuntimeError("Float formatting result too large")`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TooLarge;

impl fmt::Display for TooLarge {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Float formatting result too large")
    }
}
impl std::error::Error for TooLarge {}

/// A floating point number taken apart.
#[derive(Clone, Copy, Debug)]
pub struct Parts {
    negative: bool,
    value: Value,
}

#[derive(Clone, Copy, Debug)]
enum Value {
    Nan,
    Infinite,
    Finite {
        /// The magnitude is `mantissa * 2^exponent`.
        mantissa: u64,
        exponent: i32,
        /// The neighbour below is only half as far away as the one above.
        unequal_margins: bool,
    },
}

/// `f16`, `f32` and `f64`.
pub trait Float: Copy {
    /// Split into sign, mantissa and exponent.
    fn parts(self) -> Parts;
}

macro_rules! float_impl {
    ($($t:ty, $mantissa_bits:literal, $exponent_bits:literal);*) => {$(
        impl Float for $t {
            fn parts(self) -> Parts {
                let bits = self.to_bits() as u64;
                let fraction = bits & ((1 << $mantissa_bits) - 1);
                let biased = (bits >> $mantissa_bits) as i32 & ((1 << $exponent_bits) - 1);
                let bias = (1 << ($exponent_bits - 1)) - 1;
                let value = if biased == (1 << $exponent_bits) - 1 {
                    if fraction == 0 { Value::Infinite } else { Value::Nan }
                } else if biased == 0 {
                    let exponent = 1 - bias - $mantissa_bits;
                    Value::Finite { mantissa: fraction, exponent, unequal_margins: false }
                } else {
                    Value::Finite {
                        mantissa: 1 << $mantissa_bits | fraction,
                        exponent: biased - bias - $mantissa_bits,
                        unequal_margins: biased != 1 && fraction == 0,
                    }
                };
                Parts { negative: bits >> ($mantissa_bits + $exponent_bits) != 0, value }
            }
        }
    )*};
}
float_impl!(f16, 10, 5; f32, 23, 8; f64, 52, 11);

/// Longest text NumPy's buffer holds.
const NUMPY_LIMIT: i64 = 16383;
/// Beyond anything `i32` options can ask for, and far from overflowing `i64` sums.
const NO_LIMIT: i64 = 1 << 48;

/// Text of `value` in positional notation, like `Dragon4_Positional_*` without its limit
/// on the size of the result.
pub fn positional<F: Float>(value: F, options: &Options) -> String {
    let mut out = String::new();
    write_positional(&mut out, value, options);
    out
}

/// Text of `value` in scientific notation, like `Dragon4_Scientific_*` without its limit on
/// the size of the result.
pub fn scientific<F: Float>(value: F, options: &Options) -> String {
    let mut out = String::new();
    write_scientific(&mut out, value, options);
    out
}

/// Append the result of [`positional`] to `out`.
pub fn write_positional<F: Float>(out: &mut String, value: F, options: &Options) {
    let fits = format(out, value.parts(), options, NO_LIMIT, format_positional);
    debug_assert!(fits.is_ok());
}

/// Append the result of [`scientific`] to `out`.
pub fn write_scientific<F: Float>(out: &mut String, value: F, options: &Options) {
    let fits = format(out, value.parts(), options, NO_LIMIT, format_scientific);
    debug_assert!(fits.is_ok());
}

/// What `Dragon4_Positional_*` returns: results of more than 16383 characters are an error,
/// except that surplus digits asked for by `min_digits` in [`DigitMode::Unique`] are dropped.
///
/// The result is also of that kind where C has undefined behaviour: it runs past the end of
/// its buffer for a `precision` of 0 with a huge `min_digits`, and overflows an `int` for a
/// `min_digits` of `i32::MIN`, which is simply no minimum here.
pub fn try_positional<F: Float>(value: F, options: &Options) -> Result<String, TooLarge> {
    let mut out = String::new();
    format(&mut out, value.parts(), options, NUMPY_LIMIT, format_positional)?;
    Ok(out)
}

/// What `Dragon4_Scientific_*` returns for any options. NumPy never reports an error here:
/// it cuts results near 16 KiB short, losing zeros, digits or the exponent.
pub fn try_scientific<F: Float>(value: F, options: &Options) -> Result<String, TooLarge> {
    let mut out = String::new();
    format(&mut out, value.parts(), options, NUMPY_LIMIT, format_scientific)?;
    Ok(out)
}

/// Append the significant decimal digits of the magnitude of a finite number to `out` and
/// return the power of ten of the first one. Zero gives a single `0`. The options have the
/// same meaning as in [`Options`]; trailing zeros may be missing or present.
///
/// Returns `None`, and no digits, for infinities and NaN.
pub fn digits<F: Float>(
    value: F,
    digit_mode: DigitMode,
    cutoff_mode: CutoffMode,
    precision: i32,
    min_digits: i32,
    out: &mut Vec<u8>,
) -> Option<i32> {
    let Value::Finite { mantissa, exponent, unequal_margins } = value.parts().value else {
        return None;
    };
    let request = Request {
        mantissa,
        exponent,
        unequal_margins,
        digit_mode,
        cutoff_mode,
        cutoff_max: precision,
        cutoff_min: min_digits,
        limit: NO_LIMIT,
    };
    Some(dragon4(&request, out))
}

type FormatFn = fn(&mut Vec<u8>, &Options, i64, Request, bool) -> Result<(), TooLarge>;

fn format(
    out: &mut String,
    parts: Parts,
    options: &Options,
    limit: i64,
    finite: FormatFn,
) -> Result<(), TooLarge> {
    let special = match parts.value {
        Value::Nan => "nan",
        Value::Infinite if parts.negative => "-inf",
        Value::Infinite if options.sign => "+inf",
        Value::Infinite => "inf",
        Value::Finite { mantissa, exponent, unequal_margins } => {
            let request = Request {
                mantissa,
                exponent,
                unequal_margins,
                digit_mode: options.digit_mode,
                cutoff_mode: options.cutoff_mode,
                cutoff_max: options.precision,
                cutoff_min: options.min_digits,
                limit,
            };
            let start = out.len();
            // SAFETY: the formatters append ASCII characters only and do not touch what
            // was there before.
            let bytes = unsafe { out.as_mut_vec() };
            let result = finite(bytes, options, limit, request, parts.negative);
            if result.is_err() {
                bytes.truncate(start);
            }
            return result;
        }
    };
    out.push_str(special);
    Ok(())
}

fn push_sign(out: &mut Vec<u8>, options: &Options, negative: bool) {
    if negative {
        out.push(b'-');
    } else if options.sign {
        out.push(b'+');
    }
}

fn push_repeated(out: &mut Vec<u8>, byte: u8, count: i64) {
    out.resize(out.len() + count.max(0) as usize, byte);
}

/// Insert `count` copies of `byte` at `index`.
fn insert_repeated(out: &mut Vec<u8>, index: usize, byte: u8, count: i64) {
    let (count, len) = (count as usize, out.len());
    out.resize(len + count, byte);
    out.copy_within(index..len, index + count);
    out[index..index + count].fill(byte);
}

/// `ddddd.dddd`, at most `limit` characters.
fn format_positional(
    out: &mut Vec<u8>,
    options: &Options,
    limit: i64,
    request: Request,
    negative: bool,
) -> Result<(), TooLarge> {
    let start = out.len();
    push_sign(out, options, negative);
    let first = out.len();
    let has_sign = (first - start) as i64;
    let exponent = dragon4(&Request { limit: limit - has_sign, ..request }, out) as i64;
    let digits = (out.len() - first) as i64;
    let used = |out: &Vec<u8>| (out.len() - start) as i64;

    let whole_digits;
    let mut fraction_digits = 0;
    if exponent >= 0 {
        whole_digits = exponent + 1;
        if digits <= whole_digits {
            let zeros = whole_digits - digits;
            if zeros > limit - used(out) {
                return Err(TooLarge);
            }
            push_repeated(out, b'0', zeros);
        } else {
            fraction_digits = (digits - whole_digits).min(limit - whole_digits - 1 - has_sign);
            out.insert(first + whole_digits as usize, b'.');
            out.truncate(first + (whole_digits + 1 + fraction_digits) as usize);
        }
    } else {
        whole_digits = 1;
        let zeros = (-(exponent + 1)).min(limit - 2 - has_sign);
        fraction_digits = zeros + digits.min(limit - 2 - zeros - has_sign);
        insert_repeated(out, first, b'0', zeros + 2);
        out[first + 1] = b'.';
        out.truncate(first + 2 + fraction_digits as usize);
    }

    // Always add a decimal point, except in DptZeros mode.
    if options.trim != TrimMode::DptZeros && fraction_digits == 0 && used(out) < limit {
        out.push(b'.');
    }

    let add_digits = match options.digit_mode {
        DigitMode::Unique => options.min_digits,
        DigitMode::Exact => options.precision,
    } as i64;
    // Leading zeros of a fraction count as digits here, but not in the digit generator.
    let desired_fraction = match options.cutoff_mode {
        CutoffMode::TotalLength => add_digits - whole_digits,
        CutoffMode::FractionLength => add_digits.max(0),
    };

    if options.trim == TrimMode::LeaveOneZero {
        if fraction_digits == 0 && used(out) < limit {
            out.push(b'0');
            fraction_digits += 1;
        }
    } else if options.trim == TrimMode::None
        && desired_fraction > fraction_digits
        && used(out) < limit
    {
        let zeros = desired_fraction - fraction_digits;
        if zeros > limit - used(out) {
            return Err(TooLarge);
        }
        push_repeated(out, b'0', zeros);
        fraction_digits += zeros;
    }

    // Rounding and `precision` may leave trailing zeros.
    if options.trim != TrimMode::None && fraction_digits > 0 {
        while out.last() == Some(&b'0') {
            out.pop();
            fraction_digits -= 1;
        }
        if out.last() == Some(&b'.') {
            match options.trim {
                TrimMode::LeaveOneZero => {
                    out.push(b'0');
                    fraction_digits += 1;
                }
                TrimMode::DptZeros => {
                    out.pop();
                }
                _ => {}
            }
        }
    }

    if options.pad_right as i64 >= fraction_digits {
        let spaces = options.pad_right as i64 - fraction_digits;
        // A space replaces the trimmed decimal point.
        if options.trim == TrimMode::DptZeros && fraction_digits == 0 && used(out) < limit {
            out.push(b' ');
        }
        if spaces > limit - used(out) {
            return Err(TooLarge);
        }
        push_repeated(out, b' ', spaces);
    }
    let spaces = options.pad_left as i64 - (whole_digits + has_sign);
    if spaces > 0 {
        if used(out) > limit - spaces {
            return Err(TooLarge);
        }
        insert_repeated(out, start, b' ', spaces);
    }
    Ok(())
}

/// `d.dddde+dd`. `limit` only shortens the result: this function follows the bookkeeping of
/// the C code, whose results near the limit are part of NumPy's behaviour.
fn format_scientific(
    out: &mut Vec<u8>,
    options: &Options,
    limit: i64,
    request: Request,
    negative: bool,
) -> Result<(), TooLarge> {
    // Free space, counting the terminator of the C string.
    let mut room = limit + 1;

    let left = 1 + (negative || options.sign) as i64;
    let spaces = (options.pad_left as i64 - left).clamp(0, room - 1);
    push_repeated(out, b' ', spaces);
    room -= spaces;
    if (negative || options.sign) && room > 1 {
        push_sign(out, options, negative);
        room -= 1;
    }

    let first = out.len();
    // One digit precedes the point. C lets this overflow into "no limit".
    let with_first = |n: i32| if n < 0 { -1 } else { n.wrapping_add(1) };
    let mut exponent = dragon4(
        &Request {
            cutoff_mode: CutoffMode::TotalLength,
            cutoff_max: with_first(options.precision),
            cutoff_min: with_first(options.min_digits),
            limit: room,
            ..request
        },
        out,
    );
    let mut fraction_digits = (out.len() - first) as i64 - 1;
    let mut end = first;
    if room > 1 {
        end += 1;
        room -= 1;
    }

    if fraction_digits > 0 && room > 1 {
        fraction_digits = fraction_digits.min(room - 2);
        out.insert(end, b'.');
        end += 1 + fraction_digits as usize;
        room -= 1 + fraction_digits;
    }
    out.truncate(end);

    if options.trim != TrimMode::DptZeros && fraction_digits == 0 && room > 1 {
        out.push(b'.');
        room -= 1;
    }

    let add_digits = match options.digit_mode {
        DigitMode::Unique => options.min_digits,
        DigitMode::Exact => options.precision,
    } as i64;
    if options.trim == TrimMode::LeaveOneZero {
        if fraction_digits == 0 && room > 1 {
            out.push(b'0');
            room -= 1;
            fraction_digits += 1;
        }
    } else if options.trim == TrimMode::None && add_digits > fraction_digits {
        // NumPy forgets to subtract these zeros from the free space, so that the exponent
        // still appears, a few bytes past the end of its buffer.
        push_repeated(out, b'0', (add_digits - fraction_digits).min(room - 1));
    }

    if options.trim != TrimMode::None && fraction_digits > 0 {
        while out.last() == Some(&b'0') {
            out.pop();
            room += 1;
        }
        if options.trim == TrimMode::LeaveOneZero && out.last() == Some(&b'.') {
            out.push(b'0');
            room -= 1;
        }
    }

    if room > 1 {
        let exp_digits = match options.exp_digits {
            n if n < 0 => 2,
            n => n.min(5) as usize,
        };
        let sign = if exponent < 0 { b'-' } else { b'+' };
        exponent = exponent.abs();
        let mut text = [b'e', sign, 0, 0, 0, 0, 0];
        let mut size = 5;
        while size > exp_digits && exponent < 10i32.pow(size as u32 - 1) {
            size -= 1;
        }
        for slot in text[2..2 + size].iter_mut().rev() {
            *slot = b'0' + (exponent % 10) as u8;
            exponent /= 10;
        }
        out.extend_from_slice(&text[..(size as i64 + 2).min(room - 1) as usize]);
    }
    Ok(())
}

/// Input of the digit generator.
#[derive(Clone, Copy)]
struct Request {
    mantissa: u64,
    exponent: i32,
    unequal_margins: bool,
    digit_mode: DigitMode,
    cutoff_mode: CutoffMode,
    /// At most this many digits, if not negative.
    cutoff_max: i32,
    /// At least this many digits, if not negative.
    cutoff_min: i32,
    /// Hard limit on the number of digits.
    limit: i64,
}

/// Append digits to `out` and return the decimal exponent of the first one.
fn dragon4(request: &Request, out: &mut Vec<u8>) -> i32 {
    let &Request { mantissa, exponent, .. } = request;
    if mantissa == 0 {
        out.push(b'0');
        return 0;
    }

    // Estimate ceil(log10(value)): right or one too small. The offset 0.69 makes the
    // latter, which is cheaper to handle, as frequent as is safe.
    #[allow(clippy::approx_constant)]
    const LOG10_2: f64 = 0.30102999566398119521373889472449;
    let mantissa_bit = mantissa.ilog2() as i32;
    let mut digit_exponent = ((mantissa_bit + exponent) as f64 * LOG10_2 - 0.69).ceil() as i64;
    // Do not start below the last digit wanted: rounding happens there. This only
    // increases the estimate.
    if request.cutoff_max >= 0
        && request.cutoff_mode == CutoffMode::FractionLength
        && digit_exponent <= -(request.cutoff_max as i64)
    {
        digit_exponent = 1 - request.cutoff_max as i64;
    }

    // Upper bounds for the sizes of numerator and denominator in bits, 4 bits of which are
    // for the scaling by 4 and by 20 that the generator does.
    let power_bits = |n: i64| (n.max(0) * 10 / 3 + 1) as i32;
    let numerator = mantissa_bit + 1 + exponent.max(0) + power_bits(-digit_exponent) + 7;
    let denominator = (-exponent).max(0) + 1 + power_bits(digit_exponent) + 7;
    if numerator.max(denominator) <= 127 {
        generate::<u128>(request, digit_exponent as i32, out)
    } else {
        generate::<BigInt>(request, digit_exponent as i32, out)
    }
}

/// The digit loop. All quantities are integers over the common denominator `scale`:
/// `value`, and the margins, half of the distances to the next number below and above.
fn generate<N: Num>(request: &Request, estimate: i32, out: &mut Vec<u8>) -> i32 {
    let &Request { mantissa, exponent, unequal_margins, .. } = request;
    let is_even = mantissa & 1 == 0;
    // Twice the smaller margin, to keep it an integer; twice again if the other is larger.
    let extra = 1 + unequal_margins as u32;

    let mut value = N::from_u64(mantissa);
    let mut scale = N::from_u64(1);
    let mut margin_low = N::from_u64(1);
    value.shl(exponent.max(0) as u32 + extra);
    scale.shl((-exponent).max(0) as u32 + extra);
    margin_low.shl(exponent.max(0) as u32);

    let mut digit_exponent = estimate as i64;
    if estimate > 0 {
        scale.mul_pow10(estimate as u32);
    } else if estimate < 0 {
        value.mul_pow10(-estimate as u32);
        margin_low.mul_pow10(-estimate as u32);
    }
    if value.compare(&scale).is_ge() {
        digit_exponent += 1;
    } else {
        value.mul10();
        margin_low.mul10();
    }

    // Exponent of the last digit to print at most and at least. The C code computes with
    // `int`: counts near its maximum wrap around and are then without effect.
    let last_digit = |count: i32| match request.cutoff_mode {
        _ if count < 0 => None,
        CutoffMode::TotalLength => Some((digit_exponent as i32).wrapping_sub(count) as i64),
        CutoffMode::FractionLength => Some(-(count as i64)),
    };
    // Zero digits in total can never be reached, because there is always a first one: C then
    // prints without a maximum, and with a large minimum beyond the end of its buffer.
    let hard_limit = digit_exponent - request.limit;
    let cutoff_max = last_digit(request.cutoff_max)
        .filter(|&e| e < digit_exponent)
        .map_or(hard_limit, |e| e.max(hard_limit));
    let cutoff_min =
        last_digit(request.cutoff_min).map_or(digit_exponent, |e| e.min(digit_exponent));

    let mut first_exponent = digit_exponent as i32 - 1;

    let shift = scale.division_shift();
    if shift > 0 {
        value.shl(shift);
        scale.shl(shift);
        margin_low.shl(shift);
    }

    let first = out.len();
    let (mut low, mut high) = (false, false);
    let mut last;
    if request.digit_mode == DigitMode::Unique {
        loop {
            digit_exponent -= 1;
            last = value.div_rem_digit(&scale);

            // Is the number that ends here, rounded down or up, within the margins? Once
            // both hold they hold forever, so the margins need not grow any further.
            if !(low && high) {
                let below = value.compare(&margin_low);
                low = if is_even { below.is_le() } else { below.is_lt() };
                let next = if unequal_margins {
                    value.sum(&margin_low.double())
                } else {
                    value.sum(&margin_low)
                };
                let above = next.compare(&scale);
                high = if is_even { above.is_ge() } else { above.is_gt() };
            }
            if (low | high) && digit_exponent <= cutoff_min || digit_exponent == cutoff_max {
                break;
            }
            out.push(b'0' + last);

            if value.is_zero() && low && high {
                // Only zeros follow.
                push_repeated(out, b'0', digit_exponent - 1 - cutoff_min.max(cutoff_max));
                last = 0;
                break;
            }
            value.mul10();
            if !(low && high) {
                margin_low.mul10();
            }
        }
    } else {
        loop {
            digit_exponent -= 1;
            last = value.div_rem_digit(&scale);
            if value.is_zero() || digit_exponent == cutoff_max {
                break;
            }
            out.push(b'0' + last);
            value.mul10();
        }
    }

    let round_down = if low == high {
        // Both directions are fine: take the closer one, or the even digit in a tie.
        match value.double().compare(&scale) {
            std::cmp::Ordering::Less => true,
            std::cmp::Ordering::Equal => last & 1 == 0,
            std::cmp::Ordering::Greater => false,
        }
    } else {
        low
    };
    if round_down {
        out.push(b'0' + last);
    } else if last < 9 {
        out.push(b'0' + last + 1);
    } else {
        // Carry into the last digit that is not a nine.
        while out.len() > first && out.last() == Some(&b'9') {
            out.pop();
        }
        if out.len() > first {
            *out.last_mut().unwrap() += 1;
        } else {
            out.push(b'1');
            first_exponent += 1;
        }
    }
    first_exponent
}
