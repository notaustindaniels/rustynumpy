//! Digits of integers and floats (`format_float_short` of CPython's `Python/pystrtod.c`).

use num_bigint::BigInt;
use rustynumpy_math::dragon4::{CutoffMode, DigitMode, digits};

use super::reserve;
use crate::bail;
use crate::error::Result;

/// How to write a float: the letters of C's `printf` in lower case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FloatStyle {
    /// `e`: scientific notation with `precision` digits after the point.
    Exponent,
    /// `f`: positional notation with `precision` digits after the point.
    Fixed,
    /// `g`: the shorter of both, with at most `precision` significant digits.
    General,
}

/// The `Py_DTSF_*` flags and the choice between lower and upper case.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FloatFlags {
    /// Write `+` in front of positive numbers and NaN.
    pub sign: bool,
    /// Make integers in positional notation end with `.0`.
    pub add_dot_0: bool,
    /// Keep a trailing point, and trailing zeros in general notation (`#`).
    pub alternate: bool,
    /// Drop the sign of negative numbers that round to zero (`z`).
    pub no_negative_zero: bool,
    /// `E`, `INF` and `NAN` instead of `e`, `inf` and `nan`.
    pub upper: bool,
}

/// The largest precision that `PyOS_double_to_string` accepts.
const MAX_PRECISION: u32 = i32::MAX as u32 - 1024;

/// Append `v` as `PyOS_double_to_string` writes it. Fails only if `precision` is close to
/// `i32::MAX` or asks for more memory than there is.
pub fn write_float(
    out: &mut Vec<u8>,
    v: f64,
    style: FloatStyle,
    precision: u32,
    flags: FloatFlags,
) -> Result<()> {
    if precision > MAX_PRECISION {
        bail!(Value, "precision too big");
    }
    let start = out.len();
    let limit = precision as i32;
    let (cutoff, count) = match style {
        FloatStyle::Exponent => (CutoffMode::TotalLength, limit + 1),
        FloatStyle::Fixed => (CutoffMode::FractionLength, limit),
        FloatStyle::General => (CutoffMode::TotalLength, limit.max(1)),
    };
    let Some(exponent) = digits(v, DigitMode::Exact, cutoff, count, -1, out) else {
        write_special(out, v, flags);
        return Ok(());
    };
    let point = trim_digits(out, start, exponent);
    let precision = precision as i64;
    let (use_exponent, last) = match style {
        FloatStyle::Exponent => (true, precision + 1),
        FloatStyle::Fixed => (false, point + precision),
        FloatStyle::General => {
            let precision = precision.max(1);
            let limit = precision - flags.add_dot_0 as i64;
            (point <= -4 || point > limit, if flags.alternate { precision } else { 0 })
        }
    };
    layout(out, start, v.is_sign_negative(), point, use_exponent, last, flags)
}

/// Append the shortest digits that identify `v` (style `r`).
pub(super) fn write_shortest(out: &mut Vec<u8>, v: f64, flags: FloatFlags) {
    let start = out.len();
    let Some(exponent) = digits(v, DigitMode::Unique, CutoffMode::TotalLength, -1, -1, out) else {
        return write_special(out, v, flags);
    };
    let point = trim_digits(out, start, exponent);
    let use_exponent = point <= -4 || point > 16;
    layout(out, start, v.is_sign_negative(), point, use_exponent, 0, flags)
        .expect("the text is short");
}

fn write_special(out: &mut Vec<u8>, v: f64, flags: FloatFlags) {
    // The sign of a NaN is ignored.
    if v == f64::NEG_INFINITY {
        out.push(b'-');
    } else if flags.sign {
        out.push(b'+');
    }
    out.extend_from_slice(match (v.is_nan(), flags.upper) {
        (true, false) => b"nan",
        (true, true) => b"NAN",
        (false, false) => b"inf",
        (false, true) => b"INF",
    });
}

/// Remove trailing zeros of the digits from `start` on. Returns the position of the decimal
/// point relative to the first digit.
fn trim_digits(out: &mut Vec<u8>, start: usize, exponent: i32) -> i64 {
    while out.len() > start && out.last() == Some(&b'0') {
        out.pop();
    }
    if out.len() == start {
        // A single zero stands for the number zero.
        out.push(b'0');
        return 1;
    }
    exponent as i64 + 1
}

/// Replace the digits at the end of `out` by the finished number. `point` is the position of
/// the decimal point and `last` the position after the last digit to print at least.
fn layout(
    out: &mut Vec<u8>,
    start: usize,
    negative: bool,
    mut point: i64,
    use_exponent: bool,
    mut last: i64,
    flags: FloatFlags,
) -> Result<()> {
    let exponent = point - 1;
    if use_exponent {
        point = 1;
    }
    let minimum = if !use_exponent && flags.add_dot_0 { point + 1 } else { point };
    last = last.max(minimum);
    let count = (out.len() - start) as i64;
    let first = (point - 1).min(0);

    // The number is written after its digits, which are removed at the end.
    let text = out.len();
    reserve(out, (last.max(count) - first) as usize + 32 + count as usize)?;
    let zeros = |out: &mut Vec<u8>, n: i64| out.resize(out.len() + n.max(0) as usize, b'0');

    let is_zero = count == 1 && out[start] == b'0';
    if negative && !(flags.no_negative_zero && is_zero) {
        out.push(b'-');
    } else if flags.sign {
        out.push(b'+');
    }
    if point <= 0 {
        out.extend_from_slice(b"0.");
        zeros(out, -point);
        out.extend_from_within(start..text);
    } else if point <= count {
        let split = start + point as usize;
        out.extend_from_within(start..split);
        out.push(b'.');
        out.extend_from_within(split..text);
    } else {
        out.extend_from_within(start..text);
        zeros(out, point - count);
        out.push(b'.');
    }
    zeros(out, last - count.max(point));
    if out.last() == Some(&b'.') && !flags.alternate {
        out.pop();
    }
    if use_exponent {
        out.push(if flags.upper { b'E' } else { b'e' });
        out.push(if exponent < 0 { b'-' } else { b'+' });
        let n = exponent.unsigned_abs();
        if n >= 100 {
            out.push(b'0' + (n / 100) as u8);
        }
        out.extend_from_slice(&[b'0' + (n / 10 % 10) as u8, b'0' + (n % 10) as u8]);
    }

    let end = out.len();
    out.copy_within(text..end, start);
    out.truncate(end - count as usize);
    Ok(())
}

/// Python refuses to convert longer numbers from or to decimal text, because that takes
/// quadratic time (`sys.get_int_max_str_digits()`).
pub(super) const MAX_DECIMAL_DIGITS: usize = 4300;

/// Append `v` in base 2, 8, 10 or 16 without a prefix.
pub(super) fn write_int(out: &mut Vec<u8>, v: &BigInt, base: u32) -> Result<()> {
    // 4300 digits are 14285 bits.
    if base == 10 && v.bits() > 14285 {
        return too_many_digits();
    }
    let text = v.to_str_radix(base);
    if base == 10 && text.trim_start_matches('-').len() > MAX_DECIMAL_DIGITS {
        return too_many_digits();
    }
    out.extend_from_slice(text.as_bytes());
    Ok(())
}

fn too_many_digits() -> Result<()> {
    bail!(
        Value,
        "Exceeds the limit ({MAX_DECIMAL_DIGITS} digits) for integer string conversion; \
         use sys.set_int_max_str_digits() to increase the limit"
    )
}
