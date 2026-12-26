//! Floating point flags that Python's conversion of text to a number leaves behind
//! (`_Py_dg_strtod` in CPython's `dtoa.c`). NumPy finds them after a cast and reports, for
//! example, "overflow encountered in cast" for `1e330`, but nothing for `1e400`.

use rustynumpy_math::fpe::{self, FpFlags, guarded};
use smallvec::SmallVec;

use crate::pytext;

/// `10**(16 * 2**j)`
const BIG: [f64; 5] = [1e16, 1e32, 1e64, 1e128, 1e256];
/// The inverse, except that the last one is `2**106 * 1e-256`: numbers that small are kept
/// scaled until their digits are known.
const TINY: [f64; 5] =
    [1e-16, 1e-32, 1e-64, 1e-128, 9007199254740992.0 * 9007199254740992.0 * 1e-256];

/// Raise the flags of the conversion of `text`, which was successful. It contains up to two
/// numbers.
pub(in super::super) fn raise(text: &[u32]) {
    let ascii: SmallVec<[u8; 64]> = text
        .iter()
        .filter(|&&c| c != '_' as u32)
        .map(|&c| match c {
            0..0x80 => c as u8,
            _ => pytext::decimal_value(c).map_or(b' ', |digit| b'0' + digit),
        })
        .collect();
    let mut rest = &ascii[..];
    while let Some(start) = rest.iter().position(|&c| c.is_ascii_digit() || c == b'.') {
        let (flags, len) = flags(&rest[start..]);
        if !flags.is_empty() {
            fpe::raise(flags);
        }
        rest = &rest[start + len..];
    }
}

/// Flags for the number without sign at the start of `s`, and its length.
///
/// They come from the first approximation, which multiplies some 16 digits by powers of ten.
/// Everything after that is done with integers or cannot leave the range.
fn flags(s: &[u8]) -> (FpFlags, usize) {
    let count = |s: &[u8]| s.iter().take_while(|c| c.is_ascii_digit()).count();
    let whole = count(s);
    let point = (s.get(whole) == Some(&b'.')) as usize;
    let fraction = if point == 1 { count(&s[whole + 1..]) } else { 0 };
    let mantissa = &s[..whole + point + fraction];
    let mut len = mantissa.len();
    let mut exponent = 0i64;
    if matches!(s.get(len), Some(b'e' | b'E')) {
        let sign = matches!(s.get(len + 1), Some(b'+' | b'-')) as usize;
        let start = len + 1 + sign;
        let digits = &s[start.min(s.len())..];
        let digits = &digits[..count(digits)];
        if !digits.is_empty() {
            exponent = digits
                .iter()
                .fold(0i64, |v, &d| v.saturating_mul(10).saturating_add((d - b'0') as i64))
                .min(1 << 40);
            if s[len + 1] == b'-' {
                exponent = -exponent;
            }
            len = start + digits.len();
        }
    }

    // The number is `digits * 10**e`, without zeros at either end of the digits.
    let digits = mantissa.iter().filter(|&&c| c != b'.');
    let (mut total, mut used, mut zeros) = (0usize, 0usize, 0usize);
    let (mut leading, mut v) = (0u64, 0u64);
    for &d in digits {
        if total == 0 && d == b'0' {
            continue;
        }
        total += 1;
        zeros = if d == b'0' { zeros + 1 } else { 0 };
        if total <= 16 {
            leading = 10 * leading + (d - b'0') as u64;
            if d != b'0' {
                (v, used) = (leading, total);
            }
        }
    }
    let count = total - zeros;
    if count == 0 {
        return (FpFlags::EMPTY, len);
    }
    let e = exponent - fraction as i64 + zeros as i64;
    if count > 16 {
        (v, used) = (leading, 16);
    }
    let spare = 15 - count as i64;
    if spare >= 0 && (-22..=22 + spare).contains(&e) {
        return (FpFlags::EMPTY, len); // one or two exact steps
    }

    let mut v = v as f64;
    let e = e + (count - used) as i64;
    let mut big = e.unsigned_abs() / 16;
    let small = 10f64.powi((e.unsigned_abs() % 16) as i32);
    if e > 0 {
        v *= small;
        if big == 0 || big > 308 / 16 {
            return (FpFlags::EMPTY, len);
        }
        // Room for the last multiplication, which C makes in the same way.
        v /= 9007199254740992.0;
        // Products that are not used must not be computed: they would raise flags.
        for factor in BIG {
            if big & 1 == 1 {
                v = guarded(v) * factor;
            }
            big >>= 1;
        }
        return (if v.is_infinite() { FpFlags::OVERFLOW } else { FpFlags::EMPTY }, len);
    }
    v /= small;
    if big >= 32 {
        return (FpFlags::EMPTY, len);
    }
    for factor in TINY {
        if big & 1 == 1 {
            v = guarded(v) * factor;
        }
        big >>= 1;
    }
    (if v < f64::MIN_POSITIVE { FpFlags::UNDERFLOW } else { FpFlags::EMPTY }, len)
}
