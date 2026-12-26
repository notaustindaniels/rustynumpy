//! The digits of `str` and `repr` of NumPy's numeric scalars (`genint_type_str`, the
//! `*type_str`, `*type_repr` and `legacy_*_format*` functions of `scalartypes.c.src`).

use rustynumpy_math::dragon4::{Float, Options, TrimMode, write_positional, write_scientific};
use rustynumpy_math::half;

use super::Legacy;
use crate::dtype::TypeNum;
use crate::element::{Element, c64, c128, f16};
use crate::pytext::{self, FloatFlags, FloatStyle};
use crate::with_number_type;

/// `str` and `repr` differ in the number of digits in the oldest legacy mode, and in what
/// surrounds the number.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum TextKind {
    Str,
    Repr,
}

/// Floats with a scalar type of their own.
trait FloatText: Float + Into<f64> {
    /// From here on, numbers are written with an exponent.
    const MAX_POSITIONAL: f64;
    /// Significant digits in legacy mode 1.13.
    const LEGACY_DIGITS: [u32; 2];
}
impl FloatText for f32 {
    const MAX_POSITIONAL: f64 = 1e6;
    const LEGACY_DIGITS: [u32; 2] = [6, 8];
}
impl FloatText for f64 {
    const MAX_POSITIONAL: f64 = 1e16;
    const LEGACY_DIGITS: [u32; 2] = [12, 17];
}

/// How to write a number.
#[derive(Clone, Copy)]
struct Style {
    legacy: Legacy,
    kind: TextKind,
}

impl Style {
    fn max_positional(self, now: f64) -> f64 {
        if self.legacy <= Legacy::V2_2 { 1e16 } else { now }
    }
}

/// The shortest digits that identify `v`, without exponent if its size is moderate.
fn write_float<F: FloatText>(out: &mut String, v: F, trim: TrimMode, sign: bool, style: Style) {
    let size = v.into().abs();
    let max = style.max_positional(F::MAX_POSITIONAL);
    let options = Options { sign, trim, ..Options::default() };
    if size == 0.0 || size.is_nan() || (1e-4..max).contains(&size) {
        write_positional(out, v, &options);
    } else {
        write_scientific(out, v, &Options { trim: TrimMode::DptZeros, ..options });
    }
}

fn write_half(out: &mut String, v: f16, style: Style) {
    let size = half::to_f64(v).abs();
    // Unlike the other types, a NaN counts as large, which makes no difference.
    if size == 0.0 || (1e-4..style.max_positional(1e3)).contains(&size) {
        let options = Options { trim: TrimMode::LeaveOneZero, ..Options::default() };
        write_positional(out, v, &options);
    } else {
        write_scientific(out, v, &Options { trim: TrimMode::DptZeros, ..Options::default() });
    }
}

fn write_complex<F: FloatText>(out: &mut String, re: F, im: F, style: Style) {
    let re_value: f64 = re.into();
    let trim = TrimMode::DptZeros;
    if re_value == 0.0 && !re_value.is_sign_negative() {
        write_float(out, im, trim, false, style);
        out.push('j');
        return;
    }
    out.push('(');
    write_float(out, re, trim, false, style);
    if im.into().is_nan() {
        out.push_str("+nan");
    } else {
        write_float(out, im, trim, true, style);
    }
    out.push_str("j)");
}

/// C's `%.{digits}g`, with a sign in front of every number if `sign` is set.
fn write_general<F: FloatText>(out: &mut String, v: F, sign: bool, kind: TextKind) {
    let digits = F::LEGACY_DIGITS[(kind == TextKind::Repr) as usize];
    let mut text = Vec::with_capacity(24);
    let flags = FloatFlags { sign, ..FloatFlags::default() };
    pytext::write_float(&mut text, v.into(), FloatStyle::General, digits, flags)
        .expect("the text is short");
    out.extend(text.iter().map(|&c| c as char));
}

fn write_legacy_float<F: FloatText>(out: &mut String, v: F, kind: TextKind) {
    let start = out.len();
    write_general(out, v, false, kind);
    let digits = out[start..].strip_prefix('-').unwrap_or(&out[start..]);
    if digits.bytes().all(|c| c.is_ascii_digit()) {
        out.push_str(".0");
    }
}

fn write_legacy_complex<F: FloatText>(out: &mut String, re: F, im: F, kind: TextKind) {
    let re_value: f64 = re.into();
    let only_imaginary = re_value == 0.0 && !re_value.is_sign_negative();
    if !only_imaginary {
        out.push('(');
        write_general(out, re, false, kind);
    }
    write_general(out, im, !only_imaginary, kind);
    if !im.into().is_finite() {
        out.push('*');
    }
    out.push('j');
    if !only_imaginary {
        out.push(')');
    }
}

/// Append an integer of up to 64 bits.
pub(super) fn write_int(out: &mut String, negative: bool, mut v: u64) {
    let mut digits = [0u8; 20];
    let mut start = digits.len();
    loop {
        start -= 1;
        digits[start] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if negative {
        out.push('-');
    }
    out.extend(digits[start..].iter().map(|&d| d as char));
}

/// Values whose text is known here.
trait NumberText: Element {
    fn write(self, out: &mut String, style: Style);
}
macro_rules! int_text {
    ($($t:ty),*) => {$(
        impl NumberText for $t {
            #[allow(unused_comparisons)]
            fn write(self, out: &mut String, _: Style) {
                let v = self as i128;
                write_int(out, v < 0, v.unsigned_abs() as u64);
            }
        }
    )*};
}
int_text!(i8, u8, i16, u16, i32, u32, i64, u64);
impl NumberText for bool {
    fn write(self, out: &mut String, _: Style) {
        out.push_str(if self { "True" } else { "False" });
    }
}
impl NumberText for f16 {
    fn write(self, out: &mut String, style: Style) {
        if style.legacy <= Legacy::V1_13 {
            write_legacy_float(out, half::to_f32(self), style.kind);
        } else {
            write_half(out, self, style);
        }
    }
}
macro_rules! float_text {
    ($($t:ty, $c:ty);*) => {$(
        impl NumberText for $t {
            fn write(self, out: &mut String, style: Style) {
                if style.legacy <= Legacy::V1_13 {
                    write_legacy_float(out, self, style.kind);
                } else {
                    write_float(out, self, TrimMode::LeaveOneZero, false, style);
                }
            }
        }
        impl NumberText for $c {
            fn write(self, out: &mut String, style: Style) {
                if style.legacy <= Legacy::V1_13 {
                    write_legacy_complex(out, self.re, self.im, style.kind);
                } else {
                    write_complex(out, self.re, self.im, style);
                }
            }
        }
    )*};
}
float_text!(f32, c64; f64, c128);

/// Append `str(x)` of a native, not necessarily aligned element of a numeric dtype, or its
/// `repr` without the name of the type. The text is ASCII.
///
/// # Safety
/// `ptr` must be readable as an element of the numeric dtype `num`.
pub(crate) unsafe fn write_number(
    out: &mut String,
    num: TypeNum,
    ptr: *const u8,
    legacy: Legacy,
    kind: TextKind,
) {
    with_number_type!(num, T => {
        // SAFETY: guaranteed by the caller.
        unsafe { T::read(ptr) }.write(out, Style { legacy, kind })
    }, _ => unreachable!("a numeric dtype"))
}
