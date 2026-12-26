//! `str()` of NumPy's numeric scalars (`genint_type_str` and the `*type_str` functions of
//! `scalartypes.c.src`).

use rustynumpy_math::dragon4::{Float, Options, TrimMode, write_positional, write_scientific};
use rustynumpy_math::half;

use crate::dtype::TypeNum;
use crate::element::{Element, f16};
use crate::with_number_type;

/// Floats with a scalar type of their own.
trait FloatText: Float + Into<f64> {
    /// From here on, numbers are written with an exponent.
    const MAX_POSITIONAL: f64;
}
impl FloatText for f32 {
    const MAX_POSITIONAL: f64 = 1e6;
}
impl FloatText for f64 {
    const MAX_POSITIONAL: f64 = 1e16;
}

/// The shortest digits that identify `v`, without exponent if its size is moderate.
fn write_float<F: FloatText>(out: &mut String, v: F, trim: TrimMode, sign: bool) {
    let size = v.into().abs();
    let positional = size == 0.0 || size.is_nan() || (1e-4..F::MAX_POSITIONAL).contains(&size);
    let options = Options { sign, trim, ..Options::default() };
    if positional {
        write_positional(out, v, &options);
    } else {
        write_scientific(out, v, &Options { trim: TrimMode::DptZeros, ..options });
    }
}

fn write_half(out: &mut String, v: f16) {
    let size = half::to_f64(v).abs();
    // Unlike the other types, a NaN counts as large, which makes no difference.
    if size == 0.0 || (1e-4..1e3).contains(&size) {
        let options = Options { trim: TrimMode::LeaveOneZero, ..Options::default() };
        write_positional(out, v, &options);
    } else {
        write_scientific(out, v, &Options { trim: TrimMode::DptZeros, ..Options::default() });
    }
}

fn write_complex<F: FloatText>(out: &mut String, re: F, im: F) {
    let re_value: f64 = re.into();
    let trim = TrimMode::DptZeros;
    if re_value == 0.0 && !re_value.is_sign_negative() {
        write_float(out, im, trim, false);
        out.push('j');
        return;
    }
    out.push('(');
    write_float(out, re, trim, false);
    if im.into().is_nan() {
        out.push_str("+nan");
    } else {
        write_float(out, im, trim, true);
    }
    out.push_str("j)");
}

fn write_int(out: &mut String, negative: bool, mut v: u64) {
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

/// Values whose `str()` is known here.
pub(crate) trait ScalarStr: Element {
    fn write_str(self, out: &mut String);
}
macro_rules! int_str {
    ($($t:ty),*) => {$(
        impl ScalarStr for $t {
            #[allow(unused_comparisons)]
            fn write_str(self, out: &mut String) {
                let v = self as i128;
                write_int(out, v < 0, v.unsigned_abs() as u64);
            }
        }
    )*};
}
int_str!(i8, u8, i16, u16, i32, u32, i64, u64);
impl ScalarStr for bool {
    fn write_str(self, out: &mut String) {
        out.push_str(if self { "True" } else { "False" });
    }
}
impl ScalarStr for f16 {
    fn write_str(self, out: &mut String) {
        write_half(out, self);
    }
}
macro_rules! float_str {
    ($($t:ty, $c:ident);*) => {$(
        impl ScalarStr for $t {
            fn write_str(self, out: &mut String) {
                write_float(out, self, TrimMode::LeaveOneZero, false);
            }
        }
        impl ScalarStr for crate::element::$c {
            fn write_str(self, out: &mut String) {
                write_complex(out, self.re, self.im);
            }
        }
    )*};
}
float_str!(f32, c64; f64, c128);

/// Append `str(np.<num>(element))` of a native, not necessarily aligned element to `out`.
/// The text is ASCII.
///
/// # Safety
/// `ptr` must be readable as an element of the numeric dtype `num`.
pub(crate) unsafe fn write_scalar_str(out: &mut String, num: TypeNum, ptr: *const u8) {
    with_number_type!(num, T => {
        // SAFETY: guaranteed by the caller.
        unsafe { T::read(ptr) }.write_str(out)
    }, _ => unreachable!("a numeric dtype"))
}
