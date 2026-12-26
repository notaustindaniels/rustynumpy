//! Text of the floats and complex numbers in an array: `FloatingFormat` and
//! `ComplexFloatingFormat` of `_core/arrayprint.py`.

use rustynumpy_math::dragon4::{
    CutoffMode, DigitMode, Options, TooLarge, TrimMode, try_positional, try_scientific,
};
use rustynumpy_math::half;

use super::element::{ElementOptions, Elements, Reader};
use super::python::{char_len, push_spaces, rstrip};
use super::{FloatMode, Legacy, Sign};
use crate::dtype::TypeNum;
use crate::element::f16;
use crate::error::Result;
use crate::{bail, err};

/// A float of one of the three sizes.
#[derive(Clone, Copy)]
pub(super) enum Real {
    Half(f16),
    Single(f32),
    Double(f64),
}

impl Real {
    pub fn value(self) -> f64 {
        match self {
            Real::Half(v) => half::to_f64(v),
            Real::Single(v) => v as f64,
            Real::Double(v) => v,
        }
    }

    pub fn positional(self, options: &Options) -> Result<String> {
        too_large(match self {
            Real::Half(v) => try_positional(v, options),
            Real::Single(v) => try_positional(v, options),
            Real::Double(v) => try_positional(v, options),
        })
    }

    pub fn scientific(self, options: &Options) -> Result<String> {
        too_large(match self {
            Real::Half(v) => try_scientific(v, options),
            Real::Single(v) => try_scientific(v, options),
            Real::Double(v) => try_scientific(v, options),
        })
    }
}

fn too_large(text: Result<String, TooLarge>) -> Result<String> {
    text.map_err(|e| err!(Runtime, "{e}"))
}

/// A Python `int` as C's `int`.
pub(super) fn c_int(v: isize) -> Result<i32> {
    i32::try_from(v).map_err(|_| err!(Overflow, "Python int too large to convert to C int"))
}

/// Which part of the elements to print.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Part {
    Real,
    Imag,
}

/// Limits of the positional notation for one type, in its own precision.
struct Limits {
    /// Numbers from here on are printed with an exponent.
    max: f64,
    /// As are smaller ones.
    min: f64,
    /// The quotient of the largest and the smallest number, rounded to the type.
    ratio: fn(f64, f64) -> f64,
}

impl Limits {
    fn of(num: TypeNum, legacy: Legacy) -> Limits {
        let modern = legacy > Legacy::V2_2;
        match num {
            TypeNum::Half => Limits {
                // 1e8 becomes infinite as a half.
                max: if modern { 1e3 } else { f64::INFINITY },
                min: half::to_f64(half::from_f64(1e-4)),
                ratio: |a, b| half::to_f64(half::from_f64(a / b)),
            },
            TypeNum::Float | TypeNum::CFloat => Limits {
                max: if modern { 1e6 } else { 1e8 },
                min: 1e-4f32 as f64,
                ratio: |a, b| (a as f32 / b as f32) as f64,
            },
            _ => Limits { max: 1e8, min: 1e-4, ratio: |a, b| a / b },
        }
    }
}

/// How to print the floats of an array so that they line up.
pub(super) struct FloatFormat {
    reader: Reader,
    part: Part,
    nanstr: String,
    infstr: String,
    plus: bool,
    exponential: bool,
    pad_left: i32,
    pad_right: i32,
    /// `None` if there were no finite numbers to derive the format from.
    digits: Option<Options>,
}

/// The lengths of the integer part, the digits after the point and the exponent.
fn part_lengths(text: &str) -> (i32, i32, i32) {
    let (digits, exponent) = text.split_once('e').unwrap_or((text, ""));
    let (int, frac) = digits.split_once('.').unwrap_or((digits, ""));
    (int.len() as i32, frac.len() as i32, exponent.len() as i32)
}

impl FloatFormat {
    pub fn new(
        data: &Elements,
        part: Part,
        mode: FloatMode,
        sign: Sign,
        options: &ElementOptions,
    ) -> Result<FloatFormat> {
        let legacy = options.legacy;
        let old = legacy <= Legacy::V1_13;
        // Without a scalar's freedom, this version always kept a column for the sign.
        let sign = if old && !data.is_scalar && sign == Sign::Minus { Sign::Space } else { sign };
        let precision = match mode {
            FloatMode::Unique => -1,
            _ if options.precision < 0 => bail!(Value, "precision must be >= 0"),
            _ => options.precision,
        };
        let reader = Reader::new(data.dtype());

        // Judge the finite numbers together.
        let (mut finite, mut others) = (0usize, 0usize);
        let (mut min, mut max) = (f64::INFINITY, 0.0f64);
        let (mut any_signbit, mut any_neginf) = (false, false);
        data.visit(|p| {
            // SAFETY: `p` is an element of the dtype the reader is for.
            let v = unsafe { reader.real(p, part) }.value();
            if v.is_finite() {
                finite += 1;
                any_signbit |= v.is_sign_negative();
                if v != 0.0 {
                    min = min.min(v.abs());
                    max = max.max(v.abs());
                }
            } else {
                others += 1;
                any_neginf |= v < 0.0;
            }
            Ok(())
        })?;
        let limits = Limits::of(data.dtype().num(), legacy);
        let exponential = max > 0.0
            && (max >= limits.max
                || !options.suppress && (min < limits.min || (limits.ratio)(max, min) > 1000.0));

        let mut this = FloatFormat {
            reader,
            part,
            nanstr: options.nanstr.clone(),
            infstr: options.infstr.clone(),
            plus: sign == Sign::Plus,
            exponential,
            pad_left: 0,
            pad_right: 0,
            digits: None,
        };
        if finite > 0 {
            let exact = mode == FloatMode::Fixed || exponential && old;
            let first = Options {
                digit_mode: if exact { DigitMode::Exact } else { DigitMode::Unique },
                cutoff_mode: CutoffMode::FractionLength,
                precision: c_int(precision)?,
                sign: this.plus,
                trim: if exact { TrimMode::None } else { TrimMode::Zeros },
                ..Options::default()
            };
            if exact && first.precision < 0 {
                bail!(Type, "in non-unique mode `precision` must be supplied");
            }
            // Print all numbers once to find out how much room they need.
            let (mut int_len, mut frac_len, mut exp_len) = (0, 0, 0);
            data.visit(|p| {
                // SAFETY: as above.
                let v = unsafe { reader.real(p, part) };
                if !v.value().is_finite() {
                    return Ok(());
                }
                let text = if exponential { v.scientific(&first)? } else { v.positional(&first)? };
                let (int, frac, exp) = part_lengths(&text);
                let has_sign = text.starts_with(['-', '+']) as i32;
                int_len = int_len.max(if old { int - has_sign } else { int });
                frac_len = frac_len.max(frac);
                exp_len = exp_len.max(exp);
                Ok(())
            })?;
            let mut digits = first;
            if exponential {
                digits.exp_digits = exp_len - 1;
                digits.trim = TrimMode::None;
                digits.precision = frac_len;
                digits.min_digits = frac_len;
                this.pad_left = if old { 3 } else { int_len };
                this.pad_right = digits.exp_digits + 2 + frac_len;
            } else {
                this.pad_left = if old { 1 + int_len } else { int_len };
                this.pad_right = frac_len;
                if matches!(mode, FloatMode::Fixed | FloatMode::MaxPrecEqual) {
                    digits.precision = frac_len;
                    digits.min_digits = frac_len;
                    digits.trim = TrimMode::None;
                } else {
                    digits.trim = TrimMode::Zeros;
                    digits.min_digits = 0;
                }
            }
            this.digits = Some(digits);
        }
        if !old && sign == Sign::Space && !any_signbit {
            this.pad_left += 1;
        }
        if others > 0 {
            let room = this.pad_right + 1;
            let signed = (sign != Sign::Minus || any_neginf) as i32;
            this.pad_left = this
                .pad_left
                .max(char_len(&this.nanstr) as i32 - room)
                .max(char_len(&this.infstr) as i32 + signed - room);
        }
        if let Some(digits) = &mut this.digits {
            digits.pad_left = this.pad_left;
            if !exponential {
                digits.pad_right = this.pad_right;
            }
        }
        Ok(this)
    }

    /// # Safety
    /// `p` must point to an element of the dtype this format was made for.
    pub unsafe fn write(&self, out: &mut String, p: *const u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let v = unsafe { self.reader.real(p, self.part) };
        let value = v.value();
        if !value.is_finite() {
            let sign = match () {
                _ if value < 0.0 => "-",
                _ if self.plus => "+",
                _ => "",
            };
            let text = if value.is_nan() { &self.nanstr } else { &self.infstr };
            let width = (self.pad_left + self.pad_right + 1).max(0) as usize;
            push_spaces(out, width.saturating_sub(char_len(text) + sign.len()));
            out.push_str(sign);
            out.push_str(text);
            return Ok(());
        }
        // Only with a negative `edgeitems` are there elements that were not looked at.
        let Some(digits) = &self.digits else {
            bail!(Type, "'NoneType' object cannot be interpreted as an integer");
        };
        out.push_str(&if self.exponential { v.scientific(digits)? } else { v.positional(digits)? });
        Ok(())
    }
}

/// How to print the complex numbers of an array.
pub(super) struct ComplexFormat {
    re: FloatFormat,
    im: FloatFormat,
}

impl ComplexFormat {
    pub fn new(data: &Elements, options: &ElementOptions) -> Result<ComplexFormat> {
        let (re, im) = match options.legacy {
            Legacy::V1_13 => (FloatMode::MaxPrecEqual, FloatMode::MaxPrec),
            _ => (options.floatmode, options.floatmode),
        };
        Ok(ComplexFormat {
            re: FloatFormat::new(data, Part::Real, re, options.sign, options)?,
            im: FloatFormat::new(data, Part::Imag, im, Sign::Plus, options)?,
        })
    }

    /// # Safety
    /// As for [`FloatFormat::write`].
    pub unsafe fn write(&self, out: &mut String, p: *const u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            self.re.write(out, p)?;
            let start = out.len();
            self.im.write(out, p)?;
            let end = start + rstrip(&out[start..]).len();
            out.insert(end, 'j');
        }
        Ok(())
    }
}
