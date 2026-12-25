//! Formatting of single numbers and strings.

use crate::{hex, hex_ucs4, legacy_mode, options, show};
use rnp_format::dragon4::*;
use rnp_format::error::Error;
use rnp_format::scalar::*;
use rnp_math::{Complex, f16};

fn parse_options(text: &str) -> FormatFloatOptions {
    let mut opts = FormatFloatOptions::default();
    for (name, value) in options(text) {
        let number = || Some(value.parse().unwrap());
        match name {
            "precision" => opts.precision = number(),
            "min_digits" => opts.min_digits = number(),
            "unique" => opts.unique = value == "1",
            "fractional" => opts.fractional = value == "1",
            "trim" => opts.trim = TrimMode::from_char(value.parse().unwrap()).unwrap(),
            "sign" => opts.sign = value == "1",
            "pad_left" => opts.pad_left = number(),
            "pad_right" => opts.pad_right = number(),
            "exp_digits" => opts.exp_digits = number(),
            _ => panic!("unknown option {name:?}"),
        }
    }
    opts
}

/// The same options for the functions without checks.
fn unchecked(opts: &FormatFloatOptions) -> Dragon4Options {
    let int = |value: Option<u32>| value.map_or(-1, |value| value as i32);
    Dragon4Options {
        digit_mode: if opts.unique {
            DigitMode::Unique
        } else {
            DigitMode::Exact
        },
        cutoff_mode: if opts.fractional {
            CutoffMode::FractionLength
        } else {
            CutoffMode::TotalLength
        },
        precision: int(opts.precision),
        min_digits: int(opts.min_digits),
        sign: opts.sign,
        trim: opts.trim,
        pad_left: int(opts.pad_left),
        pad_right: int(opts.pad_right),
        exp_digits: int(opts.exp_digits),
    }
}

fn format<T: Dragon4Float>(function: &str, x: T, options: &str) -> Result<String, Error> {
    let opts = parse_options(options);
    match function {
        "dragon4_positional" => dragon4_positional(x, &unchecked(&opts)),
        "dragon4_scientific" => dragon4_scientific(x, &unchecked(&opts)),
        "format_float_positional" => format_float_positional(x, &opts),
        "format_float_scientific" => format_float_scientific(x, &opts),
        _ => panic!("unknown function {function:?}"),
    }
}

/// A case consists of the function, the type and the bits of the number, and options.
pub fn run_float(case: &[&str]) -> String {
    let [function, dtype, bits, options] = case.try_into().unwrap();
    let bits = u64::from_str_radix(bits, 16).unwrap();
    show(match dtype {
        "e" => format(function, f16::from_bits(bits as u16), options),
        "f" => format(function, f32::from_bits(bits as u32), options),
        "d" => format(function, f64::from_bits(bits), options),
        _ => panic!("unknown type {dtype:?}"),
    })
}

/// A case consists of
///
/// * `str` or `repr`, the character code of the scalar's type, the legacy mode, and the
///   bits of the numbers or the bytes of the string,
/// * or `format`, a printf conversion such as `.6e`, `off`, and the bits of a double.
pub fn run_scalar(case: &[&str]) -> String {
    let [function, code, legacy, value] = case.try_into().unwrap();
    let legacy = legacy_mode(legacy);
    let bits = |i: usize| u64::from_str_radix(value.split('+').nth(i).unwrap(), 16).unwrap();
    macro_rules! call {
        ($str:ident, $repr:ident, $value:expr) => {
            if function == "str" {
                $str($value, legacy)
            } else {
                $repr($value, legacy)
            }
        };
    }
    if function == "format" {
        let (precision, conversion) = code[1..].split_at(code.len() - 2);
        let precision = precision.parse().unwrap();
        let conversion = match conversion {
            "e" => Conversion::Scientific,
            "f" => Conversion::Fixed,
            _ => {
                assert_eq!(
                    format_g(f64::from_bits(bits(0)), precision),
                    ascii_format(
                        f64::from_bits(bits(0)),
                        Conversion::General,
                        precision,
                        false
                    )
                );
                Conversion::General
            }
        };
        return ascii_format(f64::from_bits(bits(0)), conversion, precision, false);
    }
    match code {
        "e" => call!(float_str, float_repr, f16::from_bits(bits(0) as u16)),
        "f" => call!(float_str, float_repr, f32::from_bits(bits(0) as u32)),
        "d" => call!(float_str, float_repr, f64::from_bits(bits(0))),
        "F" => {
            let part = |i| f32::from_bits(bits(i) as u32);
            call!(complex_str, complex_repr, Complex::new(part(0), part(1)))
        }
        "D" => {
            let part = |i| f64::from_bits(bits(i));
            call!(complex_str, complex_repr, Complex::new(part(0), part(1)))
        }
        "S" if function == "str" => bytes_str(&hex(value)),
        "S" => bytes_repr(&hex(value), legacy),
        "U" => str_repr(&hex_ucs4(value), legacy),
        "V" if function == "str" => void_str(&hex(value)),
        "V" => void_repr(&hex(value), legacy),
        _ => panic!("unknown type {code:?}"),
    }
}
