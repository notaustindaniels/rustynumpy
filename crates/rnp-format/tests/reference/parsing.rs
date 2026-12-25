//! Conversion of text to numbers.
//!
//! Text is written as hexadecimal digits of its bytes or, where the functions take code
//! points, of its UCS4 encoding.  Floating point numbers in the results are written as
//! hexadecimal bits, and as `nan` whatever the bits of the NaN are.

use crate::{hex, hex_ucs4, legacy_mode};
use rnp_format::error::Error;
use rnp_format::parse::fromstring::*;
use rnp_format::parse::numpyos::*;
use rnp_format::parse::python::*;
use rnp_format::parse::textreading::*;
use rnp_math::{Complex, f16};

/// The text for a value in the data files.
trait Show {
    fn show(&self) -> String;
}

macro_rules! show {
    ($($type:ty => |$x:ident| $text:expr;)*) => {
        $(impl Show for $type {
            fn show(&self) -> String {
                let $x = self;
                $text
            }
        })*
    };
}

macro_rules! show_integers {
    ($($type:ty)*) => {
        show! { $($type => |x| x.to_string();)* }
    };
}

macro_rules! show_floats {
    ($($type:ty)*) => {
        show! {
            $($type => |x| {
                if x.is_nan() { "nan".to_owned() } else { format!("{:x}", x.to_bits()) }
            };)*
        }
    };
}

show_integers! { i8 i16 i32 i64 u8 u16 u32 u64 i128 }
show_floats! { f16 f32 f64 }
show! {
    bool => |x| (*x as u8).to_string();
    LongLong => |x| x.0.show();
    ULongLong => |x| x.0.show();
    LongDouble => |x| x.0.show();
}

impl<T: Show> Show for Complex<T> {
    fn show(&self) -> String {
        format!("{}+{}", self.re.show(), self.im.show())
    }
}

impl<T: Show> Show for Vec<T> {
    fn show(&self) -> String {
        self.iter().map(T::show).collect::<Vec<_>>().join(" ")
    }
}

impl<T: Show> Show for Option<T> {
    fn show(&self) -> String {
        self.as_ref().map_or("None".to_owned(), T::show)
    }
}

impl<T: Show> Show for Result<T, Error> {
    fn show(&self) -> String {
        crate::show(self.as_ref().map(T::show).map_err(Error::clone))
    }
}

/// A value and the number of bytes that were read.
impl<T: Show> Show for (T, usize) {
    fn show(&self) -> String {
        format!("{} {}", self.0.show(), self.1)
    }
}

/// Calls a macro with the type for a character code.
macro_rules! with_type {
    ($code:expr, $call:ident, { $($pattern:pat => $type:ty,)* }) => {
        match $code {
            $($pattern => $call!($type),)*
            code => panic!("unknown type {code:?}"),
        }
    };
}

fn literal(text: &str) -> Literal {
    match text {
        "python" => Literal::Python,
        _ => Literal::NumPy(legacy_mode(text)),
    }
}

/// Runs one of these cases:
///
/// * `<name of a C function>`, text,
/// * `int`, the type of the text, `python` or the legacy mode, type or `python`, text,
/// * `float` or `complex`, the type of the text, `python` or the legacy mode, text,
/// * `longdouble`, the type of the text, text,
/// * `fromstring` or `fromfile`, type, separator, count, text,
/// * `loadtxt`, type, imaginary unit, text.
pub fn run(case: &[&str]) -> String {
    match *case {
        ["PyOS_string_to_double", text] => string_to_double(&hex(text)).show(),
        ["PyOS_strtol", text] => pyos_strtol(&hex(text)).show(),
        ["PyOS_strtoul", text] => pyos_strtoul(&hex(text)).show(),
        ["strtoll", text] => strtoll(&hex(text)).show(),
        ["strtoull", text] => strtoull(&hex(text)).show(),
        ["strtod", text] => {
            let Strtold {
                value,
                len,
                range_error,
            } = ascii_strtold(&hex(text));
            format!("{} {}", (value, len).show(), range_error as u8)
        }
        ["int", text_type, mode, dtype, text] => {
            let value = match text_type {
                "S" => int_from_bytes(&hex(text)),
                _ => int_from_ucs4(&hex_ucs4(text), literal(mode)),
            };
            let c_type = match dtype {
                "q" | "Q" => CInteger::LongLong,
                _ => CInteger::Long,
            };
            macro_rules! cast {
                ($type:ty) => {
                    value
                        .and_then(|x| <$type>::from_python_int(x, c_type))
                        .show()
                };
            }
            if dtype == "python" {
                return value.show();
            }
            with_type!(dtype, cast, {
                "b" => i8, "h" => i16, "i" => i32, "l" | "q" => i64,
                "B" => u8, "H" => u16, "I" => u32, "L" | "Q" => u64,
            })
        }
        ["float", "S", mode, text] => float_from_bytes(&hex(text), literal(mode)).show(),
        ["float", _, mode, text] => float_from_ucs4(&hex_ucs4(text), literal(mode)).show(),
        ["complex", "S", _, text] => complex_from_bytes(&hex(text)).show(),
        ["complex", _, mode, text] => complex_from_ucs4(&hex_ucs4(text), literal(mode)).show(),
        ["longdouble", text_type, text] => {
            let result = match text_type {
                "S" => longdouble_from_bytes(&hex(text)),
                _ => longdouble_from_ucs4(&hex_ucs4(text)),
            };
            result
                .map(|(value, warning)| (value, warning as usize))
                .show()
        }
        [
            function @ ("fromstring" | "fromfile"),
            dtype,
            separator,
            count,
            text,
        ] => {
            let (separator, text) = (hex(separator), hex(text));
            let count = (count != "-1").then(|| count.parse().unwrap());
            macro_rules! read {
                ($type:ty) => {
                    if function == "fromstring" {
                        from_string::<$type>(&text, &separator, count).show()
                    } else {
                        let mut stream = ReadStream::new(&text[..]);
                        from_file::<$type, _>(&mut stream, &separator, count).show()
                    }
                };
            }
            with_type!(dtype, read, {
                "?" => bool,
                "b" => i8, "h" => i16, "i" => i32, "l" => i64, "q" => LongLong,
                "B" => u8, "H" => u16, "I" => u32, "L" => u64, "Q" => ULongLong,
                "e" => f16, "f" => f32, "d" => f64, "g" => LongDouble,
                "F" => Complex<f32>, "D" => Complex<f64>,
            })
        }
        ["loadtxt", dtype, imaginary_unit, text] => {
            let text = hex_ucs4(text);
            let imaginary_unit = imaginary_unit.parse().unwrap();
            macro_rules! read {
                ($type:ty) => {
                    <$type>::from_field(&text, imaginary_unit).show()
                };
            }
            with_type!(dtype, read, {
                "?" => bool,
                "b" => i8, "h" => i16, "i" => i32, "l" => i64,
                "B" => u8, "H" => u16, "I" => u32, "L" => u64,
                "f" => f32, "d" => f64, "F" => Complex<f32>, "D" => Complex<f64>,
            })
        }
        _ => panic!("unknown case {case:?}"),
    }
}
