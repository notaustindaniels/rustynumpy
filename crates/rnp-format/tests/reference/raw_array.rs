//! Array printing.  A case consists of these fields:
//!
//! * the function to call: `str`, `repr`, `array2string`, `scalar_str`, `scalar_repr`,
//!   or `repr:<class name>` for a subclass,
//! * the print options that differ from the defaults,
//! * the shape, e.g. `2x3`, or `-` for an array without dimensions,
//! * the dtype, see [`Parser::dtype`],
//! * the data in C order as hexadecimal digits,
//! * the text for the elements that need one, separated by `;`: `value:unit=iso` for
//!   datetimes, and `repr:str:type` for objects, where the type is `str`, `list` or
//!   something else.  The data contains the numbers of the objects.
//!
//! Text is written as hexadecimal digits of its UTF-8 encoding.

use crate::{hex, hex_str, legacy_mode};
use rnp_format::arrayprint::*;
use rnp_format::error::Error;
use rnp_math::{Complex, f16};
use std::borrow::Cow;
use std::collections::HashMap;

struct RawArray {
    shape: Vec<usize>,
    dtype: DType,
    data: Vec<u8>,
    /// The text for datetimes, by value and unit, e.g. `(-5, "10ms")`.
    iso: HashMap<(i64, String), String>,
    /// The objects that the data refers to by number.
    objects: Vec<Object>,
}

struct Object {
    repr: String,
    str: String,
    type_name: String,
}

impl PrintableArray for RawArray {
    fn shape(&self) -> &[usize] {
        &self.shape
    }

    fn dtype(&self) -> &DType {
        &self.dtype
    }

    fn element(&self, index: &[usize], fields: &[usize]) -> Element<'_> {
        let (index, rest) = index.split_at(self.shape.len());
        let position = self.shape.iter().zip(index).fold(0, |position, (n, i)| {
            assert!(i < n, "index {index:?} for shape {:?}", self.shape);
            position * n + i
        });
        let (offset, dtype) = self.dtype.locate(rest, fields);
        let bytes = &self.data[position * self.dtype.itemsize() + offset..][..dtype.itemsize()];
        self.read(bytes, dtype)
    }
}

impl RawArray {
    fn read<'a>(&'a self, bytes: &'a [u8], dtype: &DType) -> Element<'a> {
        // Reads a part of a complex number, or everything.
        macro_rules! read {
            ($type:ident, $swapped:expr) => {
                read!($type, $swapped, 0)
            };
            ($type:ident, $swapped:expr, $part:expr) => {{
                let bytes = bytes[$part * size_of::<$type>()..][..size_of::<$type>()].try_into();
                let value = $type::from_le_bytes(bytes.unwrap());
                if $swapped { value.swap_bytes() } else { value }
            }};
        }
        match *dtype {
            DType::Number { number, swapped } => match number {
                Number::Bool => Element::Bool(bytes[0] != 0),
                Number::Int8 => Element::Int(read!(i8, swapped).into()),
                Number::Int16 => Element::Int(read!(i16, swapped).into()),
                Number::Int32 => Element::Int(read!(i32, swapped).into()),
                Number::Int64 | Number::LongLong => Element::Int(read!(i64, swapped)),
                Number::UInt8 => Element::UInt(read!(u8, swapped).into()),
                Number::UInt16 => Element::UInt(read!(u16, swapped).into()),
                Number::UInt32 => Element::UInt(read!(u32, swapped).into()),
                Number::UInt64 | Number::ULongLong => Element::UInt(read!(u64, swapped)),
                Number::Float16 => Element::Float16(f16::from_bits(read!(u16, swapped))),
                Number::Float32 => Element::Float32(f32::from_bits(read!(u32, swapped))),
                Number::Float64 | Number::LongDouble => {
                    Element::Float64(f64::from_bits(read!(u64, swapped)))
                }
                Number::Complex64 => Element::Complex64(Complex::new(
                    f32::from_bits(read!(u32, swapped, 0)),
                    f32::from_bits(read!(u32, swapped, 1)),
                )),
                Number::Complex128 | Number::CLongDouble => Element::Complex128(Complex::new(
                    f64::from_bits(read!(u64, swapped, 0)),
                    f64::from_bits(read!(u64, swapped, 1)),
                )),
            },
            DType::Bytes(_) => Element::Bytes(Cow::Borrowed(bytes)),
            DType::Void(_) => Element::Void(Cow::Borrowed(bytes)),
            DType::Str { swapped, .. } => {
                let chars = bytes.chunks(4).map(|ch| {
                    let ch = u32::from_le_bytes(ch.try_into().unwrap());
                    if swapped { ch.swap_bytes() } else { ch }
                });
                Element::Str(chars.collect())
            }
            DType::Datetime {
                swapped,
                unit,
                count,
            } => {
                let value = read!(i64, swapped);
                let unit = format!("{count}{}", unit.abbreviation());
                let iso = self.iso.get(&(value, unit)).map_or("NaT", |iso| iso);
                Element::Datetime {
                    value,
                    iso: iso.into(),
                }
            }
            DType::Timedelta { swapped, .. } => Element::Timedelta(read!(i64, swapped)),
            DType::Object | DType::Other { .. } => {
                let object = &self.objects[read!(u64, false) as usize];
                if *dtype != DType::Object && object.type_name == "str" {
                    return Element::String((&object.str).into());
                }
                Element::Object {
                    repr: (&object.repr).into(),
                    str: (&object.str).into(),
                    is_list: object.type_name == "list",
                }
            }
            DType::Struct(_) | DType::Subarray { .. } => panic!("not a single element"),
        }
    }
}

struct Parser<'a>(&'a str);

impl<'a> Parser<'a> {
    /// Everything up to one of the given characters.
    fn until(&mut self, end: &[char]) -> &'a str {
        let (token, rest) = self.0.split_at(self.0.find(end).unwrap_or(self.0.len()));
        self.0 = rest;
        token
    }

    fn skip(&mut self, expected: char) {
        self.0 = self.0.strip_prefix(expected).unwrap_or_else(|| {
            panic!("expected {expected:?} at {:?}", self.0);
        });
    }

    fn number(&mut self) -> usize {
        self.until(&[',', ')', '|']).parse().unwrap()
    }

    /// A comma followed by 0 or 1.
    fn flag(&mut self) -> bool {
        self.skip(',');
        self.number() != 0
    }

    /// One of
    ///
    /// * the character code of a number, e.g. `d(<swapped>)`,
    /// * `S(<bytes>)`, `U(<characters>,<swapped>)`, `V(<bytes>)`, `O()`,
    /// * `M(<unit>,<count>,<swapped>)`, `m(...)`,
    /// * `T(<name>)` for anything else that contains strings,
    /// * `A(<shape>,<dtype>)` for subarrays,
    /// * `R(<itemsize>,<alignment>,<aligned>,<type name>|<field>|...)` for structured
    ///   dtypes with fields `<name>,<title>,<offset>,<dtype>`, where `-` stands for no
    ///   title or type name.
    fn dtype(&mut self) -> DType {
        let code = self.until(&['(']);
        self.skip('(');
        let dtype = match code {
            "S" => DType::Bytes(self.number()),
            "V" => DType::Void(self.number()),
            "O" => DType::Object,
            "U" => DType::Str {
                len: self.number(),
                swapped: self.flag(),
            },
            "M" | "m" => {
                let unit = TimeUnit::from_abbreviation(self.until(&[','])).unwrap();
                self.skip(',');
                let count = self.number() as i32;
                let swapped = self.flag();
                if code == "M" {
                    DType::Datetime {
                        unit,
                        count,
                        swapped,
                    }
                } else {
                    DType::Timedelta {
                        unit,
                        count,
                        swapped,
                    }
                }
            }
            "T" => {
                let name = hex_str(self.until(&[')']));
                DType::Other {
                    name,
                    itemsize: 8,
                    alignment: 8,
                }
            }
            "A" => {
                let shape = parse_shape(self.until(&[',']));
                self.skip(',');
                DType::Subarray {
                    shape,
                    base: Box::new(self.dtype()),
                }
            }
            "R" => {
                let itemsize = self.number();
                self.skip(',');
                let alignment = self.number();
                let aligned = self.flag();
                self.skip(',');
                let optional = |text| (text != "-").then(|| hex_str(text));
                let type_name = optional(self.until(&['|', ')']));
                let mut fields = Vec::new();
                while self.0.starts_with('|') {
                    self.skip('|');
                    let name = hex_str(self.until(&[',']));
                    self.skip(',');
                    let title = optional(self.until(&[',']));
                    self.skip(',');
                    let offset = self.number();
                    self.skip(',');
                    fields.push(Field {
                        name,
                        title,
                        offset,
                        dtype: self.dtype(),
                    });
                }
                DType::Struct(StructType {
                    fields,
                    itemsize,
                    alignment,
                    aligned,
                    type_name,
                })
            }
            _ => {
                let number = match code {
                    "?" => Number::Bool,
                    "b" => Number::Int8,
                    "B" => Number::UInt8,
                    "h" => Number::Int16,
                    "H" => Number::UInt16,
                    "i" => Number::Int32,
                    "I" => Number::UInt32,
                    "l" => Number::Int64,
                    "L" => Number::UInt64,
                    "q" => Number::LongLong,
                    "Q" => Number::ULongLong,
                    "e" => Number::Float16,
                    "f" => Number::Float32,
                    "d" => Number::Float64,
                    "g" => Number::LongDouble,
                    "F" => Number::Complex64,
                    "D" => Number::Complex128,
                    "G" => Number::CLongDouble,
                    _ => panic!("unknown dtype {code:?}"),
                };
                DType::Number {
                    number,
                    swapped: self.number() != 0,
                }
            }
        };
        self.skip(')');
        dtype
    }
}

pub fn parse_dtype(text: &str) -> DType {
    let mut parser = Parser(text);
    let dtype = parser.dtype();
    assert_eq!(parser.0, "");
    dtype
}

fn parse_shape(text: &str) -> Vec<usize> {
    match text {
        "-" => Vec::new(),
        _ => text.split('x').map(|n| n.parse().unwrap()).collect(),
    }
}

/// The options for a case, and the arguments `separator`, `prefix` and `suffix` of
/// `array2string`.
fn parse_options(text: &str) -> (PrintOptions, [String; 3]) {
    let mut options = PrintOptions::default();
    let mut arguments = [" ", "", ""].map(str::to_owned);
    for (name, value) in crate::options(text) {
        match name {
            "precision" => options.precision = value.parse().unwrap(),
            "threshold" => options.threshold = value.parse().unwrap(),
            "edgeitems" => options.edgeitems = value.parse().unwrap(),
            "linewidth" => options.linewidth = value.parse().unwrap(),
            "suppress" => options.suppress = value == "1",
            "nanstr" => options.nanstr = hex_str(value),
            "infstr" => options.infstr = hex_str(value),
            "sign" => options.sign = value.parse().unwrap(),
            "floatmode" => options.floatmode = value.parse().unwrap(),
            "legacy" => options.legacy = legacy_mode(value),
            "formatter" => options.formatter = Some(Formatter::new(test_formatter)),
            "separator" => arguments[0] = hex_str(value),
            "prefix" => arguments[1] = hex_str(value),
            "suffix" => arguments[2] = hex_str(value),
            _ => panic!("unknown option {name:?}"),
        }
    }
    (options, arguments)
}

/// Replaces some elements, including by text with multiple lines.
fn test_formatter(element: &Element<'_>) -> Option<String> {
    Some(match element {
        Element::Bool(x) => ["no\nnever", "yes"][*x as usize].to_owned(),
        Element::Int(x) if *x < 0 => format!("-{:#x}", x.unsigned_abs()),
        Element::Int(x) => format!("{x:#x}"),
        Element::UInt(x) => format!("{x:#x}"),
        Element::Float16(x) => format!("<{}>", (x.to_f64() < 0.0) as u8),
        Element::Float32(x) => format!("<{}>", (*x < 0.0) as u8),
        Element::Float64(x) => format!("<{}>", (*x < 0.0) as u8),
        Element::Bytes(x) => {
            let len = x.iter().rposition(|&ch| ch != 0).map_or(0, |i| i + 1);
            vec!["é"; len + 1].join("\r\n")
        }
        _ => return None,
    })
}

impl RawArray {
    /// Parses the last four fields of a case.
    fn parse(shape: &str, dtype: &str, data: &str, text: &str) -> RawArray {
        let mut array = RawArray {
            shape: parse_shape(shape),
            dtype: parse_dtype(dtype),
            data: hex(data),
            iso: HashMap::new(),
            objects: Vec::new(),
        };
        for text in text.split(';').filter(|text| !text.is_empty()) {
            if let Some((key, iso)) = text.split_once('=') {
                let (value, unit) = key.split_once(':').unwrap();
                array
                    .iso
                    .insert((value.parse().unwrap(), unit.to_owned()), hex_str(iso));
            } else {
                let mut parts = text.split(':');
                let mut next = || parts.next().expect("three parts");
                let (repr, str) = (hex_str(next()), hex_str(next()));
                array.objects.push(Object {
                    repr,
                    str,
                    type_name: next().to_owned(),
                });
            }
        }
        array
    }
}

/// Calls the function that a case is about.
pub fn run(case: &[&str]) -> Result<String, Error> {
    let [function, options, shape, dtype, data, text] = case.try_into().unwrap();
    let (options, [separator, prefix, suffix]) = parse_options(options);
    let array = RawArray::parse(shape, dtype, data, text);
    if let Some(class_name) = function.strip_prefix("repr:") {
        return array_repr_as(&array, &hex_str(class_name), &options);
    }
    match function {
        "str" => array_str(&array, &options),
        "repr" => array_repr(&array, &options),
        "array2string" => array2string(&array, &separator, &prefix, &suffix, &options),
        "scalar_str" => struct_scalar_str(&array, &options),
        "scalar_repr" => struct_scalar_repr(&array, &options),
        _ => panic!("unknown function {function:?}"),
    }
}
