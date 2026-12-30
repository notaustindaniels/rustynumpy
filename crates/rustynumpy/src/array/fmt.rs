//! `{}` and `{:?}` print arrays like `str` and `repr` do in Python.

use super::{Array, ArrayView, ArrayViewMut, Elements, shape_of};
use crate::text::code_points;
use rustynumpy_core::dtype::Title;
use rustynumpy_core::format::arrayprint as ap;
use rustynumpy_core::math::{Complex, f16};
use rustynumpy_core::{self as engine, TypeNum};
use std::borrow::Cow;
use std::fmt;

/// An array as the module that prints arrays wants it.
pub(crate) struct Printer<'a> {
    array: &'a ArrayView<'a>,
    dtype: ap::DType,
}

impl<'a> Printer<'a> {
    pub fn new(array: &'a ArrayView<'_>) -> Printer<'a> {
        Printer {
            array,
            dtype: describe(&array.raw.dtype),
        }
    }
}

/// Everything that printing has to know about a dtype.
pub(crate) fn describe(dtype: &engine::DType) -> ap::DType {
    use TypeNum as T;
    use ap::Number as N;
    let swapped = dtype.is_swapped();
    if let Some((base, shape)) = dtype.subarray_info() {
        return ap::DType::Subarray {
            base: Box::new(describe(base)),
            shape: shape.iter().map(|&n| n as usize).collect(),
        };
    }
    if let Some(fields) = dtype.fields() {
        let title = |title: &Option<Title>| match title {
            Some(Title::Str(title)) => Some(title.to_string()),
            _ => None,
        };
        let fields = fields.iter().map(|field| ap::Field {
            name: field.name.to_string(),
            title: title(&field.title),
            dtype: describe(&field.dtype),
            offset: field.offset,
        });
        let aligned = engine::dtype::ItemFlags::ALIGNED_STRUCT;
        return ap::DType::Struct(ap::StructType {
            fields: fields.collect(),
            itemsize: dtype.itemsize(),
            alignment: dtype.alignment(),
            aligned: dtype.flags().contains(aligned),
            type_name: None,
        });
    }
    if let Some(meta) = dtype.datetime_meta() {
        let unit = ap::TimeUnit::from_abbreviation(meta.unit.name());
        let (unit, count) = (unit.unwrap_or(ap::TimeUnit::Generic), meta.num);
        return match dtype.num() {
            T::Datetime => ap::DType::Datetime {
                unit,
                count,
                swapped,
            },
            _ => ap::DType::Timedelta {
                unit,
                count,
                swapped,
            },
        };
    }
    let number = match dtype.num() {
        T::Bool => N::Bool,
        T::Byte => N::Int8,
        T::UByte => N::UInt8,
        T::Short => N::Int16,
        T::UShort => N::UInt16,
        T::Half => N::Float16,
        T::Float => N::Float32,
        T::Double => N::Float64,
        T::LongDouble => N::LongDouble,
        T::CFloat => N::Complex64,
        T::CDouble => N::Complex128,
        T::CLongDouble => N::CLongDouble,
        // On Windows, there are two types with 32 bits, and `long` is `np.int32`.
        num if num == T::Int || num == T::INT32 => N::Int32,
        num if num == T::UInt || num == T::UINT32 => N::UInt32,
        num if num == T::INT64 => N::Int64,
        num if num == T::UINT64 => N::UInt64,
        num if num.is_unsigned() => N::ULongLong,
        num if num.is_integer() => N::LongLong,
        T::Unicode => {
            return ap::DType::Str {
                len: dtype.itemsize() / 4,
                swapped,
            };
        }
        T::String => return ap::DType::Bytes(dtype.itemsize()),
        T::Void => return ap::DType::Void(dtype.itemsize()),
        _ => {
            return ap::DType::Other {
                name: format!("{dtype:?}"),
                itemsize: dtype.itemsize(),
                alignment: dtype.alignment(),
            };
        }
    };
    ap::DType::Number { number, swapped }
}

/// The bytes of a number in the order of the machine.
fn native<const N: usize>(bytes: &[u8], is_swapped: bool) -> [u8; N] {
    let mut bytes: [u8; N] = bytes.try_into().expect("the size of the dtype");
    if is_swapped {
        bytes.reverse();
    }
    bytes
}

fn number(bytes: &[u8], number: ap::Number, is_swapped: bool) -> ap::Element<'static> {
    use ap::{Element as E, Number as N};
    let f64_at = |bytes: &[u8]| f64::from_ne_bytes(native(bytes, is_swapped));
    let f32_at = |bytes: &[u8]| f32::from_ne_bytes(native(bytes, is_swapped));
    match number {
        N::Bool => E::Bool(bytes[0] != 0),
        N::Int8 => E::Int(i8::from_ne_bytes(native(bytes, false)).into()),
        N::Int16 => E::Int(i16::from_ne_bytes(native(bytes, is_swapped)).into()),
        N::Int32 => E::Int(i32::from_ne_bytes(native(bytes, is_swapped)).into()),
        N::Int64 | N::LongLong => E::Int(i64::from_ne_bytes(native(bytes, is_swapped))),
        N::UInt8 => E::UInt(bytes[0].into()),
        N::UInt16 => E::UInt(u16::from_ne_bytes(native(bytes, is_swapped)).into()),
        N::UInt32 => E::UInt(u32::from_ne_bytes(native(bytes, is_swapped)).into()),
        N::UInt64 | N::ULongLong => E::UInt(u64::from_ne_bytes(native(bytes, is_swapped))),
        N::Float16 => E::Float16(f16::from_bits(u16::from_ne_bytes(native(
            bytes, is_swapped,
        )))),
        N::Float32 => E::Float32(f32_at(bytes)),
        N::Float64 => E::Float64(f64_at(bytes)),
        N::LongDouble => E::LongDouble(engine::math::LongDouble::from_ne_bytes(native(
            bytes, is_swapped,
        ))),
        N::Complex64 => {
            let (re, im) = bytes.split_at(4);
            E::Complex64(Complex::new(f32_at(re), f32_at(im)))
        }
        N::CLongDouble => {
            let (re, im) = bytes.split_at(size_of::<engine::math::LongDouble>());
            let part = |bytes| engine::math::LongDouble::from_ne_bytes(native(bytes, is_swapped));
            E::CLongDouble(Complex::new(part(re), part(im)))
        }
        N::Complex128 => {
            let (re, im) = bytes.split_at(8);
            E::Complex128(Complex::new(f64_at(re), f64_at(im)))
        }
    }
}

/// The text of a date.
fn date(value: i64, unit: ap::TimeUnit, count: i32) -> String {
    use engine::datetime::{iso8601, meta::DatetimeMetaData, unit::DatetimeUnit};
    let unit = DatetimeUnit::from_bytes(unit.abbreviation().as_bytes());
    let unit = unit.unwrap_or(DatetimeUnit::Generic);
    let meta = DatetimeMetaData {
        base: unit,
        num: count,
    };
    iso8601::datetime64_to_string(&meta, value).unwrap_or_else(|_| "NaT".to_owned())
}

impl ap::PrintableArray for Printer<'_> {
    fn shape(&self) -> &[usize] {
        shape_of(&self.array.raw)
    }

    fn dtype(&self) -> &ap::DType {
        &self.dtype
    }

    fn element(&self, index: &[usize], fields: &[usize]) -> ap::Element<'_> {
        let (position, rest) = index.split_at(self.array.ndim());
        let (offset, dtype) = self.dtype.locate(rest, fields);
        let bytes = &self.array.element_bytes(position)[offset..][..dtype.itemsize()];
        match *dtype {
            ap::DType::Number {
                number: kind,
                swapped,
            } => number(bytes, kind, swapped),
            ap::DType::Bytes(_) => ap::Element::Bytes(Cow::Borrowed(bytes)),
            ap::DType::Void(_) => ap::Element::Void(Cow::Borrowed(bytes)),
            ap::DType::Str { swapped, .. } => {
                ap::Element::Str(Cow::Owned(code_points(bytes, swapped).collect()))
            }
            ap::DType::Datetime {
                unit,
                count,
                swapped,
            } => {
                let value = i64::from_ne_bytes(native(bytes, swapped));
                let iso = Cow::Owned(date(value, unit, count));
                ap::Element::Datetime { value, iso }
            }
            ap::DType::Timedelta { swapped, .. } => {
                ap::Element::Timedelta(i64::from_ne_bytes(native(bytes, swapped)))
            }
            // Strings of any length are the only other dtype. They cannot be in fields.
            _ => match self.array.string_at(position) {
                Ok(text) => ap::Element::String(Cow::Owned(text)),
                Err(missing) => ap::Element::Object {
                    repr: Cow::Owned(missing.clone()),
                    str: Cow::Owned(missing),
                    is_list: false,
                },
            },
        }
    }
}

/// An array without dimensions prints like the number, so that `{:8.3}` has to do the same as
/// for a number.
fn as_number(array: &ArrayView<'_>, f: &mut fmt::Formatter<'_>) -> Option<fmt::Result> {
    if array.ndim() > 0 || f.width().is_none() && f.precision().is_none() {
        return None;
    }
    let num = array.raw.dtype.num();
    if num.is_integer() {
        Some(match num.is_unsigned() {
            true => fmt::Display::fmt(&array.item::<u64>().ok()?, f),
            false => fmt::Display::fmt(&array.item::<i64>().ok()?, f),
        })
    } else if num.is_float() {
        Some(fmt::Display::fmt(&array.item::<f64>().ok()?, f))
    } else if num.is_string() || num.is_bool() || num == TypeNum::VString {
        Some(fmt::Display::fmt(&array.item::<String>().ok()?, f))
    } else {
        None
    }
}

/// `str(a)`
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1.0, 2.5], [0.125, -4.0]]);
/// assert_eq!(a.to_string(), "[[ 1.     2.5  ]\n [ 0.125 -4.   ]]");
/// assert_eq!(format!("{a:.1}"), "[[ 1.   2.5]\n [ 0.1 -4. ]]");
/// assert_eq!(format!("{:6.2}", a.get((0, 1))?), "  2.50");
/// # Ok::<(), np::Error>(())
/// ```
impl fmt::Display for ArrayView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        as_number(self, f).unwrap_or_else(|| ap::fmt_str(&Printer::new(self), f))
    }
}

/// `repr(a)`
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([1.0f32, 2.5]);
/// assert_eq!(format!("{a:?}"), "array([1. , 2.5], dtype=float32)");
/// ```
impl fmt::Debug for ArrayView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        ap::fmt_repr(&Printer::new(self), f)
    }
}

macro_rules! like_the_view {
    ($($t:ty)*) => {$(
        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Display::fmt(&self.view(), f)
            }
        }

        impl fmt::Debug for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                fmt::Debug::fmt(&self.view(), f)
            }
        }
    )*};
}
like_the_view!(Array ArrayViewMut<'_> Elements<'_>);
