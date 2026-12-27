//! Formatting of the elements of an array to a common width.
//!
//! Port of the `*Format` classes in `numpy/_core/arrayprint.py`.  Each looks at all
//! elements that are going to be printed when it is created.

use super::array::{Element, PrintableArray};
use super::dtype::{DType, Number};
use super::{FloatMode, PrintOptions, Sign};
use crate::dragon4::{
    CutoffMode, DigitMode, Dragon4Options, TrimMode, write_positional, write_scientific,
};
use crate::error::Error;
use crate::pyrepr::{repr_bytes, repr_str, repr_ucs4};
use crate::scalar::{FloatScalar, LegacyMode, strip_nuls, void_str, write_float_str};
use rnp_math::Complex;
use std::fmt::Write;

/// The number of characters: Python's `len`.
pub(super) fn char_count(text: &str) -> usize {
    if text.is_ascii() {
        text.len()
    } else {
        text.chars().count()
    }
}

/// `FloatingFormat`: formats floating point numbers with aligned decimal points.
#[derive(Clone, Debug)]
pub struct FloatingFormat {
    exp_format: bool,
    dragon4: Dragon4Options,
    pad_left: usize,
    pad_right: usize,
    nanstr: String,
    infstr: String,
}

impl FloatingFormat {
    /// Finds the format for the given numbers, which should be all that will be
    /// printed.  `is_scalar` tells whether they are from an array without dimensions.
    pub fn new<T: FloatScalar>(
        data: &[T],
        is_scalar: bool,
        options: &PrintOptions,
    ) -> Result<FloatingFormat, Error> {
        FloatingFormat::with_mode(data, is_scalar, options, options.sign, options.floatmode)
    }

    fn with_mode<T: FloatScalar>(
        data: &[T],
        is_scalar: bool,
        options: &PrintOptions,
        mut sign: Sign,
        floatmode: FloatMode,
    ) -> Result<FloatingFormat, Error> {
        let legacy_113 = options.legacy <= LegacyMode::V1_13;
        if legacy_113 && !is_scalar && sign == Sign::Minus {
            // When not 0d, legacy does not support '-'.
            sign = Sign::Space;
        }
        let finite = || data.iter().copied().filter(|x| x.widen().is_finite());

        let precision = match (floatmode, i32::try_from(options.precision)) {
            (FloatMode::Unique, _) => -1,
            (_, Ok(precision)) => precision,
            // Python only notices this when it formats a number.
            (_, Err(_)) if finite().next().is_none() => i32::MAX,
            (_, Err(_)) => {
                let c_type = if i64::try_from(options.precision).is_ok() {
                    "int"
                } else {
                    "long"
                };
                return Err(Error::overflow(format!(
                    "Python int too large to convert to C {c_type}"
                )));
            }
        };

        // Choose exponential mode based on the non-zero finite values.
        let (mut min, mut max) = (f64::INFINITY, 0.0f64);
        for x in finite().map(|x| x.widen().abs()).filter(|&x| x != 0.0) {
            (min, max) = (min.min(x), max.max(x));
        }
        let limits = T::ARRAY_LIMITS;
        let cutoff = if options.legacy <= LegacyMode::V2_2 {
            1e8
        } else {
            limits.max
        };
        let exp_format = max != 0.0
            && (max >= cutoff
                || !options.suppress && (min < limits.min || max / min > limits.ratio));

        // Do a first pass of printing all the numbers, to determine sizes.
        let exact = floatmode == FloatMode::Fixed || exp_format && legacy_113;
        let mut dragon4 = Dragon4Options {
            digit_mode: if exact {
                DigitMode::Exact
            } else {
                DigitMode::Unique
            },
            cutoff_mode: CutoffMode::FractionLength,
            precision,
            trim: if exact {
                TrimMode::None
            } else {
                TrimMode::Zeros
            },
            sign: sign == Sign::Plus,
            ..Dragon4Options::default()
        };
        // The longest integer part with and without sign, fraction and exponent.
        let (mut whole, mut whole_digits, mut fraction, mut exponent) = (0, 0, 0, 0);
        let mut any_finite = false;
        let mut buffer = Vec::new();
        for x in finite() {
            any_finite = true;
            buffer.clear();
            if exp_format {
                write_scientific(&mut buffer, x, &dragon4)?;
            } else {
                write_positional(&mut buffer, x, &dragon4)?;
            }
            let end = if exp_format {
                buffer
                    .iter()
                    .rposition(|&ch| ch == b'e')
                    .expect("scientific notation")
            } else {
                buffer.len()
            };
            let point = buffer.iter().position(|&ch| ch == b'.').unwrap_or(end);
            let has_sign = matches!(buffer.first(), Some(b'-' | b'+'));
            whole = whole.max(point);
            whole_digits = whole_digits.max(point - has_sign as usize);
            fraction = fraction.max(end.saturating_sub(point + 1));
            // Neither 'e' nor the sign count.
            exponent = exponent.max((buffer.len() - end).saturating_sub(2));
        }

        let (mut pad_left, mut pad_right) = (0, 0);
        if any_finite && exp_format {
            // The C code limits the length of the output, so everything fits an int.
            dragon4.trim = TrimMode::None;
            dragon4.precision = fraction as i32;
            dragon4.min_digits = fraction as i32;
            dragon4.exp_digits = exponent as i32;
            // For back-compat with np 1.13, use 2 spaces & sign and full prec.
            pad_left = if legacy_113 { 3 } else { whole };
            // Only needed for the length of nan.
            pad_right = exponent + 2 + fraction;
        } else if any_finite {
            pad_left = if legacy_113 { 1 + whole_digits } else { whole };
            pad_right = fraction;
            dragon4.pad_right = fraction as i32;
            if matches!(floatmode, FloatMode::Fixed | FloatMode::MaxPrecEqual) {
                dragon4.trim = TrimMode::None;
                dragon4.precision = fraction as i32;
                dragon4.min_digits = fraction as i32;
            } else {
                dragon4.trim = TrimMode::Zeros;
                dragon4.min_digits = 0;
            }
        }

        if !legacy_113 && sign == Sign::Space && !finite().any(|x| x.widen().is_sign_negative()) {
            // Account for the space in place of the sign.
            pad_left += 1;
        }

        // If there are non-finite values, may need to increase pad_left.
        if data.iter().any(|x| !x.widen().is_finite()) {
            let has_sign =
                sign != Sign::Minus || data.iter().any(|x| x.widen() == f64::NEG_INFINITY);
            let len =
                char_count(&options.nanstr).max(char_count(&options.infstr) + has_sign as usize);
            pad_left = pad_left.max(len.saturating_sub(pad_right + 1)); // +1 for decimal pt
        }
        // Only a text for infinity or NaN could be that long.
        dragon4.pad_left = i32::try_from(pad_left).unwrap_or(i32::MAX);

        Ok(FloatingFormat {
            exp_format,
            dragon4,
            pad_left,
            pad_right,
            nanstr: options.nanstr.clone(),
            infstr: options.infstr.clone(),
        })
    }

    /// Appends a number to a buffer.
    pub fn write<T: FloatScalar>(&self, out: &mut String, x: T) -> Result<(), Error> {
        let value = x.widen();
        if value.is_finite() {
            let mut buffer = Vec::with_capacity(32);
            if self.exp_format {
                write_scientific(&mut buffer, x, &self.dragon4)?;
            } else {
                write_positional(&mut buffer, x, &self.dragon4)?;
            }
            out.push_str(std::str::from_utf8(&buffer).expect("numbers are ASCII"));
            return Ok(());
        }
        let sign = if value == f64::NEG_INFINITY {
            "-"
        } else if self.dragon4.sign {
            "+"
        } else {
            ""
        };
        let text = if value.is_nan() {
            &self.nanstr
        } else {
            &self.infstr
        };
        let width = self.pad_left + self.pad_right + 1;
        let len = sign.len() + char_count(text);
        out.extend(std::iter::repeat_n(' ', width.saturating_sub(len)));
        out.push_str(sign);
        out.push_str(text);
        Ok(())
    }
}

/// `ComplexFloatingFormat`: formats complex numbers.
#[derive(Clone, Debug)]
pub struct ComplexFloatingFormat {
    real: FloatingFormat,
    imaginary: FloatingFormat,
}

impl ComplexFloatingFormat {
    /// Finds the format for the given real and imaginary parts.  See
    /// [`FloatingFormat::new`].
    pub fn new<T: FloatScalar>(
        real: &[T],
        imaginary: &[T],
        is_scalar: bool,
        options: &PrintOptions,
    ) -> Result<ComplexFloatingFormat, Error> {
        let (real_mode, imaginary_mode) = if options.legacy <= LegacyMode::V1_13 {
            (FloatMode::MaxPrecEqual, FloatMode::MaxPrec)
        } else {
            (options.floatmode, options.floatmode)
        };
        Ok(ComplexFloatingFormat {
            real: FloatingFormat::with_mode(real, is_scalar, options, options.sign, real_mode)?,
            imaginary: FloatingFormat::with_mode(
                imaginary,
                is_scalar,
                options,
                Sign::Plus,
                imaginary_mode,
            )?,
        })
    }

    /// Appends a number to a buffer.
    pub fn write<T: FloatScalar>(&self, out: &mut String, z: Complex<T>) -> Result<(), Error> {
        self.real.write(out, z.re)?;
        let start = out.len();
        self.imaginary.write(out, z.im)?;
        // Add the 'j' before the terminal whitespace.
        let end = start + super::layout::trim_end(&out[start..]).len();
        out.insert(end, 'j');
        Ok(())
    }
}

/// `IntegerFormat`: formats integers to the same width.
#[derive(Clone, Copy, Debug)]
pub struct IntegerFormat {
    sign: Sign,
    width: usize,
}

/// The number of characters of an integer.
fn int_len(x: i128) -> usize {
    (x < 0) as usize
        + x.unsigned_abs()
            .checked_ilog10()
            .map_or(1, |log| log as usize + 1)
}

impl IntegerFormat {
    /// Finds the format for the given numbers.
    pub fn new(data: impl IntoIterator<Item = i128>, mut sign: Sign) -> IntegerFormat {
        let extremes = data.into_iter().fold(None, |extremes, x| {
            let (min, max) = extremes.unwrap_or((x, x));
            Some((x.min(min), x.max(max)))
        });
        let Some((min, max)) = extremes else {
            return IntegerFormat { sign, width: 0 };
        };
        if sign == Sign::Space && min < 0 {
            sign = Sign::Minus;
        }
        let extra = max >= 0 && sign != Sign::Minus;
        IntegerFormat {
            sign,
            width: int_len(min).max(int_len(max) + extra as usize),
        }
    }

    /// Appends an integer to a buffer.
    pub fn write(&self, out: &mut String, x: i128) {
        let sign = match self.sign {
            _ if x < 0 => "-",
            Sign::Minus => "",
            Sign::Plus => "+",
            Sign::Space => " ",
        };
        let len = sign.len() + int_len(x.saturating_abs());
        out.extend(std::iter::repeat_n(' ', self.width.saturating_sub(len)));
        out.push_str(sign);
        write!(out, "{}", x.unsigned_abs()).expect("writing to a string cannot fail");
    }
}

/// `BoolFormat`: formats booleans to the same width, except in 0-d arrays.
#[derive(Clone, Copy, Debug)]
pub struct BoolFormat {
    is_scalar: bool,
}

impl BoolFormat {
    /// `is_scalar` tells whether the array has no dimensions.
    pub fn new(is_scalar: bool) -> BoolFormat {
        BoolFormat { is_scalar }
    }

    /// Appends a boolean to a buffer.
    pub fn write(&self, out: &mut String, x: bool) {
        out.push_str(match x {
            false => "False",
            true if self.is_scalar => "True",
            true => " True",
        });
    }
}

/// The value that stands for NaT, "not a time".
const NAT: i64 = i64::MIN;

/// The common part of `DatetimeFormat` and `TimedeltaFormat`.
#[derive(Clone, Copy, Debug)]
struct TimelikeFormat {
    width: usize,
}

impl TimelikeFormat {
    /// `len` returns the length of the text for an element that is not NaT.
    fn new<T>(data: &[T], value: impl Fn(&T) -> i64, len: impl Fn(&T) -> usize) -> TimelikeFormat {
        let valid = || data.iter().filter(|x| value(x) != NAT);
        // The text gets longer the further a value is away from zero.
        let longest = |x: Option<&T>| x.map_or(0, &len);
        let width = longest(valid().max_by_key(|x| value(x)))
            .max(longest(valid().min_by_key(|x| value(x))));
        let any_nat = data.iter().any(|x| value(x) == NAT);
        TimelikeFormat {
            width: if any_nat { width.max(5) } else { width },
        }
    }

    fn write_datetime(&self, out: &mut String, value: i64, iso: &str) {
        if value == NAT {
            return self.write_nat(out);
        }
        out.extend(std::iter::repeat_n(
            ' ',
            self.width.saturating_sub(char_count(iso) + 2),
        ));
        out.push('\'');
        out.push_str(iso);
        out.push('\'');
    }

    fn write_timedelta(&self, out: &mut String, value: i64) {
        if value == NAT {
            return self.write_nat(out);
        }
        IntegerFormat {
            sign: Sign::Minus,
            width: self.width,
        }
        .write(out, value.into());
    }

    fn write_nat(&self, out: &mut String) {
        out.extend(std::iter::repeat_n(' ', self.width.saturating_sub(5)));
        out.push_str("'NaT'");
    }
}

/// `len > 2 * edge_items`: whether summarizing leaves something out.
pub(super) fn has_middle(len: usize, edge_items: usize) -> bool {
    len.checked_sub(edge_items)
        .is_some_and(|rest| rest > edge_items)
}

/// The indices along one axis whose elements are printed.
pub(super) enum Axis {
    All(usize),
    /// The given number of items at the start and the end.
    Edges {
        len: usize,
        edge_items: usize,
    },
}

impl Axis {
    fn count(&self) -> usize {
        match *self {
            Axis::All(len) => len,
            Axis::Edges { edge_items, .. } => 2 * edge_items,
        }
    }

    fn get(&self, i: usize) -> usize {
        match *self {
            Axis::Edges { len, edge_items } if i >= edge_items => len - 2 * edge_items + i,
            _ => i,
        }
    }

    /// `_leading_trailing` for all axes.
    pub(super) fn select(shape: &[usize], edge_items: Option<usize>) -> Vec<Axis> {
        let axis = |&len: &usize| match edge_items {
            // In Python `a[-0:]` is not empty but everything.
            Some(edge_items) if edge_items > 0 && has_middle(len, edge_items) => {
                Axis::Edges { len, edge_items }
            }
            _ => Axis::All(len),
        };
        shape.iter().map(axis).collect()
    }
}

/// The elements that are considered to find the format, of an array or a field.
struct Selection<'a, A: ?Sized> {
    array: &'a A,
    axes: Vec<Axis>,
    fields: Vec<usize>,
}

impl<'a, A: PrintableArray + ?Sized> Selection<'a, A> {
    fn is_scalar(&self) -> bool {
        self.axes.is_empty()
    }

    /// Collects the selected elements in C order.
    fn collect<T>(&self, convert: impl Fn(Element<'a>) -> Option<T>) -> Vec<T> {
        let counts: Vec<usize> = self.axes.iter().map(Axis::count).collect();
        let size: usize = counts.iter().product();
        let mut out = Vec::with_capacity(size);
        let mut position = vec![0; counts.len()];
        let mut index: Vec<usize> = self.axes.iter().map(|axis| axis.get(0)).collect();
        for _ in 0..size {
            out.push(expect(convert(self.array.element(&index, &self.fields))));
            // Go to the next index.
            for i in (0..counts.len()).rev() {
                position[i] = if position[i] + 1 == counts[i] {
                    0
                } else {
                    position[i] + 1
                };
                index[i] = self.axes[i].get(position[i]);
                if position[i] != 0 {
                    break;
                }
            }
        }
        out
    }
}

/// Unwraps an element of the expected type.
fn expect<T>(value: Option<T>) -> T {
    value.expect("the elements of a printable array have to match its dtype")
}

/// The formatting function for a dtype: what `_get_format_function` returns.
enum Kind {
    Bool(BoolFormat),
    Integer(IntegerFormat),
    Float(FloatingFormat),
    /// `str`, used by structured scalars.
    FloatStr(LegacyMode),
    Complex(ComplexFloatingFormat),
    Datetime(TimelikeFormat),
    Timedelta(TimelikeFormat),
    /// Everything that is not aligned.
    Text {
        /// Whether to print Python lists as `list([...])`, because arrays that contain
        /// lists should be printed unambiguously.
        mark_lists: bool,
    },
    /// `StructuredVoidFormat`.
    Struct(Vec<Kind>),
    /// `SubArrayFormat`.
    Subarray {
        shape: Vec<usize>,
        base: Box<Kind>,
    },
    /// There is no format, which does not matter if a [`super::Formatter`] is used.
    Invalid(Error),
}

/// Formats the elements of an array.
pub(super) struct ElementFormat<'a, A: ?Sized> {
    array: &'a A,
    kind: Kind,
    options: &'a PrintOptions,
}

impl<'a, A: PrintableArray + ?Sized> ElementFormat<'a, A> {
    /// Finds the format, considering the elements given by the axes.  If `float_str`
    /// is set, floating point numbers print like scalars.
    pub(super) fn new(
        array: &'a A,
        axes: Vec<Axis>,
        float_str: bool,
        options: &'a PrintOptions,
    ) -> Result<ElementFormat<'a, A>, Error> {
        let mut selection = Selection {
            array,
            axes,
            fields: Vec::new(),
        };
        let kind = Kind::new(&mut selection, array.dtype(), float_str, options)?;
        Ok(ElementFormat {
            array,
            kind,
            options,
        })
    }

    /// Appends an element to a buffer.
    pub(super) fn write(&self, out: &mut String, index: &[usize]) -> Result<(), Error> {
        self.write_kind(out, &self.kind, &mut index.to_vec(), &mut Vec::new())
    }

    fn write_kind(
        &self,
        out: &mut String,
        kind: &Kind,
        index: &mut Vec<usize>,
        fields: &mut Vec<usize>,
    ) -> Result<(), Error> {
        match kind {
            Kind::Struct(kinds) => {
                out.push('(');
                for (i, kind) in kinds.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    fields.push(i);
                    self.write_kind(out, kind, index, fields)?;
                    fields.pop();
                }
                out.push_str(if kinds.len() == 1 { ",)" } else { ")" });
                Ok(())
            }
            Kind::Subarray { shape, base } => {
                let summarize = shape.iter().product::<usize>() > self.options.threshold;
                self.write_subarray(out, base, shape, summarize, index, fields)
            }
            _ => self.write_element(out, kind, self.array.element(index, fields)),
        }
    }

    /// `SubArrayFormat.format_array`.
    fn write_subarray(
        &self,
        out: &mut String,
        kind: &Kind,
        shape: &[usize],
        summarize: bool,
        index: &mut Vec<usize>,
        fields: &mut Vec<usize>,
    ) -> Result<(), Error> {
        let Some((&len, shape)) = shape.split_first() else {
            return self.write_kind(out, kind, index, fields);
        };
        let mut write_items = |out: &mut String, range: std::ops::Range<usize>| {
            for (count, i) in range.enumerate() {
                if count > 0 {
                    out.push_str(", ");
                }
                index.push(i);
                self.write_subarray(out, kind, shape, summarize, index, fields)?;
                index.pop();
            }
            Ok(())
        };
        let edge_items = self.options.edgeitems;
        out.push('[');
        if summarize && has_middle(len, edge_items) {
            write_items(out, 0..edge_items)?;
            out.push_str(if edge_items > 0 { ", ..., " } else { "..., " });
            // Without edge items, this is everything: `a[-0:]`.
            write_items(out, if edge_items > 0 { len - edge_items } else { 0 }..len)?;
        } else {
            write_items(out, 0..len)?;
        }
        out.push(']');
        Ok(())
    }

    fn write_element(
        &self,
        out: &mut String,
        kind: &Kind,
        element: Element<'_>,
    ) -> Result<(), Error> {
        if let Some(text) = self
            .options
            .formatter
            .as_ref()
            .and_then(|format| format.call(&element))
        {
            out.push_str(&text);
            return Ok(());
        }
        match (kind, element) {
            (Kind::Bool(format), Element::Bool(x)) => format.write(out, x),
            (Kind::Integer(format), Element::Int(x)) => format.write(out, x.into()),
            (Kind::Integer(format), Element::UInt(x)) => format.write(out, x.into()),
            (Kind::Float(format), Element::Float16(x)) => format.write(out, x)?,
            (Kind::Float(format), Element::Float32(x)) => format.write(out, x)?,
            (Kind::Float(format), Element::Float64(x)) => format.write(out, x)?,
            (Kind::Float(format), Element::LongDouble(x)) => format.write(out, x)?,
            (Kind::Complex(format), Element::Complex64(x)) => format.write(out, x)?,
            (Kind::Complex(format), Element::Complex128(x)) => format.write(out, x)?,
            (Kind::Complex(format), Element::CLongDouble(x)) => format.write(out, x)?,
            (Kind::Datetime(format), Element::Datetime { value, iso }) => {
                format.write_datetime(out, value, &iso);
            }
            (Kind::Timedelta(format), Element::Timedelta(value)) => {
                format.write_timedelta(out, value);
            }
            (Kind::FloatStr(legacy), element) => {
                let mut buffer = Vec::new();
                match element {
                    Element::Float16(x) => write_float_str(&mut buffer, x, *legacy),
                    Element::Float32(x) => write_float_str(&mut buffer, x, *legacy),
                    Element::Float64(x) => write_float_str(&mut buffer, x, *legacy),
                    Element::LongDouble(x) => write_float_str(&mut buffer, x, *legacy),
                    _ => expect(None),
                }
                out.push_str(std::str::from_utf8(&buffer).expect("numbers are ASCII"));
            }
            (Kind::Text { mark_lists }, element) => {
                out.push_str(&expect(text(element, *mark_lists)));
            }
            (Kind::Invalid(error), _) => return Err(error.clone()),
            _ => expect(None),
        }
        Ok(())
    }
}

/// The text for elements that are not aligned.
fn text(element: Element<'_>, mark_lists: bool) -> Option<String> {
    Some(match element {
        // Unlike the scalars, they do not show their type.
        Element::Bytes(bytes) => repr_bytes(strip_nuls(&bytes)),
        Element::Str(text) => repr_ucs4(strip_nuls(&text)),
        Element::Void(bytes) => void_str(&bytes),
        Element::String(text) => repr_str(&text),
        Element::Object {
            repr,
            is_list: true,
            ..
        } if mark_lists => format!("list({repr})"),
        Element::Object { repr, .. } => repr.into_owned(),
        _ => return None,
    })
}

impl Kind {
    /// `_get_format_function`.
    fn new<A: PrintableArray + ?Sized>(
        selection: &mut Selection<'_, A>,
        dtype: &DType,
        float_str: bool,
        options: &PrintOptions,
    ) -> Result<Kind, Error> {
        let is_scalar = selection.is_scalar();
        macro_rules! collect {
            ($pattern:pat => $value:expr) => {
                selection.collect(|element| match element {
                    $pattern => Some($value),
                    _ => None,
                })
            };
        }
        // Python does not look for a format if there is a function for the type.
        let check = |format: Result<Kind, Error>| match format {
            Err(error) if options.formatter.is_some() => Ok(Kind::Invalid(error)),
            format => format,
        };
        macro_rules! float {
            ($variant:ident) => {{
                let data = collect!(Element::$variant(x) => x);
                check(FloatingFormat::new(&data, is_scalar, options).map(Kind::Float))?
            }};
        }
        macro_rules! complex {
            ($variant:ident) => {{
                let real = collect!(Element::$variant(x) => x.re);
                let imaginary = collect!(Element::$variant(x) => x.im);
                let format = ComplexFloatingFormat::new(&real, &imaginary, is_scalar, options);
                check(format.map(Kind::Complex))?
            }};
        }
        Ok(match dtype {
            DType::Number { number, .. } => match number {
                Number::Bool => Kind::Bool(BoolFormat::new(is_scalar)),
                Number::Float16 | Number::Float32 | Number::Float64 | Number::LongDouble
                    if float_str =>
                {
                    Kind::FloatStr(options.legacy)
                }
                Number::Float16 => float!(Float16),
                Number::Float32 => float!(Float32),
                Number::Float64 => float!(Float64),
                Number::LongDouble => float!(LongDouble),
                Number::Complex64 => complex!(Complex64),
                Number::Complex128 => complex!(Complex128),
                Number::CLongDouble => complex!(CLongDouble),
                _ => {
                    let data = selection.collect(|element| match element {
                        Element::Int(x) => Some(i128::from(x)),
                        Element::UInt(x) => Some(i128::from(x)),
                        _ => None,
                    });
                    Kind::Integer(IntegerFormat::new(data, options.sign))
                }
            },
            DType::Datetime { .. } => {
                let data = collect!(Element::Datetime { value, iso } => (value, char_count(&iso)));
                Kind::Datetime(if options.legacy <= LegacyMode::V1_13 {
                    TimelikeFormat { width: 0 }
                } else {
                    TimelikeFormat::new(&data, |x| x.0, |x| x.1 + 2)
                })
            }
            DType::Timedelta { .. } => {
                let data = collect!(Element::Timedelta(value) => value);
                Kind::Timedelta(TimelikeFormat::new(&data, |&x| x, |&x| int_len(x.into())))
            }
            DType::Struct(info) => {
                let mut kinds = Vec::with_capacity(info.fields.len());
                for (i, field) in info.fields.iter().enumerate() {
                    selection.fields.push(i);
                    kinds.push(Kind::new(selection, &field.dtype, float_str, options)?);
                    selection.fields.pop();
                }
                Kind::Struct(kinds)
            }
            DType::Subarray { base, shape } => {
                // The dimensions of nested subarrays are merged by NumPy.
                let mut base = base;
                let mut shape = shape.clone();
                while let DType::Subarray {
                    base: inner,
                    shape: inner_shape,
                } = &**base
                {
                    shape.extend_from_slice(inner_shape);
                    base = inner;
                }
                let ndim = selection.axes.len();
                selection
                    .axes
                    .extend(shape.iter().map(|&len| Axis::All(len)));
                let mut kind = Kind::new(selection, base, float_str, options)?;
                selection.axes.truncate(ndim);
                if let Kind::Text { mark_lists } = &mut kind {
                    // NumPy takes these lists for further dimensions.
                    *mark_lists = false;
                }
                Kind::Subarray {
                    shape,
                    base: Box::new(kind),
                }
            }
            DType::Bytes(_)
            | DType::Str { .. }
            | DType::Void(_)
            | DType::Object
            | DType::Other { .. } => Kind::Text { mark_lists: true },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAN: f64 = f64::NAN;
    const INF: f64 = f64::INFINITY;

    fn floats(format: &FloatingFormat, data: &[f64]) -> Vec<String> {
        let write = |&x: &f64| {
            let mut out = String::new();
            format.write(&mut out, x).unwrap();
            out
        };
        data.iter().map(write).collect()
    }

    #[test]
    fn floating_format() {
        let data = [1.5, -20.25, NAN, INF];
        let format = FloatingFormat::new(&data, false, &PrintOptions::default()).unwrap();
        assert_eq!(
            floats(&format, &data),
            ["  1.5 ", "-20.25", "   nan", "   inf"]
        );
        // Other numbers than the ones that were announced.
        assert_eq!(
            floats(&format, &[1234.5678, -INF, 0.125]),
            ["1234.5678", "  -inf", "  0.125"]
        );
    }

    #[test]
    fn floating_format_with_exponents() {
        let data = [1e10, 1.5, NAN, -INF];
        let mut options = PrintOptions {
            precision: 3,
            ..PrintOptions::default()
        };
        let format = FloatingFormat::new(&data, false, &options).unwrap();
        assert_eq!(
            floats(&format, &data),
            ["1.0e+10", "1.5e+00", "    nan", "   -inf"]
        );
        options.sign = Sign::Plus;
        options.floatmode = FloatMode::MaxPrecEqual;
        let format = FloatingFormat::new(&data, false, &options).unwrap();
        assert_eq!(
            floats(&format, &data),
            ["+1.0e+10", "+1.5e+00", "    +nan", "    -inf"]
        );
    }

    #[test]
    fn complex_format() {
        let (re, im) = ([1.0, -1.25, NAN], [2.0, -1.0, INF]);
        let format = ComplexFloatingFormat::new(&re, &im, false, &PrintOptions::default()).unwrap();
        let mut out = String::new();
        for (re, im) in re.into_iter().zip(im) {
            format.write(&mut out, Complex::new(re, im)).unwrap();
            out.push('|');
        }
        assert_eq!(out, " 1.   +2.j|-1.25 -1.j|  nan+infj|");
    }

    #[test]
    fn integer_format() {
        let write = |data: &[i128], sign| {
            let format = IntegerFormat::new(data.iter().copied(), sign);
            let mut out = String::new();
            for &x in data {
                format.write(&mut out, x);
                out.push('|');
            }
            out
        };
        assert_eq!(write(&[1, -20, 300], Sign::Minus), "  1|-20|300|");
        assert_eq!(write(&[1, 20, 300], Sign::Minus), "  1| 20|300|");
        assert_eq!(write(&[1, -20, 300], Sign::Plus), "  +1| -20|+300|");
        assert_eq!(write(&[1, 20, 300], Sign::Plus), "  +1| +20|+300|");
        assert_eq!(write(&[1, -20, 300], Sign::Space), "  1|-20|300|");
        assert_eq!(write(&[1, 20, 300], Sign::Space), "   1|  20| 300|");
        // The range of the type.
        assert_eq!(
            write(&[i128::MIN, i128::MAX], Sign::Minus),
            "-170141183460469231731687303715884105728| 170141183460469231731687303715884105727|"
        );
        let mut out = String::new();
        IntegerFormat::new([], Sign::Minus).write(&mut out, 5);
        IntegerFormat::new([1, 2], Sign::Minus).write(&mut out, -1000);
        assert_eq!(out, "5-1000");
    }

    #[test]
    fn integer_lengths() {
        for x in [
            0,
            1,
            9,
            10,
            99,
            100,
            999_999,
            1_000_000,
            i64::MAX as i128,
            i128::MAX,
            i128::MIN,
        ] {
            assert_eq!(int_len(x), x.to_string().len(), "{x}");
            assert_eq!(
                int_len(-(x.max(-i128::MAX))),
                (-(x.max(-i128::MAX))).to_string().len()
            );
        }
    }

    #[test]
    fn bool_format() {
        let write = |is_scalar| {
            let mut out = String::new();
            BoolFormat::new(is_scalar).write(&mut out, true);
            BoolFormat::new(is_scalar).write(&mut out, false);
            out
        };
        assert_eq!(write(false), " TrueFalse");
        assert_eq!(write(true), "TrueFalse");
    }

    #[test]
    fn middles() {
        assert!(!has_middle(6, 3));
        assert!(has_middle(7, 3));
        assert!(!has_middle(0, 0));
        assert!(has_middle(1, 0));
        assert!(!has_middle(usize::MAX, usize::MAX / 2 + 1));
        assert!(has_middle(usize::MAX, usize::MAX / 2));
        assert!(!has_middle(5, usize::MAX));
    }

    #[test]
    fn selected_indices() {
        let indices = |len, edge_items| {
            let axes = Axis::select(&[len], edge_items);
            (0..axes[0].count())
                .map(|i| axes[0].get(i))
                .collect::<Vec<_>>()
        };
        assert_eq!(indices(5, None), [0, 1, 2, 3, 4]);
        assert_eq!(indices(5, Some(1)), [0, 4]);
        assert_eq!(indices(5, Some(2)), [0, 1, 3, 4]);
        assert_eq!(indices(4, Some(2)), [0, 1, 2, 3]);
        assert_eq!(indices(3, Some(0)), [0, 1, 2]);
        assert_eq!(indices(3, Some(usize::MAX)), [0, 1, 2]);
        assert_eq!(indices(0, Some(1)), [0; 0]);
    }
}
