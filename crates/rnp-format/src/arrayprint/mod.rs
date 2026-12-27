//! Array printing: what `str` and `repr` show for a NumPy array.
//!
//! Port of `numpy/_core/arrayprint.py`, `numpy/_core/printoptions.py` and
//! `numpy/_core/_dtype.py`.  The module does not depend on an array type.  Whoever has
//! one implements [`PrintableArray`] for it and gets
//!
//! * [`array_str`], [`array_repr`] and [`array2string`], which are configured by
//!   [`PrintOptions`],
//! * [`fmt_str`] and [`fmt_repr`] to implement [`std::fmt::Display`] and
//!   [`std::fmt::Debug`] with,
//! * [`struct_scalar_str`] and [`struct_scalar_repr`] for structured scalars.
//!
//! [`SliceArray`] prints slices.
//!
//! ```
//! use rnp_format::arrayprint::{PrintOptions, SliceArray, array_repr};
//! let array = SliceArray::new(&[0.1, 2.0, -3.25, 1e-3], &[2, 2]).unwrap();
//! let options = PrintOptions { precision: 2, ..Default::default() };
//! assert_eq!(
//!     array_repr(&array, &options).unwrap(),
//!     "array([[ 1.00e-01,  2.00e+00],\n       [-3.25e+00,  1.00e-03]])"
//! );
//! ```

mod array;
mod dtype;
mod elements;
mod layout;

pub use array::{Element, PrintableArray, PrintableElement, SliceArray, fmt_repr, fmt_str};
pub use dtype::{DType, Field, Number, StructType, TimeUnit};
pub use elements::{BoolFormat, ComplexFloatingFormat, FloatingFormat, IntegerFormat};

use crate::error::Error;
use crate::pyrepr::{repr_bytes, repr_str, repr_ucs4};
use crate::scalar::{
    LegacyMode, bool_str, bytes_repr, complex_str, float_str, longdouble_repr, python_complex_repr,
    python_float_repr, strip_nuls, void_str,
};
use elements::{Axis, ElementFormat, char_count};
use layout::Layout;
use std::cell::RefCell;
use std::fmt;
use std::rc::Rc;
use std::str::FromStr;
use std::sync::Arc;

/// The `floatmode` print option: how `precision` is interpreted.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum FloatMode {
    /// Always print exactly `precision` fractional digits.
    Fixed,
    /// Print the minimum number of digits that identify each value, ignoring
    /// `precision`.
    Unique,
    /// Print at most `precision` fractional digits, but fewer if they identify the
    /// value.
    #[default]
    MaxPrec,
    /// Like `MaxPrec`, but with the same number of digits for all elements.
    MaxPrecEqual,
}

impl FromStr for FloatMode {
    type Err = Error;

    /// Parses the names that NumPy uses: `fixed`, `unique`, `maxprec` and
    /// `maxprec_equal`.
    fn from_str(name: &str) -> Result<FloatMode, Error> {
        Ok(match name {
            "fixed" => FloatMode::Fixed,
            "unique" => FloatMode::Unique,
            "maxprec" => FloatMode::MaxPrec,
            "maxprec_equal" => FloatMode::MaxPrecEqual,
            _ => {
                return Err(Error::value(
                    "floatmode option must be one of \"fixed\", \"unique\", \"maxprec\", \
                     \"maxprec_equal\"",
                ));
            }
        })
    }
}

/// The `sign` print option: what to print in front of positive numbers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum Sign {
    /// `-`: nothing.
    #[default]
    Minus,
    /// `+`: a plus sign.
    Plus,
    /// A space.
    Space,
}

impl FromStr for Sign {
    type Err = Error;

    /// Parses the strings that NumPy uses: `-`, `+` and a space.
    fn from_str(sign: &str) -> Result<Sign, Error> {
        Ok(match sign {
            "-" => Sign::Minus,
            "+" => Sign::Plus,
            " " => Sign::Space,
            _ => return Err(Error::value("sign option must be one of ' ', '+', or '-'")),
        })
    }
}

/// The `formatter` print option: a function that replaces the default formatting.
#[derive(Clone)]
pub struct Formatter(Arc<dyn Fn(&Element<'_>) -> Option<String> + Send + Sync>);

impl Formatter {
    /// The function gets an element and returns the text for it, or `None` to print it
    /// like usual.  This takes the place of the keys in NumPy's dictionary.
    ///
    /// ```
    /// use rnp_format::arrayprint::{Element, Formatter, PrintOptions, SliceArray, array_str};
    /// let hex = Formatter::new(|element| match element {
    ///     Element::Int(x) => Some(format!("{x:#x}")),
    ///     _ => None,
    /// });
    /// let options = PrintOptions { formatter: Some(hex), ..Default::default() };
    /// assert_eq!(array_str(&SliceArray::from(&[10, 20]), &options).unwrap(), "[0xa 0x14]");
    /// ```
    pub fn new(format: impl Fn(&Element<'_>) -> Option<String> + Send + Sync + 'static) -> Self {
        Formatter(Arc::new(format))
    }

    /// What the function returns for an element.
    pub fn call(&self, element: &Element<'_>) -> Option<String> {
        (self.0)(element)
    }
}

impl fmt::Debug for Formatter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Formatter(..)")
    }
}

/// The options of `np.set_printoptions`, except for `override_repr`.
#[derive(Clone, Debug)]
pub struct PrintOptions {
    /// Number of fractional digits of floating point numbers, see [`FloatMode`].
    pub precision: usize,
    /// Arrays with more elements are summarized.
    pub threshold: usize,
    /// The number of items that a summary shows at the start and end of each dimension.
    pub edgeitems: usize,
    /// The number of characters after which lines are wrapped.
    pub linewidth: usize,
    /// Never use scientific notation because of small numbers.
    pub suppress: bool,
    /// The text for NaN.
    pub nanstr: String,
    /// The text for infinity.
    pub infstr: String,
    pub formatter: Option<Formatter>,
    pub sign: Sign,
    pub floatmode: FloatMode,
    /// The version of NumPy whose output is wanted.
    pub legacy: LegacyMode,
}

impl Default for PrintOptions {
    fn default() -> PrintOptions {
        PrintOptions {
            precision: 8,
            threshold: 1000,
            edgeitems: 3,
            linewidth: 75,
            suppress: false,
            nanstr: "nan".to_owned(),
            infstr: "inf".to_owned(),
            formatter: None,
            sign: Sign::Minus,
            floatmode: FloatMode::MaxPrec,
            legacy: LegacyMode::Off,
        }
    }
}

thread_local! {
    static CURRENT_OPTIONS: RefCell<Rc<PrintOptions>> = RefCell::default();
}

/// The options that [`fmt_str`] and [`fmt_repr`] use: `np.get_printoptions`.
///
/// Every thread has options of its own, which start with the defaults.
pub fn print_options() -> Rc<PrintOptions> {
    CURRENT_OPTIONS.with_borrow(Rc::clone)
}

/// Changes the current options of the thread and returns the previous ones.
///
/// Like in NumPy, `sign` is reset if `legacy` is [`LegacyMode::V1_13`].
///
/// ```
/// use rnp_format::arrayprint::{PrintOptions, SliceArray, print_options, set_print_options};
/// let array = SliceArray::from(&[2.0 / 3.0]);
/// assert_eq!(array.to_string(), "[0.66666667]");
/// set_print_options(PrintOptions { precision: 3, ..(*print_options()).clone() });
/// assert_eq!(array.to_string(), "[0.667]");
/// ```
pub fn set_print_options(mut options: PrintOptions) -> Rc<PrintOptions> {
    if options.legacy == LegacyMode::V1_13 {
        options.sign = Sign::Minus;
    }
    CURRENT_OPTIONS.replace(Rc::new(options))
}

/// Calls a function with other options than the current ones: `np.printoptions`.
pub fn with_print_options<R>(options: PrintOptions, f: impl FnOnce() -> R) -> R {
    struct Restore(Rc<PrintOptions>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT_OPTIONS.set(Rc::clone(&self.0));
        }
    }
    let _restore = Restore(set_print_options(options));
    f()
}

fn size<A: PrintableArray + ?Sized>(array: &A) -> usize {
    let shape = array.shape();
    if shape.contains(&0) {
        0
    } else {
        shape.iter().product()
    }
}

fn is_struct<A: PrintableArray + ?Sized>(array: &A) -> bool {
    matches!(array.dtype(), DType::Struct(_))
}

/// `np.array2string`: prints an array like [`array_str`] or [`array_repr`] do, but
/// without the parts that the latter puts around it.
///
/// The output is indented for text of the length of `prefix` in front of it, and
/// leaves space for `suffix`.  They are not included.
///
/// Fails if a number is too long for NumPy, or if a [`Formatter`] returns an empty
/// string.
///
/// ```
/// use rnp_format::arrayprint::{PrintOptions, SliceArray, array2string};
/// let options = PrintOptions { precision: 2, suppress: true, ..Default::default() };
/// let array = SliceArray::from(&[1e-16, 1.0, 2.0, 3.0]);
/// assert_eq!(array2string(&array, ",", "", "", &options).unwrap(), "[0.,1.,2.,3.]");
/// ```
pub fn array2string<A: PrintableArray + ?Sized>(
    array: &A,
    separator: &str,
    prefix: &str,
    suffix: &str,
    options: &PrintOptions,
) -> Result<String, Error> {
    let mut line_width = isize::try_from(options.linewidth).unwrap_or(isize::MAX / 2);
    if options.legacy > LegacyMode::V1_13 {
        line_width -= char_count(suffix) as isize;
    } else if array.shape().is_empty() && !is_struct(array) {
        let element = array.element(&[], &[]);
        return Ok(item_repr(array.dtype(), element, options.legacy));
    }
    // Treat as a null array if any of the dimensions is 0.
    if size(array) == 0 {
        return Ok("[]".to_owned());
    }

    // `_array2string`
    let summarize = size(array) > options.threshold;
    let axes = Axis::select(array.shape(), summarize.then_some(options.edgeitems));
    let format = ElementFormat::new(array, axes, false, options)?;
    let layout = Layout {
        shape: array.shape(),
        separator,
        edge_items: options.edgeitems,
        summarize,
        legacy: options.legacy,
    };
    let mut out = String::new();
    // Skip over "[" and "array(".
    let indent = 1 + char_count(prefix);
    let mut index = Vec::with_capacity(array.shape().len());
    layout.write(
        &mut out,
        &mut index,
        indent,
        line_width,
        &mut |out, index| format.write(out, index),
    )?;
    Ok(out)
}

/// `np.array_repr`: what `repr(array)` returns.
///
/// ```
/// use rnp_format::arrayprint::{PrintOptions, SliceArray, array_repr};
/// let repr = |array| array_repr(array, &PrintOptions::default()).unwrap();
/// assert_eq!(repr(&SliceArray::from(&[1.5f32, f32::NAN])), "array([1.5, nan], dtype=float32)");
/// ```
pub fn array_repr<A: PrintableArray + ?Sized>(
    array: &A,
    options: &PrintOptions,
) -> Result<String, Error> {
    array_repr_as(array, "array", options)
}

/// Like [`array_repr`], but prints another name than `array`, like NumPy does for
/// subclasses.
pub fn array_repr_as<A: PrintableArray + ?Sized>(
    array: &A,
    class_name: &str,
    options: &PrintOptions,
) -> Result<String, Error> {
    let prefix = format!("{class_name}(");
    let mut out = prefix.clone();
    out.push_str(&array2string(array, ", ", &prefix, ")", options)?);

    // Add dtype and shape information if these cannot be inferred from the array
    // string.
    let mut extras = Vec::new();
    let (dtype, shape, size) = (array.dtype(), array.shape(), size(array));
    if size == 0 && shape != [0] || options.legacy > LegacyMode::V2_2 && size > options.threshold {
        extras.push(format!("shape={}", dtype::tuple_repr(shape)));
    }
    if !dtype.is_implied(options.legacy) || size == 0 {
        extras.push(format!("dtype={}", dtype.to_short_repr(options.legacy)));
    }
    if extras.is_empty() {
        out.push(')');
        return Ok(out);
    }
    out.push(',');
    let extras = extras.join(", ") + ")";

    // Put the extras on a new line if they would extend the last line past the line
    // width.
    let last_line = &out[out.rfind('\n').map_or(0, |i| i + 1)..];
    let new_line = if options.legacy <= LegacyMode::V1_13 {
        dtype.is_flexible()
    } else {
        char_count(last_line) + char_count(&extras) + 1 > options.linewidth
    };
    if new_line {
        out.push('\n');
        out.extend(std::iter::repeat_n(' ', char_count(&prefix)));
    } else {
        out.push(' ');
    }
    out.push_str(&extras);
    Ok(out)
}

/// `np.array_str`: what `str(array)` returns.
///
/// Arrays without dimensions print like scalars.
///
/// ```
/// use rnp_format::arrayprint::{PrintOptions, SliceArray, array_str};
/// let str = |array| array_str(array, &PrintOptions::default()).unwrap();
/// assert_eq!(str(&SliceArray::new(&[1, 2, 3, 4], &[2, 2]).unwrap()), "[[1 2]\n [3 4]]");
/// ```
pub fn array_str<A: PrintableArray + ?Sized>(
    array: &A,
    options: &PrintOptions,
) -> Result<String, Error> {
    if !array.shape().is_empty() {
        return array2string(array, " ", "", "", options);
    }
    if is_struct(array) {
        return struct_scalar_str(array, options);
    }
    let element = array.element(&[], &[]);
    if options.legacy <= LegacyMode::V1_13 {
        return Ok(item_str(array.dtype(), element, options.legacy));
    }
    Ok(match element {
        Element::Bool(x) => bool_str(x).to_owned(),
        Element::Int(x) => x.to_string(),
        Element::UInt(x) => x.to_string(),
        Element::Float16(x) => float_str(x, options.legacy),
        Element::Float32(x) => float_str(x, options.legacy),
        Element::Float64(x) => float_str(x, options.legacy),
        Element::LongDouble(x) => float_str(x, options.legacy),
        Element::Complex64(z) => complex_str(z, options.legacy),
        Element::Complex128(z) => complex_str(z, options.legacy),
        Element::CLongDouble(z) => complex_str(z, options.legacy),
        // `str` of bytes would be a warning in some modes of Python.
        Element::Bytes(bytes) => bytes_repr(&bytes, options.legacy),
        Element::Str(text) => ucs4_to_string(strip_nuls(&text)),
        Element::Void(bytes) => void_str(&bytes),
        Element::Datetime {
            value: i64::MIN, ..
        }
        | Element::Timedelta(i64::MIN) => "NaT".to_owned(),
        Element::Datetime { iso, .. } => iso.into_owned(),
        Element::Timedelta(value) => {
            let (unit, count) = time_unit(array.dtype());
            format!("{} {}", value.wrapping_mul(count.into()), unit.plural())
        }
        Element::String(text) => text.into_owned(),
        Element::Object { str, .. } => str.into_owned(),
    })
}

/// Converts UCS4 to UTF-8.  Surrogates, which are not representable, are replaced.
fn ucs4_to_string(text: &[u32]) -> String {
    text.iter()
        .map(|&ch| char::from_u32(ch).unwrap_or(char::REPLACEMENT_CHARACTER))
        .collect()
}

/// `str` of a structured scalar, given as an array without dimensions.
///
/// Port of `_void_scalar_to_string`.
pub fn struct_scalar_str<A: PrintableArray + ?Sized>(
    scalar: &A,
    options: &PrintOptions,
) -> Result<String, Error> {
    // Floating point numbers print like scalars.
    let float_str = options.legacy > LegacyMode::V1_25;
    let axes = Axis::select(scalar.shape(), None);
    let mut out = String::new();
    ElementFormat::new(scalar, axes, float_str, options)?.write(&mut out, &[])?;
    Ok(out)
}

/// `repr` of a structured scalar, given as an array without dimensions.
///
/// ```
/// use rnp_format::arrayprint::*;
/// struct Point;
///
/// impl PrintableArray for Point {
///     fn shape(&self) -> &[usize] {
///         &[]
///     }
///
///     fn dtype(&self) -> &DType {
///         static DTYPE: std::sync::LazyLock<DType> = std::sync::LazyLock::new(|| {
///             DType::Struct(StructType::packed(["x", "y"].map(|x| (x, Number::Float64.into()))))
///         });
///         &DTYPE
///     }
///
///     fn element(&self, _: &[usize], fields: &[usize]) -> Element<'_> {
///         Element::Float64([1.0, 1.0 / 3.0][fields[0]])
///     }
/// }
///
/// assert_eq!(
///     struct_scalar_repr(&Point, &PrintOptions::default()).unwrap(),
///     "np.void((1.0, 0.3333333333333333), dtype=[('x', '<f8'), ('y', '<f8')])"
/// );
/// ```
///
/// # Panics
///
/// If the dtype is not a [`DType::Struct`].
pub fn struct_scalar_repr<A: PrintableArray + ?Sized>(
    scalar: &A,
    options: &PrintOptions,
) -> Result<String, Error> {
    let value = struct_scalar_str(scalar, options)?;
    if options.legacy <= LegacyMode::V1_25 {
        return Ok(value);
    }
    let DType::Struct(mut info) = scalar.dtype().clone() else {
        panic!("only structured scalars have fields");
    };
    let type_name = info
        .type_name
        .take()
        .unwrap_or_else(|| "numpy.void".to_owned());
    let type_name = type_name.replace("numpy", "np");
    let dtype = DType::Struct(info).to_str(options.legacy);
    Ok(format!("{type_name}({value}, dtype={dtype})"))
}

fn is_longdouble(dtype: &DType) -> bool {
    matches!(
        dtype,
        DType::Number {
            number: Number::LongDouble | Number::CLongDouble,
            ..
        }
    )
}

/// `str(array.item())` for an element of a dtype without fields.  Masked arrays print their
/// elements like this, and so did NumPy 1.13 with arrays without dimensions.
pub fn item_str(dtype: &DType, element: Element<'_>, legacy: LegacyMode) -> String {
    match element {
        Element::Str(text) => ucs4_to_string(strip_nuls(&text)),
        Element::String(text) => text.into_owned(),
        Element::Object { str, .. } => str.into_owned(),
        Element::Datetime { value, iso } => datetime_item(dtype, value, &iso).0,
        Element::Timedelta(value) => timedelta_item(dtype, value).0,
        Element::LongDouble(x) => float_str(x, legacy),
        Element::Float64(x) if is_longdouble(dtype) => float_str(x, legacy),
        Element::CLongDouble(z) => complex_str(z, legacy),
        Element::Complex128(z) if is_longdouble(dtype) => complex_str(z, legacy),
        element => item_repr(dtype, element, legacy),
    }
}

/// `repr(array.item())` for an element of a dtype without fields.
///
/// ```
/// use rnp_format::scalar::LegacyMode;
/// use rnp_format::arrayprint::{DType, Element, Number, item_repr};
/// let dtype = DType::Number { number: Number::Float32, swapped: false };
/// let text = item_repr(&dtype, Element::Float32(0.1), LegacyMode::Off);
/// assert_eq!(text, "0.10000000149011612");
/// ```
pub fn item_repr(dtype: &DType, element: Element<'_>, legacy: LegacyMode) -> String {
    match element {
        Element::Bool(x) => bool_str(x).to_owned(),
        Element::Int(x) => x.to_string(),
        Element::UInt(x) => x.to_string(),
        Element::Float16(x) => python_float_repr(x.to_f64()),
        Element::Float32(x) => python_float_repr(x.into()),
        // There is no Python type for long doubles, so they stay NumPy scalars.
        Element::LongDouble(x) => longdouble_repr(x, legacy),
        Element::Float64(x) if is_longdouble(dtype) => longdouble_repr(x, legacy),
        Element::CLongDouble(z) => crate::scalar::clongdouble_repr(z, legacy),
        Element::Complex128(z) if is_longdouble(dtype) => {
            crate::scalar::clongdouble_repr(z, legacy)
        }
        Element::Float64(x) => python_float_repr(x),
        Element::Complex64(z) => {
            python_complex_repr(rnp_math::Complex::new(z.re.into(), z.im.into()))
        }
        Element::Complex128(z) => python_complex_repr(z),
        Element::Bytes(bytes) => repr_bytes(strip_nuls(&bytes)),
        Element::Str(text) => repr_ucs4(strip_nuls(&text)),
        Element::Void(bytes) => repr_bytes(&bytes),
        Element::Datetime { value, iso } => datetime_item(dtype, value, &iso).1,
        Element::Timedelta(value) => timedelta_item(dtype, value).1,
        Element::String(text) => repr_str(&text),
        Element::Object { repr, .. } => repr.into_owned(),
    }
}

/// The unit of a datetime or timedelta dtype.
fn time_unit(dtype: &DType) -> (TimeUnit, i32) {
    match *dtype {
        DType::Datetime { unit, count, .. } | DType::Timedelta { unit, count, .. } => (unit, count),
        _ => panic!("the elements of a printable array have to match its dtype"),
    }
}

/// `str` and `repr` of the Python object that `array.item()` returns for a datetime:
/// `convert_datetime_to_pyobject`.
fn datetime_item(dtype: &DType, value: i64, iso: &str) -> (String, String) {
    let same = |text: String| (text.clone(), text);
    let (unit, _) = time_unit(dtype);
    if value == i64::MIN || unit == TimeUnit::Generic {
        return same("None".to_owned());
    }
    // Year, month, day, hour, minute, second and microsecond.
    let mut parts = [0i64, 1, 1, 0, 0, 0, 0];
    let digits = iso.strip_prefix('-').unwrap_or(iso);
    for (part, text) in parts.iter_mut().zip(digits.split(['-', 'T', ':', '.'])) {
        *part = text.parse().unwrap_or(0);
    }
    if unit > TimeUnit::Microsecond || iso.starts_with('-') || !(1..=9999).contains(&parts[0]) {
        return same(value.to_string());
    }
    if unit == TimeUnit::Millisecond {
        parts[6] *= 1000;
    }
    let [year, month, day, hour, minute, second, microsecond] = parts;
    let date = format!("{year:04}-{month:02}-{day:02}");
    if unit <= TimeUnit::Day {
        return (date, format!("datetime.date({year}, {month}, {day})"));
    }
    let mut str = format!("{date} {hour:02}:{minute:02}:{second:02}");
    let mut repr = format!("datetime.datetime({year}, {month}, {day}, {hour}, {minute}");
    if second != 0 || microsecond != 0 {
        repr += &format!(", {second}");
    }
    if microsecond != 0 {
        str += &format!(".{microsecond:06}");
        repr += &format!(", {microsecond}");
    }
    (str, repr + ")")
}

/// `str` and `repr` of the Python object that `array.item()` returns for a timedelta:
/// `convert_timedelta_to_pyobject`.
fn timedelta_item(dtype: &DType, value: i64) -> (String, String) {
    let same = |text: String| (text.clone(), text);
    if value == i64::MIN {
        return same("None".to_owned());
    }
    let (unit, count) = time_unit(dtype);
    let total = value.wrapping_mul(count.into());
    // The number of units per day, and microseconds per unit.
    let (per_day, microseconds) = match unit {
        TimeUnit::Week => (1, 0),
        TimeUnit::Day => (1, 0),
        TimeUnit::Hour => (24, 3_600_000_000),
        TimeUnit::Minute => (24 * 60, 60_000_000),
        TimeUnit::Second => (24 * 60 * 60, 1_000_000),
        TimeUnit::Millisecond => (24 * 60 * 60 * 1000, 1000),
        TimeUnit::Microsecond => (24 * 60 * 60 * 1_000_000, 1),
        _ => return same(value.to_string()),
    };
    let mut days = total.div_euclid(per_day);
    if unit == TimeUnit::Week {
        days = days.wrapping_mul(7);
    }
    if !(-999_999_999..=999_999_999).contains(&days) {
        return same(value.to_string());
    }
    let microseconds = total.rem_euclid(per_day) * microseconds;
    let (seconds, microseconds) = (microseconds / 1_000_000, microseconds % 1_000_000);

    let mut str = String::new();
    if days != 0 {
        str += &format!("{days} day{}, ", if days.abs() == 1 { "" } else { "s" });
    }
    str += &format!(
        "{}:{:02}:{:02}",
        seconds / 3600,
        seconds / 60 % 60,
        seconds % 60
    );
    if microseconds != 0 {
        str += &format!(".{microseconds:06}");
    }
    let arguments = [
        ("days", days),
        ("seconds", seconds),
        ("microseconds", microseconds),
    ];
    let arguments: Vec<String> = arguments
        .iter()
        .filter(|(_, value)| *value != 0)
        .map(|(name, value)| format!("{name}={value}"))
        .collect();
    let arguments = if arguments.is_empty() {
        "0".to_owned()
    } else {
        arguments.join(", ")
    };
    (str, format!("datetime.timedelta({arguments})"))
}
