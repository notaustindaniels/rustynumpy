//! Arrays as text (`numpy/_core/arrayprint.py`).

use crate::args::options::{options, unexpected};
use crate::array::Printer;
use crate::error::Result;
use crate::{ArrayLike, ArrayView, IntoView, complex128};
use rustynumpy_core as engine;
use rustynumpy_core::TypeNum;
use rustynumpy_core::format::arrayprint as ap;
use rustynumpy_core::format::dragon4;
use rustynumpy_core::math::f16;
use std::fmt;

/// What is printed before numbers that are not negative.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum Sign {
    /// `"-"`: nothing.
    #[default]
    Minus,
    /// `"+"`: a plus sign.
    Plus,
    /// `" "`: a space.
    Space,
}

/// How many digits after the decimal point are printed.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum FloatMode {
    /// `"fixed"`: always as many as the option `precision` says.
    Fixed,
    /// `"unique"`: as many as are necessary to tell the number from all others, whatever
    /// `precision` says.
    Unique,
    /// `"maxprec"`: as many as necessary, but not more than `precision`.
    #[default]
    MaxPrec,
    /// `"maxprec_equal"`: like `MaxPrec`, but as many for all elements as for the one that needs
    /// the most.
    MaxPrecEqual,
}

impl Sign {
    fn engine(self) -> ap::Sign {
        match self {
            Sign::Minus => ap::Sign::Minus,
            Sign::Plus => ap::Sign::Plus,
            Sign::Space => ap::Sign::Space,
        }
    }

    fn from_engine(sign: ap::Sign) -> Sign {
        match sign {
            ap::Sign::Minus => Sign::Minus,
            ap::Sign::Plus => Sign::Plus,
            ap::Sign::Space => Sign::Space,
        }
    }
}

impl FloatMode {
    fn engine(self) -> ap::FloatMode {
        match self {
            FloatMode::Fixed => ap::FloatMode::Fixed,
            FloatMode::Unique => ap::FloatMode::Unique,
            FloatMode::MaxPrec => ap::FloatMode::MaxPrec,
            FloatMode::MaxPrecEqual => ap::FloatMode::MaxPrecEqual,
        }
    }

    fn from_engine(mode: ap::FloatMode) -> FloatMode {
        match mode {
            ap::FloatMode::Fixed => FloatMode::Fixed,
            ap::FloatMode::Unique => FloatMode::Unique,
            ap::FloatMode::MaxPrec => FloatMode::MaxPrec,
            ap::FloatMode::MaxPrecEqual => FloatMode::MaxPrecEqual,
        }
    }
}

/// Functions that make the text of elements, for the option `formatter`.
///
/// There is a method for each kind of elements. Those without a function look as usual.
///
/// ```
/// # use rustynumpy as np;
/// let hex = np::Formatter::new().int(|x| format!("{x:#04x}"));
/// let options = np::Array2String::new().formatter(hex);
/// assert_eq!(np::array2string([1, 10, 255], options)?, "[0x01 0x0a 0xff]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// Like in NumPy, the text must not be empty: functions fail then, and `println!` panics.
#[derive(Clone)]
#[must_use = "this has no effect until it is given to a function"]
pub struct Formatter(ap::Formatter);

impl Default for Formatter {
    fn default() -> Formatter {
        Formatter(ap::Formatter::new(|_| None))
    }
}

impl fmt::Debug for Formatter {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("Formatter(..)")
    }
}

macro_rules! formatters {
    ($($(#[$doc:meta])* $name:ident($t:ty) { $($pattern:pat => $value:expr,)* })*) => {$(
        $(#[$doc])*
        pub fn $name<S: Into<String>>(
            self,
            format: impl Fn($t) -> S + Send + Sync + 'static,
        ) -> Formatter {
            self.or(move |element| match element {
                $($pattern => Some(format($value).into()),)*
                _ => None,
            })
        }
    )*};
}

impl Formatter {
    /// No functions: all elements look as usual.
    pub fn new() -> Formatter {
        Formatter::default()
    }

    /// Tries another function first.
    fn or(
        self,
        format: impl Fn(&ap::Element<'_>) -> Option<String> + Send + Sync + 'static,
    ) -> Formatter {
        let others = self.0;
        Formatter(ap::Formatter::new(move |element| {
            format(element).or_else(|| others.call(element))
        }))
    }

    formatters! {
        /// `"bool"`
        bool(bool) {
            ap::Element::Bool(x) => *x,
        }
        /// `"int"`, `"int_kind"`: integers of all sizes.
        #[doc(alias = "int_kind")]
        int(i128) {
            ap::Element::Int(x) => i128::from(*x),
            ap::Element::UInt(x) => i128::from(*x),
        }
        /// `"float"`, `"float_kind"`: floats of all sizes.
        #[doc(alias = "float_kind")]
        float(f64) {
            ap::Element::Float16(x) => x.to_f64(),
            ap::Element::Float32(x) => f64::from(*x),
            ap::Element::Float64(x) => *x,
        }
        /// `"complexfloat"`, `"complex_kind"`: complex numbers of all sizes.
        #[doc(alias = "complexfloat")]
        #[doc(alias = "complex_kind")]
        complex(complex128) {
            ap::Element::Complex64(x) => complex128::new(x.re.into(), x.im.into()),
            ap::Element::Complex128(x) => *x,
        }
        /// `"numpystr"`, `"str_kind"`: strings and byte strings. The usual text has quotes.
        #[doc(alias = "numpystr")]
        #[doc(alias = "str_kind")]
        str(&str) {
            ap::Element::String(x) => x,
            ap::Element::Str(x) => &lossy_text(x),
            ap::Element::Bytes(x) => String::from_utf8_lossy(x).trim_end_matches('\0'),
        }
        /// `"datetime"`: dates, which the function gets as text in the format ISO 8601.
        datetime(&str) {
            ap::Element::Datetime { iso, .. } => iso,
        }
        /// `"timedelta"`: time differences in the unit of the dtype. `i64::MIN` is NaT.
        timedelta(i64) {
            ap::Element::Timedelta(x) => *x,
        }
        /// `"void"`: elements that are only bytes.
        void(&[u8]) {
            ap::Element::Void(x) => x,
        }
    }
}

/// The characters of a string, without the zeros that fill it up.
fn lossy_text(codes: &[u32]) -> String {
    let char = |&code: &u32| char::from_u32(code).unwrap_or(char::REPLACEMENT_CHARACTER);
    let text: String = codes.iter().map(char).collect();
    text.trim_end_matches('\0').to_owned()
}

/// How arrays are printed: what [`np::set_printoptions`](set_printoptions) and
/// [`np::printoptions`](printoptions) change, and what [`np::get_printoptions`](get_printoptions)
/// returns. An option that is `None` stays as it is.
#[derive(Clone, Debug, Default)]
#[non_exhaustive]
#[must_use = "options have no effect until they are given to a function"]
pub struct PrintOptions {
    /// `precision=`: how many digits after the decimal point are printed, which
    /// [`FloatMode`] explains in detail. The default is 8.
    pub precision: Option<usize>,
    /// `threshold=`: arrays with more elements than this, 1000, are printed with `...` in place of
    /// most elements.
    pub threshold: Option<usize>,
    /// `edgeitems=`: how many elements are printed at the start and the end of each axis then,
    /// which are 3.
    pub edgeitems: Option<usize>,
    /// `linewidth=`: how many characters a line has at most, which are 75.
    pub linewidth: Option<usize>,
    /// `suppress=`: whether small numbers are printed as 0 rather than like `1.e-10`.
    pub suppress: Option<bool>,
    /// `nanstr=`: the text for NaN.
    pub nanstr: Option<String>,
    /// `infstr=`: the text for infinity.
    pub infstr: Option<String>,
    /// `formatter=`: functions that make the text of elements. If it is not given, elements look
    /// as usual again.
    pub formatter: Option<Formatter>,
    /// `sign=`: what is printed before numbers that are not negative.
    pub sign: Option<Sign>,
    /// `floatmode=`: how many digits are printed.
    pub floatmode: Option<FloatMode>,
}

macro_rules! setters {
    ($($name:ident: $t:ty $(=> $into:ident)?;)*) => {$(
        #[doc = concat!("Sets the option `", stringify!($name), "`.")]
        pub fn $name(mut self, $name: $t) -> PrintOptions {
            self.$name = Some($name$(.$into())?);
            self
        }
    )*};
}

impl PrintOptions {
    /// All options stay as they are.
    pub fn new() -> PrintOptions {
        PrintOptions::default()
    }

    setters! {
        precision: usize;
        threshold: usize;
        edgeitems: usize;
        linewidth: usize;
        suppress: bool;
        nanstr: impl Into<String> => into;
        infstr: impl Into<String> => into;
        formatter: Formatter;
        sign: Sign;
        floatmode: FloatMode;
    }

    /// The current options with those that are given here instead.
    fn engine(self) -> ap::PrintOptions {
        let mut options = (*ap::print_options()).clone();
        // Like in NumPy, this one does not stay.
        options.formatter = None;
        self.change(&mut options);
        options
    }

    fn change(self, options: &mut ap::PrintOptions) {
        fn set<T>(target: &mut T, value: Option<T>) {
            if let Some(value) = value {
                *target = value;
            }
        }
        set(&mut options.precision, self.precision);
        set(&mut options.threshold, self.threshold);
        set(&mut options.edgeitems, self.edgeitems);
        set(&mut options.linewidth, self.linewidth);
        set(&mut options.suppress, self.suppress);
        set(&mut options.nanstr, self.nanstr);
        set(&mut options.infstr, self.infstr);
        set(&mut options.sign, self.sign.map(Sign::engine));
        let floatmode = self.floatmode.map(FloatMode::engine);
        set(&mut options.floatmode, floatmode);
        if let Some(formatter) = self.formatter {
            options.formatter = Some(formatter.0);
        }
    }
}

impl From<()> for PrintOptions {
    fn from((): ()) -> PrintOptions {
        PrintOptions::new()
    }
}

/// The precision.
impl From<usize> for PrintOptions {
    fn from(precision: usize) -> PrintOptions {
        PrintOptions::new().precision(precision)
    }
}

/// `np.set_printoptions(...)`: changes how arrays are printed in this thread, by
/// `println!("{a}")`, `{a:?}` and all other functions.
///
/// ```
/// # use rustynumpy as np;
/// use np::PrintOptions;
/// let a = np::array([1e-10, 2.0 / 3.0]);
/// assert_eq!(a.to_string(), "[1.00000000e-10 6.66666667e-01]");
/// np::set_printoptions(PrintOptions::new().precision(3).suppress(true));
/// assert_eq!(a.to_string(), "[0.    0.667]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// What a format string says goes first: `{a:.2}` prints two digits.
///
/// Options that are not given stay as they are, except for the formatter. The option `legacy` for
/// the output of old versions does not exist here.
pub fn set_printoptions(options: impl Into<PrintOptions>) {
    ap::set_print_options(options.into().engine());
}

/// `np.get_printoptions()`: how arrays are printed in this thread. None of the options is `None`,
/// except for the formatter.
///
/// ```
/// # use rustynumpy as np;
/// let before = np::get_printoptions();
/// assert_eq!(before.precision, Some(8));
/// np::set_printoptions(3);
/// np::set_printoptions(before);
/// # Ok::<(), np::Error>(())
/// ```
pub fn get_printoptions() -> PrintOptions {
    let options = ap::print_options();
    PrintOptions {
        precision: Some(options.precision),
        threshold: Some(options.threshold),
        edgeitems: Some(options.edgeitems),
        linewidth: Some(options.linewidth),
        suppress: Some(options.suppress),
        nanstr: Some(options.nanstr.clone()),
        infstr: Some(options.infstr.clone()),
        formatter: options.formatter.clone().map(Formatter),
        sign: Some(Sign::from_engine(options.sign)),
        floatmode: Some(FloatMode::from_engine(options.floatmode)),
    }
}

/// `with np.printoptions(...):` runs a function while arrays are printed in another way.
///
/// This applies to this thread, and until the function returns or panics.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([2.0 / 3.0]);
/// np::printoptions(np::PrintOptions::new().precision(2), || {
///     assert_eq!(format!("{a}"), "[0.67]");
/// });
/// assert_eq!(format!("{a}"), "[0.66666667]");
/// ```
pub fn printoptions<R>(options: impl Into<PrintOptions>, f: impl FnOnce() -> R) -> R {
    ap::with_print_options(options.into().engine(), f)
}

options! {
    /// Options of [`np::array2string`](crate::array2string). The width of the lines can also be
    /// given directly.
    Array2String from value(max_line_width: usize) {
        /// `max_line_width=`: how many characters a line has at most.
        max_line_width: some(usize);
        /// `precision=`: how many digits after the decimal point are printed.
        precision: some(usize);
        /// `suppress_small=`: whether small numbers are printed as 0 rather than like `1.e-10`.
        suppress_small: some(bool);
        /// `separator=`: what is between the elements.
        separator: into(String) = " ".to_owned();
        /// `prefix=`: a text that will come before the result, which does not contain it. The
        /// lines are shorter by its length, and indented.
        prefix: into(String);
        /// `suffix=`: a text that will come after the result, which does not contain it. The lines
        /// are shorter by its length.
        suffix: into(String);
        /// `formatter=`: functions that make the text of elements.
        formatter: some(Formatter);
        /// `threshold=`: arrays with more elements than this have `...` in place of most elements.
        threshold: some(usize);
        /// `edgeitems=`: how many elements are printed at the start and the end of each axis then.
        edgeitems: some(usize);
        /// `sign=`: what is printed before numbers that are not negative.
        sign: some(Sign);
        /// `floatmode=`: how many digits are printed.
        floatmode: some(FloatMode);
    }
}

/// `np.array2string(a, ...)`: the elements as text, with options that only apply here.
///
/// ```
/// # use rustynumpy as np;
/// use np::Array2String;
/// let a = np::array([[1.0, 0.125], [100.0, 2.5]]);
/// let options = Array2String::new().separator(", ").precision(2);
/// assert_eq!(np::array2string(&a, options)?, "[[  1.  ,   0.12],\n [100.  ,   2.5 ]]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// What is not given is as [`np::set_printoptions`](set_printoptions) says.
///
/// # Errors
/// If a function of the option `formatter` returns an empty text, or a number is too long.
#[track_caller]
pub fn array2string(a: impl ArrayLike, options: impl Into<Array2String>) -> Result<String> {
    let options = options.into();
    let (separator, prefix) = (options.separator, options.prefix);
    let mut printing = (*ap::print_options()).clone();
    let given = PrintOptions {
        precision: options.precision,
        threshold: options.threshold,
        edgeitems: options.edgeitems,
        linewidth: options.max_line_width,
        suppress: options.suppress_small,
        nanstr: None,
        infstr: None,
        formatter: options.formatter,
        sign: options.sign,
        floatmode: options.floatmode,
    };
    given.change(&mut printing);
    let a = a.asarray();
    let text = ap::array2string(
        &Printer::new(&a),
        &separator,
        &prefix,
        &options.suffix,
        &printing,
    );
    Ok(text.map_err(engine::Error::from)?)
}

options! {
    /// Options of [`np::array_repr`](crate::array_repr) and [`np::array_str`](crate::array_str).
    /// The width of the lines can also be given directly.
    ArrayRepr from value(max_line_width: usize) {
        /// `max_line_width=`: how many characters a line has at most.
        max_line_width: some(usize);
        /// `precision=`: how many digits after the decimal point are printed.
        precision: some(usize);
        /// `suppress_small=`: whether small numbers are printed as 0 rather than like `1.e-10`.
        suppress_small: some(bool);
    }
}

impl ArrayRepr {
    fn engine(self) -> ap::PrintOptions {
        let mut options = (*ap::print_options()).clone();
        let given = PrintOptions {
            linewidth: self.max_line_width,
            precision: self.precision,
            suppress: self.suppress_small,
            ..PrintOptions::default()
        };
        given.change(&mut options);
        options
    }
}

/// `np.array_repr(arr, ...)`: what `repr(arr)` is in Python, and `format!("{arr:?}")` here.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([1.0f32, 0.123456]);
/// let text = np::array_repr(&a, np::ArrayRepr::new().precision(2))?;
/// assert_eq!(text, "array([1.  , 0.12], dtype=float32)");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a function of the option `formatter` of [`np::set_printoptions`](set_printoptions) returns an
/// empty text, or a number is too long.
#[track_caller]
pub fn array_repr(arr: impl ArrayLike, options: impl Into<ArrayRepr>) -> Result<String> {
    let arr = arr.asarray();
    let text = ap::array_repr(&Printer::new(&arr), &options.into().engine());
    Ok(text.map_err(engine::Error::from)?)
}

/// `np.array_str(a, ...)`: what `str(a)` is in Python, and `format!("{a}")` here.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([1.0, 0.123456]);
/// assert_eq!(np::array_str(&a, np::ArrayRepr::new().precision(2))?, "[1.   0.12]");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a function of the option `formatter` of [`np::set_printoptions`](set_printoptions) returns an
/// empty text, or a number is too long.
#[track_caller]
pub fn array_str(a: impl ArrayLike, options: impl Into<ArrayRepr>) -> Result<String> {
    let a = a.asarray();
    let text = ap::array_str(&Printer::new(&a), &options.into().engine());
    Ok(text.map_err(engine::Error::from)?)
}

/// What happens to zeros at the end of a number, and to the decimal point.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum FloatTrim {
    /// `"k"`: zeros and the point stay.
    #[default]
    Keep,
    /// `"."`: zeros disappear, the point stays.
    Zeros,
    /// `"0"`: all zeros but the one after the point disappear.
    AllButOneZero,
    /// `"-"`: zeros and a point at the end disappear.
    ZerosAndPoint,
}

options! {
    /// Options of [`np::format_float_positional`](crate::format_float_positional) and
    /// [`np::format_float_scientific`](crate::format_float_scientific). The precision can also be
    /// given directly.
    FormatFloat from value(precision: usize) {
        /// `precision=`: how many digits are printed at most.
        precision: some(usize);
        /// `unique=`: prints the shortest text that tells the number from all others. Otherwise it
        /// is the exact value, up to the precision.
        unique: value(bool) = true;
        /// `fractional=`: whether the precision counts the digits after the point, which is the
        /// default, or all digits from the first one on that is not 0. Only for
        /// `format_float_positional`.
        fractional: some(bool);
        /// `trim=`: what happens to zeros at the end.
        trim: value(FloatTrim) = FloatTrim::Keep;
        /// `sign=`: whether positive numbers have a plus sign.
        sign: flag;
        /// `pad_left=`: adds spaces until there are this many characters before the point.
        pad_left: some(usize);
        /// `pad_right=`: adds spaces until there are this many characters after the point. Only
        /// for `format_float_positional`.
        pad_right: some(usize);
        /// `exp_digits=`: how many digits the exponent has at least. Only for
        /// `format_float_scientific`.
        exp_digits: some(usize);
        /// `min_digits=`: how many digits are printed at least.
        min_digits: some(usize);
    }
}

impl FormatFloat {
    fn engine(&self) -> dragon4::FormatFloatOptions {
        // Larger numbers than those of 32 bits all are an error.
        let count = |n: Option<usize>| n.map(|n| u32::try_from(n).unwrap_or(u32::MAX));
        dragon4::FormatFloatOptions {
            precision: count(self.precision),
            unique: self.unique,
            fractional: self.fractional.unwrap_or(true),
            trim: match self.trim {
                FloatTrim::Keep => dragon4::TrimMode::None,
                FloatTrim::Zeros => dragon4::TrimMode::Zeros,
                FloatTrim::AllButOneZero => dragon4::TrimMode::LeaveOneZero,
                FloatTrim::ZerosAndPoint => dragon4::TrimMode::DptZeros,
            },
            sign: self.sign,
            pad_left: count(self.pad_left),
            pad_right: count(self.pad_right),
            exp_digits: count(self.exp_digits),
            min_digits: count(self.min_digits),
        }
    }
}

/// A number for one of the functions `format_float_*`. How many digits are necessary depends on its
/// dtype.
enum Float {
    Half(f16),
    Single(f32),
    Double(f64),
}

impl Float {
    fn new(x: &ArrayView<'_>) -> engine::Result<Float> {
        Ok(match x.dtype().engine().num() {
            TypeNum::Half => Float::Half(x.only_item()?),
            TypeNum::Float => Float::Single(x.only_item()?),
            _ => Float::Double(x.only_item()?),
        })
    }
}

/// `np.format_float_positional(x, ...)`: a number without an exponent.
///
/// ```
/// # use rustynumpy as np;
/// use np::{FloatTrim, FormatFloat};
/// assert_eq!(np::format_float_positional(1e-7, ())?, "0.0000001");
/// assert_eq!(np::format_float_positional(1.0f32 / 3.0, ())?, "0.33333334");
/// assert_eq!(np::format_float_positional(2.0 / 3.0, 3)?, "0.667");
/// let short = FormatFloat::new().trim(FloatTrim::ZerosAndPoint);
/// assert_eq!(np::format_float_positional(1e6, short)?, "1000000");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is not a single number, options do not fit together, or the text is too long.
#[track_caller]
pub fn format_float_positional<'a>(
    x: impl IntoView<'a>,
    options: impl Into<FormatFloat>,
) -> Result<String> {
    let options = options.into();
    if options.exp_digits.is_some() {
        return Err(unexpected("format_float_positional", "exp_digits").into());
    }
    let options = options.engine();
    let text = match Float::new(&x.into_view())? {
        Float::Half(x) => dragon4::format_float_positional(x, &options),
        Float::Single(x) => dragon4::format_float_positional(x, &options),
        Float::Double(x) => dragon4::format_float_positional(x, &options),
    };
    Ok(text.map_err(engine::Error::from)?)
}

/// `np.format_float_scientific(x, ...)`: a number with one digit before the point, and an exponent.
///
/// ```
/// # use rustynumpy as np;
/// use np::FormatFloat;
/// assert_eq!(np::format_float_scientific(1234.5, ())?, "1.2345e+03");
/// assert_eq!(np::format_float_scientific(1234.5, 2)?, "1.23e+03");
/// let options = FormatFloat::new().exp_digits(3);
/// assert_eq!(np::format_float_scientific(0.5f32, options)?, "5.e-001");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If this is not a single number, options do not fit together, or the text is too long.
#[track_caller]
pub fn format_float_scientific<'a>(
    x: impl IntoView<'a>,
    options: impl Into<FormatFloat>,
) -> Result<String> {
    let options = options.into();
    if options.fractional.is_some() {
        return Err(unexpected("format_float_scientific", "fractional").into());
    }
    if options.pad_right.is_some() {
        return Err(unexpected("format_float_scientific", "pad_right").into());
    }
    let options = options.engine();
    let text = match Float::new(&x.into_view())? {
        Float::Half(x) => dragon4::format_float_scientific(x, &options),
        Float::Single(x) => dragon4::format_float_scientific(x, &options),
        Float::Double(x) => dragon4::format_float_scientific(x, &options),
    };
    Ok(text.map_err(engine::Error::from)?)
}
