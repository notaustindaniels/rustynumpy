//! Series as text (`__str__`, `__format__`, `__repr__` and `_repr_latex_` of
//! `numpy/polynomial/_polybase.py`, and `set_default_printstyle` of `numpy/polynomial/__init__.py`).
//!
//! ```
//! use rustynumpy_polynomial::chebyshev::Chebyshev;
//! use rustynumpy_polynomial::series::PrintStyle;
//! let p = Chebyshev::new([1, 2, -3])?;
//! assert_eq!(p.to_string(), "1.0 + 2.0·T₁(x) - 3.0·T₂(x)");
//! assert_eq!(p.to_text(PrintStyle::Ascii)?, "1.0 + 2.0 T_1(x) - 3.0 T_2(x)");
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```
//!
//! All numbers follow the [print options](rustynumpy_core::printing::set_printoptions).

use std::borrow::Cow;
use std::fmt;
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};

use rustynumpy_core::object::runtime;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::printing::{array_repr, get_printoptions};
use rustynumpy_core::{DType, Error, NdArray, Operand, Result, Scalar, TypeNum, bail, err};

use crate::basis::Basis;
use crate::generic::row;
use crate::number;
use crate::polyutils::{FormatFloatOpts, format_float, format_float_with};
use crate::series::Series;

/// How `str` writes a series.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PrintStyle {
    /// `1.0 + 2.0 x + 3.0 x**2`, `1.0 + 2.0 T_1(x) + 3.0 T_2(x)`
    Ascii,
    /// `1.0 + 2.0·x + 3.0·x²`, `1.0 + 2.0·T₁(x) + 3.0·T₂(x)`
    Unicode,
}

impl PrintStyle {
    fn from_name(name: &str) -> Option<PrintStyle> {
        match name {
            "ascii" => Some(PrintStyle::Ascii),
            "unicode" => Some(PrintStyle::Unicode),
            _ => None,
        }
    }
}

/// From `"ascii"` or `"unicode"`; the error is that of `set_default_printstyle`.
impl FromStr for PrintStyle {
    type Err = Error;
    fn from_str(name: &str) -> Result<PrintStyle> {
        PrintStyle::from_name(name).ok_or_else(|| {
            err!(
                Value,
                "Unsupported format string '{name}'. Valid options are 'ascii' and 'unicode'"
            )
        })
    }
}

/// Fonts for Windows' terminals lack some of the superscripts and subscripts.
static USE_UNICODE: AtomicBool = AtomicBool::new(!cfg!(windows));

/// Choose how series are written from now on, in the whole program:
/// `numpy.polynomial.set_default_printstyle(style)`.
///
/// The default is [`PrintStyle::Unicode`], but [`PrintStyle::Ascii`] on Windows. For a single text
/// there is [`Series::to_text`].
pub fn set_default_printstyle(style: PrintStyle) {
    USE_UNICODE.store(style == PrintStyle::Unicode, Ordering::Relaxed);
}

/// The style that [`set_default_printstyle`] chose.
pub fn default_printstyle() -> PrintStyle {
    if USE_UNICODE.load(Ordering::Relaxed) { PrintStyle::Unicode } else { PrintStyle::Ascii }
}

/// The digits of a number as superscripts or subscripts.
fn small_digits(n: usize, digits: [char; 10]) -> String {
    n.to_string().bytes().map(|b| digits[usize::from(b - b'0')]).collect()
}

const SUPERSCRIPTS: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
const SUBSCRIPTS: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];

/// `_str_term_ascii`, `_str_term_unicode`: what follows the coefficient of degree `i > 0`.
fn term<B: Basis>(style: PrintStyle, i: usize, arg: &str) -> String {
    match (style, B::BASIS_NAME) {
        (PrintStyle::Ascii, None) if i == 1 => format!(" {arg}"),
        (PrintStyle::Ascii, None) => format!(" {arg}**{i}"),
        (PrintStyle::Ascii, Some(name)) => format!(" {name}_{i}({arg})"),
        (PrintStyle::Unicode, None) if i == 1 => format!("·{arg}"),
        (PrintStyle::Unicode, None) => format!("·{arg}{}", small_digits(i, SUPERSCRIPTS)),
        (PrintStyle::Unicode, Some(name)) => {
            format!("·{name}{}({arg})", small_digits(i, SUBSCRIPTS))
        }
    }
}

/// `_repr_latex_term`: the polynomial of degree `i`, or `None` if it is 1.
fn latex_term<B: Basis>(i: usize, arg: &str, needs_parens: bool) -> Option<String> {
    if let Some(name) = B::BASIS_NAME {
        return Some(format!("{{{name}}}_{{{i}}}({arg})"));
    }
    let arg = if needs_parens { format!(r"\left({arg}\right)").into() } else { Cow::from(arg) };
    match i {
        0 => None,
        1 => Some(arg.into_owned()),
        _ => Some(format!("{arg}^{{{i}}}")),
    }
}

/// `_repr_latex_scalar`
fn latex_scalar(text: String) -> String {
    format!(r"\text{{{text}}}")
}

/// A coefficient, as iterating over the coefficients gives it.
struct Coefficient {
    value: Operand,
    /// Name of the type of a Python object. NumPy's scalars have none.
    class: Option<String>,
}

impl Coefficient {
    fn new(coef: &NdArray, i: usize) -> Result<Coefficient> {
        let value = row(coef, i as isize)?;
        if coef.ndim() != 1 || coef.dtype().num() != TypeNum::Object {
            return Ok(Coefficient { value, class: None });
        }
        let Scalar::Object(o) = coef.i(i)?.to_scalar()? else {
            return Ok(Coefficient { value, class: None });
        };
        let class = runtime().type_name(&o);
        // Arithmetic of objects with NumPy's numbers leaves NumPy's scalars in arrays of objects.
        let dtype = class.strip_prefix("numpy.").and_then(|name| name.parse::<DType>().ok());
        if let Some(dtype) = dtype.filter(|d| d.num().is_number() || d.num().is_bool()) {
            let scalar = NdArray::zeros((), &dtype)?;
            // SAFETY: the array holds one element of the dtype, which has no fields.
            unsafe { runtime().store(&o, &dtype, scalar.data_ptr())? };
            return Ok(Coefficient { value: scalar.into(), class: None });
        }
        Ok(Coefficient { value, class: Some(class) })
    }

    /// `isinstance(c, numbers.Real)`
    fn is_real(&self) -> bool {
        match (&self.class, &self.value) {
            (Some(class), _) => matches!(&**class, "bool" | "int" | "float" | "Fraction"),
            (None, Operand::Array(a)) => a.dtype().num().is_integer() || a.dtype().num().is_float(),
            (None, Operand::Weak(v)) => !matches!(v, WeakScalar::Complex(_)),
        }
    }

    /// `str(c)` of a `bool`, which is an integer as an operand.
    fn name(&self) -> Result<Option<String>> {
        if self.class.as_deref() != Some("bool") {
            return Ok(None);
        }
        Ok(Some(if number::is_true(&self.value)? { "True" } else { "False" }.to_owned()))
    }

    /// `str(c)`
    fn text(&self) -> Result<String> {
        self.name()?.map_or_else(|| number::text(&self.value), Ok)
    }

    /// `format_float(c, parens)`
    fn number(&self, parens: bool) -> Result<String> {
        let opts = FormatFloatOpts { parens, ..Default::default() };
        self.name()?.map_or_else(|| format_float_with(&self.value, &opts), Ok)
    }

    /// The sign and the absolute value, as in `+ 2.0` and `- 3.0`.
    fn signed(&self) -> Result<(char, String)> {
        if number::is_nonnegative(&self.value)? {
            return Ok(('+', self.number(true)?));
        }
        let opts = FormatFloatOpts { parens: true, ..Default::default() };
        Ok(('-', format_float_with(number::negative(&self.value)?, &opts)?))
    }
}

impl<B: Basis> Series<B> {
    /// `_format_term`: the point of the window that belongs to the variable, and whether it needs
    /// parentheses.
    fn argument(&self, scalar: impl Fn(&Operand) -> Result<String>) -> Result<(String, bool)> {
        let (off, scl) = self.mapparms()?;
        let symbol = self.symbol();
        let (no_off, no_scl) = (number::equals(&off, 0)?, number::equals(&scl, 1)?);
        Ok(match (no_off, no_scl) {
            (true, true) => (symbol.to_owned(), false),
            (false, true) => (format!("{} + {symbol}", scalar(&off)?), true),
            (true, false) => (format!("{}{symbol}", scalar(&scl)?), true),
            (false, false) => (format!("{} + {}{symbol}", scalar(&off)?, scalar(&scl)?), true),
        })
    }

    /// The series in the style of [`set_default_printstyle`]: `str(p)`. This is also what
    /// `to_string()` and `{}` give, which cannot return errors.
    pub fn str(&self) -> Result<String> {
        self.to_text(default_printstyle())
    }

    /// `format(p, spec)`, where `spec` is `"ascii"`, `"unicode"`, or empty for the default style.
    pub fn format(&self, spec: &str) -> Result<String> {
        if spec.is_empty() {
            return self.str();
        }
        let Some(style) = PrintStyle::from_name(spec) else {
            bail!(
                Value,
                "Unsupported format string '{spec}' passed to <class 'numpy.polynomial.{}.{}'>\
                 .__format__. Valid options are 'ascii' and 'unicode'",
                B::MODULE,
                B::CLASS_NAME
            );
        };
        self.to_text(style)
    }

    /// The series as a sum of terms: `format(p, "ascii")` or `format(p, "unicode")`.
    ///
    /// Terms move to the next line where the print option `linewidth` is reached.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// use rustynumpy_polynomial::series::{PrintStyle, SeriesOpts};
    /// let opts = SeriesOpts { domain: Some([0, 1].into()), ..Default::default() };
    /// let p = Polynomial::new_with([1.0, 0.5, -2.0], &opts)?;
    /// let text = "1.0 + 0.5 (-1.0 + 2.0x) - 2.0 (-1.0 + 2.0x)**2";
    /// assert_eq!(p.to_text(PrintStyle::Ascii)?, text);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn to_text(&self, style: PrintStyle) -> Result<String> {
        let width = get_printoptions()?.linewidth.max(1) as usize;
        let mut out = Coefficient::new(&self.coef, 0)?.number(false)?;
        let (mut arg, needs_parens) = self.argument(|v| format_float(v))?;
        if needs_parens {
            arg = format!("({arg})");
        }
        let length = |text: &str| text.chars().count();
        let last_line = |text: &str| text.rsplit('\n').next().map_or(0, length);
        let mut line = last_line(&out);
        for i in 1..self.len() {
            let c = Coefficient::new(&self.coef, i)?;
            let (sign, value) = match c.signed() {
                Ok(signed) => signed,
                // Objects that are no numbers, and Python's complex numbers, have no sign.
                Err(e) if e.is_type_error() => ('+', c.text()?),
                Err(e) => return Err(e),
            };
            let next = format!("{value}{}", term::<B>(style, i, &arg));
            // With a space before and after the sign, and the sign of the term after this one.
            let more = if i + 1 < self.len() { 2 } else { 0 };
            let is_full = line + 3 + length(&next) + more >= width;
            out.push(' ');
            out.push(sign);
            out.push(if is_full { '\n' } else { ' ' });
            out.push_str(&next);
            line = match (next.contains('\n'), is_full) {
                (true, _) => last_line(&next),
                (false, true) => length(&next),
                (false, false) => line + 3 + length(&next),
            };
        }
        Ok(out)
    }

    /// The series as a call of its constructor: `repr(p)`.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// let text = "Polynomial([0., 1.], domain=[-1.,  1.], window=[-1.,  1.], symbol='x')";
    /// assert_eq!(Polynomial::new([0, 1])?.repr()?, text);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn repr(&self) -> Result<String> {
        // What is between the parentheses of `array(...)`.
        let inner = |a: &NdArray| -> Result<String> {
            let text = array_repr(a)?;
            let count = text.chars().count().saturating_sub(7);
            Ok(text.chars().skip(6).take(count).collect())
        };
        Ok(format!(
            "{}({}, domain={}, window={}, symbol='{}')",
            B::CLASS_NAME,
            inner(&self.coef)?,
            inner(&self.domain)?,
            inner(&self.window)?,
            self.symbol()
        ))
    }

    /// The series as a formula in LaTeX, which notebooks show: `p._repr_latex_()`.
    ///
    /// ```
    /// use rustynumpy_polynomial::polynomial::Polynomial;
    /// let p = Polynomial::new([1, 0, 3])?;
    /// let zero = r"\color{LightGray}{ + \text{0.0}\,x}";
    /// let text = format!(r"$x \mapsto \text{{1.0}}{zero} + \text{{3.0}}\,x^{{2}}$");
    /// assert_eq!(p.repr_latex()?, text);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn repr_latex(&self) -> Result<String> {
        let (arg, needs_parens) = self.argument(|v| Ok(latex_scalar(format_float(v)?)))?;
        let mut body = String::new();
        for i in 0..self.len() {
            let c = Coefficient::new(&self.coef, i)?;
            let mut part = if i == 0 {
                latex_scalar(c.number(false)?)
            } else if !c.is_real() {
                format!(" + ({})", latex_scalar(c.number(false)?))
            } else {
                let (sign, value) = c.signed()?;
                format!(" {sign} {}", latex_scalar(value))
            };
            if let Some(term) = latex_term::<B>(i, &arg, needs_parens) {
                part = format!(r"{part}\,{term}");
            }
            if number::equals(&c.value, 0)? {
                part = format!(r"\color{{LightGray}}{{{part}}}");
            }
            body.push_str(&part);
        }
        if body.is_empty() {
            body.push('0');
        }
        Ok(format!(r"${} \mapsto {body}$", self.symbol()))
    }
}

/// [`Series::str`]. An error, of the text of an object for example, becomes part of the text.
impl<B: Basis> fmt::Display for Series<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.str() {
            Ok(text) => f.pad(&text),
            Err(e) => write!(f, "<unprintable: {e}>"),
        }
    }
}
