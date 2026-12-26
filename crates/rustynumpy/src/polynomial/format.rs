//! Polynomials as text.

use super::polyutils::format_float;
use super::rules::Rules;
use crate::{Array, ArrayView};
use rustynumpy_core::Result;
use rustynumpy_core::format::arrayprint::print_options;
use std::sync::atomic::{AtomicBool, Ordering};

/// The two ways to print a polynomial.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PrintStyle {
    /// `'ascii'`: `1.0 + 2.0 x + 3.0 x**2`
    Ascii,
    /// `'unicode'`: `1.0 + 2.0·x + 3.0·x²`
    Unicode,
}

/// Many fonts of Windows terminals do not have the characters.
static USE_UNICODE: AtomicBool = AtomicBool::new(!cfg!(windows));

/// `np.polynomial.set_default_printstyle(style)`: how `{}` prints polynomials, in the whole
/// program. This is `Unicode` in the beginning, except on Windows.
///
/// ```
/// # use rustynumpy as np;
/// use np::polynomial::{Polynomial, PrintStyle};
/// np::polynomial::set_default_printstyle(PrintStyle::Ascii);
/// let p = Polynomial::new([1, 2, 3], ())?;
/// assert_eq!(p.to_string(), "1.0 + 2.0 x + 3.0 x**2");
/// # Ok::<(), np::Error>(())
/// ```
pub fn set_default_printstyle(style: PrintStyle) {
    USE_UNICODE.store(style == PrintStyle::Unicode, Ordering::Relaxed);
}

pub(super) fn default_style() -> PrintStyle {
    match USE_UNICODE.load(Ordering::Relaxed) {
        true => PrintStyle::Unicode,
        false => PrintStyle::Ascii,
    }
}

/// A number with other characters for the digits from 0 to 9.
fn digits(number: usize, digits: [char; 10]) -> String {
    let decimal = number.to_string();
    let values = decimal.chars().filter_map(|c| c.to_digit(10));
    values.map(|value| digits[value as usize]).collect()
}

const SUPERSCRIPT: [char; 10] = ['⁰', '¹', '²', '³', '⁴', '⁵', '⁶', '⁷', '⁸', '⁹'];
const SUBSCRIPT: [char; 10] = ['₀', '₁', '₂', '₃', '₄', '₅', '₆', '₇', '₈', '₉'];

/// The polynomial of the basis with this degree, with the sign for a product before it.
fn term<B: Rules>(degree: usize, argument: &str, style: PrintStyle) -> String {
    match (style, B::LETTER) {
        (PrintStyle::Unicode, Some(letter)) => {
            format!("·{letter}{}({argument})", digits(degree, SUBSCRIPT))
        }
        (PrintStyle::Ascii, Some(letter)) => format!(" {letter}_{degree}({argument})"),
        (PrintStyle::Unicode, None) if degree == 1 => format!("·{argument}"),
        (PrintStyle::Unicode, None) => format!("·{argument}{}", digits(degree, SUPERSCRIPT)),
        (PrintStyle::Ascii, None) if degree == 1 => format!(" {argument}"),
        (PrintStyle::Ascii, None) => format!(" {argument}**{degree}"),
    }
}

/// `off + scl * symbol`
fn argument(off: &Array, scl: &Array, symbol: &str) -> Result<String> {
    let number = |x: &Array| format_float(x, false);
    Ok(match (*off == 0, *scl == 1) {
        (true, true) => symbol.to_owned(),
        (false, true) => format!("({} + {symbol})", number(off)?),
        (true, false) => format!("({}{symbol})", number(scl)?),
        (false, false) => format!("({} + {}{symbol})", number(off)?, number(scl)?),
    })
}

/// The sum with all coefficients, in lines that are not too long.
pub(super) fn series<B: Rules>(
    coef: &ArrayView<'_>,
    off: &Array,
    scl: &Array,
    symbol: &str,
    style: PrintStyle,
) -> Result<String> {
    let linewidth = print_options().linewidth.max(1) as usize;
    let argument = argument(off, scl, symbol)?;
    let mut text = format_float(coef.get(0)?, false)?;
    let mut line_len = text.chars().count();
    for (degree, c) in coef.rows()?.enumerate().skip(1) {
        let is_positive = c.greater_equal(0).truth()?;
        let (sign, number) = match is_positive {
            true => ('+', format_float(c, true)?),
            false => ('-', format_float(-c, true)?),
        };
        let rest = format!("{number}{}", term::<B>(degree, &argument, style));
        // The sign, a space on each side, and if there comes another term, the next sign.
        let is_last = degree + 1 == coef.size();
        let len = rest.chars().count() + 2;
        if line_len + 1 + len + if is_last { 0 } else { 2 } >= linewidth {
            text += &format!(" {sign}\n{rest}");
            line_len = len - 2;
        } else {
            text += &format!(" {sign} {rest}");
            line_len += len + 1;
        }
    }
    Ok(text)
}

/// What `repr` in Python has between the parentheses of `array(...)`.
pub(crate) fn between_parentheses(array: &ArrayView<'_>) -> String {
    let text = format!("{array:?}");
    let text = text.strip_prefix("array(").unwrap_or(&text);
    text.strip_suffix(')').unwrap_or(text).to_owned()
}
