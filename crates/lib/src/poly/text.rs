//! The text forms of [`Poly1d`].

use std::fmt;

use rustynumpy_core::dtype_ops::truth_value;
use rustynumpy_core::printing::{array_repr, scalar_format};
use rustynumpy_core::{NdArray, Result, Scalar, ufuncs};

use super::Poly1d;
use crate::type_check::iscomplex;

/// Write a text, or what went wrong with it, because the traits for that must not fail.
pub(crate) fn write_or_error(f: &mut fmt::Formatter<'_>, text: Result<String>) -> fmt::Result {
    match text {
        Ok(text) => f.pad(&text),
        Err(e) => write!(f, "<unprintable: {e}>"),
    }
}

/// Lines are broken before this width.
const WRAP: usize = 70;

/// `fmt_float`: a number with four significant digits.
fn number(v: &NdArray) -> Result<String> {
    let v = match v.to_scalar()? {
        // `real` makes a NumPy string of it, which the message names.
        Scalar::VString(Some(text)) => Scalar::Str(text.chars().map(u32::from).collect()),
        v => v,
    };
    let text = scalar_format(&v, ".4g")?;
    Ok(text.strip_suffix(".0000").map_or_else(|| text.clone(), str::to_owned))
}

fn coefficient(c: &NdArray) -> Result<String> {
    if !truth_value(&iscomplex(c)?)? {
        return number(&c.real()?);
    }
    let (re, im) = (c.real()?, number(&c.imag()?)?);
    if truth_value(&re.eq(0)?)? {
        return Ok(format!("{im}j"));
    }
    Ok(format!("({} + {im}j)", number(&re)?))
}

/// The polynomial in a line, with powers like `x**2`.
fn line(p: &Poly1d) -> Result<String> {
    let nonzero = ufuncs::LOGICAL_OR.accumulate(&p.coeffs().ne(0)?, 0)?;
    let coeffs = p.coeffs().i(&nonzero)?;
    let mut out = "0".to_owned();
    for k in 0..coeffs.size() {
        let c = coefficient(&coeffs.i(k as isize)?)?;
        let variable = p.variable();
        let term = match coeffs.size() - 1 - k {
            0 if k == 0 => c,
            _ if c == "0" => String::new(),
            0 => c,
            1 => format!("{c} {variable}"),
            power => format!("{c} {variable}**{power}"),
        };
        if k == 0 {
            out = term;
        } else if let Some(positive) = term.strip_prefix('-') {
            out += " - ";
            out += positive;
        } else if !term.is_empty() {
            out += " + ";
            out += &term;
        }
    }
    Ok(out)
}

/// `_raise_power`: writes the powers into a line of their own above the rest.
fn raise_powers(text: &str) -> String {
    let text: Vec<char> = text.chars().collect();
    let (mut above, mut below) = (Vec::new(), Vec::new());
    let mut out = String::from(" ");
    let mut rest = &text[..];
    while let Some(at) = rest.windows(2).position(|w| w == ['*', '*']) {
        let (part, tail) = rest.split_at(at);
        let digits = tail[2..].iter().take_while(|c| c.is_ascii_digit()).count();
        let (power, tail) = tail[2..].split_at(digits);
        rest = tail;

        let width = part.len() + power.len().saturating_sub(1);
        let raised = part.len().saturating_sub(1) + power.len();
        if below.len() + width > WRAP || above.len() + raised > WRAP {
            out.extend(above.drain(..).chain(['\n']).chain(below.drain(..)).chain(['\n', ' ']));
        }
        above.resize(above.len() + part.len().saturating_sub(1), ' ');
        above.extend(power);
        let end = below.len() + width;
        below.extend(part);
        below.resize(end, ' ');
    }
    out.extend(above.into_iter().chain(['\n']).chain(below));
    out.extend(rest);
    out
}

impl Poly1d {
    /// `str(p)`: the polynomial as in a formula, with the powers in a line above it.
    pub fn to_text(&self) -> Result<String> {
        line(self).map(|text| raise_powers(&text))
    }

    /// `repr(p)`: the coefficients, as in `poly1d([1, 2, 3])`.
    pub fn repr(&self) -> Result<String> {
        let text = array_repr(&self.coeffs)?;
        // NumPy cuts off "array(" and ")", whatever the text is.
        let chars: Vec<char> = text.chars().collect();
        let inner = chars.get(6..chars.len().saturating_sub(1)).unwrap_or(&[]);
        Ok(format!("poly1d({})", inner.iter().collect::<String>()))
    }
}

/// `str(p)`. If the text of the coefficients fails, the error becomes the text; use
/// [`Poly1d::to_text`] to get it as an error.
impl fmt::Display for Poly1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.to_text())
    }
}

/// `repr(p)`, see [`Poly1d::repr`].
impl fmt::Debug for Poly1d {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_or_error(f, self.repr())
    }
}
