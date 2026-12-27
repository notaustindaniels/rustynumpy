//! Number formatting (`dragon4.c`, `multiarraymodule.c`).

use crate::prelude::*;
use crate::scalar::{typenum_of, value};
use crate::support::convert::{python_int_arg, text_len};
use pyo3::exceptions::{PyRuntimeError, PyTypeError};
use rustynumpy_core::format::dragon4::{self, CutoffMode, DigitMode, Dragon4Options, TrimMode};
use rustynumpy_core::format::error::{Error as FormatError, ErrorKind as FormatErrorKind};
use rustynumpy_core::math::f16;

/// The floating point types, whose own precision decides which digits are unique.
/// Other real numbers are converted to `float64`, without the help of `float`.
enum Float {
    Half(f16),
    Single(f32),
    Double(f64),
    Extended(rustynumpy_core::math::LongDouble),
}

impl Float {
    fn new(obj: &Obj<'_>) -> PyResult<Float> {
        // SAFETY: the types belong to the type numbers.
        unsafe {
            Ok(match typenum_of(obj) {
                Some(TypeNum::Half) => Float::Half(value(obj)),
                Some(TypeNum::Float) => Float::Single(value(obj)),
                Some(TypeNum::LongDouble) => Float::Extended(value(obj)),
                Some(TypeNum::Double) => Float::Double(value(obj)),
                _ => Float::Double(obj.extract()?),
            })
        }
    }
}

fn text(py: Python<'_>, result: Result<String, FormatError>) -> PyResult<Obj<'_>> {
    match result {
        Ok(text) => Ok(PyString::new(py, &text).into_any()),
        Err(err) => Err(match err.kind() {
            FormatErrorKind::TypeError => PyTypeError::new_err(err.message().to_string()),
            _ => PyRuntimeError::new_err(err.message().to_string()),
        }),
    }
}

fn positional(obj: &Obj<'_>, options: &Dragon4Options) -> PyResult<Result<String, FormatError>> {
    Ok(match Float::new(obj)? {
        Float::Half(x) => dragon4::dragon4_positional(x, options),
        Float::Single(x) => dragon4::dragon4_positional(x, options),
        Float::Double(x) => dragon4::dragon4_positional(x, options),
        Float::Extended(x) => dragon4::dragon4_positional(x, options),
    })
}

fn scientific(obj: &Obj<'_>, options: &Dragon4Options) -> PyResult<Result<String, FormatError>> {
    Ok(match Float::new(obj)? {
        Float::Half(x) => dragon4::dragon4_scientific(x, options),
        Float::Single(x) => dragon4::dragon4_scientific(x, options),
        Float::Double(x) => dragon4::dragon4_scientific(x, options),
        Float::Extended(x) => dragon4::dragon4_scientific(x, options),
    })
}

fn int_or(obj: Option<&Obj<'_>>, default: i32) -> PyResult<i32> {
    obj.map_or(Ok(default), python_int_arg)
}

/// `trimmode_converter`
fn trim_arg(obj: Option<&Obj<'_>>) -> PyResult<TrimMode> {
    let Some(obj) = obj else {
        return Ok(TrimMode::None);
    };
    if let Ok(text) = obj.cast::<PyString>()
        && text_len(text) == Some(1)
        && let Some(mode) = text.to_str()?.chars().next().and_then(TrimMode::from_char)
    {
        return Ok(mode);
    }
    // NumPy probably wanted to limit the length.
    Err(PyTypeError::new_err(format!(
        "if supplied, trim must be 'k', '.', '0' or '-' found `{:>100}`",
        obj.str()?.to_string_lossy()
    )))
}

fn digit_mode(unique: i32, precision: i32) -> PyResult<DigitMode> {
    if unique != 0 {
        return Ok(DigitMode::Unique);
    }
    if precision < 0 {
        return Err(PyTypeError::new_err(
            "in non-unique mode `precision` must be supplied",
        ));
    }
    Ok(DigitMode::Exact)
}

pub fn dragon4_positional<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (
        [x],
        [
            precision,
            unique,
            fractional,
            sign,
            trim,
            pad_left,
            pad_right,
            min_digits,
        ],
    ) = args.parse_required(
        "dragon4_positional",
        ["x"],
        [
            "|precision",
            "|unique",
            "|fractional",
            "|sign",
            "|trim",
            "|pad_left",
            "|pad_right",
            "|min_digits",
        ],
    )?;
    let precision = int_or(precision, -1)?;
    let unique = int_or(unique, 1)?;
    let fractional = int_or(fractional, 0)? != 0;
    let options = Dragon4Options {
        precision,
        sign: int_or(sign, 0)? != 0,
        trim: trim_arg(trim)?,
        pad_left: int_or(pad_left, -1)?,
        pad_right: int_or(pad_right, -1)?,
        min_digits: int_or(min_digits, -1)?,
        exp_digits: -1,
        digit_mode: digit_mode(unique, precision)?,
        cutoff_mode: if fractional {
            CutoffMode::FractionLength
        } else {
            CutoffMode::TotalLength
        },
    };
    text(py, positional(x, &options)?)
}

pub fn dragon4_scientific<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (
        [x],
        [
            precision,
            unique,
            sign,
            trim,
            pad_left,
            exp_digits,
            min_digits,
        ],
    ) = args.parse_required(
        "dragon4_scientific",
        ["x"],
        [
            "|precision",
            "|unique",
            "|sign",
            "|trim",
            "|pad_left",
            "|exp_digits",
            "|min_digits",
        ],
    )?;
    let precision = int_or(precision, -1)?;
    let unique = int_or(unique, 1)?;
    let options = Dragon4Options {
        precision,
        sign: int_or(sign, 0)? != 0,
        trim: trim_arg(trim)?,
        pad_left: int_or(pad_left, -1)?,
        exp_digits: int_or(exp_digits, -1)?,
        min_digits: int_or(min_digits, -1)?,
        pad_right: -1,
        digit_mode: digit_mode(unique, precision)?,
        cutoff_mode: CutoffMode::TotalLength,
    };
    text(py, scientific(x, &options)?)
}

pub fn format_longfloat<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (x, precision) = args.parse_c_with(
        "format_longfloat",
        ["x", "precision"],
        [],
        |[x, precision], []| {
            let (x, precision) = (x?, precision?);
            // SAFETY: returns -1 with an exception set if it fails.
            let precision = unsafe { ffi::PyLong_AsUnsignedLongMask(precision.as_ptr()) };
            match PyErr::take(py) {
                Some(err) => Err(err),
                None => Ok((x, precision as u32 as i32)),
            }
        },
    )?;
    if typenum_of(x) != Some(TypeNum::LongDouble) {
        return Err(PyTypeError::new_err("not a longfloat"));
    }
    // SAFETY: the type was just checked.
    text(
        py,
        rustynumpy_core::format::scalar::format_longfloat(
            unsafe { value::<rustynumpy_core::math::LongDouble>(x) },
            precision,
        ),
    )
}
