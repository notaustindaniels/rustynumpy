//! `str`, `repr` and `format` of scalars (`*type_repr`, `*type_str` and `gentype_format` in
//! `_core/src/multiarray/scalartypes.c.src`), and the functions that write the digits of floats
//! (`dragon4_scientific`, `dragon4_positional`, `format_longfloat` in `multiarraymodule.c`).
//!
//! The text of numbers, dates and times is made by the core crate. This file tells it which old
//! version of NumPy to imitate.

use std::sync::{Arc, OnceLock};

use pyo3::exceptions::{PyRuntimeError, PySystemError, PyTypeError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyComplex, PyDict, PyString};
use rustynumpy_core::printing::{
    self, Legacy, PrintOptions, scalar_repr, scalar_str, scalar_text_at,
};
use rustynumpy_core::scalar::Scalar;
use rustynumpy_math::dragon4::{
    CutoffMode, DigitMode, Options, TooLarge, TrimMode, try_positional, try_scientific,
};

use super::layout::{Bool, Double, Float, Half, LongDouble, Void, value_of};
use super::{buffer, layout, number_of, types};
use crate::runtime::args::{any, int, number, required, unicode};
use crate::runtime::objects::type_name;
use crate::runtime::{Args, Object, OrCore, OrRaise, Slot, imports, slot};
use crate::{parse_args, parse_tuple};

// ---------------------------------------------------------------------------------------------
// the legacy mode

/// Which version of NumPy to print like (`get_legacy_print_mode`): the entry `legacy` of a context
/// variable.
pub fn legacy(py: Python<'_>) -> PyResult<Legacy> {
    let variable = imports::FORMAT_OPTIONS.get(py)?;
    let mut options = std::ptr::null_mut();
    // SAFETY: a context variable; the call sets an exception or gives a new reference or null.
    let options = unsafe {
        if ffi::PyContextVar_Get(variable.as_ptr(), std::ptr::null_mut(), &mut options) < 0 {
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr_or_opt(py, options)
    };
    let internal =
        |what: &str| PySystemError::new_err(format!("NumPy internal error: unable to get {what}"));
    let options = options.ok_or_else(|| internal("format_options context variable"))?;
    let mode = options.cast::<PyDict>()?.get_item(pyo3::intern!(py, "legacy"))?;
    let mode: isize = mode.ok_or_else(|| internal("legacy print mode"))?.extract()?;
    Ok(match mode {
        ..=113 => Legacy::V1_13,
        114..=121 => Legacy::V1_21,
        122..=125 => Legacy::V1_25,
        126..=201 => Legacy::V2_1,
        202 => Legacy::V2_2,
        _ => Legacy::Off,
    })
}

/// Make the core crate look at the context variable. It only prints scalars for this one, for which
/// the other options do not matter.
pub fn install() {
    printing::set_provider(Some(|| {
        static KNOWN: [OnceLock<Arc<PrintOptions>>; 6] = [const { OnceLock::new() }; 6];
        let legacy = Python::attach(legacy).or_core()?;
        let make = || Arc::new(PrintOptions { legacy, ..PrintOptions::default() });
        Ok(KNOWN[legacy as usize].get_or_init(make).clone())
    }));
}

// ---------------------------------------------------------------------------------------------
// str and repr

/// The value of a number, a date or a time for the core crate.
fn value(slf: &Object<'_>) -> PyResult<Scalar> {
    use rustynumpy_core::dtype::TypeNum;
    if let Some((num, value, meta)) = layout::datetime_of(slf) {
        return Ok(match num {
            TypeNum::DateTime => Scalar::DateTime(value, meta),
            _ => Scalar::TimeDelta(value, meta),
        });
    }
    let number = number_of(slf).map(|num| {
        let at = buffer::address(slf)?;
        // SAFETY: the value of a scalar of this type.
        PyResult::Ok(unsafe { Scalar::read_number(num, at) })
    });
    match number.transpose()?.flatten() {
        Some(number) => Ok(number),
        None => Err(PyTypeError::new_err(format!("'{}' is not a number", type_name(slf)))),
    }
}

/// `str` or `repr` of everything that has no text of its own.
fn text<'py>(slf: &Object<'py>, is_repr: bool) -> PyResult<Object<'py>> {
    let py = slf.py();
    let number = number_of(slf).filter(|num| num.is_number() || num.is_bool());
    let text = match number {
        Some(num) => {
            let legacy = legacy(py)?;
            // SAFETY: the value of a scalar of this type.
            unsafe { scalar_text_at(num, buffer::address(slf)?, is_repr, legacy) }
        }
        None if is_repr => scalar_repr(&value(slf)?).or_raise()?,
        None => scalar_str(&value(slf)?).or_raise()?,
    };
    Ok(PyString::new(py, &text).into_any())
}

fn str<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    text(slf, false)
}

fn repr<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    text(slf, true)
}

/// `repr` of an integer: subclasses show their own name.
fn repr_integer<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    if types::number_of(&slf.get_type()).is_some() || legacy(py)? <= Legacy::V1_25 {
        return repr(slf);
    }
    let text = text(slf, false)?;
    let text = text.cast::<PyString>()?.to_str()?;
    Ok(PyString::new(py, &format!("{}({text})", type_name(slf))).into_any())
}

/// `name(text)`, or only the text if that is how an old version of NumPy does it.
fn named<'py>(name: &str, text: Object<'py>) -> PyResult<Object<'py>> {
    let py = text.py();
    match legacy(py)? <= Legacy::V1_25 {
        true => Ok(text),
        // The text can have surrogates, which a Rust string cannot.
        false => PyString::new(py, "np.{}({})").call_method1("format", (name, text)),
    }
}

/// The bytes without zeros at the end.
fn stripped_bytes<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let bytes = slf.cast::<PyBytes>()?.as_bytes();
    let end = bytes.iter().rposition(|&b| b != 0).map_or(0, |last| last + 1);
    Ok(PyBytes::new(slf.py(), &bytes[..end]).into_any())
}

/// The text without zeros at the end.
fn stripped_text<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let raw = slf.as_ptr();
    let mut end = slf.len()? as isize;
    // SAFETY: a string, and places in it; the second call returns a new reference or sets an
    // exception.
    unsafe {
        while end > 0 && ffi::PyUnicode_ReadChar(raw, end - 1) == 0 {
            end -= 1;
        }
        let kind = ffi::PyUnicode_KIND(raw);
        let data = ffi::PyUnicode_DATA(raw);
        // Unlike a slice, this never is the object itself.
        let made = ffi::PyUnicode_FromKindAndData(kind as i32, data, end);
        Bound::from_owned_ptr_or_err(py, made)
    }
}

/// The bytes of a `numpy.void` in hexadecimal.
fn hexadecimal(void: &Void) -> String {
    let element = void.element();
    let bytes = match element.itemsize() {
        0 => &[],
        // SAFETY: the bytes of the element.
        size => unsafe { std::slice::from_raw_parts(element.data_ptr(), size) },
    };
    bytes.iter().map(|b| format!("\\x{b:02X}")).collect()
}

fn text_of_void<'py>(slf: &Object<'py>, is_repr: bool) -> PyResult<Object<'py>> {
    let py = slf.py();
    let Some(void) = Void::of(slf) else {
        unreachable!("the slot of this type");
    };
    if void.element().dtype().has_fields() {
        return imports::VOID_SCALAR_TO_STRING.get(py)?.call1((slf, is_repr));
    }
    let hex = hexadecimal(void);
    let text = match is_repr {
        false => format!("b'{hex}'"),
        true if legacy(py)? <= Legacy::V1_25 => format!("void(b'{hex}')"),
        true => format!("np.void(b'{hex}')"),
    };
    Ok(PyString::new(py, &text).into_any())
}

/// Slots of floats, complex numbers, dates, times and `numpy.bool`.
pub(super) static SLOTS: &[Slot] = &[slot::tp_str(str), slot::tp_repr(repr)];
pub(super) static INTEGER: &[Slot] = &[slot::tp_str(str), slot::tp_repr(repr_integer)];
pub(super) static BYTES: &[Slot] = &[
    slot::tp_str(|slf| Ok(stripped_bytes(slf)?.str()?.into_any())),
    slot::tp_repr(|slf| named("bytes_", stripped_bytes(slf)?.repr()?.into_any())),
];
pub(super) static STR: &[Slot] = &[
    slot::tp_str(stripped_text),
    slot::tp_repr(|slf| named("str_", stripped_text(slf)?.repr()?.into_any())),
];
pub(super) static VOID: &[Slot] =
    &[slot::tp_str(|slf| text_of_void(slf, false)), slot::tp_repr(|slf| text_of_void(slf, true))];

// ---------------------------------------------------------------------------------------------
// format

/// `__format__(spec, /)`: numbers are formatted by the Python type that is closest, everything
/// else as text.
pub(super) fn format<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"U:__format__", spec: unicode());
    let py = slf.py();
    let is = |class: &'static crate::runtime::StaticType| class.is_instance(slf);
    let like = if let Some(truth) = value_of::<Bool>(slf) {
        PyBool::new(py, truth).to_owned().into_any()
    } else if is(&types::INTEGER) && !is(&types::TIMEDELTA64) {
        // SAFETY: a valid object; the call returns a new reference or sets an exception.
        unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Long(slf.as_ptr()))? }
    } else if is(&types::FLOATING) {
        // SAFETY: as above.
        unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyNumber_Float(slf.as_ptr()))? }
    } else if is(&types::COMPLEXFLOATING) {
        match value(slf)? {
            Scalar::C64(z) => PyComplex::from_doubles(py, z.re.into(), z.im.into()).into_any(),
            Scalar::C128(z) | Scalar::CLongDouble(z) => {
                PyComplex::from_doubles(py, z.re, z.im).into_any()
            }
            _ => slf.str()?.into_any(),
        }
    } else {
        slf.str()?.into_any()
    };
    let spec = spec.map_or(std::ptr::null_mut(), |spec| spec.as_ptr());
    // SAFETY: valid objects; the call returns a new reference or sets an exception.
    unsafe {
        let made = ffi::PyObject_Format(like.as_ptr(), spec);
        Bound::from_owned_ptr_or_err(py, made)
    }
}

// ---------------------------------------------------------------------------------------------
// digits

/// The digits of a float, as many as its own type needs. What is no NumPy scalar becomes a `float`
/// (`Dragon4_Positional`, `Dragon4_Scientific`).
fn digits<'py>(x: &Object<'py>, scientific: bool, options: &Options) -> PyResult<Object<'py>> {
    macro_rules! write {
        ($value:expr) => {
            match scientific {
                true => try_scientific($value, options),
                false => try_positional($value, options),
            }
        };
    }
    let text: Result<String, TooLarge> = if let Some(value) = value_of::<Half>(x) {
        write!(value)
    } else if let Some(value) = value_of::<Float>(x) {
        write!(value)
    } else if let Some(value) = value_of::<Double>(x) {
        write!(value)
    } else if let Some(value) = value_of::<LongDouble>(x) {
        write!(value)
    } else {
        write!(x.extract::<f64>()?)
    };
    let text = text.map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    Ok(PyString::new(x.py(), &text).into_any())
}

/// What happens to zeros at the end (`trimmode_converter`).
fn trim_mode(object: &Object<'_>) -> PyResult<TrimMode> {
    if let Ok(text) = object.cast::<PyString>()
        && text.len()? == 1
    {
        match text.to_str()? {
            "k" => return Ok(TrimMode::None),
            "." => return Ok(TrimMode::Zeros),
            "0" => return Ok(TrimMode::LeaveOneZero),
            "-" => return Ok(TrimMode::DptZeros),
            _ => {}
        }
    }
    let text = crate::runtime::text::lossy(&object.str()?);
    Err(PyTypeError::new_err(format!(
        "if supplied, trim must be 'k', '.', '0' or '-' found `{text:>100}`"
    )))
}

fn digit_mode(unique: i32, precision: i32) -> PyResult<DigitMode> {
    match unique {
        0 if precision < 0 => {
            Err(PyTypeError::new_err("in non-unique mode `precision` must be supplied"))
        }
        0 => Ok(DigitMode::Exact),
        _ => Ok(DigitMode::Unique),
    }
}

/// `numpy._core.multiarray.dragon4_scientific`. For numbers, -1 means that they are not given.
pub(crate) fn dragon4_scientific<'a, 'py>(
    _: &'a Object<'py>,
    args: Args<'a, 'py>,
) -> PyResult<Object<'py>> {
    parse_args!(args, "dragon4_scientific",
        x: "x" => any,
        precision: "|precision" => int; -1,
        unique: "|unique" => int; 1,
        sign: "|sign" => int; 0,
        trim: "|trim" => trim_mode; TrimMode::None,
        pad_left: "|pad_left" => int; -1,
        exp_digits: "|exp_digits" => int; -1,
        min_digits: "|min_digits" => int; -1,
    );
    let options = Options {
        digit_mode: digit_mode(unique, precision)?,
        cutoff_mode: CutoffMode::TotalLength,
        precision,
        min_digits,
        sign: sign != 0,
        trim,
        pad_left,
        pad_right: -1,
        exp_digits,
    };
    digits(x, true, &options)
}

/// `numpy._core.multiarray.dragon4_positional`
pub(crate) fn dragon4_positional<'a, 'py>(
    _: &'a Object<'py>,
    args: Args<'a, 'py>,
) -> PyResult<Object<'py>> {
    parse_args!(args, "dragon4_positional",
        x: "x" => any,
        precision: "|precision" => int; -1,
        unique: "|unique" => int; 1,
        fractional: "|fractional" => int; 0,
        sign: "|sign" => int; 0,
        trim: "|trim" => trim_mode; TrimMode::None,
        pad_left: "|pad_left" => int; -1,
        pad_right: "|pad_right" => int; -1,
        min_digits: "|min_digits" => int; -1,
    );
    let options = Options {
        digit_mode: digit_mode(unique, precision)?,
        cutoff_mode: match fractional {
            0 => CutoffMode::TotalLength,
            _ => CutoffMode::FractionLength,
        },
        precision,
        min_digits,
        sign: sign != 0,
        trim,
        pad_left,
        pad_right,
        exp_digits: -1,
    };
    digits(x, false, &options)
}

/// `numpy._core.multiarray.format_longfloat(x, precision)`
pub(crate) fn format_longfloat<'py>(
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OI:format_longfloat", [c"x", c"precision"],
        x: required(), precision: number(0u32));
    if value_of::<LongDouble>(&x).is_none() {
        return Err(PyTypeError::new_err("not a longfloat"));
    }
    let options = Options {
        digit_mode: DigitMode::Unique,
        cutoff_mode: CutoffMode::TotalLength,
        precision: precision as i32,
        min_digits: -1,
        sign: false,
        trim: TrimMode::LeaveOneZero,
        pad_left: -1,
        pad_right: -1,
        exp_digits: -1,
    };
    digits(&x, true, &options)
}
