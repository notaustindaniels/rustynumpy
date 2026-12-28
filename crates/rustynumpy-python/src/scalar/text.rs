//! `str`, `repr` and `format` of scalars (`scalartypes.c.src`).

use super::api::{Number, number_of};
use super::{DatetimeScalarObject, VoidScalarObject, typenum_for_method, value};
use crate::datetime::convert::{to_kernel, to_pyerr};
use crate::prelude::*;
use crate::support::convert::{parsed_index, wrong_argument};
use pyo3::exceptions::*;
use pyo3::types::PyComplex;
use rustynumpy_core::datetime::{iso8601, pyfields};
use rustynumpy_core::format::scalar::*;
use rustynumpy_core::math::{c64, c128, f16};

/// The `legacy` print option (`get_legacy_print_mode`).
pub fn legacy_mode(py: Python<'_>) -> PyResult<LegacyMode> {
    let variable = imported!(py, "._core.printoptions", "format_options")?;
    let mut options = std::ptr::null_mut();
    // SAFETY: check the imported object before passing it to the context
    // API. The returned value is a new reference if present.
    let options = unsafe {
        if ffi::PyContextVar_CheckExact(variable.as_ptr()) == 0 {
            return Err(PySystemError::new_err(
                "format_options must be a ContextVar",
            ));
        }
        if ffi::PyContextVar_Get(variable.as_ptr(), std::ptr::null_mut(), &mut options) < 0 {
            return Err(PyErr::fetch(py));
        }
        Bound::from_owned_ptr_or_opt(py, options)
    };
    let options = options.ok_or_else(|| {
        PySystemError::new_err(
            "NumPy internal error: unable to get format_options context variable",
        )
    })?;
    let level = options.get_item(intern!(py, "legacy")).map_err(|_| {
        PySystemError::new_err("NumPy internal error: unable to get legacy print mode")
    })?;
    Ok(match parsed_index(&level)? {
        ..=113 => LegacyMode::V1_13,
        114..=121 => LegacyMode::V1_21,
        122..=125 => LegacyMode::V1_25,
        126..=201 => LegacyMode::V2_1,
        202 => LegacyMode::V2_2,
        203.. => LegacyMode::Off,
    })
}

fn text<'py>(py: Python<'py>, text: &str) -> Obj<'py> {
    PyString::new(py, text).into_any()
}

/// The bytes of a `void` scalar.
///
/// # Safety
/// The object must be a `void` scalar and stay unchanged while they are used.
unsafe fn void_bytes<'a>(slf: &'a Obj<'_>) -> &'a [u8] {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let void = slf.as_ptr().cast::<VoidScalarObject>();
        match (*void).ob_base.ob_size as usize {
            0 => &[],
            n => std::slice::from_raw_parts((*void).obval, n),
        }
    }
}

fn has_fields(slf: &Obj<'_>) -> PyResult<bool> {
    Ok(super::api::descr_of(slf)?.dtype().has_fields())
}

fn number_text(slf: &Obj<'_>, num: TypeNum, repr: bool, mode: LegacyMode) -> Option<String> {
    // SAFETY: the type number determines the layout.
    Some(unsafe {
        match (num, repr) {
            (TypeNum::Half, false) => float_str(value::<f16>(slf), mode),
            (TypeNum::Half, true) => float_repr(value::<f16>(slf), mode),
            (TypeNum::Float, false) => float_str(value::<f32>(slf), mode),
            (TypeNum::Float, true) => float_repr(value::<f32>(slf), mode),
            (TypeNum::LongDouble, false) => {
                float_str(value::<rustynumpy_core::math::LongDouble>(slf), mode)
            }
            (TypeNum::Double, false) => float_str(value::<f64>(slf), mode),
            (TypeNum::Double, true) => float_repr(value::<f64>(slf), mode),
            (TypeNum::LongDouble, true) => {
                longdouble_repr(value::<rustynumpy_core::math::LongDouble>(slf), mode)
            }
            (TypeNum::CFloat, false) => complex_str(value::<c64>(slf), mode),
            (TypeNum::CFloat, true) => complex_repr(value::<c64>(slf), mode),
            (TypeNum::CLongDouble, false) => {
                complex_str(value::<rustynumpy_core::math::CLongDouble>(slf), mode)
            }
            (TypeNum::CDouble, false) => complex_str(value::<c128>(slf), mode),
            (TypeNum::CDouble, true) => complex_repr(value::<c128>(slf), mode),
            (TypeNum::CLongDouble, true) => {
                clongdouble_repr(value::<rustynumpy_core::math::CLongDouble>(slf), mode)
            }
            _ => return None,
        }
    })
}

fn code_points(slf: &Obj<'_>) -> PyResult<Vec<u32>> {
    let mut len = 0;
    // SAFETY: a `str`; the copy is freed after use.
    unsafe {
        len += ffi::PyUnicode_GetLength(slf.as_ptr()) as usize;
        let copy = ffi::PyUnicode_AsUCS4Copy(slf.as_ptr());
        if copy.is_null() {
            return Err(PyErr::fetch(slf.py()));
        }
        let mut points = std::slice::from_raw_parts(copy, len).to_vec();
        ffi::PyMem_Free(copy.cast());
        points.truncate(points.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1));
        Ok(points)
    }
}

pub fn str<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let num = typenum_for_method(slf)?;
    if num.is_integer() || num.is_bool() {
        return Ok(text(py, &integer_text(slf, num)));
    }
    match num {
        TypeNum::String => Ok(text(py, &bytes_str(slf.cast::<PyBytes>()?.as_bytes()))),
        TypeNum::Unicode => {
            let points = code_points(slf)?;
            // SAFETY: valid code points, which came from a string.
            unsafe {
                let ptr = ffi::PyUnicode_FromKindAndData(
                    ffi::PyUnicode_4BYTE_KIND as _,
                    points.as_ptr().cast(),
                    points.len() as isize,
                );
                Bound::from_owned_ptr_or_err(py, ptr)
            }
        }
        TypeNum::Void if has_fields(slf)? => {
            imported!(py, "._core.arrayprint", "_void_scalar_to_string")?.call1((slf, false))
        }
        // SAFETY: a `void` scalar.
        TypeNum::Void => Ok(text(py, &void_str(unsafe { void_bytes(slf) }))),
        TypeNum::Datetime | TypeNum::Timedelta => {
            let (meta, value) = time_parts(slf);
            Ok(text(
                py,
                &match num {
                    TypeNum::Datetime => {
                        iso8601::datetime64_to_string(&meta, value).map_err(to_pyerr)?
                    }
                    _ => pyfields::timedelta64_to_string(&meta, value),
                },
            ))
        }
        num => Ok(text(
            py,
            &number_text(slf, num, false, legacy_mode(py)?).expect("all types are covered"),
        )),
    }
}

/// The unit and value of a `datetime64` or `timedelta64`.
pub fn time_parts(slf: &Obj<'_>) -> (rustynumpy_core::datetime::meta::DatetimeMetaData, i64) {
    // SAFETY: only called for these types.
    let scalar = unsafe { &*slf.as_ptr().cast::<DatetimeScalarObject>() };
    (to_kernel(scalar.obmeta), scalar.obval)
}

fn integer_text(slf: &Obj<'_>, num: TypeNum) -> String {
    match number_of(slf, num) {
        Some(Number::UInt(value)) if num == TypeNum::Bool => bool_str(value != 0).to_owned(),
        Some(Number::Int(value)) => value.to_string(),
        Some(Number::UInt(value)) => value.to_string(),
        _ => unreachable!("only called for integers"),
    }
}

pub fn repr<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let num = typenum_for_method(slf)?;
    if num == TypeNum::Void && has_fields(slf)? {
        // This looks at the legacy mode itself.
        return imported!(py, "._core.arrayprint", "_void_scalar_to_string")?.call1((slf, true));
    }
    let mode = legacy_mode(py)?;
    let old = mode <= LegacyMode::V1_25;
    Ok(text(
        py,
        &match num {
            TypeNum::Bool => bool_repr(integer_text(slf, num) == "True", mode).to_owned(),
            num if num.is_integer() => {
                let value = integer_text(slf, num);
                if old {
                    value
                } else if super::builtin_typenum(slf.get_type_ptr()).is_none() {
                    format!("{}({value})", crate::support::type_name_of(slf))
                } else {
                    let prefix = if num.is_unsigned() { "u" } else { "" };
                    format!("np.{prefix}int{}({value})", num.itemsize() * 8)
                }
            }
            TypeNum::String => bytes_repr(slf.cast::<PyBytes>()?.as_bytes(), mode),
            TypeNum::Unicode => str_repr(&code_points(slf)?, mode),
            // SAFETY: a `void` scalar.
            TypeNum::Void => void_repr(unsafe { void_bytes(slf) }, mode),
            TypeNum::Datetime | TypeNum::Timedelta => {
                let (meta, value) = time_parts(slf);
                let module = if old { "numpy" } else { "np" };
                match num {
                    TypeNum::Datetime => {
                        pyfields::datetime64_repr(&meta, value, module).map_err(to_pyerr)?
                    }
                    _ => pyfields::timedelta64_repr(&meta, value, module),
                }
            }
            num => number_text(slf, num, true, mode).expect("all types are covered"),
        },
    ))
}

/// `format(scalar, spec)`, which Python's number types do.
pub fn format<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let [spec] = args.exactly("__format__")?;
    if !spec.is_instance_of::<PyString>() {
        return Err(wrong_argument("__format__", 1, "str", spec));
    }
    let num = typenum_for_method(slf)?;
    let value = match number_of(slf, num) {
        Some(Number::UInt(value)) if num == TypeNum::Bool => {
            PyBool::new(py, value != 0).to_owned().into_any()
        }
        Some(Number::UInt(_) | Number::Int(_)) => {
            py.get_type::<pyo3::types::PyInt>().call1((slf,))?
        }
        Some(Number::Float(_)) => py.get_type::<pyo3::types::PyFloat>().call1((slf,))?,
        Some(Number::Complex(re, im)) => PyComplex::from_doubles(py, re, im).into_any(),
        None => slf.str()?.into_any(),
    };
    // SAFETY: valid objects; returns a new reference or fails.
    unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyObject_Format(value.as_ptr(), spec.as_ptr())) }
}
