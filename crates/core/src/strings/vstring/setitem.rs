//! Storing single values in `StringDType` elements (`stringdtype_setitem` in
//! `stringdtype/dtype.c`).
//!
//! Every value but a text becomes `str(value)`, unless the dtype forbids it. What equals the
//! missing-value object becomes a missing element.

use super::{Element, set};
use crate::cast::strings::{check_utf8_chars, decode_utf8};
use crate::dtype::{DType, NaKind, NaObject};
use crate::error::{Error, Result};
use crate::object::runtime;
use crate::operand::WeakScalar;
use crate::printing::scalar_str;
use crate::pytext;
use crate::scalar::Scalar;

impl NaObject {
    /// Is the missing-value object a `float` NaN? Other objects that behave like NaN
    /// (`pandas.NA`) have names of their own.
    pub(crate) fn is_float_nan(&self) -> bool {
        self.kind == NaKind::Nan && self.name == "nan"
    }

    /// Does a value stand for a missing element (`na_eq_cmp`)?
    fn matches(&self, value: &Scalar) -> bool {
        if let (NaKind::Str(na), Scalar::Str(text)) = (&self.kind, value) {
            return na.chars().map(u32::from).eq(text.iter().copied());
        }
        // Of NumPy's scalars, only `float64` is a Python `float`.
        if let Scalar::F64(v) = value
            && v.is_nan()
            && self.is_float_nan()
        {
            return true;
        }
        runtime().equals_metadata(&self.object, value)
    }
}

/// `element[()] = value` for Python's `bool`, `float`, `complex`, `str` and `bytes`, and for
/// NumPy scalars, which are `typed`. NumPy converts `bytes_` and `void` scalars with a cast
/// instead.
///
/// # Safety
/// `dst` must hold an initialised element of `dtype`, which is a `StringDType`.
pub(crate) unsafe fn set_scalar(
    dtype: &DType,
    value: &Scalar,
    typed: bool,
    dst: *mut u8,
) -> Result<()> {
    let params = dtype.vstring_params();
    let is_missing = match (value, &params.na) {
        (Scalar::VString(text), _) => text.is_none(),
        (_, Some(na)) => na.matches(value),
        _ => false,
    };
    if is_missing {
        // SAFETY: guaranteed by the caller.
        unsafe { set(dst, None) };
        return Ok(());
    }
    if let Scalar::VString(Some(text)) = value {
        // SAFETY: as above.
        unsafe { set(dst, Some(text)) };
        return Ok(());
    }
    if let Scalar::Str(text) = value {
        check_utf8_chars(text)?;
        let text: String = text.iter().filter_map(|&c| char::from_u32(c)).collect();
        // SAFETY: as above.
        unsafe { set(dst, Some(&text)) };
        return Ok(());
    }
    // SAFETY: as above.
    unsafe {
        set_text(dtype, dst, || {
            Ok(match value {
                Scalar::Bytes(bytes) => decode_utf8(bytes)?.to_owned(),
                Scalar::F64(v) if !typed => pytext::repr_f64(*v),
                Scalar::C128(v) if !typed => pytext::repr_complex(v.re, v.im),
                value => scalar_str(value)?,
            })
        })
    }
}

/// `element[()] = number` for a Python number.
///
/// # Safety
/// As for [`set_scalar`].
pub(crate) unsafe fn set_number(dtype: &DType, value: &WeakScalar, dst: *mut u8) -> Result<()> {
    let small = match value {
        WeakScalar::Float(v) => Some(Scalar::F64(*v)),
        WeakScalar::Complex(v) => Some(Scalar::C128(*v)),
        WeakScalar::Int(v) => v.as_i64().map(Scalar::I64).or_else(|| v.as_u64().map(Scalar::U64)),
    };
    // SAFETY: guaranteed by the caller.
    unsafe {
        match (small, value) {
            (Some(value), _) => set_scalar(dtype, &value, false, dst),
            (None, WeakScalar::Int(v)) => {
                let text = v.to_string();
                // The only objects with this name that are no text are equal integers.
                let na = dtype.vstring_params().na.as_ref();
                if na.is_some_and(|na| na.kind == NaKind::Other && na.name == text) {
                    set(dst, None);
                    return Ok(());
                }
                set_text(dtype, dst, || Ok(text))
            }
            _ => unreachable!("floats are scalars"),
        }
    }
}

/// Store the `str()` of a value that is no text and not the missing-value object.
///
/// # Safety
/// As for [`set_scalar`].
pub(crate) unsafe fn set_text(
    dtype: &DType,
    dst: *mut u8,
    text: impl FnOnce() -> Result<String>,
) -> Result<()> {
    if dtype.vstring_params().no_coerce {
        return Err(Error::value(
            "StringDType only allows string data when string coercion is disabled.",
        ));
    }
    let element = Element::new(Some(&text()?));
    // SAFETY: guaranteed by the caller.
    unsafe { element.store(dst) };
    Ok(())
}
