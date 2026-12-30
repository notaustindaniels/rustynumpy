//! Constants of the floating point types for `np.finfo` (`multiarraymodule.c`
//! and `@NAME@_get_constant` in `arraytypes.c.src`).

use crate::array::element;
use crate::prelude::*;
use crate::scalar;
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::dtype::DTypeClass;
use rustynumpy_core::math::{Float, LongDouble as L, f16};

/// The dtype of the real part for complex dtypes, otherwise the dtype itself.
pub fn finfo_get_realdtype<'py>(arg: &Obj<'py>) -> PyResult<Obj<'py>> {
    let Ok(descr) = arg.cast::<PyDescr>() else {
        return Err(PyTypeError::new_err("Argument must be a dtype"));
    };
    let Some(real) = descr.dtype().num().real_part() else {
        return Ok(arg.clone());
    };
    let mut dtype = DTypeClass::Num(real).default_dtype();
    if descr.dtype().is_swapped() {
        dtype = dtype.new_byteorder(rustynumpy_core::dtype::ByteOrderChange::Swap);
    }
    Ok(PyDescr::from_dtype(arg.py(), &dtype).into_any())
}

/// The values of one type.
struct Constants {
    floats: [(&'static str, f64); 6],
    ints: [(&'static str, i64); 4],
}

macro_rules! constants {
    ($t:ty, $to_f64:expr, $subnormal:expr, $nmant:expr, $minexp:expr, $maxexp:expr, $digits:expr) => {
        Constants {
            floats: [
                ("max", $to_f64(<$t>::MAX)),
                ("min", $to_f64(<$t>::MIN)),
                ("_radix", 2.0),
                ("eps", $to_f64(<$t>::EPSILON)),
                ("smallest_normal", $to_f64(<$t>::MIN_POSITIVE)),
                ("smallest_subnormal", $subnormal),
            ],
            ints: [
                ("nmant", $nmant),
                ("minexp", $minexp),
                ("maxexp", $maxexp),
                ("precision", $digits),
            ],
        }
    };
}

/// Sets the attributes of an `np.finfo` object from its dtype.
pub fn populate_finfo_constants<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("_populate_finfo_constants")?;
    let [finfo, descr] = args.positional else {
        return Err(PyTypeError::new_err("Expected 2 arguments"));
    };
    if finfo.is_none() {
        return Err(PyTypeError::new_err("First argument cannot be None"));
    }
    let Ok(descr) = descr.cast::<PyDescr>() else {
        return Err(PyTypeError::new_err("Second argument must be a dtype"));
    };
    let dtype = descr.dtype();
    if dtype.num().is_user() && crate::capi::modern::finfo(descr, finfo)? {
        return Ok(py.None().into_bound(py));
    }
    if dtype.num() == TypeNum::LongDouble && rustynumpy_core::math::NATIVE_EXTENDED {
        // Even a temporary conversion to double would give infinity
        // and zero for the upper and lower ends of this range.
        for (name, x) in [
            ("max", L::MAX),
            ("min", -L::MAX),
            ("_radix", L::TWO),
            ("eps", L::EPSILON),
            ("smallest_normal", L::MIN_POSITIVE),
            ("smallest_subnormal", L::from_bits(1)),
        ] {
            let mut item = [0; size_of::<L>()];
            // SAFETY: a scalar of this type occupies precisely one item.
            let scalar = unsafe {
                element::store(dtype, x, item.as_mut_ptr());
                scalar::api::from_memory(item.as_ptr(), descr, None)?
            };
            finfo.setattr(name, scalar)?;
        }
        finfo.setattr("nmant", L::MANTISSA_DIGITS - 1)?;
        finfo.setattr("minexp", -16382)?;
        finfo.setattr("maxexp", 16384)?;
        finfo.setattr("precision", if L::MANTISSA_DIGITS == 64 { 18 } else { 33 })?;
        return Ok(py.None().into_bound(py));
    }
    let constants = match dtype.num() {
        TypeNum::Half => constants!(f16, f16::to_f64, f16::from_bits(1).to_f64(), 10, -14, 16, 3),
        TypeNum::Float => constants!(
            f32,
            f64::from,
            f64::from(f32::from_bits(1)),
            23,
            -126,
            128,
            6
        ),
        TypeNum::Double | TypeNum::LongDouble => {
            constants!(f64, f64::from, f64::from_bits(1), 52, -1022, 1024, 15)
        }
        _ => {
            return Err(PyValueError::new_err(format!(
                "data type {} not compatible with finfo",
                descr.repr()?
            )));
        }
    };
    for (name, value) in constants.floats {
        let mut item = [0u8; 16];
        // SAFETY: the buffer is large enough for any float.
        let scalar = unsafe {
            match dtype.num() {
                TypeNum::Half => element::store(dtype, f16::from_f64(value), item.as_mut_ptr()),
                TypeNum::Float => element::store(dtype, value as f32, item.as_mut_ptr()),
                _ => element::store(dtype, value, item.as_mut_ptr()),
            }
            scalar::api::from_memory(item.as_ptr(), descr, None)?
        };
        finfo.setattr(name, scalar)?;
    }
    for (name, value) in constants.ints {
        finfo.setattr(name, value)?;
    }
    Ok(py.None().into_bound(py))
}
