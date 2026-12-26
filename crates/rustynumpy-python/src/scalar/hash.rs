//! Hashes of scalars, which agree with those of equal Python numbers.

use super::api::{Number, number_of};
use super::text::time_parts;
use super::{ObjectScalarObject, VoidScalarObject, typenum_for_method};
use crate::datetime::convert::to_pyerr;
use crate::prelude::*;
use crate::support::python_functions;
use pyo3::exceptions::PyTypeError;
use pyo3::types::{PyDateTime, PyDelta};
use rustynumpy_core::datetime::pyfields::{self, HashKey, PyDatetimeValue, PyTimedeltaValue};

python_functions! {
    /// The hash of a `float`; NaN hashes like the address of `obj`.
    fn _Py_HashDouble(obj: *mut ffi::PyObject, value: f64) -> ffi::Py_hash_t;
}

pub fn hash(slf: &Obj<'_>) -> PyResult<isize> {
    let py = slf.py();
    let num = typenum_for_method(slf)?;
    // SAFETY: a live object.
    let float = |value: f64| unsafe { _Py_HashDouble(slf.as_ptr(), value) };
    Ok(match number_of(slf, num) {
        Some(Number::Int(value)) => value.into_pyobject(py)?.hash()?,
        Some(Number::UInt(value)) => value.into_pyobject(py)?.hash()?,
        Some(Number::Float(value)) => float(value),
        Some(Number::Complex(re, im)) => float(re).wrapping_add(float(im).wrapping_mul(1000003)),
        None => match num {
            TypeNum::Void => void_hash(slf)?,
            TypeNum::Datetime | TypeNum::Timedelta => time_hash(slf, num)?,
            // SAFETY: an object scalar, which owns a reference.
            TypeNum::Object => unsafe {
                let object = slf.as_ptr().cast::<ObjectScalarObject>();
                Bound::from_borrowed_ptr(py, (*object).obval).hash()?
            },
            _ => unreachable!("the other types inherit their hash"),
        },
    })
}

fn time_hash(slf: &Obj<'_>, num: TypeNum) -> PyResult<isize> {
    let py = slf.py();
    let (meta, value) = time_parts(slf);
    let key = match num {
        TypeNum::Datetime => pyfields::datetime_hash_key(&meta, value),
        _ => pyfields::timedelta_hash_key(&meta, value),
    };
    match key.map_err(to_pyerr)? {
        // SAFETY: the hash that every object has.
        HashKey::Identity => Ok(unsafe {
            let object = &raw const ffi::PyBaseObject_Type;
            (*object).tp_hash.expect("object has a hash")(slf.as_ptr())
        }),
        HashKey::Int(value) => value.into_pyobject(py)?.hash(),
        HashKey::Datetime(PyDatetimeValue::Datetime {
            year,
            month,
            day,
            hour,
            minute,
            second,
            microsecond,
        }) => {
            let [month, day, hour, minute, second] =
                [month, day, hour, minute, second].map(|part| part as u8);
            PyDateTime::new(
                py,
                year,
                month,
                day,
                hour,
                minute,
                second,
                microsecond as u32,
                None,
            )?
            .hash()
        }
        HashKey::Timedelta(PyTimedeltaValue::Timedelta {
            days,
            seconds,
            microseconds,
        }) => PyDelta::new(py, days, seconds, microseconds, true)?.hash(),
        HashKey::Datetime(_) | HashKey::Timedelta(_) => {
            unreachable!("the kernel only gives full values")
        }
        HashKey::DatetimeBytes(bytes) => PyBytes::new(py, &bytes).hash(),
        HashKey::TimedeltaBytes(bytes) => PyBytes::new(py, &bytes).hash(),
    }
}

/// Like that of a tuple of the fields.
fn void_hash(slf: &Obj<'_>) -> PyResult<isize> {
    // SAFETY: a `void` scalar.
    let flags = unsafe { (*slf.as_ptr().cast::<VoidScalarObject>()).flags };
    if ArrayFlags(flags as _).contains(ArrayFlags::WRITEABLE) {
        return Err(PyTypeError::new_err(
            "unhashable type: 'writeable void-scalar'",
        ));
    }
    let len = super::methods::void_len(slf)?;
    let mut hash: isize = 0x345678;
    let mut factor: isize = 1000003;
    for i in 0..len {
        let item = super::methods::void_item(slf, i as isize)?.hash()?;
        hash = (hash ^ item).wrapping_mul(factor);
        factor = factor.wrapping_add(82520 + 2 * len as isize);
    }
    Ok(hash.wrapping_add(97531))
}
