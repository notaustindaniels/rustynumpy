//! Hashes of scalars (`*_arrtype_hash` in `_core/src/multiarray/scalartypes.c.src`,
//! `datetime_hash` and `timedelta_hash` in `datetime.c`). Scalars that are equal to a Python object
//! have the same hash.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDateTime, PyDelta};
use rustynumpy_core::array::ArrayFlags;
use rustynumpy_core::datetime::calendar::{DateTimeFields, NAT, TimeDeltaFields};
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit, TypeNum};
use rustynumpy_core::element::{c64, c128, f16};

use super::layout::{Void, datetime_of};
use super::void;
use crate::runtime::{Object, OrRaise};

unsafe extern "C" {
    /// Part of CPython since version 3.2, although it is not in the documentation.
    fn _Py_HashDouble(object: *mut ffi::PyObject, value: f64) -> ffi::Py_hash_t;
}

/// The hash of an object that is only equal to itself.
fn identity(object: &Object<'_>) -> isize {
    // SAFETY: every type has `object` as its last base, whose hash cannot fail.
    unsafe {
        match ffi::PyBaseObject_Type.tp_hash {
            Some(hash) => hash(object.as_ptr()),
            None => unreachable!("objects have a hash"),
        }
    }
}

/// `hash(float(value))`
fn double(object: &Object<'_>, value: f64) -> isize {
    if value.is_nan() {
        return identity(object);
    }
    // SAFETY: a valid object, which is only used for NaN.
    unsafe { _Py_HashDouble(object.as_ptr(), value) }
}

/// Numbers whose hash is that of a Python number.
pub(super) trait Hash {
    fn hash(self, object: &Object<'_>) -> isize;
}

/// `hash(int(value))`: the remainder of a division by a prime number.
fn integer(negative: bool, magnitude: u64) -> isize {
    const PRIME: u64 = (1 << 61) - 1;
    let hash = (magnitude % PRIME) as isize;
    match (negative, hash) {
        (false, hash) => hash,
        // Python has no hash of -1.
        (true, 1) => -2,
        (true, hash) => -hash,
    }
}

macro_rules! integer_hashes {
    ($($t:ty)*) => {$(
        impl Hash for $t {
            #[inline]
            fn hash(self, _: &Object<'_>) -> isize {
                #[allow(unused_comparisons)]
                integer(self < 0, (self as i128).unsigned_abs() as u64)
            }
        }
    )*};
}
integer_hashes!(i8 u8 i16 u16 i32 u32 i64 u64);

impl Hash for bool {
    fn hash(self, _: &Object<'_>) -> isize {
        self.into()
    }
}
impl Hash for f16 {
    fn hash(self, object: &Object<'_>) -> isize {
        double(object, self.to_f64())
    }
}
impl Hash for f32 {
    fn hash(self, object: &Object<'_>) -> isize {
        double(object, self.into())
    }
}
impl Hash for f64 {
    fn hash(self, object: &Object<'_>) -> isize {
        double(object, self)
    }
}
impl Hash for c128 {
    fn hash(self, object: &Object<'_>) -> isize {
        let imag = double(object, self.im).wrapping_mul(1_000_003);
        match double(object, self.re).wrapping_add(imag) {
            -1 => -2,
            hash => hash,
        }
    }
}
impl Hash for c64 {
    fn hash(self, object: &Object<'_>) -> isize {
        c128::new(self.re.into(), self.im.into()).hash(object)
    }
}

/// `tp_hash` of dates and times.
pub(super) fn datetime(object: &Object<'_>) -> PyResult<isize> {
    let py = object.py();
    match datetime_of(object) {
        Some((_, NAT, _)) | None => Ok(identity(object)),
        Some((TypeNum::DateTime, value, meta)) => date(py, value, meta),
        Some((_, value, meta)) => time(py, value, meta),
    }
}

/// The hash of a `datetime.datetime`, or of the fields if they do not fit into one.
fn date(py: Python<'_>, value: i64, meta: DateTimeMeta) -> PyResult<isize> {
    if meta.base == DateTimeUnit::Generic {
        return value.into_pyobject(py)?.hash();
    }
    let t = DateTimeFields::from_value(value, meta).or_raise()?;
    if !(1..=9999).contains(&t.year) || t.ps != 0 || t.as_ != 0 {
        let mut bytes = t.year.to_ne_bytes().to_vec();
        for part in [t.month, t.day, t.hour, t.min, t.sec, t.us, t.ps, t.as_] {
            bytes.extend(part.to_ne_bytes());
        }
        return PyBytes::new(py, &bytes).hash();
    }
    let part = |part: i32| part as u8;
    let (year, micros) = (t.year as i32, t.us as u32);
    let (month, day) = (part(t.month), part(t.day));
    PyDateTime::new(py, year, month, day, part(t.hour), part(t.min), part(t.sec), micros, None)?
        .hash()
}

/// The hash of a `datetime.timedelta`, or of the fields if they do not fit into one.
fn time(py: Python<'_>, value: i64, meta: DateTimeMeta) -> PyResult<isize> {
    match meta.base {
        // They are equal to numbers with any unit, so that no hash would do.
        DateTimeUnit::Generic => {
            return Err(PyValueError::new_err("Can't hash generic timedelta64"));
        }
        // Years and months can be compared with each other, but not with the other units.
        // NumPy leaves out the number of units, as in `timedelta64(1, '2Y')`.
        DateTimeUnit::Y => return value.wrapping_mul(12).into_pyobject(py)?.hash(),
        DateTimeUnit::M => return value.into_pyobject(py)?.hash(),
        _ => {}
    }
    let t = TimeDeltaFields::from_value(value, meta).or_raise()?;
    if !(-999_999_999..=999_999_999).contains(&t.day) || t.ps != 0 || t.as_ != 0 {
        let mut bytes = t.day.to_ne_bytes().to_vec();
        for part in [t.sec, t.us, t.ps, t.as_] {
            bytes.extend(part.to_ne_bytes());
        }
        return PyBytes::new(py, &bytes).hash();
    }
    PyDelta::new(py, t.day as i32, t.sec, t.us, true)?.hash()
}

/// `tp_hash` of `numpy.void`: like that of a tuple, for scalars that nobody can change.
pub(super) fn structured(object: &Object<'_>) -> PyResult<isize> {
    let writeable =
        Void::of(object).is_some_and(|void| void.flags().contains(ArrayFlags::WRITEABLE));
    if writeable {
        return Err(PyTypeError::new_err("unhashable type: 'writeable void-scalar'"));
    }
    let length = void::length(object)?;
    let (mut hash, mut factor) = (0x345678isize, 1_000_003isize);
    for i in 0..length {
        let item = void::item(object, i)?.hash()?;
        hash = (hash ^ item).wrapping_mul(factor);
        factor = factor.wrapping_add(82_520 + 2 * length);
    }
    match hash.wrapping_add(97_531) {
        -1 => Ok(-2),
        hash => Ok(hash),
    }
}
