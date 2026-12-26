//! Objects that become `datetime64` and `timedelta64` values (`datetime.c`:
//! `convert_pyobject_to_datetime`, `convert_pyobject_to_timedelta`,
//! `convert_pyobjects_to_datetimes`, `find_object_datetime64_meta`,
//! `find_object_timedelta64_meta`).

use super::calendar::{
    DateTimeFields, GENERIC_UNIT_DEPRECATION, NAT, cast_datetime_to_datetime,
    cast_timedelta_to_timedelta, check_datetime64_metadata_cast, check_timedelta64_metadata_cast,
    metadata_gcd, timedelta_from_parts,
};
use super::iso::{datetime_from_string, timedelta_from_string};
use crate::args::Casting;
use crate::cast::text_to_utf8;
use crate::dtype::{DateTimeMeta, DateTimeUnit, TypeNum};
use crate::error::{Error, ErrorKind, Result};
use crate::operand::{Operand, WeakScalar};
use crate::pyint::PyInt;
use crate::scalar::Scalar;
use crate::warnings::{self, Category};
use crate::{bail, err};

/// What NumPy looks at when it makes a time of an object.
#[derive(Clone, PartialEq, Debug)]
pub enum TimeSource {
    /// `None`
    None,
    /// A Python `int` or `bool`.
    Int(PyInt),
    /// An integer scalar of NumPy, which is not an `int`.
    Integer(PyInt),
    /// A `str`: its code points.
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    /// `np.datetime64`, also in an array without axes.
    DateTime(i64, DateTimeMeta),
    /// `np.timedelta64`, also in an array without axes.
    TimeDelta(i64, DateTimeMeta),
    /// A `datetime.date`.
    Date(DateTimeFields),
    /// A `datetime.datetime`, in UTC if it has a time zone.
    PyDateTime(DateTimeFields),
    /// The attributes of a `datetime.timedelta`.
    PyTimeDelta {
        days: i64,
        seconds: i32,
        microseconds: i32,
    },
    /// An array with axes. It has no conversion, but its type can matter.
    Array(TypeNum),
    /// Everything else.
    Other,
}

impl TimeSource {
    /// The object that an operand stands for. `is_array` tells arrays without axes, which only
    /// convert if they hold a time, from scalars.
    pub fn from_operand(operand: &Operand, is_array: bool) -> Result<TimeSource> {
        let array = match operand {
            Operand::Weak(WeakScalar::Int(v)) => return Ok(TimeSource::Int(v.clone())),
            Operand::Weak(_) => return Ok(TimeSource::Other),
            Operand::Array(a) if a.ndim() > 0 => return Ok(TimeSource::Array(a.dtype().num())),
            Operand::Array(a) => a,
        };
        let source = TimeSource::from_scalar(&array.to_scalar()?);
        Ok(match source {
            TimeSource::DateTime(..) | TimeSource::TimeDelta(..) => source,
            _ if is_array => TimeSource::Array(array.dtype().num()),
            _ => source,
        })
    }

    /// The object that a NumPy scalar is.
    pub fn from_scalar(scalar: &Scalar) -> TimeSource {
        macro_rules! integer {
            ($($name:ident)*) => {
                match scalar {
                    $(Scalar::$name(v) => TimeSource::Integer((*v).into()),)*
                    Scalar::Str(v) => TimeSource::Str(v.clone()),
                    Scalar::Bytes(v) => TimeSource::Bytes(v.clone()),
                    Scalar::DateTime(v, meta) => TimeSource::DateTime(*v, *meta),
                    Scalar::TimeDelta(v, meta) => TimeSource::TimeDelta(*v, *meta),
                    _ => TimeSource::Other,
                }
            };
        }
        integer!(I8 U8 I16 U16 I32 U32 I64 U64 LongLong ULongLong)
    }

    /// Is this a date (`is_any_numpy_datetime`)? If one of the arguments of `np.arange` is that
    /// or a duration and there is no `dtype`, the result has times.
    pub fn is_datetime(&self) -> bool {
        use TimeSource::*;
        matches!(self, DateTime(..) | Date(_) | PyDateTime(_) | Array(TypeNum::DateTime))
    }

    /// Is this a duration (`is_any_numpy_timedelta`)?
    pub fn is_timedelta(&self) -> bool {
        use TimeSource::*;
        matches!(self, TimeDelta(..) | PyTimeDelta { .. } | Array(TypeNum::TimeDelta))
    }

    /// The text of a string. `bytes` hold UTF-8, too.
    fn text(&self) -> Result<Option<Vec<u8>>> {
        Ok(match self {
            TimeSource::Str(v) => Some(text_to_utf8(v)?),
            TimeSource::Bytes(v) => {
                crate::cast::decode_utf8(v)?;
                Some(v.clone())
            }
            _ => None,
        })
    }
}

fn as_i64(v: &PyInt) -> Result<i64> {
    v.as_i64().ok_or_else(|| err!(Overflow, "int too big to convert"))
}

fn warn_if_generic(meta: DateTimeMeta) -> Result<()> {
    if meta.base == DateTimeUnit::Generic {
        warnings::warn(Category::Deprecation, GENERIC_UNIT_DEPRECATION)?;
    }
    Ok(())
}

/// Is this an object that becomes not-a-time?
fn is_nothing(source: &TimeSource, casting: Casting) -> bool {
    casting == Casting::Unsafe || *source == TimeSource::None && casting == Casting::SameKind
}

/// The value that `np.datetime64(source, unit)` has, and its unit. Without `meta` the object
/// decides about the unit.
pub fn to_datetime(
    source: &TimeSource,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    if let Some(text) = source.text()? {
        return datetime_from_string(&text, meta, casting);
    }
    let (fields, unit, name) = match source {
        TimeSource::Int(v) => {
            let Some(meta) = meta.filter(|m| m.base != DateTimeUnit::Generic) else {
                bail!(Value, "Converting an integer to a NumPy datetime requires a specified unit");
            };
            return Ok((as_i64(v)?, meta));
        }
        TimeSource::DateTime(value, own) => {
            let Some(meta) = meta else { return Ok((*value, *own)) };
            if *value != NAT {
                check_datetime64_metadata_cast("NumPy timedelta64 scalar", *own, meta, casting)?;
            }
            return Ok((cast_datetime_to_datetime(*own, meta, *value)?, meta));
        }
        TimeSource::Date(fields) => (fields, DateTimeUnit::D, "datetime.date object"),
        TimeSource::PyDateTime(fields) => (fields, DateTimeUnit::Us, "datetime.datetime object"),
        source if is_nothing(source, casting) => {
            let meta = meta.unwrap_or(DateTimeMeta::GENERIC);
            warn_if_generic(meta)?;
            return Ok((NAT, meta));
        }
        _ => bail!(Value, "Could not convert object to NumPy datetime"),
    };
    let own = DateTimeMeta::new(unit, 1);
    if let Some(meta) = meta {
        check_datetime64_metadata_cast(name, own, meta, casting)?;
    }
    let meta = meta.unwrap_or(own);
    Ok((fields.to_value(meta)?, meta))
}

/// The value that `np.timedelta64(source, unit)` has, and its unit. Without `meta` the object
/// decides about the unit, which is generic for integers.
pub fn to_timedelta(
    source: &TimeSource,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    if let Some(text) = source.text()? {
        return timedelta_from_string(&text, meta, casting);
    }
    let or_generic = meta.unwrap_or(DateTimeMeta::GENERIC);
    match source {
        TimeSource::Int(v) => {
            let value = as_i64(v)?;
            warn_if_generic(or_generic)?;
            Ok((value, or_generic))
        }
        TimeSource::TimeDelta(value, own) => {
            let Some(meta) = meta else { return Ok((*value, *own)) };
            if *value != NAT {
                check_timedelta64_metadata_cast("NumPy timedelta64 scalar", *own, meta, casting)?;
            }
            Ok((cast_timedelta_to_timedelta(*own, meta, *value)?, meta))
        }
        TimeSource::PyTimeDelta { days, seconds, microseconds } => {
            timedelta_from_parts(*days, *seconds, *microseconds, meta, casting)
        }
        source if is_nothing(source, casting) => Ok((NAT, or_generic)),
        TimeSource::Integer(v) => Ok((as_i64(v)?, or_generic)),
        _ => bail!(Value, "Could not convert object to NumPy timedelta"),
    }
}

/// [`to_datetime`] or [`to_timedelta`]
pub(crate) fn to_time(
    source: &TimeSource,
    is_timedelta: bool,
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(i64, DateTimeMeta)> {
    let convert = if is_timedelta { to_timedelta } else { to_datetime };
    convert(source, meta, casting)
}

/// The unit that an element of a list asks for in `np.array(list, "M8")`, or in
/// `np.array(list, "m8")` with `is_timedelta`. It is generic for objects that do not care.
pub fn unit_of(source: &TimeSource, is_timedelta: bool) -> Result<DateTimeMeta> {
    let us = DateTimeMeta::new(DateTimeUnit::Us, 1);
    Ok(match source {
        TimeSource::DateTime(_, meta) if !is_timedelta => *meta,
        TimeSource::PyDateTime(_) if !is_timedelta => us,
        TimeSource::Date(_) if !is_timedelta => DateTimeMeta::new(DateTimeUnit::D, 1),
        TimeSource::Str(_) | TimeSource::Bytes(_) if !is_timedelta => {
            match to_datetime(source, None, Casting::Unsafe) {
                Ok((_, meta)) => meta,
                // The conversion reports it later.
                Err(e) if is_value_error(&e) => DateTimeMeta::GENERIC,
                Err(e) => return Err(e),
            }
        }
        TimeSource::TimeDelta(_, meta) if is_timedelta => *meta,
        TimeSource::PyTimeDelta { .. } if is_timedelta => us,
        _ => DateTimeMeta::GENERIC,
    })
}

fn is_value_error(e: &Error) -> bool {
    matches!(e.kind(), ErrorKind::Value | ErrorKind::UnicodeEncode | ErrorKind::UnicodeDecode)
}

/// The values of several objects, which are timedeltas if the flag is set, in one unit: the
/// given one or, without `meta`, one that all of them divide. Missing objects are
/// not-a-time.
pub fn to_common_unit(
    sources: &[(Option<&TimeSource>, bool)],
    meta: Option<DateTimeMeta>,
    casting: Casting,
) -> Result<(Vec<i64>, DateTimeMeta)> {
    let mut values = Vec::with_capacity(sources.len());
    for &(source, is_timedelta) in sources {
        values.push(match source {
            Some(source) => to_time(source, is_timedelta, meta, casting)?,
            None => (NAT, DateTimeMeta::GENERIC),
        });
    }
    if let Some(meta) = meta {
        return Ok((values.iter().map(|v| v.0).collect(), meta));
    }
    let mut common = values.first().map_or(DateTimeMeta::GENERIC, |v| v.1);
    let mut strict = sources.first().is_some_and(|s| s.1);
    for (&(_, own), &(_, is_timedelta)) in values.iter().zip(sources).skip(1) {
        common = metadata_gcd(own, common, is_timedelta, strict)?;
        strict |= is_timedelta;
    }
    let cast = |(&(value, own), &(_, is_timedelta)): (&(i64, DateTimeMeta), &(_, bool))| {
        if is_timedelta {
            cast_timedelta_to_timedelta(own, common, value)
        } else {
            cast_datetime_to_datetime(own, common, value)
        }
    };
    Ok((values.iter().zip(sources).map(cast).collect::<Result<_>>()?, common))
}
