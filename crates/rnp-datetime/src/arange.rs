//! `numpy.arange` for datetimes and timedeltas.
//!
//! Ported from `datetime_arange` and `convert_pyobjects_to_datetimes` in
//! `_core/src/multiarray/datetime.c`.

use crate::NAT;
use crate::calendar::{cast_datetime_to_datetime, cast_timedelta_to_timedelta};
use crate::env::Environment;
use crate::error::{DatetimeError, Result, TimeKind};
use crate::meta::{DatetimeMetaData, TimeType, compute_datetime_metadata_greatest_common_divisor};
use crate::pyfields::{TimeObject, convert_pyobject_to_datetime, convert_pyobject_to_timedelta};
use crate::unit::Casting;

/// `convert_pyobjects_to_datetimes`: converts several objects to common metadata, each
/// as the given type. A missing object becomes NaT.
///
/// With `meta`, that is the metadata; otherwise it is found by promotion. Returns the
/// values and their metadata.
pub fn convert_pyobjects_to_datetimes<const N: usize>(
    objects: &[(Option<&TimeObject<'_>>, TimeKind); N],
    casting: Casting,
    meta: Option<DatetimeMetaData>,
    env: &mut dyn Environment,
) -> Result<([i64; N], DatetimeMetaData)> {
    let mut values = [NAT; N];
    let mut metas = [meta.unwrap_or(DatetimeMetaData::GENERIC); N];
    for (index, &(object, kind)) in objects.iter().enumerate() {
        if let Some(object) = object {
            (metas[index], values[index]) = match kind {
                TimeKind::Datetime => convert_pyobject_to_datetime(meta, object, casting, env)?,
                TimeKind::Timedelta => convert_pyobject_to_timedelta(meta, object, casting, env)?,
            };
        }
    }
    if let Some(meta) = meta {
        return Ok((values, meta));
    }

    // Merge the metadata, starting with the first.
    let Some((&first, rest)) = metas.split_first() else {
        return Ok((values, DatetimeMetaData::GENERIC));
    };
    let mut common = first;
    let mut strict = objects[0].1 == TimeKind::Timedelta;
    for (found, (_, kind)) in rest.iter().zip(&objects[1..]) {
        let is_timedelta = *kind == TimeKind::Timedelta;
        common = compute_datetime_metadata_greatest_common_divisor(
            found,
            &common,
            is_timedelta,
            strict,
        )?;
        strict |= is_timedelta;
    }
    for (index, (_, kind)) in objects.iter().enumerate() {
        values[index] = match kind {
            TimeKind::Datetime => cast_datetime_to_datetime(&metas[index], &common, values[index])?,
            TimeKind::Timedelta => {
                cast_timedelta_to_timedelta(&metas[index], &common, values[index])?
            }
        };
    }
    Ok((values, common))
}

/// The result of [`datetime_arange`]: an array that has yet to be allocated and filled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Arange {
    /// The type of the array.
    pub dtype: TimeType,
    /// The first element.
    pub start: i64,
    /// The difference between elements.
    pub step: i64,
    /// The number of elements. If the distance between start and stop does not fit into
    /// 64 bits, this has overflowed and may be negative, for which NumPy fails to create
    /// the array.
    pub length: i64,
}

impl Arange {
    /// Writes the elements. `out` is normally `length` elements long.
    pub fn fill(&self, out: &mut [i64]) {
        let mut value = self.start;
        for slot in out {
            *slot = value;
            value = value.wrapping_add(self.step);
        }
    }
}

/// `datetime_arange`: works out type, start, step and length of the range.
///
/// Missing arguments may also be given as [`TimeObject::None`]. A `dtype` with generic
/// units is the same as none, except that it still tells datetimes from timedeltas. For a
/// dtype that is neither, raise [`DatetimeError::ArangeDtype`]; NumPy checks this after
/// [`DatetimeError::ArangeMissingStop`] and [`DatetimeError::ArangeDatetimeStep`].
pub fn datetime_arange(
    start: Option<&TimeObject<'_>>,
    stop: Option<&TimeObject<'_>>,
    step: Option<&TimeObject<'_>>,
    dtype: Option<&TimeType>,
    env: &mut dyn Environment,
) -> Result<Arange> {
    let given = |object: &&TimeObject<'_>| **object != TimeObject::None;
    let step = step.filter(given);
    let mut start = start.filter(given);
    // A single argument is the stop value.
    let stop = match stop.filter(given) {
        Some(stop) => stop,
        None => start.take().ok_or(DatetimeError::ArangeMissingStop)?,
    };
    if step.is_some_and(TimeObject::is_any_datetime) {
        return Err(DatetimeError::ArangeDatetimeStep);
    }

    let kind = match dtype {
        Some(dtype) => dtype.kind,
        None if start.is_some_and(TimeObject::is_any_datetime) || stop.is_any_datetime() => {
            TimeKind::Datetime
        }
        None => TimeKind::Timedelta,
    };
    let meta = dtype
        .map(|dtype| dtype.meta)
        .filter(|meta| !meta.is_generic());
    if kind == TimeKind::Datetime && start.is_none() {
        return Err(DatetimeError::ArangeMissingStart);
    }

    // The stop value may be relative to a datetime start.
    let stop_is_relative = stop.is_any_timedelta()
        || matches!(stop, TimeObject::Integer(_) | TimeObject::NumpyInteger(_));
    let stop_kind = if kind == TimeKind::Timedelta || stop_is_relative {
        TimeKind::Timedelta
    } else {
        TimeKind::Datetime
    };

    let ([mut first, mut last, mut increment], meta) = convert_pyobjects_to_datetimes(
        &[
            (start, kind),
            (Some(stop), stop_kind),
            (step, TimeKind::Timedelta),
        ],
        Casting::SameKind,
        meta,
        env,
    )?;
    if start.is_none() {
        first = 0;
    }
    if step.is_none() {
        increment = 1;
    }
    if kind != stop_kind {
        last = last.wrapping_add(first);
    }
    if first == NAT || last == NAT || increment == NAT {
        return Err(DatetimeError::ArangeNat);
    }

    let distance = last.wrapping_sub(first);
    let length = if increment > 0 && last > first {
        distance.wrapping_add(increment - 1).wrapping_div(increment)
    } else if increment < 0 && last < first {
        distance.wrapping_add(increment + 1).wrapping_div(increment)
    } else if increment != 0 {
        0
    } else {
        return Err(DatetimeError::ArangeZeroStep);
    };
    Ok(Arange {
        dtype: TimeType { kind, meta },
        start: first,
        step: increment,
        length,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::FixedEnvironment;
    use crate::unit::DatetimeUnit::{self, *};

    fn range(
        start: Option<TimeObject<'_>>,
        stop: Option<TimeObject<'_>>,
        step: Option<TimeObject<'_>>,
        dtype: Option<TimeType>,
    ) -> Result<(TimeType, Vec<i64>)> {
        let arange = datetime_arange(
            start.as_ref(),
            stop.as_ref(),
            step.as_ref(),
            dtype.as_ref(),
            &mut FixedEnvironment::default(),
        )?;
        let mut out = vec![0; usize::try_from(arange.length).unwrap()];
        arange.fill(&mut out);
        Ok((arange.dtype, out))
    }

    fn datetime(base: DatetimeUnit, value: i64) -> Option<TimeObject<'static>> {
        Some(TimeObject::Datetime64 {
            meta: DatetimeMetaData::unit(base),
            value,
        })
    }

    fn timedelta(base: DatetimeUnit, value: i64) -> Option<TimeObject<'static>> {
        Some(TimeObject::Timedelta64 {
            meta: DatetimeMetaData::unit(base),
            value,
        })
    }

    fn integer(value: i64) -> Option<TimeObject<'static>> {
        Some(TimeObject::Integer(Some(value)))
    }

    const fn dates(base: DatetimeUnit) -> TimeType {
        TimeType::datetime(DatetimeMetaData::unit(base))
    }

    const fn spans(base: DatetimeUnit) -> TimeType {
        TimeType::timedelta(DatetimeMetaData::unit(base))
    }

    #[test]
    fn ranges_of_datetimes() {
        assert_eq!(
            range(datetime(Day, 1), datetime(Day, 4), None, None),
            Ok((dates(Day), vec![1, 2, 3]))
        );
        assert_eq!(
            range(datetime(Day, 10), datetime(Day, 4), integer(-4), None),
            Ok((dates(Day), vec![10, 6]))
        );
        // An integer or timedelta stop is relative.
        assert_eq!(
            range(datetime(Day, 10), integer(3), None, None),
            Ok((dates(Day), vec![10, 11, 12]))
        );
        assert_eq!(
            range(
                datetime(Day, 0),
                timedelta(Hour, 48),
                timedelta(Day, 1),
                None
            ),
            Ok((dates(Hour), vec![0, 24]))
        );
        let text = Some(TimeObject::Text(b"1970-01-03"));
        assert_eq!(
            range(
                Some(TimeObject::Text(b"1970")),
                text,
                None,
                Some(dates(Day))
            ),
            Ok((dates(Day), vec![0, 1]))
        );
    }

    #[test]
    fn ranges_of_timedeltas() {
        assert_eq!(
            range(timedelta(Second, 3), None, None, None),
            Ok((spans(Second), vec![0, 1, 2]))
        );
        assert_eq!(
            range(integer(3), integer(9), integer(3), Some(spans(Month))),
            Ok((spans(Month), vec![3, 6]))
        );
        assert_eq!(
            range(timedelta(Second, 3), timedelta(Second, 3), None, None),
            Ok((spans(Second), vec![]))
        );
    }

    #[test]
    fn bad_arguments() {
        let none = Some(TimeObject::None);
        for (result, error) in [
            (
                range(None, None, None, None),
                DatetimeError::ArangeMissingStop,
            ),
            (
                range(none, none, none, None),
                DatetimeError::ArangeMissingStop,
            ),
            (
                range(datetime(Day, 0), datetime(Day, 1), datetime(Day, 1), None),
                DatetimeError::ArangeDatetimeStep,
            ),
            (
                range(datetime(Day, 0), None, None, None),
                DatetimeError::ArangeMissingStart,
            ),
            (
                range(datetime(Day, 0), datetime(Day, NAT), None, None),
                DatetimeError::ArangeNat,
            ),
            (
                range(timedelta(Day, 0), timedelta(Day, 5), integer(0), None),
                DatetimeError::ArangeZeroStep,
            ),
            (
                range(
                    datetime(Day, 0),
                    Some(TimeObject::TimeArray(TimeKind::Datetime)),
                    None,
                    None,
                ),
                DatetimeError::UnconvertibleObject(TimeKind::Datetime),
            ),
        ] {
            assert_eq!(result, Err(error));
        }
    }

    #[test]
    fn overflowing_length() {
        let start = datetime(Second, i64::MIN + 1);
        let stop = datetime(Second, i64::MAX);
        let arange = datetime_arange(
            start.as_ref(),
            stop.as_ref(),
            None,
            None,
            &mut FixedEnvironment::default(),
        )
        .unwrap();
        assert_eq!(arange.length, -2);
    }
}
