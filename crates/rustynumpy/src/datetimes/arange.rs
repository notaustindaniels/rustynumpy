//! `numpy.arange` for dates and time differences (`datetime_arange` in
//! `datetime.c`).

use crate::alloc::Allocated;
use crate::datetime::arange::datetime_arange;
use crate::datetime::env::Environment;
use crate::datetime::error::{DatetimeError, TimeKind};
use crate::datetime::meta::TimeType;
use crate::datetime::pyfields::TimeObject;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::flags::Order;

/// The type a dtype stands for, unless it is something else than a time.
fn time_type(dtype: &DType) -> Option<TimeType> {
    let meta = dtype.datetime_meta()?.into();
    match dtype.num() {
        TypeNum::Datetime => Some(TimeType::datetime(meta)),
        TypeNum::Timedelta => Some(TimeType::timedelta(meta)),
        _ => None,
    }
}

/// `numpy.arange(start, stop, step, dtype)` if `dtype` is a `datetime64` or
/// `timedelta64`, or if it is missing and one of the other arguments is one.
///
/// The objects tell what the elements are: with a datetime among `start` and `stop`
/// the result has datetimes, and `stop` may be relative to `start`. Without a dtype, or
/// with generic units, the unit is the coarsest that represents all three. A single
/// argument is `stop`; an argument that is [`TimeObject::None`] counts as missing.
///
/// `env` is asked for the time if a string says `"now"` or `"today"`, and gets
/// warnings about time zones and units. If it turns one into an error, that is the
/// error to report ([`HostEnvironment::finish`](crate::environment::HostEnvironment)).
///
/// If `dtype` has swapped bytes, the result has this dtype, but its elements are in
/// native order all the same, as in NumPy.
pub fn arange(
    start: Option<&TimeObject<'_>>,
    stop: Option<&TimeObject<'_>>,
    step: Option<&TimeObject<'_>>,
    dtype: Option<&DType>,
    env: &mut dyn Environment,
) -> Result<Allocated> {
    let wanted = match dtype {
        Some(dtype) => Some(time_type(dtype).ok_or(DatetimeError::ArangeDtype)?),
        None => None,
    };
    let range = datetime_arange(start, stop, step, wanted.as_ref(), env)?;
    let dtype = match dtype {
        Some(dtype) if wanted.is_some_and(|wanted| !wanted.meta.is_generic()) => dtype.clone(),
        _ => {
            let meta = range.dtype.meta.into();
            match range.dtype.kind {
                TimeKind::Datetime => DType::datetime64(meta),
                TimeKind::Timedelta => DType::timedelta64(meta),
            }
        }
    };
    // A length that has overflowed is negative, which is an error here.
    let out = Allocated::uninit(&[range.length as isize], dtype, Order::C)?;
    if range.length > 0 {
        // SAFETY: the array was just allocated with this many elements of eight bytes,
        // contiguous and aligned. Writing through the slice initialises them; they are
        // integers, for which any contents are valid.
        range.fill(unsafe {
            std::slice::from_raw_parts_mut(out.data.cast::<i64>(), range.length as usize)
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    //! All expected values are NumPy's.

    use super::*;
    use crate::datetime::env::FixedEnvironment;
    use crate::datetime::meta::DatetimeMetaData;
    use crate::raw::RawArray;

    fn dtype(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    /// The elements of a new array of 64 bit integers, in the order of memory.
    fn ticks(array: &RawArray) -> Vec<i64> {
        // SAFETY: only used for such arrays.
        unsafe { std::slice::from_raw_parts(array.data.cast(), array.size()) }.to_vec()
    }

    fn scalar(text: &str, value: i64) -> TimeObject<'static> {
        let dtype = dtype(text);
        let meta = DatetimeMetaData::from(dtype.datetime_meta().unwrap());
        match dtype.kind() {
            b'M' => TimeObject::Datetime64 { meta, value },
            _ => TimeObject::Timedelta64 { meta, value },
        }
    }

    /// The dtype and the elements as integers, or the error message.
    fn range(args: &[TimeObject<'_>], text: Option<&str>) -> Result<(String, Vec<i64>), String> {
        let dtype = text.map(dtype);
        let env = &mut FixedEnvironment::default();
        arange(args.first(), args.get(1), args.get(2), dtype.as_ref(), env)
            .map(|array| (array.dtype.typestr(), ticks(&array)))
            .map_err(|error| error.message().to_owned())
    }

    fn ok(dtype: &str, ticks: &[i64]) -> Result<(String, Vec<i64>), String> {
        Ok((dtype.to_owned(), ticks.to_vec()))
    }

    #[test]
    fn units_come_from_the_arguments_or_the_dtype() {
        let day = |value| scalar("M8[D]", value);
        assert_eq!(
            range(&[day(18319), day(18323)], None),
            ok("<M8[D]", &[18319, 18320, 18321, 18322])
        );
        assert_eq!(
            range(&[day(18319), scalar("m8[D]", 3)], None),
            ok("<M8[D]", &[18319, 18320, 18321])
        );
        assert_eq!(
            range(&[day(18262), day(18263), scalar("m8[h]", 6)], None),
            ok("<M8[h]", &[438288, 438294, 438300, 438306])
        );
        assert_eq!(
            range(
                &[scalar("m8[m]", 1), scalar("m8[s]", 0), scalar("m8[s]", -25)],
                None
            ),
            ok("<m8[s]", &[60, 35, 10])
        );
        assert_eq!(
            range(&[scalar("m8[us]", 3)], None),
            ok("<m8[us]", &[0, 1, 2])
        );
        assert_eq!(
            range(&[scalar("m8[s]", 3), scalar("m8[s]", 1)], None),
            ok("<m8[s]", &[])
        );

        let text = [
            TimeObject::Text(b"2020-02-27"),
            TimeObject::Text(b"2020-02-29"),
        ];
        assert_eq!(range(&text, Some("M8[D]")), ok("<M8[D]", &[18319, 18320]));
        assert_eq!(range(&text, Some("M8")), ok("<M8[D]", &[18319, 18320]));
        // The dtype is kept, but the elements are written in native order.
        assert_eq!(range(&text, Some(">M8[D]")), ok(">M8[D]", &[18319, 18320]));
    }

    #[test]
    fn errors() {
        let seconds = |value| scalar("m8[s]", value);
        let year = scalar("M8[Y]", 50);
        let message = |args: &[TimeObject<'_>], text| range(args, text).unwrap_err();
        assert_eq!(
            message(&[year], None),
            "arange requires both a start and a stop for NumPy datetime64 ranges"
        );
        assert_eq!(
            message(&[year, year, year], None),
            "cannot use a datetime as a step in arange"
        );
        assert_eq!(
            message(&[seconds(0), seconds(5), seconds(0)], None),
            "arange: step cannot be zero"
        );
        assert_eq!(
            message(&[seconds(i64::MIN), seconds(5)], None),
            "arange: cannot use NaT (not-a-time) datetime values"
        );
        assert_eq!(
            message(&[seconds(-1 << 62), seconds(1 << 62)], None),
            "negative dimensions are not allowed"
        );
        assert_eq!(
            message(&[seconds(0), seconds(1 << 62)], None),
            "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
             possible size."
        );
        assert_eq!(
            message(
                &[TimeObject::Integer(Some(0)), TimeObject::Other],
                Some("m8[s]")
            ),
            "Could not convert object to NumPy timedelta"
        );
        assert_eq!(
            message(&[seconds(1)], Some("f8")),
            "datetime_arange was given a non-datetime dtype"
        );
    }
}
