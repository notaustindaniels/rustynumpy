//! `numpy.datetime_as_string` (`array_datetime_as_string` in `datetime_strings.c`).

use crate::alloc::Allocated;
use crate::datetime::calendar::{DatetimeStruct, convert_datetime64_to_datetimestruct};
use crate::datetime::env::Environment;
use crate::datetime::iso8601::{
    DATETIME_MAX_ISO8601_STRLEN, Timezone, get_datetime_iso_8601_strlen, make_iso_8601_datetime,
    parse_as_string_timezone, parse_as_string_unit,
};
use crate::datetime::meta::DatetimeMetaData;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::{RawArray, StridedLoop};
use crate::transfer::undecodable;

/// The `timezone` argument of [`datetime_as_string`].
pub enum TimeZone<'a> {
    /// The name in UTF-8: `"naive"` for UTC without any indication, `"UTC"` for the
    /// suffix `Z`, or `"local"` for the time zone of the environment.
    Named(&'a [u8]),
    /// The offset from UTC in minutes, for each date in UTC.
    ///
    /// This is asked for NaT, too, a date in the year `i64::MIN`. (NumPy makes a
    /// `datetime.datetime` of the lower 32 bits of the year, the month, the day, the
    /// hour and the minute, which fails for the year 0.)
    Offset(&'a mut dyn FnMut(&DatetimeStruct) -> Result<i32>),
}

impl<'a> TimeZone<'a> {
    /// What `numpy.datetime_as_string` uses if the argument is missing.
    pub const NAIVE: TimeZone<'a> = TimeZone::Named(b"naive");
}

/// `numpy.datetime_as_string(dates, unit, timezone, casting)`: the dates in ISO 8601
/// format, as an array of `str` in the memory layout of `dates`.
///
/// - `unit` is the precision, in UTF-8, or `"auto"` for the shortest string that loses
///   nothing, for each element. `None` stands for the unit of the array.
/// - `casting` limits which `unit` is allowed. Dates without a time of day are shown in
///   another time zone than UTC only with [`Casting::Unsafe`]. NumPy's default is
///   [`Casting::SameKind`].
/// - `env` knows the local time.
///
/// Swapped bytes are not swapped back, as in NumPy.
///
/// # Safety
/// The elements of `dates` must be valid for reading.
pub unsafe fn datetime_as_string(
    dates: &RawArray,
    unit: Option<&[u8]>,
    timezone: TimeZone<'_>,
    casting: Casting,
    env: &mut dyn Environment,
) -> Result<Allocated> {
    let meta: DatetimeMetaData = match dates.dtype.datetime_meta() {
        Some(meta) if dates.dtype.num() == TypeNum::Datetime => meta.into(),
        _ => return Err(Error::type_("input must have type NumPy datetime")),
    };
    let casting = casting.into();
    let base = parse_as_string_unit(unit, meta.base, casting)?;
    let (fixed, mut offset) = match timezone {
        TimeZone::Named(name) => (parse_as_string_timezone(name)?, None),
        TimeZone::Offset(offset) => (Timezone::Local, Some(offset)),
    };

    let strsize = get_datetime_iso_8601_strlen(fixed == Timezone::Local, base);
    let out = Allocated::like(dates, Order::Keep, Some(DType::unicode(strsize)), None)?;
    // The order in memory of the result is the one in which NumPy visits the elements,
    // which matters to those that get to see them.
    let elements = StridedLoop::new(
        &dates.shape,
        [(out.data, &out.strides), (dates.data, &dates.strides)],
    );
    let mut not_ascii = None;
    elements.for_each(|[out, dates], [out_stride, stride], n| {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees that `dates` can be read. They may be
            // unaligned.
            let date = unsafe { dates.offset(i * stride).cast::<i64>().read_unaligned() };
            let date = convert_datetime64_to_datetimestruct(&meta, date)?;
            let timezone = match &mut offset {
                Some(offset) => Timezone::Offset(offset(&date)?),
                None => fixed,
            };
            let mut text = [0; DATETIME_MAX_ISO8601_STRLEN];
            let text = &mut text[..strsize];
            let len = make_iso_8601_datetime(&date, text, timezone, base, casting, env)?;
            // The day gets odd digits if the offset is longer than a month.
            if not_ascii.is_none() && !text.is_ascii() {
                not_ascii = Some(undecodable(&text[..len]));
            }
            // SAFETY: `out` is a new, aligned array with `strsize` characters in each
            // element.
            unsafe {
                let out = out.offset(i * out_stride).cast::<u32>();
                for (i, &byte) in text.iter().enumerate() {
                    out.add(i).write(u32::from(byte));
                }
            }
        }
        Ok(())
    })?;
    // NumPy decodes the text after it has seen all dates.
    not_ascii.map_or(Ok(out), Err)
}

#[cfg(test)]
mod tests {
    //! All expected values are NumPy's.

    use super::*;
    use crate::datetime::env::FixedEnvironment;

    /// An array of 64 bit integers seen as `dtype`.
    fn view(values: &[i64], shape: &[isize], dtype: &str) -> RawArray {
        let dtype = DType::parse(dtype).unwrap();
        RawArray::contiguous(values.as_ptr() as *mut u8, shape, dtype, false)
    }

    const NAT: i64 = i64::MIN;

    /// The strings in the order of memory.
    fn read(array: &Allocated) -> Vec<String> {
        let chars = array.itemsize() / 4;
        // SAFETY: a new array of UCS4 strings.
        let data =
            unsafe { std::slice::from_raw_parts(array.data.cast::<char>(), array.size() * chars) };
        data.chunks(chars)
            .map(|text| {
                text.iter()
                    .collect::<String>()
                    .trim_end_matches('\0')
                    .to_owned()
            })
            .collect()
    }

    fn format(
        array: &RawArray,
        unit: Option<&str>,
        timezone: TimeZone<'_>,
        casting: Casting,
    ) -> Result<Allocated, String> {
        // Two hours ahead of UTC.
        let mut env = FixedEnvironment::new(0, 120);
        let unit = unit.map(str::as_bytes);
        // SAFETY: the arrays of the tests are valid.
        unsafe { datetime_as_string(array, unit, timezone, casting, &mut env) }
            .map_err(|error| error.message().to_owned())
    }

    #[test]
    fn units_and_time_zones() {
        // 2020-02-27T10:30, NaT, 1969-12-31T23:00
        let minutes = [26_379_990, NAT, -60];
        let array = view(&minutes, &[3], "M8[m]");
        let check = |unit, timezone, width, expected: [&str; 3]| {
            let text = format(&array, unit, timezone, Casting::SameKind).unwrap();
            assert_eq!(
                (text.itemsize() / 4, &read(&text)[..]),
                (width, &expected.map(String::from)[..])
            );
        };
        check(
            None,
            TimeZone::NAIVE,
            35,
            ["2020-02-27T10:30", "NaT", "1969-12-31T23:00"],
        );
        check(
            Some("auto"),
            TimeZone::NAIVE,
            62,
            ["2020-02-27T10:30", "NaT", "1969-12-31T23:00"],
        );
        check(
            Some("h"),
            TimeZone::NAIVE,
            32,
            ["2020-02-27T10", "NaT", "1969-12-31T23"],
        );
        check(
            Some("D"),
            TimeZone::Named(b"UTC"),
            28,
            ["2020-02-27", "NaT", "1969-12-31"],
        );
        check(
            None,
            TimeZone::Named(b"UTC"),
            35,
            ["2020-02-27T10:30Z", "NaT", "1969-12-31T23:00Z"],
        );
        check(
            None,
            TimeZone::Named(b"local"),
            39,
            ["2020-02-27T12:30+0200", "NaT", "1969-12-31T23:00"],
        );
        let mut seen = vec![];
        let mut offset = |date: &DatetimeStruct| {
            seen.push(date.hour);
            Ok(90)
        };
        check(
            None,
            TimeZone::Offset(&mut offset),
            39,
            ["2020-02-27T12:00+0130", "NaT", "1970-01-01T00:30+0130"],
        );
        assert_eq!(seen, [10, 0, 23]);
    }

    #[test]
    fn layouts() {
        let years: Vec<i64> = (0..6).collect();
        let array = view(&years, &[2, 3], "M8[Y]").reversed();
        let text = format(&array, None, TimeZone::NAIVE, Casting::SameKind).unwrap();
        assert_eq!(
            (&text.shape[..], &text.strides[..]),
            (&[3, 2][..], &[88, 264][..])
        );
        assert_eq!(
            read(&text),
            ["1970", "1971", "1972", "1973", "1974", "1975"]
        );

        let mut backward = array.clone();
        backward.data = backward.data.wrapping_offset(2 * backward.strides[0]);
        backward.strides[0] = -backward.strides[0];
        let text = format(&backward, None, TimeZone::NAIVE, Casting::SameKind).unwrap();
        assert_eq!(text.strides[..], [88, 264]);
        assert_eq!(
            read(&text),
            ["1972", "1971", "1970", "1975", "1974", "1973"]
        );

        let none = view(&[], &[2, 0], "M8[D]");
        let text = format(&none, None, TimeZone::NAIVE, Casting::SameKind).unwrap();
        assert_eq!((text.itemsize(), &text.shape[..]), (112, &[2, 0][..]));

        // Swapped bytes are not swapped back.
        let text = format(
            &view(&[1], &[1], ">M8[D]"),
            None,
            TimeZone::NAIVE,
            Casting::SameKind,
        );
        assert_eq!(read(&text.unwrap()), ["1970-01-02"]);
    }

    #[test]
    fn errors_in_the_order_of_checks() {
        let minutes = [26_379_990];
        let array = view(&minutes, &[1], "M8[m]");
        let message = |array: &RawArray, unit, zone: &str, casting| {
            format(array, unit, TimeZone::Named(zone.as_bytes()), casting).unwrap_err()
        };
        assert_eq!(
            message(
                &view(&minutes, &[1], "m8[m]"),
                Some("x"),
                "y",
                Casting::SameKind
            ),
            "input must have type NumPy datetime"
        );
        assert_eq!(
            message(&array, Some("x"), "y", Casting::SameKind),
            "Invalid datetime unit \"x\" in metadata"
        );
        assert_eq!(
            message(&array, Some("D"), "y", Casting::Safe),
            "Cannot create a datetime string as units 'D' from a NumPy datetime with units 'm' \
             according to the rule 'safe'"
        );
        assert_eq!(
            message(&array, None, "y", Casting::SameKind),
            "Unsupported timezone input string \"y\""
        );
        assert_eq!(
            message(&array, Some("D"), "local", Casting::SameKind),
            "Cannot create a local timezone-based date string from a NumPy datetime without \
             forcing 'unsafe' casting"
        );
        let mut offset = |_: &DatetimeStruct| Err(Error::value("no offset"));
        let failed = format(
            &array,
            None,
            TimeZone::Offset(&mut offset),
            Casting::SameKind,
        );
        assert_eq!(failed.unwrap_err(), "no offset");

        // Two years and two months are far too many days for the digits.
        let mut seen = 0;
        let mut offset = |_: &DatetimeStruct| {
            seen += 1;
            Ok(-800 * 24 * 60)
        };
        let failed = format(
            &view(&[26_379_990, NAT, -60], &[3], "M8[m]"),
            None,
            TimeZone::Offset(&mut offset),
            Casting::SameKind,
        );
        assert_eq!(
            failed.unwrap_err(),
            "'ascii' codec can't decode byte 0xe6 in position 8: ordinal not in range(128)"
        );
        assert_eq!(seen, 3);
    }
}
