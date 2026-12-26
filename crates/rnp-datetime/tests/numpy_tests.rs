//! Tests from NumPy's own test suite, under the names that they have there.
//!
//! Unless noted otherwise they are from `_core/tests/test_datetime.py`. The helpers at the
//! end put the pieces of this crate together in the way that NumPy's scalars and ufuncs
//! do, so they also show how it is meant to be used. Left out are the tests of arrays,
//! dtype objects, pickles and other things that this crate has no part in.

use rnp_datetime::NAT;
use rnp_datetime::arange::{Arange, datetime_arange};
use rnp_datetime::busday::{BusdayCalendar, Roll, weekmask_from_bools, weekmask_from_bytes};
use rnp_datetime::calendar::convert_datetime64_to_datetimestruct;
use rnp_datetime::cast::{
    NumericClass, Source, StringEncoding, Target, TimeCast, cast_datetime_to_strings,
    cast_strings_to_datetime, cast_timedelta_to_strings, find_string_array_datetime64_type,
    numeric_to_time_casting, time_from_f32, time_from_f64, time_to_string_itemsize,
};
use rnp_datetime::env::FixedEnvironment;
use rnp_datetime::error::{DatetimeError, DatetimeWarning, ExceptionClass, Result, TimeKind};
use rnp_datetime::fpflags::FpFlags;
use rnp_datetime::iso8601::{
    Timezone, datetime64_to_string, datetimestruct_to_string, parse_as_string_timezone,
    parse_as_string_unit,
};
use rnp_datetime::loops::TimeUfunc::{self, *};
use rnp_datetime::loops::{LoopType, find_loop};
use rnp_datetime::meta::{
    DatetimeMetaData, TimeType, convert_datetime_metadata_tuple,
    convert_string_to_datetime_metadata, parse_dtype_from_datetime_typestr, time_to_time_casting,
};
use rnp_datetime::ops;
use rnp_datetime::pyfields::{
    HashKey, PyDatetimeValue, PyTimedeltaValue, TimeObject, convert_datetime_to_pyobject,
    convert_pyobject_to_datetime, convert_pyobject_to_timedelta, convert_timedelta_to_pyobject,
    datetime_hash_key, datetime64_repr, find_object_datetime64_meta, pydate_to_datetimestruct,
    set_pydatetime_time, timedelta_hash_key, timedelta64_repr, timedelta64_to_string,
};
use rnp_datetime::resolve::{OperandType, Resolution, promote_types, resolve};
use rnp_datetime::unit::{Casting, DatetimeUnit};

use TimeKind::{Datetime, Timedelta};

const UNITS: [&str; 13] = [
    "Y", "M", "W", "D", "h", "m", "s", "ms", "us", "ns", "ps", "fs", "as",
];

/// `np.iinfo(np.int64).max`
const BIG: i64 = i64::MAX;

// ---------------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------------

#[test]
fn test_datetime_dtype_creation() {
    for unit in UNITS.into_iter().chain(["\u{3bc}s"]) {
        assert_eq!(
            dtype(&format!("M8[750{unit}]")),
            dtype(&format!("datetime64[750{unit}]"))
        );
        assert_eq!(
            dtype(&format!("m8[{unit}]")),
            dtype(&format!("timedelta64[{unit}]"))
        );
    }
    // Generic units shouldn't add [] to the end.
    assert_eq!(dtype("M8").to_string(), "datetime64");

    // The parser rejects bad datetime types.
    for typestr in [
        "M8[badunit]",
        "m8[badunit]",
        "M8[YY]",
        "m8[YY]",
        "m4",
        "M7",
        "m7",
        "M16",
        "m16",
        "M8[3000000000ps]",
    ] {
        let error = parse_dtype_from_datetime_typestr(typestr.as_bytes()).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::TypeError, "{typestr}");
    }
}

#[test]
fn test_datetime_casting_rules() {
    use Casting::{Safe, SameKind};

    // The most restrictive rule that allows each cast, if it is allowed at all without
    // unsafe casting.
    let cases = [
        // Between timedelta and datetime.
        ("m8", "M8", None),
        ("M8", "m8", None),
        // Numbers to timedelta. Unsigned integers of the same size could overflow.
        ("i8", "m8", Some(Safe)),
        ("i4", "m8", Some(Safe)),
        ("u4", "m8", Some(Safe)),
        ("u8", "m8", Some(SameKind)),
        ("f4", "m8", None),
        ("b1", "m8", Some(Safe)),
        // Numbers to datetime.
        ("i8", "M8", None),
        ("b1", "M8", None),
        // Months and years to days: only for datetimes.
        ("M8[M]", "M8[D]", Some(Safe)),
        ("M8[Y]", "M8[D]", Some(Safe)),
        ("m8[M]", "m8[D]", None),
        ("m8[Y]", "m8[D]", None),
        // Across the date/time boundary.
        ("M8[D]", "M8[h]", Some(Safe)),
        ("m8[D]", "m8[h]", Some(Safe)),
        ("m8[h]", "m8[D]", Some(SameKind)),
        // The integer multiplier must divide.
        ("M8[7h]", "M8[3h]", Some(SameKind)),
        ("M8[3h]", "M8[6h]", Some(SameKind)),
        ("M8[6h]", "M8[3h]", Some(Safe)),
        // Generic units can be cast to more specific ones, but not the other way around.
        ("m8", "m8[h]", Some(Safe)),
        ("M8", "M8[h]", Some(Safe)),
        ("m8[h]", "m8", None),
        ("M8[h]", "M8", None),
    ];
    for (from, to, strictest) in cases {
        for casting in [Safe, SameKind] {
            let expected = strictest.is_some_and(|rule| rule.raw() <= casting.raw());
            assert_eq!(
                can_cast(from, to, casting),
                expected,
                "{from} {to} {casting:?}"
            );
        }
        assert!(can_cast(from, to, Casting::Unsafe));
    }
}

#[test]
fn test_datetime_prefix_conversions() {
    for (larger, smaller) in [
        ("M8[7s]", "M8[7000ms]"),
        ("M8[2ms]", "M8[2000us]"),
        ("M8[us]", "M8[1000ns]"),
        ("M8[5us]", "M8[5000ns]"),
        ("M8[2ns]", "M8[2000ps]"),
        ("M8[9ps]", "M8[9000fs]"),
        ("M8[1fs]", "M8[1000as]"),
        ("M8[2us]", "M8[2000000ps]"),
        ("M8[1ps]", "M8[1000000as]"),
        ("M8[2ms]", "M8[2000000000ps]"),
        ("M8[1ns]", "M8[1000000000as]"),
    ] {
        assert!(
            can_cast(larger, smaller, Casting::Safe),
            "{larger} {smaller}"
        );
        assert!(
            can_cast(smaller, larger, Casting::Safe),
            "{smaller} {larger}"
        );
    }
}

#[test]
fn test_prohibit_negative_datetime() {
    for unit in ["s", "ms", "us", "ns", "ps", "fs", "as"] {
        let typestr = format!("M8[-1{unit}]");
        let error = parse_dtype_from_datetime_typestr(typestr.as_bytes()).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::TypeError);
    }
}

#[test]
fn test_dtype_promotion() {
    let promote = |a: &str, b: &str| promote_types(&dtype(a), &dtype(b));
    // The result is the greatest common divisor of the metadata.
    for m in ["m", "M"] {
        for (a, b, expected) in [
            ("2Y", "2Y", "2Y"),
            ("12Y", "15Y", "3Y"),
            ("62M", "24M", "2M"),
            ("1W", "2D", "1D"),
            ("W", "13s", "s"),
            ("13W", "49s", "7s"),
        ] {
            assert_eq!(
                promote(&format!("{m}8[{a}]"), &format!("{m}8[{b}]")),
                Ok(dtype(&format!("{m}8[{expected}]")))
            );
        }
    }
    // There is no reasonable one for timedeltas of months and days.
    for (a, b) in [("m8[Y]", "m8[D]"), ("m8[M]", "m8[W]")] {
        assert_eq!(
            promote(a, b).unwrap_err().exception(),
            ExceptionClass::TypeError
        );
    }
    // Big unit ranges may overflow.
    for (a, b) in [("m8[W]", "m8[fs]"), ("m8[s]", "m8[as]")] {
        assert_eq!(
            promote(a, b).unwrap_err().exception(),
            ExceptionClass::OverflowError
        );
    }
}

/// `test_divisor_conversion_year` and so on.
#[test]
fn test_divisor_conversion() {
    for (divided, expected) in [
        ("M8[Y/4]", "M8[3M]"),
        ("M8[Y/13]", "M8[4W]"),
        ("M8[3Y/73]", "M8[15D]"),
        ("M8[M/2]", "M8[2W]"),
        ("M8[M/15]", "M8[2D]"),
        ("M8[3M/40]", "M8[54h]"),
        ("m8[W/7]", "m8[D]"),
        ("m8[3W/14]", "m8[36h]"),
        ("m8[5W/140]", "m8[360m]"),
        ("M8[D/12]", "M8[2h]"),
        ("M8[D/120]", "M8[12m]"),
        ("M8[3D/960]", "M8[270s]"),
        ("m8[h/30]", "m8[2m]"),
        ("m8[3h/300]", "m8[36s]"),
        ("m8[m/30]", "m8[2s]"),
        ("m8[3m/300]", "m8[600ms]"),
        ("m8[s/100]", "m8[10ms]"),
        ("m8[3s/10000]", "m8[300us]"),
        ("M8[fs/100]", "M8[10as]"),
    ] {
        assert_eq!(dtype(divided), dtype(expected), "{divided}");
    }
    for typestr in ["M8[3fs/10000]", "M8[as/10]"] {
        let error = parse_dtype_from_datetime_typestr(typestr.as_bytes()).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::ValueError, "{typestr}");
    }
}

/// `TestDateTimeData`: `test_basic`, `test_bytes` and `test_non_ascii`.
#[test]
fn test_datetime_data() {
    assert_eq!(datetime("1980-03-23").dtype.meta.datetime_data(), ("D", 1));
    let tuple = |unit: &str| {
        let unit = DatetimeUnit::from_bytes(unit.as_bytes()).unwrap();
        convert_datetime_metadata_tuple(unit, 5, None).unwrap()
    };
    // The Greek letter mu is normalized to u.
    for (tuple, text, expected) in [
        (tuple("ms"), "5ms", ("ms", 5)),
        (tuple("\u{3bc}s"), "5\u{3bc}s", ("us", 5)),
    ] {
        assert_eq!(tuple.datetime_data(), expected);
        assert_eq!(datetime_in("2000", text).dtype.meta, tuple);
    }
}

/// From `_core/tests/test_casting_unittests.py`.
#[test]
fn test_time_to_time() {
    use Casting::{Equiv, No, Safe, SameKind, Unsafe};

    // Array casts of timedeltas have the same message, "... between datetime64 units".
    let overflow = DatetimeError::UnitOverflow(Datetime);
    for (kind, days_to_months) in [(Datetime, SameKind), (Timedelta, Unsafe)] {
        for (from, to, same_order, casting, view, num, denom) in [
            ("ns", "ns", true, No, true, 1, 1),
            ("ns", "ns", false, Equiv, false, 1, 1),
            ("generic", "ms", true, Safe, true, 1, 1),
            ("5ms", "5ms", true, No, true, 1, 1),
            ("ns", "ms", true, SameKind, false, 1, 1_000_000),
            ("ms", "ns", true, Safe, false, 1_000_000, 1),
            ("ms", "7ms", true, SameKind, false, 1, 7),
        ] {
            assert_eq!(
                time_to_time_casting(kind, &unit(from), &unit(to), same_order),
                (casting, view)
            );
            let cast = TimeCast::new(kind, &unit(from), &unit(to)).unwrap();
            for value in [1, BIG, 10000, -10000, 1 << 32] {
                let expected = (i128::from(value) * num).div_euclid(denom);
                assert_eq!(
                    cast.convert(value),
                    i64::try_from(expected).map_err(|_| overflow.clone()),
                    "{from} {to} {value}"
                );
            }
            assert_eq!(cast.convert(NAT), Ok(NAT));
        }

        let (days, months) = (unit("4D"), unit("M"));
        assert_eq!(
            time_to_time_casting(kind, &days, &months, true),
            (days_to_months, false)
        );
        let cast = TimeCast::new(kind, &days, &months).unwrap();
        let mut output = [0; 5];
        cast.convert_slice(&[NAT, 1, 10000, -10000, 1 << 32], &mut output)
            .unwrap();
        assert_eq!(output, [NAT, 0, 1314, -1315, 564_442_610]);
        assert_eq!(cast.convert(BIG), Err(overflow.clone()));

        // Casting from non-generic to generic units is an error.
        let (specific, generic) = (unit("ms"), DatetimeMetaData::GENERIC);
        assert_eq!(
            time_to_time_casting(kind, &specific, &generic, true),
            (Unsafe, false)
        );
        let error = TimeCast::new(kind, &specific, &generic)
            .and_then(|cast| cast.convert(1))
            .unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::ValueError);
    }
}

// ---------------------------------------------------------------------------------
// Scalars
// ---------------------------------------------------------------------------------

#[test]
fn test_string() {
    let (value, warnings) = construct(Datetime, &text("2000-01-01T00+01"), None);
    assert_equal(value.unwrap(), datetime("1999-12-31T23"));
    assert_eq!(warnings, [DatetimeWarning::Timezone]);
}

#[test]
fn test_datetime() {
    let warnings = |string| construct(Datetime, &text(string), Some("ns")).1;
    assert_eq!(
        warnings("2023-06-09T12:18:40Z"),
        [DatetimeWarning::Timezone]
    );
    assert_eq!(warnings("2023-06-09T12:18:40"), []);
}

#[test]
fn test_datetime_scalar_construction() {
    // Construct with different units.
    assert_equal(datetime_in("1950-03-12", "D"), datetime("1950-03-12"));
    assert_equal(
        datetime_in("1950-03-12T13", "s"),
        datetime_in("1950-03-12T13", "m"),
    );

    // NaT without a unit is deprecated, and None gets constructed as NaT.
    for object in [text("NaT"), TimeObject::None] {
        let (nat, warnings) = construct(Datetime, &object, None);
        let nat = nat.unwrap();
        assert_eq!(warnings, [DatetimeWarning::GenericUnit]);
        assert_eq!((nat.dtype, nat.value), (dtype("M8"), NAT));
        assert_eq!(nat.str(), "NaT");
        assert_eq!(nat.repr(), "np.datetime64('NaT','generic')");
    }

    assert_eq!(datetime("2011-02").str(), "2011-02");
    assert_eq!(datetime("2011-02").repr(), "np.datetime64('2011-02')");
    assert_eq!(
        nat(Datetime, "D").astype("ns").unwrap().repr(),
        "np.datetime64('NaT','ns')"
    );

    // Construction from integers requires a specified unit.
    let error = make(Datetime, &TimeObject::Integer(Some(17)), None).unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::ValueError);

    // When constructing from a scalar, it either keeps the units or you can override them.
    let a = datetime_in("2000-03-18T16", "h");
    assert_eq!(a.dtype, dtype("M8[h]"));
    assert_eq!(make(Datetime, &a.object(), None), Ok(a));
    let b = make(Datetime, &a.object(), Some("s")).unwrap();
    assert_equal(a, b);
    assert_eq!(b.dtype, dtype("M8[s]"));

    // Construction from datetime.date and datetime.datetime.
    let make = |object: TimeObject<'_>, unit| make(Datetime, &object, unit).unwrap();
    assert_equal(datetime("1945-03-25"), make(date(1945, 3, 25), None));
    assert_equal(
        datetime_in("2045-03-25", "D"),
        make(date(2045, 3, 25), Some("D")),
    );
    assert_equal(
        datetime("1980-01-25T14:36:22.5"),
        make(date_and_time([1980, 1, 25, 14, 36, 22, 500_000]), None),
    );

    // Construction with time units from a date is okay.
    assert_equal(datetime_in("1920-03-13", "h"), datetime("1920-03-13T00"));
    assert_equal(datetime_in("1920-03", "m"), datetime("1920-03-01T00:00"));
    assert_equal(datetime_in("1920", "s"), datetime("1920-01-01T00:00:00"));
    assert_equal(
        make(date(2045, 3, 25), Some("ms")),
        datetime("2045-03-25T00:00:00.000"),
    );

    // Construction with date units from a datetime is also okay.
    assert_equal(datetime_in("1920-03-13T18", "D"), datetime("1920-03-13"));
    assert_equal(datetime_in("1920-03-13T18:33:12", "M"), datetime("1920-03"));
    assert_equal(datetime_in("1920-03-13T18:33:12.5", "Y"), datetime("1920"));
}

#[test]
fn test_datetime_scalar_construction_timezone() {
    for (with_zone, expected) in [
        ("2000-01-01T00Z", "2000-01-01T00"),
        ("2000-01-01T00-08", "2000-01-01T08"),
    ] {
        let (value, warnings) = construct(Datetime, &text(with_zone), None);
        assert_equal(value.unwrap(), datetime(expected));
        assert_eq!(warnings, [DatetimeWarning::Timezone]);
    }
}

/// The last part: `np.array([d, d]).astype('datetime64')` for Python objects.
#[test]
fn test_datetime_array_find_type() {
    let find = |object| {
        let mut env = environment();
        find_object_datetime64_meta(&DatetimeMetaData::GENERIC, &object, &mut env).unwrap()
    };
    assert_eq!(find(date(1970, 1, 1)), unit("D"));
    assert_eq!(find(date_and_time([1970, 1, 1, 12, 30, 40, 0])), unit("us"));
}

#[test]
fn test_timedelta_np_int_construction() {
    for unit in UNITS {
        assert_eq!(
            make(Timedelta, &TimeObject::NumpyInteger(Some(123)), Some(unit)),
            Ok(timedelta(123, unit))
        );
    }
    assert_eq!(
        make(Timedelta, &TimeObject::NumpyInteger(Some(123)), None),
        Ok(timedelta(123, "generic"))
    );
}

#[test]
fn test_timedelta_scalar_construction() {
    // Construct with different units.
    assert_equal(timedelta(7, "D"), timedelta(1, "W"));
    assert_equal(timedelta(120, "s"), timedelta(2, "m"));

    // None gets constructed as NaT.
    assert_eq!(
        make(Timedelta, &TimeObject::None, Some("s")),
        Ok(nat(Timedelta, "s"))
    );

    // Some basic strings and repr.
    assert_eq!(nat(Timedelta, "ns").str(), "NaT");
    let (nat, warnings) = construct(Timedelta, &text("NaT"), None);
    assert_eq!(nat.unwrap().repr(), "np.timedelta64('NaT')");
    assert_eq!(warnings, [DatetimeWarning::GenericUnit]);
    assert_eq!(timedelta(3, "s").str(), "3 seconds");
    assert_eq!(timedelta(-3, "s").repr(), "np.timedelta64(-3,'s')");

    // Construction from an integer produces generic units.
    let (twelve, warnings) = construct(Timedelta, &TimeObject::Integer(Some(12)), None);
    let twelve = twelve.unwrap();
    assert_eq!(twelve.repr(), "np.timedelta64(12)");
    assert_eq!(twelve.dtype, dtype("m8"));
    assert_eq!(warnings, [DatetimeWarning::GenericUnit]);

    // When constructing from a scalar, it either keeps the units or you can override them.
    let a = timedelta(2, "h");
    assert_eq!(a.dtype, dtype("m8[h]"));
    assert_eq!(make(Timedelta, &a.object(), None), Ok(a));
    let b = make(Timedelta, &a.object(), Some("s")).unwrap();
    assert_equal(a, b);
    assert_eq!(b.dtype, dtype("m8[s]"));

    // Construction from datetime.timedelta.
    const SECOND: i64 = 1_000_000;
    const DAY: i64 = 86_400 * SECOND;
    for (value, unit, microseconds) in [
        (5, "D", 5 * DAY),
        (102_347_621, "s", 102_347_621 * SECOND),
        (-10_234_760_000, "us", -10_234_760_000),
        (10_234_760_000, "us", 10_234_760_000),
        (1_023_476, "ms", 1_023_476_000),
        (10, "m", 600 * SECOND),
        (281, "h", 281 * 3600 * SECOND),
        (28, "W", 28 * 7 * DAY),
    ] {
        let converted = make(Timedelta, &python_timedelta(microseconds), None).unwrap();
        assert_equal(timedelta(value, unit), converted);
    }

    // Cannot construct across nonlinear time unit boundaries.
    for (object, units) in [
        (timedelta(3, "s").object(), ["M", "Y"]),
        (timedelta(6, "M").object(), ["D", "h"]),
        (timedelta(1, "Y").object(), ["D", "m"]),
        (python_timedelta(3 * SECOND), ["M", "Y"]),
        (python_timedelta(21 * DAY), ["M", "Y"]),
        (python_timedelta(0), ["M", "Y"]),
    ] {
        for unit in units {
            let error = make(Timedelta, &object, Some(unit)).unwrap_err();
            assert_eq!(
                error.exception(),
                ExceptionClass::TypeError,
                "{object:?} {unit}"
            );
        }
    }
}

#[test]
fn test_timedelta_object_array_conversion() {
    for days in [28, 30, 31] {
        let object = python_timedelta(days * 86_400_000_000);
        assert_eq!(
            make(Timedelta, &object, Some("D")),
            Ok(timedelta(days, "D"))
        );
    }
}

#[test]
fn test_timedelta_scalar_construction_units() {
    // String construction detecting units.
    for (string, expected) in [
        ("2010", "Y"),
        ("2010-03", "M"),
        ("2010-03-12", "D"),
        ("2010-03-12T17", "h"),
        ("2010-03-12T17:15", "m"),
        ("2010-03-12T17:15:08", "s"),
        ("2010-03-12T17:15:08.1", "ms"),
        ("2010-03-12T17:15:08.12", "ms"),
        ("2010-03-12T17:15:08.123", "ms"),
        ("2010-03-12T17:15:08.1234", "us"),
        ("2010-03-12T17:15:08.12345", "us"),
        ("2010-03-12T17:15:08.123456", "us"),
        ("1970-01-01T00:00:02.1234567", "ns"),
        ("1970-01-01T00:00:02.12345678", "ns"),
        ("1970-01-01T00:00:02.123456789", "ns"),
        ("1970-01-01T00:00:02.1234567890", "ps"),
        ("1970-01-01T00:00:02.12345678901", "ps"),
        ("1970-01-01T00:00:02.123456789012", "ps"),
        ("1970-01-01T00:00:02.1234567890123", "fs"),
        ("1970-01-01T00:00:02.12345678901234", "fs"),
        ("1970-01-01T00:00:02.123456789012345", "fs"),
        ("1970-01-01T00:00:02.1234567890123456", "as"),
        ("1970-01-01T00:00:02.12345678901234567", "as"),
        ("1970-01-01T00:00:02.123456789012345678", "as"),
        // Special values.
        ("today", "D"),
        ("now", "s"),
    ] {
        assert_eq!(datetime(string).dtype.meta, unit(expected), "{string}");
    }
    // Python objects.
    let found = |object| make(Datetime, &object, None).unwrap().dtype.meta;
    assert_eq!(found(date(2010, 4, 16)), unit("D"));
    assert_eq!(
        found(date_and_time([2010, 4, 16, 13, 45, 18, 0])),
        unit("us")
    );
}

#[test]
fn test_datetime_nat_casting() {
    let days = nat(Datetime, "D");
    for unit in ["s", "ms", "M", "Y", "W"] {
        // Arrays, and scalars.
        assert_eq!(days.astype(unit), Ok(nat(Datetime, unit)));
        assert_eq!(
            make(Datetime, &days.object(), Some(unit)),
            Ok(nat(Datetime, unit))
        );
    }
    // NaN -> NaT
    assert_eq!(time_from_f64(f64::NAN).0, NAT);
    assert_eq!(time_from_f32(f32::NAN).0, NAT);
    assert_eq!(time_from_f64(0.0).0, 0);
}

#[test]
fn test_days_creation() {
    for (string, expected) in [
        ("1599", (1600 - 1970) * 365 - (1972 - 1600) / 4 + 3 - 365),
        ("1600", (1600 - 1970) * 365 - (1972 - 1600) / 4 + 3),
        ("1601", (1600 - 1970) * 365 - (1972 - 1600) / 4 + 3 + 366),
        ("1900", (1900 - 1970) * 365 - (1970 - 1900) / 4),
        ("1901", (1900 - 1970) * 365 - (1970 - 1900) / 4 + 365),
        ("1967", -3 * 365 - 1),
        ("1968", -2 * 365 - 1),
        ("1969", -365),
        ("1970", 0),
        ("1971", 365),
        ("1972", 2 * 365),
        ("1973", 3 * 365 + 1),
        ("1974", 4 * 365 + 1),
        ("2000", (2000 - 1970) * 365 + (2000 - 1972) / 4),
        ("2001", (2000 - 1970) * 365 + (2000 - 1972) / 4 + 366),
        ("2400", (2400 - 1970) * 365 + (2400 - 1972) / 4 - 3),
        ("2401", (2400 - 1970) * 365 + (2400 - 1972) / 4 - 3 + 366),
        (
            "1600-02-29",
            (1600 - 1970) * 365 - (1972 - 1600) / 4 + 3 + 31 + 28,
        ),
        (
            "1600-03-01",
            (1600 - 1970) * 365 - (1972 - 1600) / 4 + 3 + 31 + 29,
        ),
        (
            "2000-02-29",
            (2000 - 1970) * 365 + (2000 - 1972) / 4 + 31 + 28,
        ),
        (
            "2000-03-01",
            (2000 - 1970) * 365 + (2000 - 1972) / 4 + 31 + 29,
        ),
        (
            "2001-03-22",
            (2000 - 1970) * 365 + (2000 - 1972) / 4 + 366 + 31 + 28 + 21,
        ),
    ] {
        assert_eq!(days(string), expected, "{string}");
    }
}

#[test]
fn test_days_to_pydate() {
    for (string, year, month, day) in [
        ("1599", 1599, 1, 1),
        ("1600", 1600, 1, 1),
        ("1601", 1601, 1, 1),
        ("1900", 1900, 1, 1),
        ("1901", 1901, 1, 1),
        ("2000", 2000, 1, 1),
        ("2001", 2001, 1, 1),
        ("1600-02-29", 1600, 2, 29),
        ("1600-03-01", 1600, 3, 1),
        ("2001-03-22", 2001, 3, 22),
    ] {
        assert_eq!(
            convert_datetime_to_pyobject(&unit("D"), days(string)),
            Ok(PyDatetimeValue::Date { year, month, day })
        );
    }
}

#[test]
fn test_pydatetime_creation() {
    for (string, object) in [
        ("1960-03-12", date(1960, 3, 12)),
        ("1999-12-31", date(1999, 12, 31)),
        ("2000-01-01", date(2000, 1, 1)),
        // The clock of the test environment.
        ("today", date(2026, 7, 10)),
    ] {
        assert_eq!(
            make(Datetime, &object, Some("D")),
            Ok(datetime_in(string, "D"))
        );
    }
    // We can give a datetime.date time units.
    assert_eq!(
        make(Datetime, &date(1960, 3, 12), Some("s")),
        Ok(datetime("1960-03-12T00:00:00"))
    );
}

#[test]
fn test_datetime64_item_int64_min_edge_case() {
    for offset in [1, 2, 100, 1000, 10000] {
        let value = i64::MIN + offset;
        assert_eq!(
            convert_datetime_to_pyobject(&unit("D"), value),
            Ok(PyDatetimeValue::Int(value))
        );
    }
}

#[test]
fn test_pyobject_roundtrip() {
    // All datetime types should be able to roundtrip through object.
    let years = [
        "-0001-01-01",
        "-0001-12-31",
        "0000-01-01",
        "0001-01-01",
        "1969-12-31",
        "1970-01-01",
        "9999-12-31",
        "10000-01-01",
    ];
    let numbers = [
        -1_020_040_340,
        -2_942_398,
        -1,
        0,
        1,
        234_523_453,
        1_199_164_176,
    ];
    let check = |time: Time| {
        let meta = &time.dtype.meta;
        let object = match convert_datetime_to_pyobject(meta, time.value).unwrap() {
            PyDatetimeValue::None => TimeObject::None,
            PyDatetimeValue::Int(value) => TimeObject::Integer(Some(value)),
            PyDatetimeValue::Date { year, month, day } => date(year, month, day),
            PyDatetimeValue::Datetime {
                year,
                month,
                day,
                hour,
                minute,
                second,
                microsecond,
            } => date_and_time([year, month, day, hour, minute, second, microsecond]),
        };
        let (_, value) = convert_pyobject_to_datetime(
            Some(*meta),
            &object,
            Casting::SameKind,
            &mut environment(),
        )
        .unwrap();
        assert_eq!(value, time.value, "{time:?}");
    };
    // With date units.
    for unit in ["D", "W", "M", "Y"] {
        for value in numbers.into_iter().chain([NAT]) {
            check(time(Datetime, value, unit));
        }
        for string in years {
            check(datetime_in(string, unit));
        }
    }
    // With time units.
    for unit in ["as", "16fs", "ps", "us", "300as", "20us"] {
        for value in numbers.into_iter().chain([NAT]) {
            check(time(Datetime, value, unit));
        }
        for string in years {
            let last = string == "1969-12-31" || string == "9999-12-31";
            let clock = if last { "T23:59:59.999999" } else { "T00" };
            check(datetime_in(&format!("{string}{clock}"), unit));
        }
    }
}

#[test]
fn test_hours() {
    let value = 60 * 60 * 24 + 60 * 60 * 10;
    let object = convert_datetime_to_pyobject(&unit("s"), value);
    assert!(matches!(
        object,
        Ok(PyDatetimeValue::Datetime { hour: 10, .. })
    ));
}

#[test]
fn test_creation_overflow() {
    let string = "1980-03-23 20:00:00";
    let mut timesteps = datetime_in(string, "s").value;
    for unit in ["ms", "us", "ns"] {
        timesteps *= 1000;
        assert_eq!(datetime_in(string, unit).value, timesteps);
    }
    assert_eq!(timesteps, 322_689_600_000_000_000);

    // np.datetime64(2**64, 'D')
    for kind in [Datetime, Timedelta] {
        let error = make(kind, &TimeObject::Integer(None), Some("D")).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::OverflowError);
    }
}

#[test]
fn test_datetime_y2038() {
    // Parsing on either side of the Y2038 boundary.
    assert_eq!(datetime("2038-01-19T03:14:07").value, (1 << 31) - 1);
    assert_eq!(datetime("2038-01-19T03:14:08").value, 1 << 31);
    // With a manually specified timezone offset.
    assert_eq!(datetime("2038-01-19T04:14:07+0100").value, (1 << 31) - 1);
    assert_eq!(datetime("2038-01-19T04:14:08+0100").value, 1 << 31);
    // A date after Y2038.
    assert_eq!(datetime("2038-01-20T13:21:14").str(), "2038-01-20T13:21:14");
}

#[test]
fn test_limit_symmetry() {
    for unit in UNITS.into_iter().chain(["10D", "2M"]) {
        let limit = |value| time(Datetime, value, unit);
        for (a, b) in [(-BIG, 0), (0, BIG)] {
            assert_eq!(op(Less, limit(a), limit(b)), Value::Bool(true));
        }
    }
}

/// Weeks and 10 days are expected failures in NumPy.
#[test]
fn test_limit_str_roundtrip() {
    for unit in UNITS.into_iter().filter(|&unit| unit != "W") {
        for value in [BIG, -BIG] {
            let limit = time(Datetime, value, unit);
            assert_eq!(datetime_in(&limit.str(), unit), limit);
        }
    }
}

#[test]
fn test_days_to_date_roundtrip() {
    for (days, expected) in [
        // The fast path is for this range.
        (-12_699_422, "-32800-03-01"),
        (-12_699_421, "-32800-03-02"),
        (1_061_042_400, "2907005-06-04"),
        (1_061_042_401, "2907005-06-05"),
        // Just outside.
        (-12_699_423, "-32800-02-29"),
        (1_061_042_402, "2907005-06-06"),
        // Typical dates near epoch for sanity.
        (0, "1970-01-01"),
        (-1, "1969-12-31"),
        (1, "1970-01-02"),
        // Leap year boundaries.
        (10957, "2000-01-01"),
        (11016, "2000-02-29"),
        (11017, "2000-03-01"),
        (-25567, "1900-01-01"),
    ] {
        let date = time(Datetime, days, "D");
        assert_eq!(date.str(), expected);
        assert_eq!(datetime_in(expected, "D"), date);
    }
}

/// `test_datetime_hash_*`
#[test]
fn test_datetime_hash() {
    // In NumPy, two NaTs have different hashes.
    assert_eq!(nat(Datetime, "generic").hash(), HashKey::Identity);

    let same_hash = |first: Time, units: &[&str], collides_with_next: bool| {
        for unit in units {
            let second = make(Datetime, &first.object(), Some(unit)).unwrap();
            assert_equal(first, second);
            assert_eq!(first.hash(), second.hash(), "{first:?} {unit}");
            let next = time(Datetime, second.value + 1, unit);
            assert_eq!(first.hash() == next.hash(), collides_with_next);
        }
    };
    // 2015-01-01
    same_hash(time(Datetime, 2348, "W"), &UNITS[..9], false);
    // -002-01-01
    same_hash(time(Datetime, -102_894, "W"), &UNITS[..9], false);
    same_hash(
        time(Datetime, 3, "m"),
        &["m", "s", "ms", "us", "ns", "ps", "fs"],
        false,
    );
    same_hash(time(Datetime, 3, "ns"), &["ns", "ps", "fs", "as"], false);
    // 11552-09-04
    for week in 500_000..500_010 {
        same_hash(time(Datetime, week, "W"), &UNITS[2..9], false);
    }

    // The hash of a time that Python can represent is that of the Python object, even if
    // the unit makes it a date.
    let object = convert_datetime_to_pyobject(&unit("us"), datetime_in("2015-01-01", "us").value);
    assert_eq!(datetime("2015").hash(), HashKey::Datetime(object.unwrap()));
}

/// `test_timedelta_hash_*`
#[test]
fn test_timedelta_hash() {
    let error = timedelta_hash_key(&DatetimeMetaData::GENERIC, 123).unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::ValueError);

    let same_hash = |first: Time, units: &[&str]| {
        for unit in units {
            let second = make(Timedelta, &first.object(), Some(unit)).unwrap();
            assert_equal(first, second);
            assert_eq!(first.hash(), second.hash(), "{first:?} {unit}");
            assert_ne!(first.hash(), timedelta(second.value + 1, unit).hash());
        }
    };
    same_hash(timedelta(45, "Y"), &["Y", "M"]);
    same_hash(timedelta(10, "W"), &UNITS[2..9]);
    same_hash(timedelta(3, "ms"), &UNITS[7..]);
    for weeks in 500_000..500_010 {
        same_hash(timedelta(weeks, "W"), &UNITS[2..9]);
    }

    let object = convert_timedelta_to_pyobject(&unit("us"), 10 * 7 * 86_400_000_000).unwrap();
    assert_eq!(
        object,
        PyTimedeltaValue::Timedelta {
            days: 70,
            seconds: 0,
            microseconds: 0
        }
    );
    assert_eq!(timedelta(10, "W").hash(), HashKey::Timedelta(object));
}

/// From `_core/tests/test_deprecations.py`.
#[test]
fn test_raise_warning_for_timedelta_with_generic_unit() {
    for object in [
        TimeObject::Integer(Some(3)),
        TimeObject::Integer(Some(10)),
        text("NaT"),
    ] {
        assert_eq!(
            construct(Timedelta, &object, None).1,
            [DatetimeWarning::GenericUnit]
        );
        assert_eq!(construct(Timedelta, &object, Some("s")).1, []);
    }
    let warning = DatetimeWarning::GenericUnit;
    assert_eq!(warning.category().name(), "DeprecationWarning");
    assert!(
        warning
            .message()
            .starts_with("The 'generic' unit for NumPy timedelta is deprecated")
    );
}

// ---------------------------------------------------------------------------------
// Casts
// ---------------------------------------------------------------------------------

#[test]
fn test_cast_overflow() {
    let overflows = |result: Result<Time>| {
        let error = result.unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::OverflowError);
        assert!(error.to_string().starts_with("Overflow"), "{error}");
    };
    for result in [
        datetime("1971-01-01 00:00:00.000000000000000").astype("D"),
        datetime("2014").astype("fs"),
    ] {
        let error = result.unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::OverflowError);
    }

    // test_cast_overflow_safe_unit_conversion: the fast path for linear units.
    overflows(datetime_in("2367-12-31 12:00:00", "h").astype("ns"));
    overflows(datetime_in("3000-01-01", "s").astype("ns"));
    // To coarser units near INT64_MIN.
    overflows(time(Datetime, i64::MIN + 1, "s").astype("m"));
    overflows(datetime_in("0001-01-01", "s").astype("ns"));

    // Timedeltas, both as array casts and by the constructor.
    overflows(timedelta(1 << 62, "s").astype("ns"));
    overflows(make(
        Timedelta,
        &timedelta(1 << 62, "s").object(),
        Some("ns"),
    ));
    assert_eq!(
        timedelta(9_223_372_036, "s").astype("ns"),
        Ok(timedelta(9_223_372_036_000_000_000, "ns"))
    );
    overflows(timedelta(9_223_372_037, "s").astype("ns"));
    overflows(timedelta(-9_223_372_037, "s").astype("ns"));
    assert_eq!(nat(Timedelta, "s").astype("ns"), Ok(nat(Timedelta, "ns")));

    // Valid conversions near the boundary should still work.
    for date in ["2000-01-01", "2020-01-01", "2020-06-15", "NaT"] {
        assert_eq!(
            datetime_in(date, "s").astype("ns"),
            Ok(datetime_in(date, "ns"))
        );
    }
    let last = time(Datetime, 9_223_372_036, "s");
    assert_equal(last.astype("ns").unwrap(), last);
    overflows(time(Datetime, 9_223_372_037, "s").astype("ns"));

    // With a multiplier.
    assert_eq!(
        time(Datetime, 3, "2s").astype("s"),
        Ok(time(Datetime, 6, "s"))
    );
    overflows(time(Datetime, BIG / 2, "2s").astype("ns"));
}

#[test]
fn test_datetime_string_conversion() {
    let dates = ["2011-03-16", "1920-01-01", "2013-05-19"];
    let expected = dates.map(days);
    for encoding in [StringEncoding::Bytes, StringEncoding::Ucs4] {
        let (meta, values) = strings_to_datetimes(&dates, encoding, None).unwrap();
        assert_eq!((meta, &values[..]), (unit("D"), &expected[..]));
        // As long as needed, and as in gh-9712 longer than that.
        for chars in [None, Some(10), Some(128)] {
            assert_eq!(
                times_to_strings(Datetime, "D", &expected, encoding, chars),
                Ok(dates.map(str::to_owned).to_vec())
            );
        }
    }
}

/// `test_time_byteswapping` and `test_time_byteswapped_cast`.
#[test]
fn test_time_byteswapped_cast() {
    for (kind, from, to) in [
        (Datetime, "Y", "Y"),
        (Timedelta, "D", "D"),
        (Datetime, "s", "D"),
        (Timedelta, "s", "ns"),
    ] {
        let values = [2017, NAT];
        let cast = TimeCast::new(kind, &unit(from), &unit(to)).unwrap();
        let mut expected = [0; 2];
        cast.convert_slice(&values, &mut expected).unwrap();
        for (swap_from, swap_to) in [(true, false), (false, true), (true, true)] {
            let input = values.map(|value| if swap_from { value.swap_bytes() } else { value });
            let mut output = [0i64; 2];
            let source = Source {
                ptr: input.as_ptr().cast(),
                stride: 8,
                swapped: swap_from,
            };
            let target = Target {
                ptr: output.as_mut_ptr().cast(),
                stride: 8,
                swapped: swap_to,
            };
            // SAFETY: both arrays have two elements.
            unsafe { cast.run(source, target, 2) }.unwrap();
            let output = output.map(|value| if swap_to { value.swap_bytes() } else { value });
            assert_eq!(output, expected);
        }
    }
}

#[test]
fn test_month_truncation() {
    for (month, last) in [
        ("1945-03", "1945-03-31"),
        ("1969-11", "1969-11-30T23:59:59.99999"),
        ("1969-12", "1969-12-31T23:59:59.99999"),
        ("1970-01", "1970-01-31T23:59:59.99999"),
        ("1980-02", "1980-02-29T23:59:59.99999"),
    ] {
        assert_eq!(datetime_in(last, "M"), datetime(month));
        assert_eq!(datetime(last).astype("M"), Ok(datetime(month)));
    }
}

#[test]
fn test_cast_to_truncated_string_doesnt_overflow() {
    assert_eq!(
        times_to_strings(Timedelta, "D", &[1, -2, 1], StringEncoding::Ucs4, Some(1)),
        Ok(vec!["1".to_owned(), "-".to_owned(), "1".to_owned()])
    );
}

// ---------------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------------

#[test]
fn test_string_parser_variants() {
    for (string, expected, with_zone) in [
        // Allow space instead of 'T' between date and time.
        ("1980-02-29 01:02:03", "1980-02-29T01:02:03", false),
        // Allow positive years, and negative ones.
        ("+1980-02-29 01:02:03", "+1980-02-29T01:02:03", false),
        ("-1980-02-29 01:02:03", "-1980-02-29T01:02:03", false),
        // UTC specifier.
        ("+1980-02-29 01:02:03Z", "+1980-02-29T01:02:03", true),
        ("-1980-02-29 01:02:03Z", "-1980-02-29T01:02:03", true),
        // Time zone offset.
        ("1980-02-29 00:32:03-0130", "1980-02-29T02:02:03", true),
        ("1980-02-29 00:02:03+01:30", "1980-02-28T22:32:03", true),
        (
            "1980-02-29 00:32:03.506-02",
            "1980-02-29T02:32:03.506",
            true,
        ),
        ("1977-03-02T12:30-0230", "1977-03-02T15:00", true),
    ] {
        let (value, warnings) = construct(Datetime, &text(string), Some("s"));
        assert_eq!(value, Ok(datetime_in(expected, "s")), "{string}");
        assert_eq!(warnings.contains(&DatetimeWarning::Timezone), with_zone);
    }
}

#[test]
fn test_string_parser_error_check() {
    let check = |string, warns| {
        let (result, warnings) = construct(Datetime, &text(string), Some("us"));
        let error = result.unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::ValueError, "{string}");
        assert_eq!(
            warnings.contains(&DatetimeWarning::Timezone),
            warns,
            "{string}"
        );
    };
    for string in [
        // Arbitrary bad string.
        "badvalue",
        // Character after year must be '-'.
        "1980X",
        // Cannot have trailing '-'.
        "1980-",
        // Month must be in range [1,12] and have two digits.
        "1980-00",
        "1980-13",
        "1980-1",
        "1980-1-02",
        "1980-Mor",
        // Cannot have trailing '-'.
        "1980-01-",
        // Day must be in range [1,len(month)].
        "1980-01-0",
        "1980-01-00",
        "1980-01-32",
        "1979-02-29",
        "1980-02-30",
        "1980-03-32",
        "1980-04-31",
        "1980-05-32",
        "1980-06-31",
        "1980-07-32",
        "1980-08-32",
        "1980-09-31",
        "1980-10-32",
        "1980-11-31",
        "1980-12-32",
        // Cannot have trailing characters.
        "1980-02-03%",
        "1980-02-03 q",
        // Hours must be in range [0, 23].
        "1980-02-03 25",
        "1980-02-03T25",
        "1980-02-03 24:01",
        "1980-02-03T24:01",
        "1980-02-03 -1",
        // No trailing ':'.
        "1980-02-03 01:",
        // Minutes must be in range [0, 59].
        "1980-02-03 01:-1",
        "1980-02-03 01:60",
        "1980-02-03 01:60:",
        // Seconds must be in range [0, 59].
        "1980-02-03 01:10:-1",
        "1980-02-03 01:01:60",
    ] {
        check(string, false);
    }
    // Timezone offset must be within a reasonable range.
    for string in [
        "1980-02-03 01:01:00+0661",
        "1980-02-03 01:01:00+2500",
        "1980-02-03 01:01:00-0070",
        "1980-02-03 01:01:00-3000",
        "1980-02-03 01:01:00-25:00",
    ] {
        check(string, true);
    }
}

#[test]
fn test_datetime_as_string() {
    // All the units with default string conversion.
    for (string, unit, expected) in [
        ("1959-10-13", "Y", "1959"),
        ("1959-10-13", "M", "1959-10"),
        ("1959-10-13", "D", "1959-10-13"),
        (
            "1959-10-13T12:34:56.789012345678901234",
            "h",
            "1959-10-13T12",
        ),
        (
            "1959-10-13T12:34:56.789012345678901234",
            "m",
            "1959-10-13T12:34",
        ),
        (
            "1959-10-13T12:34:56.789012345678901234",
            "s",
            "1959-10-13T12:34:56",
        ),
        (
            "1959-10-13T12:34:56.789012345678901234",
            "ms",
            "1959-10-13T12:34:56.789",
        ),
        (
            "1959-10-13T12:34:56.789012345678901234",
            "\u{3bc}s",
            "1959-10-13T12:34:56.789012",
        ),
        (
            "1969-12-31T23:34:56.789012345678901234",
            "ns",
            "1969-12-31T23:34:56.789012345",
        ),
        (
            "1969-12-31T23:34:56.789012345678901234",
            "ps",
            "1969-12-31T23:34:56.789012345678",
        ),
        (
            "1969-12-31T23:34:56.789012345678901234",
            "fs",
            "1969-12-31T23:34:56.789012345678901",
        ),
        (
            "1969-12-31T23:59:57.789012345678901234",
            "as",
            "1969-12-31T23:59:57.789012345678901234",
        ),
        (
            "1970-01-01T00:34:56.789012345678901234",
            "ns",
            "1970-01-01T00:34:56.789012345",
        ),
        (
            "1970-01-01T00:34:56.789012345678901234",
            "ps",
            "1970-01-01T00:34:56.789012345678",
        ),
        (
            "1970-01-01T00:34:56.789012345678901234",
            "fs",
            "1970-01-01T00:34:56.789012345678901",
        ),
        (
            "1970-01-01T00:00:05.789012345678901234",
            "as",
            "1970-01-01T00:00:05.789012345678901234",
        ),
    ] {
        let value = datetime_in(string, unit);
        assert_eq!(
            as_string(value, None, Timezone::Naive, Casting::SameKind).as_deref(),
            Ok(expected)
        );
    }

    // String conversion with the unit= parameter.
    let a = datetime_in("2032-07-18T12:23:34.123456", "us");
    for (unit, casting, expected) in [
        ("Y", Casting::Unsafe, "2032"),
        ("M", Casting::Unsafe, "2032-07"),
        ("W", Casting::Unsafe, "2032-07-18"),
        ("D", Casting::Unsafe, "2032-07-18"),
        ("h", Casting::SameKind, "2032-07-18T12"),
        ("m", Casting::SameKind, "2032-07-18T12:23"),
        ("s", Casting::SameKind, "2032-07-18T12:23:34"),
        ("ms", Casting::SameKind, "2032-07-18T12:23:34.123"),
        ("us", Casting::SameKind, "2032-07-18T12:23:34.123456"),
        ("ns", Casting::SameKind, "2032-07-18T12:23:34.123456000"),
        ("ps", Casting::SameKind, "2032-07-18T12:23:34.123456000000"),
        (
            "fs",
            Casting::SameKind,
            "2032-07-18T12:23:34.123456000000000",
        ),
        (
            "as",
            Casting::SameKind,
            "2032-07-18T12:23:34.123456000000000000",
        ),
    ] {
        assert_eq!(
            as_string(a, Some(unit), Timezone::Naive, casting).as_deref(),
            Ok(expected)
        );
    }

    // unit='auto' doesn't split up the date, nor hour and minute.
    for (string, expected) in [
        ("2032-07-18T12:23:34.123456", "2032-07-18T12:23:34.123456"),
        ("2032-07-18T12:23:34.12", "2032-07-18T12:23:34.120"),
        ("2032-07-18T12:23:34", "2032-07-18T12:23:34"),
        ("2032-07-18T12:23:00", "2032-07-18T12:23"),
        ("2032-07-18T12:00:00", "2032-07-18T12:00"),
        ("2032-07-18T00:00:00", "2032-07-18"),
        ("2032-07-01T00:00:00", "2032-07-01"),
        ("2032-01-01T00:00:00", "2032-01-01"),
    ] {
        let value = datetime_in(string, "us");
        assert_eq!(
            as_string(value, Some("auto"), Timezone::Naive, Casting::SameKind).as_deref(),
            Ok(expected)
        );
    }
}

#[test]
fn test_datetime_as_string_timezone() {
    let a = datetime_in("2010-03-15T06:30", "m");
    let b = datetime_in("2010-02-15T06:30", "m");
    let zone = |name: &str| parse_as_string_timezone(name.as_bytes()).unwrap();
    let hours = |hours| Timezone::Offset(60 * hours);
    for (value, timezone, expected) in [
        (a, zone("naive"), "2010-03-15T06:30"),
        (a, zone("UTC"), "2010-03-15T06:30Z"),
        (a, zone("local"), "2010-03-15T06:30+0000"),
        // US/Central, US/Eastern and US/Pacific in summer and in winter.
        (a, hours(-5), "2010-03-15T01:30-0500"),
        (a, hours(-4), "2010-03-15T02:30-0400"),
        (a, hours(-7), "2010-03-14T23:30-0700"),
        (b, hours(-6), "2010-02-15T00:30-0600"),
        (b, hours(-5), "2010-02-15T01:30-0500"),
        (b, hours(-8), "2010-02-14T22:30-0800"),
    ] {
        assert_eq!(
            as_string(value, None, timezone, Casting::SameKind).as_deref(),
            Ok(expected)
        );
    }

    // Dates to strings with a timezone attached is disabled by default.
    let error = as_string(a, Some("D"), hours(-7), Casting::SameKind).unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::TypeError);
    // Check that we can print out the date in the specified time zone.
    for (value, timezone, expected) in [(a, hours(-7), "2010-03-14"), (b, hours(-6), "2010-02-15")]
    {
        assert_eq!(
            as_string(value, Some("D"), timezone, Casting::Unsafe).as_deref(),
            Ok(expected)
        );
    }
}

// ---------------------------------------------------------------------------------
// Ufuncs
// ---------------------------------------------------------------------------------

#[test]
fn test_arithmetic_overflow_raises_add_sub() {
    let datetime = |value| time(Datetime, value, "s");
    let timedelta = |value| timedelta(value, "s");
    // One case for every loop.
    overflows(call(Add, [datetime(BIG - 1), timedelta(2)]));
    overflows(call(Add, [timedelta(2), datetime(BIG - 1)]));
    overflows(call(Subtract, [datetime(-BIG + 1), timedelta(2)]));
    overflows(call(Subtract, [datetime(BIG), datetime(-BIG + 1)]));
    overflows(call(Add, [timedelta(BIG - 1), timedelta(2)]));
    overflows(call(Subtract, [timedelta(-BIG + 1), timedelta(2)]));
    // Overflow that does not wrap onto NaT.
    overflows(call(Add, [timedelta(BIG), timedelta(2)]));
    overflows(call(Add, [timedelta(-BIG), timedelta(-2)]));
}

#[test]
fn test_arithmetic_overflow_raises_multiply() {
    for (value, factor) in [
        (BIG / 2 + 1, 2),
        // Overflow that does not wrap onto NaT.
        (BIG, 2),
        (BIG, -2),
        (2, i64::MIN),
    ] {
        let value = Value::Time(timedelta(value, "s"));
        overflows(call(Multiply, [value, Value::Int(factor)]));
        overflows(call(Multiply, [Value::Int(factor), value]));
    }
}

#[test]
fn test_arithmetic_result_equals_nat_raises() {
    let value = |value| Value::Time(timedelta(value, "s"));
    overflows(call(Add, [value(-BIG), value(-1)]));
    overflows(call(Subtract, [value(-BIG), value(1)]));
    overflows(call(Multiply, [value(-(1 << 62)), Value::Int(2)]));
}

#[test]
fn test_arithmetic_nat_propagation() {
    let dt = Value::Time(time(Datetime, 0, "s"));
    let td = Value::Time(timedelta(2, "s"));
    let nat_dt = Value::Time(nat(Datetime, "s"));
    let nat_td = Value::Time(nat(Timedelta, "s"));
    let big_td = Value::Time(timedelta(BIG, "s"));
    for (ufunc, a, b) in [
        (Add, nat_dt, td),
        (Add, td, nat_dt),
        (Add, dt, nat_td),
        (Subtract, nat_dt, td),
        (Subtract, nat_dt, dt),
        (Add, nat_td, td),
        (Subtract, nat_td, td),
        (Multiply, nat_td, Value::Int(5)),
        (Multiply, Value::Int(5), nat_td),
        // Yields NaT even if the other value would overflow.
        (Add, nat_dt, big_td),
        (Add, big_td, nat_td),
        (Multiply, nat_td, Value::Int(BIG)),
    ] {
        assert_eq!(op(ufunc, a, b).time().value, NAT);
    }
}

#[test]
fn test_arithmetic_valid_boundary() {
    let one = timedelta(1, "s");
    assert_equal(
        op(Add, time(Datetime, BIG - 1, "s"), one).time(),
        time(Datetime, BIG, "s"),
    );
    assert_equal(
        op(Add, timedelta(BIG - 1, "s"), one).time(),
        timedelta(BIG, "s"),
    );
    let small = timedelta(3, "s");
    assert_equal(op(Multiply, small, 7).time(), timedelta(21, "s"));
    assert_equal(op(Multiply, 7, small).time(), timedelta(21, "s"));
}

#[test]
fn test_compare_generic_nat() {
    let generic = nat(Datetime, "generic");
    let sum = op(Add, datetime("2000"), nat(Timedelta, "generic"));
    for (a, b) in [
        (generic, sum.time()),
        (generic, nat(Datetime, "us")),
        (nat(Datetime, "us"), generic),
    ] {
        assert_eq!(op(NotEqual, a, b), Value::Bool(true));
    }
}

#[test]
fn test_different_unit_comparison() {
    let equal = |a: Time, b: Time| assert_eq!(op(Equal, a, b), Value::Bool(true), "{a:?} {b:?}");
    // Some years with date units.
    for unit1 in ["Y", "M", "D"] {
        for unit2 in ["Y", "M", "D"] {
            for year in ["1945", "1970", "9999"] {
                equal(datetime_in(year, unit1), datetime_in(year, unit2));
            }
            equal(
                datetime_in("10000", unit1),
                datetime_in("10000-01-01", unit2),
            );
        }
    }
    // Some datetimes with time units.
    for unit1 in ["6h", "h", "m", "s", "10ms", "ms", "us"] {
        for unit2 in ["h", "m", "s", "ms", "us"] {
            for date in [
                "1945-03-12T18",
                "1970-03-12T18",
                "9999-03-12T18",
                "10000-01-01T00",
            ] {
                equal(datetime_in(date, unit1), datetime_in(date, unit2));
            }
        }
    }
    // Some days with units that won't overflow.
    for unit1 in ["D", "12h", "h", "m", "s", "4s", "ms", "us"] {
        for unit2 in ["D", "h", "m", "s", "ms", "us"] {
            for date in ["1932-02-17", "10000-04-27"] {
                let first = datetime(date).astype(unit1).unwrap();
                let second = datetime(&format!("{date}T00:00:00")).astype(unit2).unwrap();
                equal(first, second);
            }
        }
    }
    // Shouldn't be able to compare datetime and timedelta.
    assert_eq!(
        call(Less, [datetime("2012-12-21"), timedelta(3, "D")]),
        Err(Failure::BinaryError)
    );
}

#[test]
fn test_datetime_like() {
    for value in [timedelta(3, "4D"), datetime("2012-12-21")] {
        let (ones, _) = call(OnesLike, [value]).unwrap();
        assert_eq!(ones, [Value::Time(Time { value: 1, ..value })]);
    }
}

#[test]
fn test_datetime_add() {
    let dta = datetime("2012-12-21");
    let dtb = datetime("2012-12-24");
    let dtc = datetime("2012-12-21T11");
    let dtnat = nat(Datetime, "D");
    let (tda, tdb) = (timedelta(3, "D"), timedelta(11, "h"));
    let tdc = timedelta(3 * 24 + 11, "h");
    let check = |a: Value, b: Value, expected: Time| assert_eq!(op(Add, a, b), expected.into());

    // m8 + m8
    check(tda.into(), tdb.into(), tdc);
    // m8 + bool, m8 + int, and the other way around
    check(tdb.into(), true.into(), timedelta(12, "h"));
    check(tdb.into(), (3 * 24).into(), tdc);
    check(false.into(), tdb.into(), tdb);
    check((3 * 24).into(), tdb.into(), tdc);
    // M8 + bool, M8 + int, and the other way around
    check(dta.into(), true.into(), datetime("2012-12-22"));
    check(dtnat.into(), true.into(), dtnat);
    check(dta.into(), 3.into(), dtb);
    check(dtnat.into(), 3.into(), dtnat);
    check(false.into(), dta.into(), dta);
    check(false.into(), dtnat.into(), dtnat);
    check(3.into(), dta.into(), dtb);
    check(3.into(), dtnat.into(), dtnat);
    // M8 + m8, m8 + M8
    check(dta.into(), tda.into(), dtb);
    check(dtnat.into(), tda.into(), dtnat);
    check(tda.into(), dta.into(), dtb);
    check(tda.into(), dtnat.into(), dtnat);
    // The result goes to higher precision.
    check(dta.into(), tdb.into(), dtc);
    check(tdb.into(), dta.into(), dtc);
    // M8 + M8
    assert_eq!(call(Add, [dta, dtb]), Err(Failure::BinaryError));
}

#[test]
fn test_datetime_subtract() {
    let dta = datetime("2012-12-21");
    let dtb = datetime("2012-12-24");
    let dtc = datetime("1940-12-24");
    let dtd = datetime("1940-12-24T00");
    let dte = datetime("1940-12-23T13");
    let dtnat = nat(Datetime, "D");
    let (tda, tdb) = (timedelta(3, "D"), timedelta(11, "h"));
    let tdc = timedelta(3 * 24 - 11, "h");
    let check =
        |a: Value, b: Value, expected: Time| assert_eq!(op(Subtract, a, b), expected.into());

    // m8 - m8
    check(tda.into(), tdb.into(), tdc);
    check(tdb.into(), tda.into(), timedelta(-tdc.value, "h"));
    // m8 - bool, m8 - int, and the other way around
    check(tdc.into(), true.into(), timedelta(tdc.value - 1, "h"));
    check(tdc.into(), (3 * 24).into(), timedelta(-11, "h"));
    check(false.into(), tdb.into(), timedelta(-11, "h"));
    check((3 * 24).into(), tdb.into(), tdc);
    // M8 - bool, M8 - int
    check(dtb.into(), true.into(), datetime("2012-12-23"));
    check(dtnat.into(), true.into(), dtnat);
    check(dtb.into(), 3.into(), dta);
    check(dtnat.into(), 3.into(), dtnat);
    // M8 - m8
    check(dtb.into(), tda.into(), dta);
    check(dtnat.into(), tda.into(), dtnat);
    // The result goes to higher precision.
    check(dtc.into(), tdb.into(), dte);
    check(dtc.into(), dtd.into(), timedelta(0, "h"));
    check(dtd.into(), dtc.into(), timedelta(0, "h"));
    // m8 - M8, bool - M8, int - M8
    assert_eq!(call(Subtract, [tda, dta]), Err(Failure::BinaryError));
    for number in [Value::Bool(false), Value::Int(3)] {
        assert_eq!(
            call(Subtract, [number, dta.into()]),
            Err(Failure::BinaryError)
        );
    }
}

#[test]
fn test_datetime_multiply() {
    let dta = Value::Time(datetime("2012-12-21"));
    let hours = |value| Value::Time(timedelta(value, "h"));
    // m8 * int, m8 * float, and the other way around
    for (factor, expected) in [(Value::Int(2), 12), (Value::Float(1.5), 9)] {
        assert_eq!(op(Multiply, hours(6), factor), hours(expected));
        assert_eq!(op(Multiply, factor, hours(6)), hours(expected));
    }
    // m8 * m8, and everything with M8
    for (a, b) in [
        (hours(6), hours(9)),
        (dta, hours(6)),
        (hours(6), dta),
        (dta, Value::Int(2)),
        (Value::Int(2), dta),
        (dta, Value::Float(1.5)),
        (Value::Float(1.5), dta),
    ] {
        assert_eq!(call(Multiply, [a, b]), Err(Failure::BinaryError));
    }

    // NaTs
    let seconds = |value| Value::Time(timedelta(value, "s"));
    let nat = Value::Time(nat(Timedelta, "s"));
    for (a, b) in [
        (nat, Value::Int(2)),
        (nat, Value::Int(0)),
        (nat, Value::Float(2.0)),
        (nat, Value::Float(0.0)),
        (seconds(1), Value::Float(f64::INFINITY)),
        (seconds(0), Value::Float(f64::INFINITY)),
        (nat, Value::Float(f64::INFINITY)),
        (seconds(1), Value::Float(f64::NAN)),
        (seconds(0), Value::Float(f64::NAN)),
        (nat, Value::Float(f64::NAN)),
    ] {
        assert_eq!(op(Multiply, a, b), nat);
        assert_eq!(op(Multiply, b, a), nat);
    }
}

#[test]
fn test_timedelta_floor_divide() {
    for (a, b, expected) in [
        // Rounds down.
        (timedelta(7, "s"), timedelta(4, "s"), 1),
        (timedelta(7, "s"), timedelta(-4, "s"), -2),
        (timedelta(8, "s"), timedelta(-4, "s"), -2),
        // Different units.
        (timedelta(1, "m"), timedelta(31, "s"), 1),
        (timedelta(2, "Y"), timedelta(13, "M"), 1),
        // test_generic_timedelta_floor_divide
        (timedelta(1890, "generic"), timedelta(31, "generic"), 60),
        // test_timedelta_floor_div_precision: more than a double can represent.
        (
            timedelta(9_007_199_254_740_993, "generic"),
            timedelta(1, "generic"),
            9_007_199_254_740_993,
        ),
        (
            timedelta(9_007_199_254_740_999, "generic"),
            timedelta(-2, "generic"),
            -4_503_599_627_370_500,
        ),
    ] {
        assert_eq!(op(FloorDivide, a, b), Value::Int(expected));
        // test_timedelta_divmod and test_generic_timedelta_divmod
        let expected = [op(FloorDivide, a, b), op(Remainder, a, b)];
        assert_eq!(call(Divmod, [a, b]).unwrap().0, expected);
    }
}

/// `test_timedelta_floor_div_warnings` and `test_timedelta_divmod_warnings`.
#[test]
fn test_timedelta_floor_div_warnings() {
    for (a, b, flag) in [
        (
            timedelta(10, "us"),
            timedelta(0, "us"),
            FpFlags::DIVIDE_BY_ZERO,
        ),
        (nat(Timedelta, "us"), timedelta(50, "us"), FpFlags::INVALID),
        // The smallest integer is NaT.
        (
            timedelta(i64::MIN, "s"),
            timedelta(-1, "s"),
            FpFlags::INVALID,
        ),
    ] {
        assert_eq!(call(FloorDivide, [a, b]), Ok((vec![Value::Int(0)], flag)));
        let nat = Value::Time(Time { value: NAT, ..a });
        assert_eq!(call(Divmod, [a, b]), Ok((vec![Value::Int(0), nat], flag)));
    }
}

/// `test_timedelta_floor_div_error`, `test_timedelta_divmod_typeerror` and
/// `test_timedelta_modulus_error`.
#[test]
fn test_timedelta_floor_div_error() {
    for ufunc in [FloorDivide, Remainder, Divmod] {
        for (a, b) in [
            (timedelta(7, "Y"), timedelta(3, "s")),
            (timedelta(7, "M"), timedelta(1, "D")),
        ] {
            let Err(Failure::Time(error)) = call(ufunc, [a, b]) else {
                panic!("{ufunc:?} of {a:?} and {b:?} did not fail");
            };
            assert_eq!(error.exception(), ExceptionClass::TypeError);
            assert!(error.to_string().contains("common metadata divisor"));
        }
    }
}

#[test]
fn test_datetime_divide() {
    let dta = Value::Time(datetime("2012-12-21"));
    let hours = |value| Value::Time(timedelta(value, "h"));
    let (tda, tdb, tdc) = (hours(6), hours(9), hours(12));
    let tdd = Value::Time(timedelta(6, "m"));
    for (a, b, expected) in [
        // m8 / int, m8 / float
        (tdc, Value::Int(2), tda),
        (tda, Value::Float(0.5), tdc),
        // m8 / m8
        (tda, tdb, Value::Float(6.0 / 9.0)),
        (tdb, tda, Value::Float(9.0 / 6.0)),
        (tda, tdd, Value::Float(60.0)),
        (tdd, tda, Value::Float(1.0 / 60.0)),
    ] {
        assert_eq!(op(Divide, a, b), expected);
    }
    for (a, b) in [
        // int / m8, float / m8
        (Value::Int(2), tdb),
        (Value::Float(0.5), tdb),
        // Everything with M8
        (dta, tda),
        (tda, dta),
        (dta, Value::Int(2)),
        (Value::Int(2), dta),
        (dta, Value::Float(1.5)),
        (Value::Float(1.5), dta),
    ] {
        assert_eq!(call(Divide, [a, b]), Err(Failure::BinaryError));
    }

    // NaTs, and division by inf and nan
    let one = Value::Time(timedelta(1, "generic"));
    let zero = Value::Time(timedelta(0, "generic"));
    let nat = Value::Time(nat(Timedelta, "generic"));
    for (a, b, expected) in [
        (one, Value::Int(0), nat),
        (zero, Value::Int(0), nat),
        (nat, Value::Int(0), nat),
        (nat, Value::Int(2), nat),
        (one, Value::Float(0.0), nat),
        (zero, Value::Float(0.0), nat),
        (nat, Value::Float(0.0), nat),
        (nat, Value::Float(2.0), nat),
        (one, Value::Float(f64::INFINITY), zero),
        (zero, Value::Float(f64::INFINITY), zero),
        (nat, Value::Float(f64::INFINITY), nat),
        (one, Value::Float(f64::NAN), nat),
        (zero, Value::Float(f64::NAN), nat),
        (nat, Value::Float(f64::NAN), nat),
    ] {
        assert_eq!(op(Divide, a, b), expected);
    }
}

/// From `_core/tests/test_umath.py`.
#[test]
fn test_division_int_timedelta() {
    let years = |value| Value::Time(timedelta(value, "Y"));
    let months = |value| Value::Time(timedelta(value, "M"));
    for (dividend, divisor, quotient) in [
        (years(2), months(2), Value::Int(12)),
        (years(2), months(-2), Value::Int(-12)),
        (years(-2), months(2), Value::Int(-12)),
        (years(-2), months(-2), Value::Int(12)),
        (months(2), years(-2), Value::Int(-1)),
        (years(2), Value::Int(2), years(1)),
        (years(2), Value::Int(-2), years(-1)),
        (years(-2), Value::Int(2), years(-1)),
        (years(-2), Value::Int(-2), years(1)),
        (years(-2), Value::Int(-3), years(0)),
    ] {
        assert_eq!(
            call(FloorDivide, [dividend, divisor]),
            Ok((vec![quotient], FpFlags::NONE))
        );
    }
    for (divisor, quotient) in [(months(0), Value::Int(0)), (Value::Int(0), years(NAT))] {
        assert_eq!(
            call(FloorDivide, [years(2), divisor]),
            Ok((vec![quotient], FpFlags::DIVIDE_BY_ZERO))
        );
    }
}

#[test]
fn test_timedelta_modulus() {
    for (a, b, expected) in [
        // Case from gh-12092.
        (timedelta(7, "s"), timedelta(3, "s"), timedelta(1, "s")),
        // Negative values.
        (timedelta(3, "s"), timedelta(-2, "s"), timedelta(-1, "s")),
        (timedelta(-3, "s"), timedelta(2, "s"), timedelta(1, "s")),
        // Larger values.
        (timedelta(17, "s"), timedelta(22, "s"), timedelta(17, "s")),
        (timedelta(22, "s"), timedelta(17, "s"), timedelta(5, "s")),
        // Different units.
        (timedelta(1, "m"), timedelta(57, "s"), timedelta(3, "s")),
        (
            timedelta(1, "us"),
            timedelta(727, "ns"),
            timedelta(273, "ns"),
        ),
        // NaT is propagated.
        (
            nat(Timedelta, "ns"),
            timedelta(50, "ns"),
            nat(Timedelta, "ns"),
        ),
        // Y % M works.
        (timedelta(2, "Y"), timedelta(22, "M"), timedelta(2, "M")),
    ] {
        assert_eq!(op(Remainder, a, b), expected.into());
    }
    // test_timedelta_modulus_div_by_zero
    assert_eq!(
        call(Remainder, [timedelta(10, "s"), timedelta(0, "s")]),
        Ok((vec![nat(Timedelta, "s").into()], FpFlags::DIVIDE_BY_ZERO))
    );
    // test_timedelta_modulus_type_resolution
    for operands in [
        [timedelta(7, "Y").into(), Value::Int(15)],
        [Value::Float(7.5), timedelta(1, "D").into()],
    ] {
        assert_eq!(call(Remainder, operands), Err(Failure::BinaryError));
    }
}

#[test]
fn test_datetime_compare() {
    let a = datetime("2000-03-12T18:00:00.000000");
    let b = [
        "2000-03-12T18:00:00.000000",
        "2000-03-12T17:59:59.999999",
        "2000-03-12T18:00:00.000001",
        "1970-01-11T12:00:00.909090",
        "2016-01-11T12:00:00.909090",
    ]
    .map(datetime);
    for (ufunc, expected) in [
        (Equal, [1, 0, 0, 0, 0]),
        (NotEqual, [0, 1, 1, 1, 1]),
        (Less, [0, 0, 1, 0, 1]),
        (LessEqual, [1, 0, 1, 0, 1]),
        (Greater, [0, 1, 0, 1, 0]),
        (GreaterEqual, [1, 1, 0, 1, 0]),
    ] {
        assert_eq!(
            b.map(|b| op(ufunc, a, b)),
            expected.map(|value| Value::Bool(value == 1)),
            "{ufunc:?}"
        );
    }
}

#[test]
fn test_datetime_compare_nat() {
    for (nat, other) in [
        (nat(Datetime, "D"), datetime("2000-01-01")),
        (nat(Timedelta, "h"), timedelta(1, "h")),
    ] {
        for (a, b) in [(nat, nat), (nat, other), (other, nat)] {
            for ufunc in [Equal, Less, LessEqual, Greater, GreaterEqual] {
                assert_eq!(op(ufunc, a, b), Value::Bool(false));
            }
            assert_eq!(op(NotEqual, a, b), Value::Bool(true));
        }
    }
}

#[test]
fn test_datetime_minmax() {
    for (large, small, unit) in [
        (
            datetime_in("1999-03-12T13", "2m"),
            datetime_in("1999-03-12T12", "s"),
            "s",
        ),
        (timedelta(3, "h"), timedelta(3 * 3600 - 3, "s"), "s"),
    ] {
        // The metadata of the result should become the GCD of the operand metadata.
        for (ufunc, expected) in [
            (Minimum, small),
            (Fmin, small),
            (Maximum, large),
            (Fmax, large),
        ] {
            assert_eq!(
                op(ufunc, large, small),
                expected.astype(unit).unwrap().into()
            );
        }
        // Viewed as integers, the comparison is opposite because of the units chosen.
        assert!(large.value < small.value);
    }

    // Interaction with NaT.
    let a = datetime_in("1999-03-12T13", "2m");
    let dtnat = nat(Datetime, "h");
    for (x, y) in [(a, dtnat), (dtnat, a)] {
        for ufunc in [Minimum, Maximum] {
            assert_equal(op(ufunc, x, y).time(), dtnat);
        }
        for ufunc in [Fmin, Fmax] {
            assert_equal(op(ufunc, x, y).time(), a);
        }
    }

    // Datetime and timedelta would need an unsafe cast.
    for ufunc in [Minimum, Maximum, Fmin, Fmax] {
        let operands = [timedelta(3, "h"), datetime_in("1999-03-12T12", "s")];
        assert_eq!(call(ufunc, operands), Err(Failure::Cast));
    }
}

#[test]
fn test_datetime_maximum_reduce() {
    let dates = ["2010-01-02", "1999-03-14", "1833-03"].map(days);
    assert_eq!(reduce(Maximum, dtype("M8[D]"), &dates), days("2010-01-02"));
    assert_eq!(reduce(Maximum, dtype("m8[s]"), &[1, 4, 0, 7, 2]), 7);
}

/// `test_isnat`, `test_isfinite_scalar` and `test_isfinite_isinf_isnan_units`.
#[test]
fn test_isnat() {
    for kind in [Datetime, Timedelta] {
        for unit in UNITS {
            for (value, is_nat) in [(123, false), (-321, false), (NAT, true)] {
                let value = time(kind, value, unit);
                for (ufunc, expected) in [
                    (Isnat, is_nat),
                    (Isnan, is_nat),
                    (Isfinite, !is_nat),
                    (Isinf, false),
                ] {
                    let (result, flags) = call(ufunc, [value]).unwrap();
                    assert_eq!(result, [Value::Bool(expected)]);
                    assert!(flags.is_empty());
                }
            }
        }
    }
    // test_isnat_error
    for operand in [
        OperandType::Bool,
        OperandType::Integer,
        OperandType::Uint64,
        OperandType::Float,
        OperandType::Complex,
        OperandType::Object,
        OperandType::String,
        OperandType::Void,
        OperandType::UserDefined,
    ] {
        let error = resolve(Isnat, &[operand]).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::TypeError);
    }
}

// ---------------------------------------------------------------------------------
// Order
// ---------------------------------------------------------------------------------

/// `test_datetime_nat_argsort_stability` and `test_timedelta_nat_argsort_stability`.
#[test]
fn test_nat_argsort_stability() {
    assert!(!ops::sort_less(NAT, NAT));
    for size in [3, 21, 217, 1000] {
        let values = vec![NAT; size];
        let mut order: Vec<usize> = (0..size).collect();
        order.sort_by(|&a, &b| ops::compare(values[a], values[b]));
        assert!(order.into_iter().eq(0..size));
    }
}

#[test]
fn test_datetime_timedelta_sort_nat() {
    for (mut values, expected) in [
        // The example provided in gh-12629.
        ([NAT, 1, 2, 3], [1, 2, 3, NAT]),
        // Multiple NaTs.
        ([NAT, 9, NAT, -707], [-707, 9, NAT, NAT]),
        ([1, -2, 3, NAT], [-2, 1, 3, NAT]),
    ] {
        values.sort_by(|a, b| ops::compare(*a, *b));
        assert_eq!(values, expected);
    }
}

/// `TestArgmaxArgminCommon` in `_core/tests/test_multiarray.py`.
#[test]
fn test_argmax_argmin() {
    let seconds = |dates: &[&str]| -> Vec<i64> {
        dates
            .iter()
            .map(|date| datetime_in(date, "s").value)
            .collect()
    };
    let dates = seconds(&[
        "1923-04-14T12:43:12",
        "1994-06-21T14:43:15",
        "2001-10-15T04:10:32",
        "1995-11-25T16:02:16",
        "2005-01-04T03:14:12",
        "2041-12-03T14:05:03",
    ]);
    assert_eq!(
        (ops::argmax(&dates), ops::argmin(&dates)),
        (Some(5), Some(0))
    );
    // The first NaT wins.
    let dates = seconds(&["2059-03-14T12:43:12", "1996-09-21T14:43:15", "NaT", "NaT"]);
    assert_eq!(
        (ops::argmax(&dates), ops::argmin(&dates)),
        (Some(2), Some(2))
    );
    for (values, expected) in [(&[2, 1, NAT, 3][..], 2), (&[NAT; 3], 0)] {
        assert_eq!(ops::argmax(values), Some(expected));
        assert_eq!(ops::argmin(values), Some(expected));
    }
}

// ---------------------------------------------------------------------------------
// Ranges
// ---------------------------------------------------------------------------------

#[test]
fn test_datetime_arange() {
    let check =
        |start, stop, step: Option<TimeObject<'_>>, dtype: &str, first, unit, expected: &[i64]| {
            let (range, values) = arange(Some(start), Some(stop), step, Some(dtype)).unwrap();
            assert_eq!(range.dtype, TimeType::datetime(self::unit(unit)));
            let first = datetime_in(first, unit).value;
            let expected: Vec<i64> = expected.iter().map(|offset| first + offset).collect();
            assert_eq!(values, expected);
        };
    let int = |value| TimeObject::Integer(Some(value));

    // With two datetimes provided as strings.
    let (start, stop) = (text("2010-01-05"), text("2010-01-10"));
    check(
        start,
        stop,
        None,
        "M8[D]",
        "2010-01-05",
        "D",
        &[0, 1, 2, 3, 4],
    );
    let (start, stop) = (text("1950-02-10"), text("1950-02-06"));
    let offsets = [0, -1, -2, -3];
    check(
        start,
        stop,
        Some(int(-1)),
        "M8[D]",
        "1950-02-10",
        "D",
        &offsets,
    );

    // The unit should be detected as months here.
    let (start, stop) = (text("1969-05"), text("1970-05"));
    let offsets = [0, 2, 4, 6, 8, 10];
    check(start, stop, Some(int(2)), "M8", "1969-05", "M", &offsets);

    // datetime, integer|timedelta works as well and produces (start, start + stop).
    let offsets = [0, 3, 6, 9, 12, 15];
    check(
        text("1969"),
        int(18),
        Some(int(3)),
        "M8",
        "1969",
        "Y",
        &offsets,
    );
    let offsets = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20];
    let step = Some(timedelta(2, "generic").object());
    check(
        text("1969-12-19"),
        int(22),
        step,
        "M8",
        "1969-12-19",
        "D",
        &offsets,
    );

    let fails = |start: Time, stop: Time, step: Option<Time>| {
        let step = step.map(|step| step.object());
        arange(Some(start.object()), Some(stop.object()), step, None)
            .unwrap_err()
            .exception()
    };
    // Step of 0 is disallowed.
    let today = datetime("today");
    let end = op(Add, today, timedelta(3, "D")).time();
    assert_eq!(
        fails(today, end, Some(timedelta(0, "D"))),
        ExceptionClass::ValueError
    );
    // Promotion across nonlinear unit boundaries is disallowed.
    assert_eq!(
        fails(datetime("2011-03-01"), timedelta(5, "M"), None),
        ExceptionClass::TypeError
    );
    assert_eq!(
        fails(datetime_in("2012-02-03T14", "s"), timedelta(5, "Y"), None),
        ExceptionClass::TypeError
    );
}

#[test]
fn test_datetime_arange_no_dtype() {
    let d = datetime("2010-01-04");
    let next = op(Add, d, timedelta(1, "D")).time();
    let (range, values) = arange(Some(d.object()), Some(next.object()), None, None).unwrap();
    assert_eq!((range.dtype, &values[..]), (d.dtype, &[d.value][..]));
    // Without a start value.
    let error = arange(Some(d.object()), None, None, None).unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::ValueError);
}

#[test]
fn test_timedelta_arange() {
    let int = |value| Some(TimeObject::Integer(Some(value)));
    let object = |value, unit| Some(timedelta(value, unit).object());

    let (range, values) = arange(int(3), int(10), None, Some("m8[s]")).unwrap();
    assert_eq!(range.dtype, dtype("m8[s]"));
    assert_eq!(values, [3, 4, 5, 6, 7, 8, 9]);

    let (range, values) =
        arange(object(3, "s"), object(10, "s"), object(2, "s"), Some("m8")).unwrap();
    assert_eq!(range.dtype, dtype("m8[s]"));
    assert_eq!(values, [3, 5, 7, 9]);

    // Step of 0 is disallowed.
    let error = arange(object(0, "s"), object(5, "s"), object(0, "s"), None).unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::ValueError);
    // Promotion across nonlinear unit boundaries is disallowed.
    for (start, stop) in [
        (object(0, "D"), object(5, "M")),
        (object(0, "Y"), object(5, "D")),
    ] {
        let error = arange(start, stop, None, None).unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::TypeError);
    }

    // test_timedelta_arange_no_dtype
    let (_, values) = arange(object(5, "D"), object(6, "D"), None, None).unwrap();
    assert_eq!(values, [5]);
    let (_, values) = arange(object(5, "D"), None, None, None).unwrap();
    assert_eq!(values, [0, 1, 2, 3, 4]);
}

// ---------------------------------------------------------------------------------
// Business days
// ---------------------------------------------------------------------------------

#[test]
fn test_datetime_busday_offset() {
    for (mask, date, offset, roll, expected) in [
        // First Monday in June, and the last one.
        ("Mon", "2011-06", 0, "forward", "2011-06-06"),
        ("Mon", "2011-07", -1, "forward", "2011-06-27"),
        // Default M-F business days, different roll modes.
        ("1111100", "2010-08", 0, "backward", "2010-07-30"),
        ("1111100", "2010-08", 0, "preceding", "2010-07-30"),
        ("1111100", "2010-08", 0, "modifiedpreceding", "2010-08-02"),
        ("1111100", "2010-08", 0, "modifiedfollowing", "2010-08-02"),
        ("1111100", "2010-08", 0, "forward", "2010-08-02"),
        ("1111100", "2010-08", 0, "following", "2010-08-02"),
        ("1111100", "2010-10-30", 0, "following", "2010-11-01"),
        (
            "1111100",
            "2010-10-30",
            0,
            "modifiedfollowing",
            "2010-10-29",
        ),
        (
            "1111100",
            "2010-10-30",
            0,
            "modifiedpreceding",
            "2010-10-29",
        ),
        (
            "1111100",
            "2010-10-16",
            0,
            "modifiedfollowing",
            "2010-10-18",
        ),
        (
            "1111100",
            "2010-10-16",
            0,
            "modifiedpreceding",
            "2010-10-15",
        ),
        // Bigger offset values.
        ("1111100", "2006-02-01", 25, "raise", "2006-03-08"),
        ("1111100", "2006-03-08", -25, "raise", "2006-02-01"),
        ("SatSun", "2007-02-25", 11, "raise", "2007-04-07"),
        ("SatSun", "2007-04-07", -11, "raise", "2007-02-25"),
        // NaT values when roll is not raise.
        ("1111100", "NaT", 1, "nat", "NaT"),
        ("1111100", "NaT", 1, "following", "NaT"),
        ("1111100", "NaT", 1, "preceding", "NaT"),
    ] {
        let roll = Roll::from_bytes(roll.as_bytes()).unwrap();
        assert_eq!(
            calendar(mask, &[]).offset(days(date), offset, roll),
            Ok(days(expected)),
            "{mask} {date} {offset} {roll:?}"
        );
    }
    // roll='raise' by default.
    let error = calendar("1111100", &[])
        .offset(days("2011-06-04"), 0, Roll::default())
        .unwrap_err();
    assert_eq!(error.exception(), ExceptionClass::ValueError);
}

#[test]
fn test_datetime_busdaycalendar() {
    // Check that it removes NaT, duplicates, and weekends and sorts the result.
    let holidays = [
        "NaT",
        "2011-01-17",
        "2011-03-06",
        "NaT",
        "2011-12-26",
        "2011-05-30",
        "2011-01-17",
    ];
    assert_eq!(
        calendar("1111100", &holidays).holidays(),
        ["2011-01-17", "2011-05-30", "2011-12-26"].map(days)
    );

    let mask = |days: [u8; 7]| days.map(|day| day == 1);
    for (string, expected) in [
        // Varying whitespace.
        ("Sun TueWed  Thu\tFri", [0, 1, 1, 1, 1, 0, 1]),
        ("0011001", [0, 0, 1, 1, 0, 0, 1]),
        // Seven characters.
        ("Mon Tue", [1, 1, 0, 0, 0, 0, 0]),
    ] {
        assert_eq!(calendar(string, &[]).weekmask(), &mask(expected));
    }
    let bools = mask([0, 1, 1, 1, 1, 0, 0]);
    assert_eq!(weekmask_from_bools(&bools), Ok(bools));

    let fails = |mask: Result<[bool; 7]>| {
        let error = mask
            .and_then(|mask| BusdayCalendar::new(mask, Vec::new()))
            .unwrap_err();
        assert_eq!(error.exception(), ExceptionClass::ValueError);
    };
    // All zeros, the wrong case, and invalid names.
    fails(weekmask_from_bools(&[false; 7]));
    for string in ["satsun", "", "Mon Tue We", "Max", "Monday Tue"] {
        fails(weekmask_from_bytes(string.as_bytes()));
    }
}

#[test]
fn test_datetime_busday_holidays_offset() {
    let offset = |date, offset, holidays: &[&str]| {
        calendar("1111100", holidays)
            .offset(days(date), offset, Roll::Raise)
            .unwrap()
    };
    for (date, count, holidays, expected) in [
        // With exactly one holiday.
        ("2011-11-10", 1, &["2011-11-11"][..], "2011-11-14"),
        ("2011-11-04", 5, &["2011-11-11"], "2011-11-14"),
        ("2011-11-10", 5, &["2011-11-11"], "2011-11-18"),
        ("2011-11-14", -1, &["2011-11-11"], "2011-11-10"),
        ("2011-11-18", -5, &["2011-11-11"], "2011-11-10"),
        ("2011-11-14", -5, &["2011-11-11"], "2011-11-04"),
        // With the holiday appearing twice.
        ("2011-11-10", 1, &["2011-11-11", "2011-11-11"], "2011-11-14"),
        (
            "2011-11-14",
            -1,
            &["2011-11-11", "2011-11-11"],
            "2011-11-10",
        ),
        // With a NaT holiday.
        ("2011-11-10", 1, &["2011-11-11", "NaT"], "2011-11-14"),
        ("2011-11-14", -1, &["NaT", "2011-11-11"], "2011-11-10"),
        // With another holiday after.
        ("2011-11-10", 1, &["2011-11-11", "2011-11-24"], "2011-11-14"),
        (
            "2011-11-14",
            -1,
            &["2011-11-11", "2011-11-24"],
            "2011-11-10",
        ),
        // With another holiday before.
        ("2011-11-10", 1, &["2011-10-10", "2011-11-11"], "2011-11-14"),
        (
            "2011-11-14",
            -1,
            &["2011-10-10", "2011-11-11"],
            "2011-11-10",
        ),
        // With another holiday before and after.
        (
            "2011-11-10",
            1,
            &["2011-10-10", "2011-11-11", "2011-11-24"],
            "2011-11-14",
        ),
        (
            "2011-11-14",
            -1,
            &["2011-10-10", "2011-11-11", "2011-11-24"],
            "2011-11-10",
        ),
    ] {
        assert_eq!(offset(date, count, holidays), days(expected));
    }

    // Bigger jumps across more than one week/holiday.
    let holidays = [
        "2011-10-10",
        "2011-11-11",
        "2011-11-24",
        "2011-12-25",
        "2011-05-30",
        "2011-02-21",
        "2011-12-26",
        "2012-01-02",
    ];
    for (count, extra) in [
        (4, 0),
        (5, 1),
        (27, 1),
        (28, 2),
        (35, 2),
        (36, 3),
        (56, 3),
        (57, 4),
        (60, 4),
        (61, 5),
    ] {
        assert_eq!(
            offset("2011-10-03", count, &holidays),
            offset("2011-10-03", count + extra, &[])
        );
    }
    for (count, extra) in [
        (-1, -1),
        (-4, -1),
        (-5, -2),
        (-25, -2),
        (-26, -3),
        (-33, -3),
        (-34, -4),
        (-56, -4),
        (-57, -5),
    ] {
        assert_eq!(
            offset("2012-01-03", count, &holidays),
            offset("2012-01-03", count + extra, &[])
        );
    }

    // Roll with the holidays.
    for (date, roll, holidays, expected) in [
        ("2011-12-25", Roll::Following, &holidays[..], "2011-12-27"),
        ("2011-12-26", Roll::Following, &holidays, "2011-12-27"),
        ("2011-12-26", Roll::Preceding, &holidays, "2011-12-23"),
        (
            "2012-02-27",
            Roll::ModifiedFollowing,
            &[
                "2012-02-27",
                "2012-02-26",
                "2012-02-28",
                "2012-03-01",
                "2012-02-29",
            ],
            "2012-02-24",
        ),
        (
            "2012-03-06",
            Roll::ModifiedPreceding,
            &[
                "2012-03-02",
                "2012-03-03",
                "2012-03-01",
                "2012-03-05",
                "2012-03-07",
                "2012-03-06",
            ],
            "2012-03-08",
        ),
    ] {
        assert_eq!(
            calendar("1111100", holidays).offset(days(date), 0, roll),
            Ok(days(expected))
        );
    }
}

const HOLIDAYS_2011: [&str; 17] = [
    "2011-01-01",
    "2011-10-10",
    "2011-11-11",
    "2011-11-24",
    "2011-12-25",
    "2011-05-30",
    "2011-02-21",
    "2011-01-17",
    "2011-12-26",
    "2012-01-02",
    "2011-02-21",
    "2011-05-30",
    "2011-07-01",
    "2011-07-04",
    "2011-09-05",
    "2011-10-10",
    "NaT",
];

#[test]
fn test_datetime_busday_holidays_count() {
    let bdd = calendar("1111100", &HOLIDAYS_2011);

    // Validate against busday_offset for a range of offsets. Negative when reversed, -1
    // since 2011-01-01 is not a business day.
    let first = days("2011-01-01");
    for offset in 0..366 {
        let date = bdd.offset(first, offset, Roll::Following).unwrap();
        assert_eq!(bdd.count(first, date), Ok(offset));
        assert_eq!(bdd.count(date, first), Ok(-offset - 1));
    }
    // 2011-12-31 is a Saturday. Only the first generated date is after it.
    let last = days("2011-12-31");
    for offset in 0..366 {
        let date = bdd.offset(last, -offset, Roll::Following).unwrap();
        let expected = if offset == 0 {
            (-1, 0)
        } else {
            (offset, -offset + 1)
        };
        assert_eq!(bdd.count(date, last), Ok(expected.0));
        assert_eq!(bdd.count(last, date), Ok(expected.1));
    }

    for (mask, begin, end, expected) in [
        // Number of Mondays in March 2011, negative when reversed.
        ("Mon", "2011-03", "2011-04", 4),
        ("Mon", "2011-04", "2011-03", -4),
        // Sunday and Monday.
        ("1111100", "2023-03-05", "2023-03-06", 0),
        ("1111100", "2023-03-06", "2023-03-05", -1),
        // Friday and Saturday.
        ("1111100", "2023-03-10", "2023-03-11", 1),
        ("1111100", "2023-03-11", "2023-03-10", 0),
    ] {
        assert_eq!(
            calendar(mask, &[]).count(days(begin), days(end)),
            Ok(expected)
        );
    }
}

#[test]
fn test_datetime_is_busday() {
    let weekdays = calendar("1111100", &[]);
    for (date, expected) in [
        ("2011-01-01", false),
        ("2011-01-02", false),
        ("2011-01-03", true),
    ] {
        assert_eq!(weekdays.is_busday(days(date)), Ok(expected));
    }
    // All the holidays are not business days.
    let bdd = calendar("1111100", &HOLIDAYS_2011);
    for date in HOLIDAYS_2011 {
        assert_eq!(bdd.is_busday(days(date)), Ok(false));
    }
}

// ---------------------------------------------------------------------------------
// Types and scalars like NumPy's
// ---------------------------------------------------------------------------------

/// A clock that stands at 2026-07-10 12:00, in UTC.
fn environment() -> FixedEnvironment {
    FixedEnvironment::new(1_783_684_800, 0)
}

/// `np.dtype(typestr)`
fn dtype(typestr: &str) -> TimeType {
    parse_dtype_from_datetime_typestr(typestr.as_bytes()).unwrap()
}

/// The metadata for a unit like `s`, `25s` or `generic`.
fn unit(text: &str) -> DatetimeMetaData {
    convert_string_to_datetime_metadata(text.as_bytes()).unwrap()
}

/// `np.can_cast` for two time types, or from a number type to a time type.
fn can_cast(from: &str, to: &str, casting: Casting) -> bool {
    let to = dtype(to);
    let class = match from {
        "b1" => NumericClass::Bool,
        "i4" | "u4" | "i8" => NumericClass::Integer,
        "u8" => NumericClass::Uint64,
        "f4" => NumericClass::Inexact,
        _ => {
            let from = dtype(from);
            let needed = if from.kind == to.kind {
                time_to_time_casting(from.kind, &from.meta, &to.meta, true).0
            } else {
                Casting::Unsafe
            };
            return needed.raw() <= casting.raw();
        }
    };
    numeric_to_time_casting(class, to.kind).raw() <= casting.raw()
}

/// A `np.datetime64` or `np.timedelta64`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Time {
    dtype: TimeType,
    value: i64,
}

impl Time {
    fn object(&self) -> TimeObject<'static> {
        let (meta, value) = (self.dtype.meta, self.value);
        match self.dtype.kind {
            Datetime => TimeObject::Datetime64 { meta, value },
            Timedelta => TimeObject::Timedelta64 { meta, value },
        }
    }

    /// Converts to another unit of the same kind.
    fn astype(&self, unit: &str) -> Result<Time> {
        let kind = self.dtype.kind;
        let meta = self::unit(unit);
        let value = TimeCast::new(kind, &self.dtype.meta, &meta)?.convert(self.value)?;
        let dtype = TimeType { kind, meta };
        Ok(Time { dtype, value })
    }

    fn str(&self) -> String {
        match self.dtype.kind {
            Datetime => datetime64_to_string(&self.dtype.meta, self.value).unwrap(),
            Timedelta => timedelta64_to_string(&self.dtype.meta, self.value),
        }
    }

    fn repr(&self) -> String {
        match self.dtype.kind {
            Datetime => datetime64_repr(&self.dtype.meta, self.value, "np").unwrap(),
            Timedelta => timedelta64_repr(&self.dtype.meta, self.value, "np"),
        }
    }

    fn hash(&self) -> HashKey {
        match self.dtype.kind {
            Datetime => datetime_hash_key(&self.dtype.meta, self.value).unwrap(),
            Timedelta => timedelta_hash_key(&self.dtype.meta, self.value).unwrap(),
        }
    }
}

/// A number of units, with no conversion.
fn time(kind: TimeKind, value: i64, unit: &str) -> Time {
    let dtype = TimeType {
        kind,
        meta: self::unit(unit),
    };
    Time { dtype, value }
}

fn nat(kind: TimeKind, unit: &str) -> Time {
    time(kind, NAT, unit)
}

/// `np.timedelta64(value, unit)`
fn timedelta(value: i64, unit: &str) -> Time {
    time(Timedelta, value, unit)
}

/// `np.datetime64(object, unit)` or `np.timedelta64(object, unit)`, with the warnings that
/// it gives.
fn construct(
    kind: TimeKind,
    object: &TimeObject<'_>,
    unit: Option<&str>,
) -> (Result<Time>, Vec<DatetimeWarning>) {
    let mut env = environment();
    let meta = unit.map(self::unit);
    let result = match kind {
        Datetime => convert_pyobject_to_datetime(meta, object, Casting::SameKind, &mut env),
        Timedelta => convert_pyobject_to_timedelta(meta, object, Casting::SameKind, &mut env),
    };
    let time = result.map(|(meta, value)| {
        let dtype = TimeType { kind, meta };
        Time { dtype, value }
    });
    (time, env.warnings)
}

fn make(kind: TimeKind, object: &TimeObject<'_>, unit: Option<&str>) -> Result<Time> {
    construct(kind, object, unit).0
}

/// `np.datetime64(string)`
fn datetime(string: &str) -> Time {
    make(Datetime, &text(string), None).unwrap()
}

/// `np.datetime64(string, unit)`
fn datetime_in(string: &str, unit: &str) -> Time {
    make(Datetime, &text(string), Some(unit)).unwrap()
}

/// `np.datetime64(string, 'D')` as a number.
fn days(string: &str) -> i64 {
    datetime_in(string, "D").value
}

fn text(string: &str) -> TimeObject<'_> {
    TimeObject::Text(string.as_bytes())
}

/// `datetime.date(year, month, day)`
fn date(year: i32, month: i32, day: i32) -> TimeObject<'static> {
    TimeObject::PyDate(pydate_to_datetimestruct(year.into(), month, day).unwrap())
}

/// `datetime.datetime(*fields)`
fn date_and_time(fields: [i32; 7]) -> TimeObject<'static> {
    let [year, month, day, hour, minute, second, microsecond] = fields;
    let mut dts = pydate_to_datetimestruct(year.into(), month, day).unwrap();
    set_pydatetime_time(&mut dts, hour, minute, second, microsecond).unwrap();
    TimeObject::PyDatetime(dts)
}

/// `datetime.timedelta(microseconds=microseconds)`
fn python_timedelta(microseconds: i64) -> TimeObject<'static> {
    let seconds = microseconds.div_euclid(1_000_000);
    TimeObject::PyTimedelta {
        days: seconds.div_euclid(86_400),
        seconds: seconds.rem_euclid(86_400) as i32,
        microseconds: microseconds.rem_euclid(1_000_000) as i32,
    }
}

/// Checks that two times are equal, no matter the unit, or are both NaT.
#[track_caller]
fn assert_equal(a: Time, b: Time) {
    assert_eq!(a.dtype.kind, b.dtype.kind);
    let meta = promote_types(&a.dtype, &b.dtype).unwrap().meta;
    let value = |time: Time| {
        TimeCast::new(time.dtype.kind, &time.dtype.meta, &meta)
            .and_then(|cast| cast.convert(time.value))
    };
    assert_eq!(value(a).unwrap(), value(b).unwrap(), "{a:?} {b:?}");
}

/// `np.datetime_as_string`
fn as_string(
    time: Time,
    unit: Option<&str>,
    timezone: Timezone,
    casting: Casting,
) -> Result<String> {
    let meta = &time.dtype.meta;
    let unit = parse_as_string_unit(unit.map(str::as_bytes), meta.base, casting)?;
    let dts = convert_datetime64_to_datetimestruct(meta, time.value)?;
    datetimestruct_to_string(&dts, timezone, unit, casting, &mut environment())
}

/// `np.arange`: the range, and all its elements.
fn arange(
    start: Option<TimeObject<'_>>,
    stop: Option<TimeObject<'_>>,
    step: Option<TimeObject<'_>>,
    dtype: Option<&str>,
) -> Result<(Arange, Vec<i64>)> {
    let range = datetime_arange(
        start.as_ref(),
        stop.as_ref(),
        step.as_ref(),
        dtype.map(self::dtype).as_ref(),
        &mut environment(),
    )?;
    let mut values = vec![0; range.length.try_into().unwrap()];
    range.fill(&mut values);
    Ok((range, values))
}

/// `np.busdaycalendar(weekmask, holidays)`
fn calendar(weekmask: &str, holidays: &[&str]) -> BusdayCalendar {
    let weekmask = weekmask_from_bytes(weekmask.as_bytes()).unwrap();
    let holidays = holidays.iter().map(|date| days(date)).collect();
    BusdayCalendar::new(weekmask, holidays).unwrap()
}

// ---------------------------------------------------------------------------------
// String arrays
// ---------------------------------------------------------------------------------

/// `np.array(strings).astype(dtype)`. Without a unit, it is found first.
fn strings_to_datetimes(
    strings: &[&str],
    encoding: StringEncoding,
    unit: Option<&str>,
) -> Result<(DatetimeMetaData, Vec<i64>)> {
    let chars = strings.iter().map(|string| string.len()).max().unwrap();
    let char_size = if encoding == StringEncoding::Ucs4 {
        4
    } else {
        1
    };
    let itemsize = chars * char_size;
    // The integers make sure that the characters are aligned.
    let mut buffer = vec![0u32; (strings.len() * itemsize).div_ceil(4)];
    // SAFETY: that many bytes fit into the buffer.
    let bytes = unsafe {
        core::slice::from_raw_parts_mut(buffer.as_mut_ptr().cast::<u8>(), 4 * buffer.len())
    };
    for (string, item) in strings.iter().zip(bytes.chunks_mut(itemsize)) {
        for (character, slot) in string.chars().zip(item.chunks_mut(char_size)) {
            slot.copy_from_slice(&u32::from(character).to_ne_bytes()[..char_size]);
        }
    }

    let source = Source {
        ptr: buffer.as_ptr().cast(),
        stride: itemsize as isize,
        swapped: false,
    };
    let mut env = environment();
    let mut values = vec![0i64; strings.len()];
    let target = Target {
        ptr: values.as_mut_ptr().cast(),
        stride: 8,
        swapped: false,
    };
    let count = strings.len();
    let generic = DatetimeMetaData::GENERIC;
    // SAFETY: there are `count` strings of `itemsize` bytes, and as many integers.
    unsafe {
        let meta = match unit {
            Some(unit) => self::unit(unit),
            None => find_string_array_datetime64_type(
                &generic, source, encoding, itemsize, count, &mut env,
            )?,
        };
        cast_strings_to_datetime(
            &meta, source, encoding, itemsize, target, true, count, &mut env,
        )?;
        Ok((meta, values))
    }
}

/// `values.astype('S')` or `values.astype('U')`, or with a number of characters.
fn times_to_strings(
    kind: TimeKind,
    unit: &str,
    values: &[i64],
    encoding: StringEncoding,
    chars: Option<usize>,
) -> Result<Vec<String>> {
    let meta = self::unit(unit);
    let char_size = if encoding == StringEncoding::Ucs4 {
        4
    } else {
        1
    };
    let given = chars.map(|chars| chars * char_size);
    let itemsize = time_to_string_itemsize(kind, &meta, encoding, given);
    let count = values.len();
    let mut buffer = vec![0u32; (count * itemsize).div_ceil(4)];
    let source = Source {
        ptr: values.as_ptr().cast(),
        stride: 8,
        swapped: false,
    };
    let target = Target {
        ptr: buffer.as_mut_ptr().cast(),
        stride: itemsize as isize,
        swapped: false,
    };
    // SAFETY: there is room for `count` strings of `itemsize` bytes.
    unsafe {
        match kind {
            Datetime => cast_datetime_to_strings(&meta, source, target, encoding, itemsize, count)?,
            Timedelta => {
                cast_timedelta_to_strings(&meta, source, target, encoding, itemsize, count)
            }
        }
    }
    // SAFETY: as above.
    let bytes =
        unsafe { core::slice::from_raw_parts(buffer.as_ptr().cast::<u8>(), count * itemsize) };
    Ok(bytes
        .chunks(itemsize)
        .map(|item| {
            let characters = item.chunks(char_size).map(|bytes| char::from(bytes[0]));
            characters
                .take_while(|&character| character != '\0')
                .collect()
        })
        .collect())
}

// ---------------------------------------------------------------------------------
// Ufuncs like NumPy's
// ---------------------------------------------------------------------------------

/// An operand or result of a ufunc.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Value {
    Time(Time),
    Bool(bool),
    Int(i64),
    Float(f64),
}

impl From<Time> for Value {
    fn from(value: Time) -> Value {
        Value::Time(value)
    }
}

impl From<bool> for Value {
    fn from(value: bool) -> Value {
        Value::Bool(value)
    }
}

impl From<i64> for Value {
    fn from(value: i64) -> Value {
        Value::Int(value)
    }
}

impl Value {
    fn time(self) -> Time {
        match self {
            Value::Time(time) => time,
            other => panic!("{other:?} is no time"),
        }
    }

    fn operand_type(&self) -> OperandType {
        match self {
            Value::Time(time) => OperandType::Time(time.dtype),
            Value::Bool(_) => OperandType::Bool,
            Value::Int(_) => OperandType::Integer,
            Value::Float(_) => OperandType::Float,
        }
    }

    /// The bits of the value after a cast to the type of a loop.
    fn cast(&self, to: LoopType) -> core::result::Result<u64, Failure> {
        Ok(match (*self, to) {
            (Value::Time(time), LoopType::Time(to)) => {
                let (from, to_meta) = (time.dtype, to.meta);
                let (casting, _) = time_to_time_casting(to.kind, &from.meta, &to_meta, true);
                if from.kind != to.kind || casting.raw() > Casting::SameKind.raw() {
                    return Err(Failure::Cast);
                }
                TimeCast::new(to.kind, &from.meta, &to_meta)
                    .and_then(|cast| cast.convert(time.value))
                    .map_err(Failure::Time)? as u64
            }
            (Value::Bool(value), LoopType::Time(_) | LoopType::Int64) => u64::from(value),
            (Value::Int(value), LoopType::Time(_) | LoopType::Int64) => value as u64,
            (Value::Float(value), LoopType::Float64) => value.to_bits(),
            _ => return Err(Failure::Cast),
        })
    }
}

/// Why a ufunc call failed.
#[derive(PartialEq, Debug)]
enum Failure {
    Time(DatetimeError),
    /// "ufunc 'add' cannot use operands with types ..."
    BinaryError,
    /// "ufunc 'add' did not contain a loop with signature matching types ..."
    NoLoop,
    /// "Cannot cast ufunc 'maximum' input 0 from ... with casting rule 'same_kind'"
    Cast,
}

type Results = core::result::Result<(Vec<Value>, FpFlags), Failure>;

/// Calls a ufunc for scalars: finds the loop, casts the operands and runs the loop.
///
/// The loop runs again for operands in arrays, which must give the same. The exception is
/// the flag for a division by an integer zero, which NumPy raises for scalars only.
fn call<const N: usize, T: Into<Value>>(ufunc: TimeUfunc, operands: [T; N]) -> Results {
    let operands = operands.map(Into::into);
    let types = operands.map(|operand| operand.operand_type());
    let types = match resolve(ufunc, &types).map_err(Failure::Time)? {
        Resolution::Loop(types) => types,
        Resolution::BinaryError => return Err(Failure::BinaryError),
        Resolution::NoLoop { .. } => return Err(Failure::NoLoop),
        Resolution::Default => panic!("no operand is a time"),
    };
    let entry = find_loop(ufunc, &types).unwrap();
    let mut inputs = [0; N];
    for ((slot, operand), &to) in inputs.iter_mut().zip(&operands).zip(&types[..N]) {
        *slot = operand.cast(to)?;
    }

    let mut results: Vec<Results> = Vec::new();
    // Each bit of `scalars` tells whether an input has stride zero. For scalars, all have.
    for (count, scalars) in (0..1 << N)
        .rev()
        .flat_map(|scalars| [(1, scalars), (5, scalars)])
    {
        let mut buffers: Vec<Vec<u64>> = Vec::new();
        let mut steps = Vec::new();
        for (index, &input) in inputs.iter().enumerate() {
            let scalar = scalars >> index & 1 == 1;
            buffers.push(vec![input; if scalar { 1 } else { count }]);
            steps.push(if scalar { 0 } else { 8 });
        }
        for output in &types[N..] {
            buffers.push(vec![0; count]);
            steps.push(if *output == LoopType::Bool { 1 } else { 8 });
        }
        let args: Vec<*mut u8> = buffers
            .iter_mut()
            .map(|buffer| buffer.as_mut_ptr().cast())
            .collect();
        // SAFETY: the buffers have `count` elements of the right type, or one if the step
        // is zero.
        let done = unsafe { (entry.run)(&args, &[count as isize], &steps) };
        results.push(done.map_err(Failure::Time).map(|flags| {
            let mut values = Vec::new();
            for (output, buffer) in types[N..].iter().zip(&buffers[N..]) {
                values.extend((0..count).map(|index| match *output {
                    LoopType::Time(dtype) => Value::Time(Time {
                        dtype,
                        value: buffer[index] as i64,
                    }),
                    LoopType::Int64 => Value::Int(buffer[index] as i64),
                    LoopType::Float64 => Value::Float(f64::from_bits(buffer[index])),
                    LoopType::Bool => Value::Bool(buffer[index / 8].to_ne_bytes()[index % 8] == 1),
                }));
            }
            assert!(
                values
                    .chunks(count)
                    .all(|chunk| chunk.iter().all(|value| *value == chunk[0]))
            );
            (values.into_iter().step_by(count).collect(), flags)
        }));
    }
    let first = results.swap_remove(0);
    let divides_by_int = matches!(ufunc, Divide | FloorDivide) && types[1] == LoopType::Int64;
    for other in results {
        match (&first, &other) {
            (Ok((first, _)), Ok((other, _))) if divides_by_int => assert_eq!(first, other),
            _ => assert_eq!(first, other, "{ufunc:?} depends on the array layout"),
        }
    }
    first
}

/// The only result of a ufunc with two operands.
#[track_caller]
fn op(ufunc: TimeUfunc, a: impl Into<Value>, b: impl Into<Value>) -> Value {
    let (values, _) = call(ufunc, [a.into(), b.into()]).unwrap();
    assert_eq!(values.len(), 1);
    values[0]
}

/// Checks for "Overflow in ...".
#[track_caller]
fn overflows(result: Results) {
    let Err(Failure::Time(error)) = result else {
        panic!("no overflow: {result:?}");
    };
    assert_eq!(error.exception(), ExceptionClass::OverflowError);
    assert!(error.to_string().starts_with("Overflow"), "{error}");
}

/// `ufunc.reduce(values)`: the output is the first operand, too.
fn reduce(ufunc: TimeUfunc, dtype: TimeType, values: &[i64]) -> i64 {
    let entry = find_loop(ufunc, &[LoopType::Time(dtype); 3]).unwrap();
    let mut result = values[0];
    let out = (&raw mut result).cast::<u8>();
    let rest = values[1..].as_ptr().cast_mut().cast::<u8>();
    let count = values.len() as isize - 1;
    // SAFETY: there are `count` more values, which are not written to.
    unsafe { (entry.run)(&[out, rest, out], &[count], &[0, 8, 0]) }.unwrap();
    result
}
