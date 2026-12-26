# K-datetime: datetime kernels  (crates/core/src/datetime/{calendar,iso,busday}.rs)

Port the array-free parts of multiarray/datetime.c, datetime_strings.c, datetime_busday.c, datetime_busdaycal.c and `_datetime.h`.
`crate::dtype` already defines the unit enum and metadata (read dtype/mod.rs: DateTimeUnit/DateTimeMeta or similar names; reuse them; if a method belongs on them add it in calendar.rs as an extension `impl` block).
* calendar.rs: `DateTimeFields` (year, month, day, hour, min, sec, us, ps, as) = npy_datetimestruct; is_leapyear, days_in_month, days<->y/m/d, minutes, add_seconds/minutes; datetime64 value <-> fields for every unit incl. multiples and generic (NpyDatetime_ConvertDatetime64ToDatetimeStruct and
  back, with the same overflow checks/messages 2.5.3 has), timedelta <-> parts; conversion factors between units (get_datetime_conversion_factor incl. its overflow error), cast_datetime_to_datetime, cast_timedelta_to_timedelta; metadata: divides, GCD
  (compute_datetime_metadata_greatest_common_divisor with strictness flags and messages), can_cast_{datetime,timedelta}64_{units,metadata} per casting rule, convert_datetime_divisor_to_multiple, parsing of units and metadata strings ("[25s]", "D", "[10us/3]", "generic") with
  the original error messages, printing of metadata (metastr_to_unicode).
* iso.rs: parse_iso_8601_datetime (every accepted form: "2011-03-12T13:20:33.123456789012345678", "NaT", "today", "now", "+0100" with the deprecation notice returned to the caller, casting checks and bestunit),
  parse_iso_8601 for bytes and code points; make_iso_8601_datetime (utc/local, timezone offsets, casting errors, all units, negative and >4 digit years), get_datetime_iso_8601_strlen, the unit detection (find_string_array_datetime64_type for one string). Local time (`timezone='local'`): use the C library's
  localtime_r through `unsafe extern "C"` on unix with the same year folding trick as get_localtime; "now"/"today" from std::time.
* busday.rs: weekmask parsing (string forms "1111100", "Mon Tue ...", list of 7), holidays normalisation (sort, unique, drop NaT and non-business days), counts of business days, apply_business_day_roll with all rolls (raise, nat, forward/following, backward/preceding, modifiedfollowing,
  modifiedpreceding), apply_business_day_offset, apply_business_day_count, is_business_day; error messages as in NumPy ("Non-business day date in busday_offset").
Errors use core::error with NumPy's exact messages. NaT = i64::MIN handled everywhere.
Tests: golden records from real NumPy: random values for every unit and multiple (including near overflow), string round trips, all casting rules, metadata GCD table for all unit pairs, busday functions with random masks and holiday lists, invalid input messages; the string
cases in _core/tests/test_datetime.py.
