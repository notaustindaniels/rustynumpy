//! Replays results that were recorded from NumPy 2.5.3.
//!
//! Every line of the files in `data` has the name of an operation, its arguments, and what
//! NumPy made of them, separated by tabs. The lines are a small sample of the random and
//! boundary cases that the port was compared with, drawn so that all pairs of units, all
//! inner loops and all error messages occur. See [`evaluate`] for the operations.
//!
//! Metadata is written as `25:s`, with `generic` for no unit. An array layout is the
//! stride, the offset from an aligned address, and whether the byte order is swapped. NumPy
//! ran in the time zone UTC+1.

use rnp_datetime::arange::datetime_arange;
use rnp_datetime::busday::{BusdayCalendar, DEFAULT_WEEKMASK, Roll, Weekmask, weekmask_from_bytes};
use rnp_datetime::calendar::{
    cast_datetime_to_datetime, cast_timedelta_to_timedelta, convert_datetime64_to_datetimestruct,
};
use rnp_datetime::cast::{
    NumericClass, Source, StringEncoding, Target, TimeCast, cast_datetime_to_strings,
    cast_strings_to_datetime, cast_strings_to_timedelta, cast_timedelta_to_strings,
    find_string_array_datetime64_type, numeric_to_time_casting, string_to_datetime64,
    time_from_f32, time_from_f64, time_to_string_itemsize,
};
use rnp_datetime::env::FixedEnvironment;
use rnp_datetime::error::{CastSource, DatetimeError, DatetimeWarning, Result, TimeKind};
use rnp_datetime::iso8601::{
    Timezone, datetimestruct_to_string, parse_as_string_timezone, parse_as_string_unit,
};
use rnp_datetime::loops::{LOOPS, LoopEntry, LoopType, TimeUfunc, find_loop};
use rnp_datetime::meta::{
    DatetimeMetaData, TimeType, check_metadata_cast, convert_datetime_metadata_tuple,
    parse_dtype_from_datetime_typestr, time_to_time_casting,
};
use rnp_datetime::ops;
use rnp_datetime::pyfields::{
    HashKey, PyDatetimeValue, PyTimedeltaValue, TimeObject, apply_utcoffset,
    convert_datetime_to_pyobject, convert_pyobject_to_datetime, convert_pyobject_to_timedelta,
    convert_timedelta_to_pyobject, datetime_hash_key, datetime64_repr, datetime64_to_string_or_nat,
    find_object_datetime64_meta, find_object_timedelta64_meta, pydate_to_datetimestruct,
    set_pydatetime_time, timedelta_hash_key, timedelta64_repr, timedelta64_to_string,
};
use rnp_datetime::resolve::{OperandType, Resolution, promote_types, resolve};
use rnp_datetime::unit::{Casting, DatetimeUnit};

#[test]
fn metadata() {
    replay(include_str!("data/metadata.tsv"));
}
