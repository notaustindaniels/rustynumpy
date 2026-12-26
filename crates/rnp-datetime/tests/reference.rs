//! Replays results that were recorded from NumPy 2.5.3.
//!
//! Every line of the files in `data` has the name of an operation, its arguments, and what
//! NumPy made of them, separated by tabs. The lines are a small sample of the random and
//! boundary cases that the port was compared with, drawn so that all pairs of units, all
//! inner loops and nearly all error messages occur. See [`evaluate`] for the operations.
//!
//! Metadata is written as `25:s`, with `generic` for no unit. An array layout is the
//! stride, the offset from an aligned address, and whether the byte order is swapped.
//! NumPy ran in the time zone UTC+1.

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
use rnp_datetime::fpflags::FpFlags;
use rnp_datetime::iso8601::{
    Timezone, datetime64_to_string, datetimestruct_to_string, parse_as_string_timezone,
    parse_as_string_unit,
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
    convert_timedelta_to_pyobject, datetime_hash_key, datetime64_repr, find_object_datetime64_meta,
    find_object_timedelta64_meta, pydate_to_datetimestruct, set_pydatetime_time,
    timedelta_hash_key, timedelta64_repr, timedelta64_to_string,
};
use rnp_datetime::resolve::{OperandType, Resolution, promote_types, resolve};
use rnp_datetime::unit::{Casting, DatetimeUnit};

#[test]
fn metadata() {
    replay(include_str!("data/metadata.tsv"));
}

#[test]
fn casts() {
    replay(include_str!("data/casts.tsv"));
}

#[test]
fn text() {
    replay(include_str!("data/text.tsv"));
}

#[test]
fn objects() {
    replay(include_str!("data/objects.tsv"));
}

#[test]
fn ufuncs() {
    replay(include_str!("data/ufuncs.tsv"));
}

#[test]
fn business_days() {
    replay(include_str!("data/busday.tsv"));
}

/// Every loop that is registered must occur in the recorded cases.
#[test]
fn all_loops_are_covered() {
    let data = include_str!("data/ufuncs.tsv");
    for entry in &LOOPS {
        let start = format!("loop\t{}\t{}\t", entry.ufunc.name(), entry.types);
        assert!(data.lines().any(|line| line.starts_with(&start)), "{start}");
    }
}

fn replay(data: &str) {
    let mut failures = Vec::new();
    for (index, line) in data.lines().enumerate() {
        let fields: Vec<&str> = line.split('\t').collect();
        let [operation, args @ .., expected] = &fields[..] else {
            panic!("line {} is malformed: {line}", index + 1);
        };
        let actual = evaluate(operation, args);
        if actual != *expected {
            failures.push(format!(
                "line {}: {operation} {args:?}\n    numpy {expected}\n    here  {actual}",
                index + 1
            ));
        }
    }
    assert!(
        failures.is_empty(),
        "{} lines differ:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

/// Carries out the operation of one line, and describes the result.
fn evaluate(operation: &str, args: &[&str]) -> String {
    let mut env = FixedEnvironment::new(0, 60);
    let text = match (operation, args) {
        // Metadata.
        ("typestr", [typestr]) => show(
            parse_dtype_from_datetime_typestr(&unescape(typestr)),
            |time| {
                format!(
                    "{} {} {}",
                    time.kind.type_char(),
                    Meta(time.meta),
                    time.typestr()
                )
            },
        ),
        ("tuple", [unit, num, den]) => {
            let unit = DatetimeUnit::from_bytes(unit.as_bytes()).unwrap();
            let den = (*den != "-").then(|| den.parse().unwrap());
            show(
                convert_datetime_metadata_tuple(unit, num.parse().unwrap(), den),
                |meta| Meta(meta).to_string(),
            )
        }
        ("cancast", [kind, src, dst, same_order]) => {
            let (casting, view) =
                time_to_time_casting(self::kind(kind), &meta(src), &meta(dst), *same_order == "1");
            format!("{casting:?} {view}")
        }
        ("metacast", [kind, src, dst, casting]) => show(
            check_metadata_cast(
                self::kind(kind),
                CastSource::NumpyScalar,
                &meta(src),
                &meta(dst),
                self::casting(casting),
            ),
            |()| "ok".to_owned(),
        ),
        ("promote", [type1, type2]) => show(
            promote_types(&time_type(type1), &time_type(type2)),
            show_type,
        ),

        // Casts.
        ("cast", [kind, src, dst, src_layout, dst_layout, values]) => {
            let values = ints(values);
            let input = Elements::with_ints(src_layout, &values);
            let mut output = Elements::with_ints(dst_layout, &vec![UNTOUCHED; values.len()]);
            let cast = TimeCast::new(self::kind(kind), &meta(src), &meta(dst));
            // SAFETY: both have as many elements as there are values.
            let done = cast.and_then(|cast| unsafe {
                cast.run(input.source(), output.target(), values.len())
            });
            format!(
                "{} {}",
                join(output.ints()),
                show(done, |()| "ok".to_owned())
            )
        }
        ("convert", [kind, src, dst, values]) => {
            match TimeCast::new(self::kind(kind), &meta(src), &meta(dst)) {
                Ok(cast) => scalar_results(values, |value| cast.convert(value)),
                Err(error) => show_error(&error),
            }
        }
        ("scalar", [kind, src, dst, values]) => {
            let (src, dst) = (meta(src), meta(dst));
            scalar_results(values, |value| match self::kind(kind) {
                TimeKind::Datetime => cast_datetime_to_datetime(&src, &dst, value),
                TimeKind::Timedelta => cast_timedelta_to_timedelta(&src, &dst, value),
            })
        }
        ("float", [dtype, values]) => {
            let mut flags = FpFlags::NONE;
            let results: Vec<i64> = values
                .split(',')
                .map(|value| {
                    let (result, raised) = match *dtype {
                        "d" => time_from_f64(value.parse().unwrap()),
                        _ => time_from_f32(value.parse().unwrap()),
                    };
                    flags |= raised;
                    result
                })
                .collect();
            format!("{} {}", join(results), flags.0)
        }
        ("numcast", [dtype, kind]) => {
            let class = match *dtype {
                "?" => NumericClass::Bool,
                "L" | "Q" => NumericClass::Uint64,
                "b" | "B" | "h" | "H" | "i" | "I" | "l" | "q" => NumericClass::Integer,
                _ => NumericClass::Inexact,
            };
            format!("{:?}", numeric_to_time_casting(class, self::kind(kind)))
        }

        // Text.
        ("str", [kind, meta, value]) => {
            let (meta, value) = (self::meta(meta), value.parse().unwrap());
            let (text, repr) = match self::kind(kind) {
                TimeKind::Datetime => (
                    show(datetime64_to_string(&meta, value), |text| text),
                    show(datetime64_repr(&meta, value, "np"), |repr| repr),
                ),
                TimeKind::Timedelta => (
                    timedelta64_to_string(&meta, value),
                    timedelta64_repr(&meta, value, "np"),
                ),
            };
            format!("{text} / {repr}")
        }
        ("as_string", [meta, value, unit, timezone, casting]) => {
            let (meta, casting) = (self::meta(meta), self::casting(casting));
            show(
                datetime_as_string(&meta, value, unit, timezone, casting, &mut env),
                |text| text,
            )
        }
        ("string_dtype", [meta, text]) => {
            let text = unescape(text.strip_prefix("text:").unwrap());
            show(
                string_to_datetime64(&self::meta(meta), &text, &mut env),
                |value| value.to_string(),
            )
        }
        ("discover_strings", [encoding, chars, swapped, strings]) => {
            let (encoding, char_size) = self::encoding(encoding);
            let itemsize = chars.parse::<usize>().unwrap() * char_size;
            let layout = format!("{itemsize},0,{swapped}");
            let strings: Vec<&str> = strings.split('|').collect();
            let input = Elements::with_strings(&layout, encoding, itemsize, &strings);
            // SAFETY: there are as many elements as strings.
            let found = unsafe {
                find_string_array_datetime64_type(
                    &DatetimeMetaData::GENERIC,
                    input.source(),
                    encoding,
                    itemsize,
                    strings.len(),
                    &mut env,
                )
            };
            show(found, |meta| Meta(meta).to_string())
        }
        ("from_strings", [encoding, chars, kind, meta, src_layout, dst_layout, strings]) => {
            let (encoding, char_size) = self::encoding(encoding);
            let itemsize = chars.parse::<usize>().unwrap() * char_size;
            let meta = self::meta(meta);
            let strings: Vec<&str> = strings.split('|').collect();
            let input = Elements::with_strings(src_layout, encoding, itemsize, &strings);
            let mut output = Elements::with_ints(dst_layout, &vec![UNTOUCHED; strings.len()]);
            let (src, dst) = (input.source(), output.target());
            let aligned = input.is_aligned() && output.is_aligned();
            let count = strings.len();
            // SAFETY: there are as many elements as strings on both sides.
            let done = unsafe {
                match self::kind(kind) {
                    TimeKind::Datetime => cast_strings_to_datetime(
                        &meta, src, encoding, itemsize, dst, aligned, count, &mut env,
                    ),
                    TimeKind::Timedelta => cast_strings_to_timedelta(
                        &meta, src, encoding, itemsize, dst, aligned, count, &mut env,
                    ),
                }
            };
            format!(
                "{} {}",
                join(output.ints()),
                show(done, |()| "ok".to_owned())
            )
        }
        ("itemsize", [encoding, kind, meta]) => {
            let (encoding, char_size) = self::encoding(encoding);
            let itemsize =
                time_to_string_itemsize(self::kind(kind), &self::meta(meta), encoding, None);
            (itemsize / char_size).to_string()
        }
        ("to_strings", [encoding, chars, kind, meta, src_layout, dst_layout, values]) => {
            let (encoding, char_size) = self::encoding(encoding);
            let itemsize = chars.parse::<usize>().unwrap() * char_size;
            let meta = self::meta(meta);
            let values = ints(values);
            let count = values.len();
            let input = Elements::with_ints(src_layout, &values);
            let mut output = Elements::new(dst_layout, itemsize, count, b'#');
            let (src, dst) = (input.source(), output.target());
            // SAFETY: there are as many elements as values on both sides.
            let done = unsafe {
                match self::kind(kind) {
                    TimeKind::Datetime => {
                        cast_datetime_to_strings(&meta, src, dst, encoding, itemsize, count)
                    }
                    TimeKind::Timedelta => {
                        cast_timedelta_to_strings(&meta, src, dst, encoding, itemsize, count);
                        Ok(())
                    }
                }
            };
            let strings = output.strings(encoding);
            format!("{} {}", strings.join("|"), show(done, |()| "ok".to_owned()))
        }

        // Python objects.
        ("datetime64", [value, meta, casting]) => {
            let result = object(value, Some(&mut env)).and_then(|value| {
                let value = value.unwrap();
                convert_pyobject_to_datetime(
                    optional_meta(meta),
                    &value.time_object(),
                    self::casting(casting),
                    &mut env,
                )
            });
            show(result, |(meta, value)| format!("{} {value}", Meta(meta)))
        }
        ("timedelta64", [value, meta, casting]) => {
            let result = object(value, None).and_then(|value| {
                let value = value.unwrap();
                convert_pyobject_to_timedelta(
                    optional_meta(meta),
                    &value.time_object(),
                    self::casting(casting),
                    &mut env,
                )
            });
            show(result, |(meta, value)| format!("{} {value}", Meta(meta)))
        }
        ("to_object", [kind, meta, value]) => {
            let (meta, value) = (self::meta(meta), value.parse().unwrap());
            match self::kind(kind) {
                TimeKind::Datetime => {
                    show(convert_datetime_to_pyobject(&meta, value), show_datetime)
                }
                TimeKind::Timedelta => {
                    show(convert_timedelta_to_pyobject(&meta, value), show_timedelta)
                }
            }
        }
        ("hash", [kind, meta, value]) => {
            // NumPy's hash was equal to Python's hash of the key.
            let (meta, value) = (self::meta(meta), value.parse().unwrap());
            let key = match self::kind(kind) {
                TimeKind::Datetime => datetime_hash_key(&meta, value),
                TimeKind::Timedelta => timedelta_hash_key(&meta, value),
            };
            show(key, |key| match key {
                HashKey::Identity => "id".to_owned(),
                HashKey::Int(value) => format!("int {value}"),
                HashKey::Datetime(value) => format!("dt {}", show_datetime(value)),
                HashKey::Timedelta(value) => format!("td {}", show_timedelta(value)),
                HashKey::DatetimeBytes(bytes) => format!("bytes {}", hex(&bytes)),
                HashKey::TimedeltaBytes(bytes) => format!("bytes {}", hex(&bytes)),
            })
        }
        ("discover", [kind, items @ ..]) => {
            show(discover(self::kind(kind), items, &mut env), |meta| {
                Meta(meta).to_string()
            })
        }
        ("arange", [start, stop, step, dtype]) => {
            show(arange([start, stop, step], dtype, &mut env), |text| text)
        }

        // Universal functions.
        ("resolve", [ufunc, operands]) => {
            let ufunc = TimeUfunc::from_name(ufunc).unwrap();
            let operands: Vec<OperandType> = operands.split(' ').map(operand).collect();
            show(resolve(ufunc, &operands), |resolution| match resolution {
                Resolution::Loop(types) => {
                    assert!(find_loop(ufunc, &types).is_some());
                    let types: Vec<String> = types
                        .iter()
                        .map(|dtype| match dtype {
                            LoopType::Time(time) => show_type(*time),
                            other => other.type_char().to_string(),
                        })
                        .collect();
                    types.join(" ")
                }
                Resolution::NoLoop { lists_dtypes: true } => "NoLoop dtypes".to_string(),
                Resolution::NoLoop { .. } => "NoLoop classes".to_string(),
                other => format!("{other:?}"),
            })
        }
        ("loop", [ufunc, types, stretch, operands @ ..]) => {
            run_loop(find_entry(ufunc, types), stretch.parse().unwrap(), operands)
        }
        ("fold", [ufunc, types, method, stretch, values]) => {
            let entry = find_entry(ufunc, types);
            fold(
                entry,
                *method == "reduce",
                stretch.parse().unwrap(),
                &ints(values),
            )
        }
        ("sort", [values]) => {
            let mut values = ints(values);
            values.sort_by(|a, b| ops::compare(*a, *b));
            join(values)
        }
        ("argmax", [values]) => ops::argmax(&ints(values)).unwrap().to_string(),
        ("argmin", [values]) => ops::argmin(&ints(values)).unwrap().to_string(),

        // Business days.
        ("busdaycalendar", [mask, holidays]) => {
            let calendar =
                weekmask(mask).and_then(|mask| BusdayCalendar::new(mask, ints(holidays)));
            show(calendar, |calendar| {
                let mask = calendar.weekmask().map(i64::from);
                format!(
                    "{} {}",
                    join(mask),
                    join(calendar.holidays().iter().copied())
                )
            })
        }
        ("busday_offset", [mask, holidays, roll, dates, offsets]) => {
            let roll = match roll.strip_prefix("text:") {
                Some(roll) => Roll::from_bytes(&unescape(roll)),
                None => Ok(Roll::default()),
            };
            let roll = match roll {
                Ok(roll) => roll,
                Err(error) => return show_error(&error),
            };
            let (dates, offsets) = (ints(dates), ints(offsets));
            busday([mask, holidays], dates.len(), |calendar, output| {
                // SAFETY: all arrays have the same length. The inputs are not written to.
                unsafe {
                    let args = [
                        dates.as_ptr().cast_mut().cast(),
                        offsets.as_ptr().cast_mut().cast(),
                        output,
                    ];
                    calendar.offset_strided(roll, args, [8; 3], dates.len())
                }
            })
        }
        ("busday_count", [mask, holidays, begins, ends]) => {
            let (begins, ends) = (ints(begins), ints(ends));
            busday([mask, holidays], begins.len(), |calendar, output| {
                // SAFETY: as above.
                unsafe {
                    let args = [
                        begins.as_ptr().cast_mut().cast(),
                        ends.as_ptr().cast_mut().cast(),
                        output,
                    ];
                    calendar.count_strided(args, [8; 3], begins.len())
                }
            })
        }
        ("is_busday", [mask, holidays, dates]) => {
            let dates = ints(dates);
            busday([mask, holidays], dates.len(), |calendar, output| {
                // The output is bytes. Spread them out for the comparison.
                let mut bools = vec![0u8; dates.len()];
                // SAFETY: as above.
                let done = unsafe {
                    let args = [dates.as_ptr().cast_mut().cast(), bools.as_mut_ptr()];
                    calendar.is_busday_strided(args, [8, 1], dates.len())
                };
                for (index, value) in bools.into_iter().enumerate() {
                    // SAFETY: as above.
                    unsafe { output.cast::<i64>().add(index).write(i64::from(value)) };
                }
                done
            })
        }
        _ => panic!(
            "unknown operation {operation} with {} arguments",
            args.len()
        ),
    };
    with_warnings(text, &env.warnings)
}

// ---------------------------------------------------------------------------------
// Descriptions of results
// ---------------------------------------------------------------------------------

/// `25:s`
struct Meta(DatetimeMetaData);

impl core::fmt::Display for Meta {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "{}:{}", self.0.num, self.0.base)
    }
}

fn show_error(error: &DatetimeError) -> String {
    format!("{}: {error}", error.exception().name())
}

fn show<T>(result: Result<T>, describe: impl FnOnce(T) -> String) -> String {
    match result {
        Ok(value) => describe(value),
        Err(error) => show_error(&error),
    }
}

fn show_type(time: TimeType) -> String {
    format!("{}{}", time.kind.type_char(), Meta(time.meta))
}

fn with_warnings(mut text: String, warnings: &[DatetimeWarning]) -> String {
    for warning in warnings {
        text += &format!(" W {}: {}", warning.category().name(), warning.message());
    }
    text
}

fn join(values: impl IntoIterator<Item = i64>) -> String {
    let values: Vec<String> = values.into_iter().map(|value| value.to_string()).collect();
    values.join(",")
}

/// Results of single values. The usual error is just `!M` or `!m`.
fn scalar_results(values: &str, convert: impl Fn(i64) -> Result<i64>) -> String {
    let results: Vec<String> = ints(values)
        .into_iter()
        .map(|value| match convert(value) {
            Err(DatetimeError::UnitOverflow(kind)) => format!("!{}", kind.type_char()),
            result => show(result, |value| value.to_string()),
        })
        .collect();
    results.join("|")
}

fn show_datetime(value: PyDatetimeValue) -> String {
    match value {
        PyDatetimeValue::None => "None".to_owned(),
        PyDatetimeValue::Int(value) => value.to_string(),
        PyDatetimeValue::Date { year, month, day } => {
            format!("datetime.date({year}, {month}, {day})")
        }
        PyDatetimeValue::Datetime {
            year,
            month,
            day,
            hour,
            minute,
            second,
            microsecond,
        } => format!("{year} {month} {day} {hour} {minute} {second} {microsecond}"),
    }
}

fn show_timedelta(value: PyTimedeltaValue) -> String {
    match value {
        PyTimedeltaValue::None => "None".to_owned(),
        PyTimedeltaValue::Int(value) => value.to_string(),
        PyTimedeltaValue::Timedelta {
            days,
            seconds,
            microseconds,
        } => format!("{days} {seconds} {microseconds}"),
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

// ---------------------------------------------------------------------------------
// Arguments
// ---------------------------------------------------------------------------------

fn meta(text: &str) -> DatetimeMetaData {
    let (num, base) = text.split_once(':').unwrap();
    let base = DatetimeUnit::from_bytes(base.as_bytes()).unwrap();
    DatetimeMetaData::new(base, num.parse().unwrap())
}

fn optional_meta(text: &str) -> Option<DatetimeMetaData> {
    (text != "-").then(|| meta(text))
}

fn kind(text: &str) -> TimeKind {
    match text {
        "M" => TimeKind::Datetime,
        "m" => TimeKind::Timedelta,
        _ => panic!("unknown kind {text}"),
    }
}

fn casting(text: &str) -> Casting {
    match text {
        "no" => Casting::No,
        "equiv" => Casting::Equiv,
        "safe" => Casting::Safe,
        "same_kind" => Casting::SameKind,
        "unsafe" => Casting::Unsafe,
        _ => panic!("unknown casting {text}"),
    }
}

/// `M25:s`
fn time_type(text: &str) -> TimeType {
    let (kind, meta) = text.split_at(1);
    TimeType {
        kind: self::kind(kind),
        meta: self::meta(meta),
    }
}

/// A type code, or a time like `M25:s`.
fn operand(text: &str) -> OperandType {
    match text {
        "?" => OperandType::Bool,
        "b" | "B" | "h" | "H" | "i" | "I" | "l" | "q" => OperandType::Integer,
        "L" | "Q" => OperandType::Uint64,
        "e" | "f" | "d" | "g" => OperandType::Float,
        "F" | "D" | "G" => OperandType::Complex,
        "O" => OperandType::Object,
        "S" | "U" => OperandType::String,
        "V" => OperandType::Void,
        // `numpy._core._rational_tests.rational`
        "R" => OperandType::UserDefined,
        _ => OperandType::Time(time_type(text)),
    }
}

/// The string encoding and the bytes for a character.
fn encoding(text: &str) -> (StringEncoding, usize) {
    match text {
        "S" => (StringEncoding::Bytes, 1),
        "U" => (StringEncoding::Ucs4, 4),
        _ => panic!("unknown string type {text}"),
    }
}

fn ints(text: &str) -> Vec<i64> {
    text.split(',')
        .filter(|item| !item.is_empty())
        .map(|item| item.parse().unwrap())
        .collect()
}

/// Code points, with `\x7f` and `\u{1f600}` for special characters.
fn code_points(text: &str) -> Vec<u32> {
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(first) = rest.chars().next() {
        if let Some(escaped) = rest.strip_prefix("\\x") {
            out.push(u32::from_str_radix(&escaped[..2], 16).unwrap());
            rest = &escaped[2..];
        } else if let Some(escaped) = rest.strip_prefix("\\u{") {
            let (digits, after) = escaped.split_once('}').unwrap();
            out.push(u32::from_str_radix(digits, 16).unwrap());
            rest = after;
        } else {
            out.push(u32::from(first));
            rest = &rest[first.len_utf8()..];
        }
    }
    out
}

fn unescape(text: &str) -> Vec<u8> {
    code_points(text)
        .into_iter()
        .map(|code| u8::try_from(code).unwrap())
        .collect()
}

/// Reads an object like `text:2000-01`, `M8:1:s:5` or `date:2000,1,2`; `-` for none.
///
/// Without `env`, a UTC offset is ignored, as it is for timedeltas.
fn object(text: &str, env: Option<&mut FixedEnvironment>) -> Result<Option<Object>> {
    let (dtype, value) = text.split_once(':').unwrap_or((text, ""));
    let numbers: Vec<i32> = match dtype {
        "date" | "datetime" | "timedelta" => {
            value.split(',').map(|item| item.parse().unwrap()).collect()
        }
        _ => Vec::new(),
    };
    let time = || {
        let (meta, value) = value.rsplit_once(':').unwrap();
        (self::meta(meta), value.parse().unwrap())
    };
    let simple = match dtype {
        "-" => return Ok(None),
        "text" => return Ok(Some(Object::Text(unescape(value)))),
        // `int:x` is too large for a C long.
        "int" => TimeObject::Integer(value.parse().ok()),
        "npint" => TimeObject::NumpyInteger(value.parse().ok()),
        "M8" => {
            let (meta, value) = time();
            TimeObject::Datetime64 { meta, value }
        }
        "m8" => {
            let (meta, value) = time();
            TimeObject::Timedelta64 { meta, value }
        }
        "date" => TimeObject::PyDate(pydate_to_datetimestruct(
            i64::from(numbers[0]),
            numbers[1],
            numbers[2],
        )?),
        "datetime" => {
            let mut dts = pydate_to_datetimestruct(i64::from(numbers[0]), numbers[1], numbers[2])?;
            set_pydatetime_time(&mut dts, numbers[3], numbers[4], numbers[5], numbers[6])?;
            if let (Some(env), Some(&offset)) = (env, numbers.get(7)) {
                env.warnings.push(DatetimeWarning::Timezone);
                apply_utcoffset(&mut dts, offset.into());
            }
            TimeObject::PyDatetime(dts)
        }
        "timedelta" => TimeObject::PyTimedelta {
            days: i64::from(numbers[0]),
            seconds: numbers[1],
            microseconds: numbers[2],
        },
        "none" => TimeObject::None,
        "other" => TimeObject::Other,
        "array" => TimeObject::TimeArray(kind(value)),
        _ => panic!("unknown object {text}"),
    };
    Ok(Some(Object::Simple(simple)))
}

/// An owned [`TimeObject`].
enum Object {
    Text(Vec<u8>),
    Simple(TimeObject<'static>),
}

impl Object {
    fn time_object(&self) -> TimeObject<'_> {
        match self {
            Object::Text(text) => TimeObject::Text(text),
            Object::Simple(object) => *object,
        }
    }
}

fn weekmask(text: &str) -> Result<Weekmask> {
    match text.strip_prefix("text:") {
        Some(text) => weekmask_from_bytes(&unescape(text)),
        None => Ok(DEFAULT_WEEKMASK),
    }
}

fn find_entry(ufunc: &str, types: &str) -> &'static LoopEntry {
    LOOPS
        .iter()
        .find(|entry| entry.ufunc.name() == ufunc && entry.types == types)
        .unwrap()
}

// ---------------------------------------------------------------------------------
// Arrays
// ---------------------------------------------------------------------------------

/// What output elements hold beforehand, to tell which ones were written.
const UNTOUCHED: i64 = -1_234_567_890_123;

/// The elements of an array in any layout.
struct Elements {
    buffer: Vec<u64>,
    stride: usize,
    offset: usize,
    swapped: bool,
    itemsize: usize,
    count: usize,
}

impl Elements {
    fn new(layout: &str, itemsize: usize, count: usize, filler: u8) -> Elements {
        let [stride, offset, swapped] = ints(layout)[..] else {
            panic!("malformed layout {layout}");
        };
        let (stride, offset) = (stride as usize, offset as usize);
        assert!(stride >= itemsize);
        Elements {
            buffer: vec![u64::from_ne_bytes([filler; 8]); (stride * count + offset) / 8 + 1],
            stride,
            offset,
            swapped: swapped == 1,
            itemsize,
            count,
        }
    }

    /// Whether NumPy calls them aligned: only if they have the size of an integer, which it
    /// copies them with.
    fn is_aligned(&self) -> bool {
        let alignment = match self.itemsize {
            size @ (1 | 2 | 4 | 8) => size,
            16 => 8,
            _ => return false,
        };
        (self.offset | self.stride).is_multiple_of(alignment)
    }

    fn with_ints(layout: &str, values: &[i64]) -> Elements {
        let mut elements = Elements::new(layout, 8, values.len(), 0);
        for (index, &value) in values.iter().enumerate() {
            let value = if elements.swapped {
                value.swap_bytes()
            } else {
                value
            };
            elements.write(index, &value.to_ne_bytes());
        }
        elements
    }

    fn with_strings(
        layout: &str,
        encoding: StringEncoding,
        itemsize: usize,
        strings: &[&str],
    ) -> Elements {
        let mut elements = Elements::new(layout, itemsize, strings.len(), 0);
        for (index, string) in strings.iter().enumerate() {
            let bytes: Vec<u8> = match encoding {
                StringEncoding::Bytes => unescape(string),
                StringEncoding::Ucs4 => code_points(string)
                    .into_iter()
                    .map(|code| {
                        if elements.swapped {
                            code.swap_bytes()
                        } else {
                            code
                        }
                    })
                    .flat_map(u32::to_ne_bytes)
                    .collect(),
            };
            assert!(bytes.len() <= itemsize);
            elements.write(index, &bytes);
        }
        elements
    }

    fn write(&mut self, index: usize, bytes: &[u8]) {
        assert!(index < self.count && bytes.len() <= self.itemsize);
        let start = self.offset + index * self.stride;
        // SAFETY: the buffer has room for `count` elements after the offset.
        unsafe {
            let element = self.buffer.as_mut_ptr().cast::<u8>().add(start);
            element.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
        }
    }

    fn read(&self, index: usize) -> &[u8] {
        assert!(index < self.count);
        let start = self.offset + index * self.stride;
        // SAFETY: as above.
        unsafe {
            let element = self.buffer.as_ptr().cast::<u8>().add(start);
            core::slice::from_raw_parts(element, self.itemsize)
        }
    }

    fn source(&self) -> Source {
        Source {
            ptr: self.buffer.as_ptr().cast::<u8>().wrapping_add(self.offset),
            stride: self.stride as isize,
            swapped: self.swapped,
        }
    }

    fn target(&mut self) -> Target {
        Target {
            ptr: self
                .buffer
                .as_mut_ptr()
                .cast::<u8>()
                .wrapping_add(self.offset),
            stride: self.stride as isize,
            swapped: self.swapped,
        }
    }

    fn ints(&self) -> Vec<i64> {
        (0..self.count)
            .map(|index| {
                let value = i64::from_ne_bytes(self.read(index).try_into().unwrap());
                if self.swapped {
                    value.swap_bytes()
                } else {
                    value
                }
            })
            .collect()
    }

    /// The strings without the zeros at their end.
    fn strings(&self, encoding: StringEncoding) -> Vec<String> {
        (0..self.count)
            .map(|index| {
                let bytes = self.read(index);
                let text: String = match encoding {
                    StringEncoding::Bytes => bytes.iter().map(|&byte| char::from(byte)).collect(),
                    StringEncoding::Ucs4 => bytes
                        .as_chunks()
                        .0
                        .iter()
                        .map(|code| {
                            let code = u32::from_ne_bytes(*code);
                            let code = if self.swapped {
                                code.swap_bytes()
                            } else {
                                code
                            };
                            char::from_u32(code).unwrap()
                        })
                        .collect(),
                };
                text.trim_end_matches('\0').to_owned()
            })
            .collect()
    }
}

// ---------------------------------------------------------------------------------
// Longer operations
// ---------------------------------------------------------------------------------

/// What `np.datetime_as_string` does with its arguments.
fn datetime_as_string(
    meta: &DatetimeMetaData,
    value: &str,
    unit: &str,
    timezone: &str,
    casting: Casting,
    env: &mut FixedEnvironment,
) -> Result<String> {
    let unit = (unit != "-").then(|| unescape(unit));
    let unit = parse_as_string_unit(unit.as_deref(), meta.base, casting)?;
    let timezone = match timezone.strip_prefix("offset ") {
        Some(minutes) => Timezone::Offset(minutes.parse().unwrap()),
        None => parse_as_string_timezone(timezone.as_bytes())?,
    };
    let dts = convert_datetime64_to_datetimestruct(meta, value.parse().unwrap())?;
    datetimestruct_to_string(&dts, timezone, unit, casting, env)
}

/// Finds the unit for an array of objects in the way that array coercion does.
fn discover(
    kind: TimeKind,
    items: &[&str],
    env: &mut FixedEnvironment,
) -> Result<DatetimeMetaData> {
    let start = DatetimeMetaData::GENERIC;
    let mut found: Option<TimeType> = None;
    for item in items {
        let item = object(item, None)?.unwrap();
        let meta = match (kind, item.time_object()) {
            // Scalars of the other type just pass on their unit.
            (TimeKind::Datetime, TimeObject::Timedelta64 { meta, .. })
            | (TimeKind::Timedelta, TimeObject::Datetime64 { meta, .. }) => meta,
            (TimeKind::Datetime, item) => find_object_datetime64_meta(&start, &item, env)?,
            (TimeKind::Timedelta, item) => find_object_timedelta64_meta(&start, &item)?,
        };
        let new = TimeType { kind, meta };
        found = Some(match found {
            None => new,
            Some(old) => promote_types(&new, &old)?,
        });
    }
    Ok(found.unwrap().meta)
}

/// The type, the length and up to five elements of a range.
fn arange(args: [&str; 3], dtype: &str, env: &mut FixedEnvironment) -> Result<String> {
    let mut objects = Vec::new();
    for arg in args {
        objects.push(object(arg, Some(env))?);
    }
    let objects: Vec<Option<TimeObject<'_>>> = objects
        .iter()
        .map(|object| object.as_ref().map(Object::time_object))
        .collect();
    let dtype = (dtype != "-").then(|| time_type(dtype));
    let range = datetime_arange(
        objects[0].as_ref(),
        objects[1].as_ref(),
        objects[2].as_ref(),
        dtype.as_ref(),
        env,
    )?;
    let mut values = vec![0; range.length.clamp(0, 5) as usize];
    range.fill(&mut values);
    Ok(format!(
        "{} {} {}",
        show_type(range.dtype),
        range.length,
        join(values)
    ))
}

/// Runs an inner loop. Inputs with a single element have stride zero, the others are
/// `stretch` elements apart.
fn run_loop(entry: &LoopEntry, stretch: usize, operands: &[&str]) -> String {
    let (input_types, output_types) = entry.types.split_once("->").unwrap();
    let mut buffers: Vec<Vec<u64>> = Vec::new();
    let mut steps = Vec::new();
    let mut count = 1;
    for (code, operand) in input_types.chars().zip(operands) {
        let values: Vec<u64> = operand
            .split(',')
            .filter(|value| !value.is_empty())
            .map(|value| match code {
                // A signaling NaN raises a flag, the others do not.
                'd' if value == "sNaN" => f64::INFINITY.to_bits() + 1,
                'd' => value.parse::<f64>().unwrap().to_bits(),
                _ => value.parse::<i64>().unwrap() as u64,
            })
            .collect();
        if values.len() == 1 {
            steps.push(0);
            buffers.push(values);
        } else {
            count = values.len();
            steps.push(8 * stretch as isize);
            buffers.push(
                values
                    .into_iter()
                    .flat_map(|value| core::iter::once(value).chain(vec![0; stretch - 1]))
                    .collect(),
            );
        }
    }
    for code in output_types.chars() {
        buffers.push(vec![UNTOUCHED as u64; count]);
        steps.push(if code == '?' { 1 } else { 8 });
    }
    let args: Vec<*mut u8> = buffers
        .iter_mut()
        .map(|buffer| buffer.as_mut_ptr().cast())
        .collect();
    // SAFETY: every buffer has `count` aligned elements of the right type, or one and
    // stride zero.
    let done = unsafe { (entry.run)(&args, &[count as isize], &steps) };

    let mut text = String::new();
    for (code, buffer) in output_types.chars().zip(&buffers[entry.ufunc.nin()..]) {
        let values: Vec<String> = match code {
            '?' => buffer
                .iter()
                .flat_map(|word| word.to_ne_bytes())
                .take(count)
                .map(|value| value.to_string())
                .collect(),
            'd' => buffer
                .iter()
                .map(|&bits| format!("{:?}", f64::from_bits(bits)))
                .collect(),
            _ => buffer
                .iter()
                .map(|&bits| (bits as i64).to_string())
                .collect(),
        };
        text += &values.join(",");
        text.push(' ');
    }
    text + &show(done, |flags| format!("flags {}", flags.0))
}

/// `ufunc.reduce` or `ufunc.accumulate`.
fn fold(entry: &LoopEntry, reduce: bool, stretch: usize, values: &[i64]) -> String {
    let mut input = vec![0i64; values.len() * stretch];
    for (slot, &value) in input.iter_mut().step_by(stretch).zip(values) {
        *slot = value;
    }
    let mut output = vec![UNTOUCHED; if reduce { 1 } else { values.len() }];
    output[0] = values[0];
    let first = output.as_mut_ptr().cast::<u8>();
    let second = input.as_mut_ptr().wrapping_add(stretch).cast::<u8>();
    let count = values.len() as isize - 1;
    let step = 8 * stretch as isize;
    // SAFETY: there are `count` more inputs after the first, and as many outputs unless
    // the first output is used for all of them.
    let done = unsafe {
        if reduce {
            (entry.run)(&[first, second, first], &[count], &[0, step, 0])
        } else {
            (entry.run)(
                &[first, second, first.wrapping_add(8)],
                &[count],
                &[8, step, 8],
            )
        }
    };
    show(done, |flags| format!("{} flags {}", join(output), flags.0))
}

/// Calls a business day function for a whole array.
fn busday(
    [mask, holidays]: [&str; 2],
    count: usize,
    run: impl FnOnce(&BusdayCalendar, *mut u8) -> Result<()>,
) -> String {
    let mask = match weekmask(mask) {
        Ok(mask) => mask,
        Err(error) => return show_error(&error),
    };
    let calendar = BusdayCalendar::from_parts(mask, ints(holidays));
    let mut output = vec![UNTOUCHED; count];
    match run(&calendar, output.as_mut_ptr().cast()) {
        Ok(()) => join(output),
        Err(error) => format!("{} {}", join(output), show_error(&error)),
    }
}
