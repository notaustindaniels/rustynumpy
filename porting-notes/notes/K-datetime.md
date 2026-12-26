# K-datetime: notes of its authors

NaT is i64::MIN (calendar::NAT). Text arguments are &[u8]; Errors carry NumPy's type and message. meta = dtype::DateTimeMeta{base,num}.
== datetime::calendar (includes everything from calendar/meta.rs) ==
is_leapyear(year)->bool; days_in_month(year,month)->i32 (panics unless month is 1..=12)
days_from_civil(y,m,d)->i64; civil_from_days(days)->(i64,i32,i32); days_to_month_number(days)->i32
#[repr(C)] DateTimeFields{year:i64, month,day,hour,min,sec,us,ps,as_:i32} (layout of npy_datetimestruct): EPOCH, NAT, date(y,m,d), from_date(y,m,d)->Result, from_datetime(y,m,d,h,mi,s,us)->Result, is_nat, days, minutes, add_seconds(i32), add_minutes(i32), from_value(i64,meta)->Result<Self>, to_value(meta)->Result<i64>
#[repr(C)] TimeDeltaFields{day:i64, sec,us,ps,as_:i32}: from_value(i64,meta)->Result<Self>
cast_datetime_to_datetime / cast_timedelta_to_timedelta(src,dst,value)->Result<i64>   // scalar path
TimeCast::new(src,dst,is_timedelta)->Result; is_copy()->bool; apply(i64)->Result<i64>   // array path, build once per loop
datetime_item(v,meta)->Result<DateTimeItem{None,Int,Date,DateTime}>; timedelta_item(v,meta)->Result<TimeDeltaItem{None,Int,Delta}>
timedelta_from_parts(days,seconds,us,Option<meta>,Casting)->Result<(i64,meta)>
datetime_arange_length(start,stop,step)->Result<usize>
DateTimeUnit: ALL, as_str(), from_name(&[u8])->Option, parse(name,Option<metastr>)->Result
DateTimeMeta: metastr(skip_brackets)->String, is_equivalent(&other), parse(&[u8]) ("D", "25s", "[10us/3]"), parse_metastr(&[u8]) (bracketed part), from_tuple(unit,num,den), divide(den,Option<metastr>)
parse_datetime_typestr(&[u8])->Result<DType>   // "M8[25s]", "m8"
conversion_factor(src,dst)->Result<(num,denom)>; metadata_divides(dividend,divisor,strict)->bool
metadata_gcd(m1,m2,strict1,strict2)->Result<meta>
promote_datetime_types((meta,is_timedelta),(meta,is_timedelta))->Result<DType>
can_cast_datetime64_units / can_cast_timedelta64_units(src,dst,Casting)->bool; can_cast_datetime64_metadata / can_cast_timedelta64_metadata(src,dst,Casting)->bool
check_datetime64_metadata_cast / check_timedelta64_metadata_cast(object_type:&str,src,dst,Casting)->Result<()>
time_cast_level(src,dst,is_timedelta,same_byteorder)->(Casting, view:bool)
GENERIC_UNIT_DEPRECATION: text of the deprecation warning
== datetime::iso ==
parse_iso_8601_datetime(&[u8],Option<unit>,Casting)->Result<ParsedDateTime{fields,best_unit,special,has_timezone}>
  Issues the timezone UserWarning itself through crate::warnings: do not issue it again.
parse_iso_8601_datetime_with(..,&mut dyn FnMut(Category,&str)->Result<()>): the warning goes to the callback
parse_iso_8601_codepoints(&[u32],Option<unit>,Casting): UCS4 string elements
datetime_from_string / timedelta_from_string(&[u8],Option<meta>,Casting)->Result<(i64,meta)>   // np.datetime64(str), np.timedelta64(str)
combine_string_metadata(meta,&[u8])->Result<meta>: fold over a string array from DateTimeMeta::GENERIC to find its unit
iso_8601_strlen(local,Option<unit>)->usize (includes the final NUL); MAX_ISO_8601_STRLEN = 62; TIMEZONE_WARNING
IsoOptions{local,utc,unit:Option (None = auto),tzoffset:Option<i32> minutes (None or -1 = system zone),casting}, Default
IsoOptions::for_datetime_as_string(base unit,unit:Option<&[u8]>,timezone:Option<&[u8]>,Casting)->Result<IsoOptions>
  For a tzinfo object set local = true and give each value its own tzoffset.
write_iso_8601_datetime(&fields,&mut [u8],&opts)->Result<usize>: text length; writes a NUL after the text if it fits
make_iso_8601_datetime(&fields,&opts)->Result<String>
== datetime::busday (dates are i64 days since 1970-01-01) ==
BusDayRoll{Following,Preceding,ModifiedFollowing,ModifiedPreceding,Nat,Raise(default)}: parse(&[u8]), FromStr
WeekMask=[bool;7], Monday first; DEFAULT_WEEKMASK; parse_weekmask(&[u8])->Result; weekmask_from_slice(&[bool])->Result
normalize_holidays(&mut Vec<i64>,&WeekMask): sort, unique, drop NaT and days already closed by the mask
BusDayCalendar::new(mask,holidays)->Result (busdaycalendar(): all-zero mask is an error); from_parts(mask,holidays) (busday functions, infallible); both normalise the holidays
  weekmask(), busdays_in_weekmask(), holidays(), check_weekmask()->Result (call once before a loop, also for empty input), is_business_day(d)->bool, roll(d,roll)->Result<i64>, offset(d,n,roll)->Result<i64>, count(begin,end)->Result<i64>

Known gaps (missing):
- The year folding of get_localtime for 32-bit time_t is not ported: only 64-bit time_t is supported, where NumPy does not use it.
- Local time on non-unix systems (timezone='local' without tzoffset, and 'today') returns a NotImplemented error.
- Deliberate difference: where NumPy crashes with a division by zero (divisor 0 in metadata such as '[s/0]', multiplier 0 in conversion factors and casts), we return our own ValueError. No golden records exist for these cases; a Rust test only checks that they are harmless.
- Left to the array/Python layers, since they need arrays or Python objects: the converters for holidays and weekmask arrays with their own messages (e.g. 'holidays must be a provided as a one-dimensional array'), unit discovery for object arrays, tzinfo.utcoffset calls, scalar hashes.
- Error paths that rest on reading the C source rather than on golden records: the RuntimeError for corrupted timedelta metadata, and a warning handler that raises.

Changed later:
None. No public signature changed; only private helpers and doc comments were added.

Known gaps (remaining):
- datetime64[D] to [nW] with n > 1 for the five days i64::MIN+1 to i64::MIN+5 differs by 1 from the NumPy wheel. NumPy's result is already garbage there: signed overflow is undefined in C and the value depends on the compiler's optimiser. Not reproduced.
- busday_offset with roll 'following'/'forward' (or a modified roll) that walks past i64::MAX and lands on the not-a-time number: we return NaT, as the C source says; the compiled wheel has optimised that check away and carries on. Not reproduced.
- Local time (timezone='local' without tzoffset, and 'today') returns NotImplemented on non-unix systems. The year folding for a 32-bit time_t is not ported; NumPy does not use it with a 64-bit time_t.
- Divisor 0 ('[s/0]') and multiplier 0 ('[0s]' in conversions) return our own ValueError where NumPy crashes, so there is no reference value.
- Speed: datetime64[D] to [Y] in the common date range is still about 2 times slower than NumPy (9 to 12 ns against 5 to 9 ns per value; noisy, shared machine). The package text names no speed target.
- Left to the array and Python layers, as the engineer reported: converters for holidays and weekmask objects with their own messages, unit discovery in object arrays, tzinfo.utcoffset calls, scalar hashes.
- Miri was not run: the only `unsafe` in the package is the call to the C function localtime_r, which I checked by reading.
