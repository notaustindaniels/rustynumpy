//! Public datetime conversion functions. The date/time kernels already
//! implement the calendar, ISO parsing, precision rules and NaT handling.

use super::*;
use crate::datetime::convert::{PythonEnvironment, read_date, to_pyerr};
use rustynumpy_core::datetime::{
    calendar::{
        DatetimeStruct, convert_datetime64_to_datetimestruct, convert_datetimestruct_to_datetime64,
    },
    iso8601::{self, Timezone},
    meta::DatetimeMetaData,
    unit::DatetimeUnit,
};

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,307=>split,308=>combine,309=>from_python,310=>iso_len,311=>format,312=>parse);
}

/// Read the unit as a C integer first. Only valid discriminants may be used
/// to construct the engine's Rust enum.
#[repr(C)]
struct Meta {
    base: c_int,
    num: c_int,
}

fn metadata(p: *const Meta) -> PyResult<DatetimeMetaData> {
    // SAFETY: the caller supplies a readable PyArray_DatetimeMetaData.
    let m = unsafe { &*p };
    let unit = DatetimeUnit::from_raw(m.base)
        .ok_or_else(|| PyValueError::new_err("invalid datetime unit"))?;
    if m.num <= 0 {
        return Err(PyValueError::new_err("invalid datetime multiplier"));
    }
    Ok(DatetimeMetaData::new(unit, m.num))
}

unsafe extern "C" fn split(meta: *const Meta, dt: i64, out: *mut DatetimeStruct) -> c_int {
    boundary(-1, |_py| {
        let result =
            convert_datetime64_to_datetimestruct(&metadata(meta)?, dt).map_err(to_pyerr)?;
        // SAFETY: the output is an npy_datetimestruct.
        unsafe {
            out.write(result);
        }
        Ok(0)
    })
}

unsafe extern "C" fn combine(meta: *const Meta, dt: *const DatetimeStruct, out: *mut i64) -> c_int {
    boundary(-1, |_py| {
        // SAFETY: a readable npy_datetimestruct and writable npy_datetime.
        unsafe {
            let value =
                convert_datetimestruct_to_datetime64(&metadata(meta)?, &*dt).map_err(to_pyerr)?;
            out.write(value);
        }
        Ok(0)
    })
}

unsafe extern "C" fn from_python(
    obj: Object,
    out: *mut DatetimeStruct,
    best: *mut c_int,
    apply_tz: c_int,
) -> c_int {
    boundary(-1, |py| {
        let Some((value, time)) = read_date(&object(py, obj)?, apply_tz != 0)? else {
            return Ok(1);
        };
        // SAFETY: best is an optional output parameter.
        unsafe {
            out.write(value);
            if !best.is_null() {
                best.write(
                    if time {
                        DatetimeUnit::Microsecond
                    } else {
                        DatetimeUnit::Day
                    }
                    .raw(),
                );
            }
        }
        Ok(0)
    })
}

extern "C" fn iso_len(local: c_int, base: c_int) -> c_int {
    iso8601::get_datetime_iso_8601_strlen(local != 0, DatetimeUnit::from_raw(base)) as c_int
}

unsafe extern "C" fn format(
    dt: *const DatetimeStruct,
    out: *mut u8,
    length: isize,
    local: c_int,
    utc: c_int,
    base: c_int,
    offset: c_int,
    rule: c_int,
) -> c_int {
    boundary(-1, |py| {
        // SAFETY: caller passes an initialized npy_datetimestruct.
        let dt = unsafe { dt.as_ref() }.ok_or_else(|| PyValueError::new_err("missing datetime"))?;
        // Both flags can be present. Outside the local calendar range
        // NumPy clears only the local bit, retaining the UTC suffix.
        let local = local != 0 && (offset != -1 || (1970..10_000).contains(&dt.year));
        let tz = match (local, utc != 0, offset) {
            (true, _, -1) => Timezone::Local,
            (true, _, n) => Timezone::Offset(n),
            (_, true, _) => Timezone::Utc,
            _ => Timezone::Naive,
        };
        if length < 0 || out.is_null() {
            return Err(PyValueError::new_err("invalid datetime output buffer"));
        }
        // Do not give the kernel a slice of uninitialized C memory.
        let mut buffer = [0u8; iso8601::DATETIME_MAX_ISO8601_STRLEN];
        let size = buffer.len().min(length as usize);
        let mut env = PythonEnvironment::new(py);
        let result = iso8601::make_iso_8601_datetime(
            dt,
            &mut buffer[..size],
            tz,
            DatetimeUnit::from_raw(base),
            casting(rule)?.into(),
            &mut env,
        );
        let written = env.finish(result)?;
        // SAFETY: caller provided length bytes. Terminate only if room
        // remains, like NumPy's fixed-width output.
        unsafe {
            out.copy_from_nonoverlapping(buffer.as_ptr(), size.min(written + 1));
        }
        Ok(0)
    })
}

unsafe extern "C" fn parse(
    s: *const u8,
    len: isize,
    base: c_int,
    rule: c_int,
    out: *mut DatetimeStruct,
    best: *mut c_int,
    special: *mut u8,
) -> c_int {
    boundary(-1, |py| {
        if len < 0 || (len > 0 && s.is_null()) {
            return Err(PyValueError::new_err("invalid datetime input length"));
        }
        let mut env = PythonEnvironment::new(py);
        // SAFETY: exactly len bytes of input, two optional output pointers.
        let result = iso8601::parse_iso_8601_datetime(
            unsafe { slice(s, len as usize) },
            DatetimeUnit::from_raw(base),
            casting(rule)?.into(),
            &mut env,
        );
        let parsed = env.finish(result)?;
        unsafe {
            out.write(parsed.dts);
            if !best.is_null() {
                best.write(parsed.bestunit.raw());
            }
            if !special.is_null() {
                special.write(parsed.special.into());
            }
        }
        Ok(0)
    })
}
