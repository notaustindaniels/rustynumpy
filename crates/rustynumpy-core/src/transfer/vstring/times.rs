//! Casts between `StringDType` and `datetime64` or `timedelta64`.

use super::numbers::{parse_int, write_int};
use super::{Convert, Texts, each};
use crate::datetime::NAT;
use crate::datetime::calendar::{
    convert_datetime64_to_datetimestruct, convert_datetimestruct_to_datetime64,
};
use crate::datetime::iso8601::{
    DATETIME_MAX_ISO8601_STRLEN, Timezone, make_iso_8601_datetime, parse_iso_8601_datetime,
};
use crate::datetime::meta::DatetimeMetaData;
use crate::datetime::unit::Casting;
use crate::dtype::{DType, DatetimeMeta, TypeNum};
use crate::environment::HostEnvironment;
use crate::error::{Error, Result};
use crate::transfer::Transfer;
use crate::vstring::{self, Missing, VString, VStringInfo};

/// The casts from strings to a datetime dtype.
pub(super) fn from_vstring(info: &VStringInfo, dst: &DType) -> Box<dyn Transfer> {
    let texts = match info.missing() {
        // Missing elements become NaT.
        Missing::NanLike(_) | Missing::Other(_) => Texts { missing: None },
        Missing::None | Missing::Str { .. } => Texts::with_missing(info.default_string()),
    };
    let swap = dst.is_swapped();
    match dst.num() {
        TypeNum::Datetime => each(ToDatetime {
            texts,
            meta: metadata(dst),
            swap,
        }),
        _ => each(ToTimedelta { texts, swap }),
    }
}

/// The casts from a datetime dtype to strings.
pub(super) fn to_vstring(src: &DType, info: &VStringInfo) -> Box<dyn Transfer> {
    let nat = match info.has_missing() {
        true => VString::MISSING,
        false => VString::new("NaT").expect("short strings are not allocated"),
    };
    let swap = src.is_swapped();
    match src.num() {
        TypeNum::Datetime => each(FromDatetime {
            nat,
            meta: metadata(src),
            swap,
        }),
        _ => each(FromTimedelta { nat, swap }),
    }
}

fn metadata(dtype: &DType) -> DatetimeMetaData {
    dtype
        .datetime_meta()
        .unwrap_or(DatetimeMeta::GENERIC)
        .into()
}

/// # Safety
/// `src` must be readable for eight bytes.
#[inline]
unsafe fn read(src: *const u8, swap: bool) -> i64 {
    // SAFETY: guaranteed by the caller.
    let value = unsafe { src.cast::<i64>().read_unaligned() };
    if swap { value.swap_bytes() } else { value }
}

/// # Safety
/// `dst` must be writable for eight bytes.
#[inline]
unsafe fn write(dst: *mut u8, value: i64, swap: bool) {
    let value = if swap { value.swap_bytes() } else { value };
    // SAFETY: guaranteed by the caller.
    unsafe { dst.cast::<i64>().write_unaligned(value) };
}

/// Whether casts take a text for NaT.
#[inline]
fn is_nat(text: &[u8]) -> bool {
    text.is_empty() || text.eq_ignore_ascii_case(b"nat")
}

/// `string_to_datetime`
struct ToDatetime {
    texts: Texts,
    meta: DatetimeMetaData,
    swap: bool,
}

impl Convert for ToDatetime {
    type Run = HostEnvironment;

    unsafe fn convert(
        &self,
        env: &mut HostEnvironment,
        src: *const u8,
        dst: *mut u8,
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let text = unsafe { self.texts.get(src)? };
        let value = match text {
            Some(text) if !is_nat(text) => {
                let parsed = parse_iso_8601_datetime(text, None, Casting::Unsafe, env);
                let parsed = env.finish(parsed)?;
                convert_datetimestruct_to_datetime64(&self.meta, &parsed.dts)?
            }
            _ => NAT,
        };
        // SAFETY: as above.
        unsafe { write(dst, value, self.swap) };
        Ok(())
    }
}

/// `datetime_to_string`
struct FromDatetime {
    nat: VString,
    meta: DatetimeMetaData,
    swap: bool,
}

impl Convert for FromDatetime {
    type Run = HostEnvironment;

    unsafe fn convert(
        &self,
        env: &mut HostEnvironment,
        src: *const u8,
        dst: *mut u8,
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let value = unsafe { read(src, self.swap) };
        let text = if value == NAT {
            self.nat
        } else {
            let dts = convert_datetime64_to_datetimestruct(&self.meta, value)?;
            let mut buffer = [0; DATETIME_MAX_ISO8601_STRLEN];
            let length = make_iso_8601_datetime(
                &dts,
                &mut buffer,
                Timezone::Naive,
                Some(self.meta.base),
                Casting::Unsafe,
                env,
            );
            let text = &buffer[..env.finish(length)?];
            // SAFETY: digits, punctuation and `T`.
            unsafe { VString::from_utf8_unchecked(text) }.map_err(|_| {
                Error::memory("Failed to pack string while converting from a datetime.")
            })?
        };
        // SAFETY: as above.
        unsafe { vstring::store(dst, text) };
        Ok(())
    }
}

/// `string_to_timedelta`
struct ToTimedelta {
    texts: Texts,
    swap: bool,
}

impl Convert for ToTimedelta {
    type Run = Vec<u32>;

    #[inline]
    unsafe fn convert(&self, buffer: &mut Vec<u32>, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let text = unsafe { self.texts.get(src)? };
        let value = match text {
            Some(text) if !is_nat(text) => i64::try_from(parse_int(text, buffer)?)
                .map_err(|_| Error::overflow("int too big to convert"))?,
            _ => NAT,
        };
        // SAFETY: as above.
        unsafe { write(dst, value, self.swap) };
        Ok(())
    }
}

/// `timedelta_to_string`
struct FromTimedelta {
    nat: VString,
    swap: bool,
}

impl Convert for FromTimedelta {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller. `nat` owns no memory.
        unsafe {
            let text = match read(src, self.swap) {
                NAT => self.nat,
                value => write_int(value.unsigned_abs(), value < 0)?,
            };
            vstring::store(dst, text);
        }
        Ok(())
    }
}
