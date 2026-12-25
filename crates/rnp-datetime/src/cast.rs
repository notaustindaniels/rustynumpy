//! Array casts to, from and between datetimes and timedeltas.
//!
//! Ported from the datetime section of `_core/src/multiarray/dtype_transfer.c`
//! (`get_nbo_cast_datetime_transfer_function` and the strided loops above it), the cast
//! registration in `_core/src/multiarray/datetime.c`
//! (`time_to_time_get_loop`, `time_to_string_resolve_descriptors`,
//! `PyArray_InitializeDatetimeCasts`), `find_string_array_datetime64_type`, and the type
//! conversions of `_core/src/multiarray/arraytypes.c.src`.
//!
//! All loops stop at the first element that fails. As in NumPy, the elements before it
//! have been written; loops that NumPy runs through buffers of 128 elements (byte-swapped
//! data and Unicode strings) write nothing of the block with the error.

use core::ops::Range;

use crate::NAT;
use crate::calendar::{
    Scale, convert_datetime64_to_datetimestruct, convert_datetimestruct_to_datetime64,
};
use crate::env::Environment;
use crate::error::{DatetimeError, Result, TimeKind};
use crate::fpflags::FpFlags;
use crate::iso8601::{
    NoEnvironment, Timezone, get_datetime_iso_8601_strlen, make_iso_8601_datetime,
    parse_iso_8601_datetime,
};
use crate::meta::{
    DatetimeMetaData, compute_datetime_metadata_greatest_common_divisor,
    get_datetime_conversion_factor,
};
use crate::pyfields::{
    TIMEDELTA_MAX_STRLEN, TimeObject, convert_pyobject_to_timedelta, write_timedelta64_string,
};
use crate::unit::{Casting, DatetimeUnit};

/// `NPY_LOWLEVEL_BUFFER_BLOCKSIZE`
const BLOCK: usize = 128;

/// The elements of an array to read from: a pointer to the first and the distance
/// between them in bytes. No alignment is required.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    /// The first element.
    pub ptr: *const u8,
    /// Bytes from one element to the next.
    pub stride: isize,
    /// Whether the elements are in the opposite byte order.
    pub swapped: bool,
}

/// The elements of an array to write to; see [`Source`].
#[derive(Clone, Copy, Debug)]
pub struct Target {
    /// The first element.
    pub ptr: *mut u8,
    /// Bytes from one element to the next.
    pub stride: isize,
    /// Whether the elements are in the opposite byte order.
    pub swapped: bool,
}

impl Source {
    /// # Safety
    ///
    /// Element `index` must exist.
    #[inline(always)]
    unsafe fn at(&self, index: usize) -> *const u8 {
        // SAFETY: the caller guarantees that the element exists.
        unsafe { self.ptr.offset(index as isize * self.stride) }
    }

    /// # Safety
    ///
    /// Element `index` must exist and have eight readable bytes.
    #[inline(always)]
    unsafe fn read(&self, index: usize) -> i64 {
        // SAFETY: as above.
        let value = unsafe { self.at(index).cast::<i64>().read_unaligned() };
        if self.swapped {
            value.swap_bytes()
        } else {
            value
        }
    }
}

impl Target {
    /// # Safety
    ///
    /// Element `index` must exist.
    #[inline(always)]
    unsafe fn at(&self, index: usize) -> *mut u8 {
        // SAFETY: the caller guarantees that the element exists.
        unsafe { self.ptr.offset(index as isize * self.stride) }
    }

    /// # Safety
    ///
    /// Element `index` must exist and have eight writable bytes.
    #[inline(always)]
    unsafe fn write(&self, index: usize, value: i64) {
        let value = if self.swapped {
            value.swap_bytes()
        } else {
            value
        };
        // SAFETY: as above.
        unsafe { self.at(index).cast::<i64>().write_unaligned(value) }
    }
}

/// Splits `0..count` into NumPy's buffer blocks.
fn blocks(count: usize) -> impl Iterator<Item = Range<usize>> {
    (0..count)
        .step_by(BLOCK)
        .map(move |start| start..count.min(start + BLOCK))
}

// ---------------------------------------------------------------------------------
// Between units
// ---------------------------------------------------------------------------------

/// A cast between two datetime or two timedelta types, prepared for many elements.
///
/// This is not in every case the cast of single values that
/// [`cast_datetime_to_datetime`](crate::calendar::cast_datetime_to_datetime) does.
/// Array casts of datetimes multiply by a factor unless years or months are involved,
/// which checks for overflow, whereas scalars always go through the fields, which mostly
/// does not.
#[derive(Clone, Copy, Debug)]
pub struct TimeCast {
    plan: Plan,
}

#[derive(Clone, Copy, Debug)]
enum Plan {
    /// Equal metadata.
    Copy,
    /// `_strided_to_strided_datetime_cast`
    Linear(Scale),
    /// `_strided_to_strided_datetime_general_cast`
    Fields {
        src: DatetimeMetaData,
        dst: DatetimeMetaData,
    },
}

impl TimeCast {
    /// `time_to_time_get_loop`: chooses how to cast from `src` to `dst`.
    ///
    /// Fails if there is no conversion factor. For the odd metadata with multiplier
    /// zero, on which NumPy crashes or raises `SystemError`, this is
    /// [`DatetimeError::UnitOverflow`].
    pub fn new(
        kind: TimeKind,
        src: &DatetimeMetaData,
        dst: &DatetimeMetaData,
    ) -> Result<TimeCast> {
        if src == dst {
            return Ok(TimeCast { plan: Plan::Copy });
        }
        let (num, denom) = get_datetime_conversion_factor(src, dst)?;
        if num == 0 || denom == 0 {
            return Err(DatetimeError::UnitOverflow(kind));
        }
        let nonlinear = |meta: &DatetimeMetaData| meta.base <= DatetimeUnit::Month;
        let plan = if kind == TimeKind::Datetime && (nonlinear(src) || nonlinear(dst)) {
            Plan::Fields {
                src: *src,
                dst: *dst,
            }
        } else {
            Plan::Linear(Scale::new(num, denom))
        };
        Ok(TimeCast { plan })
    }

    /// Casts one element.
    pub fn convert(&self, value: i64) -> Result<i64> {
        match &self.plan {
            Plan::Copy => Ok(value),
            Plan::Linear(scale) => {
                if value == NAT {
                    Ok(NAT)
                } else if scale.fits(value) {
                    Ok(scale.apply(value))
                } else {
                    Err(Self::overflow())
                }
            }
            Plan::Fields { src, dst } => {
                let dts = convert_datetime64_to_datetimestruct(src, value)?;
                convert_datetimestruct_to_datetime64(dst, &dts)
            }
        }
    }

    /// NumPy says "datetime64" even if the cast is between timedeltas.
    #[cold]
    fn overflow() -> DatetimeError {
        DatetimeError::UnitOverflow(TimeKind::Datetime)
    }

    /// Casts a slice.
    ///
    /// # Panics
    ///
    /// If the lengths differ.
    pub fn convert_slice(&self, src: &[i64], dst: &mut [i64]) -> Result<()> {
        assert_eq!(src.len(), dst.len(), "source and target lengths differ");
        let count = src.len();
        // SAFETY: both slices have `count` contiguous elements and cannot overlap.
        unsafe {
            self.run(
                Source {
                    ptr: src.as_ptr().cast(),
                    stride: 8,
                    swapped: false,
                },
                Target {
                    ptr: dst.as_mut_ptr().cast(),
                    stride: 8,
                    swapped: false,
                },
                count,
            )
        }
    }

    /// Casts `count` elements of an array.
    ///
    /// # Safety
    ///
    /// `src` and `dst` must describe `count` elements of eight bytes that are valid for
    /// reading and writing, respectively. They may be the same elements. If they overlap
    /// in any other way, the results are unspecified.
    pub unsafe fn run(&self, src: Source, dst: Target, count: usize) -> Result<()> {
        if let Plan::Copy = self.plan {
            // SAFETY: guaranteed by the caller.
            unsafe { copy(src, dst, count) };
            return Ok(());
        }
        if src.swapped || dst.swapped {
            let mut input = [0i64; BLOCK];
            let mut output = [0i64; BLOCK];
            for block in blocks(count) {
                let len = block.len();
                for (slot, index) in input.iter_mut().zip(block.clone()) {
                    // SAFETY: `index` is less than `count`.
                    *slot = unsafe { src.read(index) };
                }
                self.convert_block(&input[..len], &mut output[..len])
                    .map_err(|(_, error)| error)?;
                for (&value, index) in output.iter().zip(block) {
                    // SAFETY: as above.
                    unsafe { dst.write(index, value) };
                }
            }
            return Ok(());
        }
        if src.stride == 8 {
            let mut output = [0i64; BLOCK];
            // The input can be used in place if it is aligned.
            if src.ptr.cast::<i64>().is_aligned() {
                for block in blocks(count) {
                    let len = block.len();
                    // SAFETY: the elements are contiguous and aligned, and nothing is
                    // written while the slice exists.
                    let input = unsafe {
                        core::slice::from_raw_parts(src.at(block.start).cast::<i64>(), len)
                    };
                    let done = self.convert_block(input, &mut output[..len]);
                    // SAFETY: guaranteed by the caller.
                    unsafe { finish_block(done, &output, dst, block)? };
                }
                return Ok(());
            }
        }
        let mut input = [0i64; BLOCK];
        let mut output = [0i64; BLOCK];
        for block in blocks(count) {
            let len = block.len();
            for (slot, index) in input.iter_mut().zip(block.clone()) {
                // SAFETY: `index` is less than `count`.
                *slot = unsafe { src.read(index) };
            }
            let done = self.convert_block(&input[..len], &mut output[..len]);
            // SAFETY: guaranteed by the caller.
            unsafe { finish_block(done, &output, dst, block)? };
        }
        Ok(())
    }

    /// Casts one block. On failure returns how many elements were converted before the
    /// error.
    #[inline]
    fn convert_block(
        &self,
        input: &[i64],
        output: &mut [i64],
    ) -> core::result::Result<(), (usize, DatetimeError)> {
        match &self.plan {
            Plan::Copy => output.copy_from_slice(input),
            Plan::Linear(scale) => {
                if let Err(done) = scale.apply_slice(input, output) {
                    return Err((done, Self::overflow()));
                }
            }
            Plan::Fields { src, dst } => {
                for (index, (&value, slot)) in input.iter().zip(output).enumerate() {
                    *slot = convert_datetime64_to_datetimestruct(src, value)
                        .and_then(|dts| convert_datetimestruct_to_datetime64(dst, &dts))
                        .map_err(|error| (index, error))?;
                }
            }
        }
        Ok(())
    }
}

/// Writes the elements of a block that were converted successfully.
///
/// # Safety
///
/// `dst` must have the elements of `block`.
#[inline(always)]
unsafe fn finish_block(
    done: core::result::Result<(), (usize, DatetimeError)>,
    output: &[i64; BLOCK],
    dst: Target,
    block: Range<usize>,
) -> Result<()> {
    let (len, result) = match done {
        Ok(()) => (block.len(), Ok(())),
        Err((len, error)) => (len, Err(error)),
    };
    let output = &output[..len];
    if dst.stride == 8 {
        // SAFETY: the elements are contiguous.
        unsafe {
            core::ptr::copy_nonoverlapping(
                output.as_ptr().cast::<u8>(),
                dst.at(block.start),
                8 * len,
            );
        }
    } else {
        for (offset, &value) in output.iter().enumerate() {
            // SAFETY: the element is within the block.
            unsafe { dst.write(block.start + offset, value) };
        }
    }
    result
}

/// Copies 64-bit elements, swapping bytes if the byte orders differ.
///
/// # Safety
///
/// See [`TimeCast::run`].
unsafe fn copy(src: Source, dst: Target, count: usize) {
    let swap = src.swapped != dst.swapped;
    if !swap && src.stride == 8 && dst.stride == 8 {
        // SAFETY: guaranteed by the caller; `copy` allows overlap.
        unsafe { core::ptr::copy(src.ptr, dst.ptr, 8 * count) };
        return;
    }
    let src = Source {
        swapped: swap,
        ..src
    };
    let dst = Target {
        swapped: false,
        ..dst
    };
    for index in 0..count {
        // SAFETY: guaranteed by the caller.
        unsafe { dst.write(index, src.read(index)) };
    }
}

// ---------------------------------------------------------------------------------
// Numbers
// ---------------------------------------------------------------------------------

/// The numeric dtypes, as far as the casting level to `timedelta64` depends on them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NumericClass {
    /// `bool`
    Bool,
    /// Signed integers, and unsigned ones of at most 32 bits.
    Integer,
    /// `uint64`
    Uint64,
    /// Floating point and complex numbers.
    Inexact,
}

/// The casting level from a numeric dtype to `datetime64` or `timedelta64`, as
/// registered by `PyArray_InitializeDatetimeCasts`.
///
/// The level in the other direction, between `datetime64` and `timedelta64`, and between
/// either and strings is always [`Casting::Unsafe`].
pub const fn numeric_to_time_casting(class: NumericClass, kind: TimeKind) -> Casting {
    match (kind, class) {
        (TimeKind::Timedelta, NumericClass::Bool | NumericClass::Integer) => Casting::Safe,
        (TimeKind::Timedelta, NumericClass::Uint64) => Casting::SameKind,
        _ => Casting::Unsafe,
    }
}

/// Casts a floating point number to a datetime or timedelta: NaN becomes NaT, anything
/// else is rounded toward zero. Values out of range become NaT and raise the "invalid"
/// flag, as they do on x86-64; the C code has undefined behaviour there.
///
/// Integers and booleans (as 0 or 1) keep their value, `uint64` wraps around. Half
/// precision goes through `f32` with NaN turned into NaT beforehand, and complex numbers
/// lose their imaginary part. In the other direction, a time converts like an `int64`;
/// to `bool` it is `value != 0`, and half precision goes through `f32`.
#[inline]
pub fn time_from_f64(value: f64) -> (i64, FpFlags) {
    if value.is_nan() {
        return (NAT, FpFlags::NONE);
    }
    // The lower bound is a power of two and exact; the upper one is excluded.
    if (-9_223_372_036_854_775_808.0..9_223_372_036_854_775_808.0).contains(&value) {
        (value as i64, FpFlags::NONE)
    } else {
        (NAT, FpFlags::INVALID)
    }
}

/// [`time_from_f64`] for single precision.
#[inline]
pub fn time_from_f32(value: f32) -> (i64, FpFlags) {
    time_from_f64(f64::from(value))
}

// ---------------------------------------------------------------------------------
// Strings
// ---------------------------------------------------------------------------------

/// How the strings of an array are stored.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StringEncoding {
    /// dtype `S`: bytes, padded with NUL.
    Bytes,
    /// dtype `U`: UCS-4, padded with NUL. The byte order is that of the
    /// [`Source`] or [`Target`].
    Ucs4,
}

/// `time_to_string_resolve_descriptors`: the item size in bytes for casting to a string
/// dtype. `given` is the item size of the requested dtype, if it has one.
///
/// Datetimes keep a given size even if it is too short, which fails later. Timedeltas are
/// cut off at 21 characters.
pub const fn time_to_string_itemsize(
    kind: TimeKind,
    meta: &DatetimeMetaData,
    encoding: StringEncoding,
    given: Option<usize>,
) -> usize {
    let char_size = match encoding {
        StringEncoding::Bytes => 1,
        StringEncoding::Ucs4 => 4,
    };
    match (kind, given) {
        (TimeKind::Datetime, Some(given)) => given,
        (TimeKind::Datetime, None) => {
            char_size * get_datetime_iso_8601_strlen(false, Some(meta.base))
        }
        (TimeKind::Timedelta, Some(given)) if given < 21 * char_size => given,
        (TimeKind::Timedelta, _) => 21 * char_size,
    }
}

/// Reads fixed-width UCS-4 strings.
#[derive(Clone, Copy)]
struct Ucs4Source {
    src: Source,
    chars: usize,
}

impl Ucs4Source {
    /// # Safety
    ///
    /// The element must be readable.
    #[inline(always)]
    unsafe fn code_point(&self, index: usize, position: usize) -> u32 {
        // SAFETY: guaranteed by the caller.
        let value = unsafe {
            self.src
                .at(index)
                .add(4 * position)
                .cast::<u32>()
                .read_unaligned()
        };
        if self.src.swapped {
            value.swap_bytes()
        } else {
            value
        }
    }

    /// The error for the first run of code points in an element that match `is_bad`.
    ///
    /// # Safety
    ///
    /// The element must be readable.
    unsafe fn check(
        &self,
        index: usize,
        encoding: &'static str,
        reason: &'static str,
        is_bad: impl Fn(u32) -> bool,
    ) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        let bad = |position| is_bad(unsafe { self.code_point(index, position) });
        let Some(start) = (0..self.chars).position(&bad) else {
            return Ok(());
        };
        let end = (start..self.chars)
            .find(|&position| !bad(position))
            .unwrap_or(self.chars);
        Err(DatetimeError::UnicodeEncode {
            encoding,
            element: index,
            start,
            end,
            // SAFETY: as above.
            code_point: unsafe { self.code_point(index, start) },
            reason,
        })
    }

    /// # Safety
    ///
    /// The element must be readable.
    unsafe fn check_ascii(&self, index: usize) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe { self.check(index, "ascii", "ordinal not in range(128)", |c| c >= 0x80) }
    }

    /// Copies an element that is known to be ASCII.
    ///
    /// # Safety
    ///
    /// The element must be readable.
    #[inline(always)]
    unsafe fn copy_ascii(&self, index: usize, out: &mut [u8]) {
        for (position, byte) in out[..self.chars].iter_mut().enumerate() {
            // SAFETY: guaranteed by the caller.
            *byte = unsafe { self.code_point(index, position) } as u8;
        }
    }
}

/// `strnlen`: an element up to the first NUL.
fn until_nul(element: &[u8]) -> &[u8] {
    let len = element
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(element.len());
    &element[..len]
}

/// What NumPy makes of a fixed-width string when it creates a scalar from it.
fn without_trailing_nuls(element: &[u8]) -> &[u8] {
    let len = element
        .iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |last| last + 1);
    &element[..len]
}

/// Calls `f` with the bytes of every element up to its first NUL.
///
/// # Safety
///
/// `src` must describe `count` readable elements of `itemsize` bytes.
unsafe fn for_each_string(
    src: Source,
    encoding: StringEncoding,
    itemsize: usize,
    count: usize,
    mut f: impl FnMut(usize, &[u8]) -> Result<()>,
) -> Result<()> {
    match encoding {
        StringEncoding::Bytes => {
            for index in 0..count {
                // SAFETY: guaranteed by the caller.
                let element = unsafe { core::slice::from_raw_parts(src.at(index), itemsize) };
                f(index, until_nul(element))?;
            }
        }
        StringEncoding::Ucs4 => {
            let text = Ucs4Source {
                src,
                chars: itemsize / 4,
            };
            with_buffer(text.chars, |buffer| {
                for block in blocks(count) {
                    // NumPy encodes a whole block before it looks at any element.
                    for index in block.clone() {
                        // SAFETY: guaranteed by the caller.
                        unsafe { text.check_ascii(index)? };
                    }
                    for index in block {
                        // SAFETY: as above.
                        unsafe { text.copy_ascii(index, buffer) };
                        f(index, until_nul(buffer))?;
                    }
                }
                Ok(())
            })?;
        }
    }
    Ok(())
}

/// Provides a zeroed buffer, from the stack if it is short.
fn with_buffer<T>(len: usize, f: impl FnOnce(&mut [u8]) -> T) -> T {
    const SHORT: usize = 256;
    if len <= SHORT {
        f(&mut [0; SHORT][..len])
    } else {
        f(&mut vec![0; len])
    }
}

/// `_strided_to_strided_string_to_datetime`, and its counterpart for Unicode: parses
/// strings with same-kind casting.
///
/// # Safety
///
/// `src` must describe `count` readable elements of `itemsize` bytes, and `dst` as many
/// writable elements of eight bytes. They must not overlap.
pub unsafe fn cast_strings_to_datetime(
    meta: &DatetimeMetaData,
    src: Source,
    encoding: StringEncoding,
    itemsize: usize,
    dst: Target,
    count: usize,
    env: &mut dyn Environment,
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        for_each_string(src, encoding, itemsize, count, |index, text| {
            let parsed = parse_iso_8601_datetime(text, Some(meta.base), Casting::SameKind, env)?;
            let value = convert_datetimestruct_to_datetime64(meta, &parsed.dts)?;
            dst.write(index, value);
            Ok(())
        })
    }
}

/// `find_string_array_datetime64_type`: combines `meta` with the units of all strings
/// in an array, for casts to a unitless `datetime64` dtype.
///
/// # Safety
///
/// `src` must describe `count` readable elements of `itemsize` bytes.
pub unsafe fn find_string_array_datetime64_type(
    meta: &DatetimeMetaData,
    src: Source,
    encoding: StringEncoding,
    itemsize: usize,
    count: usize,
    env: &mut dyn Environment,
) -> Result<DatetimeMetaData> {
    let mut meta = *meta;
    // SAFETY: guaranteed by the caller.
    unsafe {
        for_each_string(src, encoding, itemsize, count, |_, text| {
            let parsed = parse_iso_8601_datetime(text, None, Casting::Unsafe, env)?;
            meta = compute_datetime_metadata_greatest_common_divisor(
                &meta,
                &DatetimeMetaData::unit(parsed.bestunit),
                false,
                false,
            )?;
            Ok(())
        })?;
    }
    Ok(meta)
}

/// `STRING_to_TIMEDELTA` and `UNICODE_to_TIMEDELTA`: parses integers and NaT with
/// same-kind casting.
///
/// # Safety
///
/// See [`cast_strings_to_datetime`].
pub unsafe fn cast_strings_to_timedelta(
    meta: &DatetimeMetaData,
    src: Source,
    encoding: StringEncoding,
    itemsize: usize,
    dst: Target,
    count: usize,
    env: &mut dyn Environment,
) -> Result<()> {
    let mut convert = |index: usize, text: &[u8]| {
        let input = TimeObject::Text(text);
        let (_, value) = convert_pyobject_to_timedelta(Some(*meta), &input, Casting::SameKind, env)?;
        // SAFETY: `index` is less than `count`.
        unsafe { dst.write(index, value) };
        Ok(())
    };
    match encoding {
        StringEncoding::Bytes => {
            for index in 0..count {
                // SAFETY: guaranteed by the caller.
                let element = unsafe { core::slice::from_raw_parts(src.at(index), itemsize) };
                let text = without_trailing_nuls(element);
                check_utf8(index, text)?;
                convert(index, text)?;
            }
            Ok(())
        }
        StringEncoding::Ucs4 => {
            let text = Ucs4Source {
                src,
                chars: itemsize / 4,
            };
            with_buffer(text.chars, |buffer| {
                for index in 0..count {
                    // SAFETY: guaranteed by the caller.
                    unsafe {
                        text.check(index, "utf-8", "surrogates not allowed", |c| {
                            (0xd800..0xe000).contains(&c)
                        })?;
                        if text.check_ascii(index).is_ok() {
                            text.copy_ascii(index, buffer);
                        } else {
                            // Any text that is neither a number nor NaT will do.
                            buffer.fill(b'?');
                        }
                    }
                    convert(index, without_trailing_nuls(buffer))?;
                }
                Ok(())
            })
        }
    }
}

/// Fails like Python's strict UTF-8 decoder.
fn check_utf8(element: usize, text: &[u8]) -> Result<()> {
    let Err(error) = core::str::from_utf8(text) else {
        return Ok(());
    };
    let start = error.valid_up_to();
    let byte = text[start];
    let (len, reason) = match error.error_len() {
        None => (text.len() - start, "unexpected end of data"),
        // A lead byte is fine by itself, so the byte after it is to blame.
        Some(len) if (0xc2..=0xf4).contains(&byte) => (len, "invalid continuation byte"),
        Some(len) => (len, "invalid start byte"),
    };
    Err(DatetimeError::UnicodeDecode {
        element,
        start,
        end: start + len,
        byte,
        reason,
    })
}

/// `_strided_to_strided_datetime_to_string`, and its counterpart for Unicode: formats
/// datetimes in the precision of their unit, in UTC and without a suffix.
///
/// Fails if a string does not fit, except that NumPy drops the last digit of a year that
/// fills the element exactly.
///
/// # Safety
///
/// `src` must describe `count` readable elements of eight bytes, and `dst` as many
/// writable elements of `itemsize` bytes. They must not overlap.
pub unsafe fn cast_datetime_to_strings(
    meta: &DatetimeMetaData,
    src: Source,
    dst: Target,
    encoding: StringEncoding,
    itemsize: usize,
    count: usize,
) -> Result<()> {
    let format = |value: i64, out: &mut [u8]| {
        let dts = convert_datetime64_to_datetimestruct(meta, value)?;
        out.fill(0);
        make_iso_8601_datetime(
            &dts,
            out,
            Timezone::Naive,
            Some(meta.base),
            Casting::Unsafe,
            &mut NoEnvironment,
        )
    };
    match encoding {
        StringEncoding::Bytes => {
            for index in 0..count {
                // SAFETY: guaranteed by the caller.
                let (value, out) = unsafe {
                    (
                        src.read(index),
                        core::slice::from_raw_parts_mut(dst.at(index), itemsize),
                    )
                };
                format(value, out)?;
            }
            Ok(())
        }
        StringEncoding::Ucs4 => {
            let chars = itemsize / 4;
            if chars == 0 {
                // No string fits.
                return (0..count.min(1)).try_for_each(|index| {
                    // SAFETY: guaranteed by the caller.
                    format(unsafe { src.read(index) }, &mut []).map(drop)
                });
            }
            with_buffer(chars * count.min(BLOCK), |buffer| {
                for block in blocks(count) {
                    let strings = buffer.chunks_exact_mut(chars);
                    for (index, out) in block.clone().zip(strings) {
                        // SAFETY: guaranteed by the caller.
                        format(unsafe { src.read(index) }, out)?;
                    }
                    for (index, text) in block.zip(buffer.chunks_exact(chars)) {
                        // SAFETY: guaranteed by the caller.
                        unsafe { write_ucs4(dst, index, text) };
                    }
                }
                Ok(())
            })
        }
    }
}

/// Widens a string to UCS-4.
///
/// # Safety
///
/// Element `index` must have room for the string.
#[inline(always)]
unsafe fn write_ucs4(dst: Target, index: usize, text: &[u8]) {
    for (position, &byte) in text.iter().enumerate() {
        let value = u32::from(byte);
        let value = if dst.swapped {
            value.swap_bytes()
        } else {
            value
        };
        // SAFETY: guaranteed by the caller.
        unsafe {
            dst.at(index)
                .add(4 * position)
                .cast::<u32>()
                .write_unaligned(value);
        }
    }
}

/// `TIMEDELTA_to_STRING` and `TIMEDELTA_to_UNICODE`: writes `str()` of every element, cut
/// off at the item size.
///
/// # Safety
///
/// See [`cast_datetime_to_strings`].
pub unsafe fn cast_timedelta_to_strings(
    meta: &DatetimeMetaData,
    src: Source,
    dst: Target,
    encoding: StringEncoding,
    itemsize: usize,
    count: usize,
) {
    let mut buffer = [0; TIMEDELTA_MAX_STRLEN];
    for index in 0..count {
        // SAFETY: guaranteed by the caller.
        let value = unsafe { src.read(index) };
        let len = write_timedelta64_string(meta, value, &mut buffer);
        let char_size = match encoding {
            StringEncoding::Bytes => 1,
            StringEncoding::Ucs4 => 4,
        };
        let text = &buffer[..len.min(itemsize / char_size)];
        // SAFETY: the text is no longer than the element.
        unsafe {
            dst.at(index).write_bytes(0, itemsize);
            match encoding {
                StringEncoding::Bytes => {
                    core::ptr::copy_nonoverlapping(text.as_ptr(), dst.at(index), text.len());
                }
                StringEncoding::Ucs4 => write_ucs4(dst, index, text),
            }
        }
    }
}

/// The element conversion of the cast from `StringDType` to `datetime64`
/// (`_core/src/multiarray/stringdtype/casts.cpp`), which allows unsafe casts, unlike the
/// one for fixed-width strings.
pub fn string_to_datetime64(
    meta: &DatetimeMetaData,
    text: &[u8],
    env: &mut dyn Environment,
) -> Result<i64> {
    let parsed = parse_iso_8601_datetime(text, None, Casting::Unsafe, env)?;
    convert_datetimestruct_to_datetime64(meta, &parsed.dts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::env::FixedEnvironment;
    use DatetimeUnit::*;

    fn unit(base: DatetimeUnit) -> DatetimeMetaData {
        DatetimeMetaData::unit(base)
    }

    fn source<T>(data: &[T], swapped: bool) -> Source {
        Source {
            ptr: data.as_ptr().cast(),
            stride: size_of::<T>() as isize,
            swapped,
        }
    }

    fn target<T>(data: &mut [T], swapped: bool) -> Target {
        Target {
            ptr: data.as_mut_ptr().cast(),
            stride: size_of::<T>() as isize,
            swapped,
        }
    }

    #[test]
    fn linear_casts() {
        let cast = TimeCast::new(TimeKind::Datetime, &unit(Day), &unit(Hour)).unwrap();
        let mut out = [0; 4];
        cast.convert_slice(&[0, -1, NAT, 3], &mut out).unwrap();
        assert_eq!(out, [0, -24, NAT, 72]);
        let cast = TimeCast::new(TimeKind::Timedelta, &unit(Hour), &unit(Day)).unwrap();
        cast.convert_slice(&[23, 24, -1, -25], &mut out).unwrap();
        assert_eq!(out, [0, 1, -1, -2]);
        assert_eq!(cast.convert(-24), Ok(-1));
    }

    #[test]
    fn calendar_casts() {
        let cast = TimeCast::new(TimeKind::Datetime, &unit(Day), &unit(Month)).unwrap();
        let mut out = [0; 3];
        cast.convert_slice(&[-1, 31, NAT], &mut out).unwrap();
        assert_eq!(out, [-1, 1, NAT]);
        // Timedeltas use the average length of a month instead.
        let cast = TimeCast::new(TimeKind::Timedelta, &unit(Day), &unit(Month)).unwrap();
        cast.convert_slice(&[30, 31, 61], &mut out).unwrap();
        assert_eq!(out, [0, 1, 2]);
    }

    #[test]
    fn writes_up_to_the_first_error() {
        let cast = TimeCast::new(TimeKind::Timedelta, &unit(Second), &unit(Millisecond)).unwrap();
        for bad in [0, 5, 127, 128, 299] {
            let mut input: Vec<i64> = (0..300).collect();
            input[bad] = i64::MAX;
            let mut out = vec![-1; 300];
            let error = cast.convert_slice(&input, &mut out).unwrap_err();
            // Sic: the message is about datetimes.
            assert_eq!(
                error.to_string(),
                "Overflow when converting between datetime64 units"
            );
            for (index, &value) in out.iter().enumerate() {
                let expected = if index < bad { index as i64 * 1000 } else { -1 };
                assert_eq!(value, expected);
            }
        }
    }

    #[test]
    fn swapped_blocks_are_all_or_nothing() {
        let cast = TimeCast::new(TimeKind::Datetime, &unit(Second), &unit(Millisecond)).unwrap();
        let mut input: Vec<i64> = (0..200i64).map(i64::swap_bytes).collect();
        let mut out = vec![-1i64; 200];
        // SAFETY: both arrays have 200 elements.
        unsafe { cast.run(source(&input, true), target(&mut out, false), 200) }.unwrap();
        assert!(out.iter().zip(0..).all(|(&value, index)| value == index * 1000));
        input[150] = i64::MAX.swap_bytes();
        out.fill(-1);
        // SAFETY: as above.
        assert!(unsafe { cast.run(source(&input, true), target(&mut out, false), 200) }.is_err());
        assert_eq!(out[127], 127_000);
        assert!(out[128..].iter().all(|&value| value == -1));
    }

    #[test]
    fn equal_metadata_copies() {
        let cast = TimeCast::new(TimeKind::Datetime, &unit(Generic), &unit(Generic)).unwrap();
        let mut out = [0i64; 2];
        // SAFETY: both arrays have two elements.
        unsafe { cast.run(source(&[1i64, NAT], true), target(&mut out, false), 2) }.unwrap();
        assert_eq!(out, [1i64.swap_bytes(), NAT.swap_bytes()]);
        // SAFETY: as above.
        unsafe { cast.run(source(&[1i64, NAT], true), target(&mut out, true), 2) }.unwrap();
        assert_eq!(out, [1, NAT]);
    }

    #[test]
    fn strided_and_unaligned() {
        let cast = TimeCast::new(TimeKind::Datetime, &unit(Week), &unit(Day)).unwrap();
        let mut input = [0u8; 40];
        for (index, value) in [1i64, 2, 3].into_iter().enumerate() {
            input[1 + 12 * index..][..8].copy_from_slice(&value.to_ne_bytes());
        }
        let mut out = [0u8; 40];
        // SAFETY: three elements of twelve bytes fit after the first byte. The output runs
        // backwards.
        unsafe {
            let src = Source {
                ptr: input.as_ptr().add(1),
                stride: 12,
                swapped: false,
            };
            let dst = Target {
                ptr: out.as_mut_ptr().add(27),
                stride: -13,
                swapped: false,
            };
            cast.run(src, dst, 3).unwrap();
        }
        for (index, value) in [21i64, 14, 7].into_iter().enumerate() {
            assert_eq!(out[1 + 13 * index..][..8], value.to_ne_bytes());
        }
    }

    #[test]
    fn floats_to_times() {
        assert_eq!(time_from_f64(f64::NAN), (NAT, FpFlags::NONE));
        assert_eq!(time_from_f64(-3.7), (-3, FpFlags::NONE));
        assert_eq!(time_from_f64(f64::INFINITY), (NAT, FpFlags::INVALID));
        assert_eq!(time_from_f64(9.3e18), (NAT, FpFlags::INVALID));
        assert_eq!(time_from_f64(-9.223372036854775808e18), (NAT, FpFlags::NONE));
        assert_eq!(time_from_f32(-9.3e18), (NAT, FpFlags::INVALID));
        assert_eq!(time_from_f32(1e10), (10_000_000_000, FpFlags::NONE));
    }

    fn ucs4<const N: usize>(text: &str) -> [u32; N] {
        let mut out = [0; N];
        for (slot, c) in out.iter_mut().zip(text.chars()) {
            *slot = u32::from(c);
        }
        out
    }

    #[test]
    fn strings_to_datetimes() {
        let mut env = FixedEnvironment::default();
        let mut out = [0i64; 3];
        let input = [*b"2000-01-01", *b"NaT\0\0\0\0\0\0\0", *b"1970-02\0x\0"];
        // SAFETY: the array has three elements of ten bytes.
        unsafe {
            cast_strings_to_datetime(
                &unit(Day),
                source(&input, false),
                StringEncoding::Bytes,
                10,
                target(&mut out, false),
                3,
                &mut env,
            )
        }
        .unwrap();
        assert_eq!(out, [10_957, NAT, 31]);

        let input: [[u32; 10]; 2] = [ucs4("2000-01-01"), ucs4("1970")];
        // SAFETY: the array has two elements of forty bytes.
        let run = |input: &[[u32; 10]], swapped, out: &mut [i64], env: &mut FixedEnvironment| unsafe {
            cast_strings_to_datetime(
                &unit(Day),
                source(input, swapped),
                StringEncoding::Ucs4,
                40,
                target(out, false),
                2,
                env,
            )
        };
        run(&input, false, &mut out, &mut env).unwrap();
        assert_eq!(out[..2], [10_957, 0]);
        let swapped = input.map(|element| element.map(u32::swap_bytes));
        run(&swapped, true, &mut out, &mut env).unwrap();
        assert_eq!(out[..2], [10_957, 0]);

        // The encoding error of the second element comes before the syntax error of the
        // first one.
        let input: [[u32; 10]; 2] = [ucs4("x"), ucs4("aéü")];
        assert_eq!(
            run(&input, false, &mut out, &mut env),
            Err(DatetimeError::UnicodeEncode {
                encoding: "ascii",
                element: 1,
                start: 1,
                end: 3,
                code_point: 0xe9,
                reason: "ordinal not in range(128)"
            })
        );
    }

    #[test]
    fn units_of_string_arrays() {
        let mut env = FixedEnvironment::default();
        let mut find = |input: &[[u8; 13]]| {
            // SAFETY: every element has thirteen bytes.
            unsafe {
                find_string_array_datetime64_type(
                    &DatetimeMetaData::GENERIC,
                    source(input, false),
                    StringEncoding::Bytes,
                    13,
                    input.len(),
                    &mut env,
                )
            }
        };
        assert_eq!(
            find(&[*b"2000\0\0\0\0\0\0\0\0\0", *b"2000-01-01T00"]),
            Ok(unit(Hour))
        );
        assert_eq!(find(&[*b"NaT\0\0\0\0\0\0\0\0\0\0"]), Ok(unit(Generic)));
        assert_eq!(find(&[]), Ok(unit(Generic)));
        assert!(find(&[*b"not a date \0\0"]).is_err());
    }

    #[test]
    fn strings_to_timedeltas() {
        let mut env = FixedEnvironment::default();
        let mut out = [0i64; 3];
        let mut run = |input: &[[u8; 4]], out: &mut [i64]| {
            // SAFETY: every element has four bytes.
            unsafe {
                cast_strings_to_timedelta(
                    &unit(Day),
                    source(input, false),
                    StringEncoding::Bytes,
                    4,
                    target(out, false),
                    input.len(),
                    &mut env,
                )
            }
        };
        run(&[*b"12\0\0", *b"-123", *b"\0\0\0\0"], &mut out).unwrap();
        assert_eq!(out, [12, -123, NAT]);
        assert!(matches!(
            run(&[*b"1\x002\0"], &mut out),
            Err(DatetimeError::UnconvertibleObject(TimeKind::Timedelta))
        ));
        for (text, message) in [
            (
                *b"a\xff\0\0",
                "'utf-8' codec can't decode byte 0xff in position 1: invalid start byte",
            ),
            (
                *b"\xe2(12",
                "'utf-8' codec can't decode byte 0xe2 in position 0: invalid continuation byte",
            ),
            (
                *b"\xe2\x82(1",
                "'utf-8' codec can't decode bytes in position 0-1: invalid continuation byte",
            ),
            (
                *b"a\xe2\x82\0",
                "'utf-8' codec can't decode bytes in position 1-2: unexpected end of data",
            ),
        ] {
            assert_eq!(run(&[text], &mut out).unwrap_err().to_string(), message);
        }

        let mut run = |input: &[[u32; 3]], out: &mut [i64]| {
            // SAFETY: every element has twelve bytes.
            unsafe {
                cast_strings_to_timedelta(
                    &unit(Day),
                    source(input, false),
                    StringEncoding::Ucs4,
                    12,
                    target(out, false),
                    input.len(),
                    &mut env,
                )
            }
        };
        run(&[ucs4("12"), ucs4("-12"), ucs4("nat")], &mut out).unwrap();
        assert_eq!(out, [12, -12, NAT]);
        assert_eq!(
            run(&[ucs4("1é")], &mut out),
            Err(DatetimeError::UnconvertibleObject(TimeKind::Timedelta))
        );
        assert_eq!(
            run(&[[0x31, 0xd800, 0]], &mut out)
                .unwrap_err()
                .to_string(),
            "'utf-8' codec can't encode character '\\ud800' in position 1: surrogates not allowed"
        );
    }

    #[test]
    fn datetimes_to_strings() {
        let input = [0i64, NAT, 10_957];
        let mut out = [[b'#'; 11]; 3];
        // SAFETY: every output element has eleven bytes.
        unsafe {
            cast_datetime_to_strings(
                &unit(Day),
                source(&input, false),
                target(&mut out, false),
                StringEncoding::Bytes,
                11,
                3,
            )
        }
        .unwrap();
        assert_eq!(out[0], *b"1970-01-01\0");
        assert_eq!(out[1], *b"NaT\0\0\0\0\0\0\0\0");
        assert_eq!(out[2], *b"2000-01-01\0");

        let mut out = [[7u32; 10]; 3];
        // SAFETY: every output element has forty bytes.
        unsafe {
            cast_datetime_to_strings(
                &unit(Day),
                source(&input, false),
                target(&mut out, true),
                StringEncoding::Ucs4,
                40,
                3,
            )
        }
        .unwrap();
        assert_eq!(out[2].map(u32::swap_bytes), ucs4::<10>("2000-01-01"));

        let mut out = [[7u32; 9]; 3];
        for chars in [0, 9] {
            // SAFETY: every output element has 36 bytes.
            let error = unsafe {
                cast_datetime_to_strings(
                    &unit(Day),
                    source(&input, false),
                    target(&mut out, false),
                    StringEncoding::Ucs4,
                    4 * chars,
                    3,
                )
            };
            assert_eq!(error, Err(DatetimeError::StringTooShort { length: chars }));
        }
        assert_eq!(out, [[7; 9]; 3]);
    }

    #[test]
    fn timedeltas_to_strings() {
        let input = [3i64, NAT];
        let meta = DatetimeMetaData::new(Day, 2);
        let mut out = [[b'#'; 5]; 2];
        // SAFETY: every output element has five bytes.
        unsafe {
            cast_timedelta_to_strings(
                &meta,
                source(&input, false),
                target(&mut out, false),
                StringEncoding::Bytes,
                5,
                2,
            );
        }
        assert_eq!(out, [*b"6 day", *b"NaT\0\0"]);
        let mut out = [[7u32; 7]; 2];
        // SAFETY: every output element has 28 bytes.
        unsafe {
            cast_timedelta_to_strings(
                &meta,
                source(&input, false),
                target(&mut out, false),
                StringEncoding::Ucs4,
                28,
                2,
            );
        }
        assert_eq!(out, [ucs4::<7>("6 days"), ucs4::<7>("NaT")]);
    }

    #[test]
    fn string_sizes() {
        use StringEncoding::{Bytes, Ucs4};
        let size = |kind, encoding, given| {
            time_to_string_itemsize(kind, &unit(Second), encoding, given)
        };
        assert_eq!(size(TimeKind::Datetime, Bytes, None), 38);
        assert_eq!(size(TimeKind::Datetime, Ucs4, None), 152);
        assert_eq!(size(TimeKind::Datetime, Bytes, Some(5)), 5);
        assert_eq!(size(TimeKind::Timedelta, Bytes, None), 21);
        assert_eq!(size(TimeKind::Timedelta, Bytes, Some(5)), 5);
        assert_eq!(size(TimeKind::Timedelta, Ucs4, Some(100)), 84);
    }

    #[test]
    fn stringdtype_casts_are_unsafe() {
        let mut env = FixedEnvironment::default();
        assert_eq!(
            string_to_datetime64(&unit(Month), b"1970-03-04T05", &mut env),
            Ok(2)
        );
        assert_eq!(string_to_datetime64(&unit(Generic), b"", &mut env), Ok(NAT));
        assert_eq!(
            string_to_datetime64(&unit(Generic), b"1970", &mut env),
            Err(DatetimeError::GenericCreation)
        );
    }
}
