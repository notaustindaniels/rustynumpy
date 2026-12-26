//! Casts that involve `datetime64` or `timedelta64`.
//!
//! Ported from the datetime section of `multiarray/dtype_transfer.c`, the `get_loop`
//! functions of `multiarray/datetime.c`, and the casts between times and numbers of
//! `multiarray/arraytypes.c.src`. Calendars and text formats are in [`crate::datetime`].

use super::copy::{ReadAhead, are_disjoint, copy_bytes, copy_swapped, swap_unit};
use super::numcast::CastTo;
use super::text::invalid_character;
use super::{BLOCK, LoopFlags, Request, ThroughNative, Transfer, numeric};
use crate::datetime::NAT;
use crate::datetime::cast::{
    Source, StringEncoding, Target, TimeCast, cast_datetime_to_strings, cast_strings_to_datetime,
    cast_strings_to_timedelta, cast_timedelta_to_strings,
};
use crate::datetime::error::{DatetimeError, TimeKind};
use crate::datetime::meta::DatetimeMetaData;
use crate::dtype::{DType, TypeNum};
use crate::environment::HostEnvironment;
use crate::error::{Error, Result, UnicodeDecodeError, UnicodeEncodeError};
use crate::math::{c64, c128, f16};
use std::marker::PhantomData;

/// Called by [`super::find`] when either side is a datetime or timedelta and
/// neither is `object`. `None` if the other side is not a number or fixed-width
/// string either.
///
/// NumPy has no `casting="same_value"` for these casts, so that never gets here.
pub(super) fn find(request: &Request<'_>) -> Result<Option<Box<dyn Transfer>>> {
    let Request {
        src, dst, aligned, ..
    } = *request;
    let (from, to) = (src.num(), dst.num());
    // The older casting functions of NumPy need such data, and buffers for all other.
    let is_plain = aligned && !src.is_swapped() && !dst.is_swapped();
    let read_ahead = |block, inner| -> Box<dyn Transfer> {
        Box::new(ReadAhead {
            inner,
            src_size: src.itemsize(),
            dst_size: dst.itemsize(),
            block,
        })
    };
    let legacy = |inner| match is_plain {
        true => inner,
        false => read_ahead(BLOCK, inner),
    };
    let number = |inner| match is_plain {
        true => inner,
        false => read_ahead(
            BLOCK,
            Box::new(ThroughNative {
                inner,
                src_size: src.itemsize(),
                dst_size: dst.itemsize(),
                src_swap: swap_unit(src),
                dst_swap: swap_unit(dst),
            }),
        ),
    };
    Ok(Some(match (Time::of(src), Time::of(dst)) {
        (Some(a), Some(b)) if a.kind == b.kind && a.meta != b.meta => {
            let cast = BetweenUnits {
                cast: TimeCast::new(a.kind, &a.meta, &b.meta)?,
                src_swapped: a.swapped,
                dst_swapped: b.swapped,
            };
            if a.swapped && !aligned {
                Box::new(InBlocks(cast))
            } else {
                Box::new(cast)
            }
        }
        (Some(a), Some(b)) if a.kind == b.kind => match a.swapped == b.swapped {
            true => copy_bytes(8),
            false => copy_swapped(8, 8),
        },
        // Datetimes and timedeltas turn into each other without regard to the units.
        (Some(_), Some(_)) => number(numeric(TypeNum::LongLong, TypeNum::LongLong, aligned)),
        (Some(time), None) if to.is_string() => {
            let text = Text::of(dst);
            let cast = Box::new(ToText { time, text });
            match time.kind {
                TimeKind::Datetime if time.swapped => read_ahead(BLOCK, cast),
                TimeKind::Datetime => cast,
                TimeKind::Timedelta => legacy(cast),
            }
        }
        (None, Some(time)) if from.is_string() => {
            let text = Text::of(src);
            // This is the only loop for data of any alignment.
            let bytes_to_datetime =
                time.kind == TimeKind::Datetime && text.encoding == StringEncoding::Bytes;
            let is_direct = match time.kind {
                TimeKind::Datetime => bytes_to_datetime && !time.swapped,
                TimeKind::Timedelta => is_plain,
            };
            let cast = FromText { time, text };
            // The text must not change while it is parsed.
            read_ahead(
                if is_direct { 1 } else { BLOCK },
                if aligned || bytes_to_datetime {
                    Box::new(cast)
                } else {
                    Box::new(InBlocks(cast))
                },
            )
        }
        (Some(_), None) if to.is_numeric() => number(numeric(TypeNum::LongLong, to, aligned)),
        (None, Some(_)) if from.is_numeric() => number(match from {
            TypeNum::Half => Box::new(FromFloat::<f16>(PhantomData)),
            TypeNum::Float => Box::new(FromFloat::<f32>(PhantomData)),
            TypeNum::Double | TypeNum::LongDouble => Box::new(FromFloat::<f64>(PhantomData)),
            TypeNum::CFloat => Box::new(FromFloat::<c64>(PhantomData)),
            TypeNum::CDouble | TypeNum::CLongDouble => Box::new(FromFloat::<c128>(PhantomData)),
            other => numeric(other, TypeNum::LongLong, aligned),
        }),
        _ => return Ok(None),
    }))
}

/// Converts a block of elements to ticks before it writes the first of them. NumPy does so if
/// the arrays are not aligned, and then nothing of a block is written if there is an error in
/// it. The kernel does the same, but only if a run itself is not aligned.
struct InBlocks<T>(T);

impl<T: Transfer> Transfer for InBlocks<T> {
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        let mut ticks = [0i64; BLOCK];
        for start in (0..n).step_by(BLOCK) {
            let count = BLOCK.min(n - start);
            // SAFETY: the caller vouches for both runs, and there is room for a block.
            unsafe {
                let src = src.offset(start as isize * src_stride);
                self.0
                    .run(src, src_stride, ticks.as_mut_ptr().cast(), 8, count)?;
                let dst = dst.offset(start as isize * dst_stride);
                for (i, &value) in ticks[..count].iter().enumerate() {
                    let dst = dst.offset(i as isize * dst_stride);
                    dst.cast::<i64>().write_unaligned(value);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.0.flags()
    }
}

/// What there is to know about a dtype of times.
#[derive(Clone, Copy)]
struct Time {
    kind: TimeKind,
    meta: DatetimeMetaData,
    swapped: bool,
}

impl Time {
    fn of(dtype: &DType) -> Option<Time> {
        let kind = match dtype.num() {
            TypeNum::Datetime => TimeKind::Datetime,
            TypeNum::Timedelta => TimeKind::Timedelta,
            _ => return None,
        };
        Some(Time {
            kind,
            meta: dtype.datetime_meta()?.into(),
            swapped: dtype.is_swapped(),
        })
    }
}

/// What there is to know about an `S` or `U` dtype.
#[derive(Clone, Copy)]
struct Text {
    encoding: StringEncoding,
    itemsize: usize,
    swapped: bool,
}

impl Text {
    fn of(dtype: &DType) -> Text {
        Text {
            encoding: match dtype.num() {
                TypeNum::String => StringEncoding::Bytes,
                _ => StringEncoding::Ucs4,
            },
            itemsize: dtype.itemsize(),
            swapped: dtype.is_swapped(),
        }
    }

    /// The number of strings before the first one that Python cannot have.
    ///
    /// # Safety
    /// `src` must be `n` readable strings of this dtype.
    unsafe fn count_valid(&self, src: Source, n: usize) -> usize {
        if self.encoding == StringEncoding::Bytes {
            return n;
        }
        let is_valid = |i: &usize| {
            let item = src.ptr.wrapping_offset(*i as isize * src.stride);
            is_python_string((0..self.itemsize / 4).map(|i| {
                // SAFETY: this is a part of one of the strings.
                let c = unsafe { item.cast::<u32>().add(i).read_unaligned() };
                if self.swapped { c.swap_bytes() } else { c }
            }))
        };
        (0..n).take_while(is_valid).count()
    }
}

/// `time_to_time_get_loop`
struct BetweenUnits {
    cast: TimeCast,
    src_swapped: bool,
    dst_swapped: bool,
}

impl Transfer for BetweenUnits {
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        // The kernel converts a block of elements at a time, NumPy only if it swaps bytes. This
        // matters if elements are overwritten before their turn.
        let in_place =
            std::ptr::eq(src, dst) && src_stride == dst_stride && src_stride.unsigned_abs() >= 8;
        let in_blocks = self.src_swapped
            || self.dst_swapped
            || in_place
            || n == 0
            || are_disjoint((src, src_stride, 8), (dst, dst_stride, 8), n);
        let step = if in_blocks { n.max(1) } else { 1 };
        for start in (0..n).step_by(step) {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let src = Source {
                    ptr: src.offset(start as isize * src_stride),
                    stride: src_stride,
                    swapped: self.src_swapped,
                };
                let dst = Target {
                    ptr: dst.offset(start as isize * dst_stride),
                    stride: dst_stride,
                    swapped: self.dst_swapped,
                };
                self.cast.run(src, dst, step.min(n))?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

/// `DOUBLE_to_DATETIME` and its like. The imaginary part of complex numbers is dropped
/// without a warning.
struct FromFloat<S>(PhantomData<fn(S)>);

impl<S: ToTicks> Transfer for FromFloat<S> {
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: the caller guarantees aligned, valid runs.
            unsafe {
                let value = src.offset(i * src_stride).cast::<S>().read();
                dst.offset(i * dst_stride)
                    .cast::<i64>()
                    .write(value.to_ticks());
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NONE
    }
}

/// Conversion of floating point numbers to times: NaN becomes NaT without an error,
/// everything else is rounded toward zero. What does not fit becomes NaT, too, and
/// raises the "invalid" flag.
trait ToTicks: Copy + 'static {
    fn to_ticks(self) -> i64;
}

impl ToTicks for f64 {
    #[inline(always)]
    fn to_ticks(self) -> i64 {
        let is_nan = self.is_nan();
        // Converting the NaN would raise the flag, even if the result is not used.
        let ticks: i64 = if is_nan { 0.0 } else { self }.cast_to();
        if is_nan { NAT } else { ticks }
    }
}

impl ToTicks for f32 {
    #[inline(always)]
    fn to_ticks(self) -> i64 {
        f64::from(self).to_ticks()
    }
}

impl ToTicks for f16 {
    #[inline(always)]
    fn to_ticks(self) -> i64 {
        // Unlike a comparison of floats, this does not raise a flag for signalling NaNs.
        if self.is_nan() {
            NAT
        } else {
            self.to_f64().to_ticks()
        }
    }
}

impl ToTicks for c64 {
    #[inline(always)]
    fn to_ticks(self) -> i64 {
        self.re.to_ticks()
    }
}

impl ToTicks for c128 {
    #[inline(always)]
    fn to_ticks(self) -> i64 {
        self.re.to_ticks()
    }
}

/// `datetime_to_string_get_loop` and `TIMEDELTA_to_STRING`
struct ToText {
    time: Time,
    text: Text,
}

impl Transfer for ToText {
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        let ToText { time, text } = self;
        let src = Source {
            ptr: src,
            stride: src_stride,
            swapped: time.swapped,
        };
        let dst = Target {
            ptr: dst,
            stride: dst_stride,
            swapped: text.swapped,
        };
        let Text {
            encoding, itemsize, ..
        } = *text;
        // SAFETY: the caller vouches for both runs. Every element is read before it is written.
        unsafe {
            match time.kind {
                TimeKind::Datetime => {
                    cast_datetime_to_strings(&time.meta, src, dst, encoding, itemsize, n)?;
                }
                TimeKind::Timedelta => {
                    cast_timedelta_to_strings(&time.meta, src, dst, encoding, itemsize, n);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // NumPy looks for floating point errors although there are none.
        LoopFlags::UNALIGNED_OK
    }
}

/// `string_to_datetime_cast_get_loop` and `STRING_to_TIMEDELTA`. The runs must not overlap.
struct FromText {
    text: Text,
    time: Time,
}

/// Whether Python can make a string of these characters. It only looks for one that does not
/// exist if there are no others.
fn is_python_string(mut text: impl Iterator<Item = u32>) -> bool {
    text.next().is_none_or(|c| c <= 0x10_ffff) || text.any(|c| c != 0)
}

/// The exception for text that could not be converted. If it cannot be encoded or decoded, the
/// exception has the string and the position in it.
///
/// # Safety
/// `src` must be the strings of `itemsize` bytes that were being parsed when the error occurred.
#[cold]
pub(crate) unsafe fn describe_error(error: DatetimeError, src: Source, itemsize: usize) -> Error {
    match error {
        DatetimeError::UnicodeEncode {
            encoding,
            element,
            start,
            end,
            reason,
            ..
        } => {
            // SAFETY: the element is within the run that the caller vouches for.
            let mut object: Vec<u32> = unsafe {
                let item = src.ptr.offset(element as isize * src.stride);
                (0..itemsize / 4)
                    .map(|i| item.cast::<u32>().add(i).read_unaligned())
                    .map(|c| if src.swapped { c.swap_bytes() } else { c })
                    .collect()
            };
            object.truncate(object.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1));
            if !is_python_string(object.iter().copied()) {
                return invalid_character();
            }
            Error::unicode_encode(UnicodeEncodeError {
                encoding,
                object: object.into(),
                range: start..end,
                reason,
            })
        }
        DatetimeError::UnicodeDecode {
            element,
            start,
            end,
            reason,
            ..
        } => {
            // SAFETY: as above.
            let object = unsafe {
                let item = src.ptr.offset(element as isize * src.stride);
                std::slice::from_raw_parts(item, itemsize)
            };
            let used = object.iter().rposition(|&c| c != 0).map_or(0, |i| i + 1);
            Error::unicode_decode(UnicodeDecodeError {
                encoding: "utf-8",
                object: object[..used].into(),
                range: start..end,
                reason,
            })
        }
        error => error.into(),
    }
}

impl Transfer for FromText {
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        let FromText { text, time } = self;
        let src = Source {
            ptr: src,
            stride: src_stride,
            swapped: text.swapped,
        };
        let dst = Target {
            ptr: dst,
            stride: dst_stride,
            swapped: time.swapped,
        };
        let Text {
            encoding, itemsize, ..
        } = *text;
        let mut env = HostEnvironment::default();
        // SAFETY: the caller vouches for both runs, and `ReadAhead` keeps them apart.
        let (count, result) = unsafe {
            let (meta, env) = (&time.meta, &mut env);
            match time.kind {
                TimeKind::Datetime => (
                    n,
                    cast_strings_to_datetime(meta, src, encoding, itemsize, dst, n, env),
                ),
                TimeKind::Timedelta => {
                    let count = text.count_valid(src, n);
                    (
                        count,
                        cast_strings_to_timedelta(meta, src, encoding, itemsize, dst, count, env),
                    )
                }
            }
        };
        env.finish(result.map_err(|error| {
            // SAFETY: the error is about one of the strings.
            unsafe { describe_error(error, src, itemsize) }
        }))?;
        if count < n {
            return Err(invalid_character());
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // Warnings go to the host.
        LoopFlags::NEEDS_HOST | LoopFlags::UNALIGNED_OK
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flags::Casting;
    use crate::math::fpstatus::{self, FpFlags};
    use crate::raw::RawArray;
    use crate::transfer::assign_array;

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    /// `np.copyto(out, values.view(from), casting="unsafe")`, where `out` has the dtype
    /// `to`. Gives the message of the exception.
    fn copyto<S, D>(from: &str, values: &[S], to: &str, out: &mut [D]) -> String {
        let (from, to) = (dt(from), dt(to));
        assert_eq!(
            (from.itemsize(), to.itemsize()),
            (size_of::<S>(), size_of::<D>())
        );
        assert_eq!(values.len(), out.len());
        let shape = [values.len() as isize];
        let src = RawArray::contiguous(values.as_ptr() as *mut u8, &shape, from, false);
        let dst = RawArray::contiguous(out.as_mut_ptr().cast(), &shape, to, true);
        // SAFETY: both arrays are alive.
        match unsafe { assign_array(&dst, &src, None, Casting::Unsafe) } {
            Ok(()) => String::new(),
            Err(error) => error.message().to_owned(),
        }
    }

    /// Like [`copyto`] into ticks, with an `out` that was full of -7.
    fn ticks<S>(from: &str, values: &[S], to: &str) -> (Vec<i64>, String) {
        let mut out = vec![-7; values.len()];
        let error = copyto(from, values, to, &mut out);
        (out, error)
    }

    #[test]
    fn units() {
        let factor = "Integer overflow while computing the conversion factor between NumPy \
                      datetime units";
        let cases: &[(&str, &str, &[i64], &[i64], &str)] = &[
            ("M8[s]", "M8[ms]", &[1, NAT, -5], &[1000, NAT, -5000], ""),
            ("M8[ms]", "M8[s]", &[1999, -1, NAT], &[1, -1, NAT], ""),
            ("m8[ms]", "m8[s]", &[1999, -1, -1000], &[1, -1, -1], ""),
            ("M8[7D]", "M8[3h]", &[1, -1], &[56, -56], ""),
            ("M8[M]", "M8[D]", &[1, -1, 361], &[31, -31, 10988], ""),
            ("M8[D]", "M8[Y]", &[-1, 365, NAT], &[-1, 1, NAT], ""),
            ("m8[Y]", "m8[D]", &[1, 400], &[365, 146_097], ""),
            // These dtypes are equal for NumPy.
            (
                "M8[2001ms]",
                "M8[2s]",
                &[10000, -10000],
                &[10005, -10005],
                "",
            ),
            (
                "m8[s]",
                "m8[ns]",
                &[1, 1 << 62, 3],
                &[1_000_000_000, -7, -7],
                "Overflow when converting between datetime64 units",
            ),
            (
                "M8[s]",
                "M8[as]",
                &[1],
                &[-7],
                &format!("{factor} s and as"),
            ),
            (
                "M8[as]",
                "M8[Y]",
                &[1],
                &[-7],
                &format!("{factor} Y and as"),
            ),
            (
                "M8[s]",
                "M8",
                &[1],
                &[-7],
                "Cannot convert from specific units to generic units in NumPy datetimes or timedeltas",
            ),
            ("M8", "M8[s]", &[1, NAT], &[1, NAT], ""),
            ("M8[D]", "m8[s]", &[5, NAT], &[5, NAT], ""),
            ("m8[s]", "M8[D]", &[5, NAT], &[5, NAT], ""),
        ];
        for &(from, to, values, expected, error) in cases {
            assert_eq!(
                ticks(from, values, to),
                (expected.to_vec(), error.to_owned()),
                "{from} to {to}"
            );
        }
    }

    #[test]
    fn byte_orders() {
        let values = [1i64, NAT, -5];
        let swapped = values.map(i64::swap_bytes);
        let same = |(out, error): (Vec<i64>, String), expected: [i64; 3]| {
            assert_eq!((&out[..], &error[..]), (&expected[..], ""));
        };
        same(ticks(">M8[s]", &swapped, "<M8[s]"), values);
        same(ticks("<M8[s]", &values, ">m8[ms]"), swapped);
        same(
            ticks("<M8[s]", &values, ">M8[ms]"),
            [1000, NAT, -5000].map(i64::swap_bytes),
        );
        same(ticks(">m8[ms]", &swapped, "<i8"), values);
        same(
            ticks(
                ">f8",
                &[1.9f64, f64::NAN, -5.5].map(|x| x.to_bits().swap_bytes()),
                "m8[s]",
            ),
            values,
        );
        // Elements that are neither aligned nor adjacent.
        let mut memory = [0u8; 40];
        for (i, value) in values.iter().enumerate() {
            memory[1 + 11 * i..][..8].copy_from_slice(&value.to_ne_bytes());
        }
        let mut out = [0i64; 3];
        let src = RawArray::new(memory[1..].as_mut_ptr(), &[3], &[11], dt("m8[s]"), false);
        let dst = RawArray::contiguous(out.as_mut_ptr().cast(), &[3], dt("m8[ms]"), true);
        // SAFETY: both arrays are alive.
        unsafe { assign_array(&dst, &src, None, Casting::Unsafe).unwrap() };
        assert_eq!(out, [1000, NAT, -5000]);
    }

    #[test]
    fn numbers() {
        let to_time = |result: (Vec<i64>, String), expected: &[i64]| {
            assert_eq!(result, (expected.to_vec(), String::new()));
        };
        to_time(
            ticks("f8", &[1.9, -1.9, f64::NAN, 1e19, -1e19], "M8[s]"),
            &[1, -1, NAT, NAT, NAT],
        );
        to_time(
            ticks("f4", &[1.9f32, -1.9, f32::NAN], "m8[s]"),
            &[1, -1, NAT],
        );
        to_time(
            ticks("f2", &[1.9f32, -1.9, f32::NAN].map(f16::from_f32), "m8[s]"),
            &[1, -1, NAT],
        );
        let complex = [[1.9f32, 5.0], [f32::NAN, 0.0], [2.0, f32::NAN]];
        to_time(ticks("c8", &complex, "m8[s]"), &[1, NAT, 2]);
        to_time(ticks("c16", &[[-1.9, 5.0]], "M8[s]"), &[-1]);
        to_time(ticks("?", &[1u8, 0, 2], "m8[s]"), &[1, 0, 1]);
        to_time(ticks("u8", &[1u64 << 63, 5], "m8[s]"), &[NAT, 5]);
        to_time(ticks("i1", &[-1i8, 5], "M8[s]"), &[-1, 5]);

        let values = [3, NAT, 0, -1, 300];
        fn from_time<D: Copy + Default + PartialEq + std::fmt::Debug>(
            values: &[i64],
            to: &str,
            expected: &[D],
        ) {
            let mut out = vec![D::default(); values.len()];
            assert_eq!(copyto("m8[s]", values, to, &mut out), "");
            assert_eq!(out, expected, "{to}");
        }
        from_time(
            &values,
            "f8",
            &[3.0, -9.223372036854775808e18, 0.0, -1.0, 300.0],
        );
        from_time(
            &values,
            "f2",
            &[3.0, f32::NEG_INFINITY, 0.0, -1.0, 300.0].map(|x| f16::from_f32(x).to_bits()),
        );
        from_time(
            &values,
            "c8",
            &[
                [3.0f32, 0.0],
                [-9.223_372e18, 0.0],
                [0.0, 0.0],
                [-1.0, 0.0],
                [300.0, 0.0],
            ],
        );
        from_time(&values, "?", &[1u8, 1, 0, 1, 1]);
        from_time(&values, "u1", &[3u8, 0, 0, 255, 44]);
        from_time(&values, "i8", &values);
    }

    #[test]
    fn floating_point_errors() {
        // Signalling NaNs are an error, but not for half precision.
        let snan = f64::from_bits(0x7ff0_0000_0000_0001);
        let raised = |from: &str, value: &[u8]| {
            let transfer = crate::transfer::find(&Request::new(&dt(from), &dt("m8[s]"))).unwrap();
            assert!(!transfer.flags().contains(LoopFlags::NO_FP_ERRORS));
            let mut out = 0i64;
            fpstatus::clear();
            // SAFETY: single elements, and the request was not for aligned data.
            unsafe {
                transfer
                    .run(value.as_ptr(), 0, (&raw mut out).cast(), 0, 1)
                    .unwrap()
            };
            fpstatus::take()
        };
        for value in [0.0, 1.5, -9.2e18, f64::NAN] {
            assert_eq!(raised("f8", &value.to_ne_bytes()), FpFlags::NONE, "{value}");
        }
        for value in [9.3e18, f64::NEG_INFINITY, snan] {
            assert_eq!(
                raised("f8", &value.to_ne_bytes()),
                FpFlags::INVALID,
                "{value}"
            );
        }
        assert_eq!(
            raised("f4", &0x7f80_0001u32.to_ne_bytes()),
            FpFlags::INVALID
        );
        assert_eq!(raised("f2", &0x7c01u16.to_ne_bytes()), FpFlags::NONE);
        assert_eq!(
            raised("f2", &f16::from_f32(f32::INFINITY).to_bits().to_ne_bytes()),
            FpFlags::INVALID
        );
    }

    /// The elements of an `S` array, padded with NUL.
    fn bytes<const SIZE: usize, const N: usize>(texts: [&str; N]) -> [[u8; SIZE]; N] {
        texts.map(|text| {
            let mut item = [0; SIZE];
            item[..text.len()].copy_from_slice(text.as_bytes());
            item
        })
    }

    /// The elements of a `U` array.
    fn unicode<const SIZE: usize, const N: usize>(texts: [&str; N]) -> [[u32; SIZE]; N] {
        texts.map(|text| {
            let mut item = [0; SIZE];
            item.iter_mut()
                .zip(text.chars())
                .for_each(|(slot, c)| *slot = c.into());
            item
        })
    }

    #[test]
    fn to_text() {
        let mut short = [[b'~'; 9]; 3];
        let error = copyto("M8[D]", &[0, NAT, -1], "S9", &mut short);
        assert_eq!(
            error,
            "The string provided for NumPy ISO datetime formatting was too short, with length 9"
        );
        assert_eq!(short, [*b"1970-01-0", *b"~~~~~~~~~", *b"~~~~~~~~~"]);

        let mut dates = [[b'~'; 12]; 3];
        assert_eq!(copyto("M8[D]", &[0, NAT, -1], "S12", &mut dates), "");
        assert_eq!(dates, bytes(["1970-01-01", "NaT", "1969-12-31"]));
        let mut dates = [[7u32; 10]; 2];
        assert_eq!(copyto("M8[D]", &[NAT, 1], "U10", &mut dates), "");
        assert_eq!(dates, unicode(["NaT", "1970-01-02"]));

        // At most 21 characters are written, whatever the size.
        let mut spans = [[b'~'; 30]; 4];
        assert_eq!(
            copyto("m8[7D]", &[5, NAT, 1 << 62, -1], "S30", &mut spans),
            ""
        );
        assert_eq!(
            spans,
            bytes(["35 days", "NaT", "-4611686018427387904 ", "-7 days"])
        );
        let mut spans = [[7u32; 4]; 2];
        assert_eq!(copyto("m8[D]", &[5i64, -12345], "U4", &mut spans), "");
        assert_eq!(spans, unicode(["5 da", "-123"]));
    }

    #[test]
    fn from_text() {
        let ok = String::new;
        let dates = bytes::<20, 4>(["2020-01-01", "NaT", "", "1969"]);
        assert_eq!(
            ticks("S20", &dates, "M8[D]"),
            (vec![18262, NAT, NAT, -365], ok())
        );
        let dates = unicode::<16, 1>(["2020-01-01T10:30"]);
        assert_eq!(ticks("U16", &dates, "M8[h]"), (vec![438_298], ok()));
        assert_eq!(ticks("U16", &dates, "M8[D]"), (vec![18262], ok()));
        assert_eq!(
            ticks("S6", &bytes::<6, 3>(["5", "nat", "-7"]), "m8[s]"),
            (vec![5, NAT, -7], ok())
        );
        assert_eq!(
            ticks("U3", &unicode::<3, 2>(["5", ""]), "m8[s]"),
            (vec![5, NAT], ok())
        );

        let error = "Error parsing datetime string \"x\" at position 0";
        let dates = bytes::<4, 3>(["2020", "x", "2021"]);
        assert_eq!(
            ticks("S4", &dates, "<M8[Y]"),
            (vec![50, -7, -7], error.into())
        );
        assert_eq!(ticks("S4", &dates, ">M8[Y]"), (vec![-7; 3], error.into()));
        // Strings of 5 characters are not copied as integers.
        assert_eq!(
            ticks("U4", &unicode::<4, 3>(["2020", "x", "2021"]), "M8[Y]"),
            (vec![50, -7, -7], error.into())
        );
        assert_eq!(
            ticks("U5", &unicode::<5, 3>(["2020", "x", "2021"]), "M8[Y]"),
            (vec![-7; 3], error.into())
        );

        let error = "Could not convert object to NumPy timedelta";
        assert_eq!(
            ticks("S3", &bytes::<3, 2>(["5", "1.5"]), "m8[s]"),
            (vec![-7; 2], error.into())
        );
        assert_eq!(
            ticks("U1", &unicode::<1, 2>(["5", "é"]), "m8[s]"),
            (vec![5, -7], error.into())
        );
        assert_eq!(
            ticks("U1", &unicode::<1, 1>(["é"]), "M8[s]").1,
            "'ascii' codec can't encode character '\\xe9' in position 0: ordinal not in range(128)"
        );
        assert_eq!(
            ticks("S4", &dates, "M8").1,
            "Cannot create a NumPy datetime other than NaT with generic units"
        );
    }

    /// The arguments of the exceptions for strings that cannot be encoded or decoded.
    #[test]
    fn unicode_errors() {
        let raise = |from: &str, data: *const u8, to: &str| {
            let mut out = [0i64; 2];
            let src = RawArray::contiguous(data as *mut u8, &[2], dt(from), false);
            let dst = RawArray::contiguous(out.as_mut_ptr().cast(), &[2], dt(to), true);
            // SAFETY: both arrays are alive.
            unsafe { assign_array(&dst, &src, None, Casting::Unsafe) }.unwrap_err()
        };
        let accents = "éé\0é";
        let dates = unicode::<6, 2>(["2020", accents]).map(|text| text.map(u32::swap_bytes));
        assert_eq!(
            raise(">U6", dates.as_ptr().cast(), "M8[s]").unicode_encode_details(),
            Some(&UnicodeEncodeError {
                encoding: "ascii",
                object: accents.chars().map(u32::from).collect(),
                range: 0..2,
                reason: "ordinal not in range(128)",
            })
        );
        let surrogates = [[0x35, 0, 0, 0], [0x61, 0xd800, 0xdc00, 0x62u32]];
        assert_eq!(
            raise("U4", surrogates.as_ptr().cast(), "m8[s]").unicode_encode_details(),
            Some(&UnicodeEncodeError {
                encoding: "utf-8",
                object: surrogates[1].into(),
                range: 1..3,
                reason: "surrogates not allowed",
            })
        );
        let invalid = [*b"5\0\0\0\0\0", *b"a\xff\xfeb\0\0"];
        assert_eq!(
            raise("S6", invalid.as_ptr().cast(), "m8[s]").unicode_decode_details(),
            Some(&UnicodeDecodeError {
                encoding: "utf-8",
                object: b"a\xff\xfeb"[..].into(),
                range: 1..2,
                reason: "invalid start byte",
            })
        );
    }

    /// The first two rows of an array that receives `data`, whose second element cannot be
    /// converted. The first one has the value 1 if it has been written.
    fn first_row<S>(from: &str, data: &[[S; 2]; 2], to: &str, distance: isize) -> [i64; 2] {
        let mut out = [-7i64; 5];
        let width = size_of::<S>() as isize;
        let data = data.as_ptr() as *mut u8;
        let src = RawArray::new(data, &[2, 2], &[2 * width, width], dt(from), false);
        let ptr = out.as_mut_ptr().cast();
        let dst = RawArray::new(ptr, &[2, 2], &[distance, 8], dt(to), true);
        // SAFETY: both arrays are alive.
        unsafe { assign_array(&dst, &src, None, Casting::Unsafe) }.unwrap_err();
        [out[0], out[1]]
    }

    #[test]
    fn aligned_rows_of_unaligned_arrays() {
        let numbers = [[*b"1\0\0\0", *b"x\0\0\0"]; 2];
        let years = [[*b"1971", *b"x\0\0\0"]; 2];
        let characters = years.map(|row| row.map(|text| text.map(u32::from)));
        let times = [[1i64, 1 << 62]; 2];
        let swapped = times.map(|row| row.map(i64::swap_bytes));
        for (distance, first) in [(16, 1), (20, -7)] {
            let expected = [first, -7];
            assert_eq!(first_row("S4", &numbers, "m8[s]", distance), expected);
            assert_eq!(first_row("U4", &characters, "M8[Y]", distance), expected);
            // These have loops for data of any alignment.
            assert_eq!(first_row("S4", &years, "M8[Y]", distance), [1, -7]);
            let second = first_row("m8[s]", &times, "m8[ms]", distance);
            assert_eq!(second, [1000, -7]);
            // Bytes are swapped in a buffer, though.
            let expected = [if first == 1 { 1000 } else { -7 }, -7];
            assert_eq!(first_row(">m8[s]", &swapped, "m8[ms]", distance), expected);
            assert_eq!(first_row("m8[s]", &times, ">m8[ms]", distance), [-7, -7]);
        }
    }

    /// Python does not even make a string of a single character that does not exist.
    #[test]
    fn characters_beyond_unicode() {
        let system = "invalid maximum character passed to PyUnicode_New";
        let value = "Could not convert object to NumPy timedelta";
        let encode = "'ascii' codec can't encode character '\\U00110000' in position 0: ordinal \
                      not in range(128)";
        let one = 0x31;
        let case = |values: &[[u32; 2]], to| ticks("U2", values, to);
        for (second, error) in [
            ([0x11_0000, 0], system),
            ([0x11_0000, one], value),
            ([0x10_ffff, 0], value),
        ] {
            let result = case(&[[one, 0], second], "m8[s]");
            assert_eq!(result, (vec![1, -7], error.into()));
        }
        // An error that comes before that.
        let result = case(&[[0x78, 0], [0x11_0000, 0]], "m8[s]");
        assert_eq!(result, (vec![-7, -7], value.into()));
        let result = case(&[[0x78, 0], [0x11_0000, 0]], "M8[Y]");
        assert_eq!(result, (vec![-7, -7], system.into()));
        let result = case(&[[one, 0], [0x11_0000, one]], "M8[Y]");
        assert_eq!(result, (vec![-7, -7], encode.into()));
    }

    /// `np.copyto(a.view("M8[Y]"), a)` for an `S8` array.
    #[test]
    fn in_place() {
        let mut data = [*b"2020\0\0\0\0", *b"1969-12\0"].map(u64::from_ne_bytes);
        let src = RawArray::contiguous(data.as_mut_ptr().cast(), &[2], dt("S8"), true);
        let dst = RawArray::contiguous(data.as_mut_ptr().cast(), &[2], dt("M8[Y]"), true);
        // SAFETY: the memory is alive, and nothing else refers to it.
        unsafe { assign_array(&dst, &src, None, Casting::Unsafe).unwrap() };
        assert_eq!(data.map(|ticks| ticks as i64), [50, -1]);
    }

    /// Casts the first `n` elements of `memory` into the first bytes of every other eight
    /// or every sixteen of them.
    fn into_itself<S: Copy, D: Copy>(memory: &[S], n: isize, from: &str, to: &str) -> Vec<D> {
        let (from, to) = (dt(from), dt(to));
        assert_eq!(from.itemsize(), size_of::<S>());
        assert_eq!(to.itemsize(), size_of::<D>());
        assert!(n as usize * 16 <= size_of_val(memory));
        let mut memory = memory.to_vec();
        let data = memory.as_mut_ptr().cast::<u8>();
        let src = RawArray::new(data, &[n], &[size_of::<S>() as isize], from, false);
        let dst = RawArray::new(data, &[n], &[16], to, true);
        // SAFETY: both arrays are within the vector, and any bytes are a `D`.
        unsafe {
            assign_array(&dst, &src, None, Casting::Unsafe).unwrap();
            (0..n)
                .map(|i| data.offset(16 * i).cast::<D>().read_unaligned())
                .collect()
        }
    }

    #[test]
    fn overwritten_sources() {
        let times: Vec<i64> = (1..=12).collect();
        let swapped: Vec<i64> = times.iter().map(|t| t.swap_bytes()).collect();
        let hours = |from, to| into_itself::<_, i64>(&times, 6, from, to);
        // Every element is written before the next one is read ...
        let one_by_one = [3600, 7200, 25920000, 14400, 93312000000, 21600];
        assert_eq!(hours("<M8[h]", "<M8[s]"), one_by_one);
        assert_eq!(hours("<m8[h]", "<M8[s]"), [1, 2, 2, 4, 2, 6]);
        // ... unless there are bytes to be swapped.
        let block = [3600, 7200, 10800, 14400, 18000, 21600];
        assert_eq!(
            into_itself::<_, i64>(&swapped, 6, ">M8[h]", "<M8[s]"),
            block
        );
        assert_eq!(
            hours("<M8[h]", ">M8[s]"),
            block.map(|ticks: i64| ticks.swap_bytes())
        );
        assert_eq!(
            into_itself::<_, i64>(&swapped, 6, ">m8[h]", "<M8[s]"),
            [1, 2, 3, 4, 5, 6]
        );

        assert_eq!(
            into_itself::<_, f64>(&times, 6, "<m8[h]", "<f8"),
            [
                1.0,
                2.0,
                4.611686018427388e18,
                4.0,
                4.886405595696988e18,
                6.0
            ]
        );
        assert_eq!(
            into_itself::<_, f64>(&swapped, 6, ">m8[h]", "<f8"),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
        );

        let texts: [&[u8; 16]; 5] = [
            b"1 hours\0\0\0\0\0\0\0\0\0",
            b"0 hours\0\0\0\0\0\0\0\0\0",
            b"3249547102756049",
            b"0 hours\0\0\0\0\0\0\0\0\0",
            b"3546360634775188",
        ];
        let found = into_itself::<_, [u8; 16]>(&times, 5, "<m8[h]", "S16");
        assert_eq!(found, texts.map(|text| *text));
        let found = into_itself::<_, [u8; 16]>(&swapped, 5, ">m8[h]", "S16");
        assert!((0..5).all(|i| found[i].starts_with(format!("{} hours\0", i + 1).as_bytes())));

        // As integers, they are certainly aligned.
        let numbers = [u64::from_ne_bytes(*b"49\0\0\0\0\0\0"); 8];
        let years = [u64::from_ne_bytes(*b"2019\0\0\0\0"); 8];
        let text = |memory, to| into_itself::<_, i64>(memory, 4, "S8", to);
        assert_eq!(text(&numbers, "<m8[s]"), [49, 49, 1, 49]);
        assert_eq!(text(&numbers, ">m8[s]"), [49i64.swap_bytes(); 4]);
        assert_eq!(text(&years, "<M8[Y]"), [49, 49, -1969, 49]);
        assert_eq!(text(&years, ">M8[Y]"), [49i64.swap_bytes(); 4]);
        // Characters always go through a buffer to datetimes.
        let years = [['2', '0', '1', '9'].map(u32::from); 4];
        assert_eq!(
            into_itself::<_, i64>(&years, 4, "<U4", "<M8[Y]"),
            [49, 49, 49, 49]
        );
    }
}
