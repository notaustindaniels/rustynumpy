//! `datetime_as_string`, `datetime_data`, `busday_offset`, `busday_count`, `is_busday`, the
//! arrays in and out of `busdaycalendar`, and `arange` for times (`multiarray/datetime.c`,
//! `datetime_strings.c`, `datetime_busday.c`, `datetime_busdaycal.c`).

use std::fmt;
use std::sync::Arc;

use smallvec::SmallVec;

use super::busday::{BusDayCalendar, BusDayRoll, DEFAULT_WEEKMASK, WeekMask, weekmask_from_slice};
use super::calendar::{DateTimeFields, datetime_arange_length};
use super::convert::{TimeSource, to_common_unit};
use super::iso::{IsoOptions, iso_8601_strlen, write_iso_8601_datetime};
use crate::args::{Casting, Dims, Order, Strides, fmt_shape};
use crate::array::{AstypeOpts, NdArray, can_cast};
use crate::bail;
use crate::dtype::{DType, DateTimeMeta, DateTimeUnit, IntoDType, TypeNum};
use crate::element::Element;
use crate::error::Result;
use crate::strided::{LoopNest, NestOrder, best_axis_order};
use crate::ufunc::buffer::{Access, BufferedNest, BufferedOp, BufferedOpts, Run};

/// `datetime64[D]`, the dtype of all calendars.
const DAYS: DType = DType::datetime(DateTimeMeta::new(DateTimeUnit::D, 1));

/// Elements converted at a time (`NPY_BUFSIZE`).
const BUFSIZE: usize = 8192;

/// Unit and step of a dtype: `np.datetime_data(dtype)`.
///
/// ```
/// use rustynumpy_core::datetime::funcs::datetime_data;
/// assert_eq!(datetime_data("M8[25s]")?, ("s", 25));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn datetime_data(dtype: impl IntoDType) -> Result<(&'static str, i32)> {
    let dtype = dtype.into_dtype()?;
    if !dtype.num().is_datetime() {
        bail!(Type, "cannot get datetime metadata from non-datetime type");
    }
    let meta = dtype.datetime_meta();
    Ok((meta.base.as_str(), meta.num))
}

/// Minutes that a time zone is ahead of UTC at the given time, in UTC.
pub type UtcOffset = dyn Fn(&DateTimeFields) -> Result<i32> + Send + Sync;

/// What `np.datetime_as_string` takes for `timezone`.
#[derive(Clone)]
pub enum TimeZone {
    /// `naive` for no time zone, `UTC` to append a `Z`, or `local` for the one of the system.
    Name(String),
    /// Any other time zone.
    Offset(Arc<UtcOffset>),
}

impl Default for TimeZone {
    fn default() -> TimeZone {
        "naive".into()
    }
}

impl From<&str> for TimeZone {
    fn from(name: &str) -> TimeZone {
        TimeZone::Name(name.into())
    }
}

impl fmt::Debug for TimeZone {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TimeZone::Name(name) => f.debug_tuple("Name").field(name).finish(),
            TimeZone::Offset(_) => f.debug_tuple("Offset").finish_non_exhaustive(),
        }
    }
}

/// Options of [`datetime_as_string_with`].
#[derive(Clone, Debug)]
pub struct DatetimeAsStringOpts {
    /// Smallest unit to print, or `auto` for the one that loses nothing. By default that of
    /// the array.
    pub unit: Option<String>,
    pub timezone: TimeZone,
    /// Which changes of the unit are allowed.
    pub casting: Casting,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for DatetimeAsStringOpts {
    fn default() -> Self {
        DatetimeAsStringOpts {
            unit: None,
            timezone: TimeZone::default(),
            casting: Casting::SameKind,
            __more: (),
        }
    }
}

/// The dates as strings: `np.datetime_as_string(a)`.
///
/// ```
/// use rustynumpy_core::NdArray;
/// use rustynumpy_core::datetime::funcs::datetime_as_string;
/// let a = NdArray::from_vec(vec![0i64, 31]).astype("M8[D]")?;
/// assert_eq!(datetime_as_string(&a)?.to_string(), "['1970-01-01' '1970-02-01']");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn datetime_as_string(a: &NdArray) -> Result<NdArray> {
    datetime_as_string_with(a, &DatetimeAsStringOpts::default())
}

/// `np.datetime_as_string(a, unit, timezone, casting)`
pub fn datetime_as_string_with(a: &NdArray, opts: &DatetimeAsStringOpts) -> Result<NdArray> {
    let unit = opts.unit.as_ref().map(String::as_bytes);
    let zone = match &opts.timezone {
        TimeZone::Name(name) => name.as_bytes(),
        TimeZone::Offset(_) => b"local",
    };
    let parse = |base| IsoOptions::for_datetime_as_string(base, unit, Some(zone), opts.casting);
    if a.dtype().num() != TypeNum::DateTime {
        if opts.casting == Casting::SameValue {
            parse(DateTimeUnit::Generic)?;
        }
        bail!(Type, "input must have type NumPy datetime");
    }
    let meta = a.dtype().datetime_meta();
    let options = parse(meta.base)?;
    let width = iso_8601_strlen(options.local, options.unit);
    // SAFETY: the loop below writes every element.
    let out = unsafe { a.uninit_like(None, &DType::str_(width), Order::K)? };
    let ops = [(a.data_ptr(), a.strides()), (out.data_ptr(), out.strides())];
    let nest = LoopNest::new(a.shape(), &ops, NestOrder::K);
    let mut text: SmallVec<[u8; 64]> = SmallVec::from_elem(0, width);
    let mut write = |src: *const u8, dst: *mut u8| {
        // SAFETY: `src` is an element of `a`, and `dst` one of `out` with `width` characters.
        unsafe {
            let value = i64::read(src);
            // NumPy takes swapped values for native ones, which gives any other date.
            let value = if a.dtype().is_swapped() { value.swap_bytes() } else { value };
            let fields = DateTimeFields::from_value(value, meta)?;
            let mut options = options;
            if let TimeZone::Offset(offset) = &opts.timezone {
                let minutes = offset(&fields)?;
                if minutes == -1 {
                    // NumPy takes this for an error.
                    bail!(
                        System,
                        "<built-in function datetime_as_string> returned NULL without setting \
                         an exception"
                    );
                }
                options.tzoffset = Some(minutes);
            }
            text.fill(0);
            write_iso_8601_datetime(&fields, &mut text, &options)?;
            for (i, &c) in text.iter().enumerate() {
                u32::write(dst.add(4 * i), c.into());
            }
        }
        Ok(())
    };
    // SAFETY: both arrays have this shape.
    unsafe {
        nest.run(|ptrs, steps, n| {
            for i in 0..n as isize {
                let [src, dst] = [0, 1].map(|k| ptrs[k].wrapping_offset(i * steps[k]));
                write(src, dst)?;
            }
            Ok(())
        })?;
    }
    Ok(out)
}

/// The elements of an array as the `weekmask` of a calendar
/// (`PyArray_WeekMaskConverter`). Strings go to
/// [`parse_weekmask`](super::busday::parse_weekmask).
pub fn weekmask_from_array(a: &NdArray) -> Result<WeekMask> {
    if a.shape() != [7] {
        return weekmask_from_slice(&[]);
    }
    weekmask_from_slice(&a.astype(DType::BOOL)?.to_vec::<bool>()?)
}

/// The elements of an array as the `holidays` of a calendar (`PyArray_HolidaysConverter`).
pub fn holidays_from_array(a: &NdArray) -> Result<Vec<i64>> {
    if !can_cast(a.dtype(), &DAYS, Casting::Safe) {
        bail!(Value, "Cannot safely convert provided holidays input into an array of dates");
    }
    if a.ndim() != 1 {
        bail!(Value, "holidays must be a provided as a one-dimensional array");
    }
    a.astype(DAYS)?.view_dtype(DType::I64)?.to_vec()
}

impl BusDayCalendar {
    /// `np.busdaycalendar(weekmask, holidays)`; by default a week has five business days,
    /// starting on Monday, and there are no holidays.
    pub fn from_arrays(
        weekmask: Option<WeekMask>,
        holidays: Option<&NdArray>,
    ) -> Result<BusDayCalendar> {
        let holidays = holidays.map_or(Ok(vec![]), holidays_from_array)?;
        BusDayCalendar::new(weekmask.unwrap_or(DEFAULT_WEEKMASK), holidays)
    }

    /// `busdaycalendar.weekmask`: seven bools.
    pub fn weekmask_array(&self) -> NdArray {
        NdArray::from_vec(self.weekmask().to_vec())
    }

    /// `busdaycalendar.holidays`: sorted dates, without those on days off.
    pub fn holidays_array(&self) -> Result<NdArray> {
        NdArray::from_vec(self.holidays().to_vec()).view_dtype(DAYS)
    }
}

/// Options of [`is_busday_with`] and [`busday_count_with`].
#[derive(Clone, Debug, Default)]
pub struct BusdayOpts {
    /// The days of the week that are business days, by default Monday to Friday.
    pub weekmask: Option<WeekMask>,
    /// Dates that are no business days.
    pub holidays: Option<NdArray>,
    /// Both of the above.
    pub busdaycal: Option<BusDayCalendar>,
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`busday_offset_with`].
#[derive(Clone, Debug, Default)]
pub struct BusdayOffsetOpts {
    /// What to do with dates that are no business days.
    pub roll: BusDayRoll,
    /// The days of the week that are business days, by default Monday to Friday.
    pub weekmask: Option<WeekMask>,
    /// Dates that are no business days.
    pub holidays: Option<NdArray>,
    /// Both of the above.
    pub busdaycal: Option<BusDayCalendar>,
    pub out: Option<NdArray>,
    #[doc(hidden)]
    pub __more: (),
}

/// The calendar that the options of `function` describe.
fn calendar(
    function: &str,
    weekmask: Option<WeekMask>,
    holidays: Option<&NdArray>,
    busdaycal: Option<&BusDayCalendar>,
) -> Result<BusDayCalendar> {
    let given = weekmask.is_some() || holidays.is_some();
    let holidays = holidays.map_or(Ok(vec![]), holidays_from_array)?;
    match busdaycal {
        Some(_) if given => bail!(
            Value,
            "Cannot supply both the weekmask/holidays and the busdaycal parameters to {function}()"
        ),
        Some(calendar) => Ok(calendar.clone()),
        None => Ok(BusDayCalendar::from_parts(weekmask.unwrap_or(DEFAULT_WEEKMASK), holidays)),
    }
}

/// Which dates are business days: `np.is_busday(dates)`.
///
/// NumPy converts what is not an array to `datetime64[D]` first, and for the other functions
/// to `datetime64` with the unit that fits.
///
/// ```
/// use rustynumpy_core::{NdArray, datetime::funcs::is_busday};
/// // Thursday to Saturday.
/// let days = NdArray::from_vec(vec![0i64, 1, 2]).astype("M8[D]")?;
/// assert_eq!(is_busday(&days)?.to_vec::<bool>()?, [true, true, false]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn is_busday(dates: &NdArray) -> Result<NdArray> {
    is_busday_with(dates, &BusdayOpts::default())
}

/// `np.is_busday(dates, weekmask, holidays, busdaycal, out)`
pub fn is_busday_with(dates: &NdArray, opts: &BusdayOpts) -> Result<NdArray> {
    let calendar =
        calendar("is_busday", opts.weekmask, opts.holidays.as_ref(), opts.busdaycal.as_ref())?;
    calendar.check_weekmask()?;
    iterate(&[(dates, &DAYS)], (opts.out.as_ref(), &DType::BOOL), |run| {
        let operands = [0, 1].map(|k| (run.ptrs[k], run.steps[k]));
        for i in 0..run.n as isize {
            let [date, out] = operands.map(|(ptr, step)| ptr.wrapping_offset(i * step));
            // SAFETY: `iterate` calls this with valid elements of the two dtypes.
            unsafe { bool::write(out, calendar.is_business_day(i64::read(date))) };
        }
        Ok(())
    })
}

/// Business days from each begin up to, but not including, the end:
/// `np.busday_count(begindates, enddates)`.
pub fn busday_count(begindates: &NdArray, enddates: &NdArray) -> Result<NdArray> {
    busday_count_with(begindates, enddates, &BusdayOpts::default())
}

/// `np.busday_count(begindates, enddates, weekmask, holidays, busdaycal, out)`
pub fn busday_count_with(
    begindates: &NdArray,
    enddates: &NdArray,
    opts: &BusdayOpts,
) -> Result<NdArray> {
    let calendar =
        calendar("busday_count", opts.weekmask, opts.holidays.as_ref(), opts.busdaycal.as_ref())?;
    calendar.check_weekmask()?;
    let dates = [(begindates, &DAYS), (enddates, &DAYS)];
    iterate(&dates, (opts.out.as_ref(), &DType::I64), |run| {
        binary(run, |begin, end| calendar.count(begin, end))
    })
}

/// Move dates by a number of business days: `np.busday_offset(dates, offsets)`. All dates have
/// to be business days themselves.
pub fn busday_offset(dates: &NdArray, offsets: &NdArray) -> Result<NdArray> {
    busday_offset_with(dates, offsets, &BusdayOffsetOpts::default())
}

/// `np.busday_offset(dates, offsets, roll, weekmask, holidays, busdaycal, out)`
pub fn busday_offset_with(
    dates: &NdArray,
    offsets: &NdArray,
    opts: &BusdayOffsetOpts,
) -> Result<NdArray> {
    let calendar =
        calendar("busday_offset", opts.weekmask, opts.holidays.as_ref(), opts.busdaycal.as_ref())?;
    let safe = AstypeOpts { casting: Casting::Safe, copy: false, ..AstypeOpts::default() };
    let offsets = offsets.astype_with(DType::I64, &safe)?;
    calendar.check_weekmask()?;
    let operands = [(dates, &DAYS), (&offsets, &DType::I64)];
    iterate(&operands, (opts.out.as_ref(), &DAYS), |run| {
        binary(run, |date, offset| calendar.offset(date, offset, opts.roll))
    })
}

/// One run of a loop over two integers that makes a third one.
#[inline(always)]
fn binary(run: Run, f: impl Fn(i64, i64) -> Result<i64>) -> Result<()> {
    let operands = [0, 1, 2].map(|k| (run.ptrs[k], run.steps[k]));
    for i in 0..run.n as isize {
        let [a, b, out] = operands.map(|(ptr, step)| ptr.wrapping_offset(i * step));
        // SAFETY: only called by `iterate`, with elements of 64 bit dtypes.
        unsafe { i64::write(out, f(i64::read(a), i64::read(b))?) };
    }
    Ok(())
}

/// Run `inner` over inputs and one output that have been converted to and from the given
/// dtypes, as an `NpyIter` with buffers that only allows safe casts. Returns the output, which is
/// allocated if there is none.
fn iterate(
    inputs: &[(&NdArray, &DType)],
    (out, out_dtype): (Option<&NdArray>, &DType),
    inner: impl FnMut(Run) -> Result<()>,
) -> Result<NdArray> {
    if out.is_some_and(|out| !out.is_writeable()) {
        bail!(Value, "operand array with iterator write flag set is read-only");
    }
    let arrays = || inputs.iter().map(|(a, _)| *a);
    if arrays().chain(out).any(|a| a.dtype().has_object()) {
        bail!(
            Type,
            "Iterator operand or requested dtype holds references, but the NPY_ITER_REFS_OK flag \
             was not enabled"
        );
    }
    let shape = common_shape(&arrays().chain(out).map(NdArray::shape).collect::<Vec<_>>())?;
    if let Some(out) = out {
        // From the last axis, which also has the number 0 in the message.
        let of_out = out.shape().iter().rev().chain(std::iter::repeat(&1));
        if let Some(axis) = shape.iter().rev().zip(of_out).position(|(all, n)| all != n) {
            bail!(
                Value,
                "output operand requires a reduction along dimension {axis}, but the reduction \
                 is not enabled. The dimension size of 1 does not match the expected output shape."
            );
        }
    }
    for (i, (a, want)) in inputs.iter().enumerate() {
        if !can_cast(a.dtype(), want, Casting::Safe) {
            bail!(
                Type,
                "Iterator operand {i} dtype could not be cast from {:?} to {want:?} according to \
                 the rule 'safe'",
                a.dtype()
            );
        }
    }
    if let Some(out) = out.filter(|out| !can_cast(out_dtype, out.dtype(), Casting::Safe)) {
        bail!(
            Type,
            "Iterator requested dtype could not be cast from {out_dtype:?} to {:?}, the operand \
             {} dtype, according to the rule 'safe'",
            out.dtype(),
            inputs.len()
        );
    }

    let mut strides: Vec<Strides> = arrays().map(|a| repeated_strides(a, shape.len())).collect();
    let target = match out {
        Some(out) => out.clone(),
        None => {
            let given: Vec<&[isize]> = strides.iter().map(|s| &s[..]).collect();
            let axes = best_axis_order(&shape, &given);
            // SAFETY: `axes` holds every axis once, and the loop writes every element.
            unsafe { NdArray::uninit_axis_order(&shape, out_dtype, &axes)? }
        }
    };
    strides.push(repeated_strides(&target, shape.len()));
    let dtypes = inputs.iter().map(|(_, dtype)| *dtype).chain([out_dtype]);
    let ops: Vec<BufferedOp> = arrays()
        .chain([&target])
        .zip(&strides)
        .zip(dtypes)
        .enumerate()
        .map(|(i, ((a, strides), loop_dtype))| BufferedOp {
            ptr: a.data_ptr(),
            strides,
            aligned: a.is_aligned(),
            dtype: a.dtype(),
            loop_dtype,
            access: if i < inputs.len() { Access::Read } else { Access::Write },
            masked: false,
            reduces: false,
        })
        .collect();
    let opts = BufferedOpts {
        order: if out.is_some() { NestOrder::K } else { NestOrder::KNoFlip },
        bufsize: BUFSIZE,
        grow_inner: false,
        mask: None,
    };
    // SAFETY: the strides belong to the common shape, and the elements are valid.
    unsafe { BufferedNest::new(&shape, &ops, opts)?.run(inner)? };
    Ok(target)
}

/// The shape that these are broadcast to (`npyiter_fill_axisdata`).
fn common_shape(shapes: &[&[usize]]) -> Result<Dims> {
    let ndim = shapes.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut common = Dims::from_elem(1, ndim);
    for shape in shapes {
        for (all, &n) in common[ndim - shape.len()..].iter_mut().zip(*shape) {
            if *all == 1 {
                *all = n;
            } else if *all != n && n != 1 {
                let texts: String = shapes.iter().map(|s| fmt_shape(s) + " ").collect();
                bail!(Value, "operands could not be broadcast together with shapes {texts}");
            }
        }
    }
    if common.iter().try_fold(1isize, |all, &n| all.checked_mul(n as isize)).is_none() {
        bail!(Value, "iterator is too large");
    }
    Ok(common)
}

/// Strides of an array for a shape of `ndim` axes it is broadcast to.
fn repeated_strides(a: &NdArray, ndim: usize) -> Strides {
    let mut all = Strides::from_elem(0, ndim - a.ndim());
    all.extend(a.shape().iter().zip(a.strides()).map(|(&n, &s)| if n == 1 { 0 } else { s }));
    all
}

/// `np.arange(start, stop, step, dtype)` if one of the numbers or the dtype is a time
/// (`datetime_arange`). A single limit is the end.
///
/// Dates need both limits, but the second one can be a duration. Without `dtype`, or if that
/// has no unit, the numbers decide about the unit.
pub fn arange(
    start: Option<&TimeSource>,
    stop: Option<&TimeSource>,
    step: Option<&TimeSource>,
    dtype: Option<&DType>,
) -> Result<NdArray> {
    let given = |v: Option<&TimeSource>| v.is_some_and(|v| *v != TimeSource::None);
    let (start, stop) = if given(stop) { (start, stop) } else { (None, start) };
    let (start, step) = (start.filter(|_| given(start)), step.filter(|_| given(step)));
    let Some(stop) = stop.filter(|_| given(stop)) else {
        bail!(Value, "arange needs at least a stopping value");
    };
    if step.is_some_and(TimeSource::is_datetime) {
        bail!(Value, "cannot use a datetime as a step in arange");
    }

    let is_datetime = match dtype.map(DType::num) {
        Some(num) if !num.is_datetime() => {
            bail!(Value, "datetime_arange was given a non-datetime dtype")
        }
        Some(num) => num == TypeNum::DateTime,
        None => start.is_some_and(TimeSource::is_datetime) || stop.is_datetime(),
    };
    let dtype = dtype.filter(|d| d.datetime_meta().base != DateTimeUnit::Generic);
    if is_datetime && start.is_none() {
        bail!(Value, "arange requires both a start and a stop for NumPy datetime64 ranges");
    }
    let is_length =
        matches!(stop, TimeSource::Int(_) | TimeSource::Integer(_)) || stop.is_timedelta();
    let sources = [(start, !is_datetime), (Some(stop), !is_datetime || is_length), (step, true)];
    let meta = dtype.map(DType::datetime_meta);
    let (values, meta) = to_common_unit(&sources, meta, Casting::SameKind)?;

    let first = if start.is_some() { values[0] } else { 0 };
    let step = if step.is_some() { values[2] } else { 1 };
    // Even not-a-time takes part in this sum.
    let end = if is_datetime && is_length { values[1].wrapping_add(first) } else { values[1] };
    let length = datetime_arange_length(first, end, step)?;
    let dtype = match dtype {
        Some(dtype) => dtype.clone(),
        None if is_datetime => DType::datetime(meta),
        None => DType::timedelta(meta),
    };
    // SAFETY: every element is written right here.
    unsafe {
        let out = NdArray::uninit(length, &dtype, Order::C)?;
        let mut value = first;
        for i in 0..length {
            // NumPy forgets to change the byte order for a swapped dtype.
            let element = if dtype.is_swapped() { value.swap_bytes() } else { value };
            i64::write(out.data_ptr().add(i * size_of::<i64>()), element);
            value = value.wrapping_add(step);
        }
        Ok(out)
    }
}
