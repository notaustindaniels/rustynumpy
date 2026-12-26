//! Dates and time differences.

use crate::args::options::{options, unexpected};
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, Casting, DType, IntoDType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::Error;
use rustynumpy_core::datetime::busday::{self, BusdayCalendar, DEFAULT_WEEKMASK, Weekmask};
use rustynumpy_core::datetime::error::{DatetimeError, TimeKind};
use rustynumpy_core::datetime::meta;
use rustynumpy_core::dtype::DatetimeMeta;

/// The unit of dates and of time differences: `"D"` for days, `"25s"` or `("s", 25)` for 25
/// seconds, and `()` for the unit that the data has.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a unit of time",
    label = "expected a unit like `\"D\"` or `(\"s\", 25)`, or `()`"
)]
pub trait IntoUnit {
    #[doc(hidden)]
    fn into_unit(self) -> engine::Result<Option<DatetimeMeta>>;
}

impl IntoUnit for () {
    fn into_unit(self) -> engine::Result<Option<DatetimeMeta>> {
        Ok(None)
    }
}

impl IntoUnit for &str {
    fn into_unit(self) -> engine::Result<Option<DatetimeMeta>> {
        let meta = meta::convert_string_to_datetime_metadata(self.as_bytes())?;
        Ok(Some(meta.into()))
    }
}

/// What [`DType::datetime_data`] returns.
impl IntoUnit for (&str, u32) {
    fn into_unit(self) -> engine::Result<Option<DatetimeMeta>> {
        let unit = meta::parse_datetime_unit_from_string(self.0.as_bytes())?;
        let meta = meta::convert_datetime_metadata_tuple(unit, self.1.into(), None)?;
        Ok(Some(meta.into()))
    }
}

/// `np.datetime64(value, unit)`: a date or a point in time, as an array without dimensions.
///
/// The value is a string in the format ISO 8601, a number of units since 1970, or another date.
/// The unit is that of the value if it is `()`.
///
/// ```
/// # use rustynumpy as np;
/// let start = np::datetime64("2024-02-01", ())?;
/// let end = np::datetime64("2024-03-01", ())?;
/// assert_eq!(&end - &start, np::timedelta64(29, "D")?);
/// assert_eq!(start.dtype(), np::dtype("datetime64[D]")?);
/// assert_eq!(np::datetime64("2024-02-01", "h")?.to_string(), "2024-02-01T00");
/// # Ok::<(), np::Error>(())
/// ```
///
/// Use [`np::array`](crate::array) and [`astype`](crate::ArrayView::astype) for several dates:
///
/// ```
/// # use rustynumpy as np;
/// let dates = np::array(["2024-02-01", "2024-03-01"]).astype("datetime64[D]")?;
/// assert_eq!(&dates + 1, np::array(["2024-02-02", "2024-03-02"]).astype("M8[D]")?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the string is not a date, if it is more precise than the unit, or if there is no such
/// unit.
#[track_caller]
pub fn datetime64(value: impl ArrayLike, unit: impl IntoUnit) -> Result<Array> {
    let unit = unit.into_unit()?;
    Ok(calls::time_scalar(
        &value.asarray(),
        unit,
        TimeKind::Datetime,
    )?)
}

/// `np.timedelta64(value, unit)`: a difference of two points in time, as an array without
/// dimensions.
///
/// ```
/// # use rustynumpy as np;
/// let day = np::timedelta64(1, "D")?;
/// assert_eq!(&day / np::timedelta64(1, "h")?, 24.0);
/// assert_eq!(np::datetime64("2024-02-28", ())? + 2 * day, np::datetime64("2024-03-01", ())?);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the value is not an integer, or if there is no such unit.
#[track_caller]
pub fn timedelta64(value: impl ArrayLike, unit: impl IntoUnit) -> Result<Array> {
    let unit = unit.into_unit()?;
    Ok(calls::time_scalar(
        &value.asarray(),
        unit,
        TimeKind::Timedelta,
    )?)
}

/// `np.datetime_data(dtype)`: the unit of dates and time differences.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::datetime_data("datetime64[25ns]")?, ("ns", 25));
/// # Ok::<(), np::Error>(())
/// ```
///
/// [`DType::datetime_data`] is the same without an error for other dtypes.
///
/// # Errors
/// If this is a dtype for something else.
#[track_caller]
pub fn datetime_data(dtype: impl IntoDType) -> Result<(&'static str, u32)> {
    let dtype = dtype.into_dtype()?.unwrap_or(crate::float64);
    let message = "cannot get datetime metadata from non-datetime type";
    Ok(dtype.datetime_data().ok_or_else(|| Error::type_(message))?)
}

/// Whether [`np::datetime_as_string`](datetime_as_string) writes the time zone.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum TimeZone {
    /// `"naive"`: no time zone.
    #[default]
    Naive,
    /// `"UTC"`: a `Z` at the end.
    Utc,
    /// `"local"`: the time in the time zone of the computer, and its distance to UTC.
    Local,
}

options! {
    /// Options of [`np::datetime_as_string`](crate::datetime_as_string). The unit can also be
    /// given directly.
    DatetimeAsString {
        /// `unit=`: how precise the text is, like `"D"` or `"ms"`. With `"auto"` it is as precise as
        /// necessary. The default is the unit of the dates.
        unit: some_into(String);
        /// `timezone=`: whether the text has a time zone.
        timezone: value(TimeZone) = TimeZone::Naive;
        /// `casting=`: whether the unit may be less precise than that of the dates.
        casting: value(Casting) = Casting::SameKind;
    }
}

impl From<&str> for DatetimeAsString {
    fn from(unit: &str) -> DatetimeAsString {
        DatetimeAsString::new().unit(unit)
    }
}

/// `np.datetime_as_string(arr, unit, timezone, casting)`: dates as strings.
///
/// ```
/// # use rustynumpy as np;
/// use np::{DatetimeAsString, TimeZone};
/// let times = np::array(["2024-02-01T12:30", "2024-03-01"]).astype("M8[s]")?;
/// assert_eq!(np::datetime_as_string(&times, "D")?, ["2024-02-01", "2024-03-01"]);
/// let utc = DatetimeAsString::new().unit("m").timezone(TimeZone::Utc);
/// assert_eq!(np::datetime_as_string(&times, utc)?, ["2024-02-01T12:30Z", "2024-03-01T00:00Z"]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// Time zones of `pytz` are not possible here.
///
/// # Errors
/// If these are no dates, or there is no such unit.
#[track_caller]
pub fn datetime_as_string(
    arr: impl ArrayLike,
    options: impl Into<DatetimeAsString>,
) -> Result<Array> {
    let options = options.into();
    let timezone = match options.timezone {
        TimeZone::Naive => "naive",
        TimeZone::Utc => "UTC",
        TimeZone::Local => "local",
    };
    let (unit, casting) = (options.unit.as_deref(), options.casting.engine());
    Ok(calls::datetime_as_string(
        &arr.asarray(),
        unit,
        timezone,
        casting,
    )?)
}

/// What [`np::busday_offset`](busday_offset) does with dates that are no business days.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
#[non_exhaustive]
pub enum Roll {
    /// `"raise"`: the function fails.
    #[default]
    Raise,
    /// `"nat"`: the result is not a time.
    NaT,
    /// `"forward"` or `"following"`: they become the next business day.
    #[doc(alias = "following")]
    Forward,
    /// `"backward"` or `"preceding"`: they become the last business day before.
    #[doc(alias = "preceding")]
    Backward,
    /// `"modifiedfollowing"`: like `Forward`, but `Backward` if that is in another month.
    ModifiedFollowing,
    /// `"modifiedpreceding"`: like `Backward`, but `Forward` if that is in another month.
    ModifiedPreceding,
}

options! {
    /// Options of the functions for business days: [`np::busday_offset`](crate::busday_offset),
    /// [`np::busday_count`](crate::busday_count), [`np::is_busday`](crate::is_busday) and
    /// [`np::busdaycalendar`](crate::busdaycalendar).
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::BusDay;
    /// let holidays = ["2024-12-25", "2024-12-26"];
    /// let work = BusDay::new().holidays(holidays).weekmask("Mon Tue Wed Thu");
    /// assert_eq!(np::busday_count("2024-12", "2025-01", work)?, 16);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// A [`Roll`] or a [`BusDayCalendar`] can also be given directly.
    BusDay from value(roll: Roll) {
        /// `roll=`: what to do with dates that are no business days. Only for `busday_offset`.
        roll: some(Roll);
        /// `weekmask=`: which days of the week are business days, as a string like `"1111100"` or
        /// `"Mon Tue Wed Thu Fri"`, which is the default, or as a list of seven `bool`s.
        weekmask: array;
        /// `holidays=`: a list of dates that are no business days.
        holidays: array;
        /// `busdaycal=`: a calendar instead of the weekmask and the holidays.
        busdaycal: some(BusDayCalendar);
    }
}

impl From<BusDayCalendar> for BusDay {
    fn from(calendar: BusDayCalendar) -> BusDay {
        BusDay::new().busdaycal(calendar)
    }
}

impl From<&BusDayCalendar> for BusDay {
    fn from(calendar: &BusDayCalendar) -> BusDay {
        calendar.clone().into()
    }
}

/// Which days are business days: what [`np::busdaycalendar`](busdaycalendar) returns.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BusDayCalendar(BusdayCalendar);

impl BusDayCalendar {
    /// `calendar.weekmask`: which days of the week are business days, starting with Monday.
    pub fn weekmask(&self) -> Array {
        crate::array(*self.0.weekmask())
    }

    /// `calendar.holidays`: the holidays in their order, without those on days of the week that
    /// are no business days anyway.
    pub fn holidays(&self) -> Array {
        let days = Array::of_vec(self.0.holidays().to_vec());
        let dates = DType::new(day()).and_then(|day| calls::view_as(&days, &day));
        dates.expect("dates are integers").into_owned()
    }
}

/// `datetime64[D]`
fn day() -> engine::DType {
    engine::DType::datetime64(DatetimeMeta::new(engine::dtype::DatetimeUnit::Day, 1))
}

/// `np.busdaycalendar(weekmask, holidays)`: a calendar for the functions for business days, which saves
/// the time to read the options again.
///
/// ```
/// # use rustynumpy as np;
/// let calendar = np::busdaycalendar(np::BusDay::new().holidays(["2024-01-01"]))?;
/// assert_eq!(np::is_busday(["2024-01-01", "2024-01-02"], &calendar)?, [false, true]);
/// assert_eq!(np::busday_count("2024-01", "2024-02", &calendar)?, 22);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the weekmask is not valid, or the holidays are no dates.
#[track_caller]
pub fn busdaycalendar(options: impl Into<BusDay>) -> Result<BusDayCalendar> {
    let options = options.into();
    if options.busdaycal.is_some() {
        return Err(unexpected("busdaycalendar", "busdaycal").into());
    }
    options.without_roll("busdaycalendar")?;
    let (weekmask, holidays) = options.days()?;
    let calendar = BusdayCalendar::new(weekmask, holidays);
    Ok(BusDayCalendar(calendar.map_err(Error::from)?))
}

/// `np.busday_offset(dates, offsets, ...)`: goes this number of business days forwards, or backwards
/// if it is negative.
///
/// ```
/// # use rustynumpy as np;
/// // Friday plus one business day is Monday.
/// assert_eq!(np::busday_offset("2024-05-17", 1, ())?.to_string(), "2024-05-20");
/// // The first business day of a month, and the last one of the month before.
/// assert_eq!(np::busday_offset("2024-06", 0, np::Roll::Forward)?.to_string(), "2024-06-03");
/// assert_eq!(np::busday_offset("2024-06", -1, np::Roll::Forward)?.to_string(), "2024-05-31");
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a date is no business day and the option `roll` does not say what to do then, these are no
/// dates, or the shapes do not fit together.
#[track_caller]
pub fn busday_offset(
    dates: impl ArrayLike,
    offsets: impl ArrayLike,
    options: impl Into<BusDay>,
) -> Result<Array> {
    let options = options.into();
    let calendar = options.calendar("busday_offset")?;
    let offsets = offsets.asarray();
    let offsets = offsets.cast_to(crate::int64.engine())?;
    let roll = match options.roll.unwrap_or_default() {
        Roll::Raise => busday::Roll::Raise,
        Roll::NaT => busday::Roll::Nat,
        Roll::Forward => busday::Roll::Following,
        Roll::Backward => busday::Roll::Preceding,
        Roll::ModifiedFollowing => busday::Roll::ModifiedFollowing,
        Roll::ModifiedPreceding => busday::Roll::ModifiedPreceding,
    };
    let dates = as_dates(
        dates.asarray(),
        &engine::DType::datetime64(DatetimeMeta::GENERIC),
    )?;
    Ok(calls::busday_offset(&dates, &offsets, roll, &calendar)?)
}

/// `np.busday_count(begindates, enddates, ...)`: how many business days there are from one date up to
/// another one, which is not included.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::busday_count("2024-01", "2024-02", ())?, 23);
/// assert_eq!(np::busday_count(["2024-05-17", "2024-05-20"], "2024-05-20", ())?, [1, 0]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// It is negative if the second date is before the first one.
///
/// # Errors
/// If these are no dates, or the shapes do not fit together.
#[track_caller]
pub fn busday_count(
    begindates: impl ArrayLike,
    enddates: impl ArrayLike,
    options: impl Into<BusDay>,
) -> Result<Array> {
    let options = options.into();
    options.without_roll("busday_count")?;
    let calendar = options.calendar("busday_count")?;
    let any_unit = engine::DType::datetime64(DatetimeMeta::GENERIC);
    let begins = as_dates(begindates.asarray(), &any_unit)?;
    let ends = as_dates(enddates.asarray(), &any_unit)?;
    Ok(calls::busday_count(&begins, &ends, &calendar)?)
}

/// `np.is_busday(dates, ...)`: which dates are business days.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::is_busday(["2024-05-17", "2024-05-18"], ())?, [true, false]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If these are no dates.
#[track_caller]
pub fn is_busday(dates: impl ArrayLike, options: impl Into<BusDay>) -> Result<Array> {
    let options = options.into();
    options.without_roll("is_busday")?;
    let calendar = options.calendar("is_busday")?;
    Ok(calls::is_busday(
        &as_dates(dates.asarray(), &day())?,
        &calendar,
    )?)
}

/// Strings as dates.
fn as_dates<'a>(dates: ArrayView<'a>, dtype: &engine::DType) -> engine::Result<ArrayView<'a>> {
    match dates.dtype().kind() {
        Kind::Str | Kind::Bytes | Kind::String => Ok(dates.cast_to(dtype)?.into()),
        // An empty list has the dtype `float64`.
        _ if dates.size() == 0 => Ok(dates.cast_to(dtype)?.into()),
        _ => Ok(dates),
    }
}

impl BusDay {
    /// Fails if there is the option `roll`, which only one of the functions has.
    fn without_roll(&self, function: &str) -> engine::Result<()> {
        match self.roll {
            Some(_) => Err(unexpected(function, "roll")),
            None => Ok(()),
        }
    }

    fn calendar(&self, function: &str) -> engine::Result<BusdayCalendar> {
        if let Some(calendar) = &self.busdaycal {
            if self.weekmask.is_some() || self.holidays.is_some() {
                return Err(Error::value(format!(
                    "Cannot supply both the weekmask/holidays and the busdaycal parameters to \
                     {function}()"
                )));
            }
            return Ok(calendar.0.clone());
        }
        let (weekmask, holidays) = self.days()?;
        Ok(BusdayCalendar::from_parts(weekmask, holidays))
    }

    /// The business days of a week, and the holidays.
    fn days(&self) -> engine::Result<(Weekmask, Vec<i64>)> {
        let weekmask = match &self.weekmask {
            Some(weekmask) => read_weekmask(weekmask)?,
            None => DEFAULT_WEEKMASK,
        };
        let holidays = match &self.holidays {
            Some(holidays) if holidays.dtype().kind() == Kind::Datetime => {
                calls::holidays(holidays)?
            }
            Some(holidays) => calls::holidays(&holidays.cast_to(&day())?.into())?,
            None => Vec::new(),
        };
        Ok((weekmask, holidays))
    }
}

/// A string, or seven truth values.
fn read_weekmask(weekmask: &ArrayView<'_>) -> engine::Result<Weekmask> {
    let is_text = matches!(
        weekmask.dtype().kind(),
        Kind::Str | Kind::Bytes | Kind::String
    );
    if is_text && weekmask.ndim() == 0 {
        let text = crate::text::read_all(weekmask)?.remove(0);
        return Ok(busday::weekmask_from_bytes(text.as_bytes())?);
    }
    match weekmask.shape() {
        [] => Err(DatetimeError::WeekmaskObject.into()),
        [7] => {
            let days = weekmask.cast_to(crate::bool_.engine())?;
            Ok(busday::weekmask_from_bools(&days.to_vec::<bool>()?)?)
        }
        _ => Err(DatetimeError::WeekmaskLength.into()),
    }
}

impl DType {
    /// `np.dtype("datetime64[unit]")`: dates. With `()`, the unit is that of the data.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// assert_eq!(np::DType::datetime64("D")?.to_string(), "datetime64[D]");
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such unit.
    #[track_caller]
    pub fn datetime64(unit: impl IntoUnit) -> Result<DType> {
        let unit = unit.into_unit()?.unwrap_or(DatetimeMeta::GENERIC);
        Ok(DType::new(engine::DType::datetime64(unit))?)
    }

    /// `np.dtype("timedelta64[unit]")`: time differences. With `()`, the unit is that of the
    /// data.
    ///
    /// # Errors
    /// If there is no such unit.
    #[track_caller]
    pub fn timedelta64(unit: impl IntoUnit) -> Result<DType> {
        let unit = unit.into_unit()?.unwrap_or(DatetimeMeta::GENERIC);
        Ok(DType::new(engine::DType::timedelta64(unit))?)
    }
}
