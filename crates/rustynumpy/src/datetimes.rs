//! Dates and time differences.

use crate::error::Result;
use crate::{Array, ArrayLike, DType, calls};
use rustynumpy_core as engine;
use rustynumpy_core::datetime::error::TimeKind;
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
