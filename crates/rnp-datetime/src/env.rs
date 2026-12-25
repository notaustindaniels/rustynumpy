//! What the datetime code needs from the outside world.
//!
//! `datetime_strings.c` calls `time()` and `localtime_r()` and issues Python
//! warnings on the spot. This crate leaves all three to an [`Environment`] that the
//! caller supplies, so results are reproducible and no Python is needed.

use crate::error::{DatetimeError, DatetimeWarning};

/// Broken-down local time, the part of `struct tm` that NumPy uses.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LocalTime {
    /// Calendar year (`tm_year + 1900`).
    pub year: i64,
    /// Month, 1 to 12 (`tm_mon + 1`).
    pub month: i32,
    /// Day of the month, 1 to 31.
    pub day: i32,
    /// Hour, 0 to 23.
    pub hour: i32,
    /// Minute, 0 to 59.
    pub minute: i32,
}

/// The clock, the local time zone, and the place where warnings go.
pub trait Environment {
    /// The current time in seconds since 1970-01-01 UTC, like `time(NULL)`.
    /// Called for the strings `"now"` and `"today"` only.
    fn now(&mut self) -> i64;

    /// Converts seconds since 1970-01-01 UTC to local time, like `localtime_r`.
    ///
    /// Called for the string `"today"` and for formatting in local time without an
    /// explicit offset. Return [`DatetimeError::LocalTime`] if the platform cannot
    /// convert the value.
    fn local_time(&mut self, seconds: i64) -> Result<LocalTime, DatetimeError>;

    /// Receives a warning at the moment NumPy would issue it. Return
    /// [`DatetimeError::Interrupted`] to abandon the operation, which is what
    /// NumPy does when the warning filters turn the warning into an exception.
    fn warn(&mut self, warning: DatetimeWarning) -> Result<(), DatetimeError>;
}

/// An [`Environment`] with a fixed clock and UTC offset that records warnings.
///
/// Useful in tests and for callers that check the warnings afterwards.
#[derive(Clone, PartialEq, Eq, Debug, Default)]
pub struct FixedEnvironment {
    /// The current time in seconds since 1970-01-01 UTC.
    pub now: i64,
    /// Local time minus UTC, in minutes.
    pub utc_offset_minutes: i32,
    /// Every warning received so far.
    pub warnings: Vec<DatetimeWarning>,
    /// Whether a warning aborts the operation.
    pub warnings_are_errors: bool,
}

impl FixedEnvironment {
    /// A clock that stands at `now`, in a time zone that is `utc_offset_minutes`
    /// ahead of UTC.
    pub const fn new(now: i64, utc_offset_minutes: i32) -> FixedEnvironment {
        FixedEnvironment {
            now,
            utc_offset_minutes,
            warnings: Vec::new(),
            warnings_are_errors: false,
        }
    }
}

impl Environment for FixedEnvironment {
    fn now(&mut self) -> i64 {
        self.now
    }

    fn local_time(&mut self, seconds: i64) -> Result<LocalTime, DatetimeError> {
        let minutes = seconds
            .div_euclid(60)
            .wrapping_add(i64::from(self.utc_offset_minutes));
        let date = crate::calendar::set_datetimestruct_days(minutes.div_euclid(24 * 60));
        let minute_of_day = minutes.rem_euclid(24 * 60) as i32;
        Ok(LocalTime {
            year: date.year,
            month: date.month,
            day: date.day,
            hour: minute_of_day / 60,
            minute: minute_of_day % 60,
        })
    }

    fn warn(&mut self, warning: DatetimeWarning) -> Result<(), DatetimeError> {
        self.warnings.push(warning);
        if self.warnings_are_errors {
            Err(DatetimeError::Interrupted)
        } else {
            Ok(())
        }
    }
}
