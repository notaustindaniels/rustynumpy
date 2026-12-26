//! What datetime strings need to know about the world: the time for `"now"` and
//! `"today"`, the local time zone, and where warnings about time zones go.

use crate::datetime::env::{Environment, LocalTime};
use crate::datetime::error::{DatetimeError, DatetimeWarning, WarningClass};
use crate::error::{Error, Result};
use crate::warn::{WarningKind, warn};

/// The clock and time zone of the operating system, and the warnings of the host.
#[derive(Default)]
pub struct HostEnvironment {
    /// What the host turned a warning into.
    pending: Option<Error>,
}

impl HostEnvironment {
    /// The outcome of an operation that used this environment.
    #[inline]
    pub fn finish<T, E: Into<Error>>(&mut self, result: std::result::Result<T, E>) -> Result<T> {
        result.map_err(|error| match self.pending.take() {
            Some(pending) => pending,
            None => error.into(),
        })
    }
}

impl Environment for HostEnvironment {
    fn now(&mut self) -> i64 {
        // SAFETY: a null argument is allowed.
        unsafe { libc::time(std::ptr::null_mut()) }
    }

    /// `get_localtime`
    fn local_time(&mut self, seconds: i64) -> std::result::Result<LocalTime, DatetimeError> {
        // SAFETY: plain data, for which zeros are valid.
        let mut tm: libc::tm = unsafe { std::mem::zeroed() };
        #[cfg(not(windows))]
        // SAFETY: both pointers are valid.
        let (function, done) = (
            "localtime_r",
            !unsafe { libc::localtime_r(&seconds, &mut tm) }.is_null(),
        );
        #[cfg(windows)]
        // SAFETY: both pointers are valid.
        let (function, done) = (
            "localtime_s",
            unsafe { libc::localtime_s(&mut tm, &seconds) } == 0,
        );
        if !done {
            return Err(DatetimeError::LocalTime { function });
        }
        Ok(LocalTime {
            year: i64::from(tm.tm_year) + 1900,
            month: tm.tm_mon + 1,
            day: tm.tm_mday,
            hour: tm.tm_hour,
            minute: tm.tm_min,
        })
    }

    fn warn(&mut self, warning: DatetimeWarning) -> std::result::Result<(), DatetimeError> {
        let kind = match warning.category() {
            WarningClass::UserWarning => WarningKind::User,
            WarningClass::DeprecationWarning => WarningKind::Deprecation,
        };
        warn(kind, warning.message()).map_err(|error| {
            self.pending = Some(error);
            DatetimeError::Interrupted
        })
    }
}
