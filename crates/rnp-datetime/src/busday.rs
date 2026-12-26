//! Business days: `numpy.busday_offset`, `numpy.busday_count`, `numpy.is_busday` and
//! `numpy.busdaycalendar`.
//!
//! Ported from `_core/src/multiarray/datetime_busday.c` and
//! `_core/src/multiarray/datetime_busdaycal.c`.
//!
//! Dates are `datetime64[D]` values. Their arithmetic wraps around silently, as it does
//! in practice in C.

use crate::NAT;
use crate::calendar::days_to_month_number;
use crate::error::{DatetimeError, Result, c_string};
use crate::meta::{byte_at, is_c_space};

/// `NPY_BUSDAY_ROLL`: what [`BusdayCalendar::offset`] does with a date that is not a
/// business day.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default, Debug)]
#[repr(i32)]
pub enum Roll {
    /// Take the first business day after the date.
    Following = 0,
    /// Take the last business day before the date.
    Preceding = 1,
    /// Like `Following`, but `Preceding` if that would leave the month.
    ModifiedFollowing = 2,
    /// Like `Preceding`, but `Following` if that would leave the month.
    ModifiedPreceding = 3,
    /// Return NaT.
    Nat = 4,
    /// Fail.
    #[default]
    Raise = 5,
}

impl Roll {
    /// `PyArray_BusDayRollConverter`. As in C, anything after a NUL is ignored.
    pub fn from_bytes(text: &[u8]) -> Result<Roll> {
        let len = text.iter().position(|&c| c == 0).unwrap_or(text.len());
        Ok(match &text[..len] {
            b"forward" | b"following" => Roll::Following,
            b"backward" | b"preceding" => Roll::Preceding,
            b"modifiedfollowing" => Roll::ModifiedFollowing,
            b"modifiedpreceding" => Roll::ModifiedPreceding,
            b"nat" => Roll::Nat,
            b"raise" => Roll::Raise,
            _ => {
                return Err(DatetimeError::InvalidRoll {
                    string: c_string(text),
                });
            }
        })
    }
}

/// Which days of the week are business days, starting with Monday.
pub type Weekmask = [bool; 7];

/// Monday to Friday.
pub const DEFAULT_WEEKMASK: Weekmask = [true, true, true, true, true, false, false];

/// The string branch of `PyArray_WeekMaskConverter`: `"1111100"`, or a list of
/// abbreviated names like `"Mon Tue"` or `"SatSun"`.
pub fn weekmask_from_bytes(text: &[u8]) -> Result<Weekmask> {
    let mut mask = [false; 7];
    if text.len() == 7 && text.iter().all(|c| matches!(c, b'0' | b'1')) {
        for (day, &c) in mask.iter_mut().zip(text) {
            *day = c == b'1';
        }
        return Ok(mask);
    }

    let mut pos = 0;
    while pos < text.len() {
        while is_c_space(byte_at(text, pos)) {
            pos += 1;
        }
        if pos == text.len() {
            break;
        }
        let day = match text.get(pos..pos + 3) {
            Some(b"Mon") => 0,
            Some(b"Tue") => 1,
            Some(b"Wed") => 2,
            Some(b"Thu") => 3,
            Some(b"Fri") => 4,
            Some(b"Sat") => 5,
            Some(b"Sun") => 6,
            _ => {
                return Err(DatetimeError::InvalidWeekmaskString {
                    string: c_string(text),
                });
            }
        };
        mask[day] = true;
        pos += 3;
    }
    Ok(mask)
}

/// The sequence branch of `PyArray_WeekMaskConverter`, given the truth values of the
/// items.
///
/// For an array with other than one dimension, raise [`DatetimeError::WeekmaskLength`];
/// for something that is neither a string nor a sequence,
/// [`DatetimeError::WeekmaskObject`].
pub fn weekmask_from_bools(items: &[bool]) -> Result<Weekmask> {
    items.try_into().map_err(|_| DatetimeError::WeekmaskLength)
}

/// `get_day_of_week`: 0 for Monday to 6 for Sunday. 1970-01-05 was a Monday.
#[inline]
pub const fn day_of_week(date: i64) -> usize {
    date.wrapping_sub(4).rem_euclid(7) as usize
}

/// `NpyBusDayCalendar`: a weekmask and a normalised list of holidays.
#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct BusdayCalendar {
    weekmask: Weekmask,
    /// How many days of the weekmask are set.
    busdays_in_weekmask: i64,
    /// Sorted, without duplicates, NaT, and days that the weekmask excludes already.
    holidays: Vec<i64>,
}

impl Default for BusdayCalendar {
    /// `busdaycalendar_new`: Monday to Friday without holidays.
    fn default() -> BusdayCalendar {
        BusdayCalendar::from_parts(DEFAULT_WEEKMASK, Vec::new())
    }
}

/// A date while it is moved from day to day.
#[derive(Clone, Copy)]
struct Cursor {
    date: i64,
    day_of_week: usize,
}

impl Cursor {
    fn new(date: i64) -> Cursor {
        Cursor {
            date,
            day_of_week: day_of_week(date),
        }
    }

    // The day of the week is counted separately, as in C, which matters if the date
    // wraps around.

    #[inline(always)]
    fn forward(&mut self) {
        self.date = self.date.wrapping_add(1);
        self.day_of_week = if self.day_of_week == 6 {
            0
        } else {
            self.day_of_week + 1
        };
    }

    #[inline(always)]
    fn backward(&mut self) {
        self.date = self.date.wrapping_sub(1);
        self.day_of_week = if self.day_of_week == 0 {
            6
        } else {
            self.day_of_week - 1
        };
    }
}

/// `find_earliest_holiday_on_or_after`, as an index.
fn earliest_on_or_after(holidays: &[i64], date: i64) -> usize {
    holidays.partition_point(|&holiday| holiday < date)
}

/// `find_earliest_holiday_after`, as an index.
fn earliest_after(holidays: &[i64], date: i64) -> usize {
    holidays.partition_point(|&holiday| holiday <= date)
}

impl BusdayCalendar {
    /// `busdaycalendar_init`: fails if the weekmask is empty.
    ///
    /// `holidays` can be in any order; see [`BusdayCalendar::from_parts`].
    pub fn new(weekmask: Weekmask, holidays: Vec<i64>) -> Result<BusdayCalendar> {
        let calendar = BusdayCalendar::from_parts(weekmask, holidays);
        if calendar.busdays_in_weekmask == 0 {
            return Err(DatetimeError::BusdaycalendarEmptyWeekmask);
        }
        Ok(calendar)
    }

    /// The calendar for the `weekmask` and `holidays` arguments of the array functions,
    /// which complain about an empty weekmask only when they start to calculate. The
    /// holidays are normalised with `normalize_holidays_list`.
    pub fn from_parts(weekmask: Weekmask, mut holidays: Vec<i64>) -> BusdayCalendar {
        holidays.sort_unstable();
        holidays.dedup();
        holidays.retain(|&date| date != NAT && weekmask[day_of_week(date)]);
        BusdayCalendar {
            weekmask,
            busdays_in_weekmask: weekmask.iter().map(|&day| i64::from(day)).sum(),
            holidays,
        }
    }

    /// Which days of the week are business days, starting with Monday.
    pub const fn weekmask(&self) -> &Weekmask {
        &self.weekmask
    }

    /// The holidays, sorted, without duplicates, NaT, and days that are not business days
    /// anyway.
    pub fn holidays(&self) -> &[i64] {
        &self.holidays
    }

    /// Fails if there is no business day. The array functions check this before anything
    /// else, even for empty arrays.
    pub const fn check(&self) -> Result<()> {
        if self.busdays_in_weekmask == 0 {
            return Err(DatetimeError::BusdayEmptyWeekmask);
        }
        Ok(())
    }

    /// Whether the cursor is on a business day.
    #[inline(always)]
    fn is_open(&self, cursor: Cursor, holidays: &[i64]) -> bool {
        self.weekmask[cursor.day_of_week] && holidays.binary_search(&cursor.date).is_err()
    }

    fn roll_forward(&self, mut cursor: Cursor) -> Cursor {
        loop {
            cursor.forward();
            if self.is_open(cursor, &self.holidays) {
                return cursor;
            }
        }
    }

    fn roll_backward(&self, mut cursor: Cursor) -> Cursor {
        loop {
            cursor.backward();
            if self.is_open(cursor, &self.holidays) {
                return cursor;
            }
        }
    }

    /// `apply_business_day_roll`. The weekmask must not be empty. Returns `None` for NaT.
    fn roll(&self, date: i64, roll: Roll) -> Result<Option<Cursor>> {
        if date == NAT {
            return match roll {
                Roll::Raise => Err(DatetimeError::BusdayNat),
                _ => Ok(None),
            };
        }
        let start = Cursor::new(date);
        if self.is_open(start, &self.holidays) {
            return Ok(Some(start));
        }
        let leaves_month =
            |cursor: Cursor| days_to_month_number(date) != days_to_month_number(cursor.date);
        let rolled = match roll {
            Roll::Following => self.roll_forward(start),
            Roll::Preceding => self.roll_backward(start),
            Roll::ModifiedFollowing => {
                let rolled = self.roll_forward(start);
                if leaves_month(rolled) {
                    self.roll_backward(start)
                } else {
                    rolled
                }
            }
            Roll::ModifiedPreceding => {
                let rolled = self.roll_backward(start);
                if leaves_month(rolled) {
                    self.roll_forward(start)
                } else {
                    rolled
                }
            }
            Roll::Nat => return Ok(None),
            Roll::Raise => return Err(DatetimeError::BusdayNotBusinessDay),
        };
        // Rolling past the last date wraps around to NaT.
        Ok(Some(rolled).filter(|cursor| cursor.date != NAT))
    }

    /// `apply_business_day_offset`: rolls a date to a business day and moves it by
    /// `offset` business days.
    pub fn offset(&self, date: i64, offset: i64, roll: Roll) -> Result<i64> {
        self.check()?;
        self.offset_unchecked(date, offset, roll)
    }

    /// The weekmask must not be empty.
    fn offset_unchecked(&self, date: i64, mut offset: i64, roll: Roll) -> Result<i64> {
        let Some(mut cursor) = self.roll(date, roll)? else {
            return Ok(NAT);
        };
        let holidays = &self.holidays[..];
        // As many whole weeks as possible.
        let weeks = offset / self.busdays_in_weekmask;
        if offset > 0 {
            let holidays = &holidays[earliest_on_or_after(holidays, cursor.date)..];
            cursor.date = cursor.date.wrapping_add(weeks.wrapping_mul(7));
            offset %= self.busdays_in_weekmask;
            // Every holiday on the way takes one more day.
            let (crossed, holidays) = holidays.split_at(earliest_after(holidays, cursor.date));
            offset += crossed.len() as i64;
            while offset > 0 {
                cursor.forward();
                if self.is_open(cursor, holidays) {
                    offset -= 1;
                }
            }
        } else if offset < 0 {
            let holidays = &holidays[..earliest_after(holidays, cursor.date)];
            cursor.date = cursor.date.wrapping_add(weeks.wrapping_mul(7));
            offset %= self.busdays_in_weekmask;
            let (holidays, crossed) =
                holidays.split_at(earliest_on_or_after(holidays, cursor.date));
            offset -= crossed.len() as i64;
            while offset < 0 {
                cursor.backward();
                if self.is_open(cursor, holidays) {
                    offset += 1;
                }
            }
        }
        Ok(cursor.date)
    }

    /// `apply_business_day_count`: the number of business days from `begin` (inclusive)
    /// to `end` (exclusive). If `end` is before `begin`, this is negative, and `begin` is
    /// still inclusive.
    pub fn count(&self, begin: i64, end: i64) -> Result<i64> {
        self.check()?;
        self.count_unchecked(begin, end)
    }

    /// The weekmask must not be empty.
    fn count_unchecked(&self, begin: i64, end: i64) -> Result<i64> {
        if begin == NAT || end == NAT {
            return Err(DatetimeError::BusdayCountNat);
        }
        if begin == end {
            return Ok(0);
        }
        let swapped = begin > end;
        let (mut begin, end) = if swapped {
            // The end date is still the exclusive one.
            (end.wrapping_add(1), begin.wrapping_add(1))
        } else {
            (begin, end)
        };

        let holidays = &self.holidays[earliest_on_or_after(&self.holidays, begin)..];
        let mut count = -(earliest_on_or_after(holidays, end) as i64);

        let whole_weeks = end.wrapping_sub(begin) / 7;
        count = count.wrapping_add(whole_weeks.wrapping_mul(self.busdays_in_weekmask));
        begin = begin.wrapping_add(whole_weeks.wrapping_mul(7));

        if begin < end {
            let mut days = end.wrapping_sub(begin) as u64;
            // If the distance did not fit into 64 bits, C may be left with 2^64 days to
            // count one by one. The result is the same without waiting for it.
            if days >= 7 {
                let more_weeks = (days / 7) as i64;
                count = count.wrapping_add(more_weeks.wrapping_mul(self.busdays_in_weekmask));
                days %= 7;
            }
            let mut day = day_of_week(begin);
            for _ in 0..days {
                count = count.wrapping_add(i64::from(self.weekmask[day]));
                day = if day == 6 { 0 } else { day + 1 };
            }
        }
        Ok(if swapped { count.wrapping_neg() } else { count })
    }

    /// The element operation of `is_business_day`: whether a date is a business day. NaT
    /// is not.
    pub fn is_busday(&self, date: i64) -> Result<bool> {
        self.check()?;
        Ok(self.is_busday_unchecked(date))
    }

    fn is_busday_unchecked(&self, date: i64) -> bool {
        date != NAT && self.is_open(Cursor::new(date), &self.holidays)
    }

    /// The loop of `business_day_offset`, over dates, offsets (`int64`) and resulting
    /// dates, with the strides in bytes. Stops at the first error; the elements before it
    /// have been written.
    ///
    /// # Safety
    ///
    /// Every pointer must have `count` aligned elements of eight bytes, valid for reading
    /// and, for the last one, writing.
    pub unsafe fn offset_strided(
        &self,
        roll: Roll,
        [dates, offsets, out]: [*mut u8; 3],
        strides: [isize; 3],
        count: usize,
    ) -> Result<()> {
        self.check()?;
        for index in 0..count as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let date = dates.offset(index * strides[0]).cast::<i64>().read();
                let offset = offsets.offset(index * strides[1]).cast::<i64>().read();
                let result = self.offset_unchecked(date, offset, roll)?;
                out.offset(index * strides[2]).cast::<i64>().write(result);
            }
        }
        Ok(())
    }

    /// The loop of `business_day_count`, over begin dates, end dates and counts
    /// (`int64`). See [`BusdayCalendar::offset_strided`].
    ///
    /// # Safety
    ///
    /// See [`BusdayCalendar::offset_strided`].
    pub unsafe fn count_strided(
        &self,
        [begins, ends, out]: [*mut u8; 3],
        strides: [isize; 3],
        count: usize,
    ) -> Result<()> {
        self.check()?;
        for index in 0..count as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let begin = begins.offset(index * strides[0]).cast::<i64>().read();
                let end = ends.offset(index * strides[1]).cast::<i64>().read();
                let result = self.count_unchecked(begin, end)?;
                out.offset(index * strides[2]).cast::<i64>().write(result);
            }
        }
        Ok(())
    }

    /// The loop of `is_business_day`, over dates and results (`bool`, one byte). It can
    /// fail only before the first element.
    ///
    /// # Safety
    ///
    /// See [`BusdayCalendar::offset_strided`]; the elements of the last pointer have one
    /// byte.
    pub unsafe fn is_busday_strided(
        &self,
        [dates, out]: [*mut u8; 2],
        strides: [isize; 2],
        count: usize,
    ) -> Result<()> {
        self.check()?;
        for index in 0..count as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let date = dates.offset(index * strides[0]).cast::<i64>().read();
                let result = self.is_busday_unchecked(date);
                out.offset(index * strides[1]).write(u8::from(result));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 2011-07-04, a Monday.
    const MONDAY: i64 = 15_159;

    fn holidays(days: &[i64]) -> BusdayCalendar {
        BusdayCalendar::new(DEFAULT_WEEKMASK, days.to_vec()).unwrap()
    }

    #[test]
    fn days_of_the_week() {
        assert_eq!(day_of_week(4), 0);
        assert_eq!(day_of_week(3), 6);
        assert_eq!(day_of_week(-3), 0);
        assert_eq!(day_of_week(MONDAY), 0);
    }

    #[test]
    fn weekmask_strings() {
        let mask = |text: &str| {
            weekmask_from_bytes(text.as_bytes())
                .map(|mask| {
                    mask.iter()
                        .map(|&day| if day { '1' } else { '0' })
                        .collect()
                })
                .map_err(|error| error.to_string())
        };
        assert_eq!(mask("1111100"), Ok("1111100".to_owned()));
        assert_eq!(mask("SatSun"), Ok("0000011".to_owned()));
        assert_eq!(mask("  Mon\tThu Fri\n"), Ok("1001100".to_owned()));
        assert_eq!(mask("Mon Mon"), Ok("1000000".to_owned()));
        assert_eq!(mask(""), Ok("0000000".to_owned()));
        for bad in ["mon", "Mo", "Mon T", "1111102", "111110", "M\0n", "Mon,Tue"] {
            assert_eq!(
                mask(bad),
                Err(format!(
                    "Invalid business day weekmask string \"{}\"",
                    bad.split('\0').next().unwrap()
                ))
            );
        }
        assert_eq!(
            weekmask_from_bools(&[true; 6]),
            Err(DatetimeError::WeekmaskLength)
        );
    }

    #[test]
    fn roll_names() {
        assert_eq!(Roll::from_bytes(b"forward"), Ok(Roll::Following));
        assert_eq!(Roll::from_bytes(b"backward"), Ok(Roll::Preceding));
        assert_eq!(Roll::from_bytes(b"nat\0nonsense"), Ok(Roll::Nat));
        assert_eq!(
            Roll::from_bytes(b"Raise").unwrap_err().to_string(),
            "Invalid business day roll parameter \"Raise\""
        );
    }

    #[test]
    fn holidays_are_normalised() {
        let calendar = holidays(&[MONDAY + 1, NAT, MONDAY + 5, MONDAY, MONDAY + 1]);
        assert_eq!(calendar.holidays(), [MONDAY, MONDAY + 1]);
    }

    #[test]
    fn rolling() {
        // 2010-10-31 was a Sunday, 2010-10-30 a Saturday.
        let sunday = 14_913;
        let calendar = BusdayCalendar::default();
        let roll = |roll| calendar.offset(sunday, 0, roll);
        assert_eq!(roll(Roll::Following), Ok(sunday + 1));
        assert_eq!(roll(Roll::Preceding), Ok(sunday - 2));
        assert_eq!(roll(Roll::ModifiedFollowing), Ok(sunday - 2));
        assert_eq!(roll(Roll::ModifiedPreceding), Ok(sunday - 2));
        assert_eq!(roll(Roll::Nat), Ok(NAT));
        assert_eq!(roll(Roll::Raise), Err(DatetimeError::BusdayNotBusinessDay));
        assert_eq!(
            calendar.offset(NAT, 1, Roll::Raise),
            Err(DatetimeError::BusdayNat)
        );
        assert_eq!(calendar.offset(NAT, 1, Roll::Following), Ok(NAT));
        // 2010-08-01 was a Sunday, too.
        assert_eq!(
            calendar.offset(14_822, 0, Roll::ModifiedPreceding),
            Ok(14_823)
        );
    }

    /// Every method against counting day by day.
    #[test]
    fn agrees_with_counting() {
        let masks = [
            DEFAULT_WEEKMASK,
            [false, false, true, false, false, false, false],
            [true; 7],
            [false, true, false, true, true, false, true],
        ];
        for (index, mask) in masks.into_iter().enumerate() {
            let days: Vec<i64> = (0..40).map(|n| (n * n * 7 + n) % 211 - 100).collect();
            let calendar = BusdayCalendar::new(mask, days.clone()).unwrap();
            let open = |date: i64| mask[day_of_week(date)] && !days.contains(&date);
            for date in -120..120 {
                assert_eq!(calendar.is_busday(date), Ok(open(date)));
                let mut expected = date;
                while !open(expected) {
                    expected += 1;
                }
                for offset in 0..20 {
                    assert_eq!(
                        calendar.offset(date, offset, Roll::Following),
                        Ok(expected),
                        "mask {index}, {date} + {offset}"
                    );
                    expected += 1;
                    while !open(expected) {
                        expected += 1;
                    }
                }
                let mut expected = date;
                while !open(expected) {
                    expected -= 1;
                }
                for offset in 0..20 {
                    assert_eq!(
                        calendar.offset(date, -offset, Roll::Preceding),
                        Ok(expected),
                        "mask {index}, {date} - {offset}"
                    );
                    expected -= 1;
                    while !open(expected) {
                        expected -= 1;
                    }
                }
                for end in [-111, -7, 0, 1, 2, 90] {
                    let expected = if end >= date {
                        (date..end).filter(|&date| open(date)).count() as i64
                    } else {
                        -((end + 1..=date).filter(|&date| open(date)).count() as i64)
                    };
                    assert_eq!(calendar.count(date, end), Ok(expected), "{date} to {end}");
                }
            }
        }
    }

    #[test]
    fn empty_weekmask() {
        assert_eq!(
            BusdayCalendar::new([false; 7], vec![]),
            Err(DatetimeError::BusdaycalendarEmptyWeekmask)
        );
        let calendar = BusdayCalendar::from_parts([false; 7], vec![MONDAY]);
        assert_eq!(calendar.holidays(), []);
        let error = DatetimeError::BusdayEmptyWeekmask;
        assert_eq!(calendar.is_busday(0), Err(error.clone()));
        assert_eq!(calendar.count(0, NAT), Err(error.clone()));
        assert_eq!(calendar.offset(0, 1, Roll::Following), Err(error.clone()));
        let null = core::ptr::null_mut();
        // SAFETY: there are no elements.
        assert_eq!(
            unsafe { calendar.count_strided([null; 3], [0; 3], 0) },
            Err(error)
        );
    }

    #[test]
    fn nat() {
        let calendar = BusdayCalendar::new([true; 7], vec![]).unwrap();
        assert_eq!(calendar.is_busday(NAT), Ok(false));
        assert_eq!(
            calendar.count(NAT, 0).unwrap_err().to_string(),
            "Cannot compute a business day count with a NaT (not-a-time) date"
        );
    }

    #[test]
    fn strided_loops_stop_at_errors() {
        let calendar = BusdayCalendar::default();
        let mut dates = [MONDAY, MONDAY + 1, MONDAY + 5, MONDAY];
        let mut one = 1i64;
        let mut out = [0i64; 4];
        let args = [
            dates.as_mut_ptr().cast(),
            (&raw mut one).cast(),
            out.as_mut_ptr().cast(),
        ];
        // SAFETY: there are four elements, and the offset is the same for all.
        let result = unsafe { calendar.offset_strided(Roll::Raise, args, [8, 0, 8], 4) };
        assert_eq!(result, Err(DatetimeError::BusdayNotBusinessDay));
        assert_eq!(out, [MONDAY + 1, MONDAY + 2, 0, 0]);

        let mut out = [7u8; 4];
        let args = [dates.as_mut_ptr().cast(), out.as_mut_ptr()];
        // SAFETY: as above.
        unsafe { calendar.is_busday_strided(args, [8, 1], 4) }.unwrap();
        assert_eq!(out, [1, 1, 0, 1]);

        let mut ends = [MONDAY + 7; 4];
        let mut out = [0i64; 4];
        let args = [
            dates.as_mut_ptr().cast(),
            ends.as_mut_ptr().cast(),
            out.as_mut_ptr().cast(),
        ];
        // SAFETY: as above.
        unsafe { calendar.count_strided(args, [8; 3], 4) }.unwrap();
        assert_eq!(out, [5, 4, 0, 5]);
    }

    #[test]
    fn enormous_distances_terminate() {
        let calendar = BusdayCalendar::default();
        for (begin, end) in [
            (i64::MIN + 1, i64::MAX),
            (i64::MAX, i64::MIN + 1),
            (i64::MIN + 5, i64::MAX - 1),
            (i64::MAX - 3, i64::MIN + 3),
        ] {
            assert!(calendar.count(begin, end).is_ok());
        }
        for roll in [Roll::Following, Roll::Preceding] {
            for date in [i64::MIN + 1, i64::MAX] {
                for offset in [i64::MIN, i64::MAX, -1, 0, 1] {
                    assert!(calendar.offset(date, offset, roll).is_ok());
                }
            }
        }
    }
}
