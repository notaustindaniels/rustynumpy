//! Business day arithmetic (`multiarray/datetime_busday.c`, `datetime_busdaycal.c`).
//!
//! Dates are `datetime64[D]` values: days since 1970-01-01, a Thursday.

use std::str::FromStr;

use super::calendar::text::{at, is_space, shown};
use super::calendar::{NAT, days_to_month_number};
use crate::bail;
use crate::error::{Error, Result};

/// What to do with a date that is not a business day (`roll=`).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, Default)]
pub enum BusDayRoll {
    /// Take the next business day.
    Following,
    /// Take the previous business day.
    Preceding,
    /// Take the next business day unless it is in another month, else the previous one.
    ModifiedFollowing,
    /// Take the previous business day unless it is in another month, else the next one.
    ModifiedPreceding,
    /// Give not-a-time.
    Nat,
    /// Raise `ValueError`.
    #[default]
    Raise,
}

impl BusDayRoll {
    /// Parse NumPy's names; `forward` and `backward` are synonyms of `following` and
    /// `preceding`.
    pub fn parse(name: &[u8]) -> Result<BusDayRoll> {
        // NumPy compares C strings, so a NUL ends the name.
        let name = shown(name);
        Ok(match name.as_ref() {
            "forward" | "following" => BusDayRoll::Following,
            "backward" | "preceding" => BusDayRoll::Preceding,
            "modifiedfollowing" => BusDayRoll::ModifiedFollowing,
            "modifiedpreceding" => BusDayRoll::ModifiedPreceding,
            "nat" => BusDayRoll::Nat,
            "raise" => BusDayRoll::Raise,
            _ => bail!(Value, "Invalid business day roll parameter \"{name}\""),
        })
    }
}

impl FromStr for BusDayRoll {
    type Err = Error;
    fn from_str(name: &str) -> Result<Self> {
        BusDayRoll::parse(name.as_bytes())
    }
}

/// Which days of the week, starting with Monday, are business days.
pub type WeekMask = [bool; 7];

/// Monday to Friday.
pub const DEFAULT_WEEKMASK: WeekMask = [true, true, true, true, true, false, false];

/// Parse a week mask string: seven digits like `1111100`, or day names like `Mon Tue Wed`
/// or `SatSun`.
pub fn parse_weekmask(text: &[u8]) -> Result<WeekMask> {
    if text.len() == 7 && text.iter().all(|c| matches!(c, b'0' | b'1')) {
        return Ok(std::array::from_fn(|i| text[i] == b'1'));
    }
    const NAMES: [&[u8; 3]; 7] = [b"Mon", b"Tue", b"Wed", b"Thu", b"Fri", b"Sat", b"Sun"];
    let mut mask = [false; 7];
    let mut i = 0;
    while i < text.len() {
        while is_space(at(text, i)) {
            i += 1;
        }
        if i == text.len() {
            break;
        }
        let day = text.get(i..i + 3).and_then(|name| NAMES.iter().position(|n| name == *n));
        let Some(day) = day else {
            bail!(Value, "Invalid business day weekmask string \"{}\"", shown(text));
        };
        mask[day] = true;
        i += 3;
    }
    Ok(mask)
}

/// A week mask from the truth values of a sequence such as `[1, 1, 1, 1, 1, 0, 0]`.
pub fn weekmask_from_slice(days: &[bool]) -> Result<WeekMask> {
    match days.try_into() {
        Ok(mask) => Ok(mask),
        Err(_) => bail!(Value, "A business day weekmask array must have length 7"),
    }
}

/// A date and its day of the week, Monday being 0. Walks update both, because the week
/// day of a date that has wrapped around does not follow from its number.
#[derive(Clone, Copy)]
struct Day {
    date: i64,
    weekday: usize,
}

impl Day {
    #[inline]
    fn new(date: i64) -> Day {
        Day { date, weekday: date.wrapping_sub(4).rem_euclid(7) as usize }
    }

    #[inline]
    fn next(self, step: Step) -> Day {
        match step {
            Step::Forward => Day {
                date: self.date.wrapping_add(1),
                weekday: if self.weekday == 6 { 0 } else { self.weekday + 1 },
            },
            Step::Backward => Day {
                date: self.date.wrapping_sub(1),
                weekday: if self.weekday == 0 { 6 } else { self.weekday - 1 },
            },
        }
    }
}

/// Sort holidays and remove not-a-time, duplicates and days the week mask excludes anyway.
pub fn normalize_holidays(holidays: &mut Vec<i64>, weekmask: &WeekMask) {
    holidays.retain(|&date| date != NAT && weekmask[Day::new(date).weekday]);
    holidays.sort_unstable();
    holidays.dedup();
}

/// A week mask and the holidays that fall on its business days (`np.busdaycalendar`).
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct BusDayCalendar {
    weekmask: WeekMask,
    busdays_in_weekmask: i64,
    /// Business days among the first 0 to 13 days of two weeks.
    before: [u8; 14],
    holidays: Vec<i64>,
}

impl Default for BusDayCalendar {
    /// Monday to Friday without holidays.
    fn default() -> Self {
        BusDayCalendar::from_parts(DEFAULT_WEEKMASK, Vec::new())
    }
}

/// The direction of a walk through the calendar.
#[derive(Clone, Copy, PartialEq)]
enum Step {
    Forward,
    Backward,
}

impl BusDayCalendar {
    /// The constructor of `np.busdaycalendar`: a week without business days is a
    /// `ValueError`. Holidays may come in any order, with duplicates.
    pub fn new(weekmask: WeekMask, holidays: Vec<i64>) -> Result<BusDayCalendar> {
        let calendar = BusDayCalendar::from_parts(weekmask, holidays);
        if calendar.busdays_in_weekmask == 0 {
            bail!(Value, "Cannot construct a numpy.busdaycal with a weekmask of all zeros");
        }
        Ok(calendar)
    }

    /// The calendar of the `weekmask=` and `holidays=` arguments of `np.busday_offset`,
    /// `np.busday_count` and `np.is_busday`. These only check the mask when they start
    /// computing; see [`check_weekmask`](Self::check_weekmask).
    pub fn from_parts(weekmask: WeekMask, mut holidays: Vec<i64>) -> BusDayCalendar {
        normalize_holidays(&mut holidays, &weekmask);
        let busdays_in_weekmask = weekmask.iter().filter(|&&b| b).count() as i64;
        let mut before = [0; 14];
        for day in 1..14 {
            before[day] = before[day - 1] + u8::from(weekmask[(day - 1) % 7]);
        }
        BusDayCalendar { weekmask, busdays_in_weekmask, before, holidays }
    }

    /// The days of the week that can be business days.
    pub fn weekmask(&self) -> &WeekMask {
        &self.weekmask
    }

    /// Business days per week, not considering holidays.
    pub fn busdays_in_weekmask(&self) -> usize {
        self.busdays_in_weekmask as usize
    }

    /// The normalised holidays: sorted, unique, and business days otherwise.
    pub fn holidays(&self) -> &[i64] {
        &self.holidays
    }

    /// Fails if no day of the week is a business day. The array functions check this once,
    /// even for empty input.
    #[inline]
    pub fn check_weekmask(&self) -> Result<()> {
        if self.busdays_in_weekmask == 0 {
            bail!(Value, "the business day weekmask must have at least one valid business day");
        }
        Ok(())
    }

    /// Is this a business day (`np.is_busday`)? Not-a-time is not.
    #[inline]
    pub fn is_business_day(&self, date: i64) -> bool {
        (date != NAT) & self.is_open(Day::new(date), &self.holidays)
    }

    #[inline]
    fn is_open(&self, day: Day, holidays: &[i64]) -> bool {
        let open = self.weekmask[day.weekday];
        // Without holidays there is nothing to guess for the processor.
        if holidays.is_empty() { open } else { open && holidays.binary_search(&day.date).is_err() }
    }

    /// Walk from `day` until `count` business days have been passed. The week must have a
    /// business day.
    #[inline]
    fn walk(&self, mut day: Day, step: Step, mut count: i64, holidays: &[i64]) -> Day {
        while count > 0 {
            day = day.next(step);
            count -= i64::from(self.is_open(day, holidays));
        }
        day
    }

    /// The business day `roll` chooses for a date, or nothing for not-a-time.
    #[inline]
    fn rolled(&self, date: i64, roll: BusDayRoll) -> Result<Option<Day>> {
        self.check_weekmask()?;
        if date == NAT {
            if roll == BusDayRoll::Raise {
                bail!(Value, "NaT input in busday_offset");
            }
            return Ok(None);
        }
        let start = Day::new(date);
        if self.is_open(start, &self.holidays) {
            return Ok(Some(start));
        }
        let nearest = |step| self.walk(start, step, 1, &self.holidays);
        let modified = |first, second| {
            let day = nearest(first);
            if days_to_month_number(day.date) == days_to_month_number(date) {
                day
            } else {
                nearest(second)
            }
        };
        let day = match roll {
            BusDayRoll::Following => nearest(Step::Forward),
            BusDayRoll::Preceding => nearest(Step::Backward),
            BusDayRoll::ModifiedFollowing => modified(Step::Forward, Step::Backward),
            BusDayRoll::ModifiedPreceding => modified(Step::Backward, Step::Forward),
            BusDayRoll::Nat => return Ok(None),
            BusDayRoll::Raise => bail!(Value, "Non-business day date in busday_offset"),
        };
        // Rolling back from the first dates can end at the number of not-a-time.
        Ok(Some(day).filter(|day| day.date != NAT))
    }

    /// Move a date that is not a business day to one (`apply_business_day_roll`).
    pub fn roll(&self, date: i64, roll: BusDayRoll) -> Result<i64> {
        Ok(self.rolled(date, roll)?.map_or(NAT, |day| day.date))
    }

    /// Roll a date to a business day, then move by `offset` business days
    /// (`np.busday_offset`). Dates out of range wrap, as in NumPy.
    #[inline]
    pub fn offset(&self, date: i64, offset: i64, roll: BusDayRoll) -> Result<i64> {
        let Some(start) = self.rolled(date, roll)? else {
            return Ok(NAT);
        };
        // Jump whole weeks, then make up for the holidays passed on the way.
        let weeks = offset / self.busdays_in_weekmask;
        let rest = (offset % self.busdays_in_weekmask).abs();
        let landed = Day { date: start.date.wrapping_add(weeks.wrapping_mul(7)), ..start };
        let day = if offset > 0 {
            let ahead = &self.holidays[self.holidays.partition_point(|&h| h < start.date)..];
            let (passed, ahead) = ahead.split_at(ahead.partition_point(|&h| h <= landed.date));
            self.walk(landed, Step::Forward, rest + passed.len() as i64, ahead)
        } else {
            let behind = &self.holidays[..self.holidays.partition_point(|&h| h <= start.date)];
            let (behind, passed) = behind.split_at(behind.partition_point(|&h| h < landed.date));
            self.walk(landed, Step::Backward, rest + passed.len() as i64, behind)
        };
        Ok(day.date)
    }

    /// Number of business days from `begin` up to but not including `end`
    /// (`np.busday_count`), negative if `end` is before `begin`.
    #[inline]
    pub fn count(&self, begin: i64, end: i64) -> Result<i64> {
        self.check_weekmask()?;
        if begin == NAT || end == NAT {
            bail!(Value, "Cannot compute a business day count with a NaT (not-a-time) date");
        }
        if begin == end {
            return Ok(0);
        }
        if begin > end {
            // Not including `end` means both limits are one day later than after a swap.
            let count = self.count_forward(end.wrapping_add(1), begin.wrapping_add(1));
            return Ok(count.wrapping_neg());
        }
        Ok(self.count_forward(begin, end))
    }

    fn count_forward(&self, begin: i64, end: i64) -> i64 {
        let inside = &self.holidays[self.holidays.partition_point(|&h| h < begin)..];
        let holidays = inside.partition_point(|&h| h < end) as i64;
        if begin > end {
            // `end` was the last date there is and has wrapped.
            return end.wrapping_sub(begin) / 7 * self.busdays_in_weekmask;
        }
        // NumPy practically never returns if the distance exceeds 63 bits.
        let days = end.abs_diff(begin);
        let whole_weeks = (days / 7) as i64;
        let first = Day::new(begin.wrapping_add(whole_weeks.wrapping_mul(7))).weekday;
        let partial_week = self.before[first + (days % 7) as usize] - self.before[first];
        whole_weeks
            .wrapping_mul(self.busdays_in_weekmask)
            .wrapping_add(i64::from(partial_week) - holidays)
    }
}
