//! Datetime units and casting rules.
//!
//! Ported from `NPY_DATETIMEUNIT` (`include/numpy/ndarraytypes.h`), the unit
//! tables at the top of `_core/src/multiarray/datetime.c`,
//! `parse_datetime_unit_from_string`, and `npy_casting_to_string`
//! (`_core/src/multiarray/convert_datatype.c`).

use core::fmt;

/// The base unit of a `datetime64` or `timedelta64`, numbered like
/// `NPY_DATETIMEUNIT`.
///
/// The derived ordering is NumPy's: a *greater* unit is a *finer* one, and
/// [`Generic`](DatetimeUnit::Generic) sorts after everything. The number 3
/// belonged to business days, which NumPy removed in 1.7; it stays unused.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub enum DatetimeUnit {
    /// Years, `Y`.
    Year = 0,
    /// Months, `M`.
    Month = 1,
    /// Weeks, `W`.
    Week = 2,
    /// Days, `D`.
    Day = 4,
    /// Hours, `h`.
    Hour = 5,
    /// Minutes, `m`.
    Minute = 6,
    /// Seconds, `s`.
    Second = 7,
    /// Milliseconds, `ms`.
    Millisecond = 8,
    /// Microseconds, `us`.
    Microsecond = 9,
    /// Nanoseconds, `ns`.
    Nanosecond = 10,
    /// Picoseconds, `ps`.
    Picosecond = 11,
    /// Femtoseconds, `fs`.
    Femtosecond = 12,
    /// Attoseconds, `as`.
    Attosecond = 13,
    /// No unit: adopts the unit of whatever it is combined with.
    Generic = 14,
}

/// `NPY_DATETIME_NUMUNITS`: one more than the largest unit number.
pub const DATETIME_NUMUNITS: usize = 15;

/// `_datetime_strings`, indexed by unit number, including the unused slot.
pub const DATETIME_STRINGS: [&str; DATETIME_NUMUNITS] = [
    "Y",
    "M",
    "W",
    "<invalid>",
    "D",
    "h",
    "m",
    "s",
    "ms",
    "us",
    "ns",
    "ps",
    "fs",
    "as",
    "generic",
];

/// `_datetime_verbose_strings` (`scalartypes.c.src`), used by `str(timedelta64)`.
pub const DATETIME_VERBOSE_STRINGS: [&str; DATETIME_NUMUNITS] = [
    "years",
    "months",
    "weeks",
    "<invalid>",
    "days",
    "hours",
    "minutes",
    "seconds",
    "milliseconds",
    "microseconds",
    "nanoseconds",
    "picoseconds",
    "femtoseconds",
    "attoseconds",
    "generic time units",
];

impl DatetimeUnit {
    /// Every unit, from years to generic.
    pub const ALL: [DatetimeUnit; 14] = [
        DatetimeUnit::Year,
        DatetimeUnit::Month,
        DatetimeUnit::Week,
        DatetimeUnit::Day,
        DatetimeUnit::Hour,
        DatetimeUnit::Minute,
        DatetimeUnit::Second,
        DatetimeUnit::Millisecond,
        DatetimeUnit::Microsecond,
        DatetimeUnit::Nanosecond,
        DatetimeUnit::Picosecond,
        DatetimeUnit::Femtosecond,
        DatetimeUnit::Attosecond,
        DatetimeUnit::Generic,
    ];

    /// The `NPY_DATETIMEUNIT` value.
    #[inline]
    pub const fn raw(self) -> i32 {
        self as i32
    }

    /// Converts an `NPY_DATETIMEUNIT` value. `NPY_FR_ERROR` (-1), the removed
    /// business day unit (3) and anything out of range give `None`.
    pub const fn from_raw(raw: i32) -> Option<DatetimeUnit> {
        Some(match raw {
            0 => DatetimeUnit::Year,
            1 => DatetimeUnit::Month,
            2 => DatetimeUnit::Week,
            4 => DatetimeUnit::Day,
            5 => DatetimeUnit::Hour,
            6 => DatetimeUnit::Minute,
            7 => DatetimeUnit::Second,
            8 => DatetimeUnit::Millisecond,
            9 => DatetimeUnit::Microsecond,
            10 => DatetimeUnit::Nanosecond,
            11 => DatetimeUnit::Picosecond,
            12 => DatetimeUnit::Femtosecond,
            13 => DatetimeUnit::Attosecond,
            14 => DatetimeUnit::Generic,
            _ => return None,
        })
    }

    /// The short name, for example `"us"`, or `"generic"`.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        DATETIME_STRINGS[self as usize]
    }

    /// The plural English name `str(timedelta64)` prints.
    #[inline]
    pub const fn verbose_name(self) -> &'static str {
        DATETIME_VERBOSE_STRINGS[self as usize]
    }

    /// The matching rules of `parse_datetime_unit_from_string`: short names,
    /// `"μs"` as an alias of `"us"`, and `"generic"`. Case matters.
    ///
    /// [`parse_datetime_unit_from_string`](crate::meta::parse_datetime_unit_from_string)
    /// is the variant that reports NumPy's error.
    pub const fn from_bytes(text: &[u8]) -> Option<DatetimeUnit> {
        Some(match text {
            b"Y" => DatetimeUnit::Year,
            b"M" => DatetimeUnit::Month,
            b"W" => DatetimeUnit::Week,
            b"D" => DatetimeUnit::Day,
            b"h" => DatetimeUnit::Hour,
            b"m" => DatetimeUnit::Minute,
            b"s" => DatetimeUnit::Second,
            b"ms" => DatetimeUnit::Millisecond,
            // The second spelling is a UTF-8 encoded Greek small letter mu.
            b"us" | b"\xce\xbcs" => DatetimeUnit::Microsecond,
            b"ns" => DatetimeUnit::Nanosecond,
            b"ps" => DatetimeUnit::Picosecond,
            b"fs" => DatetimeUnit::Femtosecond,
            b"as" => DatetimeUnit::Attosecond,
            b"generic" => DatetimeUnit::Generic,
            _ => return None,
        })
    }
}

impl fmt::Display for DatetimeUnit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// `NPY_CASTING`, including the combinations with `NPY_SAME_VALUE_CASTING_FLAG`.
#[repr(i32)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Casting {
    /// `'no'`.
    No = 0,
    /// `'equiv'`.
    Equiv = 1,
    /// `'safe'`.
    Safe = 2,
    /// `'same_kind'`.
    SameKind = 3,
    /// `'unsafe'`.
    Unsafe = 4,
    /// `'no'` with the same-value flag.
    NoSameValue = 64,
    /// `'equiv'` with the same-value flag.
    EquivSameValue = 65,
    /// `'safe'` with the same-value flag.
    SafeSameValue = 66,
    /// `'same_kind'` with the same-value flag.
    SameKindSameValue = 67,
    /// `'same_value'`: unsafe casting with the same-value flag.
    SameValue = 68,
}

/// `NPY_SAME_VALUE_CASTING_FLAG`.
pub const SAME_VALUE_CASTING_FLAG: i32 = 64;

impl Casting {
    /// The `NPY_CASTING` value.
    #[inline]
    pub const fn raw(self) -> i32 {
        self as i32
    }

    /// Converts an `NPY_CASTING` value.
    pub const fn from_raw(raw: i32) -> Option<Casting> {
        Some(match raw {
            0 => Casting::No,
            1 => Casting::Equiv,
            2 => Casting::Safe,
            3 => Casting::SameKind,
            4 => Casting::Unsafe,
            64 => Casting::NoSameValue,
            65 => Casting::EquivSameValue,
            66 => Casting::SafeSameValue,
            67 => Casting::SameKindSameValue,
            68 => Casting::SameValue,
            _ => return None,
        })
    }

    /// Whether `NPY_SAME_VALUE_CASTING_FLAG` is set.
    #[inline]
    pub const fn has_same_value_flag(self) -> bool {
        self as i32 & SAME_VALUE_CASTING_FLAG != 0
    }

    /// `npy_casting_to_string`: the rule as NumPy's messages show it. The quotes
    /// are part of the text.
    pub const fn quoted_name(self) -> &'static str {
        match self {
            Casting::No => "'no'",
            Casting::Equiv => "'equiv'",
            Casting::Safe => "'safe'",
            Casting::SameKind => "'same_kind'",
            Casting::Unsafe => "'unsafe'",
            Casting::NoSameValue => "'no and same_value'",
            Casting::EquivSameValue => "'equiv and same_value'",
            Casting::SafeSameValue => "'safe and same_value'",
            Casting::SameKindSameValue => "'same_kind and same_value'",
            Casting::SameValue => "'same_value'",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unit_numbers_round_trip() {
        for unit in DatetimeUnit::ALL {
            assert_eq!(DatetimeUnit::from_raw(unit.raw()), Some(unit));
            assert_eq!(
                DatetimeUnit::from_bytes(unit.as_str().as_bytes()),
                Some(unit)
            );
        }
        for raw in [-1, 3, 15, i32::MIN, i32::MAX] {
            assert_eq!(DatetimeUnit::from_raw(raw), None);
        }
    }

    #[test]
    fn unit_aliases_and_rejects() {
        assert_eq!(
            DatetimeUnit::from_bytes("μs".as_bytes()),
            Some(DatetimeUnit::Microsecond)
        );
        // MICRO SIGN (U+00B5) is a different character and is not accepted.
        for bad in [
            "",
            "y",
            "d",
            "H",
            "S",
            "Ms",
            "\u{b5}s",
            "YY",
            "Generic",
            "s\0",
        ] {
            assert_eq!(DatetimeUnit::from_bytes(bad.as_bytes()), None, "{bad:?}");
        }
    }

    #[test]
    fn casting_numbers_round_trip() {
        for raw in 0..80 {
            if let Some(casting) = Casting::from_raw(raw) {
                assert_eq!(casting.raw(), raw);
                assert_eq!(casting.has_same_value_flag(), raw >= 64);
            }
        }
        assert_eq!(Casting::SameValue.quoted_name(), "'same_value'");
    }
}
