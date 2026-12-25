//! Errors and warnings of the datetime machinery.
//!
//! NumPy raises these with `PyErr_SetString`/`PyErr_Format` all over
//! `datetime.c`, `datetime_strings.c`, `datetime_busday.c`,
//! `datetime_busdaycal.c`, `_datetime.h` and `loops.c.src`. Here each of them is a
//! variant of [`DatetimeError`]; its [`Display`](std::fmt::Display) output is the
//! exact message and [`DatetimeError::exception`] the Python class to raise.

use core::fmt;

use crate::meta::DatetimeMetaData;
use crate::unit::{Casting, DatetimeUnit};

/// Shorthand for results carrying a [`DatetimeError`].
pub type Result<T> = core::result::Result<T, DatetimeError>;

/// The Python exception class NumPy raises for a [`DatetimeError`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ExceptionClass {
    /// `TypeError`
    TypeError,
    /// `ValueError`
    ValueError,
    /// `OverflowError`
    OverflowError,
    /// `RuntimeError`
    RuntimeError,
    /// `OSError`
    OSError,
    /// `UnicodeEncodeError`, whose arguments are listed on
    /// [`DatetimeError::UnicodeEncode`].
    UnicodeEncodeError,
    /// `UnicodeDecodeError`, whose arguments are listed on
    /// [`DatetimeError::UnicodeDecode`].
    UnicodeDecodeError,
    /// The caller's own [`Environment::warn`](crate::env::Environment::warn) turned
    /// a warning into an exception. That exception is the one to propagate.
    Pending,
}

impl ExceptionClass {
    /// The Python name of the class.
    pub const fn name(self) -> &'static str {
        match self {
            ExceptionClass::TypeError => "TypeError",
            ExceptionClass::ValueError => "ValueError",
            ExceptionClass::OverflowError => "OverflowError",
            ExceptionClass::RuntimeError => "RuntimeError",
            ExceptionClass::OSError => "OSError",
            ExceptionClass::UnicodeEncodeError => "UnicodeEncodeError",
            ExceptionClass::UnicodeDecodeError => "UnicodeDecodeError",
            ExceptionClass::Pending => "<pending>",
        }
    }
}

/// A field of a datetime string that can be out of range.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum StringField {
    /// Month, 1 to 12.
    Month,
    /// Day, 1 to the length of the month.
    Day,
    /// Hours, 0 to 23.
    Hours,
    /// Minutes, 0 to 59.
    Minutes,
    /// Seconds, 0 to 59.
    Seconds,
    /// Hours of the UTC offset, 0 to 23.
    TimezoneHours,
    /// Minutes of the UTC offset, 0 to 59.
    TimezoneMinutes,
}

impl StringField {
    const fn phrase(self) -> &'static str {
        match self {
            StringField::Month => "Month",
            StringField::Day => "Day",
            StringField::Hours => "Hours",
            StringField::Minutes => "Minutes",
            StringField::Seconds => "Seconds",
            StringField::TimezoneHours => "Timezone hours offset",
            StringField::TimezoneMinutes => "Timezone minutes offset",
        }
    }
}

/// Which of the two time types a conversion was for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum TimeKind {
    /// `datetime64`, type character `M`.
    Datetime,
    /// `timedelta64`, type character `m`.
    Timedelta,
}

impl TimeKind {
    /// `"datetime64"` or `"timedelta64"`.
    pub const fn type_name(self) -> &'static str {
        match self {
            TimeKind::Datetime => "datetime64",
            TimeKind::Timedelta => "timedelta64",
        }
    }

    /// The type character, `'M'` or `'m'`.
    pub const fn type_char(self) -> char {
        match self {
            TimeKind::Datetime => 'M',
            TimeKind::Timedelta => 'm',
        }
    }
}

/// The checked `int64` operations of the ufunc loops.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CheckedOp {
    /// `DATETIME_Mm_M_add`
    DatetimeAddTimedelta,
    /// `DATETIME_mM_M_add`
    TimedeltaAddDatetime,
    /// `TIMEDELTA_mm_m_add`
    TimedeltaAddTimedelta,
    /// `DATETIME_Mm_M_subtract`
    DatetimeSubtractTimedelta,
    /// `DATETIME_MM_m_subtract`
    DatetimeSubtractDatetime,
    /// `TIMEDELTA_mm_m_subtract`
    TimedeltaSubtractTimedelta,
    /// `TIMEDELTA_mq_m_multiply`
    TimedeltaMultiplyInt64,
    /// `TIMEDELTA_qm_m_multiply`
    Int64MultiplyTimedelta,
}

impl CheckedOp {
    const fn phrase(self) -> &'static str {
        match self {
            CheckedOp::DatetimeAddTimedelta => "datetime64 + timedelta64 addition",
            CheckedOp::TimedeltaAddDatetime => "timedelta64 + datetime64 addition",
            CheckedOp::TimedeltaAddTimedelta => "timedelta64 + timedelta64 addition",
            CheckedOp::DatetimeSubtractTimedelta => "datetime64 - timedelta64 subtraction",
            CheckedOp::DatetimeSubtractDatetime => "datetime64 - datetime64 subtraction",
            CheckedOp::TimedeltaSubtractTimedelta => "timedelta64 - timedelta64 subtraction",
            CheckedOp::TimedeltaMultiplyInt64 => "timedelta64 * int64 multiplication",
            CheckedOp::Int64MultiplyTimedelta => "int64 * timedelta64 multiplication",
        }
    }
}

/// The object whose metadata could not be cast, as named by NumPy's message.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CastSource {
    /// A NumPy scalar or zero-dimensional array. NumPy says "timedelta64" for
    /// datetimes, too.
    NumpyScalar,
    /// `datetime.date`
    PyDate,
    /// `datetime.datetime`
    PyDatetime,
    /// `datetime.timedelta`
    PyTimedelta,
}

impl CastSource {
    const fn phrase(self) -> &'static str {
        match self {
            CastSource::NumpyScalar => "NumPy timedelta64 scalar",
            CastSource::PyDate => "datetime.date object",
            CastSource::PyDatetime => "datetime.datetime object",
            CastSource::PyTimedelta => "datetime.timedelta object",
        }
    }
}

/// The three business day functions, for messages that name them.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BusdayFunction {
    /// `numpy.busday_offset`
    BusdayOffset,
    /// `numpy.busday_count`
    BusdayCount,
    /// `numpy.is_busday`
    IsBusday,
}

impl BusdayFunction {
    /// The Python name of the function.
    pub const fn name(self) -> &'static str {
        match self {
            BusdayFunction::BusdayOffset => "busday_offset",
            BusdayFunction::BusdayCount => "busday_count",
            BusdayFunction::IsBusday => "is_busday",
        }
    }
}

/// Everything that can go wrong in this crate.
///
/// Strings taken from user input are stored the way NumPy prints them: cut at the
/// first NUL and decoded as UTF-8 with replacement characters.
#[derive(Clone, PartialEq, Eq, Debug)]
#[non_exhaustive]
pub enum DatetimeError {
    // ---- metadata -------------------------------------------------------------
    /// The metadata string is malformed. NumPy leaves out the position in some
    /// cases.
    InvalidMetadataString {
        /// The whole string.
        metastr: String,
        /// Byte offset of the problem.
        position: Option<usize>,
    },
    /// Unknown unit in a string that is not a bracketed metadata string.
    InvalidUnit {
        /// The text from the unit to the end of the string.
        unit: String,
    },
    /// Unknown unit inside a bracketed metadata string.
    InvalidUnitInMetastr {
        /// The whole string.
        metastr: String,
    },
    /// The type string does not start with `M8`, `m8`, `datetime64` or
    /// `timedelta64`.
    InvalidTypestr {
        /// The whole string.
        typestr: String,
    },
    /// A divisor was given for generic units.
    GenericDivisor,
    /// The divisor does not divide any finer unit.
    InvalidDivisor {
        /// The divisor.
        divisor: i32,
        /// The bracketed string it came from, if any.
        metastr: Option<String>,
    },
    /// The metadata object is no tuple; carries its `repr`.
    MetadataNotTuple {
        /// `repr()` of the object.
        repr: String,
    },
    /// The metadata tuple does not have two to four items.
    MetadataTupleSize,
    /// The multiplier or divisor in a metadata tuple is not positive.
    MetadataTupleValues,
    /// A `(unit, num, event)` tuple.
    MetadataTupleEvent,
    /// A `(unit, num, den, event)` tuple whose event is not `None`.
    MetadataTupleEventNotNone,
    /// The metadata is neither a string nor a tuple.
    InvalidMetadataObject,
    /// The unit number is out of range (only possible with raw metadata from
    /// outside this crate).
    CorruptMetadata,
    /// As [`CorruptMetadata`](Self::CorruptMetadata), found while splitting a value
    /// into fields.
    CorruptBaseUnit(TimeKind),
    /// As [`CorruptMetadata`](Self::CorruptMetadata), found while combining fields
    /// into a value.
    CorruptUnitValue,
    /// Metadata was requested from a type that is neither datetime nor timedelta.
    NotATimeType,

    // ---- unit conversion ------------------------------------------------------
    /// Conversion from specific to generic units.
    SpecificToGeneric,
    /// The conversion factor between two units does not fit.
    ConversionFactorOverflow {
        /// The coarser unit.
        coarse: DatetimeUnit,
        /// The finer unit.
        fine: DatetimeUnit,
    },
    /// Years or months cannot be combined with other units of a timedelta.
    NonlinearUnits {
        /// First operand.
        meta1: DatetimeMetaData,
        /// Second operand.
        meta2: DatetimeMetaData,
    },
    /// The common metadata of two types does not fit.
    CommonDivisorOverflow {
        /// First operand.
        meta1: DatetimeMetaData,
        /// Second operand.
        meta2: DatetimeMetaData,
    },
    /// A scalar cannot be cast to the requested metadata under the casting rule.
    MetadataCast {
        /// What was to be cast.
        object: CastSource,
        /// Its metadata.
        src: DatetimeMetaData,
        /// The requested metadata.
        dst: DatetimeMetaData,
        /// The rule.
        casting: Casting,
    },
    /// A value other than NaT has generic units.
    GenericValue,
    /// A value other than NaT was to be created with generic units.
    GenericCreation,
    /// A value does not fit into the target unit.
    UnitOverflow(TimeKind),
    /// A Python integer does not fit into 64 bits.
    IntegerTooLarge,

    // ---- strings --------------------------------------------------------------
    /// The datetime string is malformed.
    ParseError {
        /// The whole string.
        string: String,
        /// Byte offset of the problem.
        position: usize,
    },
    /// A field of the datetime string is out of range.
    FieldOutOfRange {
        /// The field.
        field: StringField,
        /// The whole string.
        string: String,
    },
    /// The precision of the string cannot be cast to the requested unit.
    ParseUnitCast {
        /// The whole string.
        string: String,
        /// The requested unit.
        unit: DatetimeUnit,
        /// The rule.
        casting: Casting,
    },
    /// The platform could not convert to local time. Carries the C function name.
    LocalTime {
        /// Name of the failing function, `localtime_r` on POSIX systems.
        function: &'static str,
    },
    /// A date in local time was requested without unsafe casting.
    LocalDateString,
    /// The value has more precision than the requested string.
    StringPrecision {
        /// The unit requested for the string.
        base: DatetimeUnit,
        /// The precision of the value.
        data: DatetimeUnit,
    },
    /// The output buffer is too short.
    StringTooShort {
        /// Its length.
        length: usize,
    },
    /// `datetime_as_string` was called with something other than datetimes.
    NotDatetimeInput,
    /// `datetime_as_string` cannot produce the unit under the casting rule.
    StringUnitCast {
        /// The unit requested for the string.
        unit: DatetimeUnit,
        /// The unit of the array.
        data: DatetimeUnit,
        /// The rule.
        casting: Casting,
    },
    /// `datetime_as_string` got an unknown timezone name.
    UnsupportedTimezone {
        /// The name.
        string: String,
    },
    /// A string cannot be encoded, because it contains characters outside ASCII or
    /// lone surrogates.
    ///
    /// Raise `UnicodeEncodeError(encoding, object, start, end, reason)`, where `object`
    /// is the array element.
    UnicodeEncode {
        /// `"ascii"` or `"utf-8"`.
        encoding: &'static str,
        /// Index of the element in the loop.
        element: usize,
        /// First offending character.
        start: usize,
        /// One past the last character of the offending run.
        end: usize,
        /// The first offending code point.
        code_point: u32,
        /// `"ordinal not in range(128)"` or `"surrogates not allowed"`.
        reason: &'static str,
    },
    /// A byte string is not valid UTF-8.
    ///
    /// Raise `UnicodeDecodeError("utf-8", object, start, end, reason)`, where `object`
    /// is the array element.
    UnicodeDecode {
        /// Index of the element in the loop.
        element: usize,
        /// First offending byte.
        start: usize,
        /// One past the last byte of the offending sequence.
        end: usize,
        /// The first offending byte.
        byte: u8,
        /// One of the reasons Python gives, for example `"invalid start byte"`.
        reason: &'static str,
    },

    // ---- Python objects -------------------------------------------------------
    /// The fields of a `datetime.date` are out of range.
    InvalidDate {
        /// Year.
        year: i64,
        /// Month.
        month: i32,
        /// Day.
        day: i32,
    },
    /// The time fields of a `datetime.datetime` are out of range.
    InvalidTime {
        /// Hour.
        hour: i32,
        /// Minute.
        minute: i32,
        /// Second.
        second: i32,
        /// Microsecond.
        microsecond: i32,
    },
    /// An integer was to be converted to a datetime without a unit.
    IntegerNeedsUnit,
    /// The object cannot be converted.
    UnconvertibleObject(TimeKind),
    /// Generic timedeltas cannot be hashed.
    UnhashableGeneric,

    // ---- arange ---------------------------------------------------------------
    /// `arange` without a stop value.
    ArangeMissingStop,
    /// `arange` with a datetime step.
    ArangeDatetimeStep,
    /// `arange` with a dtype that is neither datetime nor timedelta.
    ArangeDtype,
    /// A datetime `arange` without start.
    ArangeMissingStart,
    /// `arange` over NaT.
    ArangeNat,
    /// `arange` with step zero.
    ArangeZeroStep,

    // ---- business days --------------------------------------------------------
    /// NaT with `roll="raise"`.
    BusdayNat,
    /// A date that is no business day with `roll="raise"`.
    BusdayNotBusinessDay,
    /// NaT in `busday_count`.
    BusdayCountNat,
    /// The weekmask has no business day.
    BusdayEmptyWeekmask,
    /// The weekmask of a `busdaycalendar` has no business day.
    BusdaycalendarEmptyWeekmask,
    /// Malformed weekmask string.
    InvalidWeekmaskString {
        /// The string.
        string: String,
    },
    /// The weekmask sequence does not have seven items.
    WeekmaskLength,
    /// The weekmask sequence holds something other than 0 and 1.
    WeekmaskValues,
    /// The weekmask is neither a string nor a sequence.
    WeekmaskObject,
    /// The holidays cannot be cast to `datetime64[D]` safely.
    HolidaysUnsafe,
    /// The holidays are not one-dimensional.
    HolidaysDimension,
    /// Both a calendar and a weekmask or holidays were given.
    BusdayCalendarConflict(BusdayFunction),
    /// The `out` argument is no array.
    BusdayOutNotArray,
    /// Unknown roll mode.
    InvalidRoll {
        /// The string.
        string: String,
    },

    // ---- ufuncs ---------------------------------------------------------------
    /// The result of an addition, subtraction or multiplication does not fit into
    /// 64 bits, or would be mistaken for NaT.
    ArithmeticOverflow(CheckedOp),
    /// `isnat` was called with another type.
    IsNatType,

    // ---- control --------------------------------------------------------------
    /// The [`Environment`](crate::env::Environment) asked to stop after a warning.
    Interrupted,
}

impl DatetimeError {
    /// The Python exception class NumPy raises.
    pub const fn exception(&self) -> ExceptionClass {
        use DatetimeError as E;
        match self {
            E::InvalidMetadataString { .. }
            | E::InvalidUnit { .. }
            | E::InvalidUnitInMetastr { .. }
            | E::InvalidTypestr { .. }
            | E::MetadataNotTuple { .. }
            | E::MetadataTupleSize
            | E::MetadataTupleValues
            | E::InvalidMetadataObject
            | E::NotATimeType
            | E::NonlinearUnits { .. }
            | E::MetadataCast { .. }
            | E::ParseUnitCast { .. }
            | E::LocalDateString
            | E::StringPrecision { .. }
            | E::NotDatetimeInput
            | E::StringUnitCast { .. }
            | E::IsNatType => ExceptionClass::TypeError,
            E::GenericDivisor
            | E::InvalidDivisor { .. }
            | E::MetadataTupleEvent
            | E::MetadataTupleEventNotNone
            | E::CorruptUnitValue
            | E::SpecificToGeneric
            | E::GenericValue
            | E::GenericCreation
            | E::ParseError { .. }
            | E::FieldOutOfRange { .. }
            | E::UnsupportedTimezone { .. }
            | E::InvalidDate { .. }
            | E::InvalidTime { .. }
            | E::IntegerNeedsUnit
            | E::UnconvertibleObject(_)
            | E::UnhashableGeneric
            | E::ArangeMissingStop
            | E::ArangeDatetimeStep
            | E::ArangeDtype
            | E::ArangeMissingStart
            | E::ArangeNat
            | E::ArangeZeroStep
            | E::BusdayNat
            | E::BusdayNotBusinessDay
            | E::BusdayCountNat
            | E::BusdayEmptyWeekmask
            | E::BusdaycalendarEmptyWeekmask
            | E::InvalidWeekmaskString { .. }
            | E::WeekmaskLength
            | E::WeekmaskValues
            | E::WeekmaskObject
            | E::HolidaysUnsafe
            | E::HolidaysDimension
            | E::BusdayCalendarConflict(_)
            | E::BusdayOutNotArray
            | E::InvalidRoll { .. } => ExceptionClass::ValueError,
            E::ConversionFactorOverflow { .. }
            | E::CommonDivisorOverflow { .. }
            | E::UnitOverflow(_)
            | E::IntegerTooLarge
            | E::ArithmeticOverflow(_) => ExceptionClass::OverflowError,
            E::CorruptMetadata | E::CorruptBaseUnit(_) | E::StringTooShort { .. } => {
                ExceptionClass::RuntimeError
            }
            E::LocalTime { .. } => ExceptionClass::OSError,
            E::UnicodeEncode { .. } => ExceptionClass::UnicodeEncodeError,
            E::UnicodeDecode { .. } => ExceptionClass::UnicodeDecodeError,
            E::Interrupted => ExceptionClass::Pending,
        }
    }
}

impl fmt::Display for DatetimeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        use DatetimeError as E;
        match self {
            E::InvalidMetadataString { metastr, position } => {
                write!(f, "Invalid datetime metadata string \"{metastr}\"")?;
                match position {
                    Some(position) => write!(f, " at position {position}"),
                    None => Ok(()),
                }
            }
            E::InvalidUnit { unit } => {
                write!(f, "Invalid datetime unit \"{unit}\" in metadata")
            }
            E::InvalidUnitInMetastr { metastr } => {
                write!(f, "Invalid datetime unit in metadata string \"{metastr}\"")
            }
            E::InvalidTypestr { typestr } => {
                write!(f, "Invalid datetime typestr \"{typestr}\"")
            }
            E::GenericDivisor => f.write_str("Can't use 'den' divisor with generic units"),
            E::InvalidDivisor { divisor, metastr } => {
                write!(
                    f,
                    "divisor ({divisor}) is not a multiple of a lower-unit in datetime metadata"
                )?;
                match metastr {
                    Some(metastr) => write!(f, " \"{metastr}\""),
                    None => Ok(()),
                }
            }
            E::MetadataNotTuple { repr } => write!(
                f,
                "Require tuple for tuple to NumPy datetime metadata conversion, not {repr}"
            ),
            E::MetadataTupleSize => f.write_str(
                "Require tuple of size 2 to 4 for tuple to NumPy datetime metadata conversion",
            ),
            E::MetadataTupleValues => f.write_str(
                "Invalid tuple values for tuple to NumPy datetime metadata conversion",
            ),
            E::MetadataTupleEvent => f.write_str("Use (unit, num) with no event"),
            E::MetadataTupleEventNotNone => f.write_str(
                "When passing a 4-tuple as (unit, num, den, event), the event argument must be None",
            ),
            E::InvalidMetadataObject => {
                f.write_str("Invalid object for specifying NumPy datetime metadata")
            }
            E::CorruptMetadata => f.write_str("NumPy datetime metadata is corrupted"),
            E::CorruptBaseUnit(kind) => write!(
                f,
                "NumPy {} metadata is corrupted with invalid base unit",
                match kind {
                    TimeKind::Datetime => "datetime",
                    TimeKind::Timedelta => "timedelta",
                }
            ),
            E::CorruptUnitValue => {
                f.write_str("NumPy datetime metadata with corrupt unit value")
            }
            E::NotATimeType => {
                f.write_str("cannot get datetime metadata from non-datetime type")
            }
            E::SpecificToGeneric => f.write_str(
                "Cannot convert from specific units to generic units in NumPy datetimes or timedeltas",
            ),
            E::ConversionFactorOverflow { coarse, fine } => write!(
                f,
                "Integer overflow while computing the conversion factor between NumPy datetime \
                 units {coarse} and {fine}"
            ),
            E::NonlinearUnits { meta1, meta2 } => write!(
                f,
                "Cannot get a common metadata divisor for Numpy datetime metadata {meta1} and \
                 {meta2} because they have incompatible nonlinear base time units."
            ),
            E::CommonDivisorOverflow { meta1, meta2 } => write!(
                f,
                "Integer overflow getting a common metadata divisor for NumPy datetime metadata \
                 {meta1} and {meta2}."
            ),
            E::MetadataCast {
                object,
                src,
                dst,
                casting,
            } => write!(
                f,
                "Cannot cast {} from metadata {src} to {dst} according to the rule {}",
                object.phrase(),
                casting.quoted_name()
            ),
            E::GenericValue => f.write_str(
                "Cannot convert a NumPy datetime value other than NaT with generic units",
            ),
            E::GenericCreation => {
                f.write_str("Cannot create a NumPy datetime other than NaT with generic units")
            }
            E::UnitOverflow(kind) => write!(
                f,
                "Overflow when converting between {} units",
                kind.type_name()
            ),
            E::IntegerTooLarge => f.write_str("int too big to convert"),
            E::ParseError { string, position } => write!(
                f,
                "Error parsing datetime string \"{string}\" at position {position}"
            ),
            E::FieldOutOfRange { field, string } => write!(
                f,
                "{} out of range in datetime string \"{string}\"",
                field.phrase()
            ),
            E::ParseUnitCast {
                string,
                unit,
                casting,
            } => write!(
                f,
                "Cannot parse \"{string}\" as unit '{unit}' using casting rule {}",
                casting.quoted_name()
            ),
            E::LocalTime { function } => write!(
                f,
                "Failed to use '{function}' to convert to a local time"
            ),
            E::LocalDateString => f.write_str(
                "Cannot create a local timezone-based date string from a NumPy datetime without \
                 forcing 'unsafe' casting",
            ),
            E::StringPrecision { base, data } => write!(
                f,
                "Cannot create a string with unit precision '{base}' from the NumPy datetime, \
                 which has data at unit precision '{data}', requires 'unsafe' or 'same_kind' casting"
            ),
            E::StringTooShort { length } => write!(
                f,
                "The string provided for NumPy ISO datetime formatting was too short, with length \
                 {length}"
            ),
            E::NotDatetimeInput => f.write_str("input must have type NumPy datetime"),
            E::StringUnitCast {
                unit,
                data,
                casting,
            } => write!(
                f,
                "Cannot create a datetime string as units '{unit}' from a NumPy datetime with \
                 units '{data}' according to the rule {}",
                casting.quoted_name()
            ),
            E::UnsupportedTimezone { string } => {
                write!(f, "Unsupported timezone input string \"{string}\"")
            }
            E::UnicodeEncode {
                encoding,
                start,
                end,
                code_point,
                reason,
                ..
            } => {
                if end - start == 1 {
                    write!(f, "'{encoding}' codec can't encode character '")?;
                    match code_point {
                        0..=0xff => write!(f, "\\x{code_point:02x}")?,
                        0x100..=0xffff => write!(f, "\\u{code_point:04x}")?,
                        _ => write!(f, "\\U{code_point:08x}")?,
                    }
                    write!(f, "' in position {start}: {reason}")
                } else {
                    write!(
                        f,
                        "'{encoding}' codec can't encode characters in position {start}-{}: {reason}",
                        end - 1
                    )
                }
            }
            E::UnicodeDecode {
                start,
                end,
                byte,
                reason,
                ..
            } => {
                if end - start == 1 {
                    write!(
                        f,
                        "'utf-8' codec can't decode byte 0x{byte:02x} in position {start}: {reason}"
                    )
                } else {
                    write!(
                        f,
                        "'utf-8' codec can't decode bytes in position {start}-{}: {reason}",
                        end - 1
                    )
                }
            }
            E::InvalidDate { year, month, day } => write!(
                f,
                "Invalid date ({year},{month},{day}) when converting to NumPy datetime"
            ),
            E::InvalidTime {
                hour,
                minute,
                second,
                microsecond,
            } => write!(
                f,
                "Invalid time ({hour},{minute},{second},{microsecond}) when converting to NumPy \
                 datetime"
            ),
            E::IntegerNeedsUnit => f.write_str(
                "Converting an integer to a NumPy datetime requires a specified unit",
            ),
            E::UnconvertibleObject(kind) => write!(
                f,
                "Could not convert object to NumPy {}",
                match kind {
                    TimeKind::Datetime => "datetime",
                    TimeKind::Timedelta => "timedelta",
                }
            ),
            E::UnhashableGeneric => f.write_str("Can't hash generic timedelta64"),
            E::ArangeMissingStop => f.write_str("arange needs at least a stopping value"),
            E::ArangeDatetimeStep => f.write_str("cannot use a datetime as a step in arange"),
            E::ArangeDtype => f.write_str("datetime_arange was given a non-datetime dtype"),
            E::ArangeMissingStart => f.write_str(
                "arange requires both a start and a stop for NumPy datetime64 ranges",
            ),
            E::ArangeNat => {
                f.write_str("arange: cannot use NaT (not-a-time) datetime values")
            }
            E::ArangeZeroStep => f.write_str("arange: step cannot be zero"),
            E::BusdayNat => f.write_str("NaT input in busday_offset"),
            E::BusdayNotBusinessDay => f.write_str("Non-business day date in busday_offset"),
            E::BusdayCountNat => f.write_str(
                "Cannot compute a business day count with a NaT (not-a-time) date",
            ),
            E::BusdayEmptyWeekmask => f.write_str(
                "the business day weekmask must have at least one valid business day",
            ),
            E::BusdaycalendarEmptyWeekmask => {
                f.write_str("Cannot construct a numpy.busdaycal with a weekmask of all zeros")
            }
            E::InvalidWeekmaskString { string } => {
                write!(f, "Invalid business day weekmask string \"{string}\"")
            }
            E::WeekmaskLength => {
                f.write_str("A business day weekmask array must have length 7")
            }
            E::WeekmaskValues => {
                f.write_str("A business day weekmask array must have all 1's and 0's")
            }
            E::WeekmaskObject => {
                f.write_str("Couldn't convert object into a business day weekmask")
            }
            E::HolidaysUnsafe => f.write_str(
                "Cannot safely convert provided holidays input into an array of dates",
            ),
            E::HolidaysDimension => {
                f.write_str("holidays must be a provided as a one-dimensional array")
            }
            E::BusdayCalendarConflict(function) => write!(
                f,
                "Cannot supply both the weekmask/holidays and the busdaycal parameters to {}()",
                function.name()
            ),
            // All three functions name busday_offset here.
            E::BusdayOutNotArray => {
                f.write_str("busday_offset: must provide a NumPy array for 'out'")
            }
            E::InvalidRoll { string } => {
                write!(f, "Invalid business day roll parameter \"{string}\"")
            }
            E::ArithmeticOverflow(op) => write!(f, "Overflow in {}", op.phrase()),
            E::IsNatType => f.write_str(
                "ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.",
            ),
            E::Interrupted => f.write_str("a warning was turned into an exception"),
        }
    }
}

impl std::error::Error for DatetimeError {}

/// The Python warning category of a [`DatetimeWarning`].
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum WarningClass {
    /// `UserWarning`
    UserWarning,
    /// `DeprecationWarning`
    DeprecationWarning,
}

impl WarningClass {
    /// The Python name of the class.
    pub const fn name(self) -> &'static str {
        match self {
            WarningClass::UserWarning => "UserWarning",
            WarningClass::DeprecationWarning => "DeprecationWarning",
        }
    }
}

/// The warnings NumPy's datetime code issues. This crate hands them to
/// [`Environment::warn`](crate::env::Environment::warn).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum DatetimeWarning {
    /// A string or a Python datetime carries a time zone.
    Timezone,
    /// Something was converted to generic units.
    GenericUnit,
    /// The shorter text used by the scalar constructors called without a value.
    GenericUnitConstructor,
    /// A pickled dtype has event metadata from before NumPy 1.7.
    PickledEvent,
}

impl DatetimeWarning {
    /// The warning category.
    pub const fn category(self) -> WarningClass {
        match self {
            DatetimeWarning::Timezone | DatetimeWarning::PickledEvent => WarningClass::UserWarning,
            DatetimeWarning::GenericUnit | DatetimeWarning::GenericUnitConstructor => {
                WarningClass::DeprecationWarning
            }
        }
    }

    /// The exact text.
    pub const fn message(self) -> &'static str {
        match self {
            DatetimeWarning::Timezone => {
                "no explicit representation of timezones available for np.datetime64"
            }
            DatetimeWarning::GenericUnit => {
                "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in \
                 the future. This includes implicit conversion of bare integers (e.g. `+ 1`). \
                 Please use a specific unit instead."
            }
            DatetimeWarning::GenericUnitConstructor => {
                "The 'generic' unit for NumPy timedelta is deprecated, and will raise an error in \
                 the future. Please use a specific unit instead."
            }
            DatetimeWarning::PickledEvent => {
                "Loaded pickle file contains non-default event data for a datetime type, which has \
                 been ignored since 1.7"
            }
        }
    }
}

impl fmt::Display for DatetimeWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.message())
    }
}

/// Renders bytes the way `PyErr_Format`'s `%s` does: up to the first NUL, decoded
/// as UTF-8 with replacement characters.
pub(crate) fn c_string(bytes: &[u8]) -> String {
    let end = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8_lossy(&bytes[..end]).into_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_string_stops_at_nul_and_replaces_bad_utf8() {
        assert_eq!(c_string(b"2000\0-01"), "2000");
        assert_eq!(c_string(b"\xff\xfe"), "\u{fffd}\u{fffd}");
        // A truncated three byte sequence is replaced as a whole.
        assert_eq!(c_string(b"a\xe2\x82z"), "a\u{fffd}z");
    }

    #[test]
    fn unicode_messages_match_the_codecs() {
        let encode = |code_point, end| DatetimeError::UnicodeEncode {
            encoding: "ascii",
            element: 0,
            start: 3,
            end,
            code_point,
            reason: "ordinal not in range(128)",
        };
        for (code_point, shown) in [
            (0xe9, "\\xe9"),
            (0x3bc, "\\u03bc"),
            (0x1f600, "\\U0001f600"),
        ] {
            assert_eq!(
                encode(code_point, 4).to_string(),
                format!(
                    "'ascii' codec can't encode character '{shown}' in position 3: ordinal not \
                     in range(128)"
                )
            );
        }
        assert_eq!(
            encode(0xe9, 5).to_string(),
            "'ascii' codec can't encode characters in position 3-4: ordinal not in range(128)"
        );
        let decode = |end| DatetimeError::UnicodeDecode {
            element: 0,
            start: 1,
            end,
            byte: 0xe2,
            reason: "invalid continuation byte",
        };
        assert_eq!(
            decode(2).to_string(),
            "'utf-8' codec can't decode byte 0xe2 in position 1: invalid continuation byte"
        );
        assert_eq!(
            decode(3).to_string(),
            "'utf-8' codec can't decode bytes in position 1-2: invalid continuation byte"
        );
    }

    #[test]
    fn warnings_have_categories() {
        assert_eq!(
            DatetimeWarning::Timezone.category(),
            WarningClass::UserWarning
        );
        assert_eq!(
            DatetimeWarning::GenericUnit.category().name(),
            "DeprecationWarning"
        );
        assert!(
            DatetimeWarning::GenericUnit
                .message()
                .contains("(e.g. `+ 1`)")
        );
    }
}
