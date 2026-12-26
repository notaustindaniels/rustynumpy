//! Type resolution for ufuncs with datetime or timedelta operands.
//!
//! Ported from `_core/src/umath/ufunc_type_resolution.c`, and the promotion rules of
//! `datetime64` and `timedelta64` in `_core/src/multiarray/dtypemeta.c`
//! (`datetime_common_dtype`) and `_core/src/multiarray/scalartypes.c.src`
//! (`_npy_type_promotion_table`).

use core::ops::Deref;

use crate::error::{DatetimeError, Result, TimeKind};
use crate::loops::{LoopType, TimeUfunc};
use crate::meta::{DatetimeMetaData, TimeType, datetime_type_promotion};

/// The dtype of a ufunc operand, as far as the rules depend on it.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OperandType {
    /// `datetime64` or `timedelta64`.
    Time(TimeType),
    /// `bool`
    Bool,
    /// Integers other than `uint64`.
    Integer,
    /// `uint64`, which does not promote to `timedelta64`.
    Uint64,
    /// Real floating point numbers, including half precision.
    Float,
    /// `object`
    Object,
    /// A user-defined dtype of the legacy kind (`PyArray_RegisterDataType`).
    UserDefined,
    /// All other legacy dtypes: complex numbers, `S`, `U` and `V`.
    ///
    /// NumPy does not get here for new-style dtypes like `StringDType`, which have no loop
    /// together with datetimes. Neither does it for `multiply` with `S` or `U`, where the
    /// string loops are found first and fail.
    Other,
}

impl OperandType {
    const fn is_integer_or_bool(self) -> bool {
        matches!(
            self,
            OperandType::Bool | OperandType::Integer | OperandType::Uint64
        )
    }

    const fn is_integer(self) -> bool {
        matches!(self, OperandType::Integer | OperandType::Uint64)
    }

    /// Whether resolvers that need a common dtype leave this to the default resolver.
    const fn is_custom_or_object(self) -> bool {
        matches!(self, OperandType::Object | OperandType::UserDefined)
    }
}

/// The types that a loop works with, inputs first.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct LoopTypes {
    types: [LoopType; 4],
    len: usize,
}

impl LoopTypes {
    fn new<const N: usize>(types: [LoopType; N]) -> LoopTypes {
        let mut all = [LoopType::Bool; 4];
        all[..N].copy_from_slice(&types);
        LoopTypes { types: all, len: N }
    }
}

impl Deref for LoopTypes {
    type Target = [LoopType];

    fn deref(&self) -> &[LoopType] {
        &self.types[..self.len]
    }
}

/// What to do with the operands of a ufunc.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Resolution {
    /// Cast the operands to these types and run the loop for them, see
    /// [`find_loop`](crate::loops::find_loop). The caller has to check that the casts
    /// are allowed (`PyUFunc_ValidateCasting`), which fails for a mix of datetimes and
    /// timedeltas in ufuncs like `maximum`.
    Loop(LoopTypes),
    /// The rules for other types apply (`PyUFunc_DefaultTypeResolver`): no operand is a
    /// datetime or timedelta, or one is an `object` or has a user-defined type.
    Default,
    /// Raise `_UFuncBinaryResolutionError(ufunc, (dtype1, dtype2))`: "ufunc 'add' cannot
    /// use operands with types `dtype('<M8[D]')` and `dtype('<M8[D]')`".
    BinaryError,
    /// Raise `_UFuncNoLoopError`: "ufunc 'less' did not contain a loop with signature
    /// matching types ...".
    NoLoop,
}

impl Resolution {
    fn found<const N: usize>(types: [LoopType; N]) -> Result<Resolution> {
        Ok(Resolution::Loop(LoopTypes::new(types)))
    }
}

/// `PyArray_PromoteTypes` for datetimes and timedeltas.
///
/// Unlike [`datetime_type_promotion`], this mixes timedeltas of years or months with
/// datetimes of days and finer units: NumPy turns both operands into the common class
/// first, which makes them datetimes.
pub fn promote_types(type1: &TimeType, type2: &TimeType) -> Result<TimeType> {
    let kind = if type1.kind == type2.kind {
        type1.kind
    } else {
        TimeKind::Datetime
    };
    datetime_type_promotion(&TimeType { kind, ..*type1 }, &TimeType { kind, ..*type2 })
}

/// `PyArray_ResultType` for two or three operands, of which at least one is a datetime or
/// timedelta and none is an object. Returns `None` if they have no common dtype.
fn result_type(operands: &[OperandType]) -> Result<Option<TimeType>> {
    use OperandType::{Bool, Integer, Time};

    let mut has_datetime = false;
    let mut has_number = false;
    for operand in operands {
        match operand {
            Time(time) => has_datetime |= time.kind == TimeKind::Datetime,
            Bool | Integer => has_number = true,
            _ => return Ok(None),
        }
    }
    if has_datetime && has_number {
        // Integers promote to timedeltas, but not to datetimes. One order works all the
        // same: `PyArray_PromoteDTypeSequence` starts with the first and the last
        // operand, and the integer is forgotten once it has met the timedelta.
        match operands {
            [Time(first), Time(second), Bool | Integer]
                if first.kind == TimeKind::Timedelta && second.kind == TimeKind::Datetime => {}
            _ => return Ok(None),
        }
    }
    let kind = if has_datetime {
        TimeKind::Datetime
    } else {
        TimeKind::Timedelta
    };
    let mut result: Option<TimeType> = None;
    for operand in operands {
        let meta = match operand {
            Time(time) => time.meta,
            _ => DatetimeMetaData::GENERIC,
        };
        let next = TimeType { kind, meta };
        result = Some(match result {
            None => next,
            Some(result) => datetime_type_promotion(&result, &next)?,
        });
    }
    Ok(result)
}

/// Finds the loop types of a ufunc: `PyUFunc_AdditionTypeResolver` and its relatives.
///
/// Fails if the units cannot be combined, or if `isnat` is used with something other
/// than a datetime or timedelta.
///
/// # Panics
///
/// If the number of operands is not that of the ufunc's inputs.
pub fn resolve(ufunc: TimeUfunc, operands: &[OperandType]) -> Result<Resolution> {
    use OperandType::{Float, Object, Time};
    use TimeKind::{Datetime, Timedelta};

    assert_eq!(operands.len(), ufunc.nin(), "wrong number of operands");
    if !operands.iter().any(|operand| matches!(operand, Time(_))) {
        return match ufunc {
            TimeUfunc::Isnat => Err(DatetimeError::IsNatType),
            _ => Ok(Resolution::Default),
        };
    }

    let datetime = |meta| LoopType::Time(TimeType::datetime(meta));
    let timedelta = |meta| LoopType::Time(TimeType::timedelta(meta));

    match (ufunc, operands) {
        (
            TimeUfunc::Isnat | TimeUfunc::Isfinite | TimeUfunc::Isinf | TimeUfunc::Isnan,
            [Time(time)],
        ) => Resolution::found([LoopType::Time(*time), LoopType::Bool]),
        (TimeUfunc::OnesLike, [Time(time)]) => Resolution::found([LoopType::Time(*time); 2]),
        (_, [Time(time)]) if time.kind == Datetime => Ok(Resolution::NoLoop),
        (TimeUfunc::Sign, [Time(time)]) => {
            Resolution::found([LoopType::Time(*time), LoopType::Float64])
        }
        // negative, positive, absolute
        (_, [Time(time)]) => Resolution::found([LoopType::Time(*time); 2]),

        // PyUFunc_AdditionTypeResolver
        (TimeUfunc::Add, [Time(time1), Time(time2)]) => {
            if time1.kind == Datetime && time2.kind == Datetime {
                return Ok(Resolution::BinaryError);
            }
            let meta = promote_types(time1, time2)?.meta;
            let input = |kind| match kind {
                Datetime => datetime(meta),
                Timedelta => timedelta(meta),
            };
            let types = [input(time1.kind), input(time2.kind)];
            let is_datetime = time1.kind != time2.kind;
            let output = if is_datetime {
                datetime(meta)
            } else {
                timedelta(meta)
            };
            Resolution::found([types[0], types[1], output])
        }
        (TimeUfunc::Add, [Time(time), other]) if other.is_integer_or_bool() => {
            let time_type = LoopType::Time(*time);
            Resolution::found([time_type, timedelta(time.meta), time_type])
        }
        (TimeUfunc::Add, [other, Time(time)]) if other.is_integer_or_bool() => {
            let time_type = LoopType::Time(*time);
            Resolution::found([timedelta(time.meta), time_type, time_type])
        }

        // PyUFunc_SubtractionTypeResolver
        (TimeUfunc::Subtract, [Time(time1), Time(time2)]) => {
            if time1.kind == Timedelta && time2.kind == Datetime {
                return Ok(Resolution::BinaryError);
            }
            let meta = promote_types(time1, time2)?.meta;
            Resolution::found(match (time1.kind, time2.kind) {
                (Datetime, Datetime) => [datetime(meta), datetime(meta), timedelta(meta)],
                (Datetime, _) => [datetime(meta), timedelta(meta), datetime(meta)],
                _ => [timedelta(meta); 3],
            })
        }
        (TimeUfunc::Subtract, [Time(time), other]) if other.is_integer_or_bool() => {
            let time_type = LoopType::Time(*time);
            Resolution::found([time_type, timedelta(time.meta), time_type])
        }
        (TimeUfunc::Subtract, [other, Time(time)])
            if other.is_integer_or_bool() && time.kind == Timedelta =>
        {
            Resolution::found([timedelta(time.meta); 3])
        }

        // PyUFunc_MultiplicationTypeResolver
        (TimeUfunc::Multiply, [Time(time), other]) if time.kind == Timedelta => {
            let time = LoopType::Time(*time);
            match other {
                Float => Resolution::found([time, LoopType::Float64, time]),
                other if other.is_integer_or_bool() => {
                    Resolution::found([time, LoopType::Int64, time])
                }
                _ => Ok(Resolution::BinaryError),
            }
        }
        (TimeUfunc::Multiply, [other, Time(time)]) if time.kind == Timedelta => {
            let time = LoopType::Time(*time);
            match other {
                Float => Resolution::found([LoopType::Float64, time, time]),
                other if other.is_integer_or_bool() => {
                    Resolution::found([LoopType::Int64, time, time])
                }
                _ => Ok(Resolution::BinaryError),
            }
        }

        // PyUFunc_DivisionTypeResolver
        (TimeUfunc::Divide | TimeUfunc::FloorDivide, [Object, _] | [_, Object]) => {
            Ok(Resolution::Default)
        }
        (TimeUfunc::Divide | TimeUfunc::FloorDivide, [Time(time1), other])
            if time1.kind == Timedelta =>
        {
            let time = LoopType::Time(*time1);
            match other {
                Time(time2) if time2.kind == Timedelta => {
                    let time = LoopType::Time(promote_types(time1, time2)?);
                    let output = if ufunc == TimeUfunc::FloorDivide {
                        LoopType::Int64
                    } else {
                        LoopType::Float64
                    };
                    Resolution::found([time, time, output])
                }
                Float => Resolution::found([time, LoopType::Float64, time]),
                // Not bool, unlike in the other ufuncs.
                other if other.is_integer() => Resolution::found([time, LoopType::Int64, time]),
                _ => Ok(Resolution::BinaryError),
            }
        }

        // PyUFunc_RemainderTypeResolver and PyUFunc_DivmodTypeResolver
        (TimeUfunc::Remainder | TimeUfunc::Divmod, [Time(time1), Time(time2)])
            if time1.kind == Timedelta && time2.kind == Timedelta =>
        {
            let time = LoopType::Time(promote_types(time1, time2)?);
            if ufunc == TimeUfunc::Divmod {
                Resolution::found([time, time, LoopType::Int64, time])
            } else {
                Resolution::found([time; 3])
            }
        }

        // PyUFunc_SimpleBinaryComparisonTypeResolver
        (
            TimeUfunc::Greater
            | TimeUfunc::GreaterEqual
            | TimeUfunc::Less
            | TimeUfunc::LessEqual
            | TimeUfunc::Equal
            | TimeUfunc::NotEqual,
            _,
        ) => match operands {
            [other, _] | [_, other] if other.is_custom_or_object() => Ok(Resolution::Default),
            [Time(time1), Time(time2)] if time1.kind != time2.kind => Ok(Resolution::BinaryError),
            _ => match result_type(operands)? {
                Some(time) => {
                    let time = LoopType::Time(time);
                    Resolution::found([time, time, LoopType::Bool])
                }
                None => Ok(Resolution::NoLoop),
            },
        },

        // PyUFunc_SimpleUniformOperationTypeResolver
        (
            TimeUfunc::Maximum
            | TimeUfunc::Minimum
            | TimeUfunc::Fmax
            | TimeUfunc::Fmin
            | TimeUfunc::Clip,
            _,
        ) => {
            if operands.iter().any(|operand| operand.is_custom_or_object()) {
                return Ok(Resolution::Default);
            }
            match result_type(operands)? {
                Some(time) if ufunc == TimeUfunc::Clip => {
                    Resolution::found([LoopType::Time(time); 4])
                }
                Some(time) => Resolution::found([LoopType::Time(time); 3]),
                None => Ok(Resolution::NoLoop),
            }
        }

        _ => Ok(Resolution::BinaryError),
    }
}

/// What becomes of the types that a caller asks for with `dtype=` or `signature=`, see
/// [`use_signature`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SignatureUse<T> {
    /// They do not matter. The loop is the one that [`resolve`] finds.
    Ignored,
    /// Every operand of the loop has this type.
    Uniform(T),
    /// The loop is the first one with these types to which the inputs can be cast safely
    /// (`type_tuple_type_resolver`).
    Search,
    /// The rules for other types apply: no operand is a datetime or timedelta.
    Default,
}

/// The part that the types given by `dtype=` or `signature=` play in the choice of a loop.
///
/// `signature` has an item for every input and output. Its type `T` can be anything that
/// tells dtype classes apart; units do not belong to a signature.
///
/// NumPy goes through these steps (`promote_and_get_ufuncimpl`, `resolve_descriptors`):
///
/// 1. It takes the classes of the inputs, replaces them by those in the signature, and
///    looks for a loop that has these types and the outputs in the signature.
/// 2. If there is none, it does what this function says.
/// 3. If the loop has datetimes or timedeltas, it calls [`resolve`]. The result holds, even
///    if it does not fit the signature or is an error. For other loops, the usual rules
///    apply to casts from datetimes and timedeltas.
///
/// Fails if `isnat` is used with something other than a datetime or timedelta.
///
/// # Panics
///
/// If the number of operands or the length of the signature is not that of the ufunc.
pub fn use_signature<T: Copy + PartialEq>(
    ufunc: TimeUfunc,
    operands: &[OperandType],
    signature: &[Option<T>],
) -> Result<SignatureUse<T>> {
    use OperandType::{Object, Time};
    use TimeUfunc::*;

    assert_eq!(operands.len(), ufunc.nin(), "wrong number of operands");
    assert_eq!(
        signature.len(),
        ufunc.nin() + ufunc.nout(),
        "wrong length of the signature"
    );
    if !operands.iter().any(|operand| matches!(operand, Time(_))) {
        return match ufunc {
            Isnat => Err(DatetimeError::IsNatType),
            _ => Ok(SignatureUse::Default),
        };
    }
    Ok(match ufunc {
        Isnat | Isfinite | Isinf | Isnan | Add | Subtract | Multiply | Remainder | Divmod => {
            SignatureUse::Ignored
        }
        Divide | FloorDivide if !operands.contains(&Object) => SignatureUse::Ignored,
        Sign if matches!(operands, [Time(time)] if time.kind == TimeKind::Timedelta) => {
            SignatureUse::Ignored
        }
        Negative | Positive | Absolute | Sign | OnesLike | Maximum | Minimum | Fmax | Fmin
        | Clip
            if !operands.iter().any(|operand| operand.is_custom_or_object()) =>
        {
            let (inputs, outputs) = signature.split_at(ufunc.nin());
            // Outputs must be given, and nothing may differ from them.
            match outputs[0] {
                Some(output)
                    if outputs[1..].iter().all(|&item| item == Some(output))
                        && inputs.iter().all(|&item| item.is_none_or(|item| item == output)) =>
                {
                    SignatureUse::Uniform(output)
                }
                _ => SignatureUse::Search,
            }
        }
        // Comparisons, objects and user-defined types
        _ => SignatureUse::Search,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loops::find_loop;
    use crate::meta::parse_datetime_metadata_from_metastr;

    fn operand(text: &str) -> OperandType {
        match text {
            "?" => OperandType::Bool,
            "i1" | "i8" => OperandType::Integer,
            "u8" => OperandType::Uint64,
            "f8" => OperandType::Float,
            "O" => OperandType::Object,
            "user" => OperandType::UserDefined,
            "S" => OperandType::Other,
            _ => {
                let kind = if text.starts_with('M') {
                    TimeKind::Datetime
                } else {
                    TimeKind::Timedelta
                };
                let meta = match &text[2..] {
                    "" => DatetimeMetaData::GENERIC,
                    metastr => parse_datetime_metadata_from_metastr(metastr.as_bytes()).unwrap(),
                };
                OperandType::Time(TimeType { kind, meta })
            }
        }
    }

    /// The resolved types as text, like `"M8[D] m8[D] M8[D]"`.
    fn resolved(ufunc: &str, operands: &str) -> String {
        let ufunc = TimeUfunc::from_name(ufunc).unwrap();
        let operands: Vec<OperandType> = operands.split(' ').map(operand).collect();
        match resolve(ufunc, &operands) {
            Ok(Resolution::Loop(types)) => {
                let texts: Vec<String> = types
                    .iter()
                    .map(|loop_type| match loop_type {
                        LoopType::Time(time) => {
                            format!("{}8{}", time.kind.type_char(), time.meta)
                        }
                        other => other.type_char().to_string(),
                    })
                    .collect();
                texts.join(" ")
            }
            Ok(other) => format!("{other:?}"),
            Err(error) => error.to_string(),
        }
    }

    #[test]
    fn arithmetic() {
        for (ufunc, operands, expected) in [
            ("add", "M8[D] M8[D]", "BinaryError"),
            ("add", "M8[D] m8[s]", "M8[s] m8[s] M8[s]"),
            ("add", "m8[Y] M8[D]", "m8[D] M8[D] M8[D]"),
            ("add", "m8[2h] m8[3h]", "m8[h] m8[h] m8[h]"),
            ("add", "M8[D] ?", "M8[D] m8[D] M8[D]"),
            ("add", "u8 M8", "m8 M8 M8"),
            ("add", "f8 m8[D]", "BinaryError"),
            ("add", "O m8[D]", "BinaryError"),
            ("subtract", "M8[D] M8[h]", "M8[h] M8[h] m8[h]"),
            ("subtract", "M8[D] i8", "M8[D] m8[D] M8[D]"),
            ("subtract", "m8[D] M8[h]", "BinaryError"),
            ("subtract", "i8 M8[h]", "BinaryError"),
            ("subtract", "i8 m8[h]", "m8[h] m8[h] m8[h]"),
            ("multiply", "m8[D] ?", "m8[D] q m8[D]"),
            ("multiply", "f8 m8[D]", "d m8[D] m8[D]"),
            ("multiply", "m8[D] m8[D]", "BinaryError"),
            ("multiply", "M8[D] i8", "BinaryError"),
            ("multiply", "m8[D] O", "BinaryError"),
            ("divide", "m8[D] m8[h]", "m8[h] m8[h] d"),
            ("floor_divide", "m8[D] m8[h]", "m8[h] m8[h] q"),
            ("divide", "m8[D] u8", "m8[D] q m8[D]"),
            ("divide", "m8[D] ?", "BinaryError"),
            ("divide", "m8[D] O", "Default"),
            ("divide", "f8 m8[D]", "BinaryError"),
            ("divide", "m8[D] user", "BinaryError"),
            ("remainder", "m8[D] m8[h]", "m8[h] m8[h] m8[h]"),
            ("remainder", "m8[D] i8", "BinaryError"),
            ("divmod", "m8[D] m8[h]", "m8[h] m8[h] q m8[h]"),
            ("divmod", "M8[D] m8[h]", "BinaryError"),
        ] {
            assert_eq!(resolved(ufunc, operands), expected, "{ufunc} {operands}");
        }
        assert_eq!(
            resolved("add", "m8[Y] m8[D]"),
            "Cannot get a common metadata divisor for Numpy datetime metadata [Y] and [D] \
             because they have incompatible nonlinear base time units."
        );
    }

    #[test]
    fn everything_else() {
        for (ufunc, operands, expected) in [
            ("equal", "M8[D] M8[h]", "M8[h] M8[h] ?"),
            ("equal", "M8[D] m8[h]", "BinaryError"),
            ("equal", "M8[D] i8", "NoLoop"),
            ("equal", "m8[D] i8", "m8[D] m8[D] ?"),
            ("equal", "m8[D] u8", "NoLoop"),
            ("equal", "S m8[D]", "NoLoop"),
            ("equal", "O m8[D]", "Default"),
            ("equal", "user m8[D]", "Default"),
            ("equal", "m8[D] user", "Default"),
            ("maximum", "m8[D] user", "Default"),
            ("maximum", "M8[D] m8[h]", "M8[h] M8[h] M8[h]"),
            ("maximum", "? m8", "m8 m8 m8"),
            ("maximum", "M8 ?", "NoLoop"),
            ("clip", "m8[6h] i8 m8[4h]", "m8[2h] m8[2h] m8[2h] m8[2h]"),
            ("clip", "M8[Y] M8[D] M8[7D]", "M8[D] M8[D] M8[D] M8[D]"),
            ("clip", "O m8 m8", "Default"),
            // The order matters.
            ("clip", "m8[D] M8[h] i8", "M8[h] M8[h] M8[h] M8[h]"),
            ("clip", "m8[D] i8 M8[h]", "NoLoop"),
            ("clip", "M8[h] m8[D] i8", "NoLoop"),
            ("clip", "i8 m8[D] M8[h]", "NoLoop"),
            ("clip", "m8[D] M8[h] u8", "NoLoop"),
            ("negative", "m8[D]", "m8[D] m8[D]"),
            ("negative", "M8[D]", "NoLoop"),
            ("sign", "m8[D]", "m8[D] d"),
            ("sign", "i8", "Default"),
            ("isnat", "M8[D]", "M8[D] ?"),
            ("isfinite", "f8", "Default"),
            ("_ones_like", "M8[D]", "M8[D] M8[D]"),
        ] {
            assert_eq!(resolved(ufunc, operands), expected, "{ufunc} {operands}");
        }
        assert_eq!(
            resolved("isnat", "i8"),
            "ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64."
        );
    }

    /// Whatever is resolved has a loop.
    #[test]
    fn resolved_types_have_loops() {
        let types = ["M8[D]", "m8[s]", "?", "i8", "u8", "f8", "O", "user", "S"].map(operand);
        for ufunc in TimeUfunc::ALL {
            for first in types {
                for second in types {
                    let operands = [first, second, second];
                    let Ok(Resolution::Loop(types)) = resolve(ufunc, &operands[..ufunc.nin()])
                    else {
                        continue;
                    };
                    assert_eq!(types.len(), ufunc.nin() + ufunc.nout());
                    assert!(find_loop(ufunc, &types).is_some(), "{ufunc:?} {operands:?}");
                }
            }
        }
    }
}
