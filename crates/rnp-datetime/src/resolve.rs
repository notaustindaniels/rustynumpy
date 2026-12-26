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
///
/// There is nothing here for new-style dtypes like `StringDType`. NumPy never gets to these
/// rules with them, and has no loops for them together with datetimes.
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
    /// Complex numbers.
    Complex,
    /// `object`
    Object,
    /// `S` and `U`.
    String,
    /// `V`, structured dtypes included.
    Void,
    /// A user-defined dtype of the legacy kind (`PyArray_RegisterDataType`).
    UserDefined,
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

    /// `PyTypeNum_ISFLEXIBLE`
    const fn is_flexible(self) -> bool {
        matches!(self, OperandType::String | OperandType::Void)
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
    /// The rules for other types apply. No operand is a datetime or timedelta, or one of
    /// them is an object or has a user-defined type (`PyUFunc_DefaultTypeResolver`), or
    /// `multiply` has got a string.
    Default,
    /// Raise `_UFuncBinaryResolutionError(ufunc, (dtype1, dtype2))`: "ufunc 'add' cannot
    /// use operands with types `dtype('<M8[D]')` and `dtype('<M8[D]')`".
    BinaryError,
    /// Raise `_UFuncNoLoopError`: "ufunc 'less' did not contain a loop with signature
    /// matching types (...) -> None".
    ///
    /// For more than one input, the cause of the error is the `DTypePromotionError` of
    /// `np.result_type`, unless one of them is `S`, `U` or `V`.
    NoLoop {
        /// Whether the message lists the dtypes of the inputs and not their classes.
        lists_dtypes: bool,
    },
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
///
/// This is for two descriptors. If both are the same object, in native byte order, NumPy
/// returns it and computes nothing, so that multipliers below one do not fail.
///
/// Among other types, booleans and all integers but `uint64` promote to `timedelta64`, as if
/// they were timedeltas without a unit. Everything promotes to `object`. Anything else is a
/// `DTypePromotionError`.
pub fn promote_types(type1: &TimeType, type2: &TimeType) -> Result<TimeType> {
    let kind = if type1.kind == type2.kind {
        type1.kind
    } else {
        TimeKind::Datetime
    };
    datetime_type_promotion(&TimeType { kind, ..*type1 }, &TimeType { kind, ..*type2 })
}

/// [`promote_types`] for the operands of a ufunc: takes equal types for the same descriptor.
fn promote_operands(type1: &TimeType, type2: &TimeType) -> Result<TimeType> {
    if type1 == type2 {
        Ok(*type1)
    } else {
        promote_types(type1, type2)
    }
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
/// Arithmetic takes equal types for one descriptor that the operands share, as in `x + x`
/// or `x.sum()`. This matters for multipliers below one only, which have no common unit. With
/// two descriptors, NumPy raises the error that [`promote_types`] returns.
///
/// # Panics
///
/// If the number of operands is not that of the ufunc's inputs.
pub fn resolve(ufunc: TimeUfunc, operands: &[OperandType]) -> Result<Resolution> {
    use OperandType::{Float, Object, String, Time};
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
        (_, [Time(time)]) if time.kind == Datetime => Ok(Resolution::NoLoop {
            lists_dtypes: false,
        }),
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
            let meta = promote_operands(time1, time2)?.meta;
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
            let meta = promote_operands(time1, time2)?.meta;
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
        (TimeUfunc::Multiply, [String, _] | [_, String]) => Ok(Resolution::Default),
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
                    let time = LoopType::Time(promote_operands(time1, time2)?);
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
            let time = LoopType::Time(promote_operands(time1, time2)?);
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
                None => Ok(Resolution::NoLoop {
                    lists_dtypes: false,
                }),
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
                None => Ok(Resolution::NoLoop {
                    lists_dtypes: operands.iter().any(|operand| operand.is_flexible()),
                }),
            }
        }

        _ => Ok(Resolution::BinaryError),
    }
}

/// What becomes of the types that a caller asks for with `dtype=` or `signature=`, see
/// [`use_signature`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SignatureUse<T> {
    /// There are none, or they do not matter. The loop is the one that [`resolve`] finds.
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
/// 3. If the loop has datetimes or timedeltas, it calls [`resolve`] with the types that the
///    operands have, whatever the signature says, and uses the loop for the result. So
///    `np.maximum` of two datetimes gives datetimes even with `dtype='m8'`. Before that, it
///    casts the dtypes of the operands to the classes in the loop. It has no use for the
///    results, but this fails for objects and user-defined types ("cannot cast dtype object
///    to <class 'numpy.dtypes.TimeDelta64DType'>."). For other loops, the usual rules apply
///    to casts from datetimes and timedeltas.
///
/// Reductions and accumulations take the same steps with unsafe casting. Their operands are
/// the array twice, or `out` and the array. `dtype=` is the type of the first input and of
/// the output. If it is not given and the loop has different types there, NumPy asks for
/// the type of the output as the first input and starts over.
///
/// With [`Resolution::NoLoop`] in the third step, NumPy raises the `DTypePromotionError`
/// itself. If there is none, the message always lists dtypes, and the ones for the outputs
/// of comparisons and of ufuncs with one input, too.
///
/// NumPy remembers the loop that it finds in the second step for the types in the first one.
/// After such a call, one with a different unit or signature, or without a signature, can
/// get another result than it would get on its own. What this function says is true for the
/// first call.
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
    if signature.iter().all(Option::is_none) {
        return Ok(SignatureUse::Ignored);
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
                        && inputs
                            .iter()
                            .all(|&item| item.is_none_or(|item| item == output)) =>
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
            "F" => OperandType::Complex,
            "S" => OperandType::String,
            "V" => OperandType::Void,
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
            Ok(Resolution::NoLoop { lists_dtypes }) => {
                let listed = if lists_dtypes { "dtypes" } else { "classes" };
                format!("NoLoop for {listed}")
            }
            Ok(other) => format!("{other:?}"),
            Err(error) => error.to_string(),
        }
    }

    const NO_COMMON_UNIT: &str = "Integer overflow getting a common metadata divisor for \
                                  NumPy datetime metadata [0D] and [0D].";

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
            ("multiply", "F m8[D]", "BinaryError"),
            ("multiply", "V m8[D]", "BinaryError"),
            ("multiply", "S m8[D]", "Default"),
            ("multiply", "M8[D] S", "Default"),
            ("divide", "m8[D] m8[h]", "m8[h] m8[h] d"),
            // Multipliers below one have no common unit, but need none here.
            ("add", "m8[0D] m8[0D]", "m8[0D] m8[0D] m8[0D]"),
            ("subtract", "M8[0D] M8[0D]", "M8[0D] M8[0D] m8[0D]"),
            ("floor_divide", "m8[0D] m8[0D]", "m8[0D] m8[0D] q"),
            ("remainder", "m8[0D] m8[0D]", "m8[0D] m8[0D] m8[0D]"),
            ("add", "M8[0D] m8[0D]", NO_COMMON_UNIT),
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
            ("equal", "M8[D] i8", "NoLoop for classes"),
            ("equal", "m8[D] i8", "m8[D] m8[D] ?"),
            ("equal", "m8[D] u8", "NoLoop for classes"),
            ("equal", "S m8[D]", "NoLoop for classes"),
            ("equal", "O m8[D]", "Default"),
            ("equal", "user m8[D]", "Default"),
            ("equal", "m8[D] user", "Default"),
            ("maximum", "m8[D] user", "Default"),
            ("maximum", "M8[D] m8[h]", "M8[h] M8[h] M8[h]"),
            ("maximum", "? m8", "m8 m8 m8"),
            ("maximum", "M8 ?", "NoLoop for classes"),
            ("maximum", "M8 F", "NoLoop for classes"),
            ("maximum", "M8 S", "NoLoop for dtypes"),
            ("clip", "V M8 m8", "NoLoop for dtypes"),
            ("clip", "m8[6h] i8 m8[4h]", "m8[2h] m8[2h] m8[2h] m8[2h]"),
            ("clip", "M8[Y] M8[D] M8[7D]", "M8[D] M8[D] M8[D] M8[D]"),
            ("clip", "O m8 m8", "Default"),
            ("equal", "m8[0D] m8[0D]", NO_COMMON_UNIT),
            ("maximum", "m8[0D] m8[0D]", NO_COMMON_UNIT),
            // The order matters.
            ("clip", "m8[D] M8[h] i8", "M8[h] M8[h] M8[h] M8[h]"),
            ("clip", "m8[D] i8 M8[h]", "NoLoop for classes"),
            ("clip", "M8[h] m8[D] i8", "NoLoop for classes"),
            ("clip", "i8 m8[D] M8[h]", "NoLoop for classes"),
            ("clip", "m8[D] M8[h] u8", "NoLoop for classes"),
            ("negative", "m8[D]", "m8[D] m8[D]"),
            ("negative", "M8[D]", "NoLoop for classes"),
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

    #[test]
    fn signatures() {
        use SignatureUse::{Default, Ignored, Search, Uniform};

        let used = |ufunc, operands: &str, signature: &'static str| {
            let ufunc = TimeUfunc::from_name(ufunc).unwrap();
            let operands: Vec<OperandType> = operands.split(' ').map(operand).collect();
            let signature: Vec<Option<&str>> = signature
                .split(' ')
                .map(|item| (item != "-").then_some(item))
                .collect();
            use_signature(ufunc, &operands, &signature)
        };
        for (ufunc, operands, signature, expected) in [
            // np.add(td, td, dtype=float) is a timedelta.
            ("add", "m8[s] m8[s]", "- - d", Ignored),
            ("maximum", "m8[s] m8[D]", "- - -", Ignored),
            ("equal", "m8[s] m8[D]", "- - -", Ignored),
            ("divide", "m8[s] O", "- - -", Ignored),
            ("multiply", "m8[s] S", "- - d", Ignored),
            ("divmod", "m8[s] m8[s]", "- - d d", Ignored),
            ("floor_divide", "m8[s] i8", "- - d", Ignored),
            ("floor_divide", "m8[s] O", "- - d", Search),
            ("isfinite", "M8[s]", "- O", Ignored),
            ("sign", "m8[s]", "- m", Ignored),
            ("sign", "M8[s]", "- m", Uniform("m")),
            ("_ones_like", "M8[s]", "- d", Uniform("d")),
            ("maximum", "m8[s] m8[D]", "- - d", Uniform("d")),
            ("maximum", "m8[s] m8[D]", "d - d", Uniform("d")),
            ("maximum", "m8[s] m8[D]", "m - d", Search),
            ("maximum", "m8[s] m8[D]", "d d -", Search),
            ("maximum", "m8[s] O", "- - O", Search),
            ("maximum", "user m8[s]", "- - m", Search),
            ("clip", "M8[s] M8[s] S", "- - - M", Uniform("M")),
            ("equal", "m8[s] m8[D]", "- - O", Search),
            ("less", "M8[s] m8[D]", "m m ?", Search),
            ("add", "i8 i8", "- - m", Default),
            ("add", "i8 i8", "- - -", Default),
        ] {
            assert_eq!(
                used(ufunc, operands, signature),
                Ok(expected),
                "{ufunc} {operands} {signature}"
            );
        }
        assert_eq!(used("isnat", "i8", "m -"), Err(DatetimeError::IsNatType));
    }

    /// Whatever is resolved has a loop.
    #[test]
    fn resolved_types_have_loops() {
        let types = [
            "M8[D]", "m8[s]", "?", "i8", "u8", "f8", "F", "O", "user", "S", "V",
        ]
        .map(operand);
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
