//! The older way to find the dtypes of a call: rules of a ufunc as a whole, not
//! of its loops (`ufunc_type_resolution.c`).
//!
//! It is used for two things. Where no loop matches the operands' classes exactly
//! and no promoter is responsible, [`super::dispatch`] asks which dtypes this
//! module would pick. And the loops for datetimes and timedeltas get their units
//! from here, since these depend on the operation.

use super::dispatch::OperandType;
use super::extend::UserLoop;
use super::{TypeResolver, Ufunc};
use crate::dtype::{
    DType, OpType, TypeNum, can_cast_pyscalar, can_cast_types, promote_types, result_type,
};
use crate::error::{Error, LoopOperand, Result, UFuncError};
use crate::flags::Casting;
use smallvec::{SmallVec, smallvec};

/// One dtype per operand.
pub type Dtypes = SmallVec<[DType; 4]>;

/// Finds the dtypes for a call, and checks that `casting` allows the operands to
/// be cast to them.
///
/// `operands` has an entry for every operand, `None` for outputs that were not
/// given, and for the first operand of a reduction without output. `types` holds
/// what the user's signature says, if there is one.
pub fn resolve(
    ufunc: &Ufunc,
    casting: Casting,
    operands: &[Option<OperandType<'_>>],
    types: Option<&[Option<TypeNum>]>,
) -> Result<Dtypes> {
    resolve_with(ufunc, ufunc.resolver, casting, operands, types)
}

/// Invoke a specified legacy resolver. The C interface exposes both the
/// resolver attached to the ufunc and the generic linear search.
pub fn resolve_with(
    ufunc: &Ufunc,
    resolver: TypeResolver,
    casting: Casting,
    operands: &[Option<OperandType<'_>>],
    types: Option<&[Option<TypeNum>]>,
) -> Result<Dtypes> {
    let (inputs, outputs) = operands.split_at(ufunc.nin);
    let inputs: SmallVec<[OperandType<'_>; 4]> = inputs
        .iter()
        // A reduction takes the array for the missing operand.
        .map(|input| {
            input
                .or_else(|| operands[1])
                .expect("a ufunc call has all inputs")
        })
        .collect();
    let call = Call {
        ufunc,
        casting,
        inputs: &inputs,
        outputs,
        types,
    };
    match resolver {
        TypeResolver::Default => call.default(),
        TypeResolver::SimpleUniformOperation => call.uniform(),
        TypeResolver::SimpleBinaryComparison => call.comparison(),
        TypeResolver::Absolute => call.absolute(),
        TypeResolver::Addition => call.addition(),
        TypeResolver::Division => call.division(),
        TypeResolver::Divmod => call.divmod(),
        TypeResolver::IsFinite => call.is_finite(),
        TypeResolver::IsNaT => call.is_nat(),
        TypeResolver::Multiplication => call.multiplication(),
        TypeResolver::Negative => call.negative(),
        TypeResolver::OnesLike => Call {
            casting: Casting::Unsafe,
            ..call
        }
        .uniform(),
        TypeResolver::Remainder => call.remainder(),
        TypeResolver::Sign => call.sign(),
        TypeResolver::Subtraction => call.subtraction(),
        TypeResolver::TrueDivision => call.true_division(),
        TypeResolver::Object => Ok(smallvec![DType::object(); ufunc.nargs()]),
    }
}

#[derive(Clone, Copy)]
struct Call<'a> {
    ufunc: &'a Ufunc,
    casting: Casting,
    inputs: &'a [OperandType<'a>],
    outputs: &'a [Option<OperandType<'a>>],
    types: Option<&'a [Option<TypeNum>]>,
}

/// Why no row of `Ufunc::types` was good enough: the first output that could not
/// be cast, from and to, as the characters of the dtypes.
type UncastableOutput = Option<(u8, u8)>;

fn is_int_or_bool(num: TypeNum) -> bool {
    num.is_integer() || num.is_bool()
}

/// Whether the rules of particular ufuncs do not apply to a type.
fn is_custom_or_object(num: TypeNum) -> bool {
    num.is_object() || num == TypeNum::VString || num.is_user()
}

/// `timedelta_dtype_with_copied_meta`
fn timedelta_like(dtype: &DType) -> DType {
    match dtype.datetime_meta() {
        Some(meta) => DType::timedelta64(meta),
        None => DType::builtin(TypeNum::Timedelta),
    }
}

impl Call<'_> {
    fn num(&self, input: usize) -> TypeNum {
        self.inputs[input].dtype.num()
    }

    /// The type numbers of the two inputs of a binary ufunc.
    fn nums(&self) -> (TypeNum, TypeNum) {
        (self.num(0), self.num(1))
    }

    fn native(&self, input: usize) -> DType {
        self.inputs[input].dtype.to_native()
    }

    fn promoted(&self) -> Result<DType> {
        promote_types(self.inputs[0].dtype, self.inputs[1].dtype)
    }

    /// `PyArray_ResultType` of all inputs.
    fn result_type(&self) -> Result<DType> {
        let types: SmallVec<[OpType; 4]> = self.inputs.iter().map(OperandType::op_type).collect();
        result_type(&types)
    }

    /// `raise_binary_type_reso_error`
    #[cold]
    fn binary_error(&self) -> Error {
        Error::ufunc(UFuncError::BinaryResolution {
            ufunc: self.ufunc.name.to_string(),
            dtypes: [self.inputs[0].dtype.clone(), self.inputs[1].dtype.clone()],
        })
    }

    /// `PyUFunc_ValidateCasting`
    fn validated(&self, dtypes: Dtypes) -> Result<Dtypes> {
        validate_casting(self.ufunc, self.casting, self.inputs, self.outputs, &dtypes)?;
        Ok(dtypes)
    }

    /// `PyUFunc_DefaultTypeResolver`
    fn default(&self) -> Result<Dtypes> {
        self.default_with(self.types)
    }

    fn default_with(&self, types: Option<&[Option<TypeNum>]>) -> Result<Dtypes> {
        let search = Search {
            call: self,
            any_object: self
                .operands()
                .any(|operand| operand.dtype.num().is_object()),
            // Nothing beyond safe casts, so that floats do not end up in an
            // integer loop.
            input_casting: if self.casting.level() > Casting::Safe.level() {
                Casting::Safe
            } else {
                self.casting
            },
            weak_scalars: weak_scalars_matter(self.inputs),
        };
        match types {
            None => search.linear(),
            Some(types) => search.type_tuple(types),
        }
    }

    fn operands(&self) -> impl Iterator<Item = &OperandType<'_>> {
        self.inputs.iter().chain(self.outputs.iter().flatten())
    }

    /// `PyUFunc_SimpleBinaryComparisonTypeResolver`
    fn comparison(&self) -> Result<Dtypes> {
        if (self.ufunc.nin, self.ufunc.nout) != (2, 1) {
            return Err(Error::runtime(format!(
                "ufunc {} is configured to use binary comparison type resolution but has the wrong \
                 number of inputs or outputs",
                self.ufunc.name
            )));
        }
        let (a, b) = self.nums();
        if is_custom_or_object(a) || is_custom_or_object(b) || self.types.is_some() {
            return self.default();
        }
        if a.is_datetime() && b.is_datetime() && a != b {
            // `==` and `!=` rely on this to give an array of False or True.
            return Err(self.binary_error());
        }
        let (first, second) = if a.is_flexible() || b.is_flexible() {
            // There is no loop for these. Not looking for a common dtype leads to
            // that error.
            (self.inputs[0].dtype.clone(), self.inputs[1].dtype.clone())
        } else {
            let common = self.result_type()?;
            if a.is_integer() && b.is_integer() && !common.num().is_integer() {
                // The common dtype of signed and unsigned integers may be a float,
                // but there are loops that compare them exactly.
                let (signed, unsigned) = (
                    DType::builtin(TypeNum::LongLong),
                    DType::builtin(TypeNum::ULongLong),
                );
                if a.is_signed() {
                    (signed, unsigned)
                } else {
                    (unsigned, signed)
                }
            } else {
                (common.clone(), common)
            }
        };
        self.validated(smallvec![first, second, DType::boolean()])
    }

    /// `PyUFunc_NegativeTypeResolver`
    fn negative(&self) -> Result<Dtypes> {
        let dtypes = self.uniform()?;
        if dtypes[0].num().is_bool() {
            return Err(Error::type_(
                "The numpy boolean negative, the `-` operator, is not supported, use the `~` operator \
                 or the logical_not function instead.",
            ));
        }
        Ok(dtypes)
    }

    /// `PyUFunc_SignTypeResolver`: timedeltas give floats.
    fn sign(&self) -> Result<Dtypes> {
        if self.num(0) == TypeNum::Timedelta {
            return Ok(smallvec![self.native(0), DType::builtin(TypeNum::Double)]);
        }
        self.uniform()
    }

    /// `PyUFunc_SimpleUniformOperationTypeResolver`: one dtype for all operands.
    fn uniform(&self) -> Result<Dtypes> {
        let nin = self.ufunc.nin;
        if nin < 1 {
            return Err(Error::runtime(format!(
                "ufunc {} is configured to use uniform operation type resolution but has no inputs",
                self.ufunc.name
            )));
        }
        if self
            .inputs
            .iter()
            .any(|input| is_custom_or_object(input.dtype.num()))
        {
            return self.default();
        }
        let dtype = match self.types {
            None if nin == 1 => self.native(0),
            None => {
                if self
                    .inputs
                    .iter()
                    .any(|input| input.dtype.num().is_flexible())
                {
                    let operands = self
                        .inputs
                        .iter()
                        .map(|input| LoopOperand::DType(input.dtype.clone()))
                        .chain(self.outputs.iter().map(|_| LoopOperand::Open))
                        .collect();
                    return Err(Error::ufunc(UFuncError::NoLoop {
                        ufunc: self.ufunc.name.to_string(),
                        nin,
                        operands,
                    }));
                }
                self.result_type()?
            }
            Some(types) => {
                // Everything the user fixed has to agree, including all outputs.
                // This is how `dtype=` decides about the inputs as well.
                let (inputs, outputs) = types.split_at(nin);
                let mut fixed = inputs.iter().filter(|num| num.is_some()).chain(outputs);
                let first = fixed.next().copied().flatten();
                match first {
                    Some(num) if fixed.all(|&other| other == first) => {
                        if self.num(0) == num {
                            self.native(0)
                        } else {
                            DType::builtin(num)
                        }
                    }
                    _ => return self.default(),
                }
            }
        };
        self.validated(smallvec![dtype; self.ufunc.nargs()])
    }

    /// `PyUFunc_AbsoluteTypeResolver`: complex numbers give floats.
    fn absolute(&self) -> Result<Dtypes> {
        if self.num(0).is_complex() {
            self.default()
        } else {
            self.uniform()
        }
    }

    /// `PyUFunc_IsNaTTypeResolver`
    fn is_nat(&self) -> Result<Dtypes> {
        if !self.num(0).is_datetime() {
            return Err(Error::type_(
                "ufunc 'isnat' is only defined for np.datetime64 and np.timedelta64.",
            ));
        }
        Ok(smallvec![self.native(0), DType::boolean()])
    }

    /// `PyUFunc_IsFiniteTypeResolver`
    fn is_finite(&self) -> Result<Dtypes> {
        if !self.num(0).is_datetime() {
            return self.default();
        }
        Ok(smallvec![self.native(0), DType::boolean()])
    }

    /// `PyUFunc_AdditionTypeResolver`
    ///
    /// ```text
    /// m8[A] + m8[B] => m8[gcd(A, B)] + m8[gcd(A, B)]
    /// m8[A] + int   => m8[A] + m8[A]
    /// M8[A] + int   => M8[A] + m8[A]
    /// M8[A] + m8[B] => M8[gcd(A, B)] + m8[gcd(A, B)]
    /// ```
    ///
    /// and the same with the operands swapped.
    fn addition(&self) -> Result<Dtypes> {
        use TypeNum::{Datetime, Timedelta};
        let (a, b) = self.nums();
        if !a.is_datetime() && !b.is_datetime() && !(a.is_string() && b.is_string()) {
            return self.uniform();
        }
        self.validated(match (a, b) {
            // Only the class matters here: the loop finds the length itself.
            (TypeNum::String, TypeNum::String) | (TypeNum::Unicode, TypeNum::Unicode) => {
                smallvec![DType::builtin(a); 3]
            }
            (Timedelta, Timedelta) => smallvec![self.promoted()?; 3],
            (Timedelta, Datetime) => {
                let common = self.promoted()?;
                smallvec![timedelta_like(&common), common.clone(), common]
            }
            (Timedelta, _) if is_int_or_bool(b) => smallvec![self.native(0); 3],
            (Datetime, Timedelta) => {
                let common = self.promoted()?;
                smallvec![common.clone(), timedelta_like(&common), common]
            }
            (Datetime, _) if is_int_or_bool(b) => {
                let time = self.native(0);
                smallvec![time.clone(), timedelta_like(&time), time]
            }
            (_, Timedelta) if is_int_or_bool(a) => smallvec![self.native(1); 3],
            (_, Datetime) if is_int_or_bool(a) => {
                let time = self.native(1);
                smallvec![timedelta_like(&time), time.clone(), time]
            }
            _ => return Err(self.binary_error()),
        })
    }

    /// `PyUFunc_SubtractionTypeResolver`
    ///
    /// ```text
    /// m8[A] - m8[B] => m8[gcd(A, B)] - m8[gcd(A, B)]
    /// m8[A] - int   => m8[A] - m8[A]
    /// int   - m8[A] => m8[A] - m8[A]
    /// M8[A] - int   => M8[A] - m8[A]
    /// M8[A] - m8[B] => M8[gcd(A, B)] - m8[gcd(A, B)]
    /// M8[A] - M8[B] => M8[gcd(A, B)] - M8[gcd(A, B)]
    /// ```
    fn subtraction(&self) -> Result<Dtypes> {
        use TypeNum::{Datetime, Timedelta};
        let (a, b) = self.nums();
        if !a.is_datetime() && !b.is_datetime() {
            let dtypes = self.uniform()?;
            if dtypes[0].num().is_bool() {
                return Err(Error::type_(
                    "numpy boolean subtract, the `-` operator, is not supported, use the bitwise_xor, \
                     the `^` operator, or the logical_xor function instead.",
                ));
            }
            return Ok(dtypes);
        }
        self.validated(match (a, b) {
            (Timedelta, Timedelta) => smallvec![self.promoted()?; 3],
            (Timedelta, _) if is_int_or_bool(b) => smallvec![self.native(0); 3],
            (Datetime, Timedelta) => {
                let common = self.promoted()?;
                smallvec![common.clone(), timedelta_like(&common), common]
            }
            (Datetime, _) if is_int_or_bool(b) => {
                let time = self.native(0);
                smallvec![time.clone(), timedelta_like(&time), time]
            }
            (Datetime, Datetime) => {
                let common = self.promoted()?;
                let difference = timedelta_like(&common);
                smallvec![common.clone(), common, difference]
            }
            (_, Timedelta) if is_int_or_bool(a) => smallvec![self.native(1); 3],
            _ => return Err(self.binary_error()),
        })
    }

    /// `PyUFunc_MultiplicationTypeResolver`
    ///
    /// ```text
    /// m8[A] * int   => m8[A] * int64
    /// m8[A] * float => m8[A] * float64
    /// ```
    ///
    /// and the same with the operands swapped.
    fn multiplication(&self) -> Result<Dtypes> {
        let (a, b) = self.nums();
        let repeats_text = a.is_string() && b.is_integer() || a.is_integer() && b.is_string();
        if !a.is_datetime() && !b.is_datetime() && !repeats_text {
            return self.uniform();
        }
        let factor = |num: TypeNum| {
            if is_int_or_bool(num) {
                Some(DType::builtin(TypeNum::LongLong))
            } else {
                num.is_float().then(|| DType::builtin(TypeNum::Double))
            }
        };
        let (own, factor) = match (a, b) {
            // Only the class of the strings matters: the loop finds the length
            // itself.
            _ if a.is_string() => (0, Some(DType::builtin(TypeNum::INT64))),
            _ if b.is_string() => (1, Some(DType::builtin(TypeNum::INT64))),
            (TypeNum::Timedelta, _) => (0, factor(b)),
            (_, TypeNum::Timedelta) => (1, factor(a)),
            _ => (0, None),
        };
        let Some(factor) = factor else {
            return Err(self.binary_error());
        };
        let own_dtype = self.native(own);
        self.validated(if own == 0 {
            smallvec![own_dtype.clone(), factor, own_dtype]
        } else {
            smallvec![factor, own_dtype.clone(), own_dtype]
        })
    }

    /// `PyUFunc_DivisionTypeResolver`
    ///
    /// ```text
    /// m8[A] / m8[B] => m8[gcd(A, B)] / m8[gcd(A, B)] -> float64 (int64 for //)
    /// m8[A] / int   => m8[A] / int64 -> m8[A]
    /// m8[A] / float => m8[A] / float64 -> m8[A]
    /// ```
    fn division(&self) -> Result<Dtypes> {
        let (a, b) = self.nums();
        if !a.is_datetime() && !b.is_datetime() || a.is_object() || b.is_object() {
            return self.default();
        }
        self.validated(match (a, b) {
            (TypeNum::Timedelta, TypeNum::Timedelta) => {
                let common = self.promoted()?;
                let is_floor = self.ufunc.name == "floor_divide";
                let quotient = if is_floor {
                    TypeNum::LongLong
                } else {
                    TypeNum::Double
                };
                smallvec![common.clone(), common, DType::builtin(quotient)]
            }
            (TypeNum::Timedelta, _) if b.is_integer() || b.is_float() => {
                let divisor = if b.is_integer() {
                    TypeNum::LongLong
                } else {
                    TypeNum::Double
                };
                let time = self.native(0);
                smallvec![time.clone(), DType::builtin(divisor), time]
            }
            _ => return Err(self.binary_error()),
        })
    }

    /// `PyUFunc_TrueDivisionTypeResolver`: integers give float64, whatever their
    /// size.
    fn true_division(&self) -> Result<Dtypes> {
        let (a, b) = self.nums();
        if self.types.is_none() && is_int_or_bool(a) && is_int_or_bool(b) {
            return self.default_with(Some(&[Some(TypeNum::Double); 3]));
        }
        self.division()
    }

    /// `PyUFunc_RemainderTypeResolver`
    fn remainder(&self) -> Result<Dtypes> {
        match self.nums() {
            (a, b) if !a.is_datetime() && !b.is_datetime() => self.default(),
            (TypeNum::Timedelta, TypeNum::Timedelta) => {
                self.validated(smallvec![self.promoted()?; 3])
            }
            _ => Err(self.binary_error()),
        }
    }

    /// `PyUFunc_DivmodTypeResolver`
    fn divmod(&self) -> Result<Dtypes> {
        match self.nums() {
            (a, b) if !a.is_datetime() && !b.is_datetime() => self.default(),
            (TypeNum::Timedelta, TypeNum::Timedelta) => {
                let common = self.promoted()?;
                let quotient = DType::builtin(TypeNum::LongLong);
                self.validated(smallvec![common.clone(), common.clone(), quotient, common])
            }
            _ => Err(self.binary_error()),
        }
    }
}

/// `should_use_min_scalar_weak_literals`: whether Python scalars adapt to the
/// arrays, as they do unless they are of a higher kind.
fn weak_scalars_matter(inputs: &[OperandType<'_>]) -> bool {
    let simplified_kind = |dtype: &DType| match dtype.kind() {
        b'b' => 0,
        b'u' | b'i' => 1,
        b'f' | b'c' => 2,
        _ => 3,
    };
    let kinds = |literals: bool| {
        inputs
            .iter()
            .filter(move |input| input.is_literal() == literals)
            .map(move |input| simplified_kind(input.dtype))
            .max()
    };
    kinds(false).is_some_and(|arrays| Some(arrays) >= kinds(true))
}

/// Whether the types of a loop are those that the user fixed.
fn agree(types: &[TypeNum], fixed: &[Option<TypeNum>]) -> bool {
    let mut both = types.iter().zip(fixed);
    both.all(|(&num, &fixed)| fixed.is_none_or(|fixed| fixed == num))
}

/// A search in the list of a ufunc's loops.
struct Search<'a> {
    call: &'a Call<'a>,
    any_object: bool,
    input_casting: Casting,
    weak_scalars: bool,
}

impl Search<'_> {
    /// `linear_search_type_resolver`: the first loop that the inputs can be cast
    /// to.
    fn linear(&self) -> Result<Dtypes> {
        let Call { ufunc, casting, .. } = *self.call;
        if let Some(dtypes) = self.user_loop() {
            return Ok(dtypes);
        }
        let mut uncastable = None;
        for types in &ufunc.types {
            if self.matches(types, None, &[], &mut uncastable) {
                return Ok(self.dtypes(types));
            }
        }
        Err(Error::type_(match uncastable {
            Some((from, to)) => format!(
                "ufunc '{}' output (typecode '{}') could not be coerced to provided output parameter \
                 (typecode '{}') according to the casting rule ''{casting}''",
                ufunc.name, from as char, to as char,
            ),
            None => format!(
                "ufunc '{}' not supported for the input types, and the inputs could not be safely \
                 coerced to any supported types according to the casting rule ''{}''",
                ufunc.name, self.input_casting
            ),
        }))
    }

    /// `linear_search_userloop_type_resolver`: the first loop for user-defined or structured
    /// dtypes that the operands can be cast to. These loops are only for calls with an
    /// operand of such a type.
    fn user_loop(&self) -> Option<Dtypes> {
        let Call {
            ufunc,
            inputs,
            outputs,
            ..
        } = *self.call;
        if ufunc.user_loops.is_empty() {
            return None;
        }
        // NumPy does not look behind an output that is missing.
        let outputs = outputs.iter().map_while(Option::as_ref);
        let mut previous = None;
        for operand in inputs.iter().chain(outputs) {
            let num = operand.dtype.num();
            if previous.replace(num) == Some(num) {
                continue;
            }
            for UserLoop { types, dtypes } in &*ufunc.user_loops.of(num) {
                if self.matches(types, dtypes.as_deref(), &[], &mut None) {
                    let dtypes = dtypes.clone();
                    return Some(dtypes.unwrap_or_else(|| self.dtypes(types)));
                }
            }
        }
        None
    }

    /// `type_tuple_userloop_type_resolver`: the same if some types are fixed, for loops that
    /// agree with them. The operands have to be user-defined.
    fn user_loop_with_types(&self, fixed: &[Option<TypeNum>]) -> Result<Option<Dtypes>> {
        let Call { ufunc, inputs, .. } = *self.call;
        if ufunc.user_loops.is_empty() {
            return Ok(None);
        }
        let mut previous = None;
        for input in inputs {
            let num = input.dtype.num();
            if previous.replace(num) == Some(num) || !num.is_user() {
                continue;
            }
            let loops = ufunc.user_loops.of(num);
            let Some(UserLoop { types, .. }) = loops.iter().find(|l| agree(&l.types, fixed)) else {
                continue;
            };
            if !self.matches(types, None, fixed, &mut None) {
                return Err(Error::type_(format!(
                    "found a user loop for ufunc '{}' matching the type-tuple, but the inputs \
                     and/or outputs could not be cast according to the casting rule",
                    ufunc.name
                )));
            }
            return self.call.validated(self.dtypes(types)).map(Some);
        }
        Ok(None)
    }

    /// `type_tuple_type_resolver`: the first loop that agrees with `types` and that
    /// the other inputs can be cast to.
    fn type_tuple(&self, types: &[Option<TypeNum>]) -> Result<Dtypes> {
        if let Some(dtypes) = self.with_types(types)? {
            return Ok(dtypes);
        }
        // `dtype=` only fixes the outputs. If that does not lead to a loop it may
        // have been meant for all operands.
        let (inputs, outputs) = types.split_at(self.call.ufunc.nin);
        if let Some(&Some(output)) = outputs.first()
            && outputs.iter().all(|&other| other == Some(output))
        {
            let types: SmallVec<[Option<TypeNum>; 4]> = inputs
                .iter()
                .map(|fixed| fixed.or(Some(output)))
                .chain(outputs.iter().copied())
                .collect();
            if let Some(dtypes) = self.with_types(&types)? {
                return Ok(dtypes);
            }
        }
        Err(Error::type_(format!(
            "No loop matching the specified signature and casting was found for ufunc {}",
            self.call.ufunc.name
        )))
    }

    /// `type_tuple_type_resolver_core`
    fn with_types(&self, fixed: &[Option<TypeNum>]) -> Result<Option<Dtypes>> {
        if let Some(dtypes) = self.user_loop_with_types(fixed)? {
            return Ok(Some(dtypes));
        }
        for types in &self.call.ufunc.types {
            if agree(types, fixed) && self.matches(types, None, fixed, &mut None) {
                return self.call.validated(self.dtypes(types)).map(Some);
            }
        }
        Ok(None)
    }

    /// `ufunc_loop_matches`: whether the operands can be cast to and from `types`.
    /// Those that the user fixed are taken for granted. `structured` has the dtypes of a
    /// loop for structured inputs. (NumPy ignores them for outputs, and only `unsafe`
    /// casts lead from a void dtype without fields to one with fields.)
    fn matches(
        &self,
        types: &[TypeNum],
        structured: Option<&[DType]>,
        fixed: &[Option<TypeNum>],
        uncastable: &mut UncastableOutput,
    ) -> bool {
        let Call {
            ufunc,
            casting,
            inputs,
            outputs,
            ..
        } = *self.call;
        let is_fixed = |i: usize| fixed.get(i).is_some_and(Option::is_some);
        for (i, input) in inputs.iter().enumerate() {
            if is_fixed(i) {
                continue;
            }
            let num = types[i];
            // Computing with objects is slow, and most ufuncs do not mean the same
            // for them. Ones that have only this loop do.
            if num.is_object() && !self.any_object && ufunc.types.len() > 1 {
                return false;
            }
            let to = match structured {
                Some(dtypes) if num == TypeNum::Void => &dtypes[i],
                _ => DType::builtin_ref(num),
            };
            let castable = if self.weak_scalars {
                can_cast_input(input, to, self.input_casting)
            } else {
                can_cast_types(input.dtype, to, self.input_casting)
            };
            if !castable {
                return false;
            }
        }
        for (i, output) in outputs.iter().enumerate() {
            let i = ufunc.nin + i;
            if let Some(output) = output
                && !is_fixed(i)
                && !can_cast_types(DType::builtin_ref(types[i]), output.dtype, casting)
            {
                uncastable.get_or_insert((types[i].char(), output.dtype.char()));
                return false;
            }
        }
        true
    }

    /// `set_ufunc_loop_data_types`: operands that already have the right type keep
    /// their dtype and what users attached to it, and pass it on to outputs.
    fn dtypes(&self, types: &[TypeNum]) -> Dtypes {
        let Call {
            ufunc,
            inputs,
            outputs,
            ..
        } = *self.call;
        let operands = inputs
            .iter()
            .map(Some)
            .chain(outputs.iter().map(Option::as_ref));
        types
            .iter()
            .zip(operands)
            .enumerate()
            .map(|(i, (&num, operand))| {
                let first = (i >= ufunc.nin).then(|| inputs.first()).flatten();
                match [operand, first]
                    .into_iter()
                    .flatten()
                    .find(|operand| operand.dtype.num() == num)
                {
                    Some(operand) => operand.dtype.to_native(),
                    None => DType::builtin(num),
                }
            })
            .collect()
    }
}

/// `PyArray_CanCastArrayTo`: like [`can_cast_types`], but Python scalars may be
/// cast to anything of their kind.
pub fn can_cast_input(input: &OperandType<'_>, to: &DType, casting: Casting) -> bool {
    if input.is_literal() {
        can_cast_pyscalar(&input.op_type(), to, casting)
    } else {
        can_cast_types(input.dtype, to, casting)
    }
}

/// `PyUFunc_ValidateCasting`
pub fn validate_casting(
    ufunc: &Ufunc,
    casting: Casting,
    inputs: &[OperandType<'_>],
    outputs: &[Option<OperandType<'_>>],
    dtypes: &[DType],
) -> Result<()> {
    for (index, (input, dtype)) in inputs.iter().zip(dtypes).enumerate() {
        if !input.dtype.ptr_eq(dtype) && !can_cast_input(input, dtype, casting) {
            return Err(Error::ufunc(UFuncError::InputCasting {
                ufunc: ufunc.name.to_string(),
                casting,
                from: input.dtype.clone(),
                to: dtype.clone(),
                index,
                nin: ufunc.nin,
            }));
        }
    }
    validate_output_casting(ufunc, casting, outputs, &dtypes[ufunc.nin..])
}

/// `PyUFunc_ValidateOutCasting`. `dtypes` are the loop's dtypes for the outputs.
pub fn validate_output_casting(
    ufunc: &Ufunc,
    casting: Casting,
    outputs: &[Option<OperandType<'_>>],
    dtypes: &[DType],
) -> Result<()> {
    for (i, (output, dtype)) in outputs.iter().zip(dtypes).enumerate() {
        if let Some(output) = output
            && !output.dtype.ptr_eq(dtype)
            && !can_cast_types(dtype, output.dtype, casting)
        {
            return Err(Error::ufunc(UFuncError::OutputCasting {
                ufunc: ufunc.name.to_string(),
                casting,
                from: dtype.clone(),
                to: output.dtype.clone(),
                index: ufunc.nin + i,
                nout: ufunc.nout,
            }));
        }
    }
    Ok(())
}
