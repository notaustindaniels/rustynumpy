//! The linear search through the rows of a ufunc (`linear_search_type_resolver`,
//! `type_tuple_type_resolver` in `ufunc_type_resolution.c`).

use std::sync::Arc;

use smallvec::SmallVec;

use super::super::{LoopData, LoopDef, TypeQuery, UFunc};
use super::Dtypes;
use super::casting::{can_cast_operand, validate_casting};
use crate::args::Casting;
use crate::dtype::{DType, DTypeClass, TypeNum, can_cast_dtypes};
use crate::error::Result;
use crate::{bail, err};

/// `PyUFunc_DefaultTypeResolver`
pub(super) fn default(ufunc: &UFunc, query: &TypeQuery) -> Result<Dtypes> {
    let signature = specified(ufunc, query)?;
    let search = Search {
        ufunc,
        query,
        // Stricter for inputs, so that no integer loop is chosen for floats.
        input_casting: match query.casting {
            Casting::No | Casting::Equiv => query.casting,
            _ => Casting::Safe,
        },
        any_object: query.operands.iter().flatten().any(|d| d.num() == TypeNum::Object),
        weak_adapts: weak_numbers_adapt(ufunc, query),
    };
    match signature {
        None => search.first_match(),
        Some(signature) => search.first_match_of(signature),
    }
}

/// Classes of `signature=`, one per operand (`None`: not specified), or `None` if
/// nothing was specified.
pub(super) fn specified<'a>(
    ufunc: &UFunc,
    query: &TypeQuery<'a>,
) -> Result<Option<&'a [Option<DTypeClass>]>> {
    if query.signature.iter().all(Option::is_none) {
        return Ok(None);
    }
    if query.signature.len() != ufunc.nargs() {
        bail!(
            Value,
            "a type-tuple must be specified of length {} for ufunc '{}'",
            ufunc.nargs(),
            ufunc.name()
        );
    }
    if !query.signature.iter().flatten().all(|c| c.is_legacy()) {
        bail!(
            Runtime,
            "Internal NumPy error: new DType in signature not yet supported. (This should be \
             unreachable code!)"
        );
    }
    Ok(Some(query.signature))
}

/// Do plain numbers take the dtype of the loop, or are they as strict as arrays? The
/// latter if they are of a higher kind than all arrays, as in `int8_array * 1.5`
/// (`should_use_min_scalar_weak_literals`).
fn weak_numbers_adapt(ufunc: &UFunc, query: &TypeQuery) -> bool {
    // bool, integer, inexact, others
    let rank = |d: &DType| match d.kind() {
        'b' => 0,
        'u' | 'i' => 1,
        'f' | 'c' => 2,
        _ => 3,
    };
    let (mut arrays, mut numbers) = (None, None);
    for (i, op) in query.operands.iter().enumerate().take(ufunc.nin()) {
        let Some(op) = op else { continue };
        let max = if query.is_weak(i) { &mut numbers } else { &mut arrays };
        *max = (*max).max(Some(rank(op)));
    }
    arrays.is_some() && arrays >= numbers
}

/// Classes that a loop has to be checked for; `None` if the user asked for them.
type Unchecked = SmallVec<[Option<DTypeClass>; 4]>;

struct Search<'a> {
    ufunc: &'a UFunc,
    query: &'a TypeQuery<'a>,
    input_casting: Casting,
    any_object: bool,
    weak_adapts: bool,
}

/// Type characters of the first result that could not be stored in its output.
type BadOutput = Option<(char, char)>;

impl Search<'_> {
    fn operand(&self, i: usize) -> Option<&DType> {
        self.query.operands.get(i).and_then(Option::as_ref)
    }

    /// Classes of the operands that loops can be registered for at run time, each once
    /// unless another one comes between.
    fn user_classes(&self, limit: usize, void: bool) -> Vec<DTypeClass> {
        let mut classes: Vec<DTypeClass> = Vec::new();
        for op in self.query.operands.iter().take(limit) {
            // NumPy does not look at the operands after the first missing one.
            let Some(op) = op else { break };
            let class = op.class();
            let wanted = matches!(class, DTypeClass::User(_)) || (void && class == TypeNum::Void);
            if wanted && classes.last() != Some(&class) {
                classes.push(class);
            }
        }
        classes
    }

    /// Loops registered at run time for `class`, in search order. They are cloned
    /// because casting checks may call foreign code, which must not run under a lock.
    fn user_loops(&self, class: DTypeClass) -> Vec<Arc<LoopDef>> {
        let all = self.ufunc.user.read().unwrap_or_else(|e| e.into_inner());
        all.iter().filter(|def| def.types.contains(&class)).cloned().collect()
    }

    /// `linear_search_type_resolver`
    fn first_match(&self) -> Result<Dtypes> {
        let nargs = self.ufunc.nargs();
        let mut bad_output = None;
        for class in self.user_classes(nargs, true) {
            for def in self.user_loops(class) {
                let types: Unchecked = def.types.iter().copied().map(Some).collect();
                let instances = StructLoop::of(&def).map(|s| &s.dtypes[..]);
                if self.matches(&types, instances, &mut bad_output) {
                    return Ok(match instances {
                        Some(dtypes) => dtypes.into(),
                        None => self.loop_dtypes(&def.types)?,
                    });
                }
            }
        }
        bad_output = None;
        for row in &self.ufunc.rows {
            let types: Unchecked = row.types().iter().copied().map(Some).collect();
            if self.matches(&types, None, &mut bad_output) {
                return self.loop_dtypes(row.types());
            }
        }
        let name = self.ufunc.name();
        Err(match bad_output {
            Some((from, to)) => err!(
                Type,
                "ufunc '{name}' output (typecode '{from}') could not be coerced to provided \
                 output parameter (typecode '{to}') according to the casting rule ''{}''",
                self.query.casting
            ),
            None => err!(
                Type,
                "ufunc '{name}' not supported for the input types, and the inputs could not be \
                 safely coerced to any supported types according to the casting rule ''{}''",
                self.input_casting
            ),
        })
    }

    /// `type_tuple_type_resolver`
    fn first_match_of(&self, signature: &[Option<DTypeClass>]) -> Result<Dtypes> {
        if let Some(found) = self.first_match_with(signature)? {
            return Ok(found);
        }
        // `dtype=` fixes the outputs only. If all of them have one class, the inputs may
        // be meant to have it, too: `nextafter(1., inf, dtype=float32)`.
        let (_, outputs) = signature.split_at(self.ufunc.nin());
        if let Some(&Some(class)) = outputs.first()
            && outputs.iter().all(|&c| c == Some(class))
        {
            let filled: Unchecked = signature.iter().map(|c| c.or(Some(class))).collect();
            if let Some(found) = self.first_match_with(&filled)? {
                return Ok(found);
            }
        }
        bail!(
            Type,
            "No loop matching the specified signature and casting was found for ufunc {}",
            self.ufunc.name()
        )
    }

    /// `type_tuple_type_resolver_core`
    fn first_match_with(&self, signature: &[Option<DTypeClass>]) -> Result<Option<Dtypes>> {
        // What remains to be checked if the loop has the classes asked for.
        let unchecked = |types: &[DTypeClass]| -> Option<Unchecked> {
            let mut rest = Unchecked::new();
            for (&class, wanted) in types.iter().zip(signature) {
                match wanted {
                    None => rest.push(Some(class)),
                    Some(wanted) if *wanted == class => rest.push(None),
                    Some(_) => return None,
                }
            }
            Some(rest)
        };
        let finish = |types: &[DTypeClass]| {
            let TypeQuery { casting, operands, weak, .. } = *self.query;
            let dtypes = self.loop_dtypes(types)?;
            validate_casting(self.ufunc, casting, operands, weak, &dtypes)?;
            Ok(Some(dtypes))
        };
        for class in self.user_classes(self.ufunc.nin(), false) {
            for def in self.user_loops(class) {
                let Some(types) = unchecked(&def.types) else { continue };
                if !self.matches(&types, None, &mut None) {
                    bail!(
                        Type,
                        "found a user loop for ufunc '{}' matching the type-tuple, but the inputs \
                         and/or outputs could not be cast according to the casting rule",
                        self.ufunc.name()
                    );
                }
                return finish(&def.types);
            }
        }
        for row in &self.ufunc.rows {
            let Some(types) = unchecked(row.types()) else { continue };
            if self.matches(&types, None, &mut None) {
                return finish(row.types());
            }
        }
        Ok(None)
    }

    /// `ufunc_loop_matches`. `instances` are the dtypes of a loop for structures.
    fn matches(
        &self,
        types: &[Option<DTypeClass>],
        instances: Option<&[DType]>,
        bad_output: &mut BadOutput,
    ) -> bool {
        let (inputs, outputs) = types.split_at(self.ufunc.nin());
        for (i, class) in inputs.iter().enumerate() {
            // Nobody wants the slow object loop unless there are objects, or nothing else.
            if *class == Some(TypeNum::Object.into())
                && !self.any_object
                && self.ufunc.rows.len() > 1
            {
                return false;
            }
            let (Some(class), Some(from)) = (class, self.operand(i)) else { continue };
            let to = match instances {
                Some(dtypes) if *class == TypeNum::Void => dtypes[i].clone(),
                _ => class.default_dtype(),
            };
            let weak = self.weak_adapts && self.query.is_weak(i);
            if !can_cast_operand(from, weak, &to, self.input_casting) {
                return false;
            }
        }
        for (class, i) in outputs.iter().zip(inputs.len()..) {
            let (Some(class), Some(to)) = (class, self.operand(i)) else { continue };
            let from = class.default_dtype();
            if !can_cast_dtypes(&from, to, self.query.casting) {
                bad_output.get_or_insert((from.char(), to.char()));
                return false;
            }
        }
        true
    }

    /// Dtypes for a loop with these classes: those of the operands where the class
    /// agrees, because they may carry metadata (`set_ufunc_loop_data_types`).
    fn loop_dtypes(&self, types: &[DTypeClass]) -> Result<Dtypes> {
        let same = |i: usize, class: DTypeClass| self.operand(i).filter(|d| d.class() == class);
        let dtype = |(i, &class): (usize, &DTypeClass)| {
            let first = if i >= self.ufunc.nin() { same(0, class) } else { None };
            same(i, class).or(first).map_or_else(|| Ok(class.default_dtype()), DType::canonical)
        };
        types.iter().enumerate().map(dtype).collect()
    }
}

/// Data of a loop for certain structured dtypes (`PyUFunc_RegisterLoopForDescr`). Put it
/// into [`LoopDef::data`]: the class `Void` alone does not tell which fields the loop
/// expects.
pub struct StructLoop {
    /// Dtype of every operand.
    pub dtypes: Dtypes,
    /// What the kernel itself needs.
    pub data: LoopData,
}

impl StructLoop {
    /// The data that `def` was registered with, if it is a loop for structures.
    pub fn of(def: &LoopDef) -> Option<&StructLoop> {
        match &def.data {
            LoopData::Dyn(data) => data.downcast_ref(),
            _ => None,
        }
    }
}
