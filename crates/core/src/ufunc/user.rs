//! Loops and promoters added at run time (`PyUFunc_RegisterLoopForType`,
//! `PyUFunc_AddLoop`, `PyUFunc_AddPromoter`).

use std::sync::{Arc, PoisonError};

use smallvec::SmallVec;

use super::dispatch::tuple_text;
use super::reduce::with_identity;
use super::resolve::StructLoop;
use super::{LoopDef, PromoteFn, Promoter, UFunc};
use crate::args::Casting;
use crate::bail;
use crate::cast::cast_info;
use crate::dtype::{ClassPattern, DTypeClass, TypeNum};
use crate::error::Result;

/// What [`UFunc::add_loop`] and [`UFunc::add_promoter`] add. The order counts:
/// of two equal entries the first one is used.
#[derive(Clone)]
pub(crate) enum Extra {
    Loop(Arc<LoopDef>),
    Promoter(Promoter),
}

impl Extra {
    fn has_types(&self, types: &[ClassPattern]) -> bool {
        match self {
            Extra::Loop(d) => patterns(&d.types)[..] == *types,
            Extra::Promoter(p) => p.types[..] == *types,
        }
    }
}

fn patterns(types: &[DTypeClass]) -> SmallVec<[ClassPattern; 4]> {
    types.iter().map(|t| ClassPattern::Is(*t)).collect()
}

/// A tuple of classes as Python prints it.
pub(super) fn describe(types: &[ClassPattern]) -> String {
    tuple_text(types.iter().map(|p| match p {
        ClassPattern::Is(c) => Some(c.to_string()),
        ClassPattern::Any => None,
        ClassPattern::AnyInteger => Some("<class 'numpy.dtypes._IntegerAbstractDType'>".into()),
        ClassPattern::AnyFloat => Some("<class 'numpy.dtypes._FloatAbstractDType'>".into()),
        ClassPattern::AnyComplex => Some("<class 'numpy.dtypes._ComplexAbstractDType'>".into()),
    }))
}

/// Order of the loops of one user dtype: before the first one whose classes it can be
/// cast to safely (`cmp_arg_types`).
fn goes_before(new: &LoopDef, old: &LoopDef) -> bool {
    for (old, new) in old.types.iter().zip(&new.types) {
        let (old, new) = (old.default_dtype(), new.default_dtype());
        if !old.is_equivalent(&new) {
            let cast = cast_info(&old, &new);
            return !matches!(cast, Ok(Some(c)) if Casting::Safe.allows(&c));
        }
    }
    true
}

impl UFunc {
    /// Loops of [`UFunc::register_loop`]. The type resolvers search them before the
    /// rows.
    fn user_loops(&self) -> Vec<Arc<LoopDef>> {
        self.user.read().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Everything that was added at run time, in the order of the search. Cloned, so
    /// that no lock is held while foreign code runs.
    pub(super) fn run_time_entries(&self) -> (Vec<Arc<LoopDef>>, Vec<Extra>) {
        let user = self.user_loops();
        (user, self.extra.read().unwrap_or_else(PoisonError::into_inner).clone())
    }

    /// Add an old style loop for a user dtype (`PyUFunc_RegisterLoopForType`), or
    /// replace the one with the same classes. `usertype` is the user dtype, or
    /// `void` for loops on structured dtypes (see [`StructLoop`]).
    ///
    /// The loop takes part in the old promotion rules: it is also found for operands
    /// that can be cast to its classes safely.
    ///
    pub fn register_loop(&self, usertype: DTypeClass, def: LoopDef) -> Result<()> {
        let known = match usertype {
            DTypeClass::User(u) => u.get().is_legacy(),
            other => other == TypeNum::Void,
        };
        if !known {
            bail!(Type, "unknown user-defined type");
        }
        self.check_length(def.types.len())?;
        if let Some(structures) = StructLoop::of(&def) {
            self.check_length(structures.dtypes.len())?;
        }
        let def = with_identity(def, &self.identity);
        let types = patterns(&def.types);
        // Settled before the lock is taken, because it may ask the user dtypes.
        let place = |all: &[Arc<LoopDef>]| {
            let mut same_type = all.iter().enumerate().filter(|(_, d)| d.types.contains(&usertype));
            same_type.find(|(_, d)| goes_before(&def, d)).map_or(all.len(), |(i, _)| i)
        };
        let mut before = self.user_loops();
        loop {
            let at = place(&before);
            let mut user = self.user.write().unwrap_or_else(PoisonError::into_inner);
            let unchanged = user.len() == before.len()
                && user.iter().zip(&before).all(|(a, b)| Arc::ptr_eq(a, b));
            if !unchanged {
                before = user.clone();
                continue;
            }
            // A new style loop is not replaced by an old style one.
            let blocked = self.methods.iter().any(|d| d.types == def.types)
                || self.promoters.iter().any(|p| p.types == types)
                || (self.extra.read().unwrap_or_else(PoisonError::into_inner))
                    .iter()
                    .any(|e| e.has_types(&types));
            if blocked {
                drop(user);
                bail!(
                    Type,
                    "A non-compatible loop was already registered for ufunc {} and DTypes {}.",
                    self.name,
                    describe(&types)
                );
            }
            match user.iter().position(|d| d.types == def.types) {
                Some(old) => user[old] = Arc::new(def),
                None => user.insert(at, Arc::new(def)),
            }
            break;
        }
        self.cache.invalidate();
        Ok(())
    }

    /// Add a loop (`PyUFunc_AddLoop`). It is found by exact match or through
    /// promoters only.
    pub fn add_loop(&self, def: LoopDef) -> Result<()> {
        self.add_extra(patterns(&def.types), Extra::Loop(Arc::new(def)))
    }

    /// Add a promoter for the operands that match `types` (`PyUFunc_AddPromoter`).
    pub fn add_promoter(
        &self,
        types: impl IntoIterator<Item = ClassPattern>,
        func: PromoteFn,
    ) -> Result<()> {
        let types: SmallVec<[ClassPattern; 4]> = types.into_iter().collect();
        self.add_extra(types.clone(), Extra::Promoter(Promoter { types, func }))
    }

    fn check_length(&self, n: usize) -> Result<()> {
        if n != self.nargs() {
            bail!(Type, "DType tuple length does not match ufunc number of operands");
        }
        Ok(())
    }

    fn add_extra(&self, types: SmallVec<[ClassPattern; 4]>, new: Extra) -> Result<()> {
        self.check_length(types.len())?;
        let same = |t: &[DTypeClass]| patterns(t) == types;
        {
            // Everyone who needs both locks takes them in this order.
            let user = self.user.read().unwrap_or_else(PoisonError::into_inner);
            let mut extra = self.extra.write().unwrap_or_else(PoisonError::into_inner);
            let known = self.rows.iter().any(|r| same(r.types()))
                || self.methods.iter().any(|d| same(&d.types))
                || self.promoters.iter().any(|p| p.types == types)
                || user.iter().any(|d| same(&d.types))
                || extra.iter().any(|e| e.has_types(&types));
            if !known {
                extra.push(new);
                drop(extra);
                self.cache.invalidate();
                return Ok(());
            }
        }
        bail!(
            Type,
            "A loop/promoter has already been registered with '{}' for {}",
            self.name,
            describe(&types)
        )
    }
}
