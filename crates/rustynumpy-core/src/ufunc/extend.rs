//! What C extensions do to ufuncs beyond putting them together: adding loops for user-defined
//! and structured dtypes to finished ones (`PyUFunc_RegisterLoopForType`,
//! `PyUFunc_RegisterLoopForDescr`), exchanging loops (`PyUFunc_ReplaceLoopBySignature`), and
//! telling iterators to treat operands differently (`op_flags` and `iter_flags`). Ported from
//! `ufunc_object.c`.

use super::resolvers::Dtypes;
use super::{ArrayMethod, LoopData, LoopFn, Ufunc};
use crate::dtype::{DType, DTypeClass, TypeNum, can_cast_safely};
use crate::error::{Error, Result};
use crate::nditer::OpFlags;
use smallvec::SmallVec;
use std::cmp::Ordering;
use std::sync::atomic::{self, AtomicBool};
use std::sync::{Arc, PoisonError, RwLock};

type Types = SmallVec<[TypeNum; 4]>;

/// Loops that were exchanged after the ufunc had been put together.
#[derive(Default)]
pub(super) struct Replaced {
    /// Whether there are any. Calls of all other ufuncs do not have to look for the
    /// lock.
    any: AtomicBool,
    loops: RwLock<Vec<(Types, LoopFn, Option<LoopData>)>>,
}

impl Replaced {
    /// The loop to use instead of the one that a method has, and its data.
    #[inline]
    pub(super) fn get(&self, method: &ArrayMethod) -> Option<(LoopFn, Option<LoopData>)> {
        if !self.any.load(atomic::Ordering::Acquire) {
            return None;
        }
        let loops = self.loops.read().unwrap_or_else(PoisonError::into_inner);
        loops
            .iter()
            .find(|(types, ..)| classes_of(types).eq(method.classes.iter().copied()))
            .map(|(_, func, data)| (*func, data.clone()))
    }

    /// Sets the loop for these types, and returns what was set before. Without `data`, the
    /// new loop gets that of the old one.
    fn set(
        &self,
        types: &[TypeNum],
        method: &ArrayMethod,
        func: LoopFn,
        data: Option<Option<LoopData>>,
    ) -> Option<LoopFn> {
        let mut loops = self.loops.write().unwrap_or_else(PoisonError::into_inner);
        let current = loops.iter_mut().find(|(own, ..)| own[..] == *types);
        let old = match current {
            Some((_, current, current_data)) => {
                if let Some(data) = data {
                    *current_data = data;
                }
                Some(std::mem::replace(current, func))
            }
            None => {
                let data = data.unwrap_or_else(|| method.data.clone());
                loops.push((types.into(), func, data));
                None
            }
        };
        self.any.store(true, atomic::Ordering::Release);
        old
    }
}

/// Loops that are tried if one of the operands has a certain type, before any other loops
/// (`userloops`). That type is user-defined or `void`.
#[derive(Default)]
pub(super) struct UserLoops {
    any: AtomicBool,
    /// Lists are copied when they are changed while a search goes through them.
    by_type: RwLock<Vec<(TypeNum, Arc<Vec<UserLoop>>)>>,
}

#[derive(Clone)]
pub(super) struct UserLoop {
    pub types: Types,
    /// The dtypes of loops from [`Ufunc::add_structured_loop`].
    pub dtypes: Option<Dtypes>,
}

impl UserLoops {
    #[inline]
    pub(super) fn is_empty(&self) -> bool {
        !self.any.load(atomic::Ordering::Acquire)
    }

    /// The loops for operands of this type, in the order in which to try them.
    pub(super) fn of(&self, num: TypeNum) -> Arc<Vec<UserLoop>> {
        let lists = self.by_type.read().unwrap_or_else(PoisonError::into_inner);
        let own = lists.iter().find(|(own, _)| *own == num);
        own.map(|(_, loops)| loops.clone()).unwrap_or_default()
    }

    /// Adds a loop unless there is one for equivalent types, and returns whether it did.
    fn add(&self, num: TypeNum, new: UserLoop) -> bool {
        // Comparing types may look for casts, and must not wait for this lock.
        loop {
            let old = self.of(num);
            let mut following = old
                .iter()
                .map(|other| compare(&other.types, &new.types))
                .enumerate()
                .skip_while(|(_, order)| order.is_lt());
            let position = match following.next() {
                Some((_, Ordering::Equal)) => return false,
                Some((position, _)) => position,
                None => old.len(),
            };
            let mut lists = self.by_type.write().unwrap_or_else(PoisonError::into_inner);
            match lists.iter_mut().find(|(own, _)| *own == num) {
                None => lists.push((num, Arc::new(vec![new]))),
                Some((_, loops)) if Arc::ptr_eq(loops, &old) => {
                    drop(old);
                    Arc::make_mut(loops).insert(position, new);
                }
                // Somebody else was faster.
                Some(_) => continue,
            }
            self.any.store(true, atomic::Ordering::Release);
            return true;
        }
    }
}

fn classes_of(types: &[TypeNum]) -> impl Iterator<Item = DTypeClass> {
    types.iter().map(|&num| DTypeClass::Num(num))
}

/// Whether type resolvers have to try the loop `other` before a new one: they do if the
/// first type that differs can be cast to that of the new loop (`cmp_arg_types`). Loops
/// with equivalent types are equal, whatever the fields of their dtypes are.
fn compare(other: &[TypeNum], new: &[TypeNum]) -> Ordering {
    for (&other, &new) in other.iter().zip(new) {
        if DType::builtin_ref(other).equiv(DType::builtin_ref(new)) {
            continue;
        }
        return match can_cast_safely(other, new) {
            true => Ordering::Less,
            false => Ordering::Greater,
        };
    }
    Ordering::Equal
}

impl Ufunc {
    /// Teaches the ufunc to compute with a user-defined type (`PyUFunc_RegisterLoopForType`).
    ///
    /// `types` has the type of every operand. The loop is used for operands of exactly these
    /// types. If an operand has the type `main`, others are cast to those of the loop where
    /// that is safe. `main` can only be a [legacy](crate::dtype::user::LegacyClass) type, or
    /// `void`. A loop that was already registered for the same types is replaced.
    ///
    /// ```
    /// # use rustynumpy_core::dtype::user::{ElementFns, Layout, LegacyClass, register};
    /// # use rustynumpy_core::ufunc::{LoopFn, registry};
    /// /// Adds hours modulo 12.
    /// unsafe fn add_hours(args: &[*mut u8], dims: &[isize], steps: &[isize]) {
    ///     for i in 0..dims[0] {
    ///         let [a, b, sum] = [0, 1, 2].map(|k| args[k].wrapping_offset(i * steps[k]));
    ///         // SAFETY: loops get one element for every operand and step.
    ///         unsafe { sum.write((a.read() + b.read()) % 12) };
    ///     }
    /// }
    ///
    /// let class = LegacyClass::new("hour", b'V', b'h', ElementFns::default());
    /// // SAFETY: the class has no functions, and the loop works for any bytes.
    /// unsafe {
    ///     let hour = register(class, Layout::of::<u8>())?;
    ///     let add = registry::get("add").unwrap();
    ///     add.register_loop(hour, &[hour; 3], LoopFn::Kernel(add_hours), None)?;
    /// }
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    ///
    /// # Safety
    /// The loop must be sound for any aligned elements of these types.
    pub unsafe fn register_loop(
        &self,
        main: TypeNum,
        types: &[TypeNum],
        func: LoopFn,
        data: Option<LoopData>,
    ) -> Result<()> {
        debug_assert_eq!(types.len(), self.nargs(), "{}", self.name);
        if main != TypeNum::Void && !(main.is_user() && main.is_legacy()) {
            return Err(Error::type_("unknown user-defined type"));
        }
        let classes: SmallVec<[DTypeClass; 4]> = classes_of(types).collect();
        match self.method_for(&classes) {
            // SAFETY: forwarded from the caller.
            None => unsafe { self.add_method(self.wrap_loop(types, func, data)) },
            // Methods of other kinds do not take their loop from here.
            Some(method) if method.func.is_some() => {
                self.replaced.set(types, method, func, Some(data));
            }
            Some(_) => return Err(self.incompatible_loop(&classes)),
        }
        let types = types.into();
        self.user_loops.add(
            main,
            UserLoop {
                types,
                dtypes: None,
            },
        );
        Ok(())
    }

    /// Adds a loop for exactly these dtypes, one per operand (`PyUFunc_RegisterLoopForDescr`).
    /// At least one of them has to be structured, or else void or user-defined. Calls cast
    /// their operands to these dtypes, if that is safe.
    ///
    /// Fails if there already is a loop for the same types. Which structured dtype an
    /// operand has does not take part in the choice of a loop.
    ///
    /// # Safety
    /// The loop must be sound for any aligned elements of these dtypes.
    pub unsafe fn add_structured_loop(
        &self,
        dtypes: &[DType],
        func: LoopFn,
        data: Option<LoopData>,
    ) -> Result<()> {
        debug_assert_eq!(dtypes.len(), self.nargs(), "{}", self.name);
        let types: Types = dtypes.iter().map(DType::num).collect();
        let is_main = |num: &TypeNum| *num == TypeNum::Void || num.is_user() && num.is_legacy();
        let Some(main) = types.iter().copied().find(is_main) else {
            return Err(Error::type_("unknown user-defined type"));
        };
        let loops = self.user_loops.of(main);
        if loops
            .iter()
            .any(|other| compare(&other.types, &types).is_eq())
        {
            return Err(Error::runtime("loop already registered"));
        }
        let classes: SmallVec<[DTypeClass; 4]> = classes_of(&types).collect();
        if self.method_for(&classes).is_some() {
            return Err(self.incompatible_loop(&classes));
        }
        let new = UserLoop {
            types: types.clone(),
            dtypes: Some(Dtypes::from(dtypes)),
        };
        if !self.user_loops.add(main, new) {
            return Err(Error::runtime("loop already registered"));
        }
        // SAFETY: forwarded from the caller.
        unsafe { self.add_method(self.wrap_loop(&types, func, data)) };
        Ok(())
    }

    #[cold]
    fn incompatible_loop(&self, classes: &[DTypeClass]) -> Error {
        Error::type_(format!(
            "A non-compatible loop was already registered for ufunc {} and DTypes {}.",
            self.name,
            super::dispatch::class_tuple(classes)
        ))
    }

    /// Exchanges the loop for some of the ufunc's [`types`](Ufunc::types), and returns
    /// the one that was used until now. `None` if there is no loop for these types.
    ///
    /// Calls that are already running finish with the old loop. The new one gets the data
    /// that belongs to the old one, and is expected to raise floating point errors.
    ///
    /// # Safety
    /// The loop must be sound for any aligned elements of these types.
    pub unsafe fn replace_loop(&self, types: &[TypeNum], func: LoopFn) -> Option<LoopFn> {
        if !self.types.iter().any(|own| own[..] == *types) {
            return None;
        }
        let classes: SmallVec<[DTypeClass; 4]> = classes_of(types).collect();
        let method = self.method_for(&classes)?;
        let original = method.func?;
        Some(
            self.replaced
                .set(types, method, func, None)
                .unwrap_or(original),
        )
    }

    /// Install a replacement together with its own dispatch context. In
    /// particular, C callbacks retain the original opaque data pointer but
    /// require a Rust adapter to track the selected function as well.
    ///
    /// # Safety
    /// The callback and its data must implement the selected signature and
    /// remain valid throughout calls, including calls on other threads.
    pub unsafe fn replace_loop_with_data(
        &self,
        types: &[TypeNum],
        func: LoopFn,
        data: Option<LoopData>,
    ) -> bool {
        if !self.types.iter().any(|own| own[..] == *types) {
            return false;
        }
        let classes: SmallVec<[DTypeClass; 4]> = classes_of(types).collect();
        let Some(method) = self.method_for(&classes) else {
            return false;
        };
        self.replaced.set(types, method, func, Some(data));
        true
    }

    /// The flags with which an iterator gets operand `i`, for a kind of call that usually
    /// has the flags `usual` for it (`_ufunc_setup_flags`).
    pub(super) fn operand_flags(&self, i: usize, usual: OpFlags) -> OpFlags {
        let own = self.op_flags.get(i).copied().unwrap_or_default();
        if i >= self.nin {
            return if own == OpFlags::NONE { usual } else { own };
        }
        let flags = own | usual;
        if flags.intersects(OpFlags::READWRITE | OpFlags::WRITEONLY) {
            flags.without(OpFlags::READONLY)
        } else {
            flags
        }
    }
}
