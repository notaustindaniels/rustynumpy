//! Finding the implementation for the operands of a call (`dispatching.cpp`).
//!
//! The lookup is by dtype class: first among the results of earlier calls, then
//! among the registered methods and promoters, where the most specific match
//! wins. If nothing matches, the type resolvers in [`super::resolvers`] choose
//! other classes, for which there is a method.

use super::resolvers;
use super::{ArrayMethod, ClassPattern, Implementation, Promoter, Ufunc};
use crate::dtype::{DType, DTypeClass, OpType, TypeNum};
use crate::error::{Error, ErrorKind, LoopOperand, Result, UFuncError};
use crate::flags::Casting;
use smallvec::SmallVec;
use std::fmt;
use std::ptr;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicPtr, Ordering};

/// One class per operand. `None` for outputs that do not matter, and for the
/// first operand of a reduction.
pub type Classes = SmallVec<[Option<DTypeClass>; 4]>;

/// What dispatching has to know about an operand.
#[derive(Clone, Copy, Debug)]
pub struct OperandType<'a> {
    /// For Python scalars, the dtype they have as arrays.
    pub dtype: &'a DType,
    /// The dtype's class, or the abstract class of a Python scalar.
    pub class: DTypeClass,
}

impl<'a> OperandType<'a> {
    pub fn new(dtype: &'a DType) -> OperandType<'a> {
        OperandType {
            dtype,
            class: DTypeClass::Num(dtype.num()),
        }
    }

    /// A Python `int`, `float` or `complex`.
    pub fn literal(class: DTypeClass) -> OperandType<'static> {
        OperandType {
            dtype: DType::builtin_ref(class.default_num()),
            class,
        }
    }

    pub fn is_literal(&self) -> bool {
        !matches!(self.class, DTypeClass::Num(_))
    }

    /// The operand for [`crate::dtype::result_type`].
    pub fn op_type(&self) -> OpType {
        match self.class {
            DTypeClass::Num(_) => OpType::Concrete(self.dtype.clone()),
            DTypeClass::PyInt => OpType::PyInt,
            DTypeClass::PyFloat => OpType::PyFloat,
            DTypeClass::PyComplex => OpType::PyComplex,
        }
    }
}

/// Finds the method for a call (`promote_and_get_ufuncimpl`).
///
/// `operands` has an entry for every operand, `None` where outputs are missing.
/// `signature` holds the classes fixed by the user; afterwards it has those of
/// the method. `for_reduction` makes sure that the first operand has the
/// output's class; the first operand is then the output, or missing.
pub fn find_method<'u>(
    ufunc: &'u Ufunc,
    operands: &[Option<OperandType<'_>>],
    signature: &mut [Option<DTypeClass>],
    mut for_reduction: bool,
) -> Result<&'u ArrayMethod> {
    let nin = ufunc.nin;
    let mut classes: Classes = operands
        .iter()
        .map(|operand| operand.map(|operand| operand.class))
        .collect();
    loop {
        let mut legacy_is_possible = true;
        for i in 0..classes.len() {
            if let Some(fixed) = signature[i] {
                classes[i] = Some(fixed);
            } else if i >= nin {
                // Outputs do not take part. They are cast to if need be.
                classes[i] = None;
            }
            let is_scalar =
                signature[i].is_none() && operands[i].is_some_and(|operand| operand.is_literal());
            if classes[i].is_some_and(|class| !is_legacy(class)) && !is_scalar {
                legacy_is_possible = false;
            }
        }
        let found = lookup(ufunc, operands, signature, &classes, legacy_is_possible, 0)
            .and_then(|found| found.ok_or_else(|| no_loop(ufunc, &classes)))
            .map_err(|error| match error.kind() {
                // Not finding a common dtype means not finding a loop.
                ErrorKind::DTypePromotion => no_loop(ufunc, &classes).caused_by(error),
                _ => error,
            });
        let method = ufunc.method_at(found?);
        if for_reduction && signature[0].is_none() && method.classes[0] != method.classes[2] {
            // Only the logical ufuncs get here. The output's class is right, so
            // the input has to be cast to it.
            signature[0] = Some(method.classes[2]);
            for_reduction = false;
            continue;
        }
        for (fixed, &class) in signature.iter_mut().zip(&method.classes) {
            if *fixed.get_or_insert(class) != class {
                // The cache may know a loop from a call without this signature.
                return Err(no_loop(ufunc, &classes));
            }
        }
        return Ok(method);
    }
}

/// The method that an earlier call has found for these classes of operands, which are
/// `None` for outputs. A call without a signature will use it, too.
#[inline]
pub(super) fn known_method(
    ufunc: &Ufunc,
    classes: impl Iterator<Item = Option<DTypeClass>>,
) -> Option<&ArrayMethod> {
    let position = ufunc.cache.get(Cache::key(classes)?)?;
    Some(ufunc.method_at(position))
}

/// Whether a class has a counterpart in the type resolvers.
fn is_legacy(class: DTypeClass) -> bool {
    matches!(class, DTypeClass::Num(num) if num.is_legacy())
}

#[cold]
fn no_loop(ufunc: &Ufunc, classes: &[Option<DTypeClass>]) -> Error {
    let operands = classes
        .iter()
        .map(|class| class.map_or(LoopOperand::Open, LoopOperand::Class))
        .collect();
    Error::ufunc(UFuncError::NoLoop {
        ufunc: ufunc.name.to_string(),
        nin: ufunc.nin,
        operands,
    })
}

/// How often promoters may follow one another before this counts as a loop.
const MAX_PROMOTIONS: usize = 100;

/// Finds the position of a method for `classes`, and remembers it
/// (`promote_and_get_info_and_ufuncimpl`).
fn lookup(
    ufunc: &Ufunc,
    operands: &[Option<OperandType<'_>>],
    signature: &mut [Option<DTypeClass>],
    classes: &[Option<DTypeClass>],
    legacy_is_possible: bool,
    depth: usize,
) -> Result<Option<usize>> {
    let key = Cache::key(classes.iter().copied());
    if let Some(found) = key.and_then(|key| ufunc.cache.get(key)) {
        return Ok(Some(found));
    }
    let remember = |position| {
        if let Some(key) = key {
            ufunc.cache.insert(key, position);
        }
    };
    let best = best_match(ufunc, classes, false)?;
    let promoter = match best {
        Some((position, Implementation::Method(_))) => {
            remember(position);
            return Ok(Some(position));
        }
        Some((_, Implementation::Promoter(promoter))) => Some(promoter),
        None => None,
    };
    let is_reduction = matches!(classes, [None, _, _]) && ufunc.nin == 2;
    if (promoter.is_some() || is_reduction)
        && let Some(promoted) = promote(ufunc, promoter, classes, signature)?
    {
        if depth == MAX_PROMOTIONS {
            return Err(Error::new(
                ErrorKind::Recursion,
                "maximum recursion depth exceeded during ufunc promotion.",
            ));
        }
        if let Some(found) = lookup(ufunc, operands, signature, &promoted, false, depth + 1)? {
            remember(found);
            return Ok(Some(found));
        }
    }
    if !legacy_is_possible || (ufunc.types.is_empty() && ufunc.user_loops.is_empty()) {
        return Ok(None);
    }

    // Casting plays no role yet: what matters is which loop would be used.
    let fixed = type_tuple(signature);
    let dtypes = resolvers::resolve(ufunc, Casting::Unsafe, operands, fixed.as_deref())?;
    let resolved: Classes = dtypes
        .iter()
        .map(|dtype| Some(DTypeClass::Num(dtype.num())))
        .collect();
    // The resolvers for datetimes ignore the signature, which is then changed.
    let mut follows_signature = true;
    for (fixed, class) in signature.iter_mut().zip(&resolved) {
        if fixed.is_some() && fixed != class {
            *fixed = *class;
            follows_signature = false;
        }
    }
    let found = lookup(ufunc, operands, signature, &resolved, false, depth)?;
    if let Some(found) = found
        && follows_signature
    {
        remember(found);
    }
    Ok(found)
}

/// The signature in terms of the type resolvers, if anything is fixed
/// (`_make_new_typetup`).
fn type_tuple(signature: &[Option<DTypeClass>]) -> Option<SmallVec<[Option<TypeNum>; 4]>> {
    let num = |class: &Option<DTypeClass>| match class {
        Some(DTypeClass::Num(num)) => Some(*num),
        _ => None,
    };
    signature
        .iter()
        .any(Option::is_some)
        .then(|| signature.iter().map(num).collect())
}

/// Other classes to look for (`call_promoter_and_recurse`). Without a promoter,
/// this is a reduction, whose missing first operand follows the second.
fn promote(
    ufunc: &Ufunc,
    promoter: Option<&Promoter>,
    classes: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let Some(promoter) = promoter else {
        return Ok(Some(
            std::iter::once(classes[1])
                .chain(classes[1..].iter().copied())
                .collect(),
        ));
    };
    let promoted: Option<Classes> = (promoter.promote)(ufunc, classes, signature)?
        .map(|classes| classes.into_iter().map(Some).collect());
    // Looking for the same classes again would not end.
    Ok(promoted.filter(|promoted| promoted[..] != *classes))
}

/// The most specific implementation that accepts `classes`, and its position
/// (`resolve_implementation_info`).
fn best_match<'u>(
    ufunc: &'u Ufunc,
    classes: &[Option<DTypeClass>],
    only_promoters: bool,
) -> Result<Option<(usize, &'u Implementation)>> {
    let mut best: Option<(usize, &Implementation)> = None;
    for (position, implementation) in ufunc.implementations().enumerate() {
        if only_promoters && matches!(implementation, Implementation::Method(_)) {
            continue;
        }
        if !classes
            .iter()
            .enumerate()
            .all(|(i, class)| accepts(implementation, i, *class, ufunc.nin))
        {
            continue;
        }
        let Some((_, previous)) = best else {
            best = Some((position, implementation));
            continue;
        };
        match prefer_new(previous, implementation, classes, ufunc.nin)? {
            Some(true) => best = Some((position, implementation)),
            Some(false) => {}
            // Promoters are meant to settle such cases.
            None if !only_promoters => return best_match(ufunc, classes, true),
            None => {
                return Err(Error::runtime(format!(
                    "Could not find a loop for the inputs:\n    {}\n\
                     The two promoters {} and {} matched the input equally well.  Promoters must be \
                     designed to be unambiguous.  NOTE: This indicates an error in NumPy or an \
                     extending library and should be reported.",
                    Tuple(
                        classes
                            .iter()
                            .map(|class| class.map_or(ClassPattern::Any, ClassPattern::Class))
                            .collect()
                    ),
                    Tuple((0..classes.len()).map(|i| previous.pattern(i)).collect()),
                    Tuple(
                        (0..classes.len())
                            .map(|i| implementation.pattern(i))
                            .collect()
                    ),
                )));
            }
        }
    }
    Ok(best)
}

fn accepts(
    implementation: &Implementation,
    i: usize,
    class: Option<DTypeClass>,
    nin: usize,
) -> bool {
    let pattern = implementation.pattern(i);
    let Some(class) = class else {
        // Reductions have to be registered explicitly.
        return i >= nin || pattern == ClassPattern::Any;
    };
    match (pattern, class) {
        (ClassPattern::Any | ClassPattern::AnyDType, _) => true,
        (ClassPattern::Class(own), _) => own == class,
        (ClassPattern::AnyInteger, DTypeClass::Num(num)) => num.is_integer(),
        (ClassPattern::AnyFloat, DTypeClass::Num(num)) => num.is_float(),
        (ClassPattern::AnyComplex, DTypeClass::Num(num)) => num.is_complex(),
        (ClassPattern::AnyInteger, class) => class == DTypeClass::PyInt,
        (ClassPattern::AnyFloat, class) => class == DTypeClass::PyFloat,
        (ClassPattern::AnyComplex, class) => class == DTypeClass::PyComplex,
    }
}

/// Whether the new one of two matches is more specific, or `None` if that
/// depends on the operand.
fn prefer_new(
    previous: &Implementation,
    new: &Implementation,
    classes: &[Option<DTypeClass>],
    nin: usize,
) -> Result<Option<bool>> {
    use ClassPattern::{Any, Class};
    let mut decision = None;
    for (i, class) in classes.iter().enumerate() {
        if i == nin && decision.is_some() {
            // Outputs only matter if the inputs do not decide.
            break;
        }
        let (old, new) = (previous.pattern(i), new.pattern(i));
        if class.is_none() || old == new {
            continue;
        }
        let better = match (old, new) {
            (Any, _) => true,
            (_, Any) => false,
            // Two different classes cannot both accept the operand.
            (Class(_), _) => false,
            (_, Class(_)) => true,
            _ => {
                return Err(Error::not_implemented(
                    "deciding which one of two abstract dtypes is a better match is not yet \
                     implemented.  This will pick the better (or bail) in the future.",
                ));
            }
        };
        if decision.is_some_and(|decision| decision != better) {
            return Ok(None);
        }
        decision = Some(better);
    }
    Ok(decision)
}

/// `str()` of a tuple of classes, for messages.
pub(super) fn class_tuple(classes: &[DTypeClass]) -> impl fmt::Display {
    Tuple(classes.iter().copied().map(ClassPattern::Class).collect())
}

/// `str()` of a tuple of what implementations accept.
struct Tuple(Vec<ClassPattern>);

impl fmt::Display for Tuple {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("(")?;
        for (i, pattern) in self.0.iter().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            let mut class = |name| write!(f, "<class '{}.{name}'>", crate::package::name());
            match pattern {
                ClassPattern::Any => f.write_str("None"),
                ClassPattern::Class(class) => write!(f, "{}", class.repr()),
                ClassPattern::AnyDType => class("dtype"),
                ClassPattern::AnyInteger => class("dtypes._IntegerAbstractDType"),
                ClassPattern::AnyFloat => class("dtypes._FloatAbstractDType"),
                ClassPattern::AnyComplex => class("dtypes._ComplexAbstractDType"),
            }?;
        }
        f.write_str(if self.0.len() == 1 { ",)" } else { ")" })
    }
}

/// Remembers which method earlier calls ended up with
/// (`PyArrayIdentityHash`).
///
/// Readers never wait: entries are immutable, linked into their bucket with one
/// atomic operation, and live as long as the cache.
#[derive(Default)]
pub struct Cache {
    buckets: OnceLock<Box<[AtomicPtr<Entry>; BUCKETS]>>,
}

const BUCKETS: usize = 64;

struct Entry {
    key: u128,
    position: usize,
    next: *mut Entry,
}

/// Bits a class takes in a key.
const CLASS_BITS: u32 = 8;

impl Cache {
    /// All classes in one number. `None` if they are too many, or too many are user-defined.
    #[inline]
    fn key(classes: impl Iterator<Item = Option<DTypeClass>>) -> Option<u128> {
        // The leading one tells how many there are.
        let mut key = 1_u128;
        for class in classes {
            let code = match class {
                None => 0,
                Some(DTypeClass::PyInt) => 1,
                Some(DTypeClass::PyFloat) => 2,
                Some(DTypeClass::PyComplex) => 3,
                Some(DTypeClass::Num(TypeNum::VString)) => 4,
                Some(DTypeClass::Num(num)) => match 5 + num.code() {
                    code if code >> CLASS_BITS == 0 => code as u128,
                    _ => return None,
                },
            };
            if key >> (u128::BITS - CLASS_BITS) != 0 {
                return None;
            }
            key = key << CLASS_BITS | code;
        }
        Some(key)
    }

    fn bucket(key: u128) -> usize {
        // Fibonacci hashing: the multiplier spreads all classes to the top bits.
        let folded = key as u64 ^ (key >> 64) as u64;
        (folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> (64 - BUCKETS.trailing_zeros())) as usize
    }

    #[inline]
    fn get(&self, key: u128) -> Option<usize> {
        let mut entry = self.buckets.get()?[Cache::bucket(key)].load(Ordering::Acquire);
        // SAFETY: entries are only freed with the cache, and not changed after
        // they were published.
        while let Some(current) = unsafe { entry.as_ref() } {
            if current.key == key {
                return Some(current.position);
            }
            entry = current.next;
        }
        None
    }

    fn insert(&self, key: u128, position: usize) {
        if self.get(key).is_some() {
            return;
        }
        let buckets = self
            .buckets
            .get_or_init(|| Box::new([const { AtomicPtr::new(ptr::null_mut()) }; BUCKETS]));
        let head = &buckets[Cache::bucket(key)];
        let mut next = head.load(Ordering::Acquire);
        let entry = Box::into_raw(Box::new(Entry {
            key,
            position,
            next,
        }));
        // Two threads may add the same key, which does no harm.
        while let Err(newer) =
            head.compare_exchange_weak(next, entry, Ordering::AcqRel, Ordering::Acquire)
        {
            next = newer;
            // SAFETY: the entry is not visible to others yet.
            unsafe { (*entry).next = next };
        }
    }
}

impl Drop for Cache {
    fn drop(&mut self) {
        let Some(buckets) = self.buckets.get_mut() else {
            return;
        };
        for head in buckets.iter_mut() {
            let mut entry = *head.get_mut();
            while !entry.is_null() {
                // SAFETY: every entry was made by `Box::into_raw`, and is in one list.
                entry = unsafe { Box::from_raw(entry) }.next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_keeps_everything() {
        let cache = Cache::default();
        let nums = &TypeNum::ALL[..TypeNum::NTYPES_LEGACY];
        let key = |i: usize, j: usize| {
            let classes = [
                Some(DTypeClass::Num(nums[i])),
                Some(DTypeClass::Num(nums[j])),
                None,
            ];
            Cache::key(classes.into_iter()).unwrap()
        };
        std::thread::scope(|scope| {
            for _ in 0..2 {
                scope.spawn(|| {
                    for i in 0..nums.len() {
                        for j in 0..nums.len() {
                            cache.insert(key(i, j), i * 100 + j);
                        }
                    }
                });
            }
        });
        for i in 0..nums.len() {
            for j in 0..nums.len() {
                assert_eq!(cache.get(key(i, j)), Some(i * 100 + j));
            }
        }
        let int = [Some(DTypeClass::PyInt), None, None];
        assert_eq!(cache.get(Cache::key(int.into_iter()).unwrap()), None);
    }

    #[test]
    fn keys_differ() {
        let open = |count| Cache::key([None; 30].into_iter().take(count));
        for count in 0..=15 {
            assert!(open(count).is_some());
            assert_ne!(open(count), open(count + 1));
        }
        assert_eq!(open(16), None);
        let mut keys: Vec<_> = [
            DTypeClass::PyInt,
            DTypeClass::PyFloat,
            DTypeClass::PyComplex,
        ]
        .into_iter()
        .chain(TypeNum::ALL.iter().map(|&num| DTypeClass::Num(num)))
        .map(|class| Cache::key(std::iter::once(Some(class))).unwrap())
        .chain(open(1))
        .collect();
        let count = keys.len();
        keys.sort();
        keys.dedup();
        assert_eq!(keys.len(), count);
    }
}
