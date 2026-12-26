//! Which loop of a ufunc serves given dtype classes (`umath/dispatching.cpp`).
//!
//! A search costs far more than most calls, so every result is remembered under
//! the classes it was found for.

use std::ops::Deref;
use std::ptr;
use std::sync::Arc;
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

use smallvec::SmallVec;

use super::user::{Extra, describe};
use super::{Classes, LoopDef, Promoter, ResolveFn, TypeQuery, UFunc, resolve};
use crate::args::Casting;
use crate::bail;
use crate::dtype::{ClassPattern, DType, DTypeClass, TypeArg, TypeNum, promote_classes};
use crate::error::{ErrorKind, Result};

/// Dtypes of a loop on numbers that does not look at its operands; else nothing.
fn plain_dtypes(def: &LoopDef) -> SmallVec<[DType; 4]> {
    let fixed: ResolveFn = resolve::fixed;
    let plain = |c: &DTypeClass| c.type_num().is_some_and(|n| n.is_number() || n.is_bool());
    if std::ptr::fn_addr_eq(def.resolve, fixed) && def.types.iter().all(plain) {
        def.types.iter().map(|c| c.default_dtype()).collect()
    } else {
        SmallVec::new()
    }
}

/// Handle to a loop: loops live as long as their ufunc, unless they were
/// registered at run time and replaced since.
#[derive(Clone)]
pub(crate) enum LoopRef<'u> {
    Static(&'u LoopDef),
    Shared(Arc<LoopDef>),
}
impl Deref for LoopRef<'_> {
    type Target = LoopDef;
    #[inline]
    fn deref(&self) -> &LoopDef {
        match self {
            LoopRef::Static(d) => d,
            LoopRef::Shared(d) => d,
        }
    }
}

// --------------------------------------------------------------------- //
// Cache
// --------------------------------------------------------------------- //

const BUCKETS: usize = 32;
/// Operands that fit into a key; ufuncs with more are searched every time.
const KEY_OPERANDS: usize = 7;

/// Results of searches, by the classes asked for.
///
/// Readers take no lock. Entries are only ever added; those from before the last
/// registration of a loop are ignored.
pub(crate) struct Cache {
    buckets: [AtomicPtr<Entry>; BUCKETS],
    /// Number of registrations so far.
    generation: AtomicU64,
}

struct Entry {
    key: u128,
    generation: u64,
    found: Found,
    /// Dtypes of the loop if they follow from the classes alone; else empty.
    dtypes: SmallVec<[DType; 4]>,
    next: *mut Entry,
}

/// Where a loop is stored.
#[derive(Clone)]
enum Found {
    Row(usize),
    Method(usize),
    Shared(Arc<LoopDef>),
}

// SAFETY: entries are immutable once they can be reached, and own only data that
// is `Send + Sync` (`Arc<LoopDef>`).
unsafe impl Send for Cache {}
unsafe impl Sync for Cache {}

impl Cache {
    pub(super) const fn new() -> Cache {
        Cache {
            buckets: [const { AtomicPtr::new(ptr::null_mut()) }; BUCKETS],
            generation: AtomicU64::new(0),
        }
    }
    /// Forget everything. Call this after a change has become visible.
    pub(super) fn invalidate(&self) {
        self.generation.fetch_add(1, Ordering::Release);
    }
    #[inline]
    fn bucket(&self, key: u128) -> &AtomicPtr<Entry> {
        let mixed = (key as u64 ^ (key >> 64) as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        &self.buckets[(mixed >> 59) as usize]
    }
    #[inline]
    fn get(&self, key: u128) -> Option<&Entry> {
        let now = self.generation.load(Ordering::Acquire);
        let mut at = self.bucket(key).load(Ordering::Acquire);
        // SAFETY: entries are published with `Release` and freed in `drop` only.
        while let Some(e) = unsafe { at.as_ref() } {
            if e.key == key && e.generation == now {
                return Some(e);
            }
            at = e.next;
        }
        None
    }
    fn insert(&self, key: u128, generation: u64, found: Found, dtypes: SmallVec<[DType; 4]>) {
        let bucket = self.bucket(key);
        let head = bucket.load(Ordering::Acquire);
        let new = Box::into_raw(Box::new(Entry { key, generation, found, dtypes, next: head }));
        let mut head = head;
        while let Err(now) =
            bucket.compare_exchange_weak(head, new, Ordering::AcqRel, Ordering::Acquire)
        {
            head = now;
            // SAFETY: `new` is not shared before the exchange succeeds.
            unsafe { (*new).next = head };
        }
    }
}
impl Drop for Cache {
    fn drop(&mut self) {
        for bucket in &mut self.buckets {
            let mut at = *bucket.get_mut();
            while !at.is_null() {
                // SAFETY: every entry was made by `Box::into_raw` and is in one list.
                at = unsafe { Box::from_raw(at) }.next;
            }
        }
    }
}

/// Classes and fixed inputs as a number; `None` for too many operands. NumPy
/// leaves out which inputs were fixed, so that its answers for conflicting
/// signatures depend on earlier calls.
#[inline]
fn cache_key(classes: &[Option<DTypeClass>], signature: &[Option<DTypeClass>]) -> Option<u128> {
    if classes.len() > KEY_OPERANDS {
        return None;
    }
    let mut key = KeyBuilder::default();
    for (class, fixed) in classes.iter().zip(signature) {
        key.push(class.map_or(0, class_code), fixed.is_some());
    }
    Some(key.0)
}

/// Bits of a key that describe one operand.
const OPERAND_BITS: u32 = 18;

#[inline]
fn class_code(class: DTypeClass) -> u32 {
    match class {
        DTypeClass::Concrete(n) => 1 + n as u32,
        DTypeClass::PyInt => 0xF0,
        DTypeClass::PyFloat => 0xF1,
        DTypeClass::PyComplex => 0xF2,
        DTypeClass::User(u) => 0x100 + u.index() as u32,
    }
}

/// Key of a call without `signature=`, made operand by operand.
#[derive(Default)]
pub(super) struct KeyBuilder(u128);
impl KeyBuilder {
    #[inline]
    fn push(&mut self, code: u32, fixed: bool) {
        self.0 = self.0 << OPERAND_BITS | (code << 1 | fixed as u32) as u128;
    }
    #[inline]
    pub fn input(&mut self, class: DTypeClass) {
        self.push(class_code(class), false);
    }
    #[inline]
    pub fn finish(self, outputs: u32) -> u128 {
        self.0 << (OPERAND_BITS * outputs)
    }
}

// --------------------------------------------------------------------- //
// Search
// --------------------------------------------------------------------- //

/// What a call is about: the classes, and on demand the dtypes for the old rules.
pub(crate) struct LoopQuery<'a> {
    /// Class of every operand. Outputs count only if the signature fixes them.
    /// `None` for the first operand is a reduction without a known result.
    pub classes: Classes,
    /// Classes fixed by the caller; the search fills in the others.
    pub signature: Classes,
    /// Dtypes of the operands and which of them are plain numbers.
    pub operands: &'a dyn Fn() -> Operands,
}
/// See [`TypeQuery`].
pub(crate) type Operands = (SmallVec<[Option<DType>; 4]>, SmallVec<[bool; 4]>);

/// A loop or a promoter while they are compared.
enum Candidate<'a> {
    Loop(&'a [DTypeClass], Found),
    Promoter(&'a Promoter),
}
impl Candidate<'_> {
    fn pattern(&self, i: usize) -> ClassPattern {
        match self {
            Candidate::Loop(types, _) => ClassPattern::Is(types[i]),
            Candidate::Promoter(p) => p.types[i],
        }
    }
    fn matches(&self, classes: &[Option<DTypeClass>], nin: usize) -> bool {
        classes.iter().enumerate().all(|(i, class)| match class {
            Some(class) => self.pattern(i).matches(*class),
            // Any output will do, but an unknown first input is asked for only by
            // promoters that say so.
            None => i >= nin || self.pattern(i) == ClassPattern::Any,
        })
    }
    /// The types as they appear in messages.
    fn describe(&self, nargs: usize) -> String {
        describe(&(0..nargs).map(|i| self.pattern(i)).collect::<SmallVec<[ClassPattern; 4]>>())
    }
}

/// A tuple as Python prints it; `None` stands for `None`.
pub(super) fn tuple_text(items: impl Iterator<Item = Option<String>>) -> String {
    let items: Vec<String> = items.map(|t| t.unwrap_or_else(|| "None".to_owned())).collect();
    match &items[..] {
        [one] => format!("({one},)"),
        _ => format!("({})", items.join(", ")),
    }
}

/// Outcome of a search among loops and promoters.
enum Match {
    Loop(Found),
    Promoter(Promoter),
}

/// Is `new` a better match than `best`? `None` if neither is better.
fn is_better(
    new: &Candidate,
    best: &Candidate,
    classes: &[Option<DTypeClass>],
    nin: usize,
) -> Result<Option<bool>> {
    use ClassPattern::{Any, Is};
    let mut answer = None;
    for (i, class) in classes.iter().enumerate() {
        if i == nin && answer.is_some() {
            break; // outputs only decide between otherwise equal inputs
        }
        let (old, new) = (best.pattern(i), new.pattern(i));
        let Some(class) = *class else { continue };
        if old == new {
            continue;
        }
        let better = match (old, new) {
            (Any, _) => true,
            (_, Any) => false,
            (Is(c), Is(_)) if c == class => false,
            (Is(_), Is(c)) if c == class => true,
            (Is(_), Is(_)) => continue,
            (Is(_), _) => false,
            (_, Is(_)) => true,
            _ => bail!(
                NotImplemented,
                "deciding which one of two abstract dtypes is a better match is not yet \
                 implemented.  This will pick the better (or bail) in the future."
            ),
        };
        if answer.is_some_and(|a| a != better) {
            return Ok(None);
        }
        answer = Some(better);
    }
    Ok(answer)
}

impl UFunc {
    fn loop_ref<'u>(&'u self, found: &'u Found) -> LoopRef<'u> {
        LoopRef::Static(self.found(found))
    }
    fn owned_ref(&self, found: Found) -> LoopRef<'_> {
        match found {
            Found::Shared(d) => LoopRef::Shared(d),
            Found::Row(i) => LoopRef::Static(&self.rows[i].def),
            Found::Method(i) => LoopRef::Static(&self.methods[i]),
        }
    }

    /// A row with the kernel it has now.
    fn found_row(&self, row: usize) -> Found {
        self.replacement(row).map_or(Found::Row(row), Found::Shared)
    }

    /// The old style loop for exactly these dtypes
    /// (`PyUFunc_DefaultLegacyInnerLoopSelector`).
    pub(crate) fn old_style_loop(&self, dtypes: &[DType]) -> Option<LoopRef<'_>> {
        let fits = |types: &[DTypeClass]| types.iter().copied().eq(dtypes.iter().map(DType::class));
        let user = self.user.read().unwrap_or_else(|e| e.into_inner());
        if let Some(def) = user.iter().find(|def| fits(&def.types)) {
            return Some(LoopRef::Shared(def.clone()));
        }
        let row = self.rows.iter().position(|row| fits(row.types()))?;
        Some(self.owned_ref(self.found_row(row)))
    }

    /// The best match among all loops and promoters (`resolve_implementation_info`).
    fn best_match(&self, classes: &[Option<DTypeClass>]) -> Result<Option<Match>> {
        let (user, extra) = self.run_time_entries();
        let shared = |d: &Arc<LoopDef>| Found::Shared(d.clone());
        // Of two entries with the same types the first one counts. Loops registered for
        // user dtypes replace rows.
        let all: SmallVec<[Candidate; 32]> = user
            .iter()
            .map(|d| Candidate::Loop(&d.types, shared(d)))
            .chain(
                self.rows
                    .iter()
                    .enumerate()
                    .map(|(i, row)| Candidate::Loop(row.types(), Found::Row(i))),
            )
            .chain(
                (self.methods.iter().enumerate())
                    .map(|(i, d)| Candidate::Loop(&d.types, Found::Method(i))),
            )
            .chain(self.promoters.iter().map(Candidate::Promoter))
            .chain(extra.iter().map(|e| match e {
                Extra::Loop(d) => Candidate::Loop(&d.types, shared(d)),
                Extra::Promoter(p) => Candidate::Promoter(p),
            }))
            .collect();

        'search: for only_promoters in [false, true] {
            let mut best: Option<&Candidate> = None;
            for new in &all {
                if only_promoters && matches!(new, Candidate::Loop(..))
                    || !new.matches(classes, self.nin)
                {
                    continue;
                }
                let Some(old) = best else {
                    best = Some(new);
                    continue;
                };
                let nargs = self.nargs();
                match is_better(new, old, classes, self.nin)? {
                    Some(true) => best = Some(new),
                    Some(false) => {}
                    // The first of two identical entries counts.
                    None if (0..nargs).all(|i| new.pattern(i) == old.pattern(i)) => {}
                    // Promoters are there to resolve such cases.
                    None if !only_promoters => continue 'search,
                    None => {
                        let given = tuple_text(classes.iter().map(|c| c.map(|c| c.to_string())));
                        bail!(
                            Runtime,
                            "Could not find a loop for the inputs:\n    {given}\nThe two \
                             promoters {} and {} matched the input equally well.  Promoters must \
                             be designed to be unambiguous.  NOTE: This indicates an error in \
                             NumPy or an extending library and should be reported.",
                            old.describe(nargs),
                            new.describe(nargs)
                        );
                    }
                }
            }
            return Ok(best.map(|c| match c {
                Candidate::Loop(_, Found::Row(i)) => Match::Loop(self.found_row(*i)),
                Candidate::Loop(_, found) => Match::Loop(found.clone()),
                Candidate::Promoter(p) => Match::Promoter((*p).clone()),
            }));
        }
        unreachable!("the second search returns")
    }

    /// Loop for the classes `key` stands for, and its dtypes, if it has been used before
    /// and works on numbers.
    #[inline]
    pub(super) fn known_plain_loop(&self, key: u128) -> Option<(&LoopDef, &[DType])> {
        let entry = self.cache.get(key)?;
        (!entry.dtypes.is_empty()).then_some((self.found(&entry.found), &entry.dtypes[..]))
    }

    /// Loop for the classes `key` stands for, if it has been used before and gets its dtypes
    /// from the type resolver of the ufunc, as those on times do.
    #[inline]
    pub(super) fn known_time_loop(&self, key: u128) -> Option<&LoopDef> {
        let def = self.found(&self.cache.get(key)?.found);
        let by_type_resolver: ResolveFn = resolve::by_type_resolver;
        std::ptr::fn_addr_eq(def.resolve, by_type_resolver).then_some(def)
    }

    #[inline]
    fn found<'u>(&'u self, found: &'u Found) -> &'u LoopDef {
        match found {
            Found::Row(i) => &self.rows[*i].def,
            Found::Method(i) => &self.methods[*i],
            Found::Shared(def) => def,
        }
    }

    /// [`UFunc::known_plain_loop`] for reductions of elements of `class`. `fixed` is the
    /// class of the result, if it has been asked for.
    #[inline]
    pub(super) fn known_plain_reduction(
        &self,
        class: DTypeClass,
        fixed: Option<DTypeClass>,
    ) -> Option<(&LoopDef, &[DType])> {
        let result = (fixed.map_or(0, class_code), fixed.is_some());
        let mut key = KeyBuilder::default();
        key.push(result.0, result.1);
        key.push(class_code(class), false);
        key.push(result.0, result.1);
        let (def, dtypes) = self.known_plain_loop(key.0)?;
        let result = def.types[2];
        (def.types[0] == result && fixed.is_none_or(|c| c == result)).then_some((def, dtypes))
    }

    /// [`UFunc::known_time_loop`] for reductions that keep the type of the elements.
    #[inline]
    pub(super) fn known_time_reduction(&self, class: DTypeClass) -> Option<&LoopDef> {
        let mut key = KeyBuilder::default();
        for code in [0, class_code(class), 0] {
            key.push(code, false);
        }
        let def = self.known_time_loop(key.0)?;
        def.types.iter().all(|&c| c == class).then_some(def)
    }

    /// Loop for the classes (`promote_and_get_info_and_ufuncimpl`): best match,
    /// what a promoter suggests, or what the old rules say.
    fn search(
        &self,
        q: &mut LoopQuery,
        classes: &[Option<DTypeClass>],
        old_rules: bool,
        depth: usize,
    ) -> Result<Option<Found>> {
        if depth > 100 {
            bail!(Recursion, "maximum recursion depth exceeded during ufunc promotion.");
        }
        let generation = self.cache.generation.load(Ordering::Acquire);
        let key = cache_key(classes, &q.signature);
        if let Some(found) = key.and_then(|k| self.cache.get(k)) {
            return Ok(Some(found.found.clone()));
        }
        let remember = |found: Found| {
            if let Some(key) = key {
                let dtypes = plain_dtypes(self.loop_ref(&found).deref());
                self.cache.insert(key, generation, found.clone(), dtypes);
            }
            Ok(Some(found))
        };
        let best = self.best_match(classes)?;
        let suggestion = match best {
            Some(Match::Loop(found)) => return remember(found),
            Some(Match::Promoter(p)) => {
                (p.func)(self, classes, &q.signature)?.filter(|new| new[..] != *classes)
            }
            // A reduction whose result is not given: like its operands.
            None if self.nin > 0 && classes[0].is_none() => {
                let mut new = Classes::from_slice(classes);
                new[0] = new[1];
                Some(new)
            }
            None => None,
        };
        if let Some(new) = suggestion {
            debug_assert_eq!(new.len(), self.nargs());
            if let Some(found) = self.search(q, &new, false, depth + 1)? {
                return remember(found);
            }
        }
        let has_old_loops = || {
            !self.rows.is_empty() || !self.user.read().unwrap_or_else(|e| e.into_inner()).is_empty()
        };
        if !old_rules || !has_old_loops() {
            return Ok(None);
        }

        // Casts are checked when the dtypes are settled; here they do not matter.
        let (operands, weak) = (q.operands)();
        let dtypes = (self.resolver)(
            self,
            &TypeQuery {
                casting: Casting::Unsafe,
                operands: &operands,
                weak: &weak,
                signature: &q.signature,
            },
        )?;
        let new: Classes = dtypes.iter().map(|d| Some(d.class())).collect();
        let found = self.search(q, &new, false, depth + 1)?;
        // The resolvers of datetimes ignore the signature. Such an answer holds for
        // this call only.
        let mut overruled = false;
        for (fixed, new) in q.signature.iter_mut().zip(&new) {
            if fixed.is_some() && fixed != new {
                *fixed = *new;
                overruled = true;
            }
        }
        // They look at the operands themselves, but the key shows a fixed input as fixed, and
        // outputs not at all. Of these, objects bring the loops for objects into play, and
        // there may be no cast to a user dtype. Casts of structures depend on the fields.
        // Loops that belong to user dtypes are kept all the same, as in NumPy, whose tests want to
        // find them again without the output.
        let own = matches!(found, Some(Found::Shared(_)));
        let odd = |d: &DType| match d.num() {
            TypeNum::User => !own,
            num => num == TypeNum::Object,
        };
        let hidden = q.signature[..self.nin].iter().any(Option::is_some)
            || operands[self.nin..].iter().flatten().any(odd)
            || operands.iter().flatten().any(|d| d.num() == TypeNum::Void);
        match found {
            Some(found) if !overruled && !hidden => remember(found),
            other => Ok(other),
        }
    }

    /// The loop for a call (`promote_and_get_ufuncimpl`). Fills in the classes of
    /// all operands in `q.signature`.
    ///
    /// `for_reduction`: the first operand has to have the class of the result.
    pub(crate) fn find_loop<'u>(
        &'u self,
        q: &mut LoopQuery,
        for_reduction: bool,
    ) -> Result<LoopRef<'u>> {
        for i in 0..self.nargs() {
            if q.signature[i].is_some() {
                q.classes[i] = q.signature[i];
            } else if i >= self.nin {
                q.classes[i] = None;
            }
        }
        let cached = cache_key(&q.classes, &q.signature).and_then(|k| self.cache.get(k));
        let def = match cached {
            Some(entry) => self.loop_ref(&entry.found),
            None => {
                let old_rules = q.classes.iter().flatten().all(|c| c.is_legacy());
                let classes = q.classes.clone();
                match self.search(q, &classes, old_rules, 0) {
                    Ok(Some(found)) => self.owned_ref(found),
                    Ok(None) => return Err(self.no_loop(q)),
                    Err(e) if e.kind() == ErrorKind::DTypePromotion => {
                        return Err(self.no_loop(q).with_cause(e));
                    }
                    Err(e) => return Err(e),
                }
            }
        };
        if for_reduction && q.signature[0].is_none() && def.types[0] != def.types[2] {
            // `logical_and` and the like: `O, O -> ?` cannot reduce, `?, ? -> ?` can.
            q.signature[0] = Some(def.types[2]);
            // The operand has this class already, and did not lead to such a loop.
            if q.classes[0] == q.signature[0] {
                return Err(self.no_loop(q));
            }
            return self.find_loop(q, false);
        }
        for (fixed, class) in q.signature.iter_mut().zip(&def.types) {
            if *fixed.get_or_insert(*class) != *class {
                return Err(self.no_loop(q));
            }
        }
        Ok(def)
    }

    #[cold]
    fn no_loop(&self, q: &LoopQuery) -> crate::error::Error {
        let instance = |c: &Option<DTypeClass>| c.map(TypeArg::Class);
        resolve::no_loop_error(self, q.classes.iter().map(instance))
    }
}

// --------------------------------------------------------------------- //
// Promoters
// --------------------------------------------------------------------- //

/// Promoter for operations that are defined for one dtype at a time: the inputs
/// get their common class, or the class fixed for the outputs. Register it for
/// [`ClassPattern::Any`] operands (`default_ufunc_promoter`).
pub fn default_promoter(
    ufunc: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let nin = ufunc.nin();
    if operands[0].is_none() {
        return Ok(Some(SmallVec::from_elem(operands[1], operands.len())));
    }
    let mut fixed = signature[nin..].iter().flatten();
    let common = match fixed.next() {
        Some(first) if fixed.all(|c| c == first) => *first,
        _ => {
            let inputs: SmallVec<[DTypeClass; 4]> =
                operands[..nin].iter().flatten().copied().collect();
            match promote_classes(&inputs) {
                Ok(common) => common,
                Err(e) if e.is_type_error() => return Ok(None),
                Err(e) => return Err(e),
            }
        }
    };
    let inputs = signature[..nin].iter().map(|fixed| fixed.or(Some(common)));
    Ok(Some(inputs.chain(operands[nin..].iter().copied()).collect()))
}

/// Promoter for ufuncs that only work on objects: everything that is not fixed
/// becomes one (`object_only_ufunc_promoter`).
pub fn object_only_promoter(
    _: &UFunc,
    _: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let object = DTypeClass::Concrete(TypeNum::Object);
    Ok(Some(signature.iter().map(|fixed| fixed.or(Some(object))).collect()))
}

/// Promoter of `logical_and`, `logical_or` and `logical_xor`: they can always work
/// on truth values, unless objects are involved and may be returned
/// (`logical_ufunc_promoter`).
pub fn logical_promoter(
    _: &UFunc,
    operands: &[Option<DTypeClass>],
    signature: &[Option<DTypeClass>],
) -> Result<Option<Classes>> {
    let object = DTypeClass::Concrete(TypeNum::Object);
    let is_object = |c: &DTypeClass| *c == object;
    let any = signature.iter().zip(operands).any(|(s, o)| s.or(*o).as_ref().is_some_and(is_object));
    let wanted = operands[2].as_ref().is_none_or(is_object);
    let rest = if any && wanted { object } else { DTypeClass::Concrete(TypeNum::Bool) };
    Ok(Some(signature.iter().map(|fixed| fixed.or(Some(rest))).collect()))
}
