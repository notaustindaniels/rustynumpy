//! Element types that are defined outside of this crate.
//!
//! NumPy lets extension modules add dtypes of their own, and so does this crate. There are two
//! ways, like in NumPy:
//!
//! - [`LegacyClass`] is made from a few functions for single elements, and has one instance
//!   (`PyArray_RegisterDataType`). Promotion follows from the casts that are safe.
//! - Any other implementation of [`UserClass`] decides itself what its dtypes have in common
//!   with others, and may have instances with different parameters (`PyArrayInitDTypeMeta_FromSpec`).
//!
//! [`register`] gives a class its [`TypeNum`], for which [`add_cast`] adds casts from and to other
//! dtypes, and [`Ufunc::register_loop`](crate::ufunc::Ufunc::register_loop) loops for existing
//! ufuncs. From then on arrays of these dtypes work like all others.
//!
//! ```
//! use rustynumpy_core::dtype::user::{ElementFns, Layout, LegacyClass, register};
//!
//! /// Degrees and minutes of an angle.
//! #[repr(C)]
//! struct Angle(i16, i16);
//!
//! let class = LegacyClass::new("angle", b'V', b'a', ElementFns::default());
//! // SAFETY: there are no functions that could do anything wrong.
//! let angle = unsafe { register(class, Layout::of::<Angle>())? };
//! assert_eq!(rustynumpy_core::DType::from(angle).itemsize(), 4);
//! # Ok::<(), rustynumpy_core::Error>(())
//! ```
//!
//! Elements are plain data: they cannot own memory or references.

use super::castinfo::can_cast_safely;
use super::{ByteOrder, DType, DTypeClass, ItemFlags, TypeNum};
use crate::append_only::AppendOnly;
use crate::error::{Error, Result};
use crate::flags::{Casting, SortFlags};
use crate::loops::DotFn;
use crate::package;
use crate::transfer::{LoopFlags, Transfer};
use std::any::Any;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::fmt;
use std::sync::{Arc, PoisonError, RwLock};

/// Stands for a registered class in [`TypeNum::User`].
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UserType(u16);

struct Registered {
    class: Box<dyn UserClass>,
    /// See [`UserType::number`].
    number: i32,
    default: DType,
}

static CLASSES: AppendOnly<Registered> = AppendOnly::new();

/// The type number of the first legacy class (`NPY_USERDEF`).
const FIRST_NUMBER: i32 = 256;

impl UserType {
    #[inline]
    fn registered(self) -> &'static Registered {
        CLASSES
            .get(self.0 as usize)
            .expect("these numbers are only given to registered classes")
    }

    /// How many classes were registered before this one.
    pub(super) const fn index(self) -> u16 {
        self.0
    }

    #[inline]
    pub fn class(self) -> &'static dyn UserClass {
        &*self.registered().class
    }

    /// The instance that stands for the class where nothing else decides.
    #[inline]
    pub fn default_dtype(self) -> &'static DType {
        &self.registered().default
    }

    /// Whether elements cannot be compared (`PyArray_ArrFuncs.compare` is missing).
    pub(crate) fn is_unordered(self) -> bool {
        self.compare().is_none()
    }

    /// `dtype.num`: legacy classes are numbered from 256 on, and all others have -1.
    pub fn number(self) -> i32 {
        self.registered().number
    }

    /// The legacy class with this `dtype.num`.
    pub(super) fn from_number(number: i32) -> Option<UserType> {
        // The registry has other classes as well, so that numbers are no indices.
        let position = CLASSES
            .iter()
            .position(|class| class.number == number && number >= FIRST_NUMBER)?;
        Some(UserType(position as u16))
    }
}

/// All classes that were registered so far.
pub fn all() -> impl Iterator<Item = UserType> {
    (0..CLASSES.len()).map(|index| UserType(index as u16))
}

impl fmt::Debug for UserType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.class().name())
    }
}

/// How the elements of a class are laid out in memory, and what else its default instance has.
#[derive(Clone)]
pub struct Layout {
    pub itemsize: usize,
    /// A power of two that is at most 16 and divides the size.
    pub alignment: usize,
    /// [`ByteOrder::Native`] if instances can have the opposite order; [`ElementFns::swap`]
    /// is needed then. [`ByteOrder::NotApplicable`] otherwise.
    pub byteorder: ByteOrder,
    pub flags: ItemFlags,
    pub params: Option<Params>,
}

/// What distinguishes the instances of a parametric class.
pub type Params = Arc<dyn Any + Send + Sync>;

impl Layout {
    /// The layout of a Rust type, without a byte order.
    pub const fn of<T>() -> Layout {
        Layout {
            itemsize: size_of::<T>(),
            alignment: align_of::<T>(),
            byteorder: ByteOrder::NotApplicable,
            flags: ItemFlags::NONE,
            params: None,
        }
    }
}

/// Adds a class for the rest of the program's life.
///
/// Every call makes another class, even if the arguments are the same. Fails if the elements have
/// no size, need an alignment that arrays do not have, or have a byte order but no function to
/// change it.
///
/// # Safety
/// The [functions](UserClass::functions) of the class must be sound for all elements of the size
/// and alignment in `layout`, whatever their bytes are, and only access these elements. The same
/// goes for its [`SortMethod`]. Several threads can call them at the same time, and they must not
/// unwind. What `argmax` and `argmin` return is less than `n`.
///
/// Dtypes that [`UserClass::common_instance`] returns belong to this class, and their parameters
/// have the type that the functions and casts of the class expect.
pub unsafe fn register(class: impl UserClass, layout: Layout) -> Result<TypeNum> {
    let Layout {
        itemsize,
        alignment,
        flags,
        byteorder,
        ..
    } = layout;
    if itemsize == 0 {
        return Err(Error::value("cannot register a flexible data-type"));
    }
    if !alignment.is_power_of_two() || alignment > 16 || itemsize % alignment != 0 {
        return Err(Error::value(format!(
            "cannot register a data-type with alignment {alignment} and size {itemsize}"
        )));
    }
    if flags.contains(ItemFlags::REFCOUNT) {
        return Err(Error::not_implemented(
            "user-defined data-types with references are not supported",
        ));
    }
    if byteorder == ByteOrder::Native
        && class.functions().swap.is_none()
        && class.host_functions().swap.is_none()
    {
        return Err(Error::value("a required array function is missing."));
    }
    if CLASSES.len() > u16::MAX as usize {
        return Err(Error::runtime("too many user-defined data-types"));
    }
    let class: Box<dyn UserClass> = Box::new(class);
    let index = CLASSES.push_with(|index| {
        let number = if class.is_legacy() {
            let others = CLASSES.iter().filter(|other| other.class.is_legacy());
            FIRST_NUMBER + others.count() as i32
        } else {
            -1
        };
        Registered {
            class,
            number,
            default: DType::new_user(TypeNum::User(UserType(index as u16)), layout),
        }
    });
    Ok(TypeNum::User(UserType(index as u16)))
}

/// A class of dtypes, as [`register`] adds it.
///
/// What has a default here is optional. The functions for single elements are in
/// [`ElementFns`], casts are added with [`add_cast`].
pub trait UserClass: Send + Sync + 'static {
    /// The qualified name of the class, as error messages show it: `numpy.dtype[rational]`.
    fn name(&self) -> &str;

    /// `dtype.kind`. Apart from being shown, this has a meaning for the casts of
    /// [`LegacyClass`] only. NumPy goes by type numbers, so that no user-defined type counts as
    /// a number anywhere.
    fn kind(&self) -> u8 {
        b'V'
    }

    /// `dtype.char`
    fn char(&self) -> u8 {
        0
    }

    /// Whether the class follows the rules for old types: dispatching may cast its elements to
    /// find a loop, and casts to and from other legacy classes are looked for in both of them.
    fn is_legacy(&self) -> bool {
        false
    }

    /// Whether there are instances that differ in more than their byte order. They are made
    /// with [`DType::with_user_params`].
    fn is_parametric(&self) -> bool {
        false
    }

    /// Whether elements behave like numbers (`dtype._is_numeric`).
    fn is_numeric(&self) -> bool {
        false
    }

    /// The class for values of both this class, whose type number is `own`, and `other`, or
    /// `None` if this one does not know it.
    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        let _ = (own, other);
        None
    }

    /// The instance for values of both. Only parametric classes are asked for it.
    fn common_instance(&self, a: &DType, b: &DType) -> Result<DType> {
        let _ = b;
        Ok(a.clone())
    }

    /// `str(dtype)` and `repr(dtype)` of an instance. For legacy classes it is the name of the
    /// scalar type, which `repr` puts into `dtype(…)`.
    fn describe(&self, dtype: &DType) -> String {
        let _ = dtype;
        self.name().rsplit('.').next().unwrap_or_default().into()
    }

    fn functions(&self) -> &ElementFns {
        const { &ElementFns::NONE }
    }

    /// Additional callbacks that need to know their class. They obey the
    /// same contracts as the corresponding entries in ElementFns.
    fn host_functions(&self) -> &HostFunctions {
        const { &HostFunctions::NONE }
    }

    /// Fill a new, zeroed run with this descriptor's representation of zero.
    /// Most classes need no further work.
    ///
    /// # Safety
    /// The descriptor belongs to this class. The caller provides `n`
    /// writable, zeroed elements spaced by `stride` bytes. If `aligned`
    /// is true, every element meets the descriptor's alignment.
    unsafe fn fill_zero(
        &self,
        dtype: &DType,
        data: *mut u8,
        stride: isize,
        n: usize,
        aligned: bool,
    ) -> Result<()> {
        let _ = (dtype, data, stride, n, aligned);
        Ok(())
    }

    /// Sorts elements in a way of its own instead of with [`ElementFns::compare`].
    fn sort(&self) -> Option<&dyn SortMethod> {
        None
    }

    /// Whatever the host language keeps for the class.
    fn host(&self) -> Option<&(dyn Any + Send + Sync)> {
        None
    }
}

/// Compares two aligned elements in native byte order.
pub type CompareFn = unsafe fn(*const u8, *const u8) -> Ordering;

/// Finds one of `n` contiguous and aligned elements in native byte order, of which there is at
/// least one.
pub type ArgFn = unsafe fn(data: *const u8, n: usize) -> usize;

/// Continues the arithmetic progression that starts with the first two of `n` contiguous and
/// aligned elements.
pub type FillFn = unsafe fn(data: *mut u8, n: usize) -> Result<()>;

/// What can be done with elements of a class apart from casts and ufuncs (`PyArray_ArrFuncs`).
/// Operations without their function fail.
#[derive(Clone, Copy, Default)]
pub struct ElementFns {
    /// For sorting and searching.
    pub compare: Option<CompareFn>,
    /// Whether an element is true, which need not be aligned. By default this is any that has
    /// a bit set.
    pub nonzero: Option<unsafe fn(*const u8) -> bool>,
    pub argmax: Option<ArgFn>,
    pub argmin: Option<ArgFn>,
    pub dot: Option<DotFn>,
    /// For `np.arange`.
    pub fill: Option<FillFn>,
    /// Reverses the byte order of an element, which need not be aligned. A class whose elements
    /// have no byte order needs a function that does nothing to support `byteswap`.
    pub swap: Option<unsafe fn(*mut u8)>,
}

impl ElementFns {
    pub const NONE: ElementFns = ElementFns {
        compare: None,
        nonzero: None,
        argmax: None,
        argmin: None,
        dot: None,
        fill: None,
        swap: None,
    };
}

/// Sorting that a class does itself (`NPY_DT_sort_meth` and `NPY_DT_argsort_meth`).
pub trait SortMethod: Sync {
    /// Fails if elements cannot be sorted in this way. `flags` is 0 for the default order.
    fn check(&self, flags: SortFlags) -> Result<()>;

    /// Sorts `n` contiguous and aligned elements.
    ///
    /// # Safety
    /// The elements must be valid for `dtype`, and writable.
    unsafe fn sort(&self, dtype: &DType, flags: SortFlags, data: *mut u8, n: usize) -> Result<()>;

    /// Moves indices such that the elements they stand for are sorted. Elements are contiguous
    /// and aligned, and indices are in ascending order at first.
    ///
    /// # Safety
    /// There must be a valid element for every index.
    unsafe fn argsort(
        &self,
        dtype: &DType,
        flags: SortFlags,
        data: *const u8,
        indices: &mut [isize],
    ) -> Result<()>;
}

/// A class like those from `PyArray_RegisterDataType`.
///
/// It can be promoted with every type that one of the two can be cast to safely, according to
/// the casts added so far.
pub struct LegacyClass {
    host_functions: HostFunctions,
    name: String,
    scalar_name: String,
    kind: u8,
    char: u8,
    functions: ElementFns,
    host: Option<Params>,
}

impl LegacyClass {
    /// `scalar_name` is the name of the type of single elements, from which the class gets its
    /// own.
    pub fn new(scalar_name: &str, kind: u8, char: u8, functions: ElementFns) -> LegacyClass {
        LegacyClass {
            name: format!("{}.dtype[{scalar_name}]", package::name()),
            scalar_name: scalar_name.into(),
            host_functions: HostFunctions::NONE,
            kind,
            char,
            functions,
            host: None,
        }
    }

    pub fn with_host_functions(self, host_functions: HostFunctions) -> LegacyClass {
        LegacyClass {
            host_functions,
            ..self
        }
    }

    /// Sets what [`UserClass::host`] returns.
    pub fn with_host(self, host: Params) -> LegacyClass {
        LegacyClass {
            host: Some(host),
            ..self
        }
    }
}

impl UserClass for LegacyClass {
    fn name(&self) -> &str {
        &self.name
    }

    fn kind(&self) -> u8 {
        self.kind
    }

    fn char(&self) -> u8 {
        self.char
    }

    fn is_legacy(&self) -> bool {
        true
    }

    /// `legacy_userdtype_common_dtype_function`
    fn common_dtype(&self, own: TypeNum, other: DTypeClass) -> Option<DTypeClass> {
        let DTypeClass::Num(num) = other else {
            return None;
        };
        // Only one of two user-defined types needs to know the answer.
        if !num.is_legacy() || own < num {
            None
        } else if can_cast_safely(own, num) {
            Some(other)
        } else if can_cast_safely(num, own) {
            Some(DTypeClass::Num(own))
        } else {
            super::promote::smallest_common(own, num).map(DTypeClass::Num)
        }
    }

    fn describe(&self, _: &DType) -> String {
        self.scalar_name.clone()
    }

    fn functions(&self) -> &ElementFns {
        &self.functions
    }

    fn host_functions(&self) -> &HostFunctions {
        &self.host_functions
    }

    fn host(&self) -> Option<&(dyn Any + Send + Sync)> {
        self.host.as_deref()
    }
}

/// A cast from or to a user-defined dtype, or between two instances of it.
pub trait Cast: Send + Sync + 'static {
    /// The least safe level that the cast can have for any two dtypes, including that of the
    /// casts to the dtypes which [`resolve`](Self::resolve) chooses. If this is allowed, nobody
    /// asks for the level of a particular cast.
    fn casting(&self) -> Casting;

    /// What the cast entails. Without `to`, this has to find the instance that fits `from`.
    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved>;

    /// Finds the loop for two dtypes that [`resolve`](Self::resolve) has returned.
    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>>;
}

/// See [`Cast::resolve`].
#[derive(Clone, Debug)]
pub struct Resolved {
    /// The dtypes that the loop works on. Where these are not the requested ones, elements are
    /// converted between the two by further casts.
    pub from: DType,
    pub to: DType,
    pub safety: Casting,
    /// Set if the result is already there in the memory of the original, that many bytes
    /// after the start of the element.
    pub view_offset: Option<isize>,
}

type Casts = HashMap<(TypeNum, TypeNum), &'static dyn Cast>;

static CASTS: RwLock<Option<Casts>> = RwLock::new(None);

/// Adds the cast from one class to another, at least one of which has to be user-defined
/// (`PyArray_AddCastingImplementation`).
///
/// There always are casts from and to `object` and `void`. Legacy classes also have the one
/// between their own instances.
///
/// # Safety
/// The dtypes that [`Cast::resolve`] gives must belong to the classes `from` and `to`, and a view
/// offset must lead to an element within the original. The transfer for them must be sound for all
/// elements, whatever their bytes are.
pub unsafe fn add_cast(from: TypeNum, to: TypeNum, cast: impl Cast) -> Result<()> {
    let is_user = |num| matches!(num, TypeNum::User(_));
    if !is_user(from) && !is_user(to) {
        return Err(Error::value(
            "At least one of the types of a cast must be user-defined.",
        ));
    }
    let is_general = |num| matches!(num, TypeNum::Object | TypeNum::Void);
    let mut casts = CASTS.write().unwrap_or_else(PoisonError::into_inner);
    let casts = casts.get_or_insert_default();
    if is_general(from) || is_general(to) || casts.contains_key(&(from, to)) {
        return Err(Error::runtime(format!(
            "A cast was already added for {} -> {}. (method: legacy_cast)",
            DTypeClass::Num(from).repr(),
            DTypeClass::Num(to).repr()
        )));
    }
    casts.insert((from, to), Box::leak(Box::new(cast)));
    Ok(())
}

/// The cast between two classes that was added with [`add_cast`], or that legacy classes have
/// anyway.
pub(crate) fn find_cast(from: TypeNum, to: TypeNum) -> Option<&'static dyn Cast> {
    let casts = CASTS.read().unwrap_or_else(PoisonError::into_inner);
    let found = casts.as_ref().and_then(|casts| casts.get(&(from, to)));
    match found {
        Some(cast) => Some(*cast),
        None if from == to && from.is_user() && from.is_legacy() => Some(&SameClass),
        None => None,
    }
}

/// Converts `n` contiguous and aligned elements in native byte order
/// (`PyArray_VectorUnaryFunc`).
pub type CastFn = unsafe fn(from: *const u8, to: *mut u8, n: usize) -> Result<()>;

/// A cast by a simple function (`PyArray_RegisterCastFunc`).
pub struct LegacyCast {
    to: TypeNum,
    func: CastFn,
    casting: Casting,
}

impl LegacyCast {
    /// `is_safe` is what `PyArray_RegisterCanCast` declares. Casts that are not safe may still
    /// be allowed by `same_kind`, depending on the kinds of the two types.
    pub fn new(from: TypeNum, to: TypeNum, func: CastFn, is_safe: bool) -> LegacyCast {
        LegacyCast {
            to,
            func,
            casting: Self::rule(from, to, is_safe),
        }
    }

    /// Safety of a traditional registered conversion. A host can mark a
    /// conversion safe separately from providing its implementation.
    pub fn rule(from: TypeNum, to: TypeNum, is_safe: bool) -> Casting {
        let kind = |num: TypeNum| match num {
            TypeNum::User(user) => user.class().kind(),
            num => num.kind(),
        };
        // `dtype_kind_to_ordering`
        let order = |kind: u8| b"buifcSUVO".iter().position(|&other| other == kind);
        // Timedeltas are what integers can be cast to, but nothing else is said about them.
        let to_kind = if kind(to) == b'm' { b'i' } else { kind(to) };
        if is_safe {
            Casting::Safe
        } else if order(kind(from)).is_some_and(|from| Some(from) <= order(to_kind)) {
            Casting::SameKind
        } else {
            Casting::Unsafe
        }
    }
}

impl Cast for LegacyCast {
    fn casting(&self) -> Casting {
        self.casting
    }

    /// `simple_cast_resolve_descriptors`
    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved> {
        Ok(Resolved {
            from: from.to_native(),
            to: to.map_or_else(|| self.to.into(), DType::to_native),
            safety: self.casting,
            view_offset: None,
        })
    }

    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>> {
        Ok(Box::new(CallFn {
            func: self.func,
            sizes: (from.itemsize() as isize, to.itemsize() as isize),
        }))
    }
}

struct CallFn {
    func: CastFn,
    sizes: (isize, isize),
}

impl Transfer for CallFn {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        // SAFETY: the caller vouches for both runs, which are aligned because the flags do not
        // say that they need not be.
        unsafe {
            if (ss, ds) == self.sizes {
                return (self.func)(src, dst, n);
            }
            for i in 0..n as isize {
                (self.func)(src.offset(i * ss), dst.offset(i * ds), 1)?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // NumPy assumes that these functions use Python. It cannot know better.
        LoopFlags::NEEDS_HOST
    }
}

/// The cast between instances of a legacy class, which can only have different byte orders.
struct SameClass;

impl Cast for SameClass {
    fn casting(&self) -> Casting {
        Casting::No
    }

    /// `legacy_same_dtype_resolve_descriptors`
    fn resolve(&self, from: &DType, to: Option<&DType>) -> Result<Resolved> {
        let to = to.cloned().unwrap_or_else(|| from.to_native());
        let is_same = from.is_swapped() == to.is_swapped();
        Ok(Resolved {
            from: from.clone(),
            to,
            safety: if is_same { Casting::No } else { Casting::Equiv },
            view_offset: is_same.then_some(0),
        })
    }

    fn transfer(&self, from: &DType, to: &DType) -> Result<Box<dyn Transfer>> {
        let swap = if from.is_swapped() == to.is_swapped() {
            None
        } else {
            Some(
                from.user()
                    .and_then(UserType::swap)
                    .ok_or_else(|| no_swap(from))?,
            )
        };
        Ok(Box::new(Copy {
            size: from.itemsize(),
            swap,
        }))
    }
}

/// `raise_missing_copyswap`
#[cold]
fn no_swap(dtype: &DType) -> Error {
    Error::type_(format!("dtype {dtype} does not implement copyswap"))
}

struct Copy {
    size: usize,
    swap: Option<Swap>,
}

impl Transfer for Copy {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs, which may be identical.
            unsafe {
                let item = dst.offset(i * ds);
                src.offset(i * ss).copy_to(item, self.size);
                if let Some(swap) = self.swap {
                    swap.call(item);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NEEDS_HOST | LoopFlags::UNALIGNED_OK
    }
}

impl DType {
    /// The class of a user-defined dtype.
    #[inline]
    pub fn user(&self) -> Option<UserType> {
        match self.num() {
            TypeNum::User(user) => Some(user),
            _ => None,
        }
    }

    /// Fails if the class of the dtype does not implement `copyswap`, with which some operations
    /// of NumPy move elements around or swap their bytes. That only concerns user-defined dtypes
    /// and strings of variable width. Structs implement it, whatever their fields are.
    pub fn has_copyswap(&self) -> Result<()> {
        let is_missing = match self.user() {
            Some(user) => user.swap().is_none(),
            None => self.num() == TypeNum::VString,
        };
        if is_missing {
            Err(no_swap(self))
        } else {
            Ok(())
        }
    }

    /// Fails if this dtype or one in it does not implement `copyswap`.
    pub fn check_swappable(&self) -> Result<()> {
        if let Some(fields) = self.fields()
            && self.num() == TypeNum::Void
        {
            return fields
                .iter()
                .try_for_each(|field| field.dtype.check_swappable());
        }
        let inner = self.block_element();
        if inner.ptr_eq(self) {
            self.has_copyswap()
        } else {
            inner.check_swappable()
        }
    }
}

/// A host may register the same adapter for several types. In that case an
/// ordinary function pointer by itself cannot tell it which class owns the
/// element. Bind the class once when choosing a loop, outside the inner loop.
macro_rules! element_callbacks {
    ($($method:ident : $bound:ident($($arg:ident: $ty:ty),*) -> $out:ty),* $(,)?) => {
        #[derive(Clone, Copy, Default)]
        pub struct HostFunctions {
            $(pub $method: Option<unsafe fn(UserType, $($ty),*) -> $out>,)*
        }

        impl HostFunctions {
            const NONE: Self = Self { $($method: None,)* };
        }

        $(
            #[derive(Clone, Copy)]
            pub enum $bound {
                Local(unsafe fn($($ty),*) -> $out),
                Host(UserType, unsafe fn(UserType, $($ty),*) -> $out),
            }

            impl $bound {
                /// # Safety
                /// Same preconditions as the corresponding ElementFns operation.
                #[inline]
                pub unsafe fn call(self, $($arg: $ty),*) -> $out {
                    // SAFETY: the caller supplies the elements of this class.
                    unsafe {
                        match self {
                            Self::Local(f) => f($($arg),*),
                            Self::Host(class, f) => f(class, $($arg),*),
                        }
                    }
                }
            }

            impl UserType {
                pub fn $method(self) -> Option<$bound> {
                    let class = self.class();
                    if let Some(f) = class.host_functions().$method {
                        return Some($bound::Host(self, f));
                    }
                    class.functions().$method.map($bound::Local)
                }
            }
        )*
    }
}

element_callbacks! {
    compare: Comparison(a: *const u8, b: *const u8) -> Ordering,
    nonzero: Nonzero(item: *const u8) -> bool,
    argmax: Maximum(data: *const u8, n: usize) -> usize,
    argmin: Minimum(data: *const u8, n: usize) -> usize,
    dot: Product(a: *const u8, sa: isize, b: *const u8, sb: isize, out: *mut u8, n: usize) -> Result<()>,
    fill: Fill(data: *mut u8, n: usize) -> Result<()>,
    swap: Swap(item: *mut u8) -> (),
}

impl Product {
    pub(crate) fn for_type(num: TypeNum, conjugate: bool) -> Option<Self> {
        match num {
            TypeNum::User(user) => user.dot(),
            _ if conjugate => crate::loops::dotc(num).map(Self::Local),
            _ => crate::loops::dot(num).map(Self::Local),
        }
    }
}
