//! Data type descriptors: NumPy's `dtype`.
//!
//! A [`DType`] is an immutable, reference counted description of one array
//! element. Comparing two with `==` follows `np.dtype.__eq__`: equivalent layouts
//! are equal even when the type numbers differ (`long` and `long long`).
//!
//! The submodules have the rules for dtypes: what casts between them are like
//! ([`cast_info`], [`can_cast_types`]), what several of them have in common
//! ([`promote_types`], [`result_type`]), and which one fits given data
//! ([`min_scalar_type`], [`adapt_to_array`]). New element types are added with [`user`].

mod adapt;
mod castinfo;
mod minimal;
mod parse;
mod promote;
mod repr;
mod structs;
mod typenum;
pub mod user;

pub use adapt::{adapt_to_array, requested_class};
pub(crate) use castinfo::same_representation;
pub use castinfo::{
    CastInfo, can_cast_pyscalar, can_cast_safely, can_cast_type_numbers, can_cast_types, cast_info,
    cast_info_to_class, cast_safety, cast_to_class, is_view_safe_cast, resolve_cast_to_class,
    same_value_name,
};
pub use minimal::min_scalar_type;
pub use parse::{TypeCode, is_removed};
pub use promote::{
    DTypeClass, OpType, common_class, common_typenum, concatenation_dtype, dtype_for_scalar,
    promote_classes, promote_to_class, promote_types, result_type,
};
pub use structs::StructBuilder;
pub use typenum::{LONG_IS_64, TypeNum};

use crate::dims::{Dims, MAXDIMS, checked_product};
use crate::error::{Error, ErrorKind, Result};
use crate::flags::{Casting, bit_flags};
use crate::object::HostObject;
use crate::vstring::VStringInfo;
use std::any::Any;
use std::cell::Cell;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::mem::ManuallyDrop;
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, LazyLock};
use std::{mem, ptr};

bit_flags! {
    /// Per-dtype flags (`NPY_ITEM_REFCOUNT` and friends, `dtype.flags`).
    ItemFlags: u64 {
        REFCOUNT = 0x01;
        LIST_PICKLE = 0x02;
        IS_POINTER = 0x04;
        NEEDS_INIT = 0x08;
        /// Set for objects and, for the sake of `dtype.flags`, for all structured
        /// dtypes. See [`DType::needs_api`] for whether the host is needed.
        NEEDS_PYAPI = 0x10;
        USE_GETITEM = 0x20;
        USE_SETITEM = 0x40;
        ALIGNED_STRUCT = 0x80;
        /// The offsets or the size of the struct were chosen such that there are
        /// holes, whose contents a copy must leave alone. Not set for padding
        /// from `align=True`.
        NOT_TRIVIALLY_COPYABLE = 0x100;
        /// Flags a struct inherits from its fields.
        FROM_FIELDS = 0x08 | 0x02 | 0x01 | 0x10 | 0x100;
        OBJECT = 0x02 | 0x20 | 0x04 | 0x01 | 0x08 | 0x10;
    }
}

/// How the bytes of an element are ordered.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
pub enum ByteOrder {
    /// `=`: this machine's order.
    Native,
    /// `<` or `>`, which is this machine's order. Means the same as `Native`, but
    /// `newbyteorder("<")` and `newbyteorder("S")` make this difference.
    Explicit,
    /// The opposite of this machine's order.
    Swapped,
    /// `|`: single bytes, raw data and object pointers.
    NotApplicable,
}

impl ByteOrder {
    /// `dtype.byteorder`.
    pub const fn char(self) -> u8 {
        match self {
            ByteOrder::Native => b'=',
            ByteOrder::Explicit => Self::NATIVE_CHAR,
            ByteOrder::Swapped => Self::SWAPPED_CHAR,
            ByteOrder::NotApplicable => b'|',
        }
    }

    pub const NATIVE_CHAR: u8 = if cfg!(target_endian = "little") {
        b'<'
    } else {
        b'>'
    };
    pub const SWAPPED_CHAR: u8 = if cfg!(target_endian = "little") {
        b'>'
    } else {
        b'<'
    };
}

/// Argument of `dtype.newbyteorder`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ByteOrderChange {
    /// `S`: flip whatever is there.
    Swap,
    Little,
    Big,
    /// `=` or `N`.
    Native,
    /// `|` or `I`: leave alone.
    Ignore,
}

/// Units of `datetime64` and `timedelta64`, numbered like `NPY_FR_*`.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Hash)]
#[repr(i32)]
pub enum DatetimeUnit {
    Year = 0,
    Month = 1,
    Week = 2,
    Day = 4,
    Hour = 5,
    Minute = 6,
    Second = 7,
    Millisecond = 8,
    Microsecond = 9,
    Nanosecond = 10,
    Picosecond = 11,
    Femtosecond = 12,
    Attosecond = 13,
    Generic = 14,
}

impl DatetimeUnit {
    pub const ALL: [DatetimeUnit; 14] = {
        use DatetimeUnit::*;
        [
            Year,
            Month,
            Week,
            Day,
            Hour,
            Minute,
            Second,
            Millisecond,
            Microsecond,
            Nanosecond,
            Picosecond,
            Femtosecond,
            Attosecond,
            Generic,
        ]
    };

    pub const fn name(self) -> &'static str {
        match self {
            DatetimeUnit::Year => "Y",
            DatetimeUnit::Month => "M",
            DatetimeUnit::Week => "W",
            DatetimeUnit::Day => "D",
            DatetimeUnit::Hour => "h",
            DatetimeUnit::Minute => "m",
            DatetimeUnit::Second => "s",
            DatetimeUnit::Millisecond => "ms",
            DatetimeUnit::Microsecond => "us",
            DatetimeUnit::Nanosecond => "ns",
            DatetimeUnit::Picosecond => "ps",
            DatetimeUnit::Femtosecond => "fs",
            DatetimeUnit::Attosecond => "as",
            DatetimeUnit::Generic => "generic",
        }
    }
}

/// The parameter of a datetime dtype: `num` multiples of `unit`. Laid out like
/// `PyArray_DatetimeMetaData`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Hash)]
#[repr(C)]
pub struct DatetimeMeta {
    pub unit: DatetimeUnit,
    pub num: i32,
}

impl DatetimeMeta {
    pub const GENERIC: DatetimeMeta = DatetimeMeta {
        unit: DatetimeUnit::Generic,
        num: 1,
    };

    pub const fn new(unit: DatetimeUnit, num: i32) -> DatetimeMeta {
        DatetimeMeta { unit, num }
    }
}

/// To what the datetime kernels work with.
impl From<DatetimeMeta> for rnp_datetime::meta::DatetimeMetaData {
    fn from(meta: DatetimeMeta) -> Self {
        let base = rnp_datetime::unit::DatetimeUnit::from_raw(meta.unit as i32)
            .expect("both number the units like NumPy");
        rnp_datetime::meta::DatetimeMetaData::new(base, meta.num)
    }
}

impl From<rnp_datetime::error::DatetimeError> for Error {
    /// The exception NumPy raises. For
    /// [`Interrupted`](rnp_datetime::error::DatetimeError::Interrupted) the
    /// environment that was given to the kernel has the actual one.
    fn from(error: rnp_datetime::error::DatetimeError) -> Error {
        use crate::error::ErrorKind;
        use rnp_datetime::error::ExceptionClass;
        let kind = match error.exception() {
            ExceptionClass::TypeError => ErrorKind::Type,
            ExceptionClass::ValueError => ErrorKind::Value,
            ExceptionClass::OverflowError => ErrorKind::Overflow,
            ExceptionClass::RuntimeError | ExceptionClass::Pending => ErrorKind::Runtime,
            ExceptionClass::OSError => ErrorKind::Os,
            ExceptionClass::UnicodeEncodeError => ErrorKind::UnicodeEncode,
            ExceptionClass::UnicodeDecodeError => ErrorKind::UnicodeDecode,
        };
        Error::new(kind, error.to_string())
    }
}

impl From<rnp_datetime::meta::DatetimeMetaData> for DatetimeMeta {
    fn from(meta: rnp_datetime::meta::DatetimeMetaData) -> Self {
        let unit = DatetimeUnit::ALL
            .into_iter()
            .find(|&unit| unit as i32 == meta.base.raw())
            .expect("both number the units like NumPy");
        DatetimeMeta::new(unit, meta.num)
    }
}

/// What the host language attaches to a dtype. The Python extension keeps the
/// scalar type override and the metadata dict here, so that both survive a trip
/// through the engine, which only needs the parts that text forms of dtypes show.
pub trait Extension: Any + Send + Sync {
    /// The scalar type with its module, such as `numpy.record`, if it is not the
    /// one of the type number.
    fn type_name(&self) -> Option<String>;
}

pub type Ext = Arc<dyn Extension>;

/// A field title. NumPy allows any object; only strings mean something here.
#[derive(Clone)]
pub enum Title {
    Str(Arc<str>),
    Foreign(HostObject),
}

/// Whether `dtype.fields` has the title of a field among its keys, so that the field
/// is found by its title as well.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum TitleKey {
    /// There is no title, or a new dtype has one that is no string. NumPy also loses
    /// all titles when it renames the fields or changes their byte order.
    #[default]
    None,
    /// Before the name: canonical dtypes and selections of fields, with any title.
    First,
    /// After the name: new dtypes.
    Last,
}

/// One field of a structured dtype.
#[derive(Clone)]
pub struct Field {
    pub name: Arc<str>,
    pub dtype: DType,
    pub offset: usize,
    pub title: Option<Title>,
    pub title_key: TitleKey,
}

impl Field {
    /// The title if the field can be found by it.
    pub fn key_title(&self) -> Option<&Arc<str>> {
        match &self.title {
            Some(Title::Str(title)) if self.title_key != TitleKey::None => Some(title),
            _ => None,
        }
    }
}

/// Finds a field by its name or its title.
pub fn find_field<'a>(fields: &'a [Field], name: &str) -> Option<&'a Field> {
    let has_title = |field: &&Field| field.key_title().is_some_and(|title| **title == *name);
    let named = fields.iter().find(|field| *field.name == *name);
    named.or_else(|| fields.iter().find(has_title))
}

/// What distinguishes instances that share a type number.
#[derive(Clone)]
pub enum Detail {
    Plain,
    Datetime(DatetimeMeta),
    /// A `void` that is really a fixed-shape block of another dtype.
    Subarray {
        base: DType,
        shape: Dims,
    },
    /// A `void` with named fields, possibly zero of them.
    Struct {
        fields: Box<[Field]>,
    },
    VString(VStringInfo),
    /// The parameters of a user-defined class.
    User(user::Params),
}

/// The contents of a [`DType`].
pub struct Descr {
    num: TypeNum,
    byteorder: ByteOrder,
    flags: ItemFlags,
    itemsize: usize,
    alignment: usize,
    detail: Detail,
    /// See [`DType::with_fields_of`].
    union_fields: Option<Box<[Field]>>,
    ext: Option<Ext>,
    host: HostSlot,
    nested: Nested,
    /// Whether this is one of [`BUILTINS`].
    is_builtin: bool,
}

/// Maximum nesting for storage and recursive field operations. A struct of
/// numbers has two levels. Standalone subarray descriptors can be deeper.
pub const MAX_LEVELS: u32 = 100;

/// What a dtype has because of others that it contains.
#[derive(Clone, Copy, Default)]
struct Nested {
    levels: u32,
    /// A descriptor can represent padding on a block of zero elements
    /// for introspection. Its axes cannot represent this storage.
    padded_block: bool,
    /// The size of the [canonical form](DType::to_native). It is larger than the dtype itself if
    /// fields overlap.
    packed: usize,
}

impl Nested {
    fn of(descr: &Descr) -> Nested {
        let deepest = |fields: &[Field]| fields.iter().map(|f| f.dtype.0.nested.levels).max();
        let mut padded_block = false;
        let (mut inner, packed) = match &descr.detail {
            Detail::Subarray { base, shape } => {
                let Nested {
                    levels,
                    packed,
                    padded_block: padded,
                } = base.0.nested;
                let items = crate::dims::product(shape) as usize;
                padded_block = padded || base.itemsize().checked_mul(items) != Some(descr.itemsize);
                (levels, packed.saturating_mul(items))
            }
            Detail::Struct { fields } => {
                padded_block = fields.iter().any(|f| f.dtype.0.nested.padded_block);
                let aligned = descr.flags.contains(ItemFlags::ALIGNED_STRUCT);
                let sizes = fields.iter().map(|field| {
                    let alignment = if aligned { field.dtype.alignment() } else { 1 };
                    (field.dtype.0.nested.packed, alignment.max(1))
                });
                let packed = structs::packed_size(sizes).unwrap_or(usize::MAX);
                (deepest(fields).unwrap_or(0), packed)
            }
            _ => (0, descr.itemsize),
        };
        if let Some(fields) = &descr.union_fields {
            inner = deepest(fields).unwrap_or(0).max(inner);
            padded_block |= fields.iter().any(|f| f.dtype.0.nested.padded_block);
        }
        let levels = inner.saturating_add(1);
        Nested {
            levels,
            packed,
            padded_block,
        }
    }
}

/// The parts of a dtype that can contain other dtypes.
type Parts = (Detail, Option<Box<[Field]>>, Option<Ext>);

thread_local! {
    /// What is left to drop of the dtype that this thread is dropping.
    static DROPPING: Cell<*mut Vec<Parts>> = const { Cell::new(ptr::null_mut()) };
}

impl Drop for Descr {
    /// Drops the levels of nested dtypes one after the other. Objects of the host can refer to
    /// further dtypes, and dropping such a chain would overflow the stack otherwise.
    fn drop(&mut self) {
        if self.ext.is_none()
            && self.union_fields.is_none()
            && !matches!(self.detail, Detail::Subarray { .. } | Detail::Struct { .. })
        {
            return;
        }
        let parts = (
            mem::replace(&mut self.detail, Detail::Plain),
            self.union_fields.take(),
            self.ext.take(),
        );
        let outer = DROPPING.get();
        if !outer.is_null() {
            // SAFETY: points to the list of a call of this function further up on this
            // thread's stack, which does not hold a reference to it at the moment.
            unsafe { (*outer).push(parts) };
            return;
        }
        /// Forgets the list even if dropping something in it panics.
        struct Forget;
        impl Drop for Forget {
            fn drop(&mut self) {
                DROPPING.set(ptr::null_mut());
            }
        }
        let mut pending = vec![parts];
        let pending = &raw mut pending;
        let _forget = Forget;
        DROPPING.set(pending);
        // SAFETY: only this thread knows about the list, and every use of it is over
        // before the next one starts.
        while let Some(parts) = unsafe { (*pending).pop() } {
            drop(parts);
        }
    }
}

/// Where the host language remembers its own object for a dtype, so that the
/// same [`DType`] always appears as the same `dtype` object. The host resets it
/// to null when that object dies; the engine never looks at it.
#[derive(Default)]
pub struct HostSlot(AtomicPtr<c_void>);

impl HostSlot {
    #[inline]
    pub fn get(&self) -> *mut c_void {
        self.0.load(Ordering::Acquire)
    }

    /// # Safety
    /// All code that uses the slot must agree about what is in it. For a host with objects, that
    /// is an object for this very dtype, or null as soon as it is gone.
    #[inline]
    pub unsafe fn set(&self, object: *mut c_void) {
        self.0.store(object, Ordering::Release);
    }
}

/// NumPy's `dtype`: cheap to clone, compared by equivalence.
///
/// References to the builtin dtypes are not counted. Every array has at least one,
/// so that all threads would fight over the counters.
pub struct DType(ManuallyDrop<Arc<Descr>>);

impl Clone for DType {
    #[inline]
    fn clone(&self) -> DType {
        if self.0.is_builtin {
            // SAFETY: `BUILTINS` keeps its reference forever, and `drop` does not give
            // this one back.
            return DType(unsafe { std::ptr::read(&self.0) });
        }
        DType(ManuallyDrop::new(Arc::clone(&self.0)))
    }
}

impl Drop for DType {
    #[inline]
    fn drop(&mut self) {
        if !self.0.is_builtin {
            // SAFETY: not used after this.
            unsafe { ManuallyDrop::drop(&mut self.0) }
        }
    }
}

static BUILTINS: LazyLock<Vec<DType>> = LazyLock::new(|| {
    TypeNum::ALL[..TypeNum::NTYPES_LEGACY]
        .iter()
        .map(|&num| {
            let mut descr = DType::new_builtin(num).to_descr();
            descr.is_builtin = true;
            DType::from_descr(descr)
        })
        .collect()
});

/// Not part of [`BUILTINS`] because the type number is no index.
static VSTRING: LazyLock<DType> = LazyLock::new(|| DType::vstring(VStringInfo::default()));

impl DType {
    fn from_descr(mut descr: Descr) -> DType {
        descr.nested = Nested::of(&descr);
        DType(ManuallyDrop::new(Arc::new(descr)))
    }

    /// The dtype if it is not nested too deeply, and if its canonical form is not too large. Every
    /// function that puts dtypes together has to ask for this, unless the result is nested like
    /// what it was made from.
    fn checked(self) -> Result<DType> {
        self.check_storage()?;
        structs::checked_size(self.0.nested.packed)?;
        Ok(self)
    }

    fn new_builtin(num: TypeNum) -> DType {
        DType::from_descr(Descr {
            num,
            byteorder: if num.has_byteorder() {
                ByteOrder::Native
            } else {
                ByteOrder::NotApplicable
            },
            flags: match num {
                TypeNum::Object => ItemFlags::OBJECT,
                // Not everything is a character.
                TypeNum::Unicode => ItemFlags::NEEDS_INIT,
                TypeNum::VString => {
                    ItemFlags::REFCOUNT
                        | ItemFlags::LIST_PICKLE
                        | ItemFlags::NEEDS_INIT
                        | ItemFlags::USE_GETITEM
                        | ItemFlags::USE_SETITEM
                }
                _ => ItemFlags::NONE,
            },
            itemsize: num.itemsize(),
            alignment: num.alignment(),
            detail: if num.is_datetime() {
                Detail::Datetime(DatetimeMeta::GENERIC)
            } else {
                Detail::Plain
            },
            union_fields: None,
            ext: None,
            host: HostSlot::default(),
            nested: Nested::default(),
            is_builtin: false,
        })
    }

    /// See [`HostSlot`].
    #[inline]
    pub fn host_slot(&self) -> &HostSlot {
        &self.0.host
    }

    /// The dtype of a new class, which will be registered as `num`.
    fn new_user(num: TypeNum, layout: user::Layout) -> DType {
        DType::from_descr(Descr {
            num,
            byteorder: layout.byteorder,
            flags: layout.flags,
            itemsize: layout.itemsize,
            alignment: layout.alignment,
            detail: layout.params.map_or(Detail::Plain, Detail::User),
            union_fields: None,
            ext: None,
            host: HostSlot::default(),
            nested: Nested::default(),
            // The registry keeps it forever.
            is_builtin: true,
        })
    }

    /// Another instance of the same user-defined class, which has to expect these parameters.
    pub fn with_user_params(&self, params: user::Params) -> DType {
        assert!(self.num().is_user(), "a user-defined dtype");
        let mut descr = self.to_descr();
        descr.detail = Detail::User(params);
        DType::from_descr(descr)
    }

    /// An instance whose element layout is chosen by a registered class.
    ///
    /// # Safety
    /// Every operation registered by the class must support this layout and
    /// these parameters. The class must not require reference management.
    pub unsafe fn with_user_layout(
        &self,
        params: user::Params,
        itemsize: usize,
        alignment: usize,
    ) -> DType {
        assert!(self.num().is_user() && !self.has_refs());
        assert!(
            alignment.is_power_of_two()
                && alignment <= 16
                && itemsize > 0
                && itemsize.is_multiple_of(alignment)
        );
        let mut descr = self.to_descr();
        descr.detail = Detail::User(params);
        descr.itemsize = itemsize;
        descr.alignment = alignment;
        DType::from_descr(descr)
    }

    /// The singleton for a type number in native byte order
    /// (`PyArray_DescrFromType`). Flexible types have item size 0 and
    /// datetimes the generic unit. `VString` has no singleton: this gives a new
    /// `StringDType()`.
    pub fn builtin(num: TypeNum) -> DType {
        match (num, num.index()) {
            (TypeNum::VString, _) => DType::vstring(VStringInfo::default()),
            (_, Some(index)) => BUILTINS[index].clone(),
            (_, None) => DType::builtin_ref(num).clone(),
        }
    }

    /// Borrows the singleton for a type number. See [`DType::builtin`].
    pub fn builtin_ref(num: TypeNum) -> &'static DType {
        match num {
            TypeNum::VString => &VSTRING,
            TypeNum::User(user) => user.default_dtype(),
            num => &BUILTINS[num.index().expect("all other types have an index")],
        }
    }

    /// The dtype of a Rust element type.
    pub fn of<T: crate::element::Element>() -> DType {
        DType::builtin(T::TYPE)
    }

    pub fn object() -> DType {
        DType::builtin(TypeNum::Object)
    }

    pub fn intp() -> DType {
        DType::builtin(TypeNum::INTP)
    }

    pub fn boolean() -> DType {
        DType::builtin(TypeNum::Bool)
    }

    /// Fixed-width byte strings, `S<n>`.
    pub fn bytes(n: usize) -> DType {
        DType::builtin(TypeNum::String).with_itemsize(n)
    }

    /// Fixed-width unicode strings of `nchars` code points, `U<n>`.
    pub fn unicode(nchars: usize) -> DType {
        let size = nchars.checked_mul(4).expect("a size that fits into usize");
        DType::builtin(TypeNum::Unicode).with_itemsize(size)
    }

    /// Raw data, `V<n>`.
    pub fn void(n: usize) -> DType {
        DType::builtin(TypeNum::Void).with_itemsize(n)
    }

    /// `datetime64[meta]`.
    pub fn datetime64(meta: DatetimeMeta) -> DType {
        DType::builtin(TypeNum::Datetime).with_datetime_meta(meta)
    }

    /// `timedelta64[meta]`.
    pub fn timedelta64(meta: DatetimeMeta) -> DType {
        DType::builtin(TypeNum::Timedelta).with_datetime_meta(meta)
    }

    /// `StringDType` with the given parameters.
    pub fn vstring(info: VStringInfo) -> DType {
        let mut descr = DType::new_builtin(TypeNum::VString).to_descr();
        descr.detail = Detail::VString(info);
        DType::from_descr(descr)
    }

    /// A fixed-shape block of `base` elements, `np.dtype((base, shape))`. A block
    /// of blocks stays one. An empty shape gives `base` itself.
    pub fn subarray(base: DType, shape: &[isize]) -> Result<DType> {
        if shape.is_empty() {
            return Ok(base);
        }
        DType::block(base, shape)
    }

    /// Like [`subarray`](Self::subarray), but an empty shape makes a block of a single element.
    /// NumPy has them for empty shapes that are no tuple.
    pub fn block(base: DType, shape: &[isize]) -> Result<DType> {
        let dtype = DType::block_descriptor(base, shape)?;
        dtype.check_storage()?;
        Ok(dtype)
    }

    /// Like [`block`](Self::block), but allow a host to describe nested
    /// subarrays even after they cease to be usable for storage. Each layer
    /// owns a reference to its immediate base. Size and depth are cached so
    /// adding a layer never walks the chain.
    pub fn block_descriptor(base: DType, shape: &[isize]) -> Result<DType> {
        let invalid = |what: &str| Error::value(format!("invalid shape in fixed-type tuple{what}"));
        if shape.len() > MAXDIMS {
            return Err(invalid("."));
        }
        for &dim in shape {
            if dim < 0 {
                return Err(invalid(": dimension smaller then zero."));
            }
            if dim > i32::MAX as isize {
                return Err(invalid(": dimension does not fit into a C int."));
            }
        }
        let itemsize = checked_product(shape)
            .and_then(|items| base.itemsize().checked_mul(items as usize))
            .filter(|&size| {
                size <= i32::MAX as usize && checked_product(shape) <= Some(i32::MAX as isize)
            })
            .ok_or_else(|| invalid(": dtype size in bytes must fit into a C int."))?;
        let dtype = DType::from_descr(Descr {
            num: TypeNum::Void,
            byteorder: ByteOrder::NotApplicable,
            flags: base.flags(),
            itemsize,
            alignment: base.alignment(),
            detail: Detail::Subarray {
                base,
                shape: shape.into(),
            },
            union_fields: None,
            ext: None,
            host: HostSlot::default(),
            nested: Nested::default(),
            is_builtin: false,
        });
        dtype.check_block_size()?;
        structs::checked_size(dtype.0.nested.packed)?;
        Ok(dtype)
    }

    /// The same block with another element type.
    fn with_subarray_base(&self, base: DType, shape: &Dims) -> DType {
        let mut descr = self.to_descr();
        descr.itemsize = crate::dims::product(shape) as usize * base.itemsize();
        descr.alignment = base.alignment();
        descr.flags = base.flags();
        descr.detail = Detail::Subarray {
            base,
            shape: shape.clone(),
        };
        // They came from a dtype of the old size.
        let size = descr.itemsize;
        descr
            .union_fields
            .take_if(|fields| !structs::are_inside(fields, size));
        DType::from_descr(descr)
    }

    fn to_descr(&self) -> Descr {
        let d = &*self.0;
        Descr {
            num: d.num,
            byteorder: d.byteorder,
            flags: d.flags,
            itemsize: d.itemsize,
            alignment: d.alignment,
            detail: d.detail.clone(),
            union_fields: d.union_fields.clone(),
            ext: d.ext.clone(),
            host: HostSlot::default(),
            nested: Nested::default(),
            is_builtin: false,
        }
    }

    /// A new instance with the same contents (`PyArray_DescrNew`).
    pub fn duplicate(&self) -> DType {
        DType::from_descr(self.to_descr())
    }

    /// Same dtype with another element size, for strings and raw bytes.
    ///
    /// # Panics
    /// If elements cannot have this size.
    pub fn with_itemsize(&self, itemsize: usize) -> DType {
        if self.itemsize() == itemsize {
            return self.clone();
        }
        assert!(
            self.has_any_size() && itemsize.is_multiple_of(self.unit()),
            "{self:?} cannot have {itemsize} bytes"
        );
        let mut descr = self.to_descr();
        descr.itemsize = itemsize;
        DType::from_descr(descr)
    }

    /// Reject layouts whose declared size disagrees with the number of
    /// bytes in their subarray axes. Check before expanding the axes:
    /// writers otherwise use the descriptor size on a smaller buffer.
    #[inline]
    pub fn check_storage(&self) -> Result<()> {
        if self.0.nested.levels > MAX_LEVELS {
            let message = format!("dtypes cannot be nested in more than {MAX_LEVELS} levels");
            return Err(Error::new(ErrorKind::Recursion, message));
        }
        self.check_block_size()
    }

    fn check_block_size(&self) -> Result<()> {
        if self.0.nested.padded_block {
            return Err(Error::value("subarray shape and itemsize are inconsistent"));
        }
        Ok(())
    }

    /// Construct a fresh descriptor for a Python `(unsized, length)` tuple.
    /// In this constructor alone NumPy treats a zero-byte subarray without
    /// fields as unsized. Its original shape is preserved, so all the new
    /// bytes are padding. Ordinary `with_itemsize` must reject such changes.
    /// Such descriptors are metadata only. See [`Self::check_storage`].
    pub fn sized_from_tuple(&self, itemsize: usize) -> Result<DType> {
        if !self.looks_unsized()
            || itemsize > i32::MAX as usize
            || !itemsize.is_multiple_of(self.unit())
        {
            return Err(Error::value("invalid itemsize in generic type tuple"));
        }
        let mut descr = self.to_descr();
        descr.itemsize = itemsize;
        Ok(DType::from_descr(descr))
    }

    /// The dtype of a new array for elements of this one: text without a size gets room for one
    /// character (`PyArray_NewFromDescr`).
    pub fn of_new_array(&self) -> DType {
        match self.num() {
            TypeNum::String if self.is_unsized() => self.with_itemsize(1),
            TypeNum::Unicode if self.is_unsized() => self.with_itemsize(4),
            _ => self.clone(),
        }
    }

    /// Always a new instance, even for the unit that the builtin dtype has.
    pub fn with_datetime_meta(&self, meta: DatetimeMeta) -> DType {
        let mut descr = self.to_descr();
        descr.detail = Detail::Datetime(meta);
        DType::from_descr(descr)
    }

    /// Same dtype carrying other host data.
    pub fn with_ext(&self, ext: Option<Ext>) -> DType {
        if ext.is_none() && self.0.ext.is_none() {
            return self.clone();
        }
        let mut descr = self.to_descr();
        descr.ext = ext;
        DType::from_descr(descr)
    }

    /// Same dtype with other flags, as pickles have them. Those that the memory management
    /// depends on stay as they are: whether elements own memory, and who may touch them.
    pub fn with_flags(&self, flags: ItemFlags) -> DType {
        let own = self.flags();
        let mut flags = flags;
        if self.has_refs() {
            let needed = ItemFlags::REFCOUNT | ItemFlags::IS_POINTER | ItemFlags::NEEDS_INIT;
            flags |= own & (needed | ItemFlags::LIST_PICKLE);
        } else if self.num() == TypeNum::Void
            && matches!(self.detail(), Detail::Plain)
            && self.any_fields().is_none()
            && flags.contains(ItemFlags::REFCOUNT)
        {
            // A void descriptor can inherit the flags of an object without
            // inheriting any fields. Keep the view and initialization guards.
            // Only refs::owners identifies pointers, and finds none here.
            flags |= ItemFlags::NEEDS_INIT;
        } else {
            flags = flags.without(ItemFlags::REFCOUNT | ItemFlags::IS_POINTER);
        }
        if self.num().is_user() {
            flags |= own & ItemFlags::NEEDS_PYAPI;
        }
        let mut descr = self.to_descr();
        descr.flags = flags | own & ItemFlags::NOT_TRIVIALLY_COPYABLE;
        DType::from_descr(descr)
    }

    /// Same dtype with another alignment. It only gets lower for subarrays, which are never the
    /// dtype of an array, since loops rely on that of the type.
    pub fn with_alignment(&self, alignment: usize) -> DType {
        let least = match self.has_subarray() {
            true => 1,
            false => self.alignment(),
        };
        let mut descr = self.to_descr();
        descr.alignment = alignment.max(least);
        DType::from_descr(descr)
    }

    /// Same dtype with another byte order for its own bytes, not for those of fields and
    /// sub-arrays; see [`new_byteorder`](Self::new_byteorder).
    pub fn with_byteorder(&self, byteorder: ByteOrder) -> DType {
        if self.0.byteorder == byteorder {
            return self.clone();
        }
        if byteorder == ByteOrder::Native
            && self.0.ext.is_none()
            && self.0.union_fields.is_none()
            && !promote::is_parametric(self.0.num)
        {
            return DType::builtin(self.0.num);
        }
        let mut descr = self.to_descr();
        descr.byteorder = byteorder;
        DType::from_descr(descr)
    }

    /// Rebuild an arbitrarily long chain of blocks from the inside out.
    /// A union or a record ends the chain and has bounded depth.
    fn map_blocks(&self, change: Option<ByteOrderChange>) -> DType {
        let mut blocks = Vec::new();
        let mut inner = self;
        while let Some((base, shape)) = inner.subarray_info()
            && (change.is_none() || inner.any_fields().is_none())
        {
            blocks.push((inner, base, shape));
            inner = base;
        }
        let mut result = match change {
            Some(order) => inner.new_byteorder(order),
            None => inner.to_native(),
        };
        for (block, base, shape) in blocks.into_iter().rev() {
            if change.is_none() && base.ptr_eq(&result) {
                result = block.clone();
            } else if result.itemsize() != base.itemsize() || result.flags() != base.flags() {
                result = block.with_subarray_base(result, shape);
            } else {
                // Keep the original alignment when only the base changes.
                let mut descr = block.to_descr();
                descr.detail = Detail::Subarray {
                    base: result,
                    shape: shape.clone(),
                };
                result = DType::from_descr(descr);
            }
        }
        result
    }

    /// `dtype.newbyteorder`, applied recursively to fields and sub-arrays
    /// (`PyArray_DescrNewByteorder`).
    pub fn new_byteorder(&self, change: ByteOrderChange) -> DType {
        let little = cfg!(target_endian = "little");
        let order = match (self.0.byteorder, change) {
            (ByteOrder::NotApplicable, _) => ByteOrder::NotApplicable,
            (order, ByteOrderChange::Ignore) => order,
            (ByteOrder::Native | ByteOrder::Explicit, ByteOrderChange::Swap) => ByteOrder::Swapped,
            (ByteOrder::Swapped, ByteOrderChange::Swap) => ByteOrder::Explicit,
            (_, ByteOrderChange::Native) => ByteOrder::Native,
            (_, ByteOrderChange::Little) if little => ByteOrder::Explicit,
            (_, ByteOrderChange::Big) if !little => ByteOrder::Explicit,
            (_, ByteOrderChange::Little | ByteOrderChange::Big) => ByteOrder::Swapped,
        };
        let changed = |fields: &[Field]| -> Box<[Field]> {
            let change = |field: &Field| Field {
                dtype: field.dtype.new_byteorder(change),
                title_key: TitleKey::None,
                ..field.clone()
            };
            fields.iter().map(change).collect()
        };
        let detail = match &self.0.detail {
            Detail::Struct { fields } => Detail::Struct {
                fields: changed(fields),
            },
            Detail::Subarray { .. } if self.any_fields().is_none() => {
                return self.map_blocks(Some(change));
            }
            Detail::Subarray { base, shape } => Detail::Subarray {
                base: base.new_byteorder(change),
                shape: shape.clone(),
            },
            _ if self.0.union_fields.is_none() => return self.with_byteorder(order),
            detail => detail.clone(),
        };
        let mut descr = self.to_descr();
        descr.byteorder = order;
        descr.detail = detail;
        descr.union_fields = self.0.union_fields.as_deref().map(changed);
        DType::from_descr(descr)
    }

    /// The canonical form (`NPY_DT_CALL_ensure_canonical`): native byte order, and
    /// structs without unnecessary space between their fields. This is what new
    /// arrays computed from others have. To change only the byte order, use
    /// [`new_byteorder`](Self::new_byteorder).
    pub fn to_native(&self) -> DType {
        match (self.num(), &self.0.detail) {
            (TypeNum::Void, Detail::Struct { fields }) => self.canonical_struct(fields),
            (TypeNum::Void, Detail::Subarray { .. }) => self.map_blocks(None),
            _ if self.is_swapped() => self.new_byteorder(ByteOrderChange::Native),
            _ => self.clone(),
        }
    }

    #[inline]
    pub fn num(&self) -> TypeNum {
        self.0.num
    }

    /// Element size in bytes.
    #[inline]
    pub fn itemsize(&self) -> usize {
        self.0.itemsize
    }

    #[inline]
    pub fn alignment(&self) -> usize {
        self.0.alignment
    }

    #[inline]
    pub fn flags(&self) -> ItemFlags {
        self.0.flags
    }

    #[inline]
    pub fn byteorder(&self) -> ByteOrder {
        self.0.byteorder
    }

    /// `dtype.kind`
    #[inline]
    pub fn kind(&self) -> u8 {
        match self.0.num {
            TypeNum::User(user) => user.class().kind(),
            num => num.kind(),
        }
    }

    /// `dtype.char`
    #[inline]
    pub fn char(&self) -> u8 {
        match self.0.num {
            TypeNum::User(user) => user.class().char(),
            num => num.char(),
        }
    }

    #[inline]
    pub fn detail(&self) -> &Detail {
        &self.0.detail
    }

    #[inline]
    pub fn ext(&self) -> Option<&Ext> {
        self.0.ext.as_ref()
    }

    /// True when this element's own bytes are in the opposite order. Structs
    /// report false; look at their fields.
    #[inline]
    pub fn is_swapped(&self) -> bool {
        self.0.byteorder == ByteOrder::Swapped
    }

    /// `dtype.isnative`, looking into fields and sub-arrays.
    pub fn is_native(&self) -> bool {
        let inner = self.block_element();
        match &inner.0.detail {
            Detail::Struct { fields } => fields.iter().all(|f| f.dtype.is_native()),
            _ => !inner.is_swapped(),
        }
    }

    /// Whether to guard the data as references (`PyDataType_REFCHK`).
    /// A fieldless void with object flags has no actual pointers to visit.
    #[inline]
    pub fn has_refs(&self) -> bool {
        self.0.flags.contains(ItemFlags::REFCOUNT)
    }

    /// Whether elements may only be used while holding the host's interpreter lock.
    ///
    /// True for objects, and for `StringDType`: its elements own memory that another
    /// thread could free in the meantime. (NumPy has locks of its own for these, and
    /// hence no `NEEDS_PYAPI` in `dtype.flags`.)
    #[inline]
    pub fn needs_api(&self) -> bool {
        self.has_refs() || self.num().is_user() && self.flags().contains(ItemFlags::NEEDS_PYAPI)
    }

    /// Whether fresh memory must be zeroed before use.
    #[inline]
    pub fn needs_init(&self) -> bool {
        self.0.flags.contains(ItemFlags::NEEDS_INIT)
    }

    /// Whether this is text or raw bytes, whose elements can have any size.
    fn has_any_size(&self) -> bool {
        self.num().is_flexible() && matches!(self.0.detail, Detail::Plain)
    }

    /// What the size of an element must be a multiple of: the size of a character.
    fn unit(&self) -> usize {
        if self.num() == TypeNum::Unicode { 4 } else { 1 }
    }

    /// `S0`, `U0` or `V0`: a request to find the size from the data. False if there is a list of
    /// fields, even an empty one.
    pub fn is_unsized(&self) -> bool {
        self.itemsize() == 0 && self.has_any_size() && self.any_fields().is_none()
    }

    /// `PyDataType_ISUNSIZED` includes zero-byte subarrays without fields.
    pub fn looks_unsized(&self) -> bool {
        self.itemsize() == 0
            && self.any_fields().is_none()
            && (self.has_any_size() || self.has_subarray())
    }

    /// The fields if this is a structured dtype (even with zero fields).
    #[inline]
    pub fn fields(&self) -> Option<&[Field]> {
        match &self.0.detail {
            Detail::Struct { fields } => Some(fields),
            _ => None,
        }
    }

    #[inline]
    pub fn has_fields(&self) -> bool {
        matches!(self.0.detail, Detail::Struct { .. })
    }

    /// `dtype.fields`: those of a structured dtype, or of another type that gives access
    /// to parts of its elements by name; see [`with_fields_of`](Self::with_fields_of).
    pub fn any_fields(&self) -> Option<&[Field]> {
        self.fields().or(self.0.union_fields.as_deref())
    }

    /// Finds a field by its name or its title.
    pub fn field(&self, name: &str) -> Option<&Field> {
        find_field(self.fields()?, name)
    }

    /// `(base, shape)` if this is a sub-array dtype.
    #[inline]
    pub fn subarray_info(&self) -> Option<(&DType, &Dims)> {
        match &self.0.detail {
            Detail::Subarray { base, shape } => Some((base, shape)),
            _ => None,
        }
    }

    /// Innermost element of a sequence of contiguous blocks.
    pub(crate) fn block_element(&self) -> &DType {
        let mut inner = self;
        while let Some((base, _)) = inner.subarray_info() {
            inner = base;
        }
        inner
    }

    /// What distinguishes this instance of a user-defined class from others.
    #[inline]
    pub fn user_params(&self) -> Option<&user::Params> {
        match &self.0.detail {
            Detail::User(params) => Some(params),
            _ => None,
        }
    }

    #[inline]
    pub fn has_subarray(&self) -> bool {
        matches!(self.0.detail, Detail::Subarray { .. })
    }

    /// The unit of a datetime or timedelta dtype.
    #[inline]
    pub fn datetime_meta(&self) -> Option<DatetimeMeta> {
        match self.0.detail {
            Detail::Datetime(meta) => Some(meta),
            _ => None,
        }
    }

    #[inline]
    pub fn vstring_info(&self) -> Option<&VStringInfo> {
        match &self.0.detail {
            Detail::VString(info) => Some(info),
            _ => None,
        }
    }

    /// Same instance, not merely an equivalent one.
    #[inline]
    pub fn ptr_eq(&self, other: &DType) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    /// Whether elements can be copied between the two dtypes byte for byte
    /// (`PyArray_EquivTypes`). This is what `==` uses. As in NumPy it depends on
    /// the order for datetimes: `M8[1000ms]` is equivalent to `M8[s]`, but not the
    /// other way round.
    pub fn equiv(&self, other: &DType) -> bool {
        self.ptr_eq(other)
            || self.num().kind() == other.num().kind()
                && self.itemsize() == other.itemsize()
                && cast_info(self, other).is_some_and(|info| info.safety == Casting::No)
    }
}

impl PartialEq for DType {
    fn eq(&self, other: &DType) -> bool {
        match (self.vstring_info(), other.vstring_info()) {
            (Some(a), Some(b)) => a.same_parameters(b),
            _ => self.equiv(other),
        }
    }
}

impl Eq for DType {}

impl Hash for DType {
    /// Consistent with `==`: built from the kind, order and size rather than
    /// the type number, and without the unit of datetimes (`_array_descr_walk`).
    fn hash<H: Hasher>(&self, state: &mut H) {
        let mut dtype = self;
        loop {
            dtype.kind().hash(state);
            dtype.is_swapped().hash(state);
            dtype.itemsize().hash(state);
            if dtype.num().is_user() {
                dtype.num().hash(state);
            } else if dtype.num() == TypeNum::Void {
                if let Some(fields) = dtype.any_fields() {
                    for field in fields.iter() {
                        field.name.hash(state);
                        field.offset.hash(state);
                        if let Some(Title::Str(title)) = &field.title {
                            title.hash(state);
                        }
                        field.dtype.hash(state);
                    }
                } else if let Some((base, shape)) = dtype.subarray_info() {
                    shape.hash(state);
                    dtype = base;
                    continue;
                }
            } else if let Some(info) = dtype.vstring_info() {
                info.coerce().hash(state);
            }
            break;
        }
    }
}

impl From<TypeNum> for DType {
    fn from(num: TypeNum) -> DType {
        DType::builtin(num)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    #[test]
    fn strings_without_a_size() {
        let dt = |text: &str| text.parse::<DType>().unwrap();
        for (text, itemsize) in [("S", 1), ("U", 4), ("V", 0), ("S3", 3), ("f8", 8)] {
            assert_eq!(dt(text).of_new_array().itemsize(), itemsize);
        }
        assert!(dt("S").is_unsized() && dt("V").is_unsized() && !dt("S3").is_unsized());
        let no_fields = DType::structured([] as [(&str, DType); 0], false).unwrap();
        let text = dt("S").with_fields_of(&no_fields).unwrap();
        assert!(!text.is_unsized() && text.of_new_array().itemsize() == 0);
    }

    /// Safe code cannot make a dtype whose elements do not have what its type needs.
    #[test]
    fn properties_that_cannot_change() {
        let dt = |text: &str| text.parse::<DType>().unwrap();
        assert_eq!(dt("S3").with_itemsize(5), dt("S5"));
        assert_eq!(dt("f8").with_itemsize(8), dt("f8"));
        let structured = || DType::structured([("a", dt("i4")), ("b", dt("O"))], false).unwrap();
        let subarray = || DType::subarray(dt("f8"), &[2]).unwrap();
        let empty = || DType::subarray(dt("i4"), &[0]).unwrap();
        let cases: [(&dyn Fn() -> DType, usize); 6] = [
            (&|| dt("f8"), 1),
            (&|| dt("T"), 32),
            (&|| dt("U"), 6),
            (&empty, 64),
            (&structured, 4),
            (&subarray, 8),
        ];
        for (dtype, itemsize) in cases {
            let change = AssertUnwindSafe(|| dtype().with_itemsize(itemsize));
            assert!(catch_unwind(change).is_err(), "{:?}", dtype());
        }

        assert_eq!(dt("f8").with_alignment(1).alignment(), align_of::<f64>());
        assert_eq!(dt("f8").with_alignment(32).alignment(), 32);
        assert_eq!(subarray().with_alignment(1).alignment(), 1);

        let needed = ItemFlags::REFCOUNT | ItemFlags::NEEDS_INIT | ItemFlags::LIST_PICKLE;
        for dtype in [dt("T"), dt("O"), structured()] {
            let dtype = dtype.with_flags(ItemFlags::NONE);
            assert!(dtype.flags().contains(needed) && dtype.has_refs());
        }
        let number = dt("i8").with_flags(ItemFlags::OBJECT);
        assert!(!number.has_refs() && !number.flags().contains(ItemFlags::IS_POINTER));
        let padded = DType::from_layout(vec![], 8, 1, ItemFlags::NONE).unwrap();
        let own = padded.flags() & ItemFlags::NOT_TRIVIALLY_COPYABLE;
        assert!(padded.with_flags(ItemFlags::NONE).flags().contains(own));
    }

    #[test]
    fn opaque_records_protect_bytes_without_owning_references() {
        let dtype = DType::void(8).with_flags(ItemFlags::OBJECT);
        assert!(dtype.has_refs() && dtype.needs_init());
        assert_eq!(dtype.flags(), ItemFlags::OBJECT);
        assert!(crate::refs::owners(&dtype).is_empty());
        let record =
            DType::structured([("prefix", dtype), ("obj", DType::object())], false).unwrap();
        assert_eq!(crate::refs::owners(&record), [(8, TypeNum::Object)]);
    }

    #[test]
    fn empty_block_padding_is_not_array_storage() {
        let i = DType::builtin(TypeNum::Int);
        let block = DType::subarray(i, &[0]).unwrap();
        let padded = block.sized_from_tuple(64).unwrap();
        assert_eq!(padded.itemsize(), 64);
        assert!(block.check_storage().is_ok());
        assert!(padded.check_storage().is_err());
        assert!(DType::subarray(padded.clone(), &[3]).is_err());
        assert!(DType::structured([("x", padded.clone())], false).is_err());
        assert!(crate::creation::Growing::new(&padded, 2).is_err());
        assert!(crate::alloc::Allocated::uninit(&[3], padded, crate::Order::C).is_err());
    }

    #[test]
    fn flags_and_alignment() {
        // {t: (np.dtype(t).flags, np.dtype(t).alignment)}
        for (text, flags, alignment) in [
            ("?", 0, 1),
            ("i2", 0, 2),
            (">f8", 0, 8),
            ("c8", 0, 4),
            ("c16", 0, 8),
            ("M8[s]", 0, 8),
            ("S3", 0, 1),
            ("V3", 0, 1),
            ("U", 8, 4),
            (">U3", 8, 4),
            ("O", 63, 8),
            ("T", 107, 8),
        ] {
            let dtype = DType::parse(text).unwrap();
            assert_eq!(
                (dtype.flags().0, dtype.alignment()),
                (flags, alignment),
                "{text}"
            );
        }
        let block = DType::subarray(DType::unicode(3), &[2]).unwrap();
        assert_eq!((block.flags().0, block.alignment()), (8, 4));
        let packed = DType::structured([("a", DType::unicode(3))], false).unwrap();
        assert_eq!((packed.flags().0, packed.alignment()), (0x18, 1));
        let aligned = DType::structured([("a", DType::unicode(3))], true).unwrap();
        assert_eq!((aligned.flags().0, aligned.alignment()), (0x98, 4));
    }

    #[test]
    fn equivalence_ignores_type_number() {
        let [long, other] = typenum::TWINS.map(DType::builtin);
        assert_eq!(long, other);
        assert_ne!(
            DType::builtin(TypeNum::Long),
            DType::builtin(TypeNum::ULong)
        );
        assert_ne!(DType::bytes(3), DType::bytes(4));
        assert_ne!(DType::bytes(4), DType::unicode(1));
    }

    #[test]
    fn references_to_builtins_are_not_counted() {
        let count = |dtype: &DType| Arc::strong_count(&dtype.0);
        let builtin = DType::of::<f64>();
        let before = count(&builtin);
        drop(vec![builtin.clone(); 3]);
        assert_eq!(count(&builtin), before);

        let swapped = builtin.new_byteorder(ByteOrderChange::Swap);
        let copy = swapped.clone();
        assert_eq!(count(&swapped), 2);
        drop(copy);
        assert_eq!(count(&swapped), 1);
    }

    #[test]
    fn byteorder_changes() {
        let d = DType::of::<f64>();
        let s = d.new_byteorder(ByteOrderChange::Swap);
        assert!(s.is_swapped() && !s.is_native());
        assert_ne!(d, s);
        let back = s.new_byteorder(ByteOrderChange::Swap);
        assert_eq!(back, d);
        assert!(back.new_byteorder(ByteOrderChange::Native).ptr_eq(&d));
        let b = DType::of::<i8>();
        assert!(b.new_byteorder(ByteOrderChange::Swap).ptr_eq(&b));
    }

    #[test]
    fn deep_dtypes_need_little_stack_when_dropped() {
        fn build_and_drop(nest: fn(DType) -> DType) {
            let mut dtype = DType::of::<i32>();
            let mut kept = None;
            for level in 1..MAX_LEVELS {
                dtype = nest(dtype);
                // A second owner in the middle: dropping has to stop and to go on later.
                if level == MAX_LEVELS / 2 {
                    kept = Some(dtype.clone());
                }
            }
            drop(dtype);
            assert!(kept.is_some());
        }
        std::thread::Builder::new()
            .stack_size(32 * 1024)
            .spawn(|| {
                build_and_drop(|dtype| DType::subarray(dtype, &[1]).unwrap());
                build_and_drop(|dtype| DType::structured([("a", dtype)], false).unwrap());
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn standalone_descriptors_do_not_need_recursive_walks() {
        std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let mut dtype = DType::of::<i32>();
                for _ in 0..4096 {
                    dtype = DType::block_descriptor(dtype, &[1]).unwrap();
                }
                assert!(dtype.check_storage().is_err());
                assert!(dtype.is_native());
                let swapped = dtype.new_byteorder(ByteOrderChange::Swap);
                assert!(!swapped.is_native());
                assert_ne!(swapped, dtype);
                assert_eq!(swapped.to_native(), dtype);
                let mut hash = std::hash::DefaultHasher::new();
                dtype.hash(&mut hash);
                assert!(dtype.to_string().starts_with("((("));
                let held = dtype.subarray_info().unwrap().0.clone();
                drop(dtype);
                assert_eq!(held.itemsize(), 4);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn subarrays_nest() {
        let inner = DType::subarray(DType::of::<f32>(), &[3]).unwrap();
        let outer = DType::subarray(inner.clone(), &[2]).unwrap();
        let (base, shape) = outer.subarray_info().unwrap();
        assert_eq!((base, shape.as_slice()), (&inner, &[2isize][..]));
        assert_eq!((outer.itemsize(), outer.alignment()), (24, 4));
        assert_ne!(outer, DType::subarray(DType::of::<f32>(), &[2, 3]).unwrap());
        assert_ne!(
            DType::subarray(DType::of::<f32>(), &[1]).unwrap(),
            DType::of::<f32>()
        );
        // An empty shape gives the elements themselves, or a block of one of them.
        let float = DType::of::<f32>();
        assert_eq!(DType::subarray(float.clone(), &[]).unwrap(), float);
        let single = DType::block(float.clone(), &[]).unwrap();
        let (base, shape) = single.subarray_info().unwrap();
        assert_eq!((base, shape.len(), single.itemsize()), (&float, 0, 4));
        let empty = DType::block(DType::parse(">f4").unwrap(), &[0]).unwrap();
        assert_eq!((empty.itemsize(), empty.to_native().itemsize()), (0, 0));
        assert!(empty.looks_unsized() && !empty.is_unsized());

        let message = |shape: &[isize]| {
            DType::subarray(DType::of::<f32>(), shape)
                .unwrap_err()
                .message()
                .to_string()
        };
        assert_eq!(message(&[1; 65]), "invalid shape in fixed-type tuple.");
        assert_eq!(
            message(&[2, -1]),
            "invalid shape in fixed-type tuple: dimension smaller then zero."
        );
        assert_eq!(
            message(&[1 << 31]),
            "invalid shape in fixed-type tuple: dimension does not fit into a C int."
        );
        for shape in [&[1 << 29][..], &[1 << 30, 1 << 30], &[1 << 30; 10]] {
            assert_eq!(
                message(shape),
                "invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int."
            );
        }
        assert_eq!(
            DType::subarray(DType::of::<f32>(), &[1 << 30, 0])
                .unwrap()
                .itemsize(),
            0
        );
    }

    #[test]
    fn equality() {
        use DatetimeUnit::*;
        let time = |unit, num| DType::datetime64(DatetimeMeta::new(unit, num));
        assert_eq!(time(Millisecond, 1000), time(Second, 1));
        assert_ne!(time(Second, 1), time(Millisecond, 1000));
        assert_ne!(time(Generic, 1), time(Second, 1));
        assert_ne!(time(Generic, 1), time(Generic, 5));

        let fields = |names: [&'static str; 2]| names.map(|name| (name, DType::of::<i32>()));
        let packed = DType::structured(fields(["a", "b"]), false).unwrap();
        assert_eq!(packed, DType::structured(fields(["a", "b"]), true).unwrap());
        assert_ne!(
            packed,
            DType::structured(fields(["a", "c"]), false).unwrap()
        );
        assert_ne!(packed, DType::void(8));
        assert_ne!(
            DType::structured(Vec::<(&str, DType)>::new(), false).unwrap(),
            DType::void(0)
        );
    }

    #[test]
    fn equal_dtypes_have_equal_hashes() {
        use std::hash::{BuildHasher, RandomState};
        let state = RandomState::new();
        let title = |t: &str| Some(Title::Str(t.into()));
        let mut builder = StructBuilder::new(true);
        builder
            .push("a".into(), title("t"), DType::of::<i32>())
            .unwrap();
        let aligned = builder.finish().unwrap();
        let mut builder = StructBuilder::new(false);
        builder
            .push("a".into(), title("t"), DType::builtin(TypeNum::Int))
            .unwrap();
        let packed = builder.finish().unwrap();
        let time = |unit, num| DType::datetime64(DatetimeMeta::new(unit, num));
        let [long, other] = typenum::TWINS.map(DType::builtin);
        for (a, b) in [
            (aligned, packed),
            (long, other),
            (
                time(DatetimeUnit::Millisecond, 1000),
                time(DatetimeUnit::Second, 1),
            ),
        ] {
            assert_eq!(a, b);
            assert_eq!(state.hash_one(&a), state.hash_one(&b));
        }
    }

    #[test]
    fn host_is_needed_for_elements_with_references() {
        let structure = |dtype: DType| DType::structured([("a", dtype)], false).unwrap();
        assert!(DType::object().needs_api());
        assert!(
            DType::subarray(structure(DType::object()), &[2])
                .unwrap()
                .needs_api()
        );
        assert!(!structure(DType::of::<f64>()).needs_api());
        assert!(DType::builtin(TypeNum::VString).needs_api());
    }
}
