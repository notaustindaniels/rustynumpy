//! Data type descriptors: NumPy's `dtype`.
//!
//! A [`DType`] is an immutable, reference counted description of one array
//! element. Comparing two with `==` follows `np.dtype.__eq__`: equivalent layouts
//! are equal even when the type numbers differ (`long` and `long long`).

mod promote;
mod parse;
mod repr;
mod typenum;

pub use promote::{
    DTypeClass, OpType, can_cast_safely, can_cast_types, cast_safety, common_class, common_typenum,
    numeric_cast_safety, promote_classes, promote_types, result_type,
};
use promote::DTypeClass as DTypeClassName;
pub use typenum::TypeNum;

use crate::dims::{Dims, checked_product};
use crate::error::{Error, Result};
use crate::flags::bit_flags;
use crate::object::HostObject;
use crate::vstring::VStringInfo;
use std::any::Any;
use std::ffi::c_void;
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicPtr, Ordering};
use std::sync::{Arc, LazyLock};

bit_flags! {
    /// Per-dtype flags (`NPY_ITEM_REFCOUNT` and friends, `dtype.flags`).
    ItemFlags: u64 {
        REFCOUNT = 0x01;
        LIST_PICKLE = 0x02;
        IS_POINTER = 0x04;
        NEEDS_INIT = 0x08;
        NEEDS_PYAPI = 0x10;
        USE_GETITEM = 0x20;
        USE_SETITEM = 0x40;
        ALIGNED_STRUCT = 0x80;
        /// The struct has padding or overlapping/reordered fields.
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
            ByteOrder::Swapped => Self::SWAPPED_CHAR,
            ByteOrder::NotApplicable => b'|',
        }
    }

    pub const NATIVE_CHAR: u8 = if cfg!(target_endian = "little") { b'<' } else { b'>' };
    pub const SWAPPED_CHAR: u8 = if cfg!(target_endian = "little") { b'>' } else { b'<' };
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
            Year, Month, Week, Day, Hour, Minute, Second, Millisecond, Microsecond, Nanosecond,
            Picosecond, Femtosecond, Attosecond, Generic,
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
    pub const GENERIC: DatetimeMeta = DatetimeMeta { unit: DatetimeUnit::Generic, num: 1 };

    pub const fn new(unit: DatetimeUnit, num: i32) -> DatetimeMeta {
        DatetimeMeta { unit, num }
    }
}

/// Opaque data the host language attaches to a dtype. The Python extension
/// keeps the scalar type override and the metadata dict here, so that both
/// survive a trip through the engine.
pub type Ext = Arc<dyn Any + Send + Sync>;

/// A field title. NumPy allows any object; only strings mean something here.
#[derive(Clone)]
pub enum Title {
    Str(Arc<str>),
    Foreign(HostObject),
}

/// One field of a structured dtype.
#[derive(Clone)]
pub struct Field {
    pub name: Arc<str>,
    pub dtype: DType,
    pub offset: usize,
    pub title: Option<Title>,
}

/// What distinguishes instances that share a type number.
#[derive(Clone)]
pub enum Detail {
    Plain,
    Datetime(DatetimeMeta),
    /// A `void` that is really a fixed-shape block of another dtype.
    Subarray { base: DType, shape: Dims },
    /// A `void` with named fields, possibly zero of them.
    Struct { fields: Box<[Field]> },
    VString(VStringInfo),
}

/// The contents of a [`DType`].
pub struct Descr {
    num: TypeNum,
    byteorder: ByteOrder,
    flags: ItemFlags,
    itemsize: usize,
    alignment: usize,
    detail: Detail,
    ext: Option<Ext>,
    host: HostSlot,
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

    #[inline]
    pub fn set(&self, object: *mut c_void) {
        self.0.store(object, Ordering::Release);
    }
}

/// NumPy's `dtype`: cheap to clone, compared by equivalence.
#[derive(Clone)]
pub struct DType(Arc<Descr>);

static BUILTINS: LazyLock<Vec<DType>> = LazyLock::new(|| {
    TypeNum::ALL[..TypeNum::NTYPES_LEGACY].iter().map(|&num| DType::new_builtin(num)).collect()
});

impl DType {
    fn from_descr(descr: Descr) -> DType {
        DType(Arc::new(descr))
    }

    fn new_builtin(num: TypeNum) -> DType {
        DType::from_descr(Descr {
            num,
            byteorder: if num.has_byteorder() { ByteOrder::Native } else { ByteOrder::NotApplicable },
            flags: match num {
                TypeNum::Object => ItemFlags::OBJECT,
                TypeNum::VString => {
                    ItemFlags::NEEDS_INIT | ItemFlags::LIST_PICKLE | ItemFlags::REFCOUNT
                        | ItemFlags::NEEDS_PYAPI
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
            ext: None,
            host: HostSlot::default(),
        })
    }

    /// See [`HostSlot`].
    #[inline]
    pub fn host_slot(&self) -> &HostSlot {
        &self.0.host
    }

    /// The singleton for a type number in native byte order
    /// (`PyArray_DescrFromType`). Flexible types have item size 0 and
    /// datetimes the generic unit.
    ///
    /// # Panics
    /// For `VString`, which has no singleton; use [`DType::vstring`].
    pub fn builtin(num: TypeNum) -> DType {
        BUILTINS[num as usize].clone()
    }

    /// Borrows the singleton for a type number. See [`DType::builtin`].
    pub fn builtin_ref(num: TypeNum) -> &'static DType {
        &BUILTINS[num as usize]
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
        DType::builtin(TypeNum::Unicode).with_itemsize(nchars * 4)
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

    /// A fixed-shape block of `base`, flattening nested blocks like NumPy does.
    /// An empty shape gives `base` itself.
    pub fn subarray(base: DType, shape: &[isize]) -> Result<DType> {
        if shape.is_empty() {
            return Ok(base);
        }
        let mut full: Dims = shape.iter().copied().collect();
        let base = match base.subarray_info() {
            Some((inner, inner_shape)) => {
                full.extend_from_slice(inner_shape);
                inner.clone()
            }
            None => base,
        };
        let too_large = || Error::value("invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.");
        let nitems = checked_product(&full).ok_or_else(too_large)?;
        let itemsize = usize::try_from(nitems)
            .ok()
            .and_then(|n| n.checked_mul(base.itemsize()))
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or_else(too_large)?;
        Ok(DType::from_descr(Descr {
            num: TypeNum::Void,
            byteorder: ByteOrder::NotApplicable,
            flags: base.flags(),
            itemsize,
            alignment: base.alignment(),
            detail: Detail::Subarray { base, shape: full },
            ext: None,
            host: HostSlot::default(),
        }))
    }

    /// A structured dtype with explicit layout. The caller guarantees that
    /// names are unique and that every field lies within `itemsize`.
    pub fn structured_unchecked(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> DType {
        let mut flags = ItemFlags::NONE;
        let mut end = 0;
        let mut contiguous = true;
        for field in &fields {
            flags |= field.dtype.flags() & ItemFlags::FROM_FIELDS;
            contiguous &= field.offset == end;
            end = field.offset + field.dtype.itemsize();
        }
        if !contiguous || end != itemsize {
            flags |= ItemFlags::NOT_TRIVIALLY_COPYABLE;
        }
        flags.set(ItemFlags::ALIGNED_STRUCT, aligned);
        DType::from_descr(Descr {
            num: TypeNum::Void,
            byteorder: ByteOrder::NotApplicable,
            flags,
            itemsize,
            alignment,
            detail: Detail::Struct { fields: fields.into_boxed_slice() },
            ext: None,
            host: HostSlot::default(),
        })
    }

    /// Lays fields out one after another, optionally with C struct padding.
    pub fn structured<N: Into<Arc<str>>>(
        fields: impl IntoIterator<Item = (N, DType)>,
        align: bool,
    ) -> Result<DType> {
        let mut out: Vec<Field> = Vec::new();
        let mut offset = 0usize;
        let mut max_align = 1usize;
        for (name, dtype) in fields {
            let name = name.into();
            if out.iter().any(|f| f.name == name) {
                return Err(Error::value(format!("field '{name}' occurs more than once")));
            }
            if align {
                offset = offset.next_multiple_of(dtype.alignment().max(1));
                max_align = max_align.max(dtype.alignment());
            }
            let size = dtype.itemsize();
            out.push(Field { name, dtype, offset, title: None });
            offset += size;
        }
        if align {
            offset = offset.next_multiple_of(max_align);
        }
        Ok(DType::structured_unchecked(out, offset, max_align, align))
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
            ext: d.ext.clone(),
            host: HostSlot::default(),
        }
    }

    /// Same dtype with another element size, for the flexible types.
    pub fn with_itemsize(&self, itemsize: usize) -> DType {
        if self.itemsize() == itemsize {
            return self.clone();
        }
        let mut descr = self.to_descr();
        descr.itemsize = itemsize;
        DType::from_descr(descr)
    }

    pub fn with_datetime_meta(&self, meta: DatetimeMeta) -> DType {
        if self.datetime_meta() == Some(meta) {
            return self.clone();
        }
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

    /// Same dtype with extra item flags (used for `align=True` on plain types
    /// and when unpickling).
    pub fn with_flags(&self, flags: ItemFlags) -> DType {
        let mut descr = self.to_descr();
        descr.flags = flags;
        DType::from_descr(descr)
    }

    pub fn with_alignment(&self, alignment: usize) -> DType {
        let mut descr = self.to_descr();
        descr.alignment = alignment;
        DType::from_descr(descr)
    }

    fn with_byteorder(&self, byteorder: ByteOrder) -> DType {
        if self.0.byteorder == byteorder {
            return self.clone();
        }
        if byteorder == ByteOrder::Native
            && self.0.ext.is_none()
            && self.0.num.is_numeric()
        {
            return DType::builtin(self.0.num);
        }
        let mut descr = self.to_descr();
        descr.byteorder = byteorder;
        DType::from_descr(descr)
    }

    /// `dtype.newbyteorder`, applied recursively to fields and sub-arrays
    /// (`PyArray_DescrNewByteorder`).
    pub fn new_byteorder(&self, change: ByteOrderChange) -> DType {
        let little = cfg!(target_endian = "little");
        let order = match (self.0.byteorder, change) {
            (ByteOrder::NotApplicable, _) => ByteOrder::NotApplicable,
            (order, ByteOrderChange::Ignore) => order,
            (ByteOrder::Native, ByteOrderChange::Swap) => ByteOrder::Swapped,
            (ByteOrder::Swapped, ByteOrderChange::Swap) => ByteOrder::Native,
            (_, ByteOrderChange::Native) => ByteOrder::Native,
            (_, ByteOrderChange::Little) if little => ByteOrder::Native,
            (_, ByteOrderChange::Big) if !little => ByteOrder::Native,
            (_, ByteOrderChange::Little | ByteOrderChange::Big) => ByteOrder::Swapped,
        };
        let detail = match &self.0.detail {
            Detail::Struct { fields } => Detail::Struct {
                fields: fields
                    .iter()
                    .map(|f| Field { dtype: f.dtype.new_byteorder(change), ..f.clone() })
                    .collect(),
            },
            Detail::Subarray { base, shape } => {
                Detail::Subarray { base: base.new_byteorder(change), shape: shape.clone() }
            }
            _ => return self.with_byteorder(order),
        };
        let mut descr = self.to_descr();
        descr.byteorder = order;
        descr.detail = detail;
        DType::from_descr(descr)
    }

    /// The native byte order version (`NPY_DT_CALL_ensure_canonical` for
    /// everything but structs).
    pub fn to_native(&self) -> DType {
        if self.is_native() { self.clone() } else { self.new_byteorder(ByteOrderChange::Native) }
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

    #[inline]
    pub fn kind(&self) -> u8 {
        self.0.num.kind()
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
        match &self.0.detail {
            Detail::Struct { fields } => fields.iter().all(|f| f.dtype.is_native()),
            Detail::Subarray { base, .. } => base.is_native(),
            _ => !self.is_swapped(),
        }
    }

    /// Elements hold references that must be counted (`PyDataType_REFCHK`).
    /// True for `object` and `StringDType`, and structs containing them.
    #[inline]
    pub fn has_refs(&self) -> bool {
        self.0.flags.contains(ItemFlags::REFCOUNT)
    }

    /// Whether working with elements needs the host interpreter.
    #[inline]
    pub fn needs_api(&self) -> bool {
        self.0.flags.contains(ItemFlags::NEEDS_PYAPI)
    }

    /// Whether fresh memory must be zeroed before use.
    #[inline]
    pub fn needs_init(&self) -> bool {
        self.0.flags.contains(ItemFlags::NEEDS_INIT)
    }

    /// `S0`, `U0` or `V0`: a request to find the size from the data
    /// (`PyDataType_ISUNSIZED`).
    pub fn is_unsized(&self) -> bool {
        self.itemsize() == 0 && self.num().is_flexible() && !self.has_fields()
    }

    /// The fields if this is a structured dtype (even with zero fields).
    #[inline]
    pub fn fields(&self) -> Option<&[Field]> {
        match &self.0.detail {
            Detail::Struct { fields } => Some(fields),
            _ => None,
        }
    }

    /// `PyDataType_HASFIELDS`
    #[inline]
    pub fn has_fields(&self) -> bool {
        matches!(self.0.detail, Detail::Struct { .. })
    }

    /// Finds a field by name, or by title if that is a string.
    pub fn field(&self, name: &str) -> Option<&Field> {
        let fields = self.fields()?;
        fields.iter().find(|f| &*f.name == name).or_else(|| {
            fields.iter().find(|f| matches!(&f.title, Some(Title::Str(t)) if &**t == name))
        })
    }

    /// `(base, shape)` if this is a sub-array dtype.
    #[inline]
    pub fn subarray_info(&self) -> Option<(&DType, &Dims)> {
        match &self.0.detail {
            Detail::Subarray { base, shape } => Some((base, shape)),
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
    /// (`PyArray_EquivTypes`). This is what `==` uses.
    pub fn equiv(&self, other: &DType) -> bool {
        if self.ptr_eq(other) {
            return true;
        }
        if self.kind() != other.kind()
            || self.itemsize() != other.itemsize()
            || self.is_swapped() != other.is_swapped()
        {
            return false;
        }
        match (&self.0.detail, &other.0.detail) {
            (Detail::Plain, Detail::Plain) => true,
            // Generic units differ from every other unit here, though casting
            // from generic is always allowed.
            (Detail::Datetime(a), Detail::Datetime(b)) => a == b,
            (
                Detail::Subarray { base: a, shape: sa },
                Detail::Subarray { base: b, shape: sb },
            ) => sa == sb && a.equiv(b),
            (Detail::Struct { fields: a }, Detail::Struct { fields: b }) => {
                self.flags().contains(ItemFlags::ALIGNED_STRUCT)
                    == other.flags().contains(ItemFlags::ALIGNED_STRUCT)
                    && a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(x, y)| {
                        x.name == y.name
                            && x.offset == y.offset
                            && titles_equal(&x.title, &y.title)
                            && x.dtype.equiv(&y.dtype)
                    })
            }
            (Detail::VString(a), Detail::VString(b)) => a.same_parameters(b),
            _ => false,
        }
    }
}

fn titles_equal(a: &Option<Title>, b: &Option<Title>) -> bool {
    match (a, b) {
        (None, None) => true,
        (Some(Title::Str(a)), Some(Title::Str(b))) => a == b,
        (Some(Title::Foreign(a)), Some(Title::Foreign(b))) => a == b,
        _ => false,
    }
}

impl PartialEq for DType {
    fn eq(&self, other: &DType) -> bool {
        self.equiv(other)
    }
}

impl Eq for DType {}

impl Hash for DType {
    /// Consistent with `==`: built from the kind, order and size rather than
    /// the type number (`_array_descr_walk`).
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.kind().hash(state);
        self.is_swapped().hash(state);
        self.itemsize().hash(state);
        match &self.0.detail {
            Detail::Plain => {}
            Detail::Datetime(meta) => meta.hash(state),
            Detail::Subarray { base, shape } => {
                shape.hash(state);
                base.hash(state);
            }
            Detail::Struct { fields } => {
                for f in fields.iter() {
                    f.name.hash(state);
                    f.offset.hash(state);
                    f.dtype.hash(state);
                }
            }
            Detail::VString(info) => info.coerce().hash(state),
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

    #[test]
    fn equivalence_ignores_type_number() {
        assert_eq!(DType::builtin(TypeNum::Long), DType::builtin(TypeNum::LongLong));
        assert_ne!(DType::builtin(TypeNum::Long), DType::builtin(TypeNum::ULong));
        assert_ne!(DType::bytes(3), DType::bytes(4));
        assert_ne!(DType::bytes(4), DType::unicode(1));
    }

    #[test]
    fn byteorder_changes() {
        let d = DType::of::<f64>();
        let s = d.new_byteorder(ByteOrderChange::Swap);
        assert!(s.is_swapped() && !s.is_native());
        assert_ne!(d, s);
        assert!(s.new_byteorder(ByteOrderChange::Swap).ptr_eq(&d));
        let b = DType::of::<i8>();
        assert!(b.new_byteorder(ByteOrderChange::Swap).ptr_eq(&b));
    }

    #[test]
    fn struct_layout() {
        let f = || [("a", DType::of::<i8>()), ("b", DType::of::<f64>()), ("c", DType::of::<i16>())];
        let packed = DType::structured(f(), false).unwrap();
        assert_eq!(packed.itemsize(), 11);
        assert_eq!(packed.field("c").unwrap().offset, 9);
        let aligned = DType::structured(f(), true).unwrap();
        assert_eq!((aligned.itemsize(), aligned.alignment()), (24, 8));
        assert!(aligned.flags().contains(ItemFlags::NOT_TRIVIALLY_COPYABLE));
        assert!(!packed.flags().contains(ItemFlags::NOT_TRIVIALLY_COPYABLE));
        assert_ne!(packed, aligned);
    }

    #[test]
    fn nested_subarrays_flatten() {
        let inner = DType::subarray(DType::of::<f32>(), &[3]).unwrap();
        let outer = DType::subarray(inner, &[2]).unwrap();
        let (base, shape) = outer.subarray_info().unwrap();
        assert_eq!((base, shape.as_slice()), (&DType::of::<f32>(), &[2isize, 3][..]));
        assert_eq!(outer.itemsize(), 24);
    }
}
