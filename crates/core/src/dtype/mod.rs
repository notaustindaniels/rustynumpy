//! Data type descriptors.
//!
//! [`DType`] describes how the bytes of one array element are interpreted. The
//! builtin numeric dtypes are `const`s ([`DType::F64`], [`DType::I32`], ...);
//! parametric ones (strings, datetimes, structured types) are built with
//! constructors or parsed from NumPy type strings.

mod class;
pub mod info;
mod names;
mod parse;
mod promote;
mod structured;
mod typenum;
mod user;

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub use class::{ClassPattern, DTypeClass, TypeArg};
pub use parse::IntoDType;
pub use promote::{
    ResultArg, can_cast, can_cast_dtypes, can_cast_to_class, can_cast_types, can_cast_weak,
    cast_dtype_to_class, common_class, common_instance, concatenation_dtype, min_scalar_type,
    promote_classes, promote_legacy_user, promote_to_class, promote_type_nums, promote_types,
    result_type, weak_cast_error, weak_dtype_for,
};
pub use typenum::{LEGACY_TYPES, TypeNum};
pub use user::{UserClass, UserDType, UserParams};

use crate::args::Dims;
use crate::error::{Error, Result};
use crate::object;

/// Byte order of a dtype.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum ByteOrder {
    /// The machine's own order (`=`).
    Native,
    /// Opposite of the machine's order.
    Swapped,
    /// Byte order has no meaning for this type (`|`).
    NotApplicable,
}

impl ByteOrder {
    /// `dtype.byteorder`: `=`, `|`, or `<`/`>` for swapped types.
    pub const fn char(self) -> char {
        match self {
            ByteOrder::Native => '=',
            ByteOrder::NotApplicable => '|',
            ByteOrder::Swapped => {
                if cfg!(target_endian = "little") {
                    '>'
                } else {
                    '<'
                }
            }
        }
    }
}

/// `<` or `>`: the native byte order character.
pub const NATIVE_ORDER_CHAR: char = if cfg!(target_endian = "little") { '<' } else { '>' };

/// Units of `datetime64`/`timedelta64`, numbered like `NPY_DATETIMEUNIT`.
#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub enum DateTimeUnit {
    Y = 0,
    M = 1,
    W = 2,
    D = 4,
    H = 5,
    Min = 6,
    S = 7,
    Ms = 8,
    Us = 9,
    Ns = 10,
    Ps = 11,
    Fs = 12,
    As = 13,
    Generic = 14,
}

/// Unit plus multiplier of a datetime dtype, e.g. `[25s]`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct DateTimeMeta {
    pub base: DateTimeUnit,
    pub num: i32,
}

impl DateTimeMeta {
    pub const GENERIC: DateTimeMeta = DateTimeMeta { base: DateTimeUnit::Generic, num: 1 };
    pub const fn new(base: DateTimeUnit, num: i32) -> Self {
        DateTimeMeta { base, num }
    }
}

/// Arbitrary object attached to a dtype. Opaque here; the Python extension
/// stores Python objects.
pub type Metadata = Arc<dyn Any + Send + Sync>;

/// One field of a structured dtype.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub title: Option<Title>,
    pub dtype: DType,
    pub offset: usize,
}

/// Title of a field. Only string titles can be used to look the field up.
#[derive(Clone)]
pub enum Title {
    Str(String),
    Object(Metadata),
}

impl Title {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Title::Str(s) => Some(s),
            Title::Object(_) => None,
        }
    }
}
impl PartialEq for Title {
    fn eq(&self, other: &Title) -> bool {
        match (self, other) {
            (Title::Str(a), Title::Str(b)) => a == b,
            (Title::Object(a), Title::Object(b)) => object::same_metadata(a, b),
            _ => false,
        }
    }
}
impl fmt::Debug for Title {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Title::Str(s) => write!(f, "{s:?}"),
            Title::Object(_) => f.write_str("<object>"),
        }
    }
}

/// Type of the scalars taken from arrays of a dtype (`dtype.type`), if it is
/// not the one that belongs to the type number.
#[derive(Clone)]
pub enum ScalarType {
    /// `numpy.record`: fields are attributes.
    Record,
    /// A Python class.
    Other(Metadata),
}

/// Parameters that do not fit in the fixed part of [`DType`].
#[derive(Clone, Default)]
pub struct DTypeExt {
    pub kind: ExtKind,
    /// `dtype.metadata`
    pub metadata: Option<Metadata>,
    pub scalar_type: Option<ScalarType>,
}

/// Parameters of structured, subarray, `StringDType` and user-defined dtypes.
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum ExtKind {
    /// Nothing but metadata or a scalar type.
    #[default]
    Plain,
    Struct {
        fields: Vec<Field>,
        /// Created with `align=True` (`dtype.isalignedstruct`).
        aligned: bool,
    },
    SubArray {
        base: DType,
        shape: Dims,
    },
    VString(VStringParams),
    User {
        class: UserClass,
        params: Option<UserParams>,
    },
}

/// Parameters of `StringDType(na_object=..., coerce=...)`.
#[derive(Clone, Default)]
pub struct VStringParams {
    /// The missing-value sentinel, if any.
    pub na: Option<Arc<NaObject>>,
    /// `coerce=False` sets this: only strings can be stored.
    pub no_coerce: bool,
}

/// Missing-value sentinel of a `StringDType`.
#[derive(Clone)]
pub struct NaObject {
    /// The object given by the user, returned for missing elements.
    pub object: Metadata,
    pub kind: NaKind,
    /// `str(na_object)`: what missing elements become in a cast to `str`.
    pub name: String,
}

/// How a missing-value sentinel behaves in comparisons and string operations.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum NaKind {
    /// Not equal to itself: missing values propagate.
    Nan,
    /// A string: missing values behave like it.
    Str(String),
    /// Anything else (`None`): most operations fail on missing values.
    Other,
}

impl PartialEq for NaObject {
    fn eq(&self, other: &NaObject) -> bool {
        match (&self.kind, &other.kind) {
            (NaKind::Str(a), NaKind::Str(b)) => a == b,
            _ => object::same_metadata(&self.object, &other.object),
        }
    }
}
impl PartialEq for VStringParams {
    fn eq(&self, other: &VStringParams) -> bool {
        self.no_coerce == other.no_coerce && self.na == other.na
    }
}

/// An array element type.
///
/// Cloning is cheap: simple dtypes are plain data, parametric ones share an
/// `Arc`. `==` is NumPy's dtype equality, i.e. *equivalence*: `longlong` equals
/// `int64`, while `<f8` and `>f8` differ. Use [`DType::num`] to tell apart
/// equivalent types.
///
/// Dtypes are `Send + Sync` and hold no element references, so they can live in
/// statics.
#[derive(Clone)]
pub struct DType {
    num: TypeNum,
    byteorder: ByteOrder,
    dt_meta: DateTimeMeta,
    alignment: u32,
    itemsize: usize,
    ext: Option<Arc<DTypeExt>>,
}

macro_rules! builtin_dtypes {
    ($($(#[$doc:meta])* $name:ident = $num:ident;)*) => {
        impl DType {
            $($(#[$doc])* pub const $name: DType = DType::builtin(TypeNum::$num);)*
        }
    };
}

builtin_dtypes! {
    BOOL = Bool;
    I8 = Byte;
    U8 = UByte;
    I16 = Short;
    U16 = UShort;
    I32 = Int;
    U32 = UInt;
    I64 = Long;
    U64 = ULong;
    /// `longlong`: same representation as [`DType::I64`], distinct type number.
    LONGLONG = LongLong;
    ULONGLONG = ULongLong;
    F16 = Half;
    F32 = Float;
    F64 = Double;
    /// `longdouble`: same representation as [`DType::F64`], distinct type number.
    LONGDOUBLE = LongDouble;
    C64 = CFloat;
    C128 = CDouble;
    CLONGDOUBLE = CLongDouble;
    OBJECT = Object;
    /// Index type (`intp`).
    INTP = Long;
    UINTP = ULong;
    /// `datetime64` without a unit.
    DATETIME = DateTime;
    /// `timedelta64` without a unit.
    TIMEDELTA = TimeDelta;
    /// Zero-size `bytes_` (`S`); see [`DType::bytes`].
    BYTES0 = String;
    /// Zero-size `str_` (`U`); see [`DType::str_`].
    STR0 = Unicode;
    /// Zero-size `void` (`V`); see [`DType::void`].
    VOID0 = Void;
    /// `StringDType()` with default parameters.
    VSTRING = VString;
}

impl DType {
    /// The native-order dtype for a builtin type number.
    pub const fn builtin(num: TypeNum) -> DType {
        let byteorder = match num {
            TypeNum::Bool
            | TypeNum::Byte
            | TypeNum::UByte
            | TypeNum::Object
            | TypeNum::String
            | TypeNum::Void
            | TypeNum::VString => ByteOrder::NotApplicable,
            _ => ByteOrder::Native,
        };
        DType {
            num,
            byteorder,
            dt_meta: DateTimeMeta::GENERIC,
            alignment: num.alignment() as u32,
            itemsize: num.itemsize(),
            ext: None,
        }
    }

    /// `S{n}`: fixed-size byte strings of `n` bytes, padded with NULs.
    pub const fn bytes(n: usize) -> DType {
        let mut d = DType::BYTES0;
        d.itemsize = n;
        d
    }

    /// `U{n}`: fixed-size strings of `n` UCS4 code points, padded with NULs.
    pub const fn str_(n: usize) -> DType {
        let mut d = DType::STR0;
        d.itemsize = n * 4;
        d
    }

    /// `V{n}`: `n` opaque bytes.
    pub const fn void(n: usize) -> DType {
        let mut d = DType::VOID0;
        d.itemsize = n;
        d
    }

    /// `datetime64[<num><unit>]`.
    pub const fn datetime(meta: DateTimeMeta) -> DType {
        let mut d = DType::DATETIME;
        d.dt_meta = meta;
        d
    }

    /// `timedelta64[<num><unit>]`.
    pub const fn timedelta(meta: DateTimeMeta) -> DType {
        let mut d = DType::TIMEDELTA;
        d.dt_meta = meta;
        d
    }

    /// Structured dtype from already laid out fields.
    ///
    /// # Safety
    /// Every field must lie within `itemsize` bytes, and no byte may belong to
    /// two fields if one of them [is refcounted](DType::is_refcounted). The
    /// checked constructor is [`DType::structured`].
    pub unsafe fn struct_unchecked(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> DType {
        debug_assert!(fields.iter().all(|f| f.offset + f.dtype.itemsize <= itemsize));
        let mut d = DType::void(itemsize);
        d.alignment = alignment as u32;
        d.ext = Some(Arc::new(DTypeExt {
            kind: ExtKind::Struct { fields, aligned },
            ..DTypeExt::default()
        }));
        d
    }

    /// Subarray dtype `(base, shape)`. A subarray of subarrays is flattened,
    /// and an empty shape gives `base` itself.
    pub fn subarray(base: DType, shape: &[usize]) -> Result<DType> {
        if shape.is_empty() {
            return Ok(base);
        }
        let fits = |n: &usize| *n <= i32::MAX as usize;
        if !shape.iter().all(fits) {
            return Err(Error::value(
                "invalid shape in fixed-type tuple: dimension does not fit into a C int.",
            ));
        }
        let nbytes = shape
            .iter()
            .try_fold(base.itemsize, |n, &d| n.checked_mul(d))
            .filter(fits)
            .ok_or_else(|| {
                Error::value(
                    "invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.",
                )
            })?;
        let (base, shape) = match base.subarray_parts() {
            Some((b, inner)) => (b.clone(), shape.iter().chain(inner).copied().collect()),
            None => (base, Dims::from_slice(shape)),
        };
        let mut d = DType::void(nbytes);
        d.alignment = base.alignment;
        d.ext = Some(Arc::new(DTypeExt {
            kind: ExtKind::SubArray { base, shape },
            ..DTypeExt::default()
        }));
        Ok(d)
    }

    /// `StringDType` with explicit parameters.
    pub fn vstring(params: VStringParams) -> DType {
        let mut d = DType::VSTRING;
        if params != VStringParams::default() {
            d.ext =
                Some(Arc::new(DTypeExt { kind: ExtKind::VString(params), ..DTypeExt::default() }));
        }
        d
    }

    #[inline]
    pub const fn num(&self) -> TypeNum {
        self.num
    }
    /// `type(dtype)`
    #[inline]
    pub fn class(&self) -> DTypeClass {
        match self.ext_kind() {
            ExtKind::User { class, .. } => DTypeClass::User(*class),
            _ => DTypeClass::Concrete(self.num),
        }
    }
    /// `dtype.num`
    pub fn type_number(&self) -> i32 {
        match self.ext_kind() {
            ExtKind::User { class, .. } => class.number(),
            _ => self.num.num(),
        }
    }
    /// Size of one element in bytes.
    #[inline]
    pub const fn itemsize(&self) -> usize {
        self.itemsize
    }
    #[inline]
    pub const fn alignment(&self) -> usize {
        self.alignment as usize
    }
    #[inline]
    pub const fn byteorder(&self) -> ByteOrder {
        self.byteorder
    }
    /// `dtype.kind`
    pub fn kind(&self) -> char {
        match self.class() {
            DTypeClass::User(u) => u.get().kind(),
            _ => self.num.kind(),
        }
    }
    /// `dtype.char`
    pub fn char(&self) -> char {
        match self.class() {
            DTypeClass::User(u) => u.get().char(),
            _ => self.num.char(),
        }
    }
    /// True unless elements must be byte swapped before use. For structured
    /// dtypes this is false if any field is swapped.
    pub fn is_native(&self) -> bool {
        match self.ext_kind() {
            ExtKind::Struct { fields, .. } => fields.iter().all(|f| f.dtype.is_native()),
            ExtKind::SubArray { base, .. } => base.is_native(),
            _ => self.byteorder != ByteOrder::Swapped,
        }
    }
    /// True if this element itself (not a field) is stored byte swapped.
    #[inline]
    pub const fn is_swapped(&self) -> bool {
        matches!(self.byteorder, ByteOrder::Swapped)
    }

    /// Unit of a datetime/timedelta dtype.
    #[inline]
    pub const fn datetime_meta(&self) -> DateTimeMeta {
        self.dt_meta
    }

    pub fn ext(&self) -> Option<&DTypeExt> {
        self.ext.as_deref()
    }
    pub fn ext_kind(&self) -> &ExtKind {
        self.ext.as_deref().map_or(&ExtKind::Plain, |e| &e.kind)
    }
    pub fn metadata(&self) -> Option<&Metadata> {
        self.ext.as_ref().and_then(|e| e.metadata.as_ref())
    }
    pub fn scalar_type(&self) -> Option<&ScalarType> {
        self.ext.as_ref().and_then(|e| e.scalar_type.as_ref())
    }
    /// Copy whose extra parameters were changed by `change`.
    fn with_ext(&self, change: impl FnOnce(&mut DTypeExt)) -> DType {
        let mut ext = self.ext.as_deref().cloned().unwrap_or_default();
        change(&mut ext);
        let plain = matches!(ext.kind, ExtKind::Plain)
            && ext.metadata.is_none()
            && ext.scalar_type.is_none();
        DType { ext: (!plain).then(|| Arc::new(ext)), ..self.clone() }
    }
    /// Same dtype with `metadata` replaced.
    pub fn with_metadata(&self, metadata: Option<Metadata>) -> DType {
        self.with_ext(|e| e.metadata = metadata)
    }
    /// Same dtype with another scalar type.
    pub fn with_scalar_type(&self, scalar_type: Option<ScalarType>) -> DType {
        self.with_ext(|e| e.scalar_type = scalar_type)
    }
    /// Does taking an element give a `numpy.record`?
    pub fn is_record(&self) -> bool {
        matches!(self.scalar_type(), Some(ScalarType::Record))
    }

    /// Fields of a structured dtype, in order (`None` if not structured).
    pub fn fields(&self) -> Option<&[Field]> {
        match self.ext_kind() {
            ExtKind::Struct { fields, .. } => Some(fields),
            _ => None,
        }
    }
    /// Look up a field by name or title.
    pub fn field(&self, name: &str) -> Option<&Field> {
        let fields = self.fields()?;
        fields.iter().find(|f| f.name == name).or_else(|| {
            fields.iter().find(|f| f.title.as_ref().and_then(Title::as_str) == Some(name))
        })
    }
    /// `(base, shape)` of a subarray dtype.
    pub fn subarray_parts(&self) -> Option<(&DType, &[usize])> {
        match self.ext_kind() {
            ExtKind::SubArray { base, shape } => Some((base, shape)),
            _ => None,
        }
    }
    /// `dtype.base`
    pub fn base(&self) -> &DType {
        self.subarray_parts().map_or(self, |(b, _)| b)
    }
    /// Does the dtype have fields (`PyDataType_HASFIELDS`)?
    pub fn has_fields(&self) -> bool {
        self.fields().is_some()
    }
    /// Structured or subarray dtype: anything but plain bytes of kind `V`.
    pub fn is_structured(&self) -> bool {
        matches!(self.ext_kind(), ExtKind::Struct { .. } | ExtKind::SubArray { .. })
    }
    /// Parameters of a `StringDType` (the defaults for other dtypes).
    pub fn vstring_params(&self) -> &VStringParams {
        static DEFAULT: VStringParams = VStringParams { na: None, no_coerce: false };
        match self.ext_kind() {
            ExtKind::VString(p) => p,
            _ => &DEFAULT,
        }
    }
    /// A flexible dtype whose size was not given (`S`, `U`, `V`): in most
    /// functions it stands for "whatever size is needed".
    pub fn is_unsized(&self) -> bool {
        self.itemsize == 0 && self.num.is_flexible() && matches!(self.ext_kind(), ExtKind::Plain)
    }

    /// Same dtype with the given byte order; a no-op for types without one.
    pub fn with_byteorder(&self, order: ByteOrder) -> DType {
        let mut d = self.clone();
        if d.byteorder != ByteOrder::NotApplicable && order != ByteOrder::NotApplicable {
            d.byteorder = order;
        }
        d
    }

    /// Native byte order version of this dtype (recursing into fields).
    pub fn to_native(&self) -> DType {
        if self.is_native() {
            return self.clone();
        }
        match self.ext_kind() {
            ExtKind::Struct { .. } => self.with_ext(|e| {
                if let ExtKind::Struct { fields, .. } = &mut e.kind {
                    for f in fields {
                        f.dtype = f.dtype.to_native();
                    }
                }
            }),
            ExtKind::SubArray { .. } => self.with_ext(|e| {
                if let ExtKind::SubArray { base, .. } = &mut e.kind {
                    *base = base.to_native();
                }
            }),
            _ => self.with_byteorder(ByteOrder::Native),
        }
    }

    /// Do elements own references that must be released (`dtype.hasobject`, plus
    /// `StringDType`)? Memory of such dtypes must be zero-initialised.
    pub fn is_refcounted(&self) -> bool {
        match self.num {
            TypeNum::Object | TypeNum::VString => true,
            TypeNum::Void => match self.ext_kind() {
                ExtKind::Struct { fields, .. } => fields.iter().any(|f| f.dtype.is_refcounted()),
                ExtKind::SubArray { base, .. } => base.is_refcounted(),
                _ => false,
            },
            _ => false,
        }
    }

    /// Same type number and equivalent: `a is b` for builtin dtypes.
    pub fn is_same(&self, other: &DType) -> bool {
        self.num == other.num && self.is_equivalent(other)
    }

    /// Do both dtypes describe exactly the same memory in the same way (`==`)?
    /// Metadata, alignment and scalar types do not matter.
    pub fn is_equivalent(&self, other: &DType) -> bool {
        if self.num.canonical() != other.num.canonical() || self.itemsize != other.itemsize {
            return false;
        }
        match self.num {
            TypeNum::DateTime | TypeNum::TimeDelta => {
                self.is_swapped() == other.is_swapped() && self.dt_meta == other.dt_meta
            }
            TypeNum::Void => match (self.ext_kind(), other.ext_kind()) {
                (ExtKind::Struct { fields: a, .. }, ExtKind::Struct { fields: b, .. }) => {
                    a.len() == b.len()
                        && a.iter().zip(b).all(|(x, y)| {
                            x.name == y.name
                                && x.title == y.title
                                && x.offset == y.offset
                                && x.dtype.is_equivalent(&y.dtype)
                        })
                }
                (
                    ExtKind::SubArray { base: a, shape: s },
                    ExtKind::SubArray { base: b, shape: t },
                ) => s == t && a.is_equivalent(b),
                (ExtKind::Plain, ExtKind::Plain) => true,
                _ => false,
            },
            TypeNum::VString => self.vstring_params() == other.vstring_params(),
            TypeNum::User => match self.class() {
                c if c != other.class() || self.is_swapped() != other.is_swapped() => false,
                DTypeClass::User(u) => u.get().is_equivalent(self, other),
                _ => false,
            },
            _ => self.is_swapped() == other.is_swapped(),
        }
    }
}

impl PartialEq for DType {
    fn eq(&self, other: &DType) -> bool {
        self.is_equivalent(other)
    }
}
impl Eq for DType {}

impl Hash for DType {
    fn hash<H: Hasher>(&self, state: &mut H) {
        self.num.canonical().hash(state);
        self.itemsize.hash(state);
        match self.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                for f in fields {
                    f.name.hash(state);
                    f.offset.hash(state);
                    f.dtype.hash(state);
                }
            }
            ExtKind::SubArray { base, shape } => {
                shape.hash(state);
                base.hash(state);
            }
            ExtKind::User { class, .. } => class.hash(state),
            _ => {
                self.is_swapped().hash(state);
                self.dt_meta.hash(state);
            }
        }
    }
}

impl From<TypeNum> for DType {
    fn from(num: TypeNum) -> DType {
        DType::builtin(num)
    }
}
impl From<&DType> for DType {
    fn from(d: &DType) -> DType {
        d.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(name: &str, dtype: DType, offset: usize) -> Field {
        Field { name: name.into(), title: None, dtype, offset }
    }

    #[test]
    fn equality_is_equivalence() {
        assert_eq!(DType::I64, DType::LONGLONG);
        assert!(!DType::I64.is_same(&DType::LONGLONG) && DType::I64.is_same(&DType::I64));
        assert_ne!(DType::I64, DType::I64.with_byteorder(ByteOrder::Swapped));
        assert_ne!(DType::str_(3), DType::str_(4));
        let make =
            |n| unsafe { DType::struct_unchecked(vec![field(n, DType::I8, 0)], 1, 1, false) };
        assert_eq!(make("a"), make("a"));
        assert_ne!(make("a"), make("b"));
        assert_ne!(make("a"), DType::void(1));
        assert_eq!(make("a").with_scalar_type(Some(ScalarType::Record)), make("a"));
    }

    #[test]
    fn subarrays_are_flattened_and_checked() {
        let a = DType::subarray(DType::I16, &[3]).unwrap();
        let b = DType::subarray(a, &[2]).unwrap();
        assert_eq!(b.subarray_parts().unwrap(), (&DType::I16, &[2usize, 3][..]));
        assert_eq!(b.itemsize(), 12);
        assert_eq!(
            DType::subarray(DType::F64, &[1 << 30]).unwrap_err().message(),
            "invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int."
        );
    }

    #[test]
    fn native_version_recurses() {
        let big = DType::I32.with_byteorder(ByteOrder::Swapped);
        let sub = DType::subarray(big, &[2]).unwrap();
        let d = unsafe { DType::struct_unchecked(vec![field("a", sub, 0)], 8, 1, false) };
        assert!(!d.is_native() && d.to_native().is_native());
        assert_eq!(d.to_native().field("a").unwrap().dtype.base(), &DType::I32);
    }

    #[test]
    fn missing_values() {
        let na = |kind, name: &str| NaObject { object: Arc::new(()), kind, name: name.into() };
        let make = |na| DType::vstring(VStringParams { na: Some(Arc::new(na)), no_coerce: false });
        let (a, b) = (na(NaKind::Str("x".into()), "x"), na(NaKind::Str("x".into()), "x"));
        assert_eq!(make(a.clone()), make(b));
        assert_ne!(make(a), DType::VSTRING);
        assert_eq!(DType::vstring(VStringParams::default()), DType::VSTRING);
        assert!(DType::VSTRING.is_refcounted());
    }

    #[test]
    fn dtypes_are_shareable() {
        fn check<T: Send + Sync>() {}
        check::<DType>();
        check::<DTypeClass>();
    }
}
