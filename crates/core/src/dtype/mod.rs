//! Data type descriptors.
//!
//! [`DType`] describes how the bytes of one array element are interpreted. The
//! builtin numeric dtypes are `const`s ([`DType::F64`], [`DType::I32`], ...);
//! parametric ones (strings, datetimes, structured types) are built with
//! constructors or parsed from NumPy type strings.

mod promote;
mod typenum;

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub use promote::{can_cast_types, promote_types};
pub use typenum::{LEGACY_TYPES, TypeNum};

use crate::args::Dims;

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

/// One field of a structured dtype.
#[derive(Clone, Debug)]
pub struct Field {
    pub name: String,
    pub title: Option<String>,
    pub dtype: DType,
    pub offset: usize,
}

/// Arbitrary user data attached to a dtype (`dtype.metadata`). Opaque here; the
/// Python bindings store a dict.
pub type Metadata = Arc<dyn Any + Send + Sync>;

/// Parameters that do not fit in the fixed part of [`DType`].
#[derive(Clone, Default)]
pub struct DTypeExt {
    pub kind: ExtKind,
    pub metadata: Option<Metadata>,
}

/// Parameters of structured, subarray and `StringDType` dtypes.
#[derive(Clone, Default)]
pub enum ExtKind {
    /// Only metadata is attached.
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
}

/// Parameters of `StringDType(na_object=..., coerce=...)`.
#[derive(Clone, Default)]
pub struct VStringParams {
    /// The missing-value sentinel, if any.
    pub na_object: Option<Metadata>,
    /// `coerce=False` sets this.
    pub no_coerce: bool,
}

/// An array element type.
///
/// Cloning is cheap: simple dtypes are plain data, parametric ones share an
/// `Arc`. `==` is NumPy's dtype equality, i.e. *equivalence*: `longlong` equals
/// `int64`, while `<f8` and `>f8` differ. Use [`DType::num`] to tell apart
/// equivalent types.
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

    /// Structured dtype from already laid out fields. No validation: use the
    /// checked constructors in the `structured` module from user-facing code.
    pub fn struct_unchecked(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> DType {
        let mut d = DType::void(itemsize);
        d.alignment = alignment as u32;
        d.ext =
            Some(Arc::new(DTypeExt { kind: ExtKind::Struct { fields, aligned }, metadata: None }));
        d
    }

    /// Subarray dtype `(base, shape)`.
    pub fn subarray(base: DType, shape: Dims) -> DType {
        let n: usize = shape.iter().product();
        let mut d = DType::void(base.itemsize * n);
        d.alignment = base.alignment;
        d.ext =
            Some(Arc::new(DTypeExt { kind: ExtKind::SubArray { base, shape }, metadata: None }));
        d
    }

    /// `StringDType` with explicit parameters.
    pub fn vstring(params: VStringParams) -> DType {
        let mut d = DType::VSTRING;
        d.ext = Some(Arc::new(DTypeExt { kind: ExtKind::VString(params), metadata: None }));
        d
    }

    #[inline]
    pub const fn num(&self) -> TypeNum {
        self.num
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
    #[inline]
    pub const fn kind(&self) -> char {
        self.num.kind()
    }
    /// `dtype.char`
    #[inline]
    pub const fn char(&self) -> char {
        self.num.char()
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
    /// Same dtype with `metadata` replaced.
    pub fn with_metadata(&self, metadata: Option<Metadata>) -> DType {
        let mut d = self.clone();
        let kind = self.ext_kind().clone();
        d.ext = match (&kind, &metadata) {
            (ExtKind::Plain, None) => None,
            _ => Some(Arc::new(DTypeExt { kind, metadata })),
        };
        d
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
        fields
            .iter()
            .find(|f| f.name == name)
            .or_else(|| fields.iter().find(|f| f.title.as_deref() == Some(name)))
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
    pub fn is_structured(&self) -> bool {
        self.fields().is_some()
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
            ExtKind::Struct { fields, aligned } => {
                let mut d = self.clone();
                let fields = fields
                    .iter()
                    .map(|f| Field { dtype: f.dtype.to_native(), ..f.clone() })
                    .collect();
                d.ext = Some(Arc::new(DTypeExt {
                    kind: ExtKind::Struct { fields, aligned: *aligned },
                    metadata: self.metadata().cloned(),
                }));
                d
            }
            ExtKind::SubArray { base, shape } => {
                let mut d = DType::subarray(base.to_native(), shape.clone());
                if self.metadata().is_some() {
                    d = d.with_metadata(self.metadata().cloned());
                }
                d
            }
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

    /// Do both dtypes describe exactly the same memory in the same way? This
    /// is casting level `equiv` with equal byte order.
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
            TypeNum::VString => match (self.ext_kind(), other.ext_kind()) {
                (ExtKind::VString(a), ExtKind::VString(b)) => a.is_equivalent(b),
                (ExtKind::VString(a), _) | (_, ExtKind::VString(a)) => {
                    a.is_equivalent(&VStringParams::default())
                }
                _ => true,
            },
            _ => self.is_swapped() == other.is_swapped(),
        }
    }
}

impl VStringParams {
    fn is_equivalent(&self, other: &VStringParams) -> bool {
        self.no_coerce == other.no_coerce
            && match (&self.na_object, &other.na_object) {
                (None, None) => true,
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                _ => false,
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
            _ => {
                self.is_swapped().hash(state);
                self.dt_meta.hash(state);
            }
        }
    }
}

impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "dtype('{}')", self)
    }
}

/// `str(dtype)`: the scalar name for native builtin types, else the type string.
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let order = match self.byteorder {
            ByteOrder::Native => NATIVE_ORDER_CHAR,
            o => o.char(),
        };
        match self.num {
            TypeNum::Unicode => write!(f, "{order}U{}", self.itemsize / 4),
            TypeNum::String => write!(f, "|S{}", self.itemsize),
            TypeNum::Void => write!(f, "|V{}", self.itemsize),
            n if self.byteorder == ByteOrder::Swapped => {
                write!(f, "{order}{}{}", n.kind(), self.itemsize)
            }
            n => f.write_str(n.name()),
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
