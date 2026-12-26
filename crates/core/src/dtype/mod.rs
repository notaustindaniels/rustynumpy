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
pub mod pep3118;
mod promote;
mod structured;
mod typenum;
mod user;

use std::any::Any;
use std::fmt;
use std::hash::{Hash, Hasher};
use std::sync::Arc;

pub use class::{ClassPattern, DTypeClass, TypeArg};
pub(crate) use names::repr_str;
pub use names::{Descr, DescrField};
pub use parse::{IntoDType, parse_type_string};
pub use promote::{
    ResultArg, can_cast, can_cast_dtypes, can_cast_to_class, can_cast_types, can_cast_weak,
    cast_dtype_to_class, common_class, common_instance, concatenation_dtype, min_scalar_type,
    promote_classes, promote_legacy_user, promote_to_class, promote_type_nums, promote_types,
    result_type, weak_cast_error, weak_dtype_for,
};
pub use structured::{FieldSpec, StructBuilder, TupleArg};
pub use typenum::{LEGACY_TYPES, TypeNum};
pub use user::{DotKernels, FillFn, UserClass, UserDType, UserParams};

use crate::args::{Dims, MAXDIMS};
use crate::bail;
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

impl Field {
    /// The title as dtype equality sees it: a field without one counts as titled with its
    /// name.
    fn same_title(&self, other: &Field) -> bool {
        match (&self.title, &other.title) {
            (None, None) => self.name == other.name,
            (Some(a), Some(b)) => a == b,
            (Some(t), None) => t.as_str() == Some(&other.name),
            (None, Some(t)) => t.as_str() == Some(&self.name),
        }
    }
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
    /// A Python class, with its `__module__` and `__name__`.
    Other { class: Metadata, module: String, name: String },
}

/// Properties of a dtype that have no effect on what its elements mean and do not take part
/// in comparisons.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ExtFlags {
    /// Created as `"c"`: a one byte string whose `char` is `c` instead of `S`.
    pub char_code: bool,
    /// Bytes outside of the fields hold references: fields with objects were left out by
    /// `dtype[[names]]`.
    pub hidden_refs: bool,
    /// The same for bytes that must be zero before use, like those of a `str`. Only
    /// [`DType::flags`] shows it.
    pub hidden_init: bool,
    /// The fields leave holes on purpose, through explicit offsets, an itemsize or a
    /// selection of fields. Copies must go field by field
    /// (`NPY_NOT_TRIVIALLY_COPYABLE`).
    pub holes: bool,
    /// The native byte order was asked for by its character: `dtype.byteorder` is `<` instead
    /// of `=` (on little-endian machines), and `repr` shows it.
    pub explicit_order: bool,
    /// String titles do not lead to their fields: NumPy drops them from `dtype.fields` when
    /// names or the byte order change.
    pub titles_dropped: bool,
}

/// Parameters that do not fit in the fixed part of [`DType`].
#[derive(Clone, Default)]
pub struct DTypeExt {
    pub kind: ExtKind,
    /// `dtype.metadata`
    pub metadata: Option<Metadata>,
    pub scalar_type: Option<ScalarType>,
    pub flags: ExtFlags,
    /// How many structures and subarrays there are inside of each other.
    depth: u32,
}

/// How deeply structures may be nested, so that the stack suffices for functions that call
/// themselves for the fields. NumPy has no limit and crashes at some depth.
const MAX_DEPTH: u32 = 500;

/// [`DTypeExt::depth`] of a dtype made of these parts.
fn depth_around<'a>(parts: impl IntoIterator<Item = &'a DType>) -> u32 {
    parts.into_iter().map(DType::depth).max().unwrap_or(0).saturating_add(1)
}

/// Parameters of structured, subarray, `StringDType` and user-defined dtypes.
#[derive(Clone, Default)]
#[non_exhaustive]
pub enum ExtKind {
    /// Nothing but metadata or a scalar type.
    #[default]
    Plain,
    /// Named fields. Usually the type number is `Void`, but `dtype((base, fields))` puts
    /// them on top of any dtype, which then keeps its own meaning.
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

impl ExtKind {
    /// Move all dtypes out that this one is made of and that have parts themselves.
    fn take_parts(&mut self, parts: &mut Vec<Arc<DTypeExt>>) {
        match self {
            ExtKind::Struct { fields, .. } => {
                parts.extend(fields.iter_mut().filter_map(|f| f.dtype.ext.take()));
            }
            ExtKind::SubArray { base, .. } => parts.extend(base.ext.take()),
            _ => {}
        }
    }
}

/// Subarrays can be nested in each other so deeply that dropping them recursively would
/// overflow the stack.
impl Drop for ExtKind {
    fn drop(&mut self) {
        let mut parts = Vec::new();
        self.take_parts(&mut parts);
        while let Some(part) = parts.pop() {
            if let Some(mut ext) = Arc::into_inner(part) {
                ext.kind.take_parts(&mut parts);
            }
        }
    }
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
        let depth = depth_around(fields.iter().map(|f| &f.dtype));
        d.ext = Some(Arc::new(DTypeExt {
            kind: ExtKind::Struct { fields, aligned },
            depth,
            ..DTypeExt::default()
        }));
        d
    }

    /// Subarray dtype `(base, shape)`; an empty shape gives `base` itself. The base may be
    /// a subarray, too: arrays then get the dimensions of both.
    pub fn subarray(base: DType, shape: &[usize]) -> Result<DType> {
        if shape.is_empty() {
            return Ok(base);
        }
        if shape.len() > MAXDIMS {
            bail!(Value, "invalid shape in fixed-type tuple.");
        }
        if base.lacks_size() {
            bail!(Value, "invalid itemsize in generic type tuple");
        }
        let fits = |n: &usize| *n <= i32::MAX as usize;
        if !shape.iter().all(fits) {
            bail!(Value, "invalid shape in fixed-type tuple: dimension does not fit into a C int.");
        }
        let nbytes = shape
            .iter()
            // A zero stops NumPy's check: dimensions after it do not matter.
            .take_while(|&&d| d != 0)
            .try_fold(1usize, |n, &d| n.checked_mul(d).filter(|&n| n <= isize::MAX as usize))
            .map(|n| if shape.contains(&0) { 0 } else { n })
            .filter(fits)
            .and_then(|n| n.checked_mul(base.itemsize))
            .filter(fits)
            .ok_or_else(|| {
                Error::value(
                    "invalid shape in fixed-type tuple: dtype size in bytes must fit into a C int.",
                )
            })?;
        let shape = Dims::from_slice(shape);
        let mut d = DType::void(nbytes);
        d.alignment = base.alignment;
        let depth = depth_around([&base]);
        d.ext = Some(Arc::new(DTypeExt {
            kind: ExtKind::SubArray { base, shape },
            depth,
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
    /// `dtype.byteorder`: `=`, `|`, `<` or `>`.
    pub fn byteorder_char(&self) -> char {
        if self.ext_flags().explicit_order { NATIVE_ORDER_CHAR } else { self.byteorder.char() }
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
            _ if self.ext_flags().char_code => 'c',
            _ => self.num.char(),
        }
    }
    /// True unless elements must be byte swapped before use. For structured
    /// dtypes this is false if any field is swapped.
    pub fn is_native(&self) -> bool {
        let d = self.innermost();
        match d.ext_kind() {
            ExtKind::Struct { fields, .. } if d.num == TypeNum::Void => {
                fields.iter().all(|f| f.dtype.is_native())
            }
            _ => d.byteorder != ByteOrder::Swapped,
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
        static PLAIN: ExtKind = ExtKind::Plain;
        self.ext.as_deref().map_or(&PLAIN, |e| &e.kind)
    }
    /// Minor properties, mostly of structured dtypes.
    pub fn ext_flags(&self) -> ExtFlags {
        self.ext.as_deref().map_or(ExtFlags::default(), |e| e.flags)
    }
    pub fn metadata(&self) -> Option<&Metadata> {
        self.ext.as_ref().and_then(|e| e.metadata.as_ref())
    }
    pub fn scalar_type(&self) -> Option<&ScalarType> {
        self.ext.as_ref().and_then(|e| e.scalar_type.as_ref())
    }
    fn depth(&self) -> u32 {
        self.ext.as_ref().map_or(0, |e| e.depth)
    }
    /// An error for dtypes nested too deeply for functions that call themselves for the parts.
    /// Structures are checked when they are made, but subarrays may be nested without a limit.
    pub(crate) fn check_depth(&self) -> Result<()> {
        if self.depth() > MAX_DEPTH {
            bail!(Recursion, "maximum recursion depth exceeded");
        }
        Ok(())
    }
    /// Copy whose extra parameters were changed by `change`.
    fn with_ext(&self, change: impl FnOnce(&mut DTypeExt)) -> DType {
        let mut ext = self.ext.as_deref().cloned().unwrap_or_default();
        change(&mut ext);
        let plain = matches!(ext.kind, ExtKind::Plain)
            && ext.metadata.is_none()
            && ext.scalar_type.is_none()
            && ext.flags == ExtFlags::default();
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
    /// Same dtype with other [minor properties](ExtFlags).
    pub fn with_ext_flags(&self, flags: ExtFlags) -> DType {
        self.with_ext(|e| e.flags = flags)
    }
    /// Is this the only handle to the extra parameters?
    pub fn is_unshared(&self) -> bool {
        self.ext.as_ref().is_none_or(|ext| Arc::strong_count(ext) == 1)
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
    /// Look up a field by name or title, as `dtype.fields` does.
    pub fn field(&self, name: &str) -> Option<&Field> {
        let fields = self.fields()?;
        fields.iter().find(|f| f.name == name).or_else(|| {
            if self.ext_flags().titles_dropped {
                return None;
            }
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
    /// The base below all nested subarrays, found without recursion: there can be any number
    /// of them.
    fn innermost(&self) -> &DType {
        let mut d = self;
        while let Some((base, _)) = d.subarray_parts() {
            d = base;
        }
        d
    }
    /// What elements of this dtype are as a part of an array, which has no subarray dtype: the
    /// dtype below all nested subarrays, and the dimensions that these add.
    pub fn array_parts(&self) -> (&DType, Dims) {
        let (mut d, mut added) = (self, Dims::new());
        while let Some((base, shape)) = d.subarray_parts() {
            added.extend_from_slice(shape);
            d = base;
        }
        (d, added)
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
        self.itemsize == 0 && self.num.is_flexible() && !self.has_fields()
    }

    /// NumPy's idea of [`DType::is_unsized`], which takes empty subarrays for unsized, too.
    fn lacks_size(&self) -> bool {
        self.itemsize == 0 && self.num.is_flexible() && !self.has_fields()
    }

    /// Same dtype with the given byte order; a no-op for types without one.
    pub fn with_byteorder(&self, order: ByteOrder) -> DType {
        if self.byteorder == ByteOrder::NotApplicable || order == ByteOrder::NotApplicable {
            return self.clone();
        }
        let mut d = if self.ext_flags().explicit_order {
            self.with_ext(|e| e.flags.explicit_order = false)
        } else {
            self.clone()
        };
        d.byteorder = order;
        d
    }

    /// Native byte order version of this dtype (recursing into fields).
    pub fn to_native(&self) -> DType {
        if self.is_native() {
            return self.clone();
        }
        match self.ext_kind() {
            ExtKind::Struct { .. } => self.with_byteorder(ByteOrder::Native).with_ext(|e| {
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

    /// Do elements own references that must be released? Memory of such dtypes must be
    /// zero-initialised. See [`DType::has_object`] for whether memory may be reinterpreted.
    pub fn is_refcounted(&self) -> bool {
        let d = self.innermost();
        match d.num {
            TypeNum::Object | TypeNum::VString => true,
            TypeNum::Void => d.fields().is_some_and(|f| f.iter().any(|f| f.dtype.is_refcounted())),
            _ => false,
        }
    }

    /// `dtype.hasobject`: may the memory of an element hold references, including those in
    /// bytes that [belong to no field](ExtFlags::hidden_refs)? Such memory must not be viewed
    /// as another dtype.
    pub fn has_object(&self) -> bool {
        let d = self.innermost();
        match d.ext_kind() {
            _ if matches!(d.num, TypeNum::Object | TypeNum::VString) => true,
            ExtKind::Struct { fields, .. } if d.num == TypeNum::Void => {
                d.ext_flags().hidden_refs || fields.iter().any(|f| f.dtype.has_object())
            }
            _ => false,
        }
    }

    /// Same type number and equivalent: `a is b` for builtin dtypes.
    pub fn is_same(&self, other: &DType) -> bool {
        self.num == other.num && self.is_equivalent(other)
    }

    /// Is it a copy of the other dtype, with the same scalar type, metadata and alignment too? This is
    /// for deciding whether one `numpy.dtype` object can stand for both, so that false is a valid
    /// answer for dtypes that were made independently.
    pub fn is_copy_of(&self, other: &DType) -> bool {
        self.num == other.num
            && self.byteorder == other.byteorder
            && self.dt_meta == other.dt_meta
            && self.alignment == other.alignment
            && self.itemsize == other.itemsize
            && match (&self.ext, &other.ext) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }

    /// Do both dtypes describe exactly the same memory in the same way (`==`)?
    ///
    /// Metadata, scalar types, alignment and the `align=True` flag do not matter, nor do
    /// fields on top of a dtype that is not `Void`.
    pub fn is_equivalent(&self, other: &DType) -> bool {
        let (mut a, mut b) = (self, other);
        while let (Some((x, s)), Some((y, t))) = (a.subarray_parts(), b.subarray_parts()) {
            if s != t {
                return false;
            }
            (a, b) = (x, y);
        }
        a.is_equivalent_item(b)
    }

    /// [`DType::is_equivalent`] for dtypes that are not both subarrays.
    fn is_equivalent_item(&self, other: &DType) -> bool {
        if (self.num == TypeNum::User) != (other.num == TypeNum::User) {
            // The class decides, like for conversions.
            return crate::cast::equiv_to_user(self, other);
        }
        if self.num.canonical() != other.num.canonical() || self.itemsize != other.itemsize {
            return false;
        }
        match self.num {
            TypeNum::DateTime | TypeNum::TimeDelta => {
                self.is_swapped() == other.is_swapped()
                    && self.comparable_meta() == other.comparable_meta()
            }
            TypeNum::Void => match (self.ext_kind(), other.ext_kind()) {
                (ExtKind::Struct { fields: a, .. }, ExtKind::Struct { fields: b, .. }) => {
                    // Copies of a dtype share their fields.
                    std::ptr::eq(&a[..], &b[..])
                        || a.len() == b.len()
                            && a.iter().zip(b).all(|(x, y)| {
                                x.name == y.name
                                    && x.same_title(y)
                                    && x.offset == y.offset
                                    && x.dtype.is_equivalent(&y.dtype)
                            })
                }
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

impl DType {
    /// Datetime metadata as equality sees it: generic units have no multiplier.
    fn comparable_meta(&self) -> DateTimeMeta {
        match self.dt_meta.base {
            DateTimeUnit::Generic => DateTimeMeta::GENERIC,
            _ => self.dt_meta,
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
        let mut d = self;
        while let Some((base, shape)) = d.subarray_parts() {
            shape.hash(state);
            d = base;
        }
        d.num.canonical().hash(state);
        d.itemsize.hash(state);
        match d.ext_kind() {
            ExtKind::Struct { fields, .. } if d.num == TypeNum::Void => {
                for f in fields {
                    f.name.hash(state);
                    if let Some(Title::Str(title)) = &f.title
                        && *title != f.name
                    {
                        title.hash(state);
                    }
                    f.offset.hash(state);
                    f.dtype.hash(state);
                }
            }
            ExtKind::User { class, .. } => class.hash(state),
            ExtKind::VString(params) => params.no_coerce.hash(state),
            _ => {
                d.is_swapped().hash(state);
                d.comparable_meta().hash(state);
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
    fn copies_have_everything_in_common() {
        let make = || "i4,f8".into_dtype().unwrap();
        let (pair, same) = (make(), make());
        assert!(pair.is_copy_of(&pair.clone()) && !pair.is_copy_of(&same));
        assert!(pair.is_same(&same) && pair.is_same(&pair.clone()));
        assert!(DType::I64.is_copy_of(&DType::I64) && !DType::I64.is_copy_of(&DType::LONGLONG));
        let tagged = DType::I64.with_metadata(Some(Arc::new(1)));
        assert!(tagged.is_copy_of(&tagged.clone()) && !tagged.is_copy_of(&DType::I64));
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
    fn subarrays_nest_and_are_checked() {
        let a = DType::subarray(DType::I16, &[3]).unwrap();
        let b = DType::subarray(a.clone(), &[2]).unwrap();
        assert_eq!(b.subarray_parts().unwrap(), (&a, &[2usize][..]));
        assert_ne!(b, DType::subarray(DType::I16, &[2, 3]).unwrap());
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
