//! Text forms of dtypes: `str`, `repr`, `name`, `str` and `descr` (`_core/_dtype.py`,
//! `_array_descr` in `_internal.py`, `arraydescr_protocol_typestr_get` in `descriptor.c`,
//! `stringdtype_repr`).

use std::fmt::{self, Write as _};

use super::{
    ByteOrder, DType, DTypeClass, ExtKind, Field, Metadata, NATIVE_ORDER_CHAR, NaKind, ScalarType,
    Title, TupleArg, TypeNum,
};
use crate::args::{Dims, fmt_tuple};
use crate::bail;
use crate::error::Result;
use crate::object;
use crate::printing::{Legacy, legacy_or_default};
use crate::pyint::PyInt;
use crate::pytext;

/// Separators of the dict form of structured dtypes.
#[derive(Clone, Copy)]
struct Style {
    colon: &'static str,
    comma: &'static str,
}

const SPACED: Style = Style { colon: ": ", comma: ", " };
/// Print options with `legacy='1.21'` or older.
const LEGACY: Style = Style { colon: ":", comma: "," };

impl Style {
    /// The style that the active print options ask for.
    fn active() -> Style {
        if legacy_or_default() <= Legacy::V1_21 { LEGACY } else { SPACED }
    }
}

/// `repr(s)` of a Python `str`.
pub(super) fn repr_str(s: &str) -> String {
    let s: Vec<u32> = s.chars().map(u32::from).collect();
    pytext::repr_str(&s)
}

impl Title {
    fn repr(&self) -> String {
        match self {
            Title::Str(s) => repr_str(s),
            Title::Object(o) => object::runtime().metadata_repr(o),
        }
    }
}

fn join<T>(items: &[T], sep: &str, text: impl FnMut(&T) -> String) -> String {
    items.iter().map(text).collect::<Vec<_>>().join(sep)
}

impl DType {
    /// `<`, `>`, or nothing where byte order has no meaning.
    fn order_text(&self) -> &'static str {
        const NATIVE: &str = if NATIVE_ORDER_CHAR == '<' { "<" } else { ">" };
        const SWAPPED: &str = if NATIVE_ORDER_CHAR == '<' { ">" } else { "<" };
        match self.byteorder {
            ByteOrder::Native => NATIVE,
            ByteOrder::Swapped => SWAPPED,
            ByteOrder::NotApplicable => "",
        }
    }

    /// `dtype.str`: the type string of the array interface, such as `<f8`, `|S5` or
    /// `<M8[ns]`. Structured dtypes and subarrays are just `|V` and their size here.
    pub fn typestr(&self) -> String {
        match self.class() {
            DTypeClass::Concrete(TypeNum::VString) => return self.vstring_repr(),
            c if !c.is_legacy() => return self.to_string(),
            _ => {}
        }
        let order = match self.byteorder {
            ByteOrder::NotApplicable => "|",
            _ => self.order_text(),
        };
        let kind = self.kind();
        match self.num {
            TypeNum::Object => format!("{order}{kind}"),
            TypeNum::Unicode => format!("{order}{kind}{}", self.itemsize / 4),
            TypeNum::DateTime | TypeNum::TimeDelta => {
                format!("{order}{kind}{}{}", self.itemsize, self.dt_meta.metastr(false))
            }
            _ => format!("{order}{kind}{}", self.itemsize),
        }
    }

    /// `dtype.name`: `float64`, `bytes40`, `datetime64[ns]`, `record128`, ...
    pub fn name(&self) -> String {
        if let DTypeClass::User(u) = self.class() {
            return u.get().name(self);
        }
        let stem = match self.num {
            TypeNum::Void => self.scalar_name(),
            TypeNum::VString => "StringDType",
            num => kind_stem(num),
        };
        let bits = match self.num {
            TypeNum::Bool | TypeNum::Object => String::new(),
            num if num.is_flexible() && self.itemsize == 0 => String::new(),
            _ => (self.itemsize as u128 * 8).to_string(),
        };
        format!("{stem}{bits}{}", self.time_suffix())
    }

    fn time_suffix(&self) -> String {
        if self.num.is_datetime() { self.dt_meta.metastr(false) } else { String::new() }
    }

    /// `dtype.type.__name__`: `float64`, `longlong`, `bytes_`, `record`, ...
    pub fn scalar_name(&self) -> &str {
        match self.scalar_type() {
            Some(ScalarType::Record) => return "record",
            Some(ScalarType::Other { name, .. }) => return name,
            None => {}
        }
        match self.num {
            TypeNum::Object => "object_",
            TypeNum::String => "bytes_",
            TypeNum::Unicode => "str_",
            // The scalars of `StringDType` are plain Python strings.
            TypeNum::VString => "str",
            TypeNum::User => match self.class() {
                DTypeClass::User(u) => {
                    let name = u.get().class_name();
                    name.rsplit('.').next().unwrap_or(name)
                }
                _ => "user",
            },
            num => num.name(),
        }
    }

    /// `dtype.type.__module__`
    pub fn scalar_module(&self) -> &str {
        match self.scalar_type() {
            Some(ScalarType::Other { module, .. }) => module,
            Some(ScalarType::Record) => "numpy",
            None => match self.class() {
                DTypeClass::User(u) => u.get().class_name().rsplit_once('.').map_or("", |(m, _)| m),
                _ if self.num == TypeNum::VString => "builtins",
                _ => "numpy",
            },
        }
    }

    /// `repr(dtype)` with print options `legacy='1.21'` or older, which leave out spaces in
    /// the dict form of structured dtypes.
    pub fn legacy_repr(&self) -> String {
        self.repr_with(LEGACY)
    }
    /// `str(dtype)` with print options `legacy='1.21'` or older.
    pub fn legacy_str(&self) -> String {
        self.str_with(LEGACY)
    }

    fn repr_with(&self, style: Style) -> String {
        match self.class() {
            DTypeClass::Concrete(TypeNum::VString) => return self.vstring_repr(),
            DTypeClass::User(u) => {
                if let Some(text) = u.get().repr(self) {
                    return text;
                }
            }
            _ => {}
        }
        let align = if self.is_aligned_struct() { ", align=True" } else { "" };
        format!("dtype({}{align})", self.construction(false, false, style))
    }

    fn str_with(&self, style: Style) -> String {
        let flexible = matches!(self.num, TypeNum::String | TypeNum::Unicode | TypeNum::Void);
        match (self.class(), self.ext_kind()) {
            (_, ExtKind::Struct { .. } | ExtKind::SubArray { .. }) => {
                self.construction(true, false, style)
            }
            (DTypeClass::Concrete(TypeNum::VString), _) => self.vstring_repr(),
            (DTypeClass::User(u), _) if !u.get().is_legacy() => self.repr_with(style),
            _ if flexible || self.is_swapped() => self.typestr(),
            _ => self.name(),
        }
    }

    /// `StringDType(na_object=nan, coerce=False)`
    fn vstring_repr(&self) -> String {
        let p = self.vstring_params();
        let na = p.na.as_ref().map(|na| match &na.kind {
            NaKind::Str(text) => format!("na_object={}", repr_str(text)),
            _ => format!("na_object={}", object::runtime().metadata_repr(&na.object)),
        });
        let coerce = p.no_coerce.then(|| "coerce=False".to_owned());
        let params: Vec<String> = na.into_iter().chain(coerce).collect();
        format!("StringDType({})", params.join(", "))
    }

    /// The argument that makes `np.dtype` create this dtype. `with_align` shows an
    /// `align=True` in it, `short` prefers `<f8` to `float64`.
    fn construction(&self, with_align: bool, short: bool, style: Style) -> String {
        match self.ext_kind() {
            ExtKind::Struct { fields, aligned } => {
                let show_align = with_align && *aligned;
                let text = if !show_align && self.has_simple_layout() {
                    struct_list(fields, style)
                } else {
                    self.struct_dict(fields, show_align, style)
                };
                if self.num == TypeNum::Void && self.scalar_type().is_none() {
                    text
                } else {
                    format!("({}.{}, {text})", self.scalar_module(), self.scalar_name())
                }
            }
            ExtKind::SubArray { base, shape } => {
                format!("({}, {})", base.construction(false, true, style), fmt_tuple(shape))
            }
            _ => self.scalar_text(short),
        }
    }

    fn scalar_text(&self, short: bool) -> String {
        let order = self.order_text();
        let size = self.itemsize;
        if let DTypeClass::User(u) = self.class() {
            let name = u.get().name(self);
            return if u.get().is_legacy() { name } else { format!("'{name}'") };
        }
        match self.num {
            TypeNum::Bool if short => "'?'".to_owned(),
            TypeNum::Bool => "'bool'".to_owned(),
            TypeNum::Object => "'O'".to_owned(),
            TypeNum::VString => "'T'".to_owned(),
            TypeNum::String if size == 0 => "'S'".to_owned(),
            TypeNum::String => format!("'S{size}'"),
            TypeNum::Unicode if size == 0 => format!("'{order}U'"),
            TypeNum::Unicode => format!("'{order}U{}'", size / 4),
            TypeNum::Void if size == 0 => "'V'".to_owned(),
            TypeNum::Void => format!("'V{size}'"),
            TypeNum::DateTime | TypeNum::TimeDelta => {
                format!("'{order}{}8{}'", self.kind(), self.dt_meta.metastr(false))
            }
            _ if short || self.is_swapped() || self.ext_flags().explicit_order => {
                format!("'{order}{}{size}'", self.kind())
            }
            num => format!("'{}{}'", kind_stem(num), size * 8),
        }
    }

    /// Would the list of fields alone, with the same `align`, give this layout
    /// (`_is_packed`)?
    pub fn has_simple_layout(&self) -> bool {
        let Some(fields) = self.fields() else {
            return true;
        };
        let aligned = matches!(self.ext_kind(), ExtKind::Struct { aligned: true, .. });
        let (mut end, mut alignment) = (0usize, 1);
        for f in fields {
            if aligned {
                end = end.next_multiple_of(f.dtype.alignment().max(1));
                alignment = f.dtype.alignment().max(alignment);
            }
            if f.offset != end {
                return false;
            }
            end += f.dtype.itemsize;
        }
        end.next_multiple_of(alignment) == self.itemsize
    }

    fn struct_dict(&self, fields: &[Field], show_align: bool, style: Style) -> String {
        let Style { colon, comma } = style;
        let names = join(fields, comma, |f| repr_str(&f.name));
        let formats = join(fields, comma, |f| f.dtype.construction(false, true, style));
        let offsets = join(fields, comma, |f| f.offset.to_string());
        let mut out = format!(
            "{{'names'{colon}[{names}], 'formats'{colon}[{formats}], 'offsets'{colon}[{offsets}]"
        );
        if fields.iter().any(|f| f.title.is_some()) {
            let title = |f: &Field| f.title.as_ref().map_or("None".to_owned(), Title::repr);
            let _ = write!(out, ", 'titles'{colon}[{}]", join(fields, comma, title));
        }
        let _ = write!(out, ", 'itemsize'{colon}{}", self.itemsize);
        if show_align {
            let _ = write!(out, ", 'aligned'{colon}True");
        }
        out.push('}');
        out
    }

    /// `dtype.descr`: the array interface description, a list of fields. Dtypes without
    /// fields are one nameless field. Gaps show up as nameless `|V` fields; overlapping or
    /// unordered fields are a `ValueError`.
    pub fn descr(&self) -> Result<Vec<DescrField>> {
        match self.fields() {
            Some(fields) => self.describe_fields(fields),
            None => Ok(vec![DescrField::new("", Descr::Type(self.typestr(), None))]),
        }
    }

    /// `_internal._array_descr`
    fn array_descr(&self) -> Result<Descr> {
        Ok(match (self.fields(), self.subarray_parts()) {
            (Some(fields), _) => Descr::Fields(self.describe_fields(fields)?),
            (_, Some((base, shape))) => {
                Descr::SubArray(Box::new(base.array_descr()?), Dims::from_slice(shape))
            }
            _ => Descr::Type(self.typestr(), self.metadata().cloned()),
        })
    }

    fn describe_fields(&self, fields: &[Field]) -> Result<Vec<DescrField>> {
        let padding = |n: usize| DescrField::new("", Descr::Type(format!("|V{n}"), None));
        let mut out = Vec::with_capacity(fields.len());
        let mut end = 0;
        for f in fields {
            if f.offset < end {
                bail!(
                    Value,
                    "dtype.descr is not defined for types with overlapping or out-of-order fields"
                );
            }
            if f.offset > end {
                out.push(padding(f.offset - end));
            }
            out.push(DescrField {
                name: f.name.clone(),
                title: f.title.clone(),
                descr: f.dtype.array_descr()?,
            });
            end = f.offset + f.dtype.itemsize;
        }
        if self.itemsize > end {
            out.push(padding(self.itemsize - end));
        }
        Ok(out)
    }

    /// The dtype of an object with an array interface: `typestr`, or for `V` types what
    /// `descr` says, unless that only repeats `typestr` (`PyArray_FromInterface`).
    pub fn from_interface(typestr: &str, descr: Option<&[DescrField]>) -> Result<DType> {
        let dtype: DType = typestr.parse()?;
        let trivial = |d: &[DescrField]| match d {
            [DescrField { name, title: None, descr: Descr::Type(text, None) }] => {
                name.is_empty() && text == typestr
            }
            _ => false,
        };
        match descr {
            Some(fields) if dtype.num == TypeNum::Void && !trivial(fields) => {
                fields_to_dtype(fields)
            }
            _ => Ok(dtype),
        }
    }
}

fn kind_stem(num: TypeNum) -> &'static str {
    match num.kind() {
        'u' => "uint",
        'i' => "int",
        'c' => "complex",
        'f' => "float",
        'b' => "bool",
        'V' => "void",
        'O' => "object",
        'M' => "datetime",
        'm' => "timedelta",
        'S' => "bytes",
        _ => "str",
    }
}

fn struct_list(fields: &[Field], style: Style) -> String {
    let items = join(fields, ", ", |f| {
        let name = match &f.title {
            Some(title) => format!("({}, {})", title.repr(), repr_str(&f.name)),
            None => repr_str(&f.name),
        };
        let format = match f.dtype.subarray_parts() {
            Some((base, shape)) => {
                format!("{}, {}", base.construction(false, true, style), fmt_tuple(shape))
            }
            None => f.dtype.construction(false, true, style),
        };
        format!("({name}, {format})")
    });
    format!("[{items}]")
}

/// `repr(dtype)`
impl fmt::Debug for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.repr_with(Style::active()))
    }
}

/// `str(dtype)`
impl fmt::Display for DType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.pad(&self.str_with(Style::active()))
    }
}

/// Part of a `dtype.descr`. `Display` writes it as Python's `repr` does.
#[derive(Clone, Debug)]
pub enum Descr {
    /// A type string such as `<i4`, in a tuple with the dtype's metadata if it has any.
    Type(String, Option<Metadata>),
    /// A list of fields.
    Fields(Vec<DescrField>),
    /// The tuple `(base, shape)`; in fields the shape is the third item instead.
    SubArray(Box<Descr>, Dims),
}

/// One entry of a `dtype.descr`: `(name, descr)` or `((title, name), descr)`.
#[derive(Clone, Debug)]
pub struct DescrField {
    pub name: String,
    pub title: Option<Title>,
    pub descr: Descr,
}

impl DescrField {
    pub fn new(name: impl Into<String>, descr: Descr) -> DescrField {
        DescrField { name: name.into(), title: None, descr }
    }
}

impl Descr {
    /// The dtype `np.dtype` makes of this description. Padding becomes fields named `f0`,
    /// `f1`, ...
    pub fn to_dtype(&self) -> Result<DType> {
        match self {
            Descr::Type(text, metadata) => {
                let dtype: DType = text.parse()?;
                Ok(if metadata.is_some() { dtype.with_metadata(metadata.clone()) } else { dtype })
            }
            Descr::Fields(fields) => fields_to_dtype(fields),
            Descr::SubArray(base, shape) => {
                let shape: Vec<PyInt> = shape.iter().map(|&n| PyInt::from(n)).collect();
                DType::from_tuple(base.to_dtype()?, TupleArg::Ints(&shape))
            }
        }
    }
}

fn fields_to_dtype(fields: &[DescrField]) -> Result<DType> {
    let mut b = super::StructBuilder::new(false);
    for f in fields {
        b.push(&f.name, f.title.clone(), f.descr.to_dtype()?)?;
    }
    b.finish()
}

impl fmt::Display for Descr {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Descr::Type(text, None) => f.write_str(&repr_str(text)),
            Descr::Type(text, Some(metadata)) => {
                let metadata = object::runtime().metadata_repr(metadata);
                write!(f, "({}, {metadata})", repr_str(text))
            }
            Descr::Fields(fields) => write!(f, "[{}]", join(fields, ", ", ToString::to_string)),
            Descr::SubArray(base, shape) => write!(f, "({base}, {})", fmt_tuple(shape)),
        }
    }
}

impl fmt::Display for DescrField {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.title {
            Some(title) => write!(f, "(({}, {}), ", title.repr(), repr_str(&self.name))?,
            None => write!(f, "({}, ", repr_str(&self.name))?,
        }
        match &self.descr {
            Descr::SubArray(base, shape) => write!(f, "{base}, {})", fmt_tuple(shape)),
            descr => write!(f, "{descr})"),
        }
    }
}
