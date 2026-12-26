//! Structured dtypes: their layout, every way to build one, field access and byte order
//! changes (`descriptor.c`, `void_ensure_canonical` in `dtypemeta.c`, `_usefields` in
//! `_internal.py`, `repack_fields` in `lib/recfunctions.py`).
//!
//! NumPy checks its arguments one field after the other, so [`StructBuilder`] takes them one
//! by one, too: whoever converts the formats of a Python list on the fly reports the same
//! error first.

use std::collections::{HashMap, HashSet};

use super::names::repr_str;
use super::{
    ByteOrder, DType, DTypeClass, DTypeExt, DateTimeMeta, DateTimeUnit, ExtFlags, ExtKind, Field,
    ScalarType, Title, TypeArg, TypeNum, depth_around,
};
use crate::args::{Dims, MAXDIMS};
use crate::error::{Error, Result};
use crate::pyint::PyInt;
use crate::{bail, err};

/// Largest itemsize and offset: NumPy stores both in a C `int`.
const MAX_INT: usize = i32::MAX as usize;

/// One field as given by the user, before it has a place in the element.
#[derive(Clone, Debug)]
pub struct FieldSpec {
    /// May be empty: [`DType::from_list`] then uses the title or `f0`, `f1`, ...
    pub name: String,
    pub title: Option<Title>,
    pub dtype: DType,
    /// Shape of a subarray field; empty for others.
    pub shape: Dims,
    /// Explicit offset, for [`DType::from_dict`] and [`DType::from_field_dict`].
    pub offset: Option<usize>,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, dtype: DType) -> FieldSpec {
        FieldSpec { name: name.into(), title: None, dtype, shape: Dims::new(), offset: None }
    }
    /// Same field with a string title.
    pub fn titled(mut self, title: impl Into<String>) -> FieldSpec {
        self.title = Some(Title::Str(title.into()));
        self
    }
    /// Same field holding a subarray of this shape in every element.
    pub fn shaped(mut self, shape: &[usize]) -> FieldSpec {
        self.shape = Dims::from_slice(shape);
        self
    }
    /// Same field at an explicit offset.
    pub fn at(mut self, offset: usize) -> FieldSpec {
        self.offset = Some(offset);
        self
    }

    /// The field's dtype including its shape, as the tuple `(dtype, shape)` gives it.
    fn full_dtype(&self) -> Result<DType> {
        match &self.shape[..] {
            [] => Ok(self.dtype.clone()),
            // `('S', 3)` is a string of three bytes.
            [n] if self.dtype.is_unsized() => DType::from_tuple(
                self.dtype.clone(),
                TupleArg::Int(&PyInt::from(i64::try_from(*n).unwrap_or(i64::MAX))),
            ),
            shape => DType::subarray(self.dtype.clone(), shape),
        }
    }
}

/// Lays out the fields of a structured dtype, given one after the other.
pub struct StructBuilder {
    align: bool,
    fields: Vec<Field>,
    /// Names and string titles, once there are more than [`FEW_FIELDS`] fields.
    taken: HashSet<String>,
    size: usize,
    alignment: usize,
    /// A field starts before the end of the ones in front of it.
    out_of_order: bool,
    explicit_offsets: bool,
}

/// So many fields are searched one by one.
const FEW_FIELDS: usize = 12;

/// The strings that find a field: its name and its title.
fn keys(field: &Field) -> impl Iterator<Item = &str> {
    std::iter::once(field.name.as_str()).chain(field.title.as_ref().and_then(Title::as_str))
}

/// Round `offset` up to a multiple of `alignment`.
fn align_up(offset: usize, alignment: usize) -> usize {
    offset.next_multiple_of(alignment.max(1))
}

fn too_big() -> Error {
    Error::value("dtype size in bytes must fit into a C int.")
}

impl StructBuilder {
    /// Start without fields. With `align` fields are padded like a C compiler does.
    pub fn new(align: bool) -> StructBuilder {
        StructBuilder {
            align,
            fields: Vec::new(),
            taken: HashSet::new(),
            size: 0,
            alignment: 1,
            out_of_order: false,
            explicit_offsets: false,
        }
    }

    /// Number of fields so far.
    pub fn len(&self) -> usize {
        self.fields.len()
    }
    pub fn is_empty(&self) -> bool {
        self.fields.is_empty()
    }

    /// Append a field behind the others, as an entry `(name, format)` or
    /// `((title, name), format)` of a list. An empty name is replaced by the title or by
    /// `f` and the field's number.
    pub fn push(&mut self, name: &str, title: Option<Title>, dtype: DType) -> Result<()> {
        let name = StructBuilder::field_name(name, title.as_ref(), self.len())?;
        if dtype.num() == TypeNum::VString {
            bail!(Type, "StringDType is not currently supported for structured dtype fields.");
        }
        let text = title.as_ref().and_then(Title::as_str);
        if self.is_taken(&name) || text.is_some_and(|t| self.is_taken(t)) {
            bail!(Value, "field {} occurs more than once", repr_str(&name));
        }
        if text == Some(&name) {
            bail!(Value, "title already used as a name or title.");
        }
        self.append(name, title, dtype)
    }

    /// Name of field number `index` of a list, where names may be empty.
    /// [`StructBuilder::push`] uses it, but NumPy reports its error before it looks at the
    /// field's format.
    pub fn field_name(name: &str, title: Option<&Title>, index: usize) -> Result<String> {
        match title {
            _ if !name.is_empty() => Ok(name.to_owned()),
            None => Ok(format!("f{index}")),
            Some(Title::Str(title)) if !title.is_empty() => Ok(title.clone()),
            Some(_) => bail!(Type, "Field titles must be non-empty strings"),
        }
    }

    /// Append a field as given by the dict with `names` and `formats`: the name is taken as
    /// it is and the field may start anywhere. `offset` must be given for all fields or for
    /// none.
    pub fn push_at(
        &mut self,
        name: &str,
        title: Option<Title>,
        dtype: DType,
        offset: Option<&PyInt>,
    ) -> Result<()> {
        let offset = match offset {
            Some(offset) => Some(self.checked_offset(offset, &dtype)?),
            None => None,
        };
        if self.is_taken(name) {
            bail!(Value, "name already used as a name or title");
        }
        if let Some(text) = title.as_ref().and_then(Title::as_str)
            && (self.is_taken(text) || text == name)
        {
            bail!(Value, "title already used as a name or title.");
        }
        let Some(offset) = offset else {
            return self.append(name.to_owned(), title, dtype);
        };
        self.explicit_offsets = true;
        self.out_of_order |= offset < self.size;
        let end = offset.checked_add(dtype.itemsize()).filter(|&n| n <= MAX_INT);
        self.size = self.size.max(end.ok_or_else(too_big)?);
        if self.align {
            self.alignment = self.alignment.max(dtype.alignment());
        }
        self.insert(name.to_owned(), title, dtype, offset);
        Ok(())
    }

    fn checked_offset(&self, offset: &PyInt, dtype: &DType) -> Result<usize> {
        let offset = c_int(offset)?;
        let Ok(start) = usize::try_from(offset) else {
            bail!(Value, "offset {offset} cannot be negative");
        };
        if self.align && !start.is_multiple_of(dtype.alignment()) {
            bail!(
                Value,
                "offset {offset} for NumPy dtype with fields is not divisible by the field \
                 alignment {} with align=True",
                dtype.alignment()
            );
        }
        Ok(start)
    }

    fn append(&mut self, name: String, title: Option<Title>, dtype: DType) -> Result<()> {
        let mut offset = self.size;
        if self.align {
            offset = align_up(offset, dtype.alignment());
            self.alignment = self.alignment.max(dtype.alignment());
        }
        let end = offset.checked_add(dtype.itemsize()).filter(|&n| n <= MAX_INT);
        self.size = end.ok_or_else(too_big)?;
        self.insert(name, title, dtype, offset);
        Ok(())
    }

    fn insert(&mut self, name: String, title: Option<Title>, dtype: DType, offset: usize) {
        self.fields.push(Field { name, title, dtype, offset });
        let known = self.fields.len();
        if known > FEW_FIELDS {
            let new = if known == FEW_FIELDS + 1 { 0 } else { known - 1 };
            self.taken.extend(self.fields[new..].iter().flat_map(keys).map(str::to_owned));
        }
    }

    /// Is it the name or title of a field already?
    fn is_taken(&self, key: &str) -> bool {
        match self.fields.len() <= FEW_FIELDS {
            true => self.fields.iter().flat_map(keys).any(|known| known == key),
            false => self.taken.contains(key),
        }
    }

    /// The dtype with these fields.
    pub fn finish(self) -> Result<DType> {
        self.finish_with(None)
    }

    /// The dtype with these fields and optionally a larger itemsize than they need (the
    /// `itemsize` entry of the dict form).
    pub fn finish_with(self, itemsize: Option<&PyInt>) -> Result<DType> {
        let needed = align_up(self.size, self.alignment);
        if needed > MAX_INT {
            return Err(too_big());
        }
        if self.out_of_order {
            check_object_overlap(&self.fields)?;
        }
        let mut size = needed;
        if let Some(itemsize) = itemsize {
            let itemsize = c_int(itemsize)?;
            size = usize::try_from(itemsize).ok().filter(|&n| n >= needed).ok_or_else(|| {
                Error::value(format!(
                    "NumPy dtype descriptor requires {needed} bytes, cannot override to smaller \
                     itemsize of {itemsize}"
                ))
            })?;
            if self.align && !size.is_multiple_of(self.alignment) {
                bail!(
                    Value,
                    "NumPy dtype descriptor requires alignment of {} bytes, which is not \
                     divisible into the specified itemsize {itemsize}",
                    self.alignment
                );
            }
        }
        let holes = size != needed || (self.explicit_offsets && !is_gapless(&self.fields, size));
        let flags = ExtFlags { holes, ..ExtFlags::default() };
        new_struct(self.fields, size, self.alignment, self.align, flags)
    }
}

/// `PyArray_PyIntAsInt`
fn c_int(value: &PyInt) -> Result<i32> {
    let Some(value) = value.as_i64() else {
        bail!(Overflow, "Python int too large to convert to C long");
    };
    i32::try_from(value).map_err(|_| Error::value("integer won't fit into a C int"))
}

/// Does each field start where the one before ends, up to the end of the element
/// (`is_dtype_struct_simple_unaligned_layout`)?
fn is_gapless(fields: &[Field], itemsize: usize) -> bool {
    let mut end = 0;
    fields.iter().all(|f| {
        let ok = f.offset == end;
        end += f.dtype.itemsize();
        ok
    }) && end == itemsize
}

/// Fields with objects must not share bytes with others (`_validate_object_field_overlap`).
///
/// Goes through the fields from left to right. Where two of them start together, the shorter
/// one comes first, because an empty one overlaps with nothing that starts there.
fn check_object_overlap(fields: &[Field]) -> Result<()> {
    let mut spans: Vec<_> =
        fields.iter().map(|f| (f.offset, f.dtype.itemsize(), f.dtype.has_object())).collect();
    spans.sort_unstable();
    let (mut any_end, mut object_end) = (0, 0);
    for (start, size, has_object) in spans {
        if start < object_end || (has_object && start < any_end) {
            bail!(Type, "Cannot create a NumPy dtype with overlapping object fields");
        }
        any_end = any_end.max(start + size);
        if has_object {
            object_end = object_end.max(start + size);
        }
    }
    Ok(())
}

fn new_struct(
    fields: Vec<Field>,
    itemsize: usize,
    alignment: usize,
    aligned: bool,
    flags: ExtFlags,
) -> Result<DType> {
    let depth = depth_around(fields.iter().map(|f| &f.dtype));
    let kind = ExtKind::Struct { fields, aligned };
    let mut d = DType::void(itemsize).with_ext(|e| {
        *e = DTypeExt { kind, flags, depth, ..DTypeExt::default() };
    });
    d.alignment = alignment as u32;
    d.check_depth()?;
    Ok(d)
}

/// The second item of a tuple `(dtype, item)` that is to be converted to a dtype.
#[derive(Clone, Copy, Debug)]
pub enum TupleArg<'a> {
    Int(&'a PyInt),
    Ints(&'a [PyInt]),
    /// Anything that converts to a dtype.
    DType(&'a DType),
    /// Anything else.
    Invalid,
}

/// New byte order of [`DType::newbyteorder`].
enum Order {
    /// `=`
    Native,
    /// `<` or `>`, whichever is native.
    NativeByName,
    Swapped,
    Swap,
    Ignore,
}

impl DType {
    /// Structured dtype with explicit offsets. Checks what
    /// [`DType::struct_unchecked`] assumes.
    pub fn structured(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> Result<DType> {
        let mut taken = HashSet::new();
        for f in &fields {
            if !taken.insert(f.name.as_str()) {
                bail!(Value, "name already used as a name or title");
            }
        }
        for title in fields.iter().filter_map(|f| f.title.as_ref()?.as_str()) {
            if !taken.insert(title) {
                bail!(Value, "title already used as a name or title.");
            }
        }
        let needed = fields
            .iter()
            .try_fold(0, |n: usize, f| Some(n.max(f.offset.checked_add(f.dtype.itemsize())?)))
            .ok_or_else(too_big)?;
        if itemsize > MAX_INT || needed > MAX_INT {
            return Err(too_big());
        }
        if itemsize < needed {
            bail!(
                Value,
                "NumPy dtype descriptor requires {needed} bytes, cannot override to smaller \
                 itemsize of {itemsize}"
            );
        }
        if !alignment.is_power_of_two() || alignment > MAX_INT {
            bail!(Value, "alignment {alignment} of a dtype is not a power of two");
        }
        if aligned {
            for f in &fields {
                if !f.offset.is_multiple_of(f.dtype.alignment()) {
                    bail!(
                        Value,
                        "offset {} for NumPy dtype with fields is not divisible by the field \
                         alignment {} with align=True",
                        f.offset,
                        f.dtype.alignment()
                    );
                }
            }
            if !itemsize.is_multiple_of(alignment) {
                bail!(
                    Value,
                    "NumPy dtype descriptor requires alignment of {alignment} bytes, which is \
                     not divisible into the specified itemsize {itemsize}"
                );
            }
        }
        check_object_overlap(&fields)?;
        let holes = !aligned && !is_gapless(&fields, itemsize);
        let flags = ExtFlags { holes, ..ExtFlags::default() };
        new_struct(fields, itemsize, alignment, aligned, flags)
    }

    /// `np.dtype([(name, format[, shape]), ...], align=align)`: fields one after the other.
    /// Offsets in the specs are not used.
    pub fn from_list(fields: &[FieldSpec], align: bool) -> Result<DType> {
        let mut b = StructBuilder::new(align);
        for f in fields {
            b.push(&f.name, f.title.clone(), f.full_dtype()?)?;
        }
        b.finish()
    }

    /// `np.dtype({'names': .., 'formats': .., 'offsets': .., 'titles': .., 'itemsize': ..},
    /// align=align)`: fields anywhere in the element.
    pub fn from_dict(fields: &[FieldSpec], itemsize: Option<usize>, align: bool) -> Result<DType> {
        let given = fields.iter().filter(|f| f.offset.is_some()).count();
        if given != 0 && given != fields.len() {
            bail!(
                Value,
                "'names', 'formats', 'offsets', and 'titles' dict entries must have the same \
                 length"
            );
        }
        let int = |n: usize| PyInt::from(n);
        let mut b = StructBuilder::new(align);
        for f in fields {
            let offset = f.offset.map(int);
            b.push_at(&f.name, f.title.clone(), f.full_dtype()?, offset.as_ref())?;
        }
        b.finish_with(itemsize.map(int).as_ref())
    }

    /// `np.dtype({name: (format, offset[, title]), ...}, align=align)`: fields are sorted by
    /// offset. Entries whose key is their title are left out, as `dtype.fields` has them.
    /// All others need an offset.
    pub fn from_field_dict(fields: &[FieldSpec], align: bool) -> Result<DType> {
        let is_title =
            |f: &FieldSpec| f.title.as_ref().and_then(Title::as_str) == Some(f.name.as_str());
        let mut fields: Vec<FieldSpec> = fields.iter().filter(|f| !is_title(f)).cloned().collect();
        if fields.iter().any(|f| f.offset.is_none()) {
            bail!(Value, "entry not a 2- or 3- tuple");
        }
        fields.sort_by_key(|f| f.offset);
        DType::from_dict(&fields, None, align)
    }

    /// `np.dtype((dtype, item))`: a size for flexible dtypes without one, the shape of a
    /// subarray, or [another view](DType::with_view) of the same bytes.
    pub fn from_tuple(dtype: DType, item: TupleArg) -> Result<DType> {
        if let TupleArg::DType(view) = item
            && dtype.class().is_legacy()
            && view.class().is_legacy()
        {
            return dtype.with_view(view);
        }
        if dtype.lacks_size() {
            let unit = if dtype.num() == TypeNum::Unicode { 4 } else { 1 };
            let size = match item {
                TupleArg::Int(n) => n.as_i64().and_then(|n| usize::try_from(n).ok()),
                _ => None,
            };
            let Some(size) = size.filter(|&n| n <= MAX_INT / unit) else {
                bail!(Value, "invalid itemsize in generic type tuple");
            };
            // NumPy would give an empty subarray a size that is not its own.
            if size != 0 && dtype.is_structured() {
                bail!(Value, "invalid itemsize in generic type tuple");
            }
            return Ok(DType { itemsize: size * unit, ..dtype });
        }
        let dims = match item {
            TupleArg::Int(n) => std::slice::from_ref(n),
            TupleArg::Ints(dims) => dims,
            TupleArg::DType(_) | TupleArg::Invalid => &[],
        };
        let parsed: Option<Vec<i64>> = dims.iter().map(PyInt::as_i64).collect();
        let is_shape = matches!(item, TupleArg::Int(_) | TupleArg::Ints(_));
        let Some(dims) = parsed.filter(|d| is_shape && d.len() <= MAXDIMS) else {
            bail!(Value, "invalid shape in fixed-type tuple.");
        };
        let mut shape = Dims::new();
        for n in dims {
            let Ok(n) = usize::try_from(n) else {
                bail!(Value, "invalid shape in fixed-type tuple: dimension smaller then zero.");
            };
            if n > MAX_INT {
                bail!(
                    Value,
                    "invalid shape in fixed-type tuple: dimension does not fit into a C int."
                );
            }
            shape.push(n);
        }
        DType::subarray(dtype, &shape)
    }

    /// `np.dtype((self, view))`: this dtype with the fields of `view` on top
    /// (`_try_convert_from_inherit_tuple`).
    ///
    /// Both must have the same size, unless this one has none. Fields on top of anything but
    /// `void` give access to parts of the element and change nothing else.
    ///
    /// Two combinations that NumPy accepts are errors, because their elements would not be
    /// valid: `(str, fields)` where the size is not a multiple of four, and objects inside of
    /// strings, whose references nothing would release.
    pub fn with_view(&self, view: &DType) -> Result<DType> {
        let mut new = self.clone();
        if self.is_unsized() {
            new.itemsize = view.itemsize;
            let is_void = self.num == TypeNum::Void;
            if (view.has_fields() && view.has_object() && !is_void)
                || (self.num == TypeNum::Unicode && !view.itemsize.is_multiple_of(4))
            {
                bail!(Value, "invalid itemsize in generic type tuple");
            }
        } else if self.itemsize != view.itemsize {
            bail!(Value, "mismatch in size of old and new data-descriptor");
        } else if self.has_object() || view.has_object() {
            let object = |d: &DType| d.num == TypeNum::Object;
            let single = view.fields().is_some_and(|f| f.len() == 1 && object(&f[0].dtype));
            if !(object(self) && !self.has_fields() && single) {
                bail!(
                    Value,
                    "dtypes of the form (old_dtype, new_dtype) containing the object dtype are \
                     not supported"
                );
            }
        }
        if view.has_fields() && self.num == TypeNum::User {
            bail!(Value, "fields on top of user-defined dtypes are not supported");
        }
        Ok(new.with_ext(|e| {
            let is_void = self.num == TypeNum::Void;
            if view.has_fields() {
                e.kind = view.ext_kind().clone();
                e.depth = view.depth();
                e.flags.titles_dropped = view.ext_flags().titles_dropped;
            }
            // Properties of the layout belong to void dtypes only.
            if let ExtKind::Struct { aligned, .. } = &mut e.kind {
                *aligned = is_void && view.is_aligned_struct();
            }
            if is_void {
                e.flags = ExtFlags {
                    char_code: false,
                    explicit_order: false,
                    titles_dropped: e.flags.titles_dropped,
                    ..view.ext_flags()
                };
            }
            if view.metadata().is_some() {
                e.metadata = view.metadata().cloned();
            }
        }))
    }

    /// `dtype * n` (`descr_repeat`).
    pub fn repeat(&self, n: isize) -> Result<DType> {
        if n < 0 {
            bail!(Value, "Array length must be >= 0, not {n}");
        }
        DType::from_tuple(self.clone(), TupleArg::Int(&PyInt::from(n as i64)))
    }

    // --- attributes -----------------------------------------------------------

    /// `dtype.names`, or `None` for dtypes without fields.
    pub fn names(&self) -> Option<impl ExactSizeIterator<Item = &str>> {
        Some(self.fields()?.iter().map(|f| f.name.as_str()))
    }
    /// `len(dtype)`: number of fields. (`bool(dtype)` is true nevertheless.)
    pub fn len(&self) -> usize {
        self.fields().map_or(0, <[Field]>::len)
    }
    /// Are there no fields? Not to be confused with `bool(dtype)`, which is always true.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    /// `dtype.shape`: that of a subarray, else empty.
    pub fn shape(&self) -> &[usize] {
        self.subarray_parts().map_or(&[], |(_, shape)| shape)
    }
    /// `dtype.ndim`
    pub fn ndim(&self) -> usize {
        self.shape().len()
    }
    /// `dtype.isalignedstruct`: created with `align=True`? Subarrays of such dtypes count.
    pub fn is_aligned_struct(&self) -> bool {
        match self.innermost().ext_kind() {
            ExtKind::Struct { aligned, .. } => *aligned,
            _ => false,
        }
    }
    /// The attribute `dtype.isnative`, which does not look into subarrays. For decisions use
    /// [`DType::is_native`].
    pub fn isnative(&self) -> bool {
        match self.fields() {
            Some(fields) => fields.iter().all(|f| f.dtype.isnative()),
            None => !self.is_swapped(),
        }
    }
    /// `dtype.isbuiltin`: 1 for the dtypes behind the builtin type numbers, 2 for registered
    /// ones, 0 for all others.
    pub fn isbuiltin(&self) -> i32 {
        match self.class() {
            DTypeClass::User(u) => 2 * i32::from(u.get().is_legacy()),
            _ if self.num == TypeNum::VString || self.is_swapped() || self.ext().is_some() => 0,
            _ => i32::from(
                self.itemsize == self.num.itemsize() && self.dt_meta == DateTimeMeta::GENERIC,
            ),
        }
    }

    const NEEDS_INIT: u64 = 0x08;
    const NOT_TRIVIALLY_COPYABLE: u64 = 0x100;

    /// Does it leave out bytes on purpose, which an assignment must not change? They can be
    /// fields of the array of which this is a view.
    pub(crate) fn has_holes(&self) -> bool {
        self.flags() & Self::NOT_TRIVIALLY_COPYABLE != 0
    }

    /// `dtype.flags`: the bits of `NPY_ITEM_REFCOUNT` and its neighbours.
    pub fn flags(&self) -> u64 {
        const NEEDS_INIT: u64 = DType::NEEDS_INIT;
        const NEEDS_PYAPI: u64 = 0x10;
        const ALIGNED_STRUCT: u64 = 0x80;
        const NOT_TRIVIALLY_COPYABLE: u64 = DType::NOT_TRIVIALLY_COPYABLE;
        /// What structures inherit from their fields.
        const FROM_FIELDS: u64 = 0x01 | 0x02 | NEEDS_INIT | NEEDS_PYAPI | NOT_TRIVIALLY_COPYABLE;
        const OBJECT: u64 = 0x3f;
        const USE_GETITEM_SETITEM: u64 = 0x60;
        let d = self.innermost();
        match d.ext_kind() {
            _ if d.num == TypeNum::Object => OBJECT,
            _ if d.num == TypeNum::VString => 0x6b,
            ExtKind::Struct { fields, aligned } if d.num == TypeNum::Void => {
                let inherited = fields.iter().fold(NEEDS_PYAPI, |a, f| a | f.dtype.flags());
                let own = d.ext_flags();
                (inherited & FROM_FIELDS)
                    | if *aligned { ALIGNED_STRUCT } else { 0 }
                    | if own.holes { NOT_TRIVIALLY_COPYABLE } else { 0 }
                    | if own.hidden_refs { OBJECT & FROM_FIELDS } else { 0 }
                    | if own.hidden_init { NEEDS_INIT } else { 0 }
            }
            _ if d.num == TypeNum::Unicode => NEEDS_INIT,
            ExtKind::User { class, .. } if class.get().is_legacy() => {
                USE_GETITEM_SETITEM | NEEDS_PYAPI
            }
            ExtKind::User { .. } => USE_GETITEM_SETITEM,
            _ => 0,
        }
    }

    /// What the dtype stands for as an argument (`PyArray_ExtractDTypeAndDescriptor`): only
    /// its class if a size or unit is missing (`S`, `M8`), else the instance.
    pub fn to_type_arg(&self) -> TypeArg {
        let generic_time = self.num.is_datetime() && self.dt_meta.base == DateTimeUnit::Generic;
        if self.is_unsized() || generic_time {
            TypeArg::Class(self.class())
        } else {
            TypeArg::Instance(self.clone())
        }
    }

    // --- fields -----------------------------------------------------------------

    fn expect_fields(&self) -> Result<&[Field]> {
        self.fields().ok_or_else(|| err!(Key, "There are no fields in dtype {self}."))
    }

    /// The field behind `dtype[name]`; a string title works as well.
    pub fn get_field(&self, name: &str) -> Result<&Field> {
        self.expect_fields()?;
        self.field(name).ok_or_else(|| err!(Key, "Field named {} not found.", repr_str(name)))
    }

    /// The field behind `dtype[index]`; negative numbers count from the end.
    pub fn get_field_at(&self, index: isize) -> Result<&Field> {
        let fields = self.expect_fields()?;
        let i = if index < 0 { index.checked_add_unsigned(fields.len()) } else { Some(index) };
        i.and_then(|i| fields.get(usize::try_from(i).ok()?))
            .ok_or_else(|| Error::index(format!("Field index {index} out of range.")))
    }

    /// `dtype[[name, ...]]`: a view of some fields. They keep their places and the element
    /// its size (`arraydescr_field_subset_view`).
    pub fn select_fields<S: AsRef<str>>(&self, names: &[S]) -> Result<DType> {
        let fields = self.expect_fields()?;
        // As `field` finds them: names come before titles, and the first title counts.
        let mut by_key: HashMap<&str, &Field> =
            fields.iter().map(|f| (f.name.as_str(), f)).collect();
        if !self.ext_flags().titles_dropped {
            for f in fields {
                if let Some(title) = f.title.as_ref().and_then(Title::as_str) {
                    by_key.entry(title).or_insert(f);
                }
            }
        }
        let mut taken = HashSet::new();
        let mut selected = Vec::with_capacity(names.len());
        for name in names.iter().map(S::as_ref) {
            // The message of this error is the name alone.
            let field = *by_key.get(name).ok_or_else(|| err!(Key, "{name}"))?;
            let title = field.title.as_ref().and_then(Title::as_str);
            if title == Some(name) {
                bail!(Key, "cannot use field titles in multi-field index");
            }
            taken.extend(title);
            if !taken.insert(name) {
                bail!(Value, "duplicate field of name {}", repr_str(name));
            }
            selected.push(field.clone());
        }
        // The bytes of fields that were left out may still hold objects.
        let hidden = |f: &Field| f.dtype.has_object() && !taken.contains(f.name.as_str());
        let hidden_refs = self.ext_flags().hidden_refs || fields.iter().any(hidden);
        let hidden_init = self.flags() & DType::NEEDS_INIT != 0;
        let holes = self.has_holes() || !is_gapless(&selected, self.itemsize);
        let flags = ExtFlags { hidden_refs, hidden_init, holes, ..ExtFlags::default() };
        new_struct(selected, self.itemsize, 1, self.is_aligned_struct(), flags)
    }

    /// The dtype after `dtype.names = names`.
    pub fn with_names<S: AsRef<str>>(&self, names: &[S]) -> Result<DType> {
        let Some(fields) = self.fields() else {
            bail!(Value, "there are no fields defined");
        };
        if names.len() != fields.len() {
            bail!(
                Value,
                "must replace all names at once with a sequence of length {}",
                fields.len()
            );
        }
        let mut taken = HashSet::new();
        if !names.iter().all(|n| taken.insert(n.as_ref())) {
            bail!(Value, "Duplicate field names given.");
        }
        let mut names = names.iter();
        self.map_fields(|f| {
            let name = names.next().map_or(String::new(), |n| n.as_ref().to_owned());
            Ok(Field { name, ..f.clone() })
        })
    }

    /// Same dtype with every field replaced; sizes and offsets must stay as they are. As in
    /// NumPy the new fields cannot be found by title.
    fn map_fields(&self, mut change: impl FnMut(&Field) -> Result<Field>) -> Result<DType> {
        let fields = self.fields().unwrap_or_default();
        let fields: Vec<Field> = fields.iter().map(&mut change).collect::<Result<_>>()?;
        let titled = |f: &Field| f.title.as_ref().and_then(Title::as_str).is_some();
        let titles_dropped = fields.iter().any(titled);
        Ok(self.with_ext(|e| {
            if let ExtKind::Struct { fields: old, .. } = &mut e.kind {
                *old = fields;
            }
            e.flags.titles_dropped = titles_dropped;
        }))
    }

    // --- derived dtypes -----------------------------------------------------------

    /// `dtype.newbyteorder(order)`: only the first character counts (`S`wap, `<`/`L`ittle,
    /// `>`/`B`ig, `=`/`N`ative, `|`/`I`gnore). Applies to fields and subarrays, too.
    /// The native order given as `<` or by swapping twice
    /// [is remembered](ExtFlags::explicit_order).
    pub fn newbyteorder(&self, order: &str) -> Result<DType> {
        let little = cfg!(target_endian = "little");
        let set = |native| if native { Order::NativeByName } else { Order::Swapped };
        let order = match order.chars().next() {
            Some('>' | 'b' | 'B') => set(!little),
            Some('<' | 'l' | 'L') => set(little),
            Some('=' | 'n' | 'N') => Order::Native,
            Some('|' | 'i' | 'I') => Order::Ignore,
            Some('s' | 'S') => Order::Swap,
            _ => bail!(Value, "byteorder not recognized (got {})", repr_str(order)),
        };
        self.reordered(&order)
    }

    /// Same dtype with the native byte order given by its character.
    fn natively_ordered(&self) -> DType {
        if self.byteorder == ByteOrder::NotApplicable {
            return self.clone();
        }
        self.with_byteorder(ByteOrder::Native).with_ext(|e| e.flags.explicit_order = true)
    }

    fn reordered(&self, order: &Order) -> Result<DType> {
        self.check_depth()?;
        if !self.class().is_legacy() {
            bail!(Type, "Cannot use DescrNewByteOrder for this new style DTypes.");
        }
        let new = match order {
            Order::Ignore => self.clone(),
            Order::Native => self.with_byteorder(ByteOrder::Native),
            Order::Swap if self.is_swapped() => self.natively_ordered(),
            Order::NativeByName => self.natively_ordered(),
            Order::Swap | Order::Swapped => self.with_byteorder(ByteOrder::Swapped),
        };
        match self.subarray_parts() {
            Some((base, _)) => {
                let new_base = base.reordered(order)?;
                Ok(new.with_ext(|e| {
                    if let ExtKind::SubArray { base, .. } = &mut e.kind {
                        *base = new_base;
                    }
                }))
            }
            None if self.has_fields() => {
                new.map_fields(|f| Ok(Field { dtype: f.dtype.reordered(order)?, ..f.clone() }))
            }
            None => Ok(new),
        }
    }

    /// The canonical form of the dtype (`ensure_canonical`), which promotion returns: native
    /// byte order, and fields without other gaps than those `align=True` asks for.
    pub fn ensure_canonical(&self) -> Result<DType> {
        self.check_depth()?;
        if self.num != TypeNum::Void {
            // New style user dtypes decide themselves; none of them has a byte order.
            return if self.is_swapped() {
                self.reordered(&Order::Native)
            } else {
                Ok(self.clone())
            };
        }
        if let Some((base, _)) = self.subarray_parts() {
            let new_base = base.ensure_canonical()?;
            let mut new = self.with_ext(|e| {
                if let ExtKind::SubArray { base, .. } = &mut e.kind {
                    *base = new_base.clone();
                }
            });
            // Fields may have moved closer. (NumPy keeps the old size, which then does not
            // match the base.)
            let count: usize = self.shape().iter().product();
            new.itemsize = new_base.itemsize.checked_mul(count).ok_or_else(too_big)?;
            return Ok(new);
        }
        let Some(fields) = self.fields() else {
            return Ok(self.clone());
        };
        let mut b = StructBuilder::new(self.is_aligned_struct());
        for f in fields {
            b.append(f.name.clone(), f.title.clone(), f.dtype.ensure_canonical()?)?;
        }
        let new = b.finish()?;
        Ok(DType { itemsize: new.itemsize, alignment: new.alignment, ..self.clone() }.with_ext(
            |e| {
                e.kind = new.ext_kind().clone();
                e.depth = new.depth();
                e.flags = new.ext_flags();
            },
        ))
    }

    /// `numpy.lib.recfunctions.repack_fields` for dtypes: the same fields without gaps, or
    /// with those `align` asks for. `recurse` treats nested structures the same way.
    /// Keeps the scalar type, but not metadata. Dtypes without fields are returned as is.
    pub fn repack_fields(&self, align: bool, recurse: bool) -> Result<DType> {
        let Some(fields) = self.fields() else {
            return Ok(self.clone());
        };
        let mut b = StructBuilder::new(align);
        for f in fields {
            let dtype = if recurse { f.dtype.repack_fields(align, true)? } else { f.dtype.clone() };
            b.push(&f.name, f.title.clone(), dtype)?;
        }
        let scalar = DType::builtin(self.num).with_scalar_type(self.scalar_type().cloned());
        scalar.with_view(&b.finish()?)
    }

    /// `np.dtype((np.record, dtype))`: elements become `numpy.record`s.
    pub fn to_record(&self) -> Result<DType> {
        DType::VOID0.with_scalar_type(Some(ScalarType::Record)).with_view(self)
    }

    /// Structured dtype of a ctypes structure with `_pack_ = pack`
    /// (`_from_ctypes_structure`): every field is aligned to its alignment or to `pack`,
    /// whichever is less. `itemsize` is `ctypes.sizeof` of the structure.
    pub fn from_packed_ctypes(fields: &[FieldSpec], pack: usize, itemsize: usize) -> Result<DType> {
        let mut fields = fields.to_vec();
        let mut end = 0usize;
        for f in &mut fields {
            let dtype = f.full_dtype()?;
            let offset = align_up(end, pack.min(dtype.alignment()));
            f.offset = Some(offset);
            end = offset.checked_add(dtype.itemsize()).ok_or_else(too_big)?;
        }
        DType::from_dict(&fields, Some(itemsize), false)
    }
}
