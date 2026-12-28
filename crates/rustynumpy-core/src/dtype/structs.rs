//! Structured dtypes: building them from the specifications that `numpy.dtype`
//! accepts, their canonical layout, and views of some of their fields.
//!
//! Ported from `multiarray/descriptor.c` (`_convert_from_array_descr`,
//! `_convert_from_list`, `_convert_from_dict`, `_try_convert_from_inherit_tuple`,
//! `arraydescr_field_subset_view`, `arraydescr_names_set`) and from
//! `void_ensure_canonical` in `multiarray/dtypemeta.c`.

use super::{
    ByteOrder, DType, Descr, Detail, Field, HostSlot, ItemFlags, Nested, Title, TitleKey, TypeNum,
    find_field,
};
use crate::error::{Error, Result};
use rnp_format::pyrepr::repr_str;
use std::collections::HashSet;
use std::sync::Arc;

/// Sizes and offsets are C `int`s in NumPy. Where its arithmetic would overflow,
/// and give a dtype whose fields lie outside of it, this is raised instead.
fn too_large() -> Error {
    Error::value("dtype size in bytes must fit into a C int.")
}

pub(super) fn checked_size(size: usize) -> Result<usize> {
    if size > i32::MAX as usize {
        Err(too_large())
    } else {
        Ok(size)
    }
}

/// Where a field ends.
fn field_end(offset: usize, dtype: &DType) -> Result<usize> {
    offset.checked_add(dtype.itemsize()).ok_or_else(too_large)
}

/// The size of fields one after the other, given by their sizes and alignments.
pub(super) fn packed_size(fields: impl Iterator<Item = (usize, usize)>) -> Option<usize> {
    let (mut end, mut max_align) = (0usize, 1);
    for (size, alignment) in fields {
        max_align = max_align.max(alignment);
        end = end.checked_next_multiple_of(alignment)?.checked_add(size)?;
    }
    end.checked_next_multiple_of(max_align)
}

/// Whether the fields follow each other without gaps and fill the item
/// (`is_dtype_struct_simple_unaligned_layout`).
fn is_simple_layout(fields: &[Field], itemsize: usize) -> bool {
    let end = fields.iter().try_fold(0, |end, field| {
        (field.offset == end).then(|| end + field.dtype.itemsize())
    });
    end == Some(itemsize)
}

/// Whether offsets and size are what `align=True` computes on its own.
fn is_aligned_layout(fields: &[Field], itemsize: usize) -> bool {
    let mut max_align = 1;
    let end = fields.iter().try_fold(0usize, |end, field| {
        let align = field.dtype.alignment().max(1);
        max_align = max_align.max(align);
        (field.offset == end.next_multiple_of(align)).then(|| field.offset + field.dtype.itemsize())
    });
    end.map(|end| end.next_multiple_of(max_align)) == Some(itemsize)
}

/// Whether a list of names and formats, with `align=True` if `aligned`, gives the
/// layout (`_is_packed` in `_core/_dtype.py`).
pub(super) fn is_default_layout(fields: &[Field], itemsize: usize, aligned: bool) -> bool {
    if aligned {
        is_aligned_layout(fields, itemsize)
    } else {
        is_simple_layout(fields, itemsize)
    }
}

/// Builds a structured dtype one field at a time, in the order in which NumPy
/// looks at a specification, so that the first of several errors is the same.
///
/// Three kinds of specifications have their own methods for adding a field:
/// [`push`](Self::push) for lists of tuples, [`push_unnamed`](Self::push_unnamed)
/// for comma separated formats, and [`place`](Self::place) for dictionaries.
pub struct StructBuilder {
    fields: Vec<Field>,
    /// The keys of `dtype.fields`: names, and titles that are strings.
    keys: HashSet<Arc<str>>,
    align: bool,
    max_align: usize,
    end: usize,
    explicit_offsets: bool,
    out_of_order: bool,
}

impl StructBuilder {
    /// Starts a dtype without fields. With `align`, fields are padded the way a C
    /// compiler does it.
    pub fn new(align: bool) -> StructBuilder {
        StructBuilder {
            fields: Vec::new(),
            keys: HashSet::new(),
            align,
            max_align: 1,
            end: 0,
            explicit_offsets: false,
            out_of_order: false,
        }
    }

    /// The name of the next field of a list: an empty one stands for the title,
    /// or for `f0`, `f1` and so on without a title. NumPy finds this out before it
    /// looks at the field's dtype.
    pub fn next_name(&self, name: &str, title: Option<&Title>) -> Result<Arc<str>> {
        if !name.is_empty() {
            return Ok(name.into());
        }
        match title {
            None => Ok(format!("f{}", self.fields.len()).into()),
            Some(Title::Str(title)) if !title.is_empty() => Ok(title.clone()),
            Some(_) => Err(Error::type_("Field titles must be non-empty strings")),
        }
    }

    /// Adds an item of a list such as `[('x', 'f4'), (('title', 'y'), 'i4')]`.
    /// `name` is what [`next_name`](Self::next_name) gave.
    pub fn push(&mut self, name: Arc<str>, title: Option<Title>, dtype: DType) -> Result<()> {
        if dtype.num() == TypeNum::VString {
            return Err(Error::type_(
                "StringDType is not currently supported for structured dtype fields.",
            ));
        }
        let title_key = string_title(&title);
        if self.keys.contains(&name) || title_key.as_ref().is_some_and(|t| self.keys.contains(t)) {
            return Err(Error::value(format!(
                "field {} occurs more than once",
                repr_str(&name)
            )));
        }
        self.append(name, title, dtype)
    }

    /// Adds an item of a list of formats, which gets the name `f0`, `f1` and so on.
    pub fn push_unnamed(&mut self, dtype: DType) -> Result<()> {
        self.append(format!("f{}", self.fields.len()).into(), None, dtype)
    }

    fn append(&mut self, name: Arc<str>, title: Option<Title>, dtype: DType) -> Result<()> {
        let offset = self.next_offset(&dtype)?;
        let end = checked_size(field_end(offset, &dtype)?)?;
        self.insert(name, title, dtype, offset)?;
        self.end = end;
        Ok(())
    }

    /// Adds a field given by the entries of a dictionary, with an offset if there
    /// is an `'offsets'` entry. `name` is called after the offset was checked: it
    /// raises "field names must be strings" as needed.
    pub fn place(
        &mut self,
        title: Option<Title>,
        dtype: DType,
        offset: Option<isize>,
        name: impl FnOnce() -> Result<Arc<str>>,
    ) -> Result<()> {
        let offset = match offset {
            None => {
                let offset = self.next_offset(&dtype)?;
                self.end = field_end(offset, &dtype)?;
                offset
            }
            Some(given) => {
                self.explicit_offsets = true;
                let offset = usize::try_from(given)
                    .map_err(|_| Error::value(format!("offset {given} cannot be negative")))?;
                self.out_of_order |= offset < self.end;
                let alignment = dtype.alignment().max(1);
                if self.align {
                    self.max_align = self.max_align.max(alignment);
                    if offset % alignment != 0 {
                        return Err(Error::value(format!(
                            "offset {offset} for NumPy dtype with fields is not divisible by the \
                             field alignment {alignment} with align=True"
                        )));
                    }
                }
                self.end = self.end.max(field_end(offset, &dtype)?);
                offset
            }
        };
        let name = name()?;
        if self.keys.contains(&name) {
            return Err(Error::value("name already used as a name or title"));
        }
        self.insert(name, title, dtype, offset)
    }

    /// Where a field goes that follows the ones before.
    fn next_offset(&mut self, dtype: &DType) -> Result<usize> {
        if !self.align {
            return Ok(self.end);
        }
        let alignment = dtype.alignment().max(1);
        self.max_align = self.max_align.max(alignment);
        self.end
            .checked_next_multiple_of(alignment)
            .ok_or_else(too_large)
    }

    fn insert(
        &mut self,
        name: Arc<str>,
        title: Option<Title>,
        dtype: DType,
        offset: usize,
    ) -> Result<()> {
        self.keys.insert(name.clone());
        let mut title_key = TitleKey::None;
        if let Some(title) = string_title(&title) {
            if !self.keys.insert(title) {
                return Err(Error::value("title already used as a name or title."));
            }
            title_key = TitleKey::Last;
        }
        self.fields.push(Field {
            name,
            dtype,
            offset,
            title,
            title_key,
        });
        Ok(())
    }

    /// The finished dtype.
    pub fn finish(self) -> Result<DType> {
        self.finish_with(|| Ok(None))
    }

    /// The finished dtype, whose size is maybe given by the `'itemsize'` entry of a
    /// dictionary. NumPy looks at this entry in the end.
    pub fn finish_with(self, itemsize: impl FnOnce() -> Result<Option<isize>>) -> Result<DType> {
        let mut flags = inherited_flags(&self.fields);
        if self.out_of_order && flags.contains(ItemFlags::REFCOUNT) {
            check_object_overlap(&self.fields)?;
        }
        flags.set(ItemFlags::ALIGNED_STRUCT, self.align);
        // Dictionary fields can have valid individual offsets but a total
        // larger than a C int. NumPy converts an explicit itemsize first.
        // Keep the computed extent checked and never publish a wrapped size.
        let requested = itemsize()?;
        let end = checked_size(
            self.end
                .checked_next_multiple_of(self.max_align)
                .ok_or_else(too_large)?,
        )?;
        let mut size = end;
        if let Some(itemsize) = requested {
            size = usize::try_from(itemsize)
                .ok()
                .filter(|&size| size >= end)
                .ok_or_else(|| {
                    Error::value(format!(
                        "NumPy dtype descriptor requires {end} bytes, cannot override to smaller \
                     itemsize of {itemsize}"
                    ))
                })?;
            if self.align && size % self.max_align != 0 {
                return Err(Error::value(format!(
                    "NumPy dtype descriptor requires alignment of {} bytes, which is not divisible \
                     into the specified itemsize {itemsize}",
                    self.max_align
                )));
            }
            checked_size(size)?;
        }
        // Holes that were asked for may hide something that must not be
        // overwritten; padding from alignment does not.
        if size != end || self.explicit_offsets && !is_simple_layout(&self.fields, size) {
            flags |= ItemFlags::NOT_TRIVIALLY_COPYABLE;
        }
        DType::with_layout(self.fields, size, self.max_align, flags).checked()
    }
}

fn outside() -> Error {
    Error::value("a field reaches beyond the end of the dtype")
}

fn unsupported_union() -> Error {
    Error::value(
        "dtypes of the form (old_dtype, new_dtype) containing the object dtype are not supported",
    )
}

/// Where NumPy inserts the title of a field that it copies: every title is a key then.
fn any_title(field: &Field) -> TitleKey {
    match field.title {
        Some(_) => TitleKey::First,
        None => TitleKey::None,
    }
}

/// Whether an element has room for all fields.
pub(super) fn are_inside(fields: &[Field], itemsize: usize) -> bool {
    fields.iter().all(|field| {
        let end = field.offset.checked_add(field.dtype.itemsize());
        end.is_some_and(|end| end <= itemsize)
    })
}

fn string_title(title: &Option<Title>) -> Option<Arc<str>> {
    match title {
        Some(Title::Str(title)) => Some(title.clone()),
        _ => None,
    }
}

/// The flags a structured dtype has because of its fields. NumPy always asks for
/// the Python API, as the access to single fields goes through it.
fn inherited_flags(fields: &[Field]) -> ItemFlags {
    fields.iter().fold(ItemFlags::NEEDS_PYAPI, |flags, field| {
        flags | field.dtype.flags() & ItemFlags::FROM_FIELDS
    })
}

/// `_validate_object_field_overlap`
fn check_object_overlap(fields: &[Field]) -> Result<()> {
    let range = |field: &Field| field.offset..field.offset + field.dtype.itemsize();
    let overlaps = fields
        .iter()
        .enumerate()
        .filter(|(_, field)| field.dtype.has_refs())
        .any(|(i, a)| {
            fields.iter().enumerate().any(|(j, b)| {
                let (a, b) = (range(a), range(b));
                i != j && a.start < b.end && b.start < a.end
            })
        });
    if overlaps {
        return Err(Error::type_(
            "Cannot create a NumPy dtype with overlapping object fields",
        ));
    }
    Ok(())
}

impl DType {
    /// Lays fields out one after another, optionally with C struct padding.
    pub fn structured<N: Into<Arc<str>>>(
        fields: impl IntoIterator<Item = (N, DType)>,
        align: bool,
    ) -> Result<DType> {
        let mut builder = StructBuilder::new(align);
        for (name, dtype) in fields {
            builder.push(name.into(), None, dtype)?;
        }
        builder.finish()
    }

    /// A structured dtype with explicit layout. The names must be unique.
    ///
    /// # Panics
    /// If a field reaches beyond the end of the element, or if the dtype is nested too deeply.
    pub fn structured_at(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        aligned: bool,
    ) -> DType {
        assert!(
            are_inside(&fields, itemsize),
            "a field reaches beyond the end"
        );
        let mut flags = inherited_flags(&fields);
        flags.set(ItemFlags::ALIGNED_STRUCT, aligned);
        if !is_simple_layout(&fields, itemsize) && !is_default_layout(&fields, itemsize, aligned) {
            flags |= ItemFlags::NOT_TRIVIALLY_COPYABLE;
        }
        let dtype = DType::with_layout(fields, itemsize, alignment, flags).checked();
        dtype.unwrap_or_else(|error| panic!("{error}"))
    }

    /// A structured dtype from its parts, as they are found in a pickle for
    /// example. Fails if a field reaches beyond the item. That there are references is known
    /// without the flags.
    pub fn from_layout(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        flags: ItemFlags,
    ) -> Result<DType> {
        checked_size(itemsize)?;
        if !are_inside(&fields, itemsize) {
            return Err(outside());
        }
        let kept = ItemFlags::REFCOUNT | ItemFlags::NEEDS_INIT | ItemFlags::LIST_PICKLE;
        let references = inherited_flags(&fields) & kept;
        if references.contains(ItemFlags::REFCOUNT) {
            check_object_overlap(&fields)?;
        }
        DType::with_layout(fields, itemsize, alignment.max(1), flags | references).checked()
    }

    fn with_layout(
        fields: Vec<Field>,
        itemsize: usize,
        alignment: usize,
        flags: ItemFlags,
    ) -> DType {
        DType::from_descr(Descr {
            num: TypeNum::Void,
            byteorder: ByteOrder::NotApplicable,
            flags,
            itemsize,
            alignment,
            detail: Detail::Struct {
                fields: fields.into_boxed_slice(),
            },
            union_fields: None,
            ext: None,
            host: HostSlot::default(),
            nested: Nested::default(),
            is_builtin: false,
        })
    }

    /// Whether the fields follow each other without gaps and fill the item, so
    /// that a list of names and formats describes the dtype.
    pub fn is_packed(&self) -> bool {
        self.fields()
            .is_some_and(|fields| is_simple_layout(fields, self.itemsize()))
    }

    /// The layout without unnecessary space, with canonical fields. Always a new
    /// instance, like in NumPy.
    pub(super) fn canonical_struct(&self, fields: &[Field]) -> DType {
        let aligned = self.flags().contains(ItemFlags::ALIGNED_STRUCT);
        let mut flags = self.flags().without(ItemFlags::FROM_FIELDS) | ItemFlags::NEEDS_PYAPI;
        let mut end = 0usize;
        let mut max_align = 1;
        let fields = fields
            .iter()
            .map(|field| {
                let dtype = field.dtype.to_native();
                flags |= dtype.flags() & ItemFlags::FROM_FIELDS;
                if aligned {
                    let alignment = dtype.alignment().max(1);
                    end = end.next_multiple_of(alignment);
                    max_align = max_align.max(alignment);
                }
                let offset = end;
                end += dtype.itemsize();
                Field {
                    dtype,
                    offset,
                    title_key: any_title(field),
                    ..field.clone()
                }
            })
            .collect();
        let mut descr = self.to_descr();
        descr.flags = flags;
        descr.itemsize = end.next_multiple_of(max_align);
        descr.alignment = max_align;
        descr.detail = Detail::Struct { fields };
        DType::from_descr(descr)
    }

    /// `dtype[['a', 'c']]`: the same items with only the given fields
    /// (`arraydescr_field_subset_view`).
    pub fn select_fields<S: AsRef<str>>(&self, names: &[S]) -> Result<DType> {
        let all = self.any_fields().unwrap_or_default();
        let mut fields: Vec<Field> = Vec::with_capacity(names.len());
        for name in names {
            let name = name.as_ref();
            let field = find_field(all, name).ok_or_else(|| Error::key(name.to_string()))?;
            if string_title(&field.title).is_some_and(|title| *title == *name) {
                return Err(Error::key("cannot use field titles in multi-field index"));
            }
            if fields.iter().any(|f| *f.name == *name) {
                return Err(Error::value(format!(
                    "duplicate field of name {}",
                    repr_str(name)
                )));
            }
            fields.push(Field {
                title_key: any_title(field),
                ..field.clone()
            });
        }
        let mut flags = self.flags();
        if !is_simple_layout(&fields, self.itemsize()) {
            flags |= ItemFlags::NOT_TRIVIALLY_COPYABLE;
        }
        Ok(DType::with_layout(fields, self.itemsize(), 1, flags))
    }

    /// `np.dtype((self, other))`: this type with the size of `other` if it has none
    /// itself, and with the fields of `other`. `np.dtype(('i4', [('lo', 'i2'),
    /// ('hi', 'i2')]))` is an integer whose halves are accessible by name.
    ///
    /// If `other` carries metadata, the host has to copy it.
    pub fn with_fields_of(&self, other: &DType) -> Result<DType> {
        let mut descr = self.to_descr();
        let is_void = self.num() == TypeNum::Void;
        if self.is_unsized() {
            // Raw bytes become a struct, which can have references. Text cannot, but does not care
            // if there is no field for them. NumPy goes on in any case.
            if other.has_refs() && is_void != other.any_fields().is_some() {
                return Err(unsupported_union());
            }
            if !other.itemsize().is_multiple_of(self.unit()) {
                return Err(Error::value(format!(
                    "Unicode strings cannot have {} bytes, since each character has 4",
                    other.itemsize()
                )));
            }
            descr.itemsize = other.itemsize();
        } else if self.itemsize() != other.itemsize() {
            return Err(Error::value(
                "mismatch in size of old and new data-descriptor",
            ));
        } else if self.has_refs() || other.has_refs() {
            self.check_named_object(other.any_fields().unwrap_or_default())?;
        }
        // The other types ignore their fields except for giving access to them.
        if let Some(fields) = other.any_fields() {
            let fields = fields.into();
            if is_void && !self.has_subarray() {
                descr.detail = Detail::Struct { fields };
            } else {
                descr.union_fields = Some(fields);
            }
        }
        if is_void {
            descr.flags = other.flags();
        }
        DType::from_descr(descr).checked()
    }

    /// This dtype with the given fields to access its parts. It must not be a structured one.
    pub fn with_union_fields(&self, fields: &[Field]) -> Result<DType> {
        debug_assert!(!self.has_fields());
        if !are_inside(fields, self.itemsize()) {
            return Err(outside());
        }
        if self.has_refs() || fields.iter().any(|field| field.dtype.has_refs()) {
            self.check_named_object(fields)?;
        }
        let mut descr = self.to_descr();
        descr.union_fields = Some(fields.into());
        DType::from_descr(descr).checked()
    }

    /// `_validate_union_object_dtype`: references must not be accessible as
    /// anything else. The exception is `('O', [('name', 'O')])`, which has been
    /// used to give object arrays a field.
    fn check_named_object(&self, fields: &[Field]) -> Result<()> {
        let is_object = self.num().is_object() && self.any_fields().is_none();
        match fields {
            [field] if is_object && field.dtype.num().is_object() => Ok(()),
            _ => Err(unsupported_union()),
        }
    }

    /// The dtype after `dtype.names = names`. The fields are no longer found by their
    /// titles.
    pub fn with_field_names(&self, names: &[Arc<str>]) -> Result<DType> {
        let fields = self
            .any_fields()
            .ok_or_else(|| Error::value("there are no fields defined"))?;
        if fields.len() != names.len() {
            return Err(Error::value(format!(
                "must replace all names at once with a sequence of length {}",
                fields.len()
            )));
        }
        let mut keys = HashSet::new();
        if !names.iter().all(|name| keys.insert(name)) {
            return Err(Error::value("Duplicate field names given."));
        }
        let fields = fields.iter().zip(names).map(|(field, name)| Field {
            name: name.clone(),
            title_key: TitleKey::None,
            ..field.clone()
        });
        let fields = fields.collect();
        let mut descr = self.to_descr();
        if self.has_fields() {
            descr.detail = Detail::Struct { fields };
        } else {
            descr.union_fields = Some(fields);
        }
        Ok(DType::from_descr(descr))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrderChange, MAX_LEVELS};
    use crate::error::ErrorKind;

    fn dt(text: &str) -> DType {
        DType::parse(text).unwrap()
    }

    /// `(flags, alignment, itemsize)`
    fn layout(dtype: &DType) -> (u64, usize, usize) {
        (dtype.flags().0, dtype.alignment(), dtype.itemsize())
    }

    fn list(fields: &[(&str, &str)], align: bool) -> DType {
        DType::structured(
            fields.iter().map(|&(name, format)| (name, dt(format))),
            align,
        )
        .unwrap()
    }

    fn dict(fields: &[(&str, &str, isize)], align: bool, itemsize: Option<isize>) -> Result<DType> {
        let mut builder = StructBuilder::new(align);
        for &(name, format, offset) in fields {
            builder.place(None, dt(format), Some(offset), || Ok(name.into()))?;
        }
        builder.finish_with(|| Ok(itemsize))
    }

    #[test]
    fn flags_and_layout() {
        // np.dtype(...).flags, .alignment, .itemsize
        assert_eq!(
            layout(&list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], false)),
            (16, 1, 11)
        );
        assert_eq!(
            layout(&list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], true)),
            (144, 8, 24)
        );
        assert_eq!(
            layout(&list(&[("a", "i4"), ("b", "O")], false)),
            (27, 1, 12)
        );
        assert_eq!(layout(&list(&[], false)), (16, 1, 0));
        assert_eq!(
            layout(&dict(&[("a", "i4", 0), ("b", "i4", 4)], false, None).unwrap()),
            (16, 1, 8)
        );
        assert_eq!(
            layout(&dict(&[("a", "i2", 0), ("b", "i4", 4)], false, None).unwrap()),
            (272, 1, 8)
        );
        assert_eq!(
            layout(&dict(&[("a", "i4", 4), ("b", "i4", 0)], false, None).unwrap()),
            (272, 1, 8)
        );
        assert_eq!(
            layout(&dict(&[("a", "i4", 0)], false, Some(8)).unwrap()),
            (272, 1, 8)
        );
        assert_eq!(layout(&dict(&[], false, Some(8)).unwrap()), (272, 1, 8));
        assert_eq!(
            layout(&dict(&[("a", "i1", 0), ("b", "i4", 4)], true, None).unwrap()),
            (400, 4, 8)
        );
        let aligned = list(&[("a", "i1"), ("b", "i4")], true);
        let nested = DType::structured([("x", dt("i1")), ("y", aligned)], false).unwrap();
        assert_eq!(layout(&nested), (16, 1, 9));
    }

    #[test]
    fn given_layouts_get_the_same_flags() {
        for (given, aligned) in [
            (list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], false), false),
            (list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], true), true),
            (
                dict(&[("a", "i4", 4), ("b", "i4", 0)], false, None).unwrap(),
                false,
            ),
        ] {
            let fields = given.fields().unwrap().to_vec();
            let made = DType::structured_at(fields, given.itemsize(), given.alignment(), aligned);
            assert_eq!(layout(&made), layout(&given));
        }
    }

    #[test]
    fn errors() {
        let message = |r: Result<DType>| r.unwrap_err().message().to_string();
        let mut builder = StructBuilder::new(false);
        let title = |t: &str| Some(Title::Str(t.into()));
        builder.push("a'b".into(), title("t"), dt("i4")).unwrap();
        let error = |r: Result<()>| r.unwrap_err().message().to_string();
        assert_eq!(
            error(builder.push("a'b".into(), None, dt("i4"))),
            "field \"a'b\" occurs more than once"
        );
        assert_eq!(
            error(builder.push("c".into(), title("t"), dt("i4"))),
            "field 'c' occurs more than once"
        );
        assert_eq!(
            error(StructBuilder::new(false).push("a".into(), title("a"), dt("i4"))),
            "title already used as a name or title."
        );
        assert_eq!(
            error(builder.push("s".into(), None, dt("T"))),
            "StringDType is not currently supported for structured dtype fields."
        );
        assert_eq!(&*builder.next_name("", None).unwrap(), "f1");
        assert_eq!(&*builder.next_name("", title("x").as_ref()).unwrap(), "x");
        assert_eq!(
            builder
                .next_name("", title("").as_ref())
                .unwrap_err()
                .message(),
            "Field titles must be non-empty strings"
        );
        assert_eq!(
            message(dict(&[("a", "i4", -1)], false, None)),
            "offset -1 cannot be negative"
        );
        assert_eq!(
            message(dict(&[("a", "i4", 0), ("a", "i4", 4)], false, None)),
            "name already used as a name or title"
        );
        assert_eq!(
            message(dict(&[("a", "i4", 0), ("b", "i4", 5)], true, None)),
            "offset 5 for NumPy dtype with fields is not divisible by the field alignment 4 with align=True"
        );
        assert_eq!(
            message(dict(&[("a", "O", 0), ("b", "O", 4)], false, None)),
            "Cannot create a NumPy dtype with overlapping object fields"
        );
        assert_eq!(
            message(dict(&[("a", "i4", 0), ("b", "i4", 4)], false, Some(2))),
            "NumPy dtype descriptor requires 8 bytes, cannot override to smaller itemsize of 2"
        );
        assert_eq!(
            message(dict(&[("a", "i4", 0), ("b", "i4", 4)], true, Some(10))),
            "NumPy dtype descriptor requires alignment of 4 bytes, which is not divisible into the \
             specified itemsize 10"
        );
        assert_eq!(
            message(dict(&[("a", "i4", i32::MAX as isize)], false, None)),
            "dtype size in bytes must fit into a C int."
        );
    }

    #[test]
    fn oversized_dictionary_extent() {
        for offset in [Some(i32::MAX as isize), None] {
            let mut fields = StructBuilder::new(false);
            fields
                .place(None, dt("V2147483647"), Some(0), || Ok("x".into()))
                .unwrap();
            fields
                .place(None, dt("V2147483647"), offset, || Ok("y".into()))
                .unwrap();
            let err = fields
                .finish_with(|| Err(Error::value("invalid itemsize")))
                .unwrap_err();
            assert_eq!(err.message(), "invalid itemsize");
        }
        let fields = &[
            ("x", "V2147483647", 0),
            ("y", "V2147483647", i32::MAX as isize),
        ];
        for size in [None, Some(1), Some(i32::MAX as isize)] {
            assert_eq!(
                dict(fields, false, size).unwrap_err().message(),
                "dtype size in bytes must fit into a C int."
            );
        }
    }

    #[test]
    fn canonical_layout() {
        let padded = dict(&[("a", ">i2", 0), ("b", "i4", 4)], false, Some(16)).unwrap();
        let canonical = padded.to_native();
        assert_eq!(layout(&canonical), (16, 1, 6));
        assert_eq!(canonical.to_string(), "[('a', '<i2'), ('b', '<i4')]");
        let aligned = dict(&[("a", "i2", 0), ("b", ">f8", 16)], true, Some(48))
            .unwrap()
            .to_native();
        assert_eq!(layout(&aligned), (144, 8, 16));
        assert_eq!(aligned.field("b").unwrap().offset, 8);
        // Never the same instance, and inside a sub-array too.
        assert!(!canonical.to_native().ptr_eq(&canonical));
        let block = DType::subarray(padded, &[2]).unwrap().to_native();
        assert_eq!(layout(&block), (16, 1, 12));
    }

    #[test]
    fn subsets_and_renaming() {
        let full = list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], true);
        assert_eq!(
            layout(&full.select_fields(&["a", "c"]).unwrap()),
            (400, 1, 24)
        );
        let packed = list(&[("a", "i1"), ("b", "f8"), ("c", "i2")], false);
        assert_eq!(
            layout(&packed.select_fields(&["a", "b", "c"]).unwrap()),
            (16, 1, 11)
        );
        assert_eq!(full.select_fields(&["z"]).unwrap_err().message(), "z");
        assert_eq!(
            full.select_fields(&["a", "a"]).unwrap_err().message(),
            "duplicate field of name 'a'"
        );
        let names: Vec<Arc<str>> = vec!["x".into(), "y".into(), "x".into()];
        assert_eq!(
            full.with_field_names(&names).unwrap_err().message(),
            "Duplicate field names given."
        );
        assert_eq!(
            &*full
                .with_field_names(&["x", "y", "z"].map(Into::into))
                .unwrap()
                .fields()
                .unwrap()[2]
                .name,
            "z"
        );
    }

    #[test]
    fn unions() {
        let halves = list(&[("a", "i2"), ("b", "i2")], false);
        let union = dt("i4").with_fields_of(&halves).unwrap();
        assert_eq!(
            (
                union.num(),
                union.flags().0,
                union.any_fields().unwrap()[1].offset
            ),
            (TypeNum::INT32, 0, 2)
        );
        assert_eq!(union, dt("i4"));
        assert_eq!(
            format!("{:?}", union.new_byteorder(ByteOrderChange::Swap)),
            "dtype((numpy.int32, [('a', '>i2'), ('b', '>i2')]))"
        );
        assert!(!union.has_fields());
        let times = dt("M8[s]").with_fields_of(&list(&[("n", "i8")], false));
        assert_eq!(times.unwrap().datetime_meta(), dt("M8[s]").datetime_meta());
        assert_eq!(dt("V").with_fields_of(&halves).unwrap(), halves);
        assert_eq!(dt("S").with_fields_of(&dt("i4")).unwrap(), dt("S4"));
        let empty = dt("S").with_fields_of(&list(&[], false)).unwrap();
        assert!(dt("S").is_unsized() && !empty.is_unsized());
        let object = list(&[("n", "O")], false);
        assert!(dt("O").with_fields_of(&object).is_ok());
        assert_eq!(
            dt("i8").with_fields_of(&object).unwrap_err().message(),
            "dtypes of the form (old_dtype, new_dtype) containing the object dtype are not supported"
        );
        assert_eq!(
            dt("i8").with_fields_of(&halves).unwrap_err().message(),
            "mismatch in size of old and new data-descriptor"
        );
    }

    #[test]
    fn nesting_has_a_limit() {
        let in_struct = |dtype| DType::structured([("a", dtype)], false);
        let in_block = |dtype| DType::block(dtype, &[1]);
        let in_union = |dtype| dt("V").with_fields_of(&in_struct(dtype)?);
        let kinds: [&dyn Fn(DType) -> Result<DType>; 3] = [&in_struct, &in_block, &in_union];
        for nest in kinds {
            let mut dtype = dt("i8");
            for _ in 1..MAX_LEVELS {
                dtype = nest(dtype).unwrap();
            }
            // Functions that keep the structure still work.
            assert_eq!(dtype.new_byteorder(ByteOrderChange::Big).to_native(), dtype);
            let error = nest(dtype).unwrap_err();
            assert_eq!(error.kind(), ErrorKind::Recursion, "{error}");
        }
    }

    #[test]
    fn overlapping_fields_have_to_fit_one_after_the_other() {
        let both = |dtype: DType| {
            let mut builder = StructBuilder::new(false);
            for name in ["a", "b"] {
                builder.place(None, dtype.clone(), Some(0), || Ok(name.into()))?;
            }
            builder.finish()
        };
        let half = DType::void(1 << 29);
        let whole = both(half).unwrap();
        let canonical = whole.to_native();
        assert_eq!((whole.itemsize(), canonical.itemsize()), (1 << 29, 1 << 30));
        assert!(both(whole.clone()).is_err() && DType::block(whole, &[2]).is_err());
        assert!(DType::block(canonical, &[1]).is_ok());
    }

    #[test]
    fn fields_of_another_dtype() {
        let with = |text: &str, other: &DType| dt(text).with_fields_of(other);
        let object = list(&[("a", "O")], false);
        // np.dtype(('V', [('a', 'O')])) == np.dtype([('a', 'O')])
        let same = with("V", &object).unwrap();
        assert!(same == object && same.has_refs());
        // np.dtype(('S', 'O'))
        assert_eq!(with("S", &dt("O")).unwrap(), dt("S8"));
        let refused = [
            // Text or raw bytes would be taken for addresses of objects.
            ("S", object.clone()),
            ("U", object.clone()),
            ("V", dt("O")),
            ("i8", object.clone()),
            // No whole characters
            ("U", list(&[("a", "V6")], false)),
        ];
        for (text, other) in refused {
            assert!(with(text, &other).is_err(), "{text} {other:?}");
        }
        let fields = |dtype: &DType| dtype.fields().unwrap().to_vec();
        assert!(dt("i8").with_union_fields(&fields(&object)).is_err());
        assert!(
            dt("i4")
                .with_union_fields(&fields(&list(&[("a", "i8")], false)))
                .is_err()
        );
        assert!(dt("O").with_union_fields(&fields(&object)).is_ok());
        assert!(
            dt("i8")
                .with_union_fields(&fields(&list(&[("a", "i4")], false)))
                .is_ok()
        );
    }
}
