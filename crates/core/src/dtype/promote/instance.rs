//! Dtypes of one class: their canonical form and the combination of their parameters (the
//! `ensure_canonical` and `common_instance` slots of `dtypemeta.c` and
//! `stringdtype/dtype.c`, `_promote_fields` of `_core/_internal.py`).

use std::collections::HashSet;
use std::sync::Arc;

use super::super::info::python_repr;
use super::super::{DType, DTypeClass, DTypeExt, ExtKind, Field, Title, TypeNum, VStringParams};
use super::promote_types;
use crate::cast::cast_info_to_class;
use crate::datetime::calendar::promote_datetime_types;
use crate::error::Result;
use crate::{bail, err};

impl DType {
    /// Are both the same object, so that nothing (metadata included) tells them apart (`is`)?
    ///
    /// Simple dtypes with equal parameters always are, whereas structured dtypes only are if
    /// one is a clone of the other.
    pub fn is_identical(&self, other: &DType) -> bool {
        let same_ext = match (&self.ext, &other.ext) {
            (Some(a), Some(b)) => Arc::ptr_eq(a, b),
            (None, None) => true,
            _ => false,
        };
        same_ext
            && self.num == other.num
            && self.byteorder == other.byteorder
            && self.dt_meta == other.dt_meta
            && self.alignment == other.alignment
            && self.itemsize == other.itemsize
    }

    /// The form results of promotion have: native byte order, and structured dtypes laid out
    /// again without gaps other than those of `align=True`. Metadata and scalar type stay.
    ///
    /// Where NumPy keeps the old itemsize of a subarray whose base dtype changed size, which
    /// can make operations write out of bounds, the itemsize here is the right one.
    pub fn canonical(&self) -> Result<DType> {
        self.check_depth()?;
        // Numbers can have fields too, but stay numbers.
        if self.num != TypeNum::Void {
            return Ok(self.to_native());
        }
        match self.ext_kind() {
            ExtKind::SubArray { base, .. } => {
                let new = base.canonical()?;
                if new.is_identical(base) { Ok(self.clone()) } else { self.with_base(new) }
            }
            // Numbers with fields, like `(np.int32, {...})`, are numbers.
            ExtKind::Struct { fields, aligned } if self.num() == TypeNum::Void => {
                let mut layout = Layout::new(*aligned);
                let mut new = Vec::with_capacity(fields.len());
                for field in fields {
                    let dtype = field.dtype.canonical()?;
                    let offset = layout.add(&dtype)?;
                    new.push(Field { dtype, offset, ..field.clone() });
                }
                let mut dtype = layout.finish(new)?;
                dtype.copy_annotations(self);
                Ok(dtype)
            }
            _ => Ok(self.to_native()),
        }
    }

    /// Subarray dtype of the same shape with another base dtype. Keeps metadata, scalar type
    /// and, as in NumPy, the alignment unless the size changes.
    fn with_base(&self, base: DType) -> Result<DType> {
        let (_, shape) = self.subarray_parts().expect("called for subarrays only");
        let mut dtype = DType::subarray(base, shape)?;
        if dtype.itemsize == self.itemsize {
            dtype.alignment = self.alignment;
        }
        dtype.copy_annotations(self);
        Ok(dtype)
    }

    fn copy_annotations(&mut self, from: &DType) {
        if let Some(DTypeExt { metadata, scalar_type, .. }) = from.ext()
            && (metadata.is_some() || scalar_type.is_some())
        {
            let ext = self.ext.get_or_insert_default();
            let ext = Arc::make_mut(ext);
            ext.metadata = metadata.clone();
            ext.scalar_type = scalar_type.clone();
        }
    }
}

/// Places fields one after the other, as `np.dtype([...], align=aligned)` does.
struct Layout {
    aligned: bool,
    size: usize,
    alignment: usize,
}

impl Layout {
    fn new(aligned: bool) -> Layout {
        Layout { aligned, size: 0, alignment: 1 }
    }
    /// Offset for the next field.
    fn add(&mut self, dtype: &DType) -> Result<usize> {
        if self.aligned {
            self.size = checked(self.size.checked_next_multiple_of(dtype.alignment().max(1)))?;
            self.alignment = self.alignment.max(dtype.alignment());
        }
        let offset = self.size;
        self.size = checked(self.size.checked_add(dtype.itemsize()))?;
        Ok(offset)
    }
    fn finish(self, fields: Vec<Field>) -> Result<DType> {
        let size = checked(self.size.checked_next_multiple_of(self.alignment))?;
        // SAFETY: the fields follow each other and end before `size`.
        Ok(unsafe { DType::struct_unchecked(fields, size, self.alignment, self.aligned) })
    }
}

fn checked(size: Option<usize>) -> Result<usize> {
    size.filter(|&n| n <= i32::MAX as usize)
        .ok_or_else(|| err!(Value, "dtype size in bytes must fit into a C int."))
}

/// `dtype` converted to `class` (`PyArray_CastDescrToDType`): itself if it is of that class,
/// otherwise the dtype whose elements hold all values of `dtype`, e.g. `S21` for `int64`.
pub fn cast_dtype_to_class(dtype: &DType, class: DTypeClass) -> Result<DType> {
    if dtype.class() == class {
        return Ok(dtype.clone());
    }
    if !class.is_parametric() {
        return Ok(class.default_dtype());
    }
    let error = || err!(Type, "cannot cast dtype {dtype} to {class}.");
    match cast_info_to_class(dtype, class) {
        Ok(Some(cast)) => Ok(cast.to),
        Ok(None) => Err(error()),
        Err(cause) => Err(error().with_cause(cause)),
    }
}

/// Dtype for the elements of two dtypes of the same class: the longer string, the finer unit,
/// field by field promotion (the `common_instance` slot).
pub fn common_instance(a: &DType, b: &DType) -> Result<DType> {
    let class = a.class();
    if class != b.class() {
        bail!(Type, "{class} and {} are different DTypes", b.class());
    }
    match class {
        DTypeClass::User(user) => user.get().promote(a, b)?.ok_or_else(|| {
            err!(DTypePromotion, "The dtypes {a:?} and {b:?} do not have a common instance.")
        }),
        DTypeClass::Concrete(num @ (TypeNum::DateTime | TypeNum::TimeDelta)) => {
            let is_timedelta = num == TypeNum::TimeDelta;
            promote_datetime_types(
                (a.datetime_meta(), is_timedelta),
                (b.datetime_meta(), is_timedelta),
            )
        }
        DTypeClass::Concrete(TypeNum::String | TypeNum::Unicode) => {
            if a.itemsize() >= b.itemsize() { a.canonical() } else { b.canonical() }
        }
        DTypeClass::Concrete(TypeNum::Void) => common_void(a, b),
        DTypeClass::Concrete(TypeNum::VString) => common_vstring(a, b),
        _ => Ok(class.default_dtype()),
    }
}

fn common_vstring(a: &DType, b: &DType) -> Result<DType> {
    let (p, q) = (a.vstring_params(), b.vstring_params());
    if let (Some(x), Some(y)) = (&p.na, &q.na)
        && x != y
    {
        bail!(Type, "Cannot find common instance for incompatible dtypes '{a:?}' and '{b:?}'");
    }
    Ok(DType::vstring(VStringParams {
        na: p.na.clone().or_else(|| q.na.clone()),
        no_coerce: p.no_coerce || q.no_coerce,
    }))
}

fn common_void(a: &DType, b: &DType) -> Result<DType> {
    a.check_depth()?;
    b.check_depth()?;
    if !a.is_structured() && !b.is_structured() {
        if a.itemsize() != b.itemsize() {
            bail!(
                DTypePromotion,
                "Invalid type promotion with void datatypes of different lengths. Use the \
                 `np.bytes_` datatype instead to pad the shorter value with trailing zero bytes."
            );
        }
        return Ok(a.clone());
    }
    if let (Some(x), Some(y)) = (a.fields(), b.fields()) {
        return promote_fields(a, x, b, y);
    }
    if let (Some((x, x_shape)), Some((y, y_shape))) = (a.subarray_parts(), b.subarray_parts()) {
        if x_shape != y_shape {
            bail!(
                DTypePromotion,
                "invalid type promotion with subarray datatypes (shape mismatch)."
            );
        }
        let base = promote_types(x, y)?;
        if a.is_identical(b) && base.is_identical(x) {
            return Ok(a.clone());
        }
        return a.with_base(base);
    }
    bail!(DTypePromotion, "invalid type promotion with structured datatype(s).")
}

/// Promotion of structured dtypes with the same field names and titles (`_promote_fields`).
fn promote_fields(a: &DType, x: &[Field], b: &DType, y: &[Field]) -> Result<DType> {
    if !x.iter().map(|f| &f.name).eq(y.iter().map(|f| &f.name)) {
        bail!(DTypePromotion, "field names `{}` and `{}` mismatch.", names_repr(x), names_repr(y));
    }
    let mut identical = a.is_identical(b);
    let mut promoted = Vec::with_capacity(x.len());
    for (x, y) in x.iter().zip(y) {
        let dtype = promote_types(&x.dtype, &y.dtype)?;
        identical &= dtype.is_identical(&x.dtype);
        if x.title != y.title {
            bail!(DTypePromotion, "field titles of field '{}' mismatch", x.name);
        }
        promoted.push(Field { name: x.name.clone(), title: x.title.clone(), dtype, offset: 0 });
    }
    let new = lay_out(promoted, is_aligned_struct(a) || is_aligned_struct(b))?;
    if identical && new.itemsize() == a.itemsize() {
        for (old, field) in x.iter().zip(new.fields().unwrap_or_default()) {
            // Unnamed fields got a name. All others are found at their old place.
            let same = if field.name == old.name { Some(field) } else { new.field(&old.name) };
            match same {
                None => bail!(Key, "{}", python_repr(&old.name)),
                Some(field) if field.offset != old.offset => return Ok(new),
                Some(_) => {}
            }
        }
        return Ok(a.clone());
    }
    Ok(new)
}

/// `np.dtype([((title, name), dtype), ...], align=aligned)`: names empty fields and refuses
/// names that occur twice, which `dtype.names = ...` allows.
fn lay_out(mut fields: Vec<Field>, aligned: bool) -> Result<DType> {
    let mut layout = Layout::new(aligned);
    let mut known = HashSet::new();
    for (i, field) in fields.iter_mut().enumerate() {
        let title = field.title.as_ref().and_then(Title::as_str);
        if field.name.is_empty() {
            field.name = match (&field.title, title) {
                (None, _) => format!("f{i}"),
                (_, Some(title)) if !title.is_empty() => title.to_owned(),
                _ => bail!(Type, "Field titles must be non-empty strings"),
            };
        }
        // Only `np.dtype({"names": .., ..})` accepts these fields.
        if field.dtype.num() == TypeNum::VString {
            bail!(Type, "StringDType is not currently supported for structured dtype fields.");
        }
        if known.contains(&field.name) || title.is_some_and(|title| known.contains(title)) {
            bail!(Value, "field {} occurs more than once", python_repr(&field.name));
        }
        field.offset = layout.add(&field.dtype)?;
        known.insert(field.name.clone());
        if let Some(title) = title
            && !known.insert(title.to_owned())
        {
            bail!(Value, "title already used as a name or title.");
        }
    }
    layout.finish(fields)
}

fn is_aligned_struct(dtype: &DType) -> bool {
    matches!(dtype.ext_kind(), ExtKind::Struct { aligned: true, .. })
}

/// `repr(dtype.names)`
fn names_repr(fields: &[Field]) -> String {
    let names: Vec<String> = fields.iter().map(|f| python_repr(&f.name)).collect();
    if let [name] = &names[..] { format!("({name},)") } else { format!("({})", names.join(", ")) }
}
