//! Fill values: what takes the place of masked elements (`ma/core.py`).

use rustynumpy_core::Order::K;
use rustynumpy_core::create::{self, ArrayOpts, CopytoOpts, IntoArray, Nested};
use rustynumpy_core::dtype::{DateTimeMeta, DateTimeUnit, StructBuilder};
use rustynumpy_core::object::{CmpOp, ObjectRef};
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{
    DType, Ellipsis, ErrorKind, NdArray, Operand, Result, Scalar, TypeNum, bail, c128, err,
    printing, pytext,
};

use super::{MASKED, MaArg, MaskedArray, MaskedConstant, MaskedValue};
use crate::masks::{Mask, field_names, is_structured};

/// Things with a dtype, for functions such as [`default_fill_value`]: dtypes, arrays, masked
/// arrays and plain numbers and strings.
pub trait HasDType {
    fn dtype_of(&self) -> Result<DType>;
}

macro_rules! has_dtype {
    ($($t:ty: |$v:ident| $dtype:expr),* $(,)?) => {$(
        impl HasDType for $t {
            fn dtype_of(&self) -> Result<DType> {
                let $v = self;
                Ok($dtype)
            }
        }
    )*};
}
has_dtype! {
    DType: |v| v.clone(),
    NdArray: |v| v.dtype().clone(),
    MaskedArray: |v| v.dtype().clone(),
    MaskedConstant: |_v| DType::F64,
    MaArg: |v| match v.array_dtype() {
        Some(dtype) => dtype,
        None => v.to_ndarray()?.dtype().clone(),
    },
    Operand: |v| v.to_array()?.dtype().clone(),
    f64: |_v| DType::F64,
    i32: |_v| DType::I32,
    i64: |_v| DType::I64,
    str: |v| DType::str_(v.chars().count().max(1)),
}
impl<T: HasDType + ?Sized> HasDType for &T {
    fn dtype_of(&self) -> Result<DType> {
        (**self).dtype_of()
    }
}

/// The fill value that arrays of the dtype of `obj` have unless they are given one: `999999` for
/// integers, `1e20` for floating point numbers, `true`, `"N/A"`, not-a-time, or a record of
/// these. Python's `int`, `float` and `complex` are plain numbers here, all others arrays
/// without dimensions.
///
/// ```
/// use rustynumpy_core::{DType, NdArray};
/// use rustynumpy_ma::array::default_fill_value;
/// assert_eq!(default_fill_value(&DType::F32)?.to_array()?.item::<f64>()?, 1e20);
/// let x = NdArray::from([1i64, 2]);
/// assert_eq!(default_fill_value(&x)?.to_array()?.item::<i64>()?, 999_999);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn default_fill_value(obj: impl HasDType) -> Result<Operand> {
    let filler = |dtype: &DType| -> Result<Option<Operand>> {
        let text = |s: &str| Operand::Array(NdArray::from_scalar(&s.into()));
        let bytes = |s: &[u8]| Operand::Array(NdArray::from_scalar(&Scalar::Bytes(s.to_vec())));
        Ok(Some(match dtype.kind() {
            'b' => true.into(),
            'i' | 'u' => 999_999i64.into(),
            'f' => 1e20.into(),
            'c' => c128::new(1e20, 0.0).into(),
            'S' => bytes(b"N/A"),
            'V' => bytes(b"???"),
            'U' | 'T' => text("N/A"),
            // Units with a multiplier have no default of their own.
            kind @ ('M' | 'm') if is_plain_unit(dtype.datetime_meta()) => {
                let (nat, meta) = (i64::MIN, dtype.datetime_meta());
                let scalar = if kind == 'M' {
                    Scalar::DateTime(nat, meta)
                } else {
                    Scalar::TimeDelta(nat, meta)
                };
                Operand::Array(NdArray::from_scalar(&scalar))
            }
            _ => text("?"),
        }))
    };
    Ok(for_every_field(&obj.dtype_of()?, &filler)?.expect("every dtype has a fill value"))
}

fn is_plain_unit(meta: DateTimeMeta) -> bool {
    meta.num == 1 && meta.base != DateTimeUnit::Generic
}

/// Which end of the range of a dtype.
#[derive(Clone, Copy)]
enum Extremum {
    Smallest,
    Largest,
}

/// The largest value of the dtype of `obj`, `inf` for floating point numbers: what masked
/// elements become while the minimum of an array is searched. `None` for strings, objects and
/// other dtypes without such a value.
pub fn minimum_fill_value(obj: impl HasDType) -> Result<Option<Operand>> {
    extremum(&obj.dtype_of()?, Extremum::Largest, "minimum")
}

/// The smallest value of the dtype of `obj`, `-inf` for floating point numbers: what masked
/// elements become while the maximum of an array is searched. `None` for strings, objects and
/// other dtypes without such a value.
pub fn maximum_fill_value(obj: impl HasDType) -> Result<Option<Operand>> {
    extremum(&obj.dtype_of()?, Extremum::Smallest, "maximum")
}

fn extremum(dtype: &DType, which: Extremum, name: &str) -> Result<Option<Operand>> {
    let filler = |dtype: &DType| -> Result<Option<Operand>> {
        let bits = 8 * dtype.itemsize() as u32;
        let inf = match which {
            Extremum::Smallest => f64::NEG_INFINITY,
            Extremum::Largest => f64::INFINITY,
        };
        Ok(Some(match (dtype.kind(), which) {
            ('b' | 'u', Extremum::Smallest) => 0i64.into(),
            ('b', Extremum::Largest) => 1i64.into(),
            ('u', Extremum::Largest) => PyInt::from(u64::MAX >> (64 - bits)).into(),
            ('i', Extremum::Smallest) => (i64::MIN >> (64 - bits)).into(),
            ('i', Extremum::Largest) => (i64::MAX >> (64 - bits)).into(),
            // The smallest integer is not-a-time.
            ('M' | 'm', Extremum::Smallest) => (i64::MIN + 1).into(),
            ('M' | 'm', Extremum::Largest) => i64::MAX.into(),
            ('f', _) => inf.into(),
            ('c', _) => c128::new(inf, inf).into(),
            ('S' | 'U' | 'V' | 'O', _) => return Ok(None),
            _ => bail!(Type, "Unsuitable type {dtype} for calculating {name}."),
        }))
    };
    for_every_field(dtype, &filler)
}

/// Apply a function to the dtype, or to that of every field to make a record
/// (`_recursive_fill_value`).
fn for_every_field(
    dtype: &DType,
    f: &dyn Fn(&DType) -> Result<Option<Operand>>,
) -> Result<Option<Operand>> {
    if let Some(fields) = dtype.fields() {
        let record = create::zeros((), dtype)?;
        for field in fields {
            let target = record.field_view(&field.name)?;
            let base = field.dtype.subarray_parts().map_or(&field.dtype, |(base, _)| base);
            let value = for_every_field(&field.dtype, f)?;
            if field.dtype.kind() == 'O' {
                // An array without dimensions becomes the element, not what is in it.
                let value = value.map_or_else(
                    || Ok(NdArray::from_scalar(&Scalar::Object(ObjectRef::NONE))),
                    |v| v.to_array(),
                )?;
                let mut one = StructBuilder::new(false);
                one.push(&field.name, None, DType::OBJECT)?;
                let opts = ArrayOpts { dtype: Some(one.finish()?), ..Default::default() };
                let record = create::array_with(Nested::Tuple(vec![Nested::Array(value)]), &opts)?;
                target.assign(&record.field_view(&field.name)?)?;
                continue;
            }
            match value {
                Some(Operand::Array(v)) => target.assign(&v)?,
                Some(_) if field.dtype.kind() == 'm' => {
                    bail!(Value, "Could not convert object to NumPy timedelta")
                }
                // As an array of its own, a number may be too large for the field.
                Some(v) => target.assign(&v.to_array()?)?,
                None => match base.kind() {
                    'S' | 'U' => target.set_i(Ellipsis, "None")?,
                    'O' => target.set_i(Ellipsis, ObjectRef::NONE)?,
                    // NumPy copies the address of `None` here.
                    _ => {}
                },
            }
        }
        return Ok(Some(record.into()));
    }
    if let Some((base, shape)) = dtype.subarray_parts() {
        let Some(value) = for_every_field(base, f)? else { return Ok(None) };
        let value = value.to_array()?;
        let full = create::empty(shape, value.dtype())?;
        full.assign(&value)?;
        return Ok(Some(full.into()));
    }
    f(dtype)
}

/// The value as an array that can be the fill value for data of the given dtype
/// (`_check_fill_value`). `None` stands for the default.
///
/// Note that the default keeps the dtype it has in Python, `int64` for all integers. Everything
/// else is converted to `dtype`. If that has fields, one value fills all of them, and lists and
/// tuples are repeated until there are enough values.
pub fn check_fill_value(fill_value: Option<&MaArg>, dtype: &DType) -> Result<NdArray> {
    let Some(fill) = fill_value.filter(|v| !v.is_none()) else {
        let value = default_fill_value(dtype)?.to_array()?;
        return if dtype.kind() == 'u' { value.astype(DType::U64) } else { value.copy_order(K) };
    };
    // First converted and then copied: a copy of an array with the same kind of integer under
    // another name would keep that name.
    let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ..Default::default() };
    if let MaArg::Array(a) = fill
        && a.dtype() == dtype
    {
        // Such an array does keep it.
        return a.data.copy_order(K);
    }
    if is_structured(dtype) {
        let is_array = match fill {
            MaArg::Masked | MaArg::Array(_) | MaArg::Nested(Nested::Array(_)) => true,
            MaArg::Nested(Nested::Scalars(a)) => a.ndim() == 0 && a.dtype().num() == TypeNum::Void,
            _ => false,
        };
        if is_array {
            return match fill.to_ndarray_with(&opts) {
                Err(e) if e.is_value_error() => {
                    let text = python_str(fill);
                    Err(err!(Value, "Unable to transform {text} to dtype {dtype}").with_cause(e))
                }
                value => value?.copy_order(K),
            };
        }
        let record = create::zeros((), dtype)?;
        // Masked elements count with their values, as they are elements of an object array.
        set_fields(&record, object_items(&fill.plain())?)?;
        return Ok(record);
    }
    if is_text(fill) && !matches!(dtype.char(), 'O' | 'S' | 'T' | 'V' | 'U') {
        bail!(Type, "Cannot set fill value of string with array of dtype {dtype}");
    }
    match fill.to_ndarray_with(&opts) {
        Err(e) if e.is_value_error() || e.kind() == ErrorKind::Overflow => {
            let text = python_str(fill);
            Err(err!(Type, "Cannot convert fill_value {text} to dtype {dtype}").with_cause(e))
        }
        value => value?.copy_order(K),
    }
}

/// `isinstance(v, str)`
fn is_text(v: &MaArg) -> bool {
    match v {
        MaArg::Nested(Nested::Values(a) | Nested::Scalars(a)) => {
            a.ndim() == 0 && a.dtype().kind() == 'U'
        }
        _ => false,
    }
}

/// The entries of a list, or `None` for a value of its own.
pub(super) fn entries(v: &Nested) -> Result<Option<Vec<Nested>>> {
    let rows = |a: &NdArray, wrap: fn(NdArray) -> Nested| -> Result<Option<Vec<Nested>>> {
        let Some(&n) = a.shape().first() else { return Ok(None) };
        Ok(Some((0..n).map(|i| Ok(wrap(a.i(i)?))).collect::<Result<_>>()?))
    };
    match v {
        Nested::List(items) | Nested::Tuple(items) => Ok(Some(items.clone())),
        Nested::Array(a) => rows(a, Nested::Array),
        Nested::Scalars(a) => rows(a, Nested::Scalars),
        Nested::Values(a) => rows(a, Nested::Values),
        Nested::Int(_) => Ok(None),
    }
}

/// The elements of `np.asarray(v, dtype=object)` in C order: lists count as dimensions as long as
/// they have equal lengths, and as elements beyond that.
fn object_items(v: &Nested) -> Result<Vec<Nested>> {
    let mut items = vec![v.clone()];
    loop {
        let lists = items.iter().map(entries).collect::<Result<Vec<_>>>()?;
        let mut lengths = lists.iter().map(|l| l.as_ref().map(Vec::len));
        let first = lengths.next().flatten();
        if first.is_none() || lengths.any(|n| n != first) {
            return Ok(items);
        }
        items = lists.into_iter().flatten().flatten().collect();
        if items.is_empty() {
            return Ok(items);
        }
    }
}

/// Fill the fields of a record from a list, from the start again if it is too short
/// (`_recursive_set_fill_value`).
fn set_fields(record: &NdArray, items: Vec<Nested>) -> Result<()> {
    for (i, name) in field_names(record.dtype()).iter().enumerate() {
        let item = match items.len() {
            0 => 0i64.into_nested(),
            n => items[i % n].clone(),
        };
        let field = record.dtype().field(name).expect("the name of a field");
        let dtype = field.dtype.subarray_parts().map_or(&field.dtype, |(base, _)| base);
        let value = if is_structured(dtype) {
            let inner = create::zeros((), dtype)?;
            let items = match &item {
                // An integer that only an array of objects can hold stays what it is.
                Nested::Int(v) if v.as_i64().is_none() && v.as_u64().is_none() => vec![item],
                // The elements of an array have less strict conversions than Python's numbers.
                _ => {
                    let values = create::array(item)?.ravel()?;
                    entries(&Nested::Scalars(values))?.unwrap_or_default()
                }
            };
            set_fields(&inner, items)?;
            inner
        } else {
            let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
            let value = create::array_with(item, &opts)?;
            if value.size() != 1 {
                bail!(Value, "can only convert an array of size 1 to a Python scalar");
            }
            value.reshape(())?
        };
        record.field_view(name)?.assign(&value)?;
    }
    Ok(())
}

/// `str(v)`, for error messages.
fn python_str(v: &MaArg) -> String {
    fn text(v: &Nested, repr: bool) -> Result<String> {
        let list = |items: &[Nested]| -> Result<Vec<String>> {
            items.iter().map(|v| text(v, true)).collect()
        };
        Ok(match v {
            Nested::Int(v) => v.to_string(),
            Nested::List(items) => format!("[{}]", list(items)?.join(", ")),
            Nested::Tuple(items) if items.len() == 1 => format!("({},)", list(items)?[0]),
            Nested::Tuple(items) => format!("({})", list(items)?.join(", ")),
            Nested::Array(a) => printing::array_str(a)?,
            Nested::Scalars(a) | Nested::Values(a) if a.ndim() > 0 => {
                format!("[{}]", list(&entries(v)?.unwrap_or_default())?.join(", "))
            }
            Nested::Scalars(a) => printing::scalar_str(&a.to_scalar()?)?,
            Nested::Values(a) => match a.to_scalar()? {
                Scalar::Str(s) if repr => pytext::repr_str(&s),
                Scalar::Bytes(s) => pytext::repr_bytes(&s),
                v => printing::scalar_str(&v)?,
            },
        })
    }
    fn arg_text(v: &MaArg) -> Result<String> {
        let list = |v: &[MaArg]| -> Result<String> {
            Ok(v.iter().map(arg_text).collect::<Result<Vec<_>>>()?.join(", "))
        };
        match v {
            MaArg::Masked => Ok("--".into()),
            MaArg::Array(a) => a.to_str(),
            MaArg::Nested(v) => text(v, false),
            MaArg::List(v) => Ok(format!("[{}]", list(v)?)),
            MaArg::Tuple(v) => Ok(format!("({})", list(v)?)),
        }
    }
    arg_text(v).unwrap_or_default()
}

/// The fill value of `a`: that of a masked array, otherwise the default for the dtype
/// (`get_fill_value`).
pub fn get_fill_value(a: impl Into<MaArg>) -> Result<NdArray> {
    match a.into() {
        MaArg::Masked => MASKED.fill_value(),
        MaArg::Array(a) => a.fill_value(),
        a => default_fill_value(&a)?.to_array(),
    }
}

/// The fill value of both arrays, or `None` if they have different ones.
pub fn common_fill_value(a: impl Into<MaArg>, b: impl Into<MaArg>) -> Result<Option<NdArray>> {
    let (a, b) = (get_fill_value(a)?, get_fill_value(b)?);
    let equal = a.rich_compare(&(&b).into(), CmpOp::Eq)?;
    if equal.size() != 1 {
        bail!(
            Value,
            "The truth value of an array with more than one element is ambiguous. Use a.any() \
             or a.all()"
        );
    }
    Ok(equal.all(None)?.item::<bool>()?.then_some(a))
}

/// Change the fill value of `a` if it is a masked array ([`MaskedArray::set_fill_value`]).
pub fn set_fill_value(a: &MaskedArray, fill_value: impl Into<MaArg>) -> Result<()> {
    a.set_fill_value(fill_value)
}

/// The data of `a` with the masked elements replaced by `fill_value`. Things that are no masked
/// arrays just become arrays.
pub fn filled(a: impl Into<MaArg>, fill_value: impl Into<MaArg>) -> Result<NdArray> {
    match a.into() {
        MaArg::Masked => MASKED.filled(fill_value),
        MaArg::Array(a) => a.filled(fill_value),
        a => a.to_ndarray(),
    }
}

/// [`filled`] with the fill value of `a` itself.
pub fn filled_default(a: impl Into<MaArg>) -> Result<NdArray> {
    match a.into() {
        MaArg::Masked => MASKED.filled_default(),
        MaArg::Array(a) => a.filled_default(),
        a => a.to_ndarray(),
    }
}

/// Write the fields of a record over the masked fields of `a` (`_recursive_filled`).
pub fn recursive_filled(a: &NdArray, mask: &NdArray, fill_value: &NdArray) -> Result<()> {
    for name in field_names(a.dtype()) {
        let current = a.field_view(&name)?;
        let (mask, fill) = (mask.field_view(&name)?, fill_value.field_view(&name)?);
        if is_structured(current.dtype()) {
            recursive_filled(&current, &mask, &fill)?;
        } else {
            create::copyto_with(&current, &fill, &where_(mask))?;
        }
    }
    Ok(())
}

pub(super) fn where_(mask: NdArray) -> CopytoOpts {
    CopytoOpts { where_: Some(mask), ..Default::default() }
}

impl MaskedArray {
    /// The value for masked elements in [`filled_default`](MaskedArray::filled_default): the
    /// default for the dtype unless another one was set.
    pub fn fill_value(&self) -> Result<NdArray> {
        let value = match self.fill_value.get() {
            Some(value) => value,
            None => {
                let value = check_fill_value(None, self.dtype())?;
                self.fill_value.get_or_init(|| value)
            }
        };
        if value.ndim() == 0 && !value.dtype().has_fields() {
            value.copy()
        } else {
            Ok(value.view())
        }
    }

    /// `x.fill_value = value`
    ///
    /// The first value that is set decides the dtype: later ones are converted to it and written
    /// to the same place, which arrays made from this one can share.
    pub fn set_fill_value(&self, value: impl Into<MaArg>) -> Result<()> {
        self.set_or_reset_fill_value(Some(&value.into()))
    }

    /// `x.fill_value = None`: back to the default for the dtype.
    pub fn reset_fill_value(&self) -> Result<()> {
        self.set_or_reset_fill_value(None)
    }

    fn set_or_reset_fill_value(&self, value: Option<&MaArg>) -> Result<()> {
        let target = check_fill_value(value, self.dtype())?;
        if target.ndim() != 0 {
            warnings::warn(
                Category::Deprecation,
                "Non-scalar arrays for the fill value are deprecated. Use arrays with scalar \
                 values instead. The filled function still supports any array as `fill_value`.",
            )?;
        }
        match self.fill_value.get() {
            Some(current) => current.set_index(&[], &target),
            None => {
                self.fill_value.get_or_init(|| target);
                Ok(())
            }
        }
    }

    /// The array behind [`fill_value`](MaskedArray::fill_value) (`_fill_value`), or `None` if
    /// neither a value nor the default has been needed so far.
    pub fn raw_fill_value(&self) -> Option<&NdArray> {
        self.fill_value.get()
    }

    /// Replace the array behind the fill value without checks (`x._fill_value = value`). A clone
    /// of the handle shares the fill value with another array.
    pub fn set_raw_fill_value(&mut self, value: Option<NdArray>) {
        self.fill_value = value.map_or_else(Default::default, Into::into);
    }

    /// The data with `fill_value` in place of masked elements. This is a new array, unless nothing
    /// is masked: then it is the data itself.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([1i64, 2, 3], [true, false, false])?;
    /// assert_eq!(x.filled(-1)?.to_vec::<i64>()?, [-1, 2, 3]);
    /// assert_eq!(x.filled_default()?.to_vec::<i64>()?, [999_999, 2, 3]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn filled(&self, fill_value: impl Into<MaArg>) -> Result<NdArray> {
        let fill_value = fill_value.into();
        match &self.mask {
            Mask::NoMask => Ok(self.data.clone()),
            Mask::Array(_) if fill_value.is_none() => self.filled_default(),
            Mask::Array(m) => {
                self.filled_where(m, check_fill_value(Some(&fill_value), self.dtype())?)
            }
        }
    }

    /// The data with [`fill_value`](MaskedArray::fill_value) in place of masked elements
    /// (`x.filled()`).
    pub fn filled_default(&self) -> Result<NdArray> {
        match &self.mask {
            Mask::NoMask => Ok(self.data.clone()),
            Mask::Array(m) => self.filled_where(m, self.fill_value()?),
        }
    }

    fn filled_where(&self, m: &NdArray, fill_value: NdArray) -> Result<NdArray> {
        if is_structured(m.dtype()) {
            let result = self.data.copy_order(K)?;
            recursive_filled(&result, m, &fill_value)?;
            return Ok(result);
        }
        // The mask of a single element without fields can be a `void`.
        let m = &match m.dtype().num() {
            TypeNum::Void if m.ndim() == 0 => {
                NdArray::from_elem(m.tobytes(K)?.iter().any(|&b| b != 0))
            }
            _ => m.clone(),
        };
        if !m.any(None)?.item::<bool>()? {
            return Ok(self.data.clone());
        }
        let result = self.data.copy_order(K)?;
        match create::copyto_with(&result, &fill_value, &where_(m.clone())) {
            Err(e) if e.is_type_error() || e.kind() == ErrorKind::Attribute => {
                let result = result.astype(DType::OBJECT)?;
                let fill_value = fill_value.astype(DType::OBJECT)?;
                create::copyto_with(&result, &fill_value, &where_(m.clone()))?;
                Ok(result)
            }
            done => done.map(|()| result),
        }
    }
}

impl MaskedConstant {
    /// `np.ma.masked.filled(fill_value)`: the value as an array of `float64`.
    pub fn filled(self, fill_value: impl Into<MaArg>) -> Result<NdArray> {
        let fill_value = fill_value.into();
        if fill_value.is_none() {
            return self.filled_default();
        }
        check_fill_value(Some(&fill_value), &DType::F64)
    }

    /// `np.ma.masked.filled()`: an error like [`fill_value`](MaskedConstant::fill_value).
    pub fn filled_default(self) -> Result<NdArray> {
        self.fill_value()
    }

    /// `np.ma.masked.fill_value`. Always an `AttributeError`: a masked array remembers the default
    /// when it is asked for, but the constant cannot change.
    pub fn fill_value(self) -> Result<NdArray> {
        bail!(Attribute, "attributes of masked are not writeable")
    }
}

impl HasDType for MaskedValue {
    fn dtype_of(&self) -> Result<DType> {
        MaArg::from(self).dtype_of()
    }
}
