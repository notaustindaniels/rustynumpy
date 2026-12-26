//! What operations on masked arrays return: `masked`, a value or an array (`ma/core.py`).

use rustynumpy_core::create::{ArrayOpts, Nested};
use rustynumpy_core::{DType, Element, Index, NdArray, Result, Scalar, TypeNum, bail, create, err};

use super::arg::{any_true, truth};
use super::export::object_item;
use super::{MaArg, MaList, MaskedArray, MaskedArrayOpts};
use crate::masks::{Mask, MaskArg, field_names, is_structured, make_mask_descr, or_into};

/// The type of [`MASKED`].
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct MaskedConstant;

/// `np.ma.masked`: a masked element. Operations on single elements return it
/// ([`MaskedValue::Masked`]), and assigning it masks elements.
pub const MASKED: MaskedConstant = MaskedConstant;

/// Another name for [`MASKED`] (`np.ma.masked_singleton`).
pub const MASKED_SINGLETON: MaskedConstant = MASKED;

/// Is `x` a masked array, or the constant [`MASKED`] (`np.ma.isMaskedArray`)?
pub fn is_masked_array(x: impl Into<MaArg>) -> bool {
    matches!(x.into(), MaArg::Masked | MaArg::Array(_))
}
/// Another name for [`is_masked_array`] (`np.ma.isarray`).
pub fn isarray(x: impl Into<MaArg>) -> bool {
    is_masked_array(x)
}
/// Another name for [`is_masked_array`] (`np.ma.isMA`).
pub fn is_ma(x: impl Into<MaArg>) -> bool {
    is_masked_array(x)
}

impl MaskedConstant {
    /// The constant as the masked array that it is in NumPy: 0.0 without dimensions, masked and
    /// read-only.
    pub fn to_array(self) -> MaskedArray {
        let read_only = |mut a: NdArray| {
            a.set_writeable(false).expect("every array can become read-only");
            a
        };
        MaskedArray {
            data: read_only(NdArray::from_elem(0.0)),
            mask: Mask::Array(read_only(NdArray::from_elem(true))),
            fill_value: Default::default(),
            hard_mask: false,
            shared_mask: true,
        }
    }

    /// The number of elements that are not masked: none.
    pub fn count(self) -> usize {
        0
    }
}

/// The result of an operation that can give a single element: reductions, indexing and
/// everything that returns their results.
///
/// ```
/// use rustynumpy_core::s;
/// use rustynumpy_ma::{MaskedArray, MaskedValue};
/// let x = MaskedArray::with_mask([1.5, 2.5, 3.5], [false, true, false])?;
/// assert_eq!(x.i(0)?.item::<f64>()?, Some(1.5));
/// assert!(matches!(x.i(1)?, MaskedValue::Masked));
/// assert!(matches!(x.i(s![..2])?, MaskedValue::Array(_)));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MaskedValue {
    /// `np.ma.masked`
    Masked,
    /// A valid element: what is a scalar in NumPy, as an array without dimensions.
    Value(NdArray),
    /// A masked array.
    Array(MaskedArray),
    /// An element of a structured array, whose fields are masked one by one.
    Record(MVoid),
}

impl MaskedValue {
    /// Is this the constant [`MASKED`]?
    pub fn is_masked(&self) -> bool {
        matches!(self, MaskedValue::Masked)
    }

    /// The element of a 0-d result, `None` if it is masked. Fails like [`NdArray::item`] if there
    /// are more elements or `T` is not their type.
    pub fn item<T: Element>(&self) -> Result<Option<T>> {
        match self {
            MaskedValue::Masked => Ok(None),
            MaskedValue::Value(a) => a.item().map(Some),
            MaskedValue::Array(a) => {
                let value = a.data().item()?;
                Ok((!any_true(a.mask())?).then_some(value))
            }
            MaskedValue::Record(r) => r.data().item().map(Some),
        }
    }

    /// The plain value, `None` for everything else.
    pub fn value(&self) -> Option<&NdArray> {
        match self {
            MaskedValue::Value(a) => Some(a),
            _ => None,
        }
    }

    /// The masked array, `None` for everything else.
    pub fn array(&self) -> Option<&MaskedArray> {
        match self {
            MaskedValue::Array(a) => Some(a),
            _ => None,
        }
    }

    /// The record, `None` for everything else.
    pub fn record(&self) -> Option<&MVoid> {
        match self {
            MaskedValue::Record(r) => Some(r),
            _ => None,
        }
    }

    /// Every result as a masked array (`np.ma.asarray`): 0-d for elements, and
    /// [`MaskedConstant::to_array`] for `masked`.
    pub fn into_array(self) -> Result<MaskedArray> {
        match self {
            MaskedValue::Masked => Ok(MASKED.to_array()),
            MaskedValue::Value(a) => MaskedArray::from_ndarray(a),
            MaskedValue::Array(a) => Ok(a),
            MaskedValue::Record(r) => Ok(r.into_array()),
        }
    }

    /// The mask (`np.ma.getmask`).
    pub fn mask(&self) -> Mask {
        MaArg::from(self).mask()
    }

    /// The data without the mask (`np.ma.getdata`).
    pub fn data(&self) -> NdArray {
        match self {
            MaskedValue::Masked => MASKED.to_array().data,
            MaskedValue::Value(a) => a.clone(),
            MaskedValue::Array(a) => a.data.clone(),
            MaskedValue::Record(r) => r.0.data.clone(),
        }
    }
}

impl From<MaskedConstant> for MaskedValue {
    fn from(_: MaskedConstant) -> MaskedValue {
        MaskedValue::Masked
    }
}
impl From<MaskedArray> for MaskedValue {
    fn from(a: MaskedArray) -> MaskedValue {
        MaskedValue::Array(a)
    }
}
impl From<MVoid> for MaskedValue {
    fn from(r: MVoid) -> MaskedValue {
        MaskedValue::Record(r)
    }
}

/// An element of a masked array with a structured (or other void) dtype (`np.ma.mvoid`). It
/// shares the memory of data and mask with the array it was taken from.
///
/// ```
/// use rustynumpy_core::create::{ArrayOpts, array_with};
/// use rustynumpy_ma::{MASKED, MaskedArray};
/// let opts = ArrayOpts { dtype: Some("i4, f8".parse()?), ..Default::default() };
/// let mut x = MaskedArray::new(array_with([(1, 1.5), (2, 2.5)], &opts)?)?;
/// x.set_i("f0", MASKED)?;
/// let element = x.i(1)?;
/// let record = element.record().unwrap();
/// assert!(record.field("f0")?.is_masked());
/// assert_eq!(record.field("f1")?.item::<f64>()?, Some(2.5));
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone)]
pub struct MVoid(pub(super) MaskedArray);

/// Options of [`MVoid::new_with`].
#[derive(Clone, Debug, Default)]
pub struct MVoidOpts {
    /// Which fields are masked: a tuple of truth values, or a record of them. By default those of
    /// `data`.
    pub mask: MaskArg,
    /// Dtype of the data. By default that of `data`.
    pub dtype: Option<DType>,
    /// Fill value, by default that of `data`.
    pub fill_value: Option<MaArg>,
    /// Is the mask hard?
    pub hard_mask: bool,
    /// Copy the data. By default their memory is shared if possible.
    pub copy: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl MVoid {
    /// `np.ma.mvoid(data, mask, dtype, fill_value, hardmask, copy)`
    ///
    /// ```
    /// use rustynumpy_ma::MVoid;
    /// use rustynumpy_ma::array::MVoidOpts;
    /// let opts = MVoidOpts {
    ///     mask: (false, true).into(),
    ///     dtype: Some("i4, f8".parse()?),
    ///     ..Default::default()
    /// };
    /// assert_eq!(MVoid::new_with((1, 2.5), &opts)?.to_string(), "(1, --)");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    ///
    /// NumPy takes everything as a mask that `np.void` accepts, integers as a number of bytes. Such
    /// a mask does not work with fields.
    pub fn new_with(data: impl Into<MaArg>, opts: &MVoidOpts) -> Result<MVoid> {
        let data = data.into();
        let copy = opts.copy.then_some(true);
        let new = data.to_ndarray_with(&ArrayOpts {
            dtype: opts.dtype.clone(),
            copy,
            ..Default::default()
        })?;
        let mut record = match data.as_masked_array() {
            Some(a) => MaskedArray::finalize(new, &a)?,
            None => MaskedArray::from_ndarray(new)?,
        };
        record.hard_mask = opts.hard_mask;
        if let Some(mask) = void_mask(&opts.mask, opts.dtype.as_ref())? {
            record.mask = mask;
        }
        if let Some(value) = opts.fill_value.as_ref().filter(|v| !v.is_none()) {
            record.set_fill_value(value)?;
        }
        Ok(MVoid(record))
    }

    /// A record from data and mask without dimensions, whose memory it shares. Without a mask
    /// it gets one of its own.
    pub fn new(data: NdArray, mask: Mask, hard_mask: bool) -> Result<MVoid> {
        let mut record = MaskedArray::from_ndarray(data)?;
        record.hard_mask = hard_mask;
        match mask {
            Mask::NoMask => {}
            // The one truth value for the bytes of an unstructured element becomes a `void` too.
            Mask::Array(m) if m.dtype().num().is_bool() => {
                record.mask = m.copy()?.view_dtype(DType::void(1))?.into();
            }
            mask => record.mask = mask,
        }
        Ok(MVoid(record))
    }

    /// The data, a `void` without dimensions.
    pub fn data(&self) -> &NdArray {
        &self.0.data
    }
    /// The mask: a truth value for each field.
    pub fn mask(&self) -> &Mask {
        &self.0.mask
    }
    /// Dtype of the data.
    pub fn dtype(&self) -> &DType {
        self.0.dtype()
    }
    /// The record as a masked array without dimensions, with the same memory.
    pub fn as_array(&self) -> &MaskedArray {
        &self.0
    }
    /// See [`MVoid::as_array`].
    pub fn into_array(self) -> MaskedArray {
        self.0
    }

    /// The value of a field: a masked array if the field has a shape. A field with fields of its
    /// own is masked if one of them is.
    pub fn field(&self, name: &str) -> Result<MaskedValue> {
        self.get(name)
    }

    /// `r[index]` for the name or the position of a field, or a list of names. In NumPy, positions
    /// do not work for fields with a shape, which is an `IndexError`.
    pub fn get(&self, index: impl Into<Index>) -> Result<MaskedValue> {
        let index = index.into();
        let named = self.by_name(&index)?;
        let select = |a: &NdArray| a.index(std::slice::from_ref(&named));
        let Mask::Array(m) = &self.0.mask else {
            if !self.dtype().has_fields() && self.0.ndim() == 0 {
                match named {
                    // These give an array, for which NumPy looks into the mask.
                    Index::Ellipsis | Index::NewAxis => {
                        bail!(Type, "'NoneType' object is not subscriptable")
                    }
                    _ => bail!(Index, "invalid index to scalar variable."),
                }
            }
            return Ok(MaskedValue::Value(select(&self.0.data)?));
        };
        let m = select(m)?;
        let data = select(&self.0.data)?;
        if m.ndim() > 0 {
            let fill_value = self.0.fill_value.get().map(|f| f.index(&[index])).transpose()?;
            let opts = MaskedArrayOpts {
                mask: m.into(),
                fill_value: fill_value.map(MaArg::from),
                hard_mask: Some(self.0.hard_mask),
                ..Default::default()
            };
            return Ok(MaskedArray::new_with(data, &opts)?.into());
        }
        Ok(match any_true(&m.into())? {
            true => MaskedValue::Masked,
            // Only elements with fields stay connected to the array.
            false if data.dtype().has_fields() => MaskedValue::Value(data),
            false => MaskedValue::Value(data.copy()?),
        })
    }

    /// `r[index] = value` for the name or the position of a field. A field that a hard mask hides
    /// stays masked, but gets the new data.
    pub fn set(&mut self, index: impl Into<Index>, value: impl Into<MaArg>) -> Result<()> {
        let (index, value) = (self.by_name(&index.into())?, value.into());
        if self.0.ndim() == 0 && !self.dtype().has_fields() {
            bail!(Index, "can't index void scalar without fields");
        }
        if matches!(index, Index::Fields(_)) {
            bail!(Index, "invalid index");
        }
        let index = std::slice::from_ref(&index);
        let target = self.0.data.index(index)?;
        // An element is asked for its number, which `masked` answers with NaN.
        if target.ndim() == 0 {
            let element = target.reshape(1)?;
            element.set_index(&[Index::Int(0)], value.converted(target.dtype())?)?;
        } else {
            target.set_index(&[Index::Ellipsis], value.to_nested(target.dtype())?)?;
        }
        let Mask::Array(mask) = &self.0.mask else { return Ok(()) };
        if self.0.hard_mask {
            let current = mask.index(index)?;
            or_into(&current, &create::array(value.mask().into_value())?)?;
            return mask.set_index(index, current);
        }
        mask.set_index(index, value.mask().into_value())
    }

    /// The entries of data or mask, as iterating over them gives them: the fields of a record.
    fn parts(a: &NdArray) -> Result<Vec<NdArray>> {
        if a.ndim() > 0 {
            return (0..a.shape()[0]).map(|i| a.i(i)).collect();
        }
        if a.dtype().num() != TypeNum::Void {
            return Err(err!(Type, "'numpy.{}' object is not iterable", a.dtype().name()));
        }
        field_names(a.dtype()).iter().map(|name| a.field_view(name)).collect()
    }

    /// The fields with their masks, `None` if there is no mask.
    fn zipped(&self) -> Result<impl Iterator<Item = (NdArray, Option<NdArray>)> + use<>> {
        let data = MVoid::parts(&self.0.data)?;
        let masks = match &self.0.mask {
            Mask::NoMask => vec![None; data.len()],
            Mask::Array(m) => MVoid::parts(m)?.into_iter().map(Some).collect(),
        };
        Ok(data.into_iter().zip(masks))
    }

    /// The values of the fields one after the other: [`MaskedValue::Masked`], or a plain value. A
    /// field with fields of its own is masked if one of them is. A field with a shape gives an
    /// array, or an error if it does not have exactly one element, as in NumPy.
    pub fn iter(&self) -> Result<impl Iterator<Item = Result<MaskedValue>> + use<>> {
        Ok(self.zipped()?.map(|(data, mask)| {
            Ok(match mask {
                Some(m) if truth(&m)? => MaskedValue::Masked,
                _ if data.ndim() == 0 && !data.dtype().has_fields() => {
                    MaskedValue::Value(data.copy()?)
                }
                _ => MaskedValue::Value(data),
            })
        }))
    }

    /// The number of fields (`len(r)`).
    pub fn len(&self) -> Result<usize> {
        match (self.0.shape(), self.dtype().num()) {
            (&[n, ..], _) => Ok(n),
            (_, TypeNum::Void) => Ok(field_names(self.dtype()).len()),
            _ => bail!(
                Attribute,
                "'numpy.{}' object has no attribute '__len__'",
                self.dtype().name()
            ),
        }
    }

    /// Has the record no fields?
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.len()? == 0)
    }

    /// The record as a tuple, with `None` for masked fields. See [`MVoid::iter`] for fields that
    /// are more than one value.
    pub fn tolist(&self) -> Result<MaList> {
        if self.0.mask.is_nomask() {
            return self.0.tolist();
        }
        let item = |(data, mask): (NdArray, Option<NdArray>)| match mask {
            Some(m) if truth(&m)? => Ok(MaList::None),
            _ if data.ndim() == 0 && data.dtype().num() == TypeNum::Object => {
                match data.to_scalar()? {
                    Scalar::Object(v) => Ok(MaList::Item(Scalar::Object(object_item(&v)?))),
                    v => Ok(MaList::Item(v)),
                }
            }
            _ => MaList::item(&data),
        };
        Ok(MaList::Tuple(self.zipped()?.map(item).collect::<Result<_>>()?))
    }

    /// The position of a field as its name, as arrays know fields by name only.
    fn by_name(&self, index: &Index) -> Result<Index> {
        let names = field_names(self.dtype());
        let &Index::Int(i) = index else { return Ok(index.clone()) };
        if names.is_empty() {
            return Ok(index.clone());
        }
        let i = if i < 0 { i + names.len() as isize } else { i };
        match usize::try_from(i).ok().and_then(|i| names.get(i)) {
            Some(name) => Ok(Index::Field(name.clone())),
            None => bail!(Index, "invalid index ({i})"),
        }
    }

    /// The record with `fill_value` in place of masked fields, as an array without dimensions.
    pub fn filled(&self, fill_value: impl Into<MaArg>) -> Result<NdArray> {
        self.0.filled(fill_value)
    }
    /// The record with its fill value, the default for the dtype, in place of masked fields.
    pub fn filled_default(&self) -> Result<NdArray> {
        self.0.filled_default()
    }
}

/// The mask of a record: what `np.void` makes of it, or else an array with the dtype for a mask of
/// `dtype`. `None` if there is no option.
fn void_mask(mask: &MaskArg, dtype: Option<&DType>) -> Result<Option<Mask>> {
    let zeros = |n: i64| -> Result<Option<Mask>> {
        match i32::try_from(n) {
            Ok(n @ 0..) => {
                let mask = create::zeros((), DType::void(n.max(1) as usize))?;
                Ok(Some(Mask::Array(mask)))
            }
            _ => bail!(Overflow, "size must be non-negative and not greater than {}", i32::MAX),
        }
    };
    let bytes = |a: &NdArray| -> Result<Option<Mask>> {
        if a.dtype().num() == TypeNum::Void {
            return Ok(Some(Mask::Array(a.clone())));
        }
        if a.ndim() == 0 && a.dtype().num().is_integer() {
            return zeros(a.astype(DType::I64)?.item()?);
        }
        let mask = a.copy()?.view_dtype(DType::void(a.itemsize().max(1)))?;
        Ok(Some(Mask::Array(mask)))
    };
    let m = match mask {
        MaskArg::NoMask => return Ok(None),
        MaskArg::All(value) => return zeros(*value as i64),
        MaskArg::Like(m) => m,
    };
    match m {
        MaArg::Masked | MaArg::Array(_) => bytes(&m.to_ndarray()?),
        MaArg::Nested(Nested::Array(a) | Nested::Scalars(a)) if a.dtype().kind() != 'O' => bytes(a),
        MaArg::Nested(Nested::Int(v)) => zeros(v.as_i64().unwrap_or(-1)),
        MaArg::Nested(Nested::Values(a))
            if a.ndim() == 0 && (a.dtype().num().is_integer() || a.dtype().kind() == 'S') =>
        {
            bytes(a)
        }
        m => {
            let dtype = make_mask_descr(dtype.unwrap_or(&DType::BOOL))?;
            if m.is_none() {
                // `None` is false, also for every field.
                return Ok(Some(match is_structured(&dtype) {
                    true => Mask::Array(create::zeros((), dtype)?),
                    false => Mask::NoMask,
                }));
            }
            let opts = ArrayOpts { dtype: Some(dtype), ..Default::default() };
            let mask = m.to_ndarray_with(&opts)?;
            // A single `False` is the same object as `nomask`.
            let none = mask.ndim() == 0 && mask.dtype().num().is_bool() && !mask.item::<bool>()?;
            Ok(Some(if none { Mask::NoMask } else { Mask::Array(mask) }))
        }
    }
}
