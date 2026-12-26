//! Masked arrays as other things: lists, bytes and structured arrays (`ma/core.py`).

use rustynumpy_core::create::{self, IntoArray, Nested};
use rustynumpy_core::dtype::StructBuilder;
use rustynumpy_core::object::{self, MethodCall, ObjectRef};
use rustynumpy_core::printing::item_repr;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::{DType, Index, NdArray, Order, Result, Scalar, TypeNum, bail, err};

use super::{MaArg, MaskedArray, MaskedValue};
use crate::masks::{Mask, field_names, getmaskarray, is_structured, make_mask_none};

/// The result of [`MaskedArray::tolist`]: Python lists and what is in them.
#[derive(Clone, Debug)]
pub enum MaList {
    /// One dimension of the array.
    List(Vec<MaList>),
    /// A record.
    Tuple(Vec<MaList>),
    /// A valid element. In Python it becomes the natural object, as with `ndarray.item`.
    Item(Scalar),
    /// A field with a shape.
    Array(NdArray),
    /// Python's `None`: a masked element.
    None,
}

impl MaList {
    /// The entries of a list or a tuple.
    pub fn items(&self) -> Option<&[MaList]> {
        match self {
            MaList::List(v) | MaList::Tuple(v) => Some(v),
            _ => None,
        }
    }

    /// `a.item()` of an array with one element.
    pub(super) fn item(a: &NdArray) -> Result<MaList> {
        Ok(match a.to_scalar()? {
            Scalar::Void(v) if v.dtype().has_fields() => {
                let field = |name: &String| {
                    let field = v.field_view(name)?;
                    if field.ndim() == 0 { MaList::item(&field) } else { Ok(MaList::Array(field)) }
                };
                MaList::Tuple(field_names(v.dtype()).iter().map(field).collect::<Result<_>>()?)
            }
            Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
                MaList::Item(Scalar::Bytes(v.tobytes(Order::C)?))
            }
            v => MaList::Item(v),
        })
    }
}

/// `v.item()` for an element of an object array: scalars of NumPy have this method, and hardly
/// anything else.
pub(super) fn object_item(v: &ObjectRef) -> Result<ObjectRef> {
    match object::runtime().call_method(v, "item", &[])? {
        MethodCall::Returned(v) => Ok(v),
        MethodCall::NoAttribute(e) => Err(e),
        MethodCall::NotCallable(class) => bail!(Type, "'{class}' object is not callable"),
    }
}

/// Lists as deep as the array has dimensions, of what `element` makes of each position.
fn nested_list(
    shape: &[usize],
    index: &mut Vec<Index>,
    element: &dyn Fn(&[Index]) -> Result<MaList>,
) -> Result<MaList> {
    let Some(&n) = shape.get(index.len()) else { return element(index) };
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        index.push(Index::Int(i as isize));
        out.push(nested_list(shape, index, element)?);
        index.pop();
    }
    Ok(MaList::List(out))
}

fn list_of(a: &NdArray) -> Result<MaList> {
    nested_list(a.shape(), &mut Vec::new(), &|i| MaList::item(&a.index(i)?))
}

impl MaskedArray {
    /// The elements as nested lists, with `None` for masked ones. Records become tuples.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// use rustynumpy_ma::array::MaList;
    /// let x = MaskedArray::with_mask([1i64, 2], [false, true])?;
    /// let list = x.tolist()?;
    /// assert!(matches!(list.items().unwrap(), [MaList::Item(_), MaList::None]));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    ///
    /// As in NumPy, an `IndexError` for arrays with a mask whose dtype has fields with a shape or
    /// with fields of their own.
    pub fn tolist(&self) -> Result<MaList> {
        let Mask::Array(mask) = self.mask() else { return list_of(self.data()) };
        let data = self.data();
        if !is_structured(self.dtype()) {
            return nested_list(self.shape(), &mut Vec::new(), &|i| match mask
                .index(i)?
                .item::<bool>()?
            {
                true => Ok(MaList::None),
                false => MaList::item(&data.index(i)?),
            });
        }
        let mut fields = Vec::new();
        if field_names(self.dtype()).is_empty() {
            // The mask of such records does not work as an index.
            make_mask_none(self.shape())?.index(&[Index::Array(mask.clone())])?;
        }
        for name in field_names(self.dtype()) {
            let hidden = mask.field_view(&name)?;
            if is_structured(hidden.dtype()) || hidden.ndim() != self.ndim() {
                // An index that does not fit, which gives the error of NumPy.
                make_mask_none(self.shape())?.index(&[Index::Array(hidden.clone())])?;
            }
            fields.push((data.field_view(&name)?, hidden));
        }
        nested_list(self.shape(), &mut Vec::new(), &|i| {
            let item =
                |(field, hidden): &(NdArray, NdArray)| match hidden.index(i)?.item::<bool>()? {
                    true => Ok(MaList::None),
                    false => MaList::item(&field.index(i)?),
                };
            Ok(MaList::Tuple(fields.iter().map(item).collect::<Result<_>>()?))
        })
    }

    /// The elements as nested lists, with `fill_value` in place of masked ones.
    pub fn tolist_filled(&self, fill_value: impl Into<MaArg>) -> Result<MaList> {
        list_of(&self.filled(fill_value)?)
    }

    /// The bytes of the elements, with the [fill value](MaskedArray::fill_value) in place of
    /// masked ones, in the order that [`NdArray::tobytes`] describes. The mask is lost.
    pub fn tobytes(&self, order: Order) -> Result<Vec<u8>> {
        self.filled_default()?.tobytes(order)
    }

    /// [`MaskedArray::tobytes`] with another fill value.
    pub fn tobytes_filled(&self, fill_value: impl Into<MaArg>, order: Order) -> Result<Vec<u8>> {
        self.filled(fill_value)?.tobytes(order)
    }

    /// `x.tofile(file)`, which NumPy does not support for masked arrays.
    pub fn tofile(&self) -> Result<()> {
        bail!(NotImplemented, "MaskedArray.tofile() not implemented yet.")
    }

    /// A structured array with the fields `_data` and `_mask`, to store both in one file. See
    /// [`fromflex`] for the way back. The fill value is lost.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// use rustynumpy_ma::array::fromflex;
    /// let x = MaskedArray::with_mask([1i64, 2], [false, true])?;
    /// let record = x.toflex()?;
    /// assert_eq!(record.to_string(), "[(1, False) (2,  True)]");
    /// assert_eq!(fromflex(&record)?.to_string(), "[1 --]");
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn toflex(&self) -> Result<NdArray> {
        let mask = match self.mask() {
            Mask::NoMask => NdArray::from_elem(false),
            Mask::Array(m) => m.clone(),
        };
        let mut dtype = StructBuilder::new(false);
        dtype.push("_data", None, self.dtype().clone())?;
        dtype.push("_mask", None, mask.dtype().clone())?;
        let record = create::zeros(self.shape(), dtype.finish()?)?;
        record.set_index(&[Index::Field("_data".into())], self.data())?;
        record.set_index(&[Index::Field("_mask".into())], mask)?;
        Ok(record)
    }

    /// Another name for [`MaskedArray::toflex`].
    pub fn torecords(&self) -> Result<NdArray> {
        self.toflex()
    }

    /// The addresses of the data and of the mask, `None` without a mask.
    pub fn ids(&self) -> (usize, Option<usize>) {
        (self.data().data_ptr() as usize, self.mask().as_array().map(|m| m.data_ptr() as usize))
    }
}

/// `np.ma.ids(a)`, see [`MaskedArray::ids`].
pub fn ids(a: &MaskedArray) -> (usize, Option<usize>) {
    a.ids()
}

/// The masked array for a structured array with the fields `_data` and `_mask`, whose memory it
/// shares. See [`MaskedArray::toflex`].
pub fn fromflex(fxarray: &NdArray) -> Result<MaskedArray> {
    let field = |name: &str| fxarray.index(&[Index::Field(name.to_owned())]);
    MaskedArray::with_mask(field("_data")?, field("_mask")?)
}

/// The value that Python makes of an element, on its way into another array.
fn python_value(a: &NdArray) -> Result<Nested> {
    Ok(match a.to_scalar()? {
        Scalar::Bool(v) => v.into_nested(),
        v @ (Scalar::F16(_) | Scalar::F32(_) | Scalar::F64(_)) => {
            let v: f64 = NdArray::from_scalar(&v).astype(DType::F64)?.item()?;
            v.into_nested()
        }
        v @ (Scalar::C64(_) | Scalar::C128(_)) => {
            let v: rustynumpy_core::c128 = NdArray::from_scalar(&v).astype(DType::C128)?.item()?;
            v.into_nested()
        }
        v @ (Scalar::Bytes(_) | Scalar::Str(_)) => Nested::Values(NdArray::from_scalar(&v)),
        Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
            Nested::Values(NdArray::from_scalar(&Scalar::Bytes(v.tobytes(Order::C)?)))
        }
        Scalar::DateTime(..) | Scalar::TimeDelta(..) => {
            let text = item_repr(a)?;
            match text.parse::<i64>() {
                Ok(ticks) => PyInt::from(ticks).into_nested(),
                Err(_) if text == "None" => ObjectRef::NONE.into_nested(),
                Err(_) => {
                    // SAFETY: the address of the only element, which `a` keeps alive.
                    let item = unsafe { object::runtime().load(a.dtype(), a.data_ptr())? };
                    item.into_nested()
                }
            }
        }
        Scalar::Object(v) => {
            let dtype = match object::runtime().type_name(&v).as_str() {
                "bool" => DType::BOOL,
                "int" => DType::I64,
                "float" => DType::F64,
                "complex" => DType::C128,
                _ => return Ok(v.into_nested()),
            };
            // The numbers of Python have a dtype. Large integers remain objects.
            a.astype(dtype).map_or_else(|_| v.into_nested(), Nested::Values)
        }
        v if v.num().is_unsigned() => {
            PyInt::from(a.astype(DType::U64)?.item::<u64>()?).into_nested()
        }
        v if v.num().is_integer() => {
            PyInt::from(a.astype(DType::I64)?.item::<i64>()?).into_nested()
        }
        v => v.into_nested(),
    })
}

/// Collect the values inside of an element (`flatten_sequence`). It is a Python object, or, with
/// `numpy`, a scalar of NumPy, which cannot be iterated over even if it has fields.
fn flatten_element(a: &NdArray, numpy: bool, out: &mut Vec<Nested>) -> Result<()> {
    if a.ndim() > 0 {
        for i in 0..a.shape()[0] {
            flatten_element(&a.i(i)?, true, out)?;
        }
        return Ok(());
    }
    match (a.dtype().num(), numpy) {
        (TypeNum::Void, false) if a.dtype().has_fields() => {
            for name in field_names(a.dtype()) {
                flatten_element(&a.field_view(&name)?, false, out)?;
            }
        }
        (_, true) => out.push(Nested::Scalars(a.clone())),
        (_, false) => out.push(python_value(a)?),
    }
    Ok(())
}

/// The rows that the records in `a`, an array with one dimension, become.
fn flatten_records(a: &NdArray) -> Result<Nested> {
    let mut rows = Vec::with_capacity(a.size());
    for i in 0..a.size() {
        let element = a.i(i)?;
        let mut row = Vec::new();
        match element.to_scalar()? {
            Scalar::Void(v) if v.dtype().has_fields() => {
                flatten_element(&element, false, &mut row)?;
            }
            // Texts can be iterated over as well.
            Scalar::Str(v) => {
                let char = |&c: &u32| Nested::Values(NdArray::from_scalar(&Scalar::Str(vec![c])));
                row.extend(v.iter().map(char));
            }
            Scalar::Bytes(v) => row.extend(v.iter().map(|&b| PyInt::from(b as i64).into_nested())),
            Scalar::Void(v) if v.dtype().num() == TypeNum::Void => {
                let bytes = v.tobytes(Order::C)?;
                row.extend(bytes.iter().map(|&b| PyInt::from(b as i64).into_nested()));
            }
            Scalar::Object(v) => {
                let class = object::runtime().type_name(&object_item(&v)?);
                bail!(Type, "'{class}' object is not iterable");
            }
            v => return Err(not_iterable(&element, &v)?),
        }
        rows.push(Nested::Tuple(row));
    }
    Ok(Nested::List(rows))
}

fn not_iterable(element: &NdArray, v: &Scalar) -> Result<rustynumpy_core::Error> {
    let name = match v {
        Scalar::LongDouble(_) => "numpy.longdouble".to_owned(),
        Scalar::CLongDouble(_) => "numpy.clongdouble".to_owned(),
        Scalar::DateTime(..) | Scalar::TimeDelta(..) => {
            let text = item_repr(element)?;
            match text.split_once('(') {
                Some((class, _)) => class.to_owned(),
                None if text == "None" => "NoneType".to_owned(),
                None => "int".to_owned(),
            }
        }
        v => match element.dtype().kind() {
            'b' => "bool".to_owned(),
            'f' => "float".to_owned(),
            'c' => "complex".to_owned(),
            'i' | 'u' => "int".to_owned(),
            _ => v.num().name().to_owned(),
        },
    };
    Ok(err!(Type, "'{name}' object is not iterable"))
}

/// The fields of a structured array as a new last axis, also those inside of other fields and
/// the elements of subarrays. The dtype is one that all of them can be converted to. The result is
/// a masked array ([`MaskedValue::Array`]) for a masked array, and a plain one
/// ([`MaskedValue::Value`]) otherwise.
///
/// ```
/// use rustynumpy_core::create::{ArrayOpts, array_with};
/// use rustynumpy_ma::array::flatten_structured_array;
/// let opts = ArrayOpts { dtype: Some("i8, f8".parse()?), ..Default::default() };
/// let a = array_with([(1, 1.5), (2, 2.5)], &opts)?;
/// let flat = flatten_structured_array(&a)?;
/// assert_eq!(flat.data().to_vec::<f64>()?, [1.0, 1.5, 2.0, 2.5]);
/// assert_eq!(flat.data().shape(), [2, 2]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn flatten_structured_array(a: impl Into<MaArg>) -> Result<MaskedValue> {
    let a = a.into();
    let data = a.to_ndarray()?;
    // Several axes in front come back at the end.
    let reshape = |out: NdArray| {
        if data.ndim() <= 1 {
            return Ok(out);
        }
        let shape: Vec<usize> = [data.shape(), &out.shape()[1..]].concat();
        out.reshape(shape)
    };
    let flat = create::array(flatten_records(&data.ravel()?)?)?;
    if a.as_masked_array().is_none() {
        return Ok(MaskedValue::Value(reshape(flat)?));
    }
    let mask = create::array(flatten_records(&getmaskarray(&a)?.ravel()?)?)?;
    // Without elements, this is an array of floats in NumPy.
    let mask = if mask.size() == 0 { mask.astype(DType::BOOL)? } else { mask };
    let mut out = MaskedArray::from_ndarray(reshape(flat)?)?;
    out.set_raw_mask(reshape(mask)?);
    Ok(out.into())
}
