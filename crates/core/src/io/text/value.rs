//! The Python objects that converters return, and arrays of them.

use crate::array::NdArray;
use crate::create::{ArrayOpts, Nested, array_with, assign_element};
use crate::dtype::{DType, DateTimeUnit, TypeNum};
use crate::dtype_ops::truth_value;
use crate::element::c128;
use crate::error::Result;
use crate::object::{self, ObjectRef};
use crate::pyint::PyInt;
use crate::scalar::Scalar;
use crate::{bail, err};

use super::loadtxt::common_dtype;

/// A value in the form that Python has for it. Most need no memory of their own.
#[derive(Clone, Debug)]
pub(super) enum Value {
    None,
    Bool(bool),
    Int(PyInt),
    Float(f64),
    Complex(c128),
    Str(Vec<u32>),
    Bytes(Vec<u8>),
    /// `np.int64`
    Int64(i64),
    /// `np.uint64`
    UInt64(u64),
    /// `np.longdouble`
    LongDouble(f64),
    /// Whatever a converter of the user returned.
    Other(Box<Nested>),
}

impl From<Nested> for Value {
    fn from(value: Nested) -> Value {
        let a = match value {
            Nested::Values(a) if a.ndim() == 0 => a,
            Nested::Scalars(a) if a.ndim() == 0 && a.dtype().num() == TypeNum::Object => a,
            Nested::Int(v) => return Value::Int(v),
            other => return Value::Other(Box::new(other)),
        };
        // SAFETY: the only element of the array, in native byte order like all `Values`.
        let raw = unsafe { std::slice::from_raw_parts(a.data_ptr(), a.itemsize()) };
        match (a.dtype().num(), a.to_scalar()) {
            // Scalars lack the null characters at the end.
            (TypeNum::String, _) => Value::Bytes(raw.to_vec()),
            (TypeNum::Unicode, _) => {
                let unit = |c: &[u8; 4]| u32::from_ne_bytes(*c);
                Value::Str(raw.as_chunks::<4>().0.iter().map(unit).collect())
            }
            (_, Ok(Scalar::Bool(v))) => Value::Bool(v),
            (_, Ok(Scalar::I64(v))) => Value::Int(v.into()),
            (_, Ok(Scalar::F64(v))) => Value::Float(v),
            (_, Ok(Scalar::C128(v))) => Value::Complex(v),
            (_, Ok(Scalar::Object(o))) if o.as_raw().is_null() => Value::None,
            _ => Value::Other(Box::new(Nested::Values(a))),
        }
    }
}

impl From<Value> for Nested {
    fn from(value: Value) -> Nested {
        let python = |v: Scalar| Nested::Values(NdArray::from_scalar(&v));
        let numpy = |v: Scalar| Nested::Scalars(NdArray::from_scalar(&v));
        match value {
            Value::None => numpy(Scalar::Object(ObjectRef::NONE)),
            Value::Bool(v) => python(Scalar::Bool(v)),
            Value::Int(v) => match v.as_i64() {
                Some(v) => python(Scalar::I64(v)),
                None => Nested::Int(v),
            },
            Value::Float(v) => python(Scalar::F64(v)),
            Value::Complex(v) => python(Scalar::C128(v)),
            Value::Str(v) => python(Scalar::Str(v)),
            Value::Bytes(v) => python(Scalar::Bytes(v)),
            Value::Int64(v) => numpy(Scalar::I64(v)),
            Value::UInt64(v) => numpy(Scalar::U64(v)),
            Value::LongDouble(v) => numpy(Scalar::LongDouble(v)),
            Value::Other(v) => *v,
        }
    }
}

impl Value {
    /// `np.array(value).dtype`
    pub fn dtype(&self) -> Result<DType> {
        Ok(match self {
            Value::None => DType::OBJECT,
            _ => array_with(Nested::from(self.clone()), &ArrayOpts::default())?.dtype().clone(),
        })
    }

    /// `not value`
    pub fn is_false(&self) -> Result<bool> {
        Ok(match self {
            Value::None => true,
            Value::Bool(v) => !v,
            Value::Int(v) => v.is_zero(),
            Value::Float(v) => *v == 0.0,
            Value::Complex(v) => v.re == 0.0 && v.im == 0.0,
            Value::Str(v) => v.is_empty(),
            Value::Bytes(v) => v.is_empty(),
            Value::Int64(v) => *v == 0,
            Value::UInt64(v) => *v == 0,
            Value::LongDouble(v) => *v == 0.0,
            Value::Other(v) => match &**v {
                Nested::List(v) | Nested::Tuple(v) => v.is_empty(),
                Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => !truth_value(a)?,
                Nested::Int(v) => v.is_zero(),
            },
        })
    }

    /// `type(value).__name__`, with the module for NumPy's types.
    pub fn type_name(&self) -> String {
        let name = match self {
            Value::None => "NoneType",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Complex(_) => "complex",
            Value::Str(_) => "str",
            Value::Bytes(_) => "bytes",
            Value::Int64(_) => "numpy.int64",
            Value::UInt64(_) => "numpy.uint64",
            Value::LongDouble(_) => "numpy.longdouble",
            Value::Other(v) => match &**v {
                Nested::List(_) => "list",
                Nested::Tuple(_) => "tuple",
                Nested::Array(_) => "numpy.ndarray",
                Nested::Int(_) => "int",
                Nested::Values(a) | Nested::Scalars(a) if a.ndim() > 0 => "list",
                Nested::Values(a) | Nested::Scalars(a) => match a.to_scalar() {
                    Ok(Scalar::Object(o)) => return object::runtime().type_name(&o),
                    _ => return format!("numpy.{}", a.dtype().scalar_name()),
                },
            },
        };
        name.to_owned()
    }

    /// `len(value)`
    pub fn len(&self) -> Result<usize> {
        match self {
            Value::Str(v) => return Ok(v.len()),
            Value::Bytes(v) => return Ok(v.len()),
            Value::Other(v) => match &**v {
                Nested::List(v) | Nested::Tuple(v) => return Ok(v.len()),
                Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) if a.ndim() > 0 => {
                    return Ok(a.shape()[0]);
                }
                Nested::Array(_) => bail!(Type, "len() of unsized object"),
                Nested::Values(a) | Nested::Scalars(a) => match a.to_scalar()? {
                    Scalar::Str(v) => return Ok(v.len()),
                    Scalar::Bytes(v) => return Ok(v.len()),
                    _ => {}
                },
                Nested::Int(_) => {}
            },
            _ => {}
        }
        Err(err!(Type, "object of type '{}' has no len()", self.type_name()))
    }

    /// Is it an element rather than a list of them?
    fn is_single(&self) -> bool {
        match self {
            Value::Other(v) => match &**v {
                Nested::List(_) | Nested::Tuple(_) => false,
                Nested::Array(a) | Nested::Scalars(a) | Nested::Values(a) => a.ndim() == 0,
                Nested::Int(_) => true,
            },
            _ => true,
        }
    }

    /// Write the value to the element at byte `at` of `array`, as `np.array` does.
    ///
    /// # Safety
    /// `array` must be new, contiguous and writeable, with an element of `dtype` there.
    unsafe fn store(&self, array: &NdArray, at: usize, dtype: &DType) -> Result<()> {
        debug_assert!(at + dtype.itemsize() <= array.nbytes());
        if let Value::None = self
            && let Some(value) = none_as(dtype)?
        {
            // SAFETY: passed on.
            return unsafe { value.store(array, at, dtype) };
        }
        // SAFETY: the element is in the array.
        let to = unsafe { array.data_ptr().add(at) };
        // SAFETY: as above, and nobody else has a reference to memory of the new array.
        let out = || unsafe { std::slice::from_raw_parts_mut(to, dtype.itemsize()) };
        match (self, dtype.num()) {
            (Value::Bool(v), TypeNum::Bool) => out()[0] = *v as u8,
            (Value::Float(v), TypeNum::Double) if dtype.is_native() => {
                out().copy_from_slice(&v.to_ne_bytes());
            }
            (Value::Int64(v), TypeNum::Long) if dtype.is_native() => {
                out().copy_from_slice(&v.to_ne_bytes());
            }
            (Value::Int(v), TypeNum::Long)
                if dtype.is_native()
                    && let Some(v) = v.as_i64() =>
            {
                out().copy_from_slice(&v.to_ne_bytes());
            }
            (Value::Str(v), TypeNum::Unicode) if dtype.is_native() => {
                let chars = v.iter().copied().chain(std::iter::repeat(0));
                for (out, c) in out().as_chunks_mut::<4>().0.iter_mut().zip(chars) {
                    out.copy_from_slice(&c.to_ne_bytes());
                }
            }
            (Value::Bytes(v), TypeNum::String) => {
                let out = out();
                let len = v.len().min(out.len());
                out[..len].copy_from_slice(&v[..len]);
                out[len..].fill(0);
            }
            _ => {
                // SAFETY: an element of this dtype is there.
                let element =
                    unsafe { array.view_raw(to, dtype.clone(), [][..].into(), [][..].into()) };
                assign_element(&element, &self.clone().into())?;
            }
        }
        Ok(())
    }
}

/// What `None` becomes in an array of `dtype`. It is the default for texts whose type nobody knows,
/// so this has to work without an object runtime. `None` for dtypes that need one.
fn none_as(dtype: &DType) -> Result<Option<Value>> {
    Ok(Some(match dtype.num() {
        TypeNum::Bool => Value::Bool(false),
        n if n.is_integer() => bail!(
            Type,
            "int() argument must be a string, a bytes-like object or a real number, not 'NoneType'"
        ),
        n if n.is_float() => Value::Float(f64::NAN),
        n if n.is_complex() => Value::Complex(c128::new(f64::NAN, f64::NAN)),
        TypeNum::String => Value::Bytes(b"None".to_vec()),
        TypeNum::Unicode => Value::Str("None".chars().map(u32::from).collect()),
        TypeNum::Void if dtype.fields().is_none() && dtype.subarray_parts().is_none() => {
            bail!(Type, "a bytes-like object is required, not 'NoneType'")
        }
        _ => return Ok(None),
    }))
}

/// [`none_as`] if the value is `None`.
pub(super) fn from_none(value: &Nested, dtype: &DType) -> Result<Option<Nested>> {
    let is_none = match value {
        Nested::Scalars(a) if a.ndim() == 0 && a.dtype().num() == TypeNum::Object => {
            matches!(a.to_scalar(), Ok(Scalar::Object(o)) if o.as_raw().is_null())
        }
        _ => false,
    };
    Ok(if is_none { none_as(dtype)?.map(Nested::from) } else { None })
}

/// `np.array(rows, dtype)`, where `rows` is a list of tuples that is given by its columns.
pub(super) fn array_of_rows(
    columns: &[Vec<Value>],
    num_rows: usize,
    dtype: &DType,
) -> Result<NdArray> {
    let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
    if num_rows == 0 || columns.is_empty() {
        return array_with(Nested::List(vec![]), &opts);
    }
    let is_simple = columns.iter().flatten().all(Value::is_single);
    let num_columns = columns.len();
    let num_values = num_rows.checked_mul(num_columns).ok_or_else(|| err!(Memory, ""))?;
    match dtype.fields() {
        // Subarrays repeat single values, and fields may need more than one.
        Some(fields)
            if is_simple
                && fields.len() == num_columns
                && fields
                    .iter()
                    .all(|f| f.dtype.fields().is_none() && f.dtype.subarray_parts().is_none()) =>
        {
            let out = NdArray::zeros([num_rows], dtype)?;
            for row in 0..num_rows {
                for (field, column) in fields.iter().zip(columns) {
                    let at = row * dtype.itemsize() + field.offset;
                    // SAFETY: a field of element `row`.
                    unsafe { column[row].store(&out, at, &field.dtype)? };
                }
            }
            Ok(out)
        }
        None if is_simple && dtype.subarray_parts().is_none() && dtype.num() != TypeNum::Void => {
            let dtype = sized_dtype(columns, dtype)?;
            let out = NdArray::zeros([num_rows, num_columns], &dtype)?;
            for i in 0..num_values {
                let value = &columns[i % num_columns][i / num_columns];
                // SAFETY: element `i` of the array.
                unsafe { value.store(&out, i * dtype.itemsize(), &dtype)? };
            }
            Ok(out)
        }
        _ => {
            let row = |i: usize| {
                Nested::Tuple(columns.iter().map(|column| column[i].clone().into()).collect())
            };
            array_with(Nested::List((0..num_rows).map(row).collect()), &opts)
        }
    }
}

/// `dtype` with the length or the unit that the values need, if it has none.
fn sized_dtype(columns: &[Vec<Value>], dtype: &DType) -> Result<DType> {
    let is_text = matches!(dtype.num(), TypeNum::String | TypeNum::Unicode);
    if !(dtype.is_unsized() && is_text) {
        if !dtype.num().is_datetime() || dtype.datetime_meta().base != DateTimeUnit::Generic {
            return Ok(dtype.clone());
        }
        let values: Vec<Nested> = columns.iter().flatten().map(|v| v.clone().into()).collect();
        return common_dtype(&values, dtype);
    }
    let make = |n: usize| {
        if dtype.num() == TypeNum::String { DType::bytes(n) } else { DType::str_(n) }
    };
    let mut width = 1;
    for value in columns.iter().flatten() {
        width = width.max(match value {
            Value::Str(v) => v.len(),
            Value::Bytes(v) => v.len(),
            Value::None => "None".len(),
            other => {
                let one = common_dtype(&[other.clone().into()], dtype)?;
                one.itemsize() / make(1).itemsize()
            }
        });
    }
    Ok(make(width))
}

/// `np.array(text, dtype)`
pub(super) fn array_of_text(text: &[u32], dtype: DType) -> Result<NdArray> {
    let opts = ArrayOpts { dtype: Some(dtype), ..Default::default() };
    array_with(Nested::from(Value::Str(text.to_vec())), &opts)
}

/// `dtype.type(text)` for numbers
pub(super) fn parse_as(text: &[u32], dtype: DType) -> Result<Scalar> {
    array_of_text(text, dtype)?.to_scalar()
}
