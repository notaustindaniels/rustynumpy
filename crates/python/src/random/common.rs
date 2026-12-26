//! Python objects as arguments of the functions that the random crate shares with the methods of
//! `Generator` and `RandomState`: parameters, `size` and `out`, bit generators, and the results.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyFloat, PyInt, PyTuple};
use rustynumpy_core::Result as CoreResult;
use rustynumpy_core::args::{Casting, Dims};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::common::{Argument, Drawn, SizeArg, Stream, check_output};

use super::arrays::{index, is_scalar, product_is_zero, rows, with_last};
use super::convert;
use super::cyfunction::Call;
use super::source::{Bits, Source};
use crate::runtime::{Object, OrCore, OrRaise};
use crate::{array, coerce, scalars};

/// Any object as a parameter or as `size`.
#[repr(transparent)]
pub struct Given<'py>(Object<'py>);

/// An object as an argument for the random crate.
pub fn given<'a, 'py>(object: &'a Object<'py>) -> &'a Given<'py> {
    // SAFETY: the type has the representation of its only field.
    unsafe { &*std::ptr::from_ref(object).cast::<Given<'py>>() }
}

/// An argument that need not be there.
pub fn optional<'a>(object: Option<&'a Object<'_>>) -> Option<&'a dyn Argument> {
    object.map(|object| given(object) as &dyn Argument)
}

/// The argument `size`.
pub fn size_arg<'a>(object: Option<&'a Object<'_>>) -> Option<&'a dyn SizeArg> {
    object.map(|object| given(object) as &dyn SizeArg)
}

impl Argument for Given<'_> {
    #[inline]
    fn is_number(&self) -> bool {
        self.0.is_exact_instance_of::<PyFloat>() || self.0.is_exact_instance_of::<PyInt>()
    }
    fn to_array(&self, dtype: &DType, casting: Casting) -> CoreResult<NdArray> {
        convert::to_array(&self.0, dtype, casting).or_core()
    }
    #[inline]
    fn to_f64(&self) -> CoreResult<f64> {
        convert::double(&self.0).or_core()
    }
    #[inline]
    fn to_i64(&self) -> CoreResult<i64> {
        convert::int64(&self.0).or_core()
    }
    fn as_array(&self) -> CoreResult<NdArray> {
        coerce::to_array(&self.0, None).or_core()
    }
    fn integer(&self) -> Option<i128> {
        let is_int = self.0.is_exact_instance_of::<PyInt>();
        is_int.then(|| self.0.extract::<i64>().ok()).flatten().map(i128::from)
    }
    fn whole_numbers(&self, array: &NdArray) -> CoreResult<Vec<i128>> {
        whole_numbers(self.0.py(), array).or_core()
    }
}

/// `int(x)` for each element of an array.
fn whole_numbers(py: Python<'_>, array: &NdArray) -> PyResult<Vec<i128>> {
    let int = |object: &Object<'_>| saturate(&py.get_type::<PyInt>().call1((object,))?);
    if array.ndim() == 0 {
        return Ok(vec![int(&array::new(py, array.clone())?)?]);
    }
    let flat = array::new(py, array.reshape(-1).or_raise()?)?;
    let mut made = Vec::with_capacity(array.size());
    for i in 0..array.size() {
        let item = flat.get_item(i)?;
        let item = match array::is_array(&item) {
            // What stands for a scalar.
            true => item.call_method0(intern!(py, "item"))?,
            false => item,
        };
        made.push(int(&item)?);
    }
    Ok(made)
}

/// The value of an `int`, or the smallest or largest `i128`: no limit is that large.
pub fn saturate(value: &Object<'_>) -> PyResult<i128> {
    match value.extract::<i128>() {
        Ok(value) => Ok(value),
        Err(_) if value.lt(0)? => Ok(i128::MIN),
        Err(_) => Ok(i128::MAX),
    }
}

/// `size` as a tuple: its items, or itself if it is an integer.
fn as_tuple<'py>(size: &Object<'py>) -> PyResult<Bound<'py, PyTuple>> {
    let py = size.py();
    match size.try_iter() {
        Ok(items) => PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?),
        Err(error) if error.is_instance_of::<PyTypeError>(py) => PyTuple::new(py, [size]),
        Err(error) => Err(error),
    }
}

impl SizeArg for Given<'_> {
    fn dims(&self) -> CoreResult<Dims> {
        convert::shape(&self.0).or_core()
    }
    fn with_last(&self, d: usize) -> CoreResult<Dims> {
        rows(&self.0, d).and_then(|shape| convert::shape(shape.as_any())).or_core()
    }
    fn is_empty(&self) -> CoreResult<bool> {
        product_is_zero(&self.0).or_core()
    }
    fn matches(&self, shape: &[usize]) -> CoreResult<bool> {
        let equal = |size: Bound<'_, PyTuple>| size.eq(PyTuple::new(self.0.py(), shape)?);
        as_tuple(&self.0).and_then(equal).or_core()
    }
    fn text(&self) -> CoreResult<String> {
        let text = |size: Bound<'_, PyTuple>| Ok(size.str()?.to_string_lossy().into_owned());
        as_tuple(&self.0).and_then(text).or_core()
    }
}

/// `size` in `multinomial`, where `operator.index` decides whether it is an integer.
pub struct IndexSize<'a, 'py>(pub &'a Object<'py>);

impl IndexSize<'_, '_> {
    fn normal(&self) -> PyResult<Bound<'_, PyTuple>> {
        match index(self.0) {
            Ok(size) => PyTuple::new(self.0.py(), [size]),
            Err(_) => PyTuple::new(self.0.py(), self.0.try_iter()?.collect::<PyResult<Vec<_>>>()?),
        }
    }
}

impl SizeArg for IndexSize<'_, '_> {
    fn dims(&self) -> CoreResult<Dims> {
        given(self.0).dims()
    }
    fn with_last(&self, d: usize) -> CoreResult<Dims> {
        given(self.0).with_last(d)
    }
    fn is_empty(&self) -> CoreResult<bool> {
        given(self.0).is_empty()
    }
    fn matches(&self, shape: &[usize]) -> CoreResult<bool> {
        let equal = |size: Bound<'_, PyTuple>| size.eq(PyTuple::new(self.0.py(), shape)?);
        self.normal().and_then(equal).or_core()
    }
    fn text(&self) -> CoreResult<String> {
        Ok(self.0.str().or_core()?.to_string_lossy().into_owned())
    }
}

/// `size` in `multivariate_hypergeometric`, where `np.isscalar` decides that.
pub struct ScalarSize<'a, 'py>(pub &'a Object<'py>);

impl SizeArg for ScalarSize<'_, '_> {
    fn dims(&self) -> CoreResult<Dims> {
        given(self.0).dims()
    }
    fn with_last(&self, d: usize) -> CoreResult<Dims> {
        let shape = match is_scalar(self.0) {
            true => (self.0, d).into_pyobject(self.0.py()),
            false => with_last(self.0, d),
        };
        shape.and_then(|shape| convert::shape(shape.as_any())).or_core()
    }
    fn is_empty(&self) -> CoreResult<bool> {
        given(self.0).is_empty()
    }
    fn matches(&self, shape: &[usize]) -> CoreResult<bool> {
        given(self.0).matches(shape)
    }
    fn text(&self) -> CoreResult<String> {
        given(self.0).text()
    }
}

/// The bit generator of an object, for functions of the random crate.
pub struct Draws<'a, 'py> {
    pub source: &'a Source,
    pub py: Python<'py>,
}

impl Stream for Draws<'_, '_> {
    type Bits = Bits;

    #[inline]
    fn locked<R>(&self, body: impl FnOnce(&mut Bits) -> CoreResult<R>) -> CoreResult<R> {
        self.draw(body)?
    }

    #[inline]
    fn draw<R>(&self, body: impl FnOnce(&mut Bits) -> R) -> CoreResult<R> {
        self.source.locked(self.py, |bits| Ok(body(bits))).or_core()
    }
}

/// The arguments of a method as those of a function of the random crate.
pub struct Arguments<'c, 'a, 'py>(pub &'c Call<'a, 'py>);

impl<'a> Arguments<'_, 'a, '_> {
    pub fn required(&self, i: usize) -> &'a dyn Argument {
        given(self.0.required(i))
    }
    /// An argument with a default value.
    pub fn optional(&self, i: usize) -> Option<&'a dyn Argument> {
        optional(self.0.get(i))
    }
    /// The argument `size`.
    pub fn size(&self, i: usize) -> Option<&'a dyn SizeArg> {
        size_arg(self.0.given(i))
    }
}

/// What a method has drawn as the object that it returns: a number, a new array, or `out`.
#[inline]
pub fn finish<'py>(
    py: Python<'py>,
    drawn: CoreResult<Drawn>,
    out: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    match drawn.or_raise()? {
        Drawn::Float(value) => Ok(PyFloat::new(py, value).into_any()),
        Drawn::Single(value) => Ok(PyFloat::new(py, value.into()).into_any()),
        Drawn::Int(value) => Ok(value.into_pyobject(py)?.into_any()),
        Drawn::Scalar(value) => scalars::from_array0d(&array::new(py, value)?),
        Drawn::Array(made) => match out {
            Some(out) => Ok(out.clone()),
            None => array::new(py, made),
        },
    }
}

/// The argument `out` as an array. Other objects are refused.
pub fn out_array(
    out: Option<&Object<'_>>,
    wanted: &DType,
    c_order: bool,
) -> PyResult<Option<NdArray>> {
    let Some(out) = out else { return Ok(None) };
    let array = array::extract(out);
    if array.is_none() {
        check_output(None, wanted, None, c_order).or_raise()?;
    }
    Ok(array)
}

/// `raise ValueError(message)`
pub fn value_error<T>(message: impl Into<String>) -> PyResult<T> {
    Err(PyValueError::new_err(message.into()))
}
