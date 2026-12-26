//! Functions of the module for arrays of strings (`compare_chararrays` and `_vec_string` in
//! `_core/src/multiarray/multiarraymodule.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PySequence, PyString, PyTuple};
use rustynumpy_core::args::MAXARGS;
use rustynumpy_core::create;
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::iter::{Broadcast, BroadcastArgs, FlatIter};
use rustynumpy_core::strings::chararray;

use crate::array::{self, make};
use crate::coerce;
use crate::dtype;
use crate::nditer::flat;
use crate::parse_tuple;
use crate::runtime::args::{boolean, optional, required, sized_text, with};
use crate::runtime::{Object, OrRaise};

/// `_vec_string(array, dtype, name, args=())`: call the method `name` of `str` or `bytes` with each
/// element and the elements of `args` next to it.
pub fn vec_string<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    _kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, c"O&O&O|O",
        strings: with(|o| coerce::from_any(o, None)),
        dtype: with(|o| Ok((dtype::from_object(o)?, o.clone()))),
        name: required(),
        others: optional(),
    );
    let (Some(strings), Some((dtype, given))) = (strings, dtype) else {
        return Err(PyTypeError::new_err("_vec_string needs an array and a dtype"));
    };
    let handle = array::this(&strings).handle();
    let method = match handle.dtype().num() {
        TypeNum::String => py
            .get_type::<PyBytes>()
            .as_any()
            .getattr(name.cast::<PyString>().map_err(|_| no_name(&name))?)?,
        TypeNum::Unicode | TypeNum::VString => py
            .get_type::<PyString>()
            .as_any()
            .getattr(name.cast::<PyString>().map_err(|_| no_name(&name))?)?,
        _ => return Err(PyTypeError::new_err("string operation on non-string array")),
    };

    let mut arrays = vec![strings];
    if let Some(others) = others {
        // SAFETY: a valid object.
        if unsafe { ffi::PySequence_Check(others.as_ptr()) } == 0 {
            return Err(PyTypeError::new_err("'args' must be a sequence of arguments"));
        }
        // SAFETY: just checked.
        let others = unsafe { others.cast_unchecked::<PySequence>() };
        let length = others.len()?;
        if length + 1 > MAXARGS {
            return Err(PyValueError::new_err(format!("len(args) must be < {}", MAXARGS - 1)));
        }
        for i in 0..length {
            arrays.push(coerce::from_any(&others.get_item(i)?, None)?);
        }
    }
    let iters =
        arrays.iter().try_fold(BroadcastArgs::new(), |args, a| args.array(array::this(a).handle()));
    let inputs = Broadcast::from_args(iters.or_raise()?).or_raise()?;
    let made = create::empty(inputs.shape(), &dtype).or_raise()?;
    let result = array::new(py, made.clone())?;
    make::keep_dtype_object(&result, &given);

    let output = FlatIter::new(&made).or_raise()?;
    while let (Some(items), Some(place)) = (inputs.next_ptrs(), output.next_ptr()) {
        let items = inputs.iters().iter().zip(&arrays).zip(items.or_raise()?);
        let values = items
            // SAFETY: the address of an element of the iterator.
            .map(|((iter, array), at)| unsafe { flat::scalar(iter, array, at) })
            .collect::<PyResult<Vec<_>>>()?;
        let value = method.call1(PyTuple::new(py, values)?)?;
        // SAFETY: the address of an element of the new array.
        unsafe { coerce::store(&value, &made, place) }.map_err(|_| {
            PyTypeError::new_err("result array type does not match underlying function")
        })?;
    }
    Ok(result)
}

/// The error of `getattr` for a name that is no string.
fn no_name(name: &Object<'_>) -> PyErr {
    PyTypeError::new_err(format!(
        "attribute name must be string, not '{}'",
        crate::runtime::objects::type_name(name)
    ))
}

/// `compare_chararrays(a1, a2, cmp, rstrip)`
pub fn compare_chararrays<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"OOs#O&:compare_chararrays", [c"a1", c"a2", c"cmp", c"rstrip"],
        a: required(), b: required(), operator: sized_text(), rstrip: with(boolean));
    let operator = String::from_utf8_lossy(operator.unwrap_or_default());
    // Wrong operators are reported before anything is converted.
    if !["==", "!=", "<", ">", "<=", ">="].contains(&&*operator) {
        return Err(PyValueError::new_err("comparison must be '==', '!=', '<', '>', '<=', '>='"));
    }
    let (a, b) = (coerce::to_array(&a, None)?, coerce::to_array(&b, None)?);
    let rstrip = rstrip.unwrap_or(false);
    match chararray::compare_chararrays(&a, &b, &operator, rstrip).or_raise()? {
        Some(result) => array::new(slf.py(), result),
        None => Ok(slf.py().NotImplemented().into_bound(slf.py())),
    }
}
