//! String functions of the module (`multiarraymodule.c`, `string_ufuncs.cpp`).

use crate::array::ctors::{
    Layout, Options, Requirements, Wanted, allocate, as_any_array, from_any,
};
use crate::array::element;
use crate::descr::construct::from_object;
use crate::iter::flatiter;
use crate::prelude::*;
use crate::support::convert::{bool_arg, with_bytes};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::strings;

/// `np.char.compare_chararrays(a1, a2, cmp, rstrip)`
pub fn compare_chararrays<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([a, b, cmp, rstrip], []) =
        args.parse_c("compare_chararrays", ["a1", "a2", "cmp", "rstrip"], [])?;
    let cmp = with_bytes(cmp, "compare_chararrays", 3, |cmp| {
        Ok(String::from_utf8_lossy(cmp).into_owned())
    })?;
    let rstrip = bool_arg(Some(rstrip), false)?;
    let op = strings::comparison_from_str(&cmp).or_raise()?;
    let (a, b) = (as_any_array(a)?, as_any_array(b)?);
    // SAFETY: the arrays are alive.
    let equal = unsafe { strings::compare_chararrays(&a.raw(), &b.raw(), op, rstrip).or_raise()? };
    match equal {
        Some(equal) => Ok(PyArray::from_allocated(py, equal)?.into_any()),
        None => Ok(py.NotImplemented().into_bound(py)),
    }
}

/// The largest number of arguments of a string method, including the string
/// (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

/// `_vec_string(array, type, method, args=())`: calls a method of `str` or `bytes` for
/// each element.
pub fn vec_string<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.between("", 3, 4)?;
    let array = match args.positional[0].cast::<PyArray>() {
        Ok(array) => array.clone(),
        Err(_) => {
            from_any(
                &args.positional[0],
                &Wanted::ANYTHING,
                0,
                0,
                ArrayFlags::CARRAY_RO.into(),
            )?
            .0
        }
    };
    let descr = from_object(&args.positional[1], false)?;
    let class = match array.dtype().num() {
        TypeNum::String => py.get_type::<PyBytes>(),
        TypeNum::Unicode | TypeNum::VString => py.get_type::<PyString>(),
        _ => return Err(PyTypeError::new_err("string operation on non-string array")),
    };
    let method = class.getattr(args.positional[2].cast::<PyString>().map_err(|_| {
        let found = crate::support::type_name_of(&args.positional[2]);
        PyTypeError::new_err(format!("attribute name must be string, not '{found}'"))
    })?)?;

    let mut arrays = vec![array];
    if let Some(more) = args.positional.get(3) {
        // SAFETY: a plain check.
        if unsafe { ffi::PySequence_Check(more.as_ptr()) } == 0 {
            return Err(PyTypeError::new_err(
                "'args' must be a sequence of arguments",
            ));
        }
        let count = more.len()?;
        if count + 1 > MAXARGS {
            return Err(PyValueError::new_err(format!(
                "len(args) must be < {}",
                MAXARGS - 1
            )));
        }
        for i in 0..count {
            arrays.push(
                from_any(
                    &more.get_item(i)?,
                    &Wanted::ANYTHING,
                    0,
                    0,
                    Requirements::NONE,
                )?
                .0,
            );
        }
    }
    let raws: Vec<_> = arrays.iter().map(|array| array.raw()).collect();
    let shape =
        rustynumpy_core::index::broadcast(&raws.iter().map(|raw| &**raw).collect::<Vec<_>>())
            .or_raise()?;
    let iters = arrays
        .iter()
        .map(|array| flatiter::broadcast(array, &shape));
    let iters = iters.collect::<PyResult<Vec<_>>>()?;
    let result = allocate(py, descr.dtype(), &shape, Layout::C, Options::default())?;
    element::for_each(&result.raw(), |place| {
        let items = iters
            .iter()
            .map(|iter| iter.call_method0(intern!(py, "__next__")));
        let items = items.collect::<PyResult<SmallVec<[_; 4]>>>()?;
        let item = method.call1(PyTuple::new(py, items)?)?;
        // SAFETY: an element of a new array.
        unsafe { element::setitem(result.dtype(), &item, place) }.map_err(|_| {
            PyTypeError::new_err("result array type does not match underlying function")
        })
    })?;
    Ok(result.into_any())
}
