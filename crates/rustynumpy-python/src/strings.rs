//! String functions of the module (`multiarraymodule.c`, `string_ufuncs.cpp`).

use crate::array::ctors::{Layout, Options, allocate, array_arg, as_any_array};
use crate::array::element;
use crate::descr::construct::from_object;
use crate::iter::{broadcast, flatiter, nditer};
use crate::prelude::*;
use crate::support::convert::{bool_arg, is_sequence, text_or_buffer};
use pyo3::exceptions::{PyTypeError, PyValueError};
use rustynumpy_core::dims::check_flat_ndim;
use rustynumpy_core::strings;

/// `np.char.compare_chararrays(a1, a2, cmp, rstrip)`
pub fn compare_chararrays<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (a, b, cmp, rstrip) = args.parse_c_with(
        "compare_chararrays",
        ["a1", "a2", "cmp", "rstrip"],
        [],
        |[a, b, cmp, rstrip], []| {
            let (a, b) = (a?, b?);
            let cmp = text_or_buffer(cmp?, "compare_chararrays", 3)?;
            Ok((a, b, cmp, bool_arg(Some(rstrip?), false)?))
        },
    )?;
    let op = strings::comparison_from_str(&String::from_utf8_lossy(cmp.bytes())).or_raise()?;
    let (a, b) = (as_any_array(a)?, as_any_array(b)?);
    // SAFETY: the arrays are alive.
    let equal = unsafe { strings::compare_chararrays(&a.raw(), &b.raw(), op, rstrip).or_raise()? };
    match equal {
        Some(equal) => Ok(nditer::output_for(py, equal, [&a, &b])?.into_any()),
        None => Ok(py.NotImplemented().into_bound(py)),
    }
}

/// The largest number of arguments of a string method, including the string
/// (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

/// `_vec_string(array, type, method, args=())`: calls a method of `str` or `bytes` for
/// each element. Keyword arguments are ignored.
pub fn vec_string<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let args = Args::from_slice(py, args.positional);
    args.between("", 3, 4)?;
    let array = array_arg(&args.positional[0])?;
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
        if !is_sequence(more) {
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
        let more = (0..count).map(|i| more.get_item(i));
        let more = more.collect::<PyResult<Vec<_>>>()?;
        check_flat_ndim(arrays[0].ndim()).or_raise()?;
        for obj in &more {
            broadcast::add_operand(&mut arrays, obj)?;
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
