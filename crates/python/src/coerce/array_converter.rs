//! `_array_converter`, with which functions written in Python prepare their arguments
//! (`_core/src/multiarray/array_converter.c`).
//!
//! It remembers which arguments were Python numbers, which a plain `np.asarray` would forget, for
//! the promotion of dtypes and for `__array_wrap__`.

use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyComplex, PyDict, PyFloat, PyInt, PyTuple};
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::dtype::{
    DType, DTypeClass, TypeArg, cast_dtype_to_class, common_instance, promote_classes,
};

use super::Request;
use super::discover::default_dtype;
use super::from_any::{Need, from_any};
use crate::array::wrap::Wrap;
use crate::array::{self, this};
use crate::runtime::args::{any, boolean};
use crate::runtime::types::{data_unchecked, new_instance};
use crate::runtime::{
    Args, Method, Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot,
};
use crate::{dtype, parse_args};

/// More arguments are refused (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

struct Item {
    object: Py<PyAny>,
    /// An `ndarray` or a subclass.
    array: Py<PyAny>,
    class: DTypeClass,
    /// `None` for a Python number, which adapts to the other arguments.
    dtype: Option<DType>,
    was_scalar: bool,
}

struct Converter {
    items: Vec<Item>,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Converter {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &ARRAY_CONVERTER;
}

/// `numpy._core._multiarray_umath._array_converter`
pub static ARRAY_CONVERTER: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy._core._multiarray_umath._array_converter")
        .instances_of::<Converter>()
        .slots(SLOTS)
        .methods(METHODS)
        .properties(PROPERTIES)
        .build(py)
});

static SLOTS: &[Slot] = &[
    slot::tp_new(|class, args, kwargs| {
        if let Some(kwargs) = kwargs
            && !kwargs.cast::<PyDict>()?.is_empty()
        {
            return Err(PyTypeError::new_err("Array creation helper doesn't support keywords."));
        }
        let args = args.cast::<PyTuple>()?;
        if args.len() > MAXARGS {
            return Err(PyRuntimeError::new_err("too many arrays."));
        }
        let items = args.iter().map(|object| convert(&object)).collect::<PyResult<_>>()?;
        new_instance(args.py(), Some(class), Converter { items })
    }),
    slot::sq_length(|slf| Ok(this_converter(slf).items.len() as isize)),
    slot::sq_item(|slf, index| {
        let converter = this_converter(slf);
        let item = usize::try_from(index).ok().and_then(|i| converter.items.get(i));
        let item = item.ok_or_else(|| PyIndexError::new_err("invalid index"))?;
        let shown = match item.dtype {
            None if !converter.only_numbers() => &item.object,
            _ => &item.array,
        };
        Ok(shown.bind(slf.py()).clone())
    }),
];

static METHODS: &[Method] = &[
    Method::fastcall_keywords(c"as_arrays", as_arrays),
    Method::fastcall_keywords(c"result_type", result_type),
    Method::fastcall_keywords(c"wrap", wrap),
];

static PROPERTIES: &[Property] = &[Property::read_only(c"scalar_input", |slf| {
    let items = &this_converter(slf).items;
    Ok(PyTuple::new(slf.py(), items.iter().map(|item| item.was_scalar))?.into_any())
})];

fn this_converter<'a>(slf: &'a Object<'_>) -> &'a Converter {
    // SAFETY: only the methods of the type call this.
    unsafe { data_unchecked(slf) }
}

impl Converter {
    /// Python numbers and nothing else.
    fn only_numbers(&self) -> bool {
        !self.items.is_empty() && self.items.iter().all(|item| item.dtype.is_none())
    }
    fn only_scalars(&self) -> bool {
        !self.items.is_empty() && self.items.iter().all(|item| item.was_scalar)
    }
}

fn convert(object: &Object<'_>) -> PyResult<Item> {
    let (array, was_scalar) = match array::is_array(object) {
        true => (object.clone(), false),
        false => from_any(object, &Request::default(), 0, MAXDIMS, Need::default())?,
    };
    let own = this(&array).borrow().dtype().clone();
    // `npy_mark_tmp_array_if_pyscalar`
    let number = match was_scalar {
        true if object.is_exact_instance_of::<PyInt>() => Some(DTypeClass::PyInt),
        true if object.is_exact_instance_of::<PyFloat>() => Some(DTypeClass::PyFloat),
        true if object.is_exact_instance_of::<PyComplex>() => Some(DTypeClass::PyComplex),
        _ => None,
    };
    Ok(Item {
        object: object.clone().unbind(),
        array: array.unbind(),
        class: number.unwrap_or(own.class()),
        dtype: number.is_none().then_some(own),
        was_scalar,
    })
}

#[derive(Clone, Copy, PartialEq)]
enum Numbers {
    Convert,
    Preserve,
    ConvertIfNoArray,
}

fn numbers_mode(object: &Object<'_>) -> PyResult<Numbers> {
    let modes = [
        ("convert", Numbers::Convert),
        ("preserve", Numbers::Preserve),
        ("convert_if_no_array", Numbers::ConvertIfNoArray),
    ];
    for (name, mode) in modes {
        if object.eq(name)? {
            return Ok(mode);
        }
    }
    Err(PyValueError::new_err(
        "invalid pyscalar mode, must be 'convert', 'preserve', or 'convert_if_no_array' \
         (default).",
    ))
}

/// `converter.as_arrays(*, subok=True, pyscalars="convert_if_no_array")`
fn as_arrays<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "as_arrays",
        subok: "$subok" => boolean; true,
        numbers: "$pyscalars" => numbers_mode; Numbers::ConvertIfNoArray,
    );
    let py = slf.py();
    let converter = this_converter(slf);
    let preserve = match numbers {
        Numbers::Convert => false,
        Numbers::Preserve => true,
        Numbers::ConvertIfNoArray => !converter.only_numbers(),
    };
    let shown = converter.items.iter().map(|item| -> PyResult<Object<'py>> {
        if item.dtype.is_none() && preserve {
            return Ok(item.object.bind(py).clone());
        }
        let array = item.array.bind(py);
        match subok || array::is_exact(array) {
            true => Ok(array.clone()),
            false => plain(array),
        }
    });
    let shown = shown.collect::<PyResult<Vec<_>>>()?;
    Ok(PyTuple::new(py, shown)?.into_any())
}

/// A view that is no subclass (`PyArray_EnsureArray`).
fn plain<'py>(array: &Object<'py>) -> PyResult<Object<'py>> {
    let need = Need { ensure_array: true, ..Need::default() };
    Ok(from_any(array, &Request::default(), 0, MAXDIMS, need)?.0)
}

/// `converter.result_type(extra_dtype=None, ensure_inexact=False)`
fn result_type<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "result_type",
        extra: "|extra_dtype" => dtype::optional_type_arg; None,
        ensure_inexact: "|ensure_inexact" => boolean; false,
    );
    // Texts without a size and dates without a unit only stand for their class.
    let extra = extra.map(|extra| match extra {
        TypeArg::Instance(dtype) => dtype.to_type_arg(),
        class => class,
    });
    let converter = this_converter(slf);
    let mut classes: Vec<DTypeClass> = converter.items.iter().map(|item| item.class).collect();
    let mut dtypes: Vec<DType> =
        converter.items.iter().filter_map(|item| item.dtype.clone()).collect();
    match extra {
        Some(_) if ensure_inexact => {
            return Err(PyTypeError::new_err(
                "extra_dtype and ensure_inexact are mutually exclusive.",
            ));
        }
        Some(TypeArg::Class(class)) => classes.push(class),
        Some(TypeArg::Instance(dtype)) => {
            classes.push(dtype.class());
            dtypes.push(dtype);
        }
        None if ensure_inexact => classes.push(DTypeClass::PyFloat),
        None => {}
    }
    let common = promote_classes(&classes).or_raise()?;
    let mut dtypes = dtypes.iter();
    let first = match dtypes.next() {
        Some(first) => cast_dtype_to_class(first, common).or_raise()?,
        None => default_dtype(common),
    };
    // Classes without parameters have a single dtype, which has no metadata either.
    let result = match common.is_parametric() {
        false if dtypes.len() > 0 => default_dtype(common),
        false => first,
        true => dtypes
            .try_fold(first, |result, dtype| {
                common_instance(&result, &cast_dtype_to_class(dtype, common)?)
            })
            .or_raise()?,
    };
    dtype::object(slf.py(), &result)
}

/// `converter.wrap(array, /, *, to_scalar=None)`: the result with the type that the arguments ask
/// for.
fn wrap<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let converter = this_converter(slf);
    let objects: Vec<_> = converter.items.iter().map(|item| item.object.bind(py).clone()).collect();
    let wrap = Wrap::find(py, &objects)?;
    parse_args!(args, "wrap",
        array: "" => any,
        to_scalar: "$to_scalar" ? any,
    );
    let to_scalar = match to_scalar {
        Some(to_scalar) if !to_scalar.is_none() => to_scalar.is_truthy()?,
        _ => converter.only_scalars(),
    };
    wrap.apply(array, None, None, to_scalar, false)
}
