//! `_array_converter` (`array_converter.c`): converts the arguments of functions to
//! arrays and their results back to what the arguments were.

use super::ctors::{Requirements, Wanted, ensure_array, from_any};
use super::wrap::{self, Wrap};
use crate::casting::weak_class;
use crate::descr::construct::DTypeArg;
use crate::prelude::*;
use crate::support::convert::bool_arg;
use crate::support::{Instance, StaticType, leak_table};
use pyo3::exceptions::{PyIndexError, PyRuntimeError, PyTypeError, PyValueError};
use rustynumpy_core::dtype::{DTypeClass, promote_classes, promote_to_class};

/// The largest number of arguments (`NPY_MAXARGS`).
const MAXARGS: usize = 64;

pub static TYPE: StaticType = StaticType::new();

/// One of the arguments (`creation_item`).
struct Item {
    object: Py<PyAny>,
    array: Py<PyArray>,
    class: DTypeClass,
    /// Whether this is a Python number, whose dtype depends on the others.
    weak: bool,
    scalar_input: bool,
}

struct State {
    items: SmallVec<[Item; 2]>,
    all_weak: bool,
    all_scalars: bool,
}

fn state<'a>(slf: &'a Obj<'_>) -> &'a State {
    // SAFETY: the functions here are only called for instances of the type.
    unsafe { Instance::<State>::value(slf) }
}

pub fn type_object(py: Python<'_>) -> PyResult<Bound<'_, PyType>> {
    Ok(TYPE.bind(py))
}

fn new<'py>(cls: &Bound<'py, PyType>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    if args.has_keywords() {
        return Err(PyTypeError::new_err(
            "Array creation helper doesn't support keywords.",
        ));
    }
    if args.positional.len() > MAXARGS {
        return Err(PyRuntimeError::new_err("too many arrays."));
    }
    let convert = |object: &Obj<'py>| -> PyResult<Item> {
        let (array, scalar_input) = match object.cast::<PyArray>() {
            Ok(array) => (array.clone(), false),
            Err(_) => from_any(object, &Wanted::ANYTHING, 0, 0, Requirements::NONE)?,
        };
        let weak = if scalar_input {
            weak_class(object)
        } else {
            None
        };
        Ok(Item {
            object: object.clone().unbind(),
            class: weak.unwrap_or(DTypeClass::Num(array.dtype().num())),
            array: array.unbind(),
            weak: weak.is_some(),
            scalar_input,
        })
    };
    let items = args
        .positional
        .iter()
        .map(convert)
        .collect::<PyResult<SmallVec<[Item; 2]>>>()?;
    let state = State {
        all_weak: !items.is_empty() && items.iter().all(|item| item.weak),
        all_scalars: !items.is_empty() && items.iter().all(|item| item.scalar_input),
        items,
    };
    // SAFETY: the layout of the type.
    unsafe { Instance::create(cls, state) }
}

fn scalar_input<'py>(slf: &Obj<'py>) -> PyResult<Obj<'py>> {
    let flags = state(slf).items.iter().map(|item| item.scalar_input);
    Ok(PyTuple::new(slf.py(), flags.collect::<Vec<_>>())?.into_any())
}

/// Whether Python numbers are converted, too (`pyscalar_mode_conv`).
fn converts_python_numbers(state: &State, mode: Option<&Obj<'_>>) -> PyResult<bool> {
    let Some(mode) = mode else {
        return Ok(state.all_weak);
    };
    for (name, convert) in [
        ("convert", true),
        ("preserve", false),
        ("convert_if_no_array", state.all_weak),
    ] {
        if mode.eq(name)? {
            return Ok(convert);
        }
    }
    Err(PyValueError::new_err(
        "invalid pyscalar mode, must be 'convert', 'preserve', or 'convert_if_no_array' (default).",
    ))
}

/// `as_arrays(*, subok=True, pyscalars="convert_if_no_array")`
fn as_arrays<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let state = state(slf);
    let ([], [subok, pyscalars]) =
        args.parse_required("as_arrays", [], ["$subok", "$pyscalars"])?;
    let subok = bool_arg(subok, true)?;
    let convert = converts_python_numbers(state, pyscalars)?;
    let items = state
        .items
        .iter()
        .map(|item| match (item.weak && !convert, subok) {
            (true, _) => Ok(item.object.bind(py).clone()),
            (false, true) => Ok(item.array.bind(py).clone().into_any()),
            (false, false) => Ok(ensure_array(item.array.bind(py).as_any())?.into_any()),
        });
    Ok(PyTuple::new(py, items.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

/// `wrap(result, /, *, to_scalar=None)`
fn wrap<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let state = state(slf);
    let objects: SmallVec<[_; 2]> = state
        .items
        .iter()
        .map(|item| item.object.bind(slf.py()).clone())
        .collect();
    let wrap: Wrap<'py> = wrap::find(&objects)?;
    let ([obj], [to_scalar]) = args.parse_required("wrap", [""], ["$to_scalar"])?;
    let to_scalar = bool_arg(
        to_scalar.filter(|value| !value.is_none()),
        state.all_scalars,
    )?;
    wrap::apply(obj, None, &wrap, None, to_scalar, false)
}

/// `result_type(extra_dtype=None, ensure_inexact=False)`
fn result_type<'py>(slf: &Obj<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let ([], [extra, inexact]) =
        args.parse_required("result_type", [], ["|extra_dtype", "|ensure_inexact"])?;
    let extra = DTypeArg::optional(extra)?.concrete()?;
    let inexact = bool_arg(inexact, false)?;
    let items = &state(slf).items;
    let mut classes: SmallVec<[DTypeClass; 4]> = items.iter().map(|item| item.class).collect();
    let mut dtypes: SmallVec<[DType; 4]> = items
        .iter()
        .filter(|item| !item.weak)
        .map(|item| item.array.bind(py).dtype().clone())
        .collect();
    if inexact {
        if extra.class.is_some() {
            return Err(PyTypeError::new_err(
                "extra_dtype and ensure_inexact are mutually exclusive.",
            ));
        }
        classes.push(DTypeClass::PyFloat);
    }
    classes.extend(extra.class);
    dtypes.extend(extra.descr.map(|descr| descr.dtype().clone()));
    let result = match promote_classes(&classes).or_raise()? {
        DTypeClass::Num(num) if !dtypes.is_empty() => promote_to_class(&dtypes, num).or_raise()?,
        class => class.default_dtype(),
    };
    Ok(PyDescr::from_dtype(py, &result).into_any())
}

fn len(slf: &Obj<'_>) -> PyResult<usize> {
    Ok(state(slf).items.len())
}

fn item<'py>(slf: &Obj<'py>, i: isize) -> PyResult<Obj<'py>> {
    let state = state(slf);
    let item = usize::try_from(i).ok().and_then(|i| state.items.get(i));
    let item = item.ok_or_else(|| PyIndexError::new_err("invalid index"))?;
    Ok(if item.weak && !state.all_weak {
        item.object.bind(slf.py()).clone()
    } else {
        item.array.bind(slf.py()).clone().into_any()
    })
}

pub fn init(py: Python<'_>) -> PyResult<()> {
    // SAFETY: runs once; the slots match the layout.
    unsafe {
        TYPE.ready(
            py,
            qualified!("._core._multiarray_umath._array_converter"),
            size_of::<Instance<State>>(),
            |t| {
                t.tp_new = Some(slot!(new new));
                t.tp_dealloc = Some(slot!(dealloc Instance::<State>::dealloc));
                t.tp_methods = methods!(PyAny {
                    "as_arrays" => as_arrays,
                    "result_type" => result_type,
                    "wrap" => wrap,
                });
                t.tp_getset = getset!(PyAny { "scalar_input" => scalar_input; });
                t.tp_as_sequence = leak_table([ffi::PySequenceMethods {
                    sq_length: Some(slot!(len PyAny, len)),
                    sq_item: Some(slot!(item PyAny, item)),
                    ..std::mem::zeroed()
                }]);
            },
        )
    }
}
