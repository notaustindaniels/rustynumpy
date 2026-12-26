//! Items of `numpy.void` (`voidtype_subscript`, `voidtype_ass_subscript`, `voidtype_getfield` and
//! others in `_core/src/multiarray/scalartypes.c.src`). Scalars with fields share the memory of the
//! array they come from, and assignments to them change it.

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyString, PyTuple};
use rustynumpy_core::array::ArrayFlags;
use rustynumpy_core::dtype::{DType, Field, TypeNum};

use super::layout::Void;
use super::{from_ptr, generic, to_array_object};
use crate::array::{flags, scalar_or_array};
use crate::runtime::args::int_from_index;
use crate::runtime::{Method, Object, Property, Slot, slot};

fn dtype_of<'a>(object: &'a Object<'_>) -> &'a DType {
    match Void::of(object) {
        Some(void) => void.element().dtype(),
        None => unreachable!("the slots of `numpy.void` are only called with its instances"),
    }
}

/// `len(scalar)`: the number of fields.
pub(super) fn length(object: &Object<'_>) -> PyResult<isize> {
    Ok(dtype_of(object).fields().map_or(0, |fields| fields.len() as isize))
}

/// The place of a field that may count from the end.
fn place_of(object: &Object<'_>, i: isize) -> PyResult<usize> {
    let Some(fields) = dtype_of(object).fields() else {
        return Err(PyIndexError::new_err("can't index void scalar without fields"));
    };
    let n = fields.len() as isize;
    let at = if i < 0 { i.wrapping_add(n) } else { i };
    match usize::try_from(at) {
        Ok(at) if at < fields.len() => Ok(at),
        // The message prints a C `int`.
        _ => Err(PyIndexError::new_err(format!("invalid index ({})", at as i32))),
    }
}

/// The value of a field. `None` if it has parts of its own, which stay connected to the array.
fn simple_field<'py>(object: &Object<'py>, field: &Field) -> Option<PyResult<Object<'py>>> {
    let element = Void::of(object)?.element();
    let num = field.dtype.num();
    if num == TypeNum::Void {
        return None;
    }
    // SAFETY: fields lie inside of the element. Only fields of the type `void` need an array.
    Some(unsafe { from_ptr(&field.dtype, element.data_ptr().add(field.offset), object) })
}

/// The name of a field given by its place, which may count from the end.
fn name_at<'py>(object: &Object<'py>, i: isize) -> PyResult<Object<'py>> {
    let at = place_of(object, i)?;
    match Void::of(object) {
        Some(void) => {
            void.dtype(object.py()).getattr(pyo3::intern!(object.py(), "names"))?.get_item(at)
        }
        None => unreachable!("the type was checked"),
    }
}

/// `scalar[i]` for a number
pub(super) fn item<'py>(object: &Object<'py>, i: isize) -> PyResult<Object<'py>> {
    let at = place_of(object, i)?;
    let fields = dtype_of(object).fields().unwrap_or(&[]);
    match simple_field(object, &fields[at]) {
        Some(value) => value,
        None => subscript(object, &name_at(object, i)?),
    }
}

/// `scalar[index]`: a field by its number or its name, or anything that arrays without dimensions
/// understand.
fn subscript<'py>(object: &Object<'py>, index: &Object<'py>) -> PyResult<Object<'py>> {
    if dtype_of(object).has_fields()
        && let Ok(i) = int_from_index(index)
    {
        return item(object, i);
    }
    if let Ok(name) = index.cast_exact::<PyString>()
        && let Ok(name) = name.to_str()
        && let Some(field) = dtype_of(object).field(name)
        && let Some(value) = simple_field(object, field)
    {
        return value;
    }
    let array = to_array_object(object)?;
    if index.is(object.py().Ellipsis()) {
        return Ok(array);
    }
    scalar_or_array(array.get_item(index)?)
}

/// `scalar[index] = value` for a field; `None` deletes it, which is an error.
fn assign<'py>(
    object: &Object<'py>,
    index: &Object<'py>,
    value: Option<&Object<'py>>,
) -> PyResult<()> {
    if !dtype_of(object).has_fields() {
        return Err(PyIndexError::new_err("can't index void scalar without fields"));
    }
    let Some(new) = value else {
        return Err(PyValueError::new_err("cannot delete scalar field"));
    };
    if !index.is_instance_of::<PyString>() {
        let i = int_from_index(index).map_err(|_| PyIndexError::new_err("invalid index"))?;
        return assign(object, &name_at(object, i)?, value);
    }
    // The value must not be broadcast to more elements, as `array[name] = value` would do.
    let field = to_array_object(object)?.get_item(index)?;
    field.set_item(PyTuple::empty(object.py()), new)
}

/// `setfield(value, dtype, offset=0)`. The arguments after the first are those of `getfield` of an
/// array, which checks them, and whether objects would be overwritten.
fn setfield<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let args = args.cast::<PyTuple>()?;
    let value = args.get_item(0)?;
    let kwargs = kwargs.map(|kwargs| kwargs.cast::<PyDict>()).transpose()?;
    let getfield = to_array_object(slf)?.getattr(intern!(py, "getfield"))?;
    let field = getfield.call(args.get_slice(1, 3), kwargs)?;
    field.set_item(PyTuple::empty(py), value)?;
    Ok(py.None().into_bound(py))
}

pub(super) static SLOTS: &[Slot] = &[
    slot::mp_length(length),
    slot::mp_subscript(subscript),
    slot::mp_ass_subscript(assign),
    slot::sq_length(length),
    slot::sq_item(item),
    slot::sq_ass_item(|slf, i, value| assign(slf, &name_at(slf, i)?, value)),
];

pub(super) static METHODS: &[Method] = &[
    Method::varargs_keywords(c"getfield", |slf, args, kwargs| {
        generic::forward(slf, c"getfield", Some(args), kwargs)
    }),
    Method::varargs_keywords(c"setfield", setfield),
];

pub(super) static PROPERTIES: &[Property] = &[
    Property::read_only(c"flags", |slf| {
        let own = Void::of(slf).map_or(ArrayFlags::SCALAR, Void::flags);
        flags::of_scalar(slf.py(), own)
    })
    .doc(c"integer value of flags"),
    Property::read_only(c"dtype", super::dtype_object_of).doc(c"dtype object"),
    Property::read_only(c"base", |slf| {
        let py = slf.py();
        let base = Void::of(slf).and_then(|void| void.base(py));
        Ok(base.unwrap_or_else(|| py.None().into_bound(py)))
    })
    .doc(c"base object"),
];
