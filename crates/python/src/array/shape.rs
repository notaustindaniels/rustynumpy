//! Methods that change the shape (`_core/src/multiarray/shape.c`, their arguments in `methods.c`).

use pyo3::exceptions::PyValueError;
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::{Axis, NewShape, Order, normalize_axis_index};
use rustynumpy_core::array::{ArrayFlags, NdArray, ReshapeOpts};

use super::{NDARRAY, buffer, create, is_exact, this, view_of, wrap_result};
use crate::coerce::converters::{self, CopyMode};
use crate::runtime::args::{index_or, number, with};
use crate::runtime::{Args, Object, OrRaise};
use crate::{parse_args, parse_tuple};

/// `C` or `F` for `A`, which depends on the array.
fn c_or_f(handle: &NdArray, order: Order) -> Order {
    match order {
        Order::A if handle.flags().fnc() => Order::F,
        Order::A => Order::C,
        order => order,
    }
}

/// `a.copy(order)`, which has the type of `a` (`PyArray_NewCopy`).
pub fn new_copy<'py>(slf: &Object<'py>, order: Order) -> PyResult<Object<'py>> {
    let copy = this(slf).handle().copy_order(order).or_raise()?;
    create(slf.py(), &slf.get_type(), copy, Some(slf), None)
}

/// A dimension list from the positional arguments of `f(n, m)` or `f((n, m))`.
fn dimensions(args: &Bound<'_, PyTuple>) -> PyResult<NewShape> {
    match args.len() {
        1 => converters::shape(&args.get_item(0)?),
        _ => converters::shape(args),
    }
}

/// `reshape(*shape, order='C', copy=None)`
pub(super) fn reshape<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let args = args.cast::<PyTuple>()?;
    let nothing = PyTuple::empty(slf.py());
    parse_tuple!(&nothing, kwargs, c"|$O&O&", [c"order", c"copy"],
        order: with(converters::order), copy: with(converters::copy_mode));
    if args.len() == 1 && args.get_item(0)?.is_none() {
        return view_of(slf, this(slf).handle());
    }
    if args.is_empty() {
        parse_tuple!(args, c"O&:reshape", _shape: with(converters::shape));
    }
    let order = order.flatten().unwrap_or(Order::C);
    reshape_with(slf, &dimensions(args)?, order, copy.unwrap_or(CopyMode::IfNeeded))
}

/// The error of the core crate when only a copy can have the shape.
const NEEDS_COPY: &str = "Unable to avoid creating a copy while reshaping.";

/// `a.reshape(shape, order=order, copy=copy)` (`_reshape_with_copy_arg`). If the elements have to be
/// copied, the result is a view of that copy.
pub fn reshape_with<'py>(
    slf: &Object<'py>,
    shape: &[isize],
    order: Order,
    copy: CopyMode,
) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    let order = c_or_f(&handle, order);
    let view = ReshapeOpts { order, copy: Some(false), ..Default::default() };
    if copy != CopyMode::Always {
        match handle.reshape_with(shape, &view) {
            Ok(result) => return view_of(slf, result),
            Err(error) if copy == CopyMode::Never || error.message() != NEEDS_COPY => {
                return Err(error).or_raise();
            }
            Err(_) => {}
        }
    }
    let copied = new_copy(slf, order)?;
    let result = this(&copied).handle().reshape_with(shape, &view).or_raise()?;
    view_of(&copied, result)
}

/// `ravel(order='C')`
pub(super) fn ravel<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "ravel", order: "|order" => converters::order; None);
    raveled(slf, order.unwrap_or(Order::C))
}

/// `PyArray_Ravel`. The class of `slf` can give the result more dimensions, as `numpy.matrix` does.
pub(crate) fn raveled<'py>(slf: &Object<'py>, order: Order) -> PyResult<Object<'py>> {
    let handle = this(slf).handle();
    let flat = handle.ravel_order(order).or_raise()?;
    match flat.storage().ptr_eq(handle.storage()) {
        true => view_of(slf, flat),
        false => create(slf.py(), &slf.get_type(), flat, Some(slf), None),
    }
}

/// The array and the axis for functions that flatten the array if they get no axis
/// (`PyArray_CheckAxis`). For `ndarray` itself the functions of the core crate do that.
pub(crate) fn check_axis<'py>(
    slf: &Object<'py>,
    axis: Option<isize>,
) -> PyResult<(Object<'py>, Option<isize>)> {
    let ndim = this(slf).borrow().ndim();
    if is_exact(slf) {
        if let Some(axis) = axis {
            normalize_axis_index(axis, ndim.max(1), None).or_raise()?;
        }
        return Ok((slf.clone(), axis));
    }
    let slf = match (ndim, axis) {
        (0, _) | (2.., None) => raveled(slf, Order::C)?,
        _ => slf.clone(),
    };
    let axis = axis.unwrap_or(-1);
    let axis = normalize_axis_index(axis, this(&slf).borrow().ndim(), None).or_raise()?;
    Ok((slf, Some(axis as isize)))
}

/// `flatten(order='C')`
pub(super) fn flatten<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "flatten", order: "|order" => converters::order; None);
    let flat = this(slf).handle().flatten_order(order.unwrap_or(Order::C)).or_raise()?;
    create(slf.py(), &slf.get_type(), flat, Some(slf), None)
}

/// The axes of `axis=` where a tuple is allowed (`PyArray_ConvertMultiAxis`).
pub fn axes(object: Option<&Object<'_>>) -> PyResult<Axis> {
    let c_int = |value: isize| {
        i32::try_from(value).map(|n| n as isize).map_err(|_| {
            pyo3::exceptions::PyOverflowError::new_err("Python int too large to convert to C int")
        })
    };
    match object {
        None => Ok(Axis::None),
        Some(object) if object.is_none() => Ok(Axis::None),
        Some(object) => match object.cast::<PyTuple>() {
            Ok(tuple) => {
                let message = "integers are required for the axis tuple elements";
                let axes = tuple.iter().map(|a| index_or(&a, message).and_then(c_int));
                Ok(Axis::Many(axes.collect::<PyResult<_>>()?))
            }
            Err(_) => index_or(object, "an integer is required for the axis")
                .and_then(c_int)
                .map(Axis::One),
        },
    }
}

/// `squeeze(axis=None)`
pub(super) fn squeeze<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "squeeze", axis: "|axis" ? crate::runtime::args::any);
    let axis = axes(axis)?;
    let handle = this(slf).borrow();
    if matches!(axis, Axis::None) && !handle.shape().contains(&1) {
        return Ok(slf.clone());
    }
    let (ndim, result) = (handle.ndim(), handle.squeeze(axis));
    drop(handle);
    let result = result.or_raise()?;
    if result.ndim() == ndim {
        return Ok(slf.clone());
    }
    let py = slf.py();
    let result = create(py, &NDARRAY.get(py)?, result, None, Some(slf.clone()))?;
    if is_exact(slf) { Ok(result) } else { wrap_result(&result, slf) }
}

/// `transpose(*axes)`
pub(super) fn transpose<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let args = args.cast::<PyTuple>()?;
    let handle = this(slf).handle();
    if args.is_empty() || (args.len() == 1 && args.get_item(0)?.is_none()) {
        return view_of(slf, handle.t());
    }
    let axes = dimensions(args)?;
    view_of(slf, handle.transpose(Axis::Many(axes.iter().copied().collect())).or_raise()?)
}

/// `swapaxes(axis1, axis2, /)`
pub(super) fn swapaxes<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    parse_tuple!(args, c"ii:swapaxes", axis1: number(0i32), axis2: number(0i32));
    let swapped = this(slf).handle().swapaxes(axis1 as isize, axis2 as isize);
    view_of(slf, swapped.or_raise()?)
}

/// `resize(*new_shape, refcheck=True)`
pub(super) fn resize<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let py = slf.py();
    let args = args.cast::<PyTuple>()?;
    let nothing = PyTuple::empty(py);
    parse_tuple!(&nothing, kwargs, c"|i", [c"refcheck"], refcheck: number(1i32));
    let none = || Ok(py.None().into_bound(py));
    if args.is_empty() || (args.len() == 1 && args.get_item(0)?.is_none()) {
        return none();
    }
    let shape = dimensions(args)?;

    let array = this(slf);
    let handle = array.handle();
    let (item, old) = (handle.itemsize(), handle.nbytes());
    let size = shape.iter().try_fold(1usize, |size, &n| size.checked_mul(usize::try_from(n).ok()?));
    // The core crate rejects huge sizes and negative lengths. NumPy lets a negative length after a
    // zero pass, and leaves an array of that shape.
    let changes = size.is_some_and(|size| size.checked_mul(item) != Some(old));
    let flags = handle.flags();
    if changes && flags.forc() && flags.contains(ArrayFlags::OWNDATA) {
        // One reference belongs to the caller's variable and one to the call.
        // SAFETY: a valid object.
        let shared = refcheck != 0 && unsafe { ffi::Py_REFCNT(slf.as_ptr()) } > 2;
        if shared || array.base(py).is_some() || array.has_weakrefs() {
            return Err(PyValueError::new_err(
                "cannot resize an array that references or is referenced\n\
                 by another object in this way.\n\
                 Use the np.resize function to get a new resized copy or\n \
                 set refcheck=False to disable this check",
            ));
        }
    }
    let mut new = handle.clone();
    new.resize_in_place(&shape[..], false).or_raise()?;
    buffer::retire(array, handle);
    array.replace(new);
    none()
}
