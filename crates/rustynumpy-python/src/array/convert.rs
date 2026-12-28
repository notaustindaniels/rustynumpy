//! Conversions of whole arrays: copies, casts, views, raw bytes and lists
//! (`convert.c` and the corresponding parts of `methods.c`).

use super::ctors::{
    Layout, Memory, Options, allocate, changed_by_finalize, fill_elements, new_copy, new_like,
    undecorate, view_as, view_memory,
};
use super::{assign, coercion, element, object, set_descr, set_layout, shape};
use crate::casting::{can_cast_array_to, invalid_cast_error};
use crate::descr::construct::{DTypeArg, from_object};
use crate::prelude::*;
use crate::support::convert::*;
use crate::support::deprecated;
use pyo3::exceptions::*;
use rustynumpy_core::dims::{MAXDIMS, normalize_index};
use rustynumpy_core::dtype::is_view_safe_cast;
use rustynumpy_core::raw::StridedLoop;
use rustynumpy_core::{refs, transfer};

pub fn copy_keeporder<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.exactly::<0>("__copy__")?;
    Ok(new_copy(slf, Order::Keep)?.into_any())
}

pub fn copy<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [order] = args.parse("copy", ["|order"])?;
    Ok(new_copy(slf, order_arg(order, Order::C)?)?.into_any())
}

/// `arr.__deepcopy__(memo)`, which copies the objects in the array, too.
pub fn deepcopy<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let [memo] = args.exactly("__deepcopy__")?;
    let copy = new_copy(slf, Order::Keep)?;
    if !copy.dtype().has_refs() {
        return Ok(copy.into_any());
    }
    let deepcopy = py.import("copy")?.getattr("deepcopy")?;
    let offsets: Vec<usize> = refs::owners(copy.dtype())
        .into_iter()
        .filter(|(_, num)| *num == TypeNum::Object)
        .map(|(offset, _)| offset)
        .collect();
    let object = DType::builtin(TypeNum::Object);
    for_each_element(&copy.raw(), |item| {
        for offset in &offsets {
            // SAFETY: there is an object at this offset in every element.
            unsafe {
                let item = item.add(*offset);
                let value = element::getitem(py, &object, item)?;
                element::setitem(&object, &deepcopy.call1((value, memo))?, item)?;
            }
        }
        Ok(())
    })?;
    Ok(copy.into_any())
}

/// Calls `f` with the address of every element, in C order.
fn for_each_element(array: &RawArray, mut f: impl FnMut(*mut u8) -> PyResult<()>) -> PyResult<()> {
    let ops = [(array.data, &array.strides[..])];
    StridedLoop::new_c_order(&array.shape, ops)
        .for_each(|[data], [stride], n| {
            for i in 0..n as isize {
                f(data.wrapping_offset(i * stride)).map_err(crate::support::foreign)?;
            }
            Ok(())
        })
        .or_raise()
}

/// `arr.astype(dtype)` that always copies (`PyArray_CastToType`).
pub fn cast_to<'py>(array: &Arr<'py>, dtype: &DType, order: Order) -> PyResult<Arr<'py>> {
    let class = array.get_type();
    let options = Options {
        subtype: Some(&class),
        finalize: Some(array.as_any()),
        ..Options::default()
    };
    let wanted = DTypeArg::from_descr(PyDescr::from_dtype(array.py(), dtype));
    let dtype = adapted(array, &wanted)?;
    let result = allocate(
        array.py(),
        dtype.dtype(),
        array.dims(),
        Layout::fortran(order == Order::F),
        options,
    )?;
    assign::assign_array(&result, &array.raw(), None, Casting::Unsafe)?;
    Ok(result)
}

/// The dtype for the elements of an array that is cast to `wanted`
/// (`PyArray_AdaptDescriptorToArray`).
fn adapted<'py>(array: &Arr<'py>, wanted: &DTypeArg<'py>) -> PyResult<Descr<'py>> {
    let dtype = match (&wanted.descr, wanted.class, wanted.abstract_class) {
        (Some(descr), ..) => return Ok(descr.clone()),
        (None, Some(class), _) => coercion::adapt_to_array(array, class)?,
        (None, None, Some(class)) => class.adapt(array.py(), array.dtype())?,
        (None, None, None) => return Ok(array.descr().clone()),
    };
    Ok(PyDescr::from_dtype(array.py(), &dtype))
}

pub fn astype<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (wanted, order, casting, subok, copy) = args.parse_with(
        "astype",
        ["dtype", "|order", "|casting", "|subok", "|copy"],
        |[dtype, order, casting, subok, copy]| {
            Ok((
                dtype.map(DTypeArg::required).transpose()?,
                order_arg(order, Order::Keep)?,
                casting_arg_same_value(casting, Casting::Unsafe)?,
                subok.map_or(Ok(1), python_int_arg)? != 0,
                astype_copy_arg(copy)?,
            ))
        },
    )?;
    let wanted = wanted.expect("a required argument");
    let descr = adapted(slf, &wanted)?;
    let dtype = descr.dtype();
    let flags = slf.flags();
    let (is_c, is_f) = (
        flags.contains(ArrayFlags::C_CONTIGUOUS),
        flags.contains(ArrayFlags::F_CONTIGUOUS),
    );
    let right_order = match order {
        Order::Keep => true,
        Order::Any => is_c || is_f,
        Order::C => is_c,
        Order::F => is_f,
    };
    if !copy
        && right_order
        && (subok || slf.is_base_class())
        && is_view_safe_cast(dtype, slf.dtype())
    {
        return Ok(slf.clone().into_any());
    }
    if !can_cast_array_to(slf, dtype, casting) {
        return Err(invalid_cast_error(
            slf.dtype(),
            dtype,
            casting,
            slf.ndim() == 0,
        ));
    }
    let result = new_like(slf, order, Some(dtype), None, subok)?;
    let casting = if casting == Casting::SameValue {
        casting
    } else {
        Casting::Unsafe
    };
    fill_elements(&result, dtype, slf.ndim(), |result| {
        // SAFETY: a new array of the same shape.
        unsafe { transfer::assign_array(result, &slf.raw(), None, casting).or_raise() }
    })?;
    Ok(result.into_any())
}

/// Fails if some operations of NumPy cannot copy elements: they move whole structs, but not such
/// with fields of the new kind of user-defined dtypes (`VOID_copyswap`).
pub fn check_copyswap(dtype: &DType) -> PyResult<()> {
    // Structs with references are converted field by field.
    if dtype.num() == TypeNum::Void && !dtype.has_refs() {
        dtype.check_swappable().or_raise()?;
    }
    Ok(())
}

pub fn byteswap<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let inplace = args.parse_c_with("byteswap", [], ["inplace"], |[], [inplace]| {
        bool_arg(inplace, false)
    })?;
    let array = if inplace {
        slf.require_writeable("array to be byte-swapped")?;
        slf.clone()
    } else {
        slf.dtype().has_copyswap().or_raise()?;
        new_copy(slf, Order::Any)?
    };
    // SAFETY: the array is writeable.
    unsafe { transfer::swap_in_place(&array.raw()).or_raise()? };
    Ok(array.into_any())
}

pub fn fill<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [value] = args.exactly("fill")?;
    slf.require_writeable("assignment destination")?;
    let py = slf.py();
    // One element of the right dtype, which then gets copied.
    let element = Allocated::zeros(&[], slf.dtype().clone(), Order::C).or_raise()?;
    // SAFETY: a new element; the array is writeable.
    unsafe {
        coercion::pack(slf.dtype(), value, element.raw().data)?;
        transfer::assign_array(&slf.raw(), element.raw(), None, Casting::Unsafe).or_raise()?;
    }
    Ok(py.None().into_bound(py))
}

/// Part of each element as an array (`PyArray_GetField`).
fn field<'py>(array: &Arr<'py>, descr: &Descr<'py>, offset: i32) -> PyResult<Arr<'py>> {
    let py = array.py();
    let (dtype, own) = (descr.dtype(), array.descr().clone());
    if may_have_objects(own.dtype()) || may_have_objects(dtype) {
        let check = imported!(py, "._core._internal", "_getfield_is_safe")?;
        check.call1((&own, descr, offset))?;
        still_has(array, &own)?;
    }
    let (size, own_size) = (dtype.itemsize(), own.dtype().itemsize());
    if size > own_size {
        return Err(PyValueError::new_err(
            "new type is larger than original type",
        ));
    }
    if offset < 0 {
        return Err(PyValueError::new_err("offset is negative"));
    }
    if offset as usize > own_size - size {
        return Err(PyValueError::new_err(
            "new type plus offset is larger than original type",
        ));
    }
    let class = array.get_type();
    let memory = Memory {
        data: array.data().wrapping_add(offset as usize),
        strides: Some(&Dims::from_slice(array.strides())),
        flags: array.flags(),
        base: Some(array.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(array.as_any()),
    };
    // SAFETY: the bounds have been checked.
    unsafe { view_memory(descr, &Dims::from_slice(array.dims()), memory) }
}

/// The checks that are written in Python can run any code, for example that of a debugger.
fn still_has(array: &Arr<'_>, descr: &Descr<'_>) -> PyResult<()> {
    match array.descr().is(descr) {
        true => Ok(()),
        false => Err(PyRuntimeError::new_err(
            "the dtype of the array changed while it was used",
        )),
    }
}

/// Whether elements may contain references that must not be reinterpreted
/// (`_may_have_objects`).
fn may_have_objects(dtype: &DType) -> bool {
    let (base, _) = undecorate(dtype);
    base.any_fields().is_some() || base.has_refs()
}

pub fn getfield<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (descr, offset) =
        args.parse_c_with("getfield", ["dtype"], ["offset"], |[dtype], [offset]| {
            let descr = from_object_or_default(dtype?)?;
            Ok((descr, offset.map_or(Ok(0), parsed_int)?))
        })?;
    Ok(field(slf, &descr, offset)?.into_any())
}

pub fn setfield<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (value, descr, offset) = args.parse_c_with(
        "setfield",
        ["value", "dtype"],
        ["offset"],
        |[value, dtype], [offset]| {
            let (value, descr) = (value?, from_object_or_default(dtype?)?);
            Ok((value, descr, offset.map_or(Ok(0), parsed_int)?))
        },
    )?;
    slf.require_writeable("assignment destination")?;
    assign::copy_object(&field(slf, &descr, offset)?, value)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

/// `PyArray_DescrConverter`, for which `None` is the default dtype.
fn from_object_or_default<'py>(obj: &Obj<'py>) -> PyResult<Descr<'py>> {
    from_object(obj, false)
}

pub fn item<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let nested;
    let indices = match args.positional {
        [tuple] if tuple.is_instance_of::<PyTuple>() => {
            nested = tuple.cast::<PyTuple>()?.iter().collect::<Vec<_>>();
            &nested[..]
        }
        indices => indices,
    };
    let wrong_number = || PyValueError::new_err("incorrect number of indices for array");
    if indices.len() > 1 && indices.len() != slf.ndim() {
        return Err(wrong_number());
    }
    let indices = indices.iter().map(int_arg).collect::<PyResult<Dims>>()?;
    // This can have changed the shape.
    let (nd, shape, strides) = (slf.ndim(), slf.dims(), slf.strides());
    let mut offset = 0;
    match indices[..] {
        [] if slf.size() == 1 => {}
        [] => {
            return Err(PyValueError::new_err(
                "can only convert an array of size 1 to a Python scalar",
            ));
        }
        [index] if nd != 1 => {
            let mut index = normalize_index(index, slf.size() as isize, None).or_raise()?;
            for (n, stride) in shape.iter().zip(strides).rev() {
                offset += index % n * stride;
                index /= n;
            }
        }
        _ if indices.len() == nd => {
            for (axis, &index) in indices.iter().enumerate() {
                offset +=
                    normalize_index(index, shape[axis], Some(axis)).or_raise()? * strides[axis];
            }
        }
        _ => return Err(wrong_number()),
    }
    // SAFETY: the indices have been checked.
    unsafe { element::getitem_of(slf.py(), slf.dtype(), slf.data().offset(offset), Some(slf)) }
}

/// `PyArray_ToString`
pub fn tobytes<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let order = args.parse_c_with("tobytes", [], ["order"], |[], [order]| {
        order_arg(order, Order::C)
    })?;
    bytes_of(slf, order).map(Bound::into_any)
}

/// The elements of an array as raw memory (`PyArray_ToString`). `Keep` only makes a
/// difference if elements have to be initialised, like objects and strings. Otherwise it is C
/// order.
pub fn bytes_of<'py>(slf: &Arr<'py>, order: Order) -> PyResult<Bound<'py, PyBytes>> {
    let py = slf.py();
    let raw = slf.raw();
    let order = match order {
        Order::Any if raw.is_fortran() => Order::F,
        Order::Any => Order::C,
        order => order,
    };
    let has_order = match order {
        Order::C => raw.is_c_contiguous(),
        Order::F => raw.is_f_contiguous(),
        _ => false,
    };
    if !has_order && !raw.dtype.has_refs() && !raw.dtype.needs_init() {
        return PyBytes::new_with(py, raw.nbytes(), |bytes| {
            let start = RawArray::scalar(bytes.as_mut_ptr(), raw.dtype.clone());
            let dst = start.with_order(&raw.shape, order);
            // SAFETY: the buffer has room for all elements.
            unsafe { transfer::assign_array(&dst, &raw, None, Casting::Unsafe).or_raise() }
        });
    }
    let contiguous = match has_order {
        true => slf.clone(),
        false => shape::raveled(slf, order)?,
    };
    if contiguous.raw().nbytes() < raw.nbytes() {
        return Err(changed_by_finalize(&contiguous));
    }
    // New arrays have room for strings without a length.
    let data = match raw.nbytes() {
        0 => &[],
        // SAFETY: an array without gaps, with elements that are at least as large.
        nbytes => unsafe { std::slice::from_raw_parts(contiguous.data(), nbytes) },
    };
    element::new_bytes(py, data)
}

/// `arr.tolist()` (`recursive_tolist`)
fn nested_list<'py>(
    array: &Arr<'py>,
    raw: &RawArray,
    data: *mut u8,
    axis: usize,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    if axis == raw.ndim() {
        // SAFETY: the address of an element.
        return unsafe { element::getitem_of(py, &raw.dtype, data, Some(array)) };
    }
    let (n, stride) = (raw.shape[axis], raw.strides[axis]);
    // SAFETY: a new list is filled completely before anyone sees it; dropping it
    // earlier is fine, too.
    unsafe {
        let list = Bound::from_owned_ptr_or_err(py, ffi::PyList_New(n))?;
        for i in 0..n {
            // The steps of an array without elements can be anything.
            let row = data.wrapping_offset(i.wrapping_mul(stride));
            let item = nested_list(array, raw, row, axis + 1)?;
            ffi::PyList_SET_ITEM(list.as_ptr(), i, item.into_ptr());
        }
        Ok(list)
    }
}

pub fn tolist<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.exactly::<0>("")?;
    let raw = slf.raw();
    nested_list(slf, &raw, raw.data, 0)
}

pub fn view<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let py = slf.py();
    let [mut dtype, mut class] = args.parse("view", ["|dtype", "|type"])?;
    let array_type = super::ARRAY_TYPE.bind(py);
    let is_array_class = |obj: &Obj<'py>| {
        obj.cast::<PyType>()
            .is_ok_and(|class| class.is_subclass(&array_type).unwrap_or(false))
    };
    if dtype.is_some_and(is_array_class) {
        if class.is_some() {
            return Err(PyValueError::new_err("Cannot specify output type twice."));
        }
        class = dtype.take();
    }
    if class.is_some_and(|class| !is_array_class(class)) {
        return Err(PyValueError::new_err(
            "Type must be a sub-type of ndarray type",
        ));
    }
    let class = class.map(|class| class.cast::<PyType>()).transpose()?;
    let view = match dtype {
        None => view_as(slf, class)?,
        Some(dtype) => view_with_dtype(slf, &from_object_or_default(dtype)?, class)?,
    };
    Ok(view.into_any())
}

/// How the dtype of a view gets changed (`decide_view_dtype_path`).
enum DTypePath {
    /// The view starts with the new dtype.
    AtOnce,
    /// Through the `_set_dtype` method of the subclass.
    Method,
    /// Through its `dtype` property (deprecated).
    Property,
    /// Directly, after `__array_finalize__`.
    Afterwards,
}

fn dtype_path(class: &Bound<'_, PyType>) -> PyResult<DTypePath> {
    let py = class.py();
    let base = super::ARRAY_TYPE.bind(py);
    if class.is(&base) {
        return Ok(DTypePath::AtOnce);
    }
    let attrs = |class: &Bound<'_, PyType>| -> PyResult<(Option<Py<PyAny>>, Option<Py<PyAny>>)> {
        Ok((
            class
                .getattr_opt(intern!(py, "_set_dtype"))?
                .map(Bound::unbind),
            class.getattr_opt(intern!(py, "dtype"))?.map(Bound::unbind),
        ))
    };
    let same = |a: &Option<Py<PyAny>>, b: &Option<Py<PyAny>>| match (a, b) {
        (Some(a), Some(b)) => a.is(b),
        (a, b) => a.is_none() && b.is_none(),
    };
    let (method, property) = attrs(class)?;
    let (own_method, own_property) = attrs(&base)?;
    let (method_overridden, property_overridden) =
        (!same(&method, &own_method), !same(&property, &own_property));
    let mut method_wins = method_overridden || !property_overridden;
    if method_overridden && property_overridden {
        // Whichever was overridden further down in the class hierarchy.
        for base in class.mro().iter().skip(1) {
            let (base_method, base_property) = attrs(base.cast::<PyType>()?)?;
            let method_differs = base_method.is_some() && !same(&base_method, &method);
            let property_differs = base_property.is_some() && !same(&base_property, &property);
            if method_differs || property_differs {
                method_wins = method_differs;
                break;
            }
        }
    }
    if method_wins {
        return Ok(match method {
            Some(method) if method.is_none(py) => DTypePath::AtOnce,
            _ if method_overridden => DTypePath::Method,
            _ => DTypePath::Afterwards,
        });
    }
    let has_setter = property.is_some_and(|property| {
        // SAFETY: a live object with a valid type.
        unsafe { (*ffi::Py_TYPE(property.as_ptr())).tp_descr_set.is_some() }
    });
    Ok(if has_setter {
        DTypePath::Property
    } else {
        DTypePath::Afterwards
    })
}

/// `PyArray_View` with a dtype
pub fn view_with_dtype<'py>(
    array: &Arr<'py>,
    descr: &Descr<'py>,
    class: Option<&Bound<'py, PyType>>,
) -> PyResult<Arr<'py>> {
    let py = array.py();
    let own = array.get_type();
    let class = class.unwrap_or(&own);
    let path = dtype_path(class)?;
    if let DTypePath::AtOnce = path {
        let (descr, shape, strides) = compatible_layout(array, descr)?;
        let memory = Memory {
            data: array.data(),
            strides: Some(&strides),
            flags: array.flags(),
            base: Some(array.clone().into_any()),
            subtype: Some(class),
            finalize: Some(array.as_any()),
        };
        // SAFETY: the layout covers the same memory.
        return unsafe { view_memory(&descr, &shape, memory) };
    }
    let view = view_as(array, Some(class))?;
    match path {
        DTypePath::AtOnce => unreachable!("handled above"),
        DTypePath::Method => {
            view.call_method1(intern!(py, "_set_dtype"), (descr,))?;
        }
        DTypePath::Property => {
            // SAFETY: valid objects.
            let failed = unsafe {
                ffi::PyObject_GenericSetAttr(
                    view.as_ptr(),
                    intern!(py, "dtype").as_ptr(),
                    descr.as_ptr(),
                ) < 0
            };
            if failed {
                return Err(PyErr::fetch(py));
            }
            deprecated(
                py,
                concat!(
                    package!(),
                    ".ndarray.view() used a custom `dtype` setter to change the dtype of the \
                     view.  Subclasses should implement `_set_dtype` instead. (Deprecated NumPy \
                     2.5)"
                ),
            )?;
        }
        DTypePath::Afterwards => replace_dtype(&view, descr)?,
    }
    Ok(view)
}

/// The dtype and layout to view the memory of an array with another dtype
/// (`_check_compatibility_with_new_dtype`).
fn compatible_layout<'py>(
    array: &Arr<'py>,
    descr: &Descr<'py>,
) -> PyResult<(Descr<'py>, Dims, Dims)> {
    let py = array.py();
    let (dtype, own) = (descr.dtype(), array.descr().clone());
    if may_have_objects(own.dtype()) || may_have_objects(dtype) {
        let check = imported!(py, "._core._internal", "_view_is_safe")?;
        check.call1((&own, descr))?;
        still_has(array, &own)?;
    }
    let (mut shape, mut strides) = (
        Dims::from_slice(array.dims()),
        Dims::from_slice(array.strides()),
    );
    let (size, own_size) = (dtype.itemsize(), own.dtype().itemsize());
    if dtype.has_subarray() {
        if size != own_size {
            return Err(PyValueError::new_err(
                "Changing the dtype to a subarray type is only supported if the total itemsize is unchanged",
            ));
        }
        dtype.check_storage().or_raise()?;
        let (base, inner) = undecorate(dtype);
        if shape.len() + inner.len() > MAXDIMS {
            return Err(PyValueError::new_err(format!(
                "number of dimensions must be within [0, {MAXDIMS}]"
            )));
        }
        shape.extend_from_slice(&inner);
        strides.extend(rustynumpy_core::dims::c_strides(
            &inner,
            base.itemsize() as isize,
        ));
        return Ok((PyDescr::from_dtype(py, &base), shape, strides));
    }
    if size == own_size {
        return Ok((descr.clone(), shape, strides));
    }
    if dtype.num() == TypeNum::Void && dtype.is_unsized() {
        return Ok((
            PyDescr::from_dtype(py, &dtype.with_itemsize(own_size)),
            shape,
            strides,
        ));
    }
    let (Some(last), Some(stride)) = (shape.last_mut(), strides.last_mut()) else {
        return Err(PyValueError::new_err(
            "Changing the dtype of a 0d array is only supported if the itemsize is unchanged",
        ));
    };
    if *last != 1 && array.size() != 0 && *stride != own_size as isize {
        return Err(PyValueError::new_err(
            "To change to a dtype of a different size, the last axis must be contiguous",
        ));
    }
    if size < own_size {
        if size == 0 || own_size % size != 0 {
            return Err(PyValueError::new_err(
                "When changing to a smaller dtype, its size must be a divisor of the size of original dtype",
            ));
        }
        *last *= (own_size / size) as isize;
    } else {
        let bytes = *last * own_size as isize;
        if bytes % size as isize != 0 {
            return Err(PyValueError::new_err(
                "When changing to a larger dtype, its size must be a divisor of the total size in bytes of the last \
                 axis of the array.",
            ));
        }
        *last = bytes / size as isize;
    }
    *stride = size as isize;
    Ok((descr.clone(), shape, strides))
}

fn replace_dtype<'py>(array: &Arr<'py>, descr: &Descr<'py>) -> PyResult<()> {
    let (descr, shape, strides) = compatible_layout(array, descr)?;
    let mut layout = RawArray {
        shape,
        strides,
        dtype: descr.dtype().clone(),
        ..array.raw().detached()
    };
    layout.update_flags();
    // SAFETY: the layout covers the same memory.
    unsafe {
        set_layout(array, &layout)?;
        set_descr(array, &descr);
    }
    Ok(())
}

/// Changes the dtype of an array itself (`array_descr_set_internal`).
pub fn set_dtype_in_place<'py>(slf: &Arr<'py>, value: &Obj<'py>) -> PyResult<()> {
    let descr = from_object(value, false)
        .map_err(|_| PyTypeError::new_err("invalid data-type for array"))?;
    replace_dtype(slf, &descr)
}

pub fn set_dtype<'py>(slf: &Arr<'py>, dtype: &Obj<'py>) -> PyResult<Obj<'py>> {
    set_dtype_in_place(slf, dtype)?;
    Ok(slf.py().None().into_bound(slf.py()))
}

pub fn setflags<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([], flags) = args.parse_c("setflags", [], ["write", "align", "uic"])?;
    let [write, align, uic] = flags.map(|flag| flag.filter(|flag| !flag.is_none()));
    let was_aligned = slf.flags().contains(ArrayFlags::ALIGNED);
    if let Some(align) = align {
        let align = align.is_truthy()?;
        if align && !slf.raw().is_aligned() {
            return Err(PyValueError::new_err(
                "cannot set aligned flag of mis-aligned array to True",
            ));
        }
        slf.set_flag(ArrayFlags::ALIGNED, align);
    }
    // Asking the arguments can have changed everything else.
    let restore = || slf.set_flag(ArrayFlags::ALIGNED, was_aligned);
    if let Some(uic) = uic {
        if uic.is_truthy()? {
            restore();
            return Err(PyValueError::new_err(
                "cannot set WRITEBACKIFCOPY flag to True",
            ));
        }
        // NumPy also takes away the base of views, which then use memory that may be gone.
        if slf.flags().contains(ArrayFlags::WRITEBACKIFCOPY) {
            slf.set_flag(ArrayFlags::WRITEBACKIFCOPY, false);
            // SAFETY: a live array, which has its own memory.
            drop(unsafe { super::take_base(slf.py(), slf.as_array_ptr()) });
        }
    }
    if let Some(write) = write {
        if write.is_truthy()? {
            // Clearing WRITEBACKIFCOPY makes NumPy check the other flags
            // as if the base were gone. Keep a view's owner alive, but do
            // not turn a read-only view into a writable one in that call.
            let protected = |flags: ArrayFlags| {
                !flags.contains(ArrayFlags::OWNDATA) && !flags.contains(ArrayFlags::WRITEABLE)
            };
            let clearing_view = uic.is_some() && protected(slf.flags());
            if !clearing_view && !object::can_be_writeable(slf) {
                restore();
                return Err(PyValueError::new_err(
                    "cannot set WRITEABLE flag to True of this array",
                ));
            }
            if (uic.is_some() || slf.base().is_none()) && protected(slf.flags()) {
                return Err(PyValueError::new_err(
                    "Cannot make a non-writeable array writeable for arrays with a base that do not own their data.",
                ));
            }
            slf.set_flag(ArrayFlags::WRITEABLE, true);
        } else {
            slf.set_flag(ArrayFlags::WRITEABLE, false);
        }
        slf.set_flag(ArrayFlags::WARN_ON_WRITE, false);
    }
    Ok(slf.py().None().into_bound(slf.py()))
}
