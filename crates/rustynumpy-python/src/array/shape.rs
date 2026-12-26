//! Shape manipulation (`shape.c`). The rules are those of
//! [`rustynumpy_core::shape`].

use super::ctors::{
    Layout, Options, allocate, changed_by_finalize, check_size, new_copy, view_as, view_through,
};
use super::{set_layout, wrap};
use crate::prelude::*;
use crate::support::convert::*;
use pyo3::exceptions::*;
use rustynumpy_core::shape::{self, Reshape, Resize};
use rustynumpy_core::transfer;

/// `arr.reshape(shape, order=order, copy=copy)` (`_reshape_with_copy_arg`)
pub fn reshape_with<'py>(
    array: &Arr<'py>,
    shape: &[isize],
    order: Order,
    copy: CopyMode,
) -> PyResult<Arr<'py>> {
    let reshape = Reshape::new(&array.raw(), shape, order, copy).or_raise()?;
    let copied;
    let array = match reshape.copy {
        Some(order) => {
            copied = new_copy(array, order)?;
            check_size(&copied, &array.raw())?;
            &copied
        }
        None => array,
    };
    // SAFETY: the same elements.
    unsafe { view_through(array, &reshape.view(&array.raw()), None) }
}

/// `arr.reshape(shape)` with whatever `reshape` accepts as a shape
/// (`PyArray_Reshape`).
pub fn reshape_to_object<'py>(slf: &Arr<'py>, shape: &Obj<'py>) -> PyResult<Arr<'py>> {
    reshape_to_dims(slf, &shape_arg(shape)?)
}

/// `arr.reshape(shape)` in C order.
pub fn reshape_to_dims<'py>(slf: &Arr<'py>, shape: &[isize]) -> PyResult<Arr<'py>> {
    reshape_with(slf, shape, Order::C, CopyMode::IfNeeded)
}

/// Integers passed as one sequence or as separate arguments.
fn spread_shape(args: &Args<'_, '_>) -> PyResult<Dims> {
    match args.positional {
        [shape] => shape_arg(shape),
        _ => shape_arg(args.positional_tuple()?.as_any()),
    }
}

pub fn reshape<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (order, copy) = args.parse_keywords(["order", "copy"], |[order, copy]| {
        let order = order_arg(order, Order::C)?;
        Ok((order, copy_arg(copy, CopyMode::IfNeeded)?))
    })?;
    match args.positional {
        [shape] if shape.is_none() => return Ok(view_as(slf, None)?.into_any()),
        [] => {
            return Err(PyTypeError::new_err(
                "reshape() takes exactly 1 argument (0 given)",
            ));
        }
        _ => {}
    }
    Ok(reshape_with(slf, &spread_shape(args)?, order, copy)?.into_any())
}

/// `arr.flatten(order)` (`PyArray_Flatten`)
pub fn flattened<'py>(slf: &Arr<'py>, order: Order) -> PyResult<Arr<'py>> {
    let class = slf.get_type();
    let options = Options {
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
        ..Options::default()
    };
    let size = slf.size() as isize;
    let flat = allocate(slf.py(), slf.dtype(), &[size], Layout::C, options)?;
    let order = match order {
        Order::Any if slf.raw().is_fortran() => Order::F,
        Order::Any => Order::C,
        order => order,
    };
    // SAFETY: a new array.
    unsafe { transfer::copy_as_flat(&flat.raw(), &slf.raw(), order).or_raise()? };
    Ok(flat)
}

pub fn flatten<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [order] = args.parse("flatten", ["|order"])?;
    Ok(flattened(slf, order_arg(order, Order::C)?)?.into_any())
}

/// `arr.ravel(order)` (`PyArray_Ravel`)
pub fn raveled<'py>(slf: &Arr<'py>, order: Order) -> PyResult<Arr<'py>> {
    let view = shape::flat_view(&slf.raw(), order);
    match view {
        // SAFETY: the same elements.
        Some(view) => unsafe { view_through(slf, &view, None) },
        None => flattened(slf, order),
    }
}

pub fn ravel<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [order] = args.parse("ravel", ["|order"])?;
    Ok(raveled(slf, order_arg(order, Order::C)?)?.into_any())
}

const RESIZE_MESSAGE: &str = "cannot resize an array that references or is referenced\n\
    by another object in this way.\n\
    Use the np.resize function to get a new resized copy or\n \
    set refcheck=False to disable this check";

/// Changes the shape and size of an array in place, which moves its memory
/// (`PyArray_Resize_int`). New elements are zero.
pub fn resize_memory(array: &Arr<'_>, shape: &[isize], refcheck: bool) -> PyResult<()> {
    let mut raw = array.raw().detached();
    let resize = Resize::new(&raw, shape).or_raise()?;
    if resize.moves_memory() {
        let obj = array.as_array_ptr();
        // SAFETY: a live array object.
        if unsafe { !(*obj).base.is_null() || !(*obj).weakreflist.is_null() } {
            return Err(PyValueError::new_err(RESIZE_MESSAGE));
        }
        if refcheck && is_shared(array) {
            return Err(PyValueError::new_err(RESIZE_MESSAGE));
        }
    }
    // SAFETY: nobody else uses the memory, or it stays where it is. Memory that belongs to an
    // array comes from the C allocator. The array object gets to know what has become of it,
    // also after an error.
    unsafe {
        let resized = resize.run(&mut raw, |data, size| {
            libc::realloc(data.cast(), size).cast::<u8>()
        });
        (*array.as_array_ptr()).data = raw.data;
        set_layout(array, &raw)?;
        resized.or_raise()
    }
}

/// Whether others than the caller of a method have a reference to an array, for example because
/// they are views of its memory.
pub fn is_shared(array: &Arr<'_>) -> bool {
    // One belongs to the caller's variable, and one to its stack.
    // SAFETY: a live object.
    unsafe { ffi::Py_REFCNT(array.as_ptr()) > 2 }
}

pub fn resize<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let none = Ok(slf.py().None().into_bound(slf.py()));
    let refcheck = args.parse_keywords(["refcheck"], |[refcheck]| {
        Ok(refcheck.map_or(Ok(1), parsed_int)? != 0)
    })?;
    match args.positional {
        [] => return none,
        [shape] if shape.is_none() => return none,
        _ => {}
    }
    resize_memory(slf, &spread_shape(args)?, refcheck)?;
    none
}

pub fn squeeze<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis] = args.parse("squeeze", ["|axis"])?;
    let axes = match axis.filter(|axis| !axis.is_none()) {
        None => slf.dims().iter().map(|&len| len == 1).collect(),
        Some(axis) => multi_axis_arg(Some(axis), slf.ndim())?,
    };
    let squeezed = shape::squeeze(&slf.raw(), Some(&axes)).or_raise()?;
    if !axes.contains(&true) {
        return Ok(slf.clone().into_any());
    }
    let base_class = super::ARRAY_TYPE.bind(slf.py());
    // SAFETY: the same elements.
    let view = unsafe { view_through(slf, &squeezed, Some(&base_class))? };
    if slf.is_base_class() {
        Ok(view.into_any())
    } else {
        wrap::apply_like(&view, slf)
    }
}

pub fn swapaxes<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis1, axis2] = args.exactly("ndarray.swapaxes")?;
    let (axis1, axis2) = (parsed_int(axis1)? as isize, parsed_int(axis2)? as isize);
    let swapped = shape::swap_axes(&slf.raw(), axis1, axis2).or_raise()?;
    Ok(rearranged(slf, &swapped)?.into_any())
}

pub fn transpose<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("ndarray.transpose")?;
    let axes = match args.positional {
        [] => None,
        [axes] if axes.is_none() => None,
        _ => Some(spread_shape(args)?),
    };
    Ok(transposed(slf, axes.as_deref())?.into_any())
}

/// `arr.transpose(axes)`; without axes their order is reversed
/// (`PyArray_Transpose`).
pub fn transposed<'py>(slf: &Arr<'py>, axes: Option<&[isize]>) -> PyResult<Arr<'py>> {
    let transposed = shape::transpose(&slf.raw(), axes).or_raise()?;
    rearranged(slf, &transposed)
}

/// `arr.mT` (`PyArray_MatrixTranspose`)
pub fn matrix_transposed<'py>(slf: &Arr<'py>) -> PyResult<Arr<'py>> {
    let transposed = shape::matrix_transpose(&slf.raw()).or_raise()?;
    rearranged(slf, &transposed)
}

/// A view of an array whose axes have been put in another order.
///
/// `__array_finalize__` does not see this yet: NumPy calls it for an array with the old shape
/// and the strides of an array without gaps, and corrects both afterwards. If the array has
/// gaps, such strides lead to other elements or even out of its memory. Here, `__array_finalize__`
/// gets to see the old strides then.
fn rearranged<'py>(slf: &Arr<'py>, layout: &RawArray) -> PyResult<Arr<'py>> {
    // SAFETY (for all views): the same elements.
    if slf.is_base_class() {
        return unsafe { view_through(slf, layout, None) };
    }
    let raw = slf.raw();
    let before = match (raw.is_c_contiguous(), raw.is_f_contiguous()) {
        (true, _) => raw.with_order(&raw.shape, Order::C),
        (false, true) => raw.with_order(&raw.shape, Order::F),
        (false, false) => raw.with_layout(&raw.shape, &raw.strides),
    };
    let view = unsafe { view_through(slf, &before, None)? };
    check_size(&view, &raw)?;
    if view.data() != raw.data {
        return Err(changed_by_finalize(&view));
    }
    unsafe { set_layout(&view, layout)? };
    Ok(view)
}

pub fn set_shape<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let shape = args.one("ndarray._set_shape")?;
    super::getset::set_shape_in_place(slf, shape)?;
    Ok(slf.py().None().into_bound(slf.py()))
}
