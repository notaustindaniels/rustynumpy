//! Shape manipulation (`shape.c`).

use super::creation::is_fortran;
use super::ctors::{Layout, Options, allocate, new_copy, view_as};
use super::{NewArray, new_array, set_dims, wrap};
use crate::prelude::*;
use crate::support::convert::*;
use pyo3::exceptions::*;
use rustynumpy_core::alloc::sorted_stride_perm;
use rustynumpy_core::dims::{MAXDIMS, shape_string};
use rustynumpy_core::{refs, transfer};

/// A view of the same memory with other axes.
///
/// # Safety
/// The layout must be valid for the array's memory.
unsafe fn relayout<'py>(
    array: &Arr<'py>,
    shape: &[isize],
    strides: &[isize],
) -> PyResult<Arr<'py>> {
    let class = array.get_type();
    let how = NewArray {
        subtype: Some(&class),
        flags: array
            .flags()
            .without(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY),
        base: Some(array.clone().into_any()),
        finalize: Some(array.as_any()),
    };
    // SAFETY: guaranteed by the caller.
    unsafe { new_array(array.descr(), shape, strides, array.data(), how) }
}

/// Replaces an order that depends on the array.
fn any_order(array: &Arr<'_>, order: Order) -> Order {
    match order {
        Order::Any if is_fortran(array) => Order::F,
        Order::Any => Order::C,
        order => order,
    }
}

fn size_mismatch(array: &Arr<'_>, shape: &[isize]) -> PyErr {
    PyValueError::new_err(format!(
        "cannot reshape array of size {} into shape {}",
        array.size(),
        shape_string(shape)
    ))
}

/// Replaces a length of -1 by what is left (`_fix_unknown_dimension`).
fn fix_unknown_dimension(array: &Arr<'_>, shape: &mut Dims) -> PyResult<()> {
    let (mut known, mut unknown) = (1isize, None);
    for (i, &n) in shape.iter().enumerate() {
        if n < 0 {
            if unknown.replace(i).is_some() {
                return Err(PyValueError::new_err(
                    "can only specify one unknown dimension",
                ));
            }
        } else {
            known = known
                .checked_mul(n)
                .ok_or_else(|| size_mismatch(array, shape))?;
        }
    }
    let size = array.size() as isize;
    match unknown {
        Some(i) if known != 0 && size % known == 0 => shape[i] = size / known,
        None if size == known => {}
        _ => return Err(size_mismatch(array, shape)),
    }
    Ok(())
}

/// Finds strides to view the elements with another shape, if there are any
/// (`_attempt_nocopy_reshape`).
fn attempt_nocopy_reshape(array: &Arr<'_>, shape: &[isize], fortran: bool) -> Option<Dims> {
    // Axes of length 1 have no effect, but their strides do not matter.
    let (old_shape, old_strides): (Dims, Dims) = array
        .dims()
        .iter()
        .zip(array.strides())
        .filter(|(n, _)| **n != 1)
        .map(|(n, stride)| (*n, *stride))
        .unzip();
    let mut strides: Dims = smallvec::smallvec![0; shape.len()];
    // Groups of old and new axes with the same number of elements.
    let (mut oi, mut oj, mut ni, mut nj) = (0, 1, 0, 1);
    while ni < shape.len() && oi < old_shape.len() {
        let (mut new, mut old) = (shape[ni], old_shape[oi]);
        while new != old {
            if new < old {
                new *= shape[nj];
                nj += 1;
            } else {
                old *= old_shape[oj];
                oj += 1;
            }
        }
        for k in oi..oj - 1 {
            let contiguous = if fortran {
                old_strides[k + 1] == old_shape[k] * old_strides[k]
            } else {
                old_strides[k] == old_shape[k + 1] * old_strides[k + 1]
            };
            if !contiguous {
                return None;
            }
        }
        if fortran {
            strides[ni] = old_strides[oi];
            for k in ni + 1..nj {
                strides[k] = strides[k - 1] * shape[k - 1];
            }
        } else {
            strides[nj - 1] = old_strides[oj - 1];
            for k in (ni + 1..nj).rev() {
                strides[k - 1] = strides[k] * shape[k];
            }
        }
        (ni, oi) = (nj, oj);
        nj += 1;
        oj += 1;
    }
    // Only axes of length 1 are left.
    let mut last = if ni > 0 {
        strides[ni - 1]
    } else {
        array.itemsize() as isize
    };
    if fortran && ni > 0 {
        last *= shape[ni - 1];
    }
    strides[ni..].fill(last);
    Some(strides)
}

/// `arr.reshape(shape, order=order, copy=copy)` (`_reshape_with_copy_arg`)
pub fn reshape_with<'py>(
    array: &Arr<'py>,
    mut shape: Dims,
    order: Order,
    copy: CopyMode,
) -> PyResult<Arr<'py>> {
    let order = any_order(array, order);
    if order == Order::Keep {
        return Err(PyValueError::new_err(
            "order 'K' is not permitted for reshaping",
        ));
    }
    if copy != CopyMode::Always && shape[..] == *array.dims() {
        return view_as(array, None);
    }
    fix_unknown_dimension(array, &mut shape)?;
    let fortran = order == Order::F;
    let wanted = if fortran {
        ArrayFlags::F_CONTIGUOUS
    } else {
        ArrayFlags::C_CONTIGUOUS
    };
    let mut array = array.clone();
    let mut strides = None;
    if copy == CopyMode::Always {
        array = new_copy(&array, order)?;
    } else if !array.flags().contains(wanted) {
        strides = attempt_nocopy_reshape(&array, &shape, fortran);
        if strides.is_none() {
            if copy == CopyMode::Never {
                return Err(PyValueError::new_err(
                    "Unable to avoid creating a copy while reshaping.",
                ));
            }
            array = new_copy(&array, order)?;
        }
    }
    if shape.len() > MAXDIMS {
        return Err(PyValueError::new_err(format!(
            "number of dimensions must be within [0, {MAXDIMS}]"
        )));
    }
    let strides = strides
        .unwrap_or_else(|| rustynumpy_core::raw::strides_for(&shape, array.itemsize(), order));
    // SAFETY: the same elements.
    unsafe { relayout(&array, &shape, &strides) }
}

/// `arr.reshape(shape)` with whatever `reshape` accepts as a shape
/// (`PyArray_Reshape`).
pub fn reshape_to_object<'py>(slf: &Arr<'py>, shape: &Obj<'py>) -> PyResult<Arr<'py>> {
    reshape_with(slf, shape_arg(shape)?, Order::C, CopyMode::IfNeeded)
}

/// `arr.reshape(shape)` in C order.
pub fn reshape_to_dims<'py>(slf: &Arr<'py>, shape: &[isize]) -> PyResult<Arr<'py>> {
    reshape_with(slf, Dims::from_slice(shape), Order::C, CopyMode::IfNeeded)
}

/// Integers passed as one sequence or as separate arguments.
fn spread_shape(args: &Args<'_, '_>) -> PyResult<Dims> {
    match args.positional {
        [shape] => shape_arg(shape),
        _ => shape_arg(args.positional_tuple()?.as_any()),
    }
}

pub fn reshape<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [order, copy] = args.parse_keywords(["order", "copy"])?;
    let order = order_arg(order, Order::C)?;
    let copy = copy_arg(copy, CopyMode::IfNeeded)?;
    match args.positional {
        [shape] if shape.is_none() => return Ok(view_as(slf, None)?.into_any()),
        [] => {
            return Err(PyTypeError::new_err(
                "reshape() takes exactly 1 argument (0 given)",
            ));
        }
        _ => {}
    }
    Ok(reshape_with(slf, spread_shape(args)?, order, copy)?.into_any())
}

/// `arr.flatten(order)` (`PyArray_Flatten`)
pub fn flattened<'py>(slf: &Arr<'py>, order: Order) -> PyResult<Arr<'py>> {
    let class = slf.get_type();
    let options = Options {
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
        ..Options::default()
    };
    let flat = allocate(
        slf.py(),
        slf.dtype(),
        &[slf.size() as isize],
        Layout::C,
        options,
    )?;
    // SAFETY: the new array has as many elements.
    unsafe { transfer::copy_as_flat(&flat.raw(), &slf.raw(), any_order(slf, order)).or_raise()? };
    Ok(flat)
}

pub fn flatten<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [order] = args.parse("flatten", ["|order"])?;
    Ok(flattened(slf, order_arg(order, Order::C)?)?.into_any())
}

/// `arr.ravel(order)` (`PyArray_Ravel`)
pub fn raveled<'py>(slf: &Arr<'py>, order: Order) -> PyResult<Arr<'py>> {
    let flags = slf.flags();
    let (is_c, is_f) = (
        flags.contains(ArrayFlags::C_CONTIGUOUS),
        flags.contains(ArrayFlags::F_CONTIGUOUS),
    );
    let order = match order {
        Order::Keep if is_c => Order::C,
        Order::Keep if is_f => Order::F,
        order => any_order(slf, order),
    };
    let all: Dims = smallvec::smallvec![slf.size() as isize];
    if order == Order::C && is_c || order == Order::F && is_f {
        return reshape_with(slf, all, order, CopyMode::IfNeeded);
    }
    if order == Order::Keep {
        // Contiguous with some permutation of the axes?
        let itemsize = slf.itemsize() as isize;
        let mut stride = itemsize;
        let contiguous = sorted_stride_perm(slf.strides()).iter().rev().all(|&axis| {
            let n = slf.dims()[axis];
            let fits = n == 1 || slf.strides()[axis] == stride;
            if n != 1 {
                stride *= n;
            }
            fits
        });
        if contiguous {
            // SAFETY: the same elements in memory order.
            return unsafe { relayout(slf, &all, &[itemsize]) };
        }
    }
    flattened(slf, order)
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
    let obj = array.as_array_ptr();
    let flags = array.flags();
    if !flags.contains(ArrayFlags::C_CONTIGUOUS) && !flags.contains(ArrayFlags::F_CONTIGUOUS) {
        return Err(PyValueError::new_err(
            "resize only works on single-segment arrays",
        ));
    }
    let no_memory = || PyMemoryError::new_err(());
    let mut size = 1isize;
    for &n in shape {
        if n == 0 {
            size = 0;
            break;
        }
        if n < 0 {
            return Err(PyValueError::new_err("negative dimensions not allowed"));
        }
        size = size.checked_mul(n).ok_or_else(no_memory)?;
    }
    let (itemsize, old_size) = (array.itemsize() as isize, array.size() as isize);
    let (old_bytes, bytes) = (
        old_size * itemsize,
        size.checked_mul(itemsize).ok_or_else(no_memory)?,
    );
    if bytes != old_bytes {
        if !flags.contains(ArrayFlags::OWNDATA) {
            return Err(PyValueError::new_err(
                "cannot resize this array: it does not own its data",
            ));
        }
        // SAFETY: a live array object that owns its memory. The elements that
        // go away are released first, the new ones are initialised.
        unsafe {
            if !(*obj).base.is_null() || !(*obj).weakreflist.is_null() {
                return Err(PyValueError::new_err(RESIZE_MESSAGE));
            }
            if refcheck {
                check_references(array)?;
            }
            let dtype = array.dtype().clone();
            if bytes < old_bytes {
                refs::clear_strided(
                    &dtype,
                    (*obj).data.offset(bytes),
                    itemsize,
                    (old_size - size) as usize,
                );
            }
            let data = libc::realloc((*obj).data.cast(), bytes.max(1) as usize).cast::<u8>();
            if data.is_null() {
                return Err(PyMemoryError::new_err("cannot allocate memory for array"));
            }
            (*obj).data = data;
            if bytes > old_bytes && flags.contains(ArrayFlags::WRITEABLE) {
                let start = data.offset(old_bytes);
                std::ptr::write_bytes(start, 0, (bytes - old_bytes) as usize);
                refs::zero_fill(&RawArray::contiguous(
                    start,
                    &[size - old_size],
                    dtype,
                    true,
                ))
                .or_raise()?;
            }
        }
    }
    let order = if is_fortran(array) {
        Order::F
    } else {
        Order::C
    };
    let strides = rustynumpy_core::raw::strides_for(shape, itemsize as usize, order);
    // SAFETY: the memory has just been resized to fit.
    unsafe { set_dims(array, shape, &strides)? };
    array.update_flags();
    Ok(())
}

/// Only an array nobody else can see may be moved.
fn check_references(array: &Arr<'_>) -> PyResult<()> {
    // The caller's stack and the arguments of the call hold references.
    // SAFETY: a live object.
    if unsafe { ffi::Py_REFCNT(array.as_ptr()) } > 2 {
        return Err(PyValueError::new_err(RESIZE_MESSAGE));
    }
    Ok(())
}

pub fn resize<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let none = Ok(slf.py().None().into_bound(slf.py()));
    let [refcheck] = args.parse_keywords(["refcheck"])?;
    let refcheck = refcheck.map_or(Ok(1), |refcheck| refcheck.extract::<i32>())? != 0;
    match args.positional {
        [] => return none,
        [shape] if shape.is_none() => return none,
        _ => {}
    }
    resize_memory(slf, &spread_shape(args)?, refcheck)?;
    none
}

/// The array without the marked axes (`PyArray_RemoveAxesInPlace`), as the
/// class of the original.
fn without_axes<'py>(slf: &Arr<'py>, remove: &[bool]) -> PyResult<Obj<'py>> {
    let keep = |values: &[isize]| -> Dims {
        values
            .iter()
            .zip(remove)
            .filter(|(_, remove)| !**remove)
            .map(|(value, _)| *value)
            .collect()
    };
    let (shape, strides) = (keep(slf.dims()), keep(slf.strides()));
    let view = view_as(slf, Some(&super::ARRAY_TYPE.bind(slf.py())))?;
    // SAFETY: axes of length 1 do not matter.
    unsafe { set_dims(&view, &shape, &strides)? };
    view.update_flags();
    if slf.is_base_class() {
        Ok(view.into_any())
    } else {
        wrap::apply_like(&view, slf)
    }
}

pub fn squeeze<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis] = args.parse("squeeze", ["|axis"])?;
    let remove: SmallVec<[bool; 8]> = match axis.filter(|axis| !axis.is_none()) {
        None => slf.dims().iter().map(|n| *n == 1).collect(),
        Some(axis) => {
            let selected = multi_axis_arg(Some(axis), slf.ndim())?;
            if selected
                .iter()
                .zip(slf.dims())
                .any(|(selected, n)| *selected && *n != 1)
            {
                return Err(PyValueError::new_err(
                    "cannot select an axis to squeeze out which has size not equal to one",
                ));
            }
            selected
        }
    };
    if remove.contains(&true) {
        without_axes(slf, &remove)
    } else {
        Ok(slf.clone().into_any())
    }
}

pub fn swapaxes<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis1, axis2] = args.exactly("ndarray.swapaxes")?;
    let nd = slf.ndim();
    let axis = |axis: &Obj<'py>, name: &str| -> PyResult<usize> {
        normalize_axis_named(slf.py(), axis.extract::<i32>()? as isize, nd, name)
    };
    let (a, b) = (axis(axis1, "axis1")?, axis(axis2, "axis2")?);
    let mut axes: SmallVec<[usize; 8]> = (0..nd).collect();
    axes.swap(a, b);
    Ok(permuted(slf, Some(&axes))?.into_any())
}

/// Like [`normalize_axis`] with an error that mentions the argument
/// (`check_and_adjust_axis_msg`).
pub fn normalize_axis_named(py: Python<'_>, axis: isize, nd: usize, name: &str) -> PyResult<usize> {
    normalize_axis(axis, nd).map_err(|err| {
        let class = imported!(py, ".exceptions", "AxisError").ok();
        class
            .and_then(|class| class.call1((axis, nd, name)).ok())
            .map_or(err, PyErr::from_value)
    })
}

pub fn transpose<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.no_keywords("ndarray.transpose")?;
    let axes = match args.positional {
        [] => return Ok(permuted(slf, None)?.into_any()),
        [axes] if axes.is_none() => return Ok(permuted(slf, None)?.into_any()),
        _ => spread_shape(args)?,
    };
    let nd = slf.ndim();
    if axes.len() != nd {
        return Err(PyValueError::new_err("axes don't match array"));
    }
    let mut seen: SmallVec<[bool; 8]> = smallvec::smallvec![false; nd];
    let mut permutation: SmallVec<[usize; 8]> = SmallVec::new();
    for axis in axes {
        let axis = normalize_axis(axis as i32 as isize, nd)?;
        if std::mem::replace(&mut seen[axis], true) {
            return Err(PyValueError::new_err("repeated axis in transpose"));
        }
        permutation.push(axis);
    }
    Ok(permuted(slf, Some(&permutation))?.into_any())
}

/// `arr.transpose(axes)`; without axes their order is reversed
/// (`PyArray_Transpose`).
pub fn permuted<'py>(slf: &Arr<'py>, axes: Option<&[usize]>) -> PyResult<Arr<'py>> {
    let nd = slf.ndim();
    let pick = |i: usize| axes.map_or(nd - 1 - i, |axes| axes[i]);
    let shape: Dims = (0..nd).map(|i| slf.dims()[pick(i)]).collect();
    let strides: Dims = (0..nd).map(|i| slf.strides()[pick(i)]).collect();
    // SAFETY: the same elements in another order.
    unsafe { relayout(slf, &shape, &strides) }
}

pub fn set_shape<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let shape = args.one("ndarray._set_shape")?;
    super::getset::set_shape_in_place(slf, shape)?;
    Ok(slf.py().None().into_bound(slf.py()))
}
