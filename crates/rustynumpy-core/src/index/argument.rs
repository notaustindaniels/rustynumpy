//! Array arguments, and turning them into what a function works with
//! (`PyArray_FromArray` and `PyArray_CheckAxis` in `ctors.c`).

use crate::alloc::Allocated;
use crate::dims::normalize_axis;
use crate::dtype::{DType, can_cast_types, requested_class};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::{RawArray, contiguity};
use crate::transfer::{assign_array, to_new};
use std::borrow::Borrow;
use std::ops::Deref;

/// An argument that is an array or can be turned into one.
///
/// NumPy converts arguments one after the other, with checks in between. A
/// function that takes an `Argument` converts it when its turn comes, so that a
/// host can pass its own objects and gets the first error NumPy would find.
/// Arrays are arguments, too: `&RawArray`, `RawArray` and `Allocated`.
pub trait Argument {
    type Array: Borrow<RawArray>;

    /// Returns the argument if it is an array, whatever its dtype, or else a new
    /// array of `dtype` made from it. `casting` is the rule for objects that
    /// first turn themselves into an array of another dtype.
    ///
    /// If `dtype` only stands for its class, like `m8` without a unit, the array
    /// gets the instance of the class that fits its elements.
    fn into_array(self, dtype: &DType, casting: Casting) -> Result<Self::Array>;
}

impl<A: Borrow<RawArray>> Argument for A {
    type Array = A;

    fn into_array(self, _: &DType, _: Casting) -> Result<A> {
        Ok(self)
    }
}

/// An array as it was given, or one made from it.
#[derive(Debug)]
pub(super) enum Input<A = RawArray> {
    Given(A),
    Made(Allocated),
}

impl<A: Borrow<RawArray>> Deref for Input<A> {
    type Target = RawArray;

    fn deref(&self) -> &RawArray {
        match self {
            Input::Given(array) => array.borrow(),
            Input::Made(array) => array,
        }
    }
}

/// What a function needs its arguments to be like in memory.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) enum Layout {
    Any,
    /// Contiguous in C order, aligned and writable (`NPY_ARRAY_CARRAY`). The last
    /// one makes a copy of read-only arrays, so that changing another view of
    /// them has no effect on the result.
    CArray,
    /// Contiguous in Fortran order.
    Fortran,
}

impl Layout {
    pub fn suits(self, array: &RawArray) -> bool {
        match self {
            Layout::Any => true,
            Layout::CArray => array.is_c_contiguous() && array.is_aligned() && array.is_writeable(),
            Layout::Fortran => array.is_f_contiguous(),
        }
    }

    /// The order of elements in a copy.
    fn order(self) -> Order {
        match self {
            Layout::Any => Order::Keep,
            Layout::CArray => Order::C,
            Layout::Fortran => Order::F,
        }
    }
}

/// Converts an array to `dtype` and `layout`, unless it has them already. If
/// `dtype` only stands for its class, every instance of the class will do.
///
/// # Safety
/// The array must be readable.
pub(super) unsafe fn convert<A: Borrow<RawArray>>(
    given: A,
    dtype: &DType,
    casting: Casting,
    layout: Layout,
) -> Result<Input<A>> {
    let array = given.borrow();
    let dtype = if requested_class(dtype) == Some(array.dtype.num()) {
        &array.dtype
    } else {
        dtype
    };
    if array.dtype == *dtype && layout.suits(array) {
        return Ok(Input::Given(given));
    }
    if !can_cast_types(&array.dtype, dtype, casting) {
        // `npy_set_invalid_cast_error`
        let what = if array.ndim() == 0 {
            "scalar"
        } else {
            "array data"
        };
        return Err(Error::type_(format!(
            "Cannot cast {what} from {:?} to {dtype:?} according to the rule '{casting}'",
            array.dtype
        )));
    }
    // SAFETY: forwarded.
    Ok(Input::Made(unsafe {
        to_new(array, dtype, layout.order())?
    }))
}

/// Resolves the axis of functions that treat an array without one as flat. The
/// result also has at least one dimension, and what belongs to one position of
/// the axis is contiguous in memory unless there are axes before it.
///
/// # Safety
/// The array must be readable.
pub(super) unsafe fn along_axis(array: &RawArray, axis: Option<isize>) -> Result<(Input, usize)> {
    let itemsize = array.itemsize() as isize;
    let is_flat = array.ndim() == 1;
    let flatten = array.ndim() == 0 || axis.is_none() && !is_flat;
    let axis = match axis {
        None => 0,
        Some(axis) => normalize_axis(axis, array.ndim().max(1))?,
    };
    if !flatten
        && contiguity(
            &array.shape[axis + 1..],
            &array.strides[axis + 1..],
            itemsize,
        )
        .0
    {
        return Ok((Input::Given(array.clone()), axis));
    }
    let size = array.size() as isize;
    if flatten && array.is_c_contiguous() {
        let writeable = array.is_writeable();
        let flat = RawArray::new(
            array.data,
            &[size],
            &[itemsize],
            array.dtype.clone(),
            writeable,
        );
        return Ok((Input::Given(flat), axis));
    }
    // SAFETY: forwarded.
    let mut copy = unsafe { to_new(array, &array.dtype, Order::C)? };
    if flatten {
        copy.set_layout(&[size], &[itemsize]);
    }
    Ok((Input::Made(copy), axis))
}

/// Runs `f` on a copy of `array` that is converted to `dtype` and contiguous in
/// C order, and copies the result back if it succeeds
/// (`NPY_ARRAY_WRITEBACKIFCOPY`). `overwrites` promises that `f` sets every
/// element, so that the old ones only matter for errors in converting them.
///
/// # Safety
/// The array must be readable and, unless it says that it is not, writable. It
/// must own valid elements or zeros.
pub(super) unsafe fn through_copy(
    array: &RawArray,
    dtype: &DType,
    overwrites: bool,
    f: impl FnOnce(&RawArray) -> Result<()>,
) -> Result<()> {
    let copy = if overwrites && array.dtype == *dtype {
        Allocated::uninit(&array.shape, dtype.clone(), Order::C)?
    } else {
        // SAFETY: forwarded.
        unsafe { to_new(array, dtype, Order::C)? }
    };
    if !array.is_writeable() {
        return Err(Error::value("WRITEBACKIFCOPY base is read-only"));
    }
    f(&copy)?;
    // SAFETY: forwarded; the shapes are the same.
    unsafe { assign_array(array, &copy, None, Casting::Unsafe) }
}
