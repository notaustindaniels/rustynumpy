//! `PyArray_FromAny` and what belongs to it (`_core/src/multiarray/ctors.c`), and
//! `_array_fromobject_generic` in `multiarraymodule.c`.

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use rustynumpy_core::args::{Casting, Dims, MAXDIMS, Order, Strides};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::cast::{cast_error, equiv_types};
use rustynumpy_core::dtype::{DType, TypeArg, TypeNum, can_cast_dtypes};

use super::discover::{adapt, default_dtype, discover};
use super::pack::{self, Simple, assign_from_cache};
use super::{NO_COPY, Request};
use crate::array::{self, this};
use crate::runtime::{Object, OrRaise};
use crate::scalars::{self, layout::Void};

/// What the result has to be like (the flags `NPY_ARRAY_*`). Nothing is copied unless it has to.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct Need {
    pub c_contiguous: bool,
    pub f_contiguous: bool,
    pub aligned: bool,
    pub writeable: bool,
    /// Native byte order.
    pub not_swapped: bool,
    /// Strides are multiples of the itemsize.
    pub element_strides: bool,
    /// Always copy.
    pub copy: bool,
    /// Fail instead of copying.
    pub no_copy: bool,
    /// Any conversion is fine. Without this and `same_kind_cast` it has to be safe.
    pub force_cast: bool,
    pub same_kind_cast: bool,
    /// No subclass.
    pub ensure_array: bool,
    /// Copy back with [`array::resolve_writeback`].
    pub writeback: bool,
}

impl Need {
    /// As it is, but of the dtype that is asked for.
    pub const FORCE_CAST: Need = Need { force_cast: true, ..Need::NOTHING };
    /// Aligned, and with a safe conversion (`NPY_ARRAY_ALIGNED`).
    pub const ALIGNED: Need = Need { aligned: true, ..Need::NOTHING };
    /// What C code reads without strides (`NPY_ARRAY_DEFAULT`), with a safe conversion.
    pub const CONTIGUOUS: Need =
        Need { c_contiguous: true, aligned: true, writeable: true, ..Need::NOTHING };
    pub const NOTHING: Need = Need {
        c_contiguous: false,
        f_contiguous: false,
        aligned: false,
        writeable: false,
        not_swapped: false,
        element_strides: false,
        copy: false,
        no_copy: false,
        force_cast: false,
        same_kind_cast: false,
        ensure_array: false,
        writeback: false,
    };
}

/// An array for any object (`PyArray_FromAny_int`), and whether the object was a scalar.
///
/// The result has between `min_depth` and `max_depth` dimensions.
pub fn from_any<'py>(
    object: &Object<'py>,
    request: &Request<'py>,
    min_depth: usize,
    max_depth: usize,
    need: Need,
) -> PyResult<(Object<'py>, bool)> {
    let py = object.py();
    if request.arg.is_none()
        && need == Need::NOTHING
        && min_depth == 0
        && array::is_array(object)
        && array::this(object).borrow().ndim() <= max_depth
    {
        return Ok((object.clone(), false));
    }
    let copy = match need {
        Need { no_copy: true, .. } => Some(false),
        Need { copy: true, .. } => Some(true),
        _ => None,
    };
    let found = discover(object, max_depth, request, copy)?;
    let was_scalar = found.cache.is_empty();
    let dtype = found.dtype.unwrap_or(DType::F64);
    let ndim = found.shape.len();
    if min_depth != 0 && ndim < min_depth {
        return Err(PyValueError::new_err("object of too small depth for desired array"));
    }
    if ndim > max_depth {
        return Err(PyValueError::new_err("object too deep for desired array"));
    }
    if let Some(only) = found.cache.first()
        && !only.is_sequence
    {
        let need = Need { copy: need.copy && !found.copied, ..need };
        let result = from_array(&only.value, Some(&dtype), request, need)?;
        return Ok((result, false));
    }
    if was_scalar
        && request.arg.is_none()
        && let Some(view) = view_of_void(object)?
    {
        return Ok((view, true));
    }
    // From here on there is no array that could be returned.
    if need.no_copy {
        return Err(PyValueError::new_err(NO_COPY));
    }
    if was_scalar
        && request.arg.is_none()
        && let Some(void) = Void::of(object)
    {
        let made = array::new(py, void.element().copy().or_raise()?)?;
        array::keep_dtype_object(&made, &void.dtype(py));
        return Ok((made, true));
    }
    if was_scalar
        && matches!(request.arg, Some(TypeArg::Instance(_)))
        && dtype.num().is_signed()
        && scalars::is_scalar(object)
    {
        // Differs from sequences and arrays: NaN is cast to an integer without an error.
        let made = array::new(py, from_scalar(object, &dtype)?)?;
        request.keep(&made);
        return Ok((made, true));
    }
    if need.writeback {
        return Err(PyTypeError::new_err("WRITEBACKIFCOPY used for non-array input."));
    }

    let dtype = sized(dtype);
    let order = if need.f_contiguous { Order::F } else { Order::C };
    // Subarrays have to be in one piece until they are filled.
    let has_subarray = dtype.subarray_parts().is_some();
    let order = if has_subarray { Order::C } else { order };
    // SAFETY: all elements are written, or the array is dropped.
    let made = unsafe { NdArray::uninit(&found.shape, &dtype, order) }.or_raise()?;
    let dest = without_subarray(&made, &dtype, ndim);
    if was_scalar {
        // SAFETY: the only element of a new array.
        unsafe {
            if !Simple::of(&dtype).store(object.as_ptr(), dest.data_ptr()) {
                pack::pack(object, &dtype, dest.data_ptr())?;
            }
        }
    } else {
        assign_from_cache(&dest, found.cache)?;
    }
    drop(dest);
    let made = match has_subarray && need.f_contiguous {
        true => made.copy_order(Order::F).or_raise()?,
        false => made,
    };
    let made = array::new(py, made)?;
    request.keep(&made);
    Ok((made, was_scalar))
}

/// Strings without a size get room for one character, because arrays cannot have empty elements.
pub fn sized(dtype: DType) -> DType {
    match dtype.num() {
        num @ (TypeNum::String | TypeNum::Unicode) if dtype.itemsize() == 0 => {
            default_dtype(num.into())
        }
        _ => dtype,
    }
}

/// The array before the dimensions of a subarray dtype were added to it: its elements are whole
/// subarrays.
fn without_subarray(array: &NdArray, dtype: &DType, ndim: usize) -> NdArray {
    if array.ndim() == ndim {
        return array.clone();
    }
    let shape = Dims::from_slice(&array.shape()[..ndim]);
    let strides = Strides::from_slice(&array.strides()[..ndim]);
    // SAFETY: the elements of the last axes lie next to each other, as in the dtype.
    unsafe { array.view_raw(array.data_ptr(), dtype.clone(), shape, strides) }
}

/// [`from_any`] with the requests that go beyond a single array (`PyArray_CheckFromAny_int`).
pub fn check_from_any<'py>(
    object: &Object<'py>,
    request: &Request<'py>,
    min_depth: usize,
    max_depth: usize,
    need: Need,
) -> PyResult<Object<'py>> {
    let native;
    let mut request = request;
    if need.not_swapped {
        let dtype = match &request.arg {
            Some(TypeArg::Instance(dtype)) => Some(dtype.clone()),
            _ => array::extract(object).map(|array| array.dtype().clone()),
        };
        if let Some(dtype) = dtype
            && !dtype.is_native()
        {
            native = Request::from(TypeArg::Instance(dtype.to_native()));
            request = &native;
        }
    }
    let (made, _) = from_any(object, request, min_depth, max_depth, need)?;
    if need.element_strides && !has_element_strides(&this(&made).borrow()) {
        if need.no_copy {
            return Err(PyValueError::new_err(NO_COPY));
        }
        return array::shape::new_copy(&made, Order::A);
    }
    Ok(made)
}

/// `PyArray_ElementStrides`
fn has_element_strides(array: &NdArray) -> bool {
    let itemsize = array.itemsize() as isize;
    array.strides().iter().all(|stride| stride.checked_rem(itemsize) == Some(0))
}

/// An array with another dtype or layout, or the array itself if nothing has to change
/// (`PyArray_FromArray`).
pub fn from_array<'py>(
    array: &Object<'py>,
    dtype: Option<&DType>,
    request: &Request<'py>,
    need: Need,
) -> PyResult<Object<'py>> {
    let own = this(array).handle();
    let mut dtype = match dtype {
        Some(dtype) => dtype.clone(),
        None if need == Need::NOTHING => return Ok(array.clone()),
        None => own.dtype().clone(),
    };
    if dtype.is_unsized() {
        dtype = match dtype.num() {
            TypeNum::String => DType::bytes(own.itemsize()),
            TypeNum::Unicode => DType::str_(own.itemsize() / 4),
            TypeNum::Void if !dtype.is_structured() => DType::void(own.itemsize()),
            _ => dtype,
        };
    }
    let casting = match need {
        Need { force_cast: true, .. } => Casting::Unsafe,
        Need { same_kind_cast: true, .. } => Casting::SameKind,
        _ => Casting::Safe,
    };
    if !can_cast(own.dtype(), &dtype, casting) {
        return Err(cast_error(own.dtype(), &dtype, casting, own.ndim() == 0)).or_raise();
    }
    let flags = own.flags();
    let copy = need.copy
        || (need.c_contiguous && !flags.contains(ArrayFlags::C_CONTIGUOUS))
        || (need.aligned && !flags.contains(ArrayFlags::ALIGNED))
        || (need.f_contiguous && !flags.contains(ArrayFlags::F_CONTIGUOUS))
        || (need.writeable && !flags.contains(ArrayFlags::WRITEABLE))
        || !equiv_types(own.dtype(), &dtype);
    if !copy {
        return match need.ensure_array && !array::is_exact(array) {
            true => {
                let py = array.py();
                let class = array::NDARRAY.get(py)?;
                array::create(py, &class, own.view(), Some(array), Some(array.clone()))
            }
            false => Ok(array.clone()),
        };
    }
    if need.no_copy {
        return Err(PyValueError::new_err(NO_COPY));
    }
    let order = match need {
        Need { f_contiguous: true, .. } => Order::F,
        Need { c_contiguous: true, .. } => Order::C,
        _ => Order::K,
    };
    let made = array::new_like(array, order, Some(&dtype), !need.ensure_array)?;
    let dest = this(&made).handle();
    // Every element goes to the whole subarray that stands for it. NumPy does so only if the
    // elements of the subarrays lie next to each other, and otherwise leaves them undefined.
    let missing = dest.ndim() - own.ndim();
    let source = if missing == 0 {
        own
    } else {
        let (mut shape, mut strides) = (Dims::from(own.shape()), Strides::from(own.strides()));
        shape.extend(std::iter::repeat_n(1, missing));
        strides.extend(std::iter::repeat_n(own.itemsize() as isize, missing));
        own.view_layout(0, shape, strides).or_raise()?
    };
    dest.assign(&source).or_raise()?;
    request.keep(&made);
    if need.writeback {
        array::set_writeback_base(&made, array)?;
    }
    Ok(made)
}

/// `PyArray_CanCastArrayTo`. `longdouble` is as large as `float64` here, but casts to it still count
/// as those to a larger type.
fn can_cast(from: &DType, to: &DType, casting: Casting) -> bool {
    let is_long = |dtype: &DType| matches!(dtype.num(), TypeNum::LongDouble | TypeNum::CLongDouble);
    if casting == Casting::Safe && is_long(from) && !is_long(to) && to.num().is_number() {
        return false;
    }
    can_cast_dtypes(from, to, casting)
}

/// An array without dimensions for a NumPy scalar, cast to the dtype (`PyArray_FromScalar`).
pub fn from_scalar(scalar: &Object<'_>, dtype: &DType) -> PyResult<NdArray> {
    let own = match Void::of(scalar) {
        // Its memory is that of an element already.
        Some(void) => void.element().copy().or_raise()?,
        None => pack::element(&scalars::dtype_of(scalar)?, scalar)?,
    };
    if equiv_types(own.dtype(), dtype) && own.dtype().is_equivalent(dtype) {
        return Ok(own.with_dtype(dtype.clone()));
    }
    let made = NdArray::zeros((), dtype).or_raise()?;
    made.assign(&own).or_raise()?;
    Ok(made)
}

/// A `np.void` that shows an element of an array gives a view of it, so that this works:
/// `np.asarray(a[1])["field"][...] = value`.
/// `None` for all other scalars, and if the scalar has its own memory.
fn view_of_void<'py>(object: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let py = object.py();
    let Some(void) = Void::of(object) else { return Ok(None) };
    if void.flags().contains(ArrayFlags::OWNDATA) {
        return Ok(None);
    }
    let class = array::NDARRAY.get(py)?;
    let handle = void.element().view();
    let view = array::create(py, &class, handle, None, Some(object.clone()))?;
    array::keep_dtype_object(&view, &void.dtype(py));
    if !void.flags().contains(ArrayFlags::WRITEABLE) {
        this(&view).update(|handle| handle.set_writeable(false)).or_raise()?;
    }
    Ok(Some(view))
}

/// How `np.array` and its relatives turn an object into an array.
pub struct Conversion {
    /// `None` copies if necessary.
    pub copy: Option<bool>,
    pub order: Order,
    pub subok: bool,
    pub ndmin: isize,
    pub ndmax: isize,
}

impl Default for Conversion {
    fn default() -> Conversion {
        Conversion { copy: None, order: Order::K, subok: false, ndmin: 0, ndmax: MAXDIMS as isize }
    }
}

/// `np.array(object, dtype, copy=, order=, subok=, ndmin=, ndmax=)` (`_array_fromobject_generic`)
pub fn from_object<'py>(
    object: &Object<'py>,
    request: &Request<'py>,
    how: &Conversion,
) -> PyResult<Object<'py>> {
    if how.ndmin > how.ndmax {
        return Err(PyValueError::new_err(format!("ndmin must be <= ndmax ({})", how.ndmax)));
    }
    let made = without_ndmin(object, request, how)?;
    let ndim = this(&made).borrow().ndim();
    if ndim as isize >= how.ndmin { Ok(made) } else { prepend_ones(&made, how) }
}

fn without_ndmin<'py>(
    object: &Object<'py>,
    request: &Request<'py>,
    how: &Conversion,
) -> PyResult<Object<'py>> {
    let py = object.py();
    let is_array = array::is_array(object);
    let adapted;
    let mut request = request;
    if is_array && (how.subok || array::is_exact(object)) {
        let has_order = || {
            let flags = this(object).borrow().flags();
            match how.order {
                Order::C => flags.contains(ArrayFlags::C_CONTIGUOUS),
                Order::F => flags.contains(ArrayFlags::F_CONTIGUOUS),
                _ => true,
            }
        };
        let dtype = match &request.arg {
            None => {
                if how.copy != Some(true) && has_order() {
                    return Ok(object.clone());
                }
                if how.copy == Some(false) {
                    return Err(PyValueError::new_err(NO_COPY));
                }
                return array::shape::new_copy(object, how.order);
            }
            Some(TypeArg::Instance(dtype)) => dtype,
            Some(TypeArg::Class(class)) => {
                let dtype = adapt(py, &this(object).handle(), *class)?;
                adapted = Request::from(TypeArg::Instance(dtype.clone()));
                request = &adapted;
                &dtype.clone()
            }
        };
        let is_equivalent = equiv_types(this(object).borrow().dtype(), dtype);
        if is_equivalent {
            if how.copy != Some(true) && has_order() {
                if request.is_dtype_of(object)? {
                    return Ok(object.clone());
                }
                let own = this(object).handle();
                // The same elements, but with the caller's dtype.
                let (shape, strides) = (own.shape().into(), own.strides().into());
                // SAFETY: elements that need no conversion have the same size and layout.
                let view = unsafe { own.view_raw(own.data_ptr(), dtype.clone(), shape, strides) };
                let view = array::view_of(object, view)?;
                request.keep(&view);
                return Ok(view);
            }
            if how.copy == Some(false) {
                return Err(PyValueError::new_err(
                    "Unable to avoid copy while creating a new array.",
                ));
            }
            // As in NumPy, the copy has the dtype of the array instead of the one asked for.
            return array::shape::new_copy(object, how.order);
        }
    }
    let is_fortran = is_array && {
        let flags = this(object).borrow().flags();
        flags.contains(ArrayFlags::F_CONTIGUOUS) && !flags.contains(ArrayFlags::C_CONTIGUOUS)
    };
    let need = Need {
        copy: how.copy == Some(true),
        no_copy: how.copy == Some(false),
        c_contiguous: how.order == Order::C,
        f_contiguous: how.order == Order::F || (how.order != Order::C && is_fortran),
        ensure_array: !how.subok,
        force_cast: true,
        ..Need::default()
    };
    check_from_any(object, request, 0, how.ndmax.clamp(0, MAXDIMS as isize) as usize, need)
}

/// A view with axes of length one in front (`_prepend_ones`).
fn prepend_ones<'py>(array: &Object<'py>, how: &Conversion) -> PyResult<Object<'py>> {
    let own = this(array).handle();
    let stride = match (own.shape().first(), own.strides().first()) {
        (Some(&length), Some(&stride))
            if how.order != Order::F && !(own.is_f_contiguous() && !own.is_c_contiguous()) =>
        {
            stride.wrapping_mul(length as isize)
        }
        _ => own.itemsize() as isize,
    };
    let missing = how.ndmin as usize - own.ndim();
    let mut shape = Dims::from_elem(1, missing);
    shape.extend_from_slice(own.shape());
    let mut strides = Strides::from_elem(stride, missing);
    strides.extend_from_slice(own.strides());
    // SAFETY: the same elements.
    let view = unsafe { own.view_raw(own.data_ptr(), own.dtype().clone(), shape, strides) };
    array::view_of(array, view)
}
