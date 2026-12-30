//! Creating arrays from shapes, other arrays and arbitrary objects
//! (`ctors.c`).

use super::coercion;
use super::convert::cast_to;
use super::{NewArray, buffer, interface, new_array, object};
use crate::casting::{can_cast_array_to, invalid_cast_error};
use crate::prelude::*;
use crate::scalar;
use crate::support::convert::CopyMode;
use crate::support::{attr, foreign, type_name_of};
use pyo3::exceptions::*;
use rustynumpy_core::alloc::{order_like, strides_like};
use rustynumpy_core::dims::{MAXDIMS, c_strides};
use rustynumpy_core::dtype::{DTypeClass, is_view_safe_cast, requested_class};
use rustynumpy_core::raw::strides_for;
use rustynumpy_core::{refs, transfer};

/// Raised for `copy=False` when there is no way around a copy.
const NO_COPY_MESSAGE: &str = "Unable to avoid copy while creating an array as requested.\n\
    If using `np.array(obj, copy=False)` replace it with `np.asarray(obj)` to allow a copy when needed \
    (no behavior change in NumPy 1.x).\n\
    For more details, see https://numpy.org/devdocs/numpy_2_0_migration_guide.html\
    #adapting-to-changes-in-the-copy-keyword.";

#[cold]
pub fn no_copy_error() -> PyErr {
    PyValueError::new_err(NO_COPY_MESSAGE)
}

/// For new arrays whose `__array_finalize__` has changed what still has to be used.
#[cold]
pub fn changed_by_finalize(array: &Arr<'_>) -> PyErr {
    PyValueError::new_err(format!(
        "{}.__array_finalize__ must not change the shape, dtype or memory of a new array",
        type_name_of(array)
    ))
}

/// Makes sure that a new array still has as many elements of the same size as it was created
/// with, for functions that rely on it. Another shape is all right.
pub fn check_size(array: &Arr<'_>, expected: &RawArray) -> PyResult<()> {
    match array.size() == expected.size() && array.itemsize() == expected.itemsize() {
        true => Ok(()),
        false => Err(changed_by_finalize(array)),
    }
}

/// Splits a (possibly nested) subarray dtype into the dtype and shape an array
/// of it gets in addition to its own shape.
pub fn undecorate(dtype: &DType) -> (DType, Dims) {
    let mut shape = Dims::new();
    let mut dtype = dtype;
    while let Some((base, dims)) = dtype.subarray_info() {
        shape.extend_from_slice(dims);
        dtype = base;
    }
    (dtype.clone(), shape)
}

/// How a new array is laid out in memory.
#[derive(Clone, Copy)]
pub enum Layout<'a> {
    C,
    F,
    /// Exactly these strides, a permutation of contiguous ones.
    Strides(&'a [isize]),
}

impl Layout<'_> {
    pub fn fortran(yes: bool) -> Layout<'static> {
        if yes { Layout::F } else { Layout::C }
    }
}

/// Options for [`allocate`].
#[derive(Default)]
pub struct Options<'a, 'py> {
    pub subtype: Option<&'a Bound<'py, PyType>>,
    pub finalize: Option<&'a Obj<'py>>,
    /// Fill with zeros instead of leaving the memory as it is.
    pub zeroed: bool,
    /// Allow strings of length 0, which otherwise get room for one character.
    pub allow_empty_string: bool,
    /// Take the dtype as it is, even if it is a subarray.
    pub keep_dtype: bool,
}

/// A new array with memory of its own (`PyArray_NewFromDescr` without data).
///
/// Object elements start as null, which counts as `None`, unless `zeroed`.
pub fn allocate<'py>(
    py: Python<'py>,
    dtype: &DType,
    shape: &[isize],
    layout: Layout<'_>,
    options: Options<'_, 'py>,
) -> PyResult<Arr<'py>> {
    if shape.len() > MAXDIMS {
        return Err(PyValueError::new_err(format!(
            "number of dimensions must be within [0, {MAXDIMS}]"
        )));
    }
    dtype.check_storage().or_raise()?;
    if dtype.has_subarray() && !options.keep_dtype {
        let (base, inner) = undecorate(dtype);
        let mut full = Dims::from_slice(shape);
        full.extend_from_slice(&inner);
        let mut strides = Dims::new();
        let layout = match layout {
            Layout::Strides(outer) => {
                strides.extend_from_slice(outer);
                strides.extend(c_strides(&inner, base.itemsize() as isize));
                Layout::Strides(&strides)
            }
            layout => layout,
        };
        return allocate(py, &base, &full, layout, options);
    }
    let sized;
    let dtype = if dtype.num().is_string() && dtype.itemsize() == 0 && !options.allow_empty_string {
        sized = dtype.of_new_array();
        &sized
    } else {
        dtype
    };
    let allocated = match (layout, options.zeroed) {
        (Layout::Strides(strides), zeroed) => {
            Allocated::with_strides(shape, strides, dtype.clone(), zeroed).and_then(|out| {
                if zeroed {
                    // SAFETY: a new array of ours.
                    unsafe { refs::zero_fill(out.raw())? };
                }
                Ok(out)
            })
        }
        (Layout::C, true) => Allocated::zeros(shape, dtype.clone(), Order::C),
        (Layout::F, true) => Allocated::zeros(shape, dtype.clone(), Order::F),
        (Layout::C, false) => Allocated::uninit(shape, dtype.clone(), Order::C),
        (Layout::F, false) => Allocated::uninit(shape, dtype.clone(), Order::F),
    }
    .or_raise()?;
    PyArray::wrap_allocated(py, allocated, options.subtype, options.finalize)
}

/// Describes existing memory for [`view_memory`].
pub struct Memory<'a, 'py> {
    pub data: *mut u8,
    /// Without strides the array has no gaps. It is in C order unless only
    /// `F_CONTIGUOUS` is among the flags.
    pub strides: Option<&'a [isize]>,
    pub flags: ArrayFlags,
    /// Keeps the memory alive.
    pub base: Option<Obj<'py>>,
    pub subtype: Option<&'a Bound<'py, PyType>>,
    pub finalize: Option<&'a Obj<'py>>,
}

impl Memory<'_, '_> {
    /// The order of elements without gaps.
    fn order(&self) -> Order {
        let is_fortran = self.flags.contains(ArrayFlags::F_CONTIGUOUS)
            && !self.flags.contains(ArrayFlags::C_CONTIGUOUS);
        if is_fortran { Order::F } else { Order::C }
    }
}

/// An array "around" the address 0, which is where others have arrays without elements. In NumPy it
/// gets memory of its own, and the base nevertheless.
pub fn without_memory<'py>(
    descr: &Descr<'py>,
    shape: &[isize],
    memory: Memory<'_, 'py>,
    allow_empty_string: bool,
) -> PyResult<Arr<'py>> {
    let options = Options {
        subtype: memory.subtype,
        finalize: memory.finalize,
        allow_empty_string,
        ..Options::default()
    };
    let layout = Layout::fortran(memory.order() == Order::F);
    let array = allocate(descr.py(), descr.dtype(), shape, layout, options)?;
    if array.size() != 0 && array.itemsize() != 0 {
        return Err(PyValueError::new_err(
            "data is NULL but array contains data, in older versions of NumPy this may have used the scalar path.  \
             To get the scalar path you must leave the data field undefined.",
        ));
    }
    if let Some(base) = memory.base {
        // SAFETY: a new array, which has no base yet.
        unsafe { super::set_base(&array, &base) };
    }
    Ok(array)
}

/// An array around existing memory (`PyArray_NewFromDescrAndBase`).
///
/// # Safety
/// The memory must be valid for the shape, strides and dtype for as long as
/// `base` lives.
pub unsafe fn view_memory<'py>(
    descr: &Descr<'py>,
    shape: &[isize],
    memory: Memory<'_, 'py>,
) -> PyResult<Arr<'py>> {
    let py = descr.py();
    if memory.data.is_null() {
        return without_memory(descr, shape, memory, false);
    }
    descr.dtype().check_storage().or_raise()?;
    let (base, inner) = undecorate(descr.dtype());
    let base_descr;
    let (descr, shape) = if descr.dtype().has_subarray() {
        base_descr = PyDescr::from_dtype(py, &base);
        let mut full = Dims::from_slice(shape);
        full.extend_from_slice(&inner);
        (&base_descr, full)
    } else {
        (descr, Dims::from_slice(shape))
    };
    let itemsize = base.itemsize();
    let order = memory.order();
    let strides = match memory.strides {
        Some(outer) => {
            let mut strides = Dims::from_slice(outer);
            strides.extend(c_strides(&inner, itemsize as isize));
            strides
        }
        None => strides_for(&shape, itemsize, order),
    };
    let mut raw = RawArray {
        data: memory.data,
        shape,
        strides,
        dtype: base,
        flags: memory
            .flags
            .without(ArrayFlags::WRITEBACKIFCOPY | ArrayFlags::OWNDATA),
    };
    raw.update_flags();
    if memory.strides.is_none() {
        raw.set_order(order);
    }
    let how = NewArray {
        subtype: memory.subtype,
        base: memory.base,
        finalize: memory.finalize,
    };
    // SAFETY: guaranteed by the caller.
    unsafe { new_array(descr, &raw, how) }
}

/// A new array with the layout of another (`PyArray_NewLikeArrayWithShape`).
/// `dtype` and `shape` default to the prototype's.
pub fn new_like<'py>(
    prototype: &Arr<'py>,
    order: Order,
    dtype: Option<&DType>,
    shape: Option<&[isize]>,
    subok: bool,
) -> PyResult<Arr<'py>> {
    let raw = prototype.raw();
    let dtype = dtype.unwrap_or(&raw.dtype);
    let shape = shape.unwrap_or(&raw.shape);
    let itemsize = match (dtype.itemsize(), dtype.num()) {
        (0, TypeNum::String) => 1,
        (0, TypeNum::Unicode) => 4,
        (size, _) => size,
    };
    let strides;
    // The items of subarray dtypes are part of the array, and `F` holds for them, too.
    let layout = match order_like(&raw, order, shape.len()) {
        Order::Keep => {
            strides = strides_like(&raw, order, itemsize, shape);
            Layout::Strides(&strides)
        }
        order => Layout::fortran(order == Order::F),
    };
    let class = prototype.get_type();
    let options = Options {
        subtype: subok.then_some(&class),
        finalize: subok.then_some(prototype.as_any()),
        ..Options::default()
    };
    let array = allocate(prototype.py(), dtype, shape, layout, options)?;
    fill_none(&array)?;
    Ok(array)
}

/// Lets `write` fill a new array of `dtype` with `ndim` dimensions. If the elements are
/// subarrays, the array has got their axes as well, but `write` does not see these.
pub fn fill_elements(
    array: &Arr<'_>,
    dtype: &DType,
    ndim: usize,
    write: impl FnOnce(&RawArray) -> PyResult<()>,
) -> PyResult<()> {
    let raw = array.raw();
    dtype.check_storage().or_raise()?;
    // `__array_finalize__` may have removed the axes again, like that of `np.matrix`.
    if !dtype.has_subarray() || raw.ndim() == ndim {
        return write(&raw);
    }
    let (base, inner) = undecorate(dtype);
    if raw.dtype != base || raw.shape.get(ndim..) != Some(&inner[..]) {
        return Err(changed_by_finalize(array));
    }
    let elements = |raw: &RawArray| {
        let (shape, strides) = (&raw.shape[..ndim], &raw.strides[..ndim]);
        RawArray::new(raw.data, shape, strides, dtype.clone(), true)
    };
    let itemsize = raw.itemsize() as isize;
    if raw.strides[ndim..] == c_strides(&raw.shape[ndim..], itemsize)[..] {
        return write(&elements(&raw));
    }
    // The memory of a subarray is scattered in Fortran order. NumPy writes it in one piece
    // nevertheless, so that the elements overlap and leave gaps. Here they go through an array
    // of which only the axes that `write` sees are in this order.
    let (outer, inner) = raw.shape.split_at(ndim);
    let shape: Dims = outer.iter().rev().chain(inner).copied().collect();
    let memory = Allocated::uninit(&shape, raw.dtype.clone(), Order::C).or_raise()?;
    let mut ordered = memory.raw().clone();
    ordered.shape[..ndim].reverse();
    ordered.strides[..ndim].reverse();
    write(&elements(&ordered))?;
    // SAFETY: a new array of the same shape.
    unsafe { transfer::assign_array(&raw, &ordered, None, Casting::Unsafe).or_raise() }
}

/// Replaces the null pointers in a new object array by `None`. NumPy reads both
/// alike, but other users of the memory may not.
pub fn fill_none(array: &Arr<'_>) -> PyResult<()> {
    if array.dtype().has_refs() {
        let raw = array.raw();
        // SAFETY: the caller has just created the array. That of a derived class may have got
        // other elements by `__array_finalize__`.
        unsafe {
            if !array.is_base_class() {
                refs::clear(&raw);
            }
            refs::none_fill(&raw).or_raise()?;
        }
    }
    Ok(())
}

/// `arr.copy(order)` (`PyArray_NewCopy`).
pub fn new_copy<'py>(array: &Arr<'py>, order: Order) -> PyResult<Arr<'py>> {
    let copy = new_like(array, order, None, None, true)?;
    // SAFETY: a new array of the same shape.
    unsafe { transfer::assign_array(&copy.raw(), &array.raw(), None, Casting::Unsafe).or_raise()? };
    Ok(copy)
}

/// `arr.view()` with another class but the same dtype and shape
/// (`PyArray_View`).
pub fn view_as<'py>(array: &Arr<'py>, subtype: Option<&Bound<'py, PyType>>) -> PyResult<Arr<'py>> {
    let raw = array.raw().with_layout(array.dims(), array.strides());
    // SAFETY: the same memory.
    unsafe { view_through(array, &raw, subtype) }
}

/// A view of an array's memory with another layout. It has the class of the array
/// unless there is a `subtype`.
///
/// # Safety
/// The layout must be valid for the memory of the array, and its dtype must be
/// that of the array.
pub unsafe fn view_through<'py>(
    array: &Arr<'py>,
    layout: &RawArray,
    subtype: Option<&Bound<'py, PyType>>,
) -> PyResult<Arr<'py>> {
    let class = array.get_type();
    let descr = array.descr().clone();
    let how = NewArray {
        subtype: Some(subtype.unwrap_or(&class)),
        base: Some(array.clone().into_any()),
        finalize: Some(array.as_any()),
    };
    // SAFETY: guaranteed by the caller. The base keeps the memory alive.
    unsafe { new_array(&descr, layout, how) }
}

/// The array itself, or a copy that fulfils the requirements
/// (`PyArray_FromArray`).
pub fn from_array<'py>(
    array: &Arr<'py>,
    dtype: Option<&DType>,
    flags: Requirements,
) -> PyResult<Arr<'py>> {
    let old = array.dtype().clone();
    let sized;
    let dtype = match dtype {
        None if flags.is_empty() => return Ok(array.clone()),
        None => &old,
        Some(dtype) if dtype.is_unsized() => {
            sized = dtype.with_itemsize(old.itemsize());
            &sized
        }
        Some(dtype) => dtype,
    };
    let casting = if flags.contains(ArrayFlags::FORCECAST) {
        Casting::Unsafe
    } else if flags.same_kind {
        Casting::SameKind
    } else {
        Casting::Safe
    };
    if !can_cast_array_to(array, dtype, casting) {
        return Err(invalid_cast_error(&old, dtype, casting, array.ndim() == 0));
    }
    let has = array.flags();
    let layout = ArrayFlags::C_CONTIGUOUS
        | ArrayFlags::F_CONTIGUOUS
        | ArrayFlags::ALIGNED
        | ArrayFlags::WRITEABLE;
    let copy = flags.contains(ArrayFlags::ENSURECOPY)
        || (flags.flags & layout).without(has) != ArrayFlags::NONE
        || !is_view_safe_cast(&old, dtype);
    if !copy {
        return if flags.contains(ArrayFlags::ENSUREARRAY) && !array.is_base_class() {
            view_as(array, Some(&super::ARRAY_TYPE.bind(array.py())))
        } else {
            Ok(array.clone())
        };
    }
    if flags.contains(ArrayFlags::ENSURENOCOPY) {
        return Err(no_copy_error());
    }
    let order = if flags.contains(ArrayFlags::F_CONTIGUOUS) {
        Order::F
    } else if flags.contains(ArrayFlags::C_CONTIGUOUS) {
        Order::C
    } else {
        Order::Keep
    };
    let subok = !flags.contains(ArrayFlags::ENSUREARRAY);
    let out = new_like(array, order, Some(dtype), None, subok)?;
    fill_elements(&out, dtype, array.ndim(), |out| {
        // SAFETY: a new array of the same shape.
        unsafe { transfer::assign_array(out, &array.raw(), None, Casting::Unsafe).or_raise() }
    })?;
    // Callers rely on this, whatever `__array_finalize__` does.
    // A view of a zero-width string field keeps its dtype. A copy has
    // space for one character, as in allocate() above.
    let is_as_wanted = dtype.has_subarray()
        || out.dtype().equiv(dtype)
        || (dtype.is_unsized() && out.dtype().equiv(&dtype.of_new_array()));
    if !is_as_wanted || flags.contains(ArrayFlags::ALIGNED) && !out.raw().is_aligned() {
        return Err(changed_by_finalize(&out));
    }
    if flags.contains(ArrayFlags::WRITEBACKIFCOPY) {
        object::set_writeback_base(&out, array)?;
    }
    Ok(out)
}

/// What an array returned by [`from_any`] must look like.
#[derive(Clone, Copy)]
pub struct Requirements {
    /// Requirements among the `NPY_ARRAY_*` flags.
    pub flags: ArrayFlags,
    /// Allow casts within a kind (`NPY_ARRAY_SAME_KIND_CASTING`).
    pub same_kind: bool,
}

impl Requirements {
    pub const NONE: Requirements = Requirements {
        flags: ArrayFlags::NONE,
        same_kind: false,
    };

    fn contains(&self, flag: ArrayFlags) -> bool {
        self.flags.contains(flag)
    }

    fn is_empty(&self) -> bool {
        self.flags == ArrayFlags::NONE && !self.same_kind
    }
}

impl From<ArrayFlags> for Requirements {
    fn from(flags: ArrayFlags) -> Requirements {
        Requirements {
            flags,
            same_kind: false,
        }
    }
}

/// The dtype argument of [`from_any`]: an instance, just a class, or nothing.
#[derive(Clone, Default)]
pub struct Wanted {
    pub dtype: Option<DType>,
    pub class: Option<DTypeClass>,
}

impl Wanted {
    pub const ANYTHING: Wanted = Wanted {
        dtype: None,
        class: None,
    };
}

impl From<&DType> for Wanted {
    /// `np.dtype('S')` and the like only stand for their class.
    fn from(dtype: &DType) -> Wanted {
        let class = Some(DTypeClass::Num(dtype.num()));
        let is_class = requested_class(dtype).is_some();
        Wanted {
            dtype: (!is_class).then(|| dtype.clone()),
            class,
        }
    }
}

impl From<&crate::descr::construct::DTypeArg<'_>> for Wanted {
    fn from(arg: &crate::descr::construct::DTypeArg<'_>) -> Wanted {
        Wanted {
            dtype: arg.descr.as_ref().map(|descr| descr.dtype().clone()),
            class: arg.class,
        }
    }
}

/// `np.array(obj, dtype)` in all its variations (`PyArray_FromAny`). The number of
/// dimensions is not limited if `max_depth` is 0. The bool tells whether the
/// object was a scalar.
#[inline]
pub fn from_any<'py>(
    obj: &Obj<'py>,
    wanted: &Wanted,
    min_depth: usize,
    max_depth: usize,
    flags: Requirements,
) -> PyResult<(Arr<'py>, bool)> {
    from_any_up_to(
        obj,
        wanted,
        min_depth,
        if max_depth == 0 { MAXDIMS } else { max_depth },
        flags,
    )
}

/// [`from_any`] where a `max_depth` of 0 makes everything a scalar
/// (`PyArray_FromAny_int`).
fn from_any_up_to<'py>(
    obj: &Obj<'py>,
    wanted: &Wanted,
    min_depth: usize,
    max_depth: usize,
    mut flags: Requirements,
) -> PyResult<(Arr<'py>, bool)> {
    let py = obj.py();
    if wanted.dtype.is_none()
        && wanted.class.is_none()
        && flags.is_empty()
        && min_depth == 0
        && let Ok(array) = obj.cast::<PyArray>()
    {
        return Ok((array.clone(), false));
    }
    let copy = if flags.contains(ArrayFlags::ENSURENOCOPY) {
        CopyMode::Never
    } else if flags.contains(ArrayFlags::ENSURECOPY) {
        CopyMode::Always
    } else {
        CopyMode::IfNeeded
    };
    let found = coercion::discover(obj, max_depth, wanted.class, wanted.dtype.as_ref(), copy)?;
    let was_scalar = found.is_scalar();
    let ndim = found.shape.len();
    let dtype = found
        .dtype
        .clone()
        .unwrap_or_else(|| DType::builtin(TypeNum::Double));
    if min_depth != 0 && ndim < min_depth {
        return Err(PyValueError::new_err(
            "object of too small depth for desired array",
        ));
    }
    if ndim > max_depth {
        return Err(PyValueError::new_err("object too deep for desired array"));
    }
    if let Some(array) = found.single_array() {
        if found.copied_by_array {
            flags.flags.set(ArrayFlags::ENSURECOPY, false);
        }
        return Ok((from_array(array, Some(&dtype), flags)?, was_scalar));
    }
    if was_scalar
        && wanted.dtype.is_none()
        && wanted.class.is_none()
        && scalar::api::is_void_view(obj)
    {
        return Ok((scalar::api::view_void(obj)?, true));
    }
    if copy == CopyMode::Never {
        return Err(no_copy_error());
    }
    if was_scalar && wanted.dtype.is_some() && dtype.num().is_signed() && scalar::is_scalar(obj) {
        // Integers may overflow here, for historical reasons.
        return Ok((from_scalar(obj, Some(&dtype))?, true));
    }
    if flags.contains(ArrayFlags::WRITEBACKIFCOPY) {
        return Err(PyTypeError::new_err(
            "WRITEBACKIFCOPY used for non-array input.",
        ));
    }
    let layout = Layout::fortran(flags.contains(ArrayFlags::F_CONTIGUOUS));
    let array = allocate(py, &dtype, &found.shape, layout, Options::default())?;
    fill_elements(&array, &dtype, ndim, |array| {
        // SAFETY: a new array with the shape that was found.
        unsafe {
            if was_scalar {
                coercion::pack(&array.dtype, obj, array.data)
            } else {
                coercion::assign_from_cache(array, found)
            }
        }
    })?;
    Ok((array, was_scalar))
}

/// [`from_any`] with requirements that cannot be fulfilled by the dtype alone, and
/// exactly the given limit (`PyArray_CheckFromAny_int`).
pub fn check_from_any<'py>(
    obj: &Obj<'py>,
    wanted: &Wanted,
    min_depth: usize,
    max_depth: usize,
    flags: Requirements,
) -> PyResult<Arr<'py>> {
    let native;
    let mut wanted = wanted;
    if flags.contains(ArrayFlags::NOTSWAPPED) {
        let dtype = match (&wanted.dtype, obj.cast::<PyArray>()) {
            (Some(dtype), _) => Some(dtype.clone()),
            (None, Ok(array)) => Some(array.dtype().clone()),
            _ => None,
        };
        if let Some(dtype) = dtype {
            let dtype = dtype.to_native();
            native = Wanted {
                class: Some(DTypeClass::Num(dtype.num())),
                dtype: Some(dtype),
            };
            wanted = &native;
        }
    }
    let (array, _) = from_any_up_to(obj, wanted, min_depth, max_depth, flags)?;
    let itemsize = array.itemsize() as isize;
    let has_element_strides =
        itemsize == 0 || array.strides().iter().all(|stride| stride % itemsize == 0);
    if flags.contains(ArrayFlags::ELEMENTSTRIDES) && !has_element_strides {
        if flags.contains(ArrayFlags::ENSURENOCOPY) {
            return Err(no_copy_error());
        }
        return new_copy(&array, Order::Any);
    }
    Ok(array)
}

/// `np.asanyarray(obj)`
pub fn as_any_array<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    Ok(from_any(obj, &Wanted::ANYTHING, 0, MAXDIMS, Requirements::NONE)?.0)
}

/// An argument that is an array already, or made into one with ordinary memory, whatever the
/// object exposes (`PyArray_Converter`).
pub fn array_arg<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    match obj.cast::<PyArray>() {
        Ok(array) => Ok(array.clone()),
        Err(_) => {
            let flags = ArrayFlags::CARRAY_RO.into();
            Ok(from_any(obj, &Wanted::ANYTHING, 0, MAXDIMS, flags)?.0)
        }
    }
}

/// `np.asanyarray(obj, dtype)`, allowing any cast from arrays.
pub fn as_array_of<'py>(obj: &Obj<'py>, dtype: &DType, flags: ArrayFlags) -> PyResult<Arr<'py>> {
    Ok(from_any(obj, &Wanted::from(dtype), 0, MAXDIMS, flags.into())?.0)
}

/// An `ndarray` that is no instance of a subclass (`PyArray_EnsureArray`).
pub fn ensure_array<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    match obj.cast::<PyArray>() {
        Ok(array) if array.is_base_class() => Ok(array.clone()),
        Ok(array) => view_as(array, Some(&super::ARRAY_TYPE.bind(obj.py()))),
        Err(_) if scalar::is_scalar(obj) => from_scalar(obj, None),
        Err(_) => Ok(from_any(
            obj,
            &Wanted::ANYTHING,
            0,
            MAXDIMS,
            ArrayFlags::ENSUREARRAY.into(),
        )?
        .0),
    }
}

/// `PyArray_EnsureAnyArray`
pub fn ensure_any_array<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    match obj.cast::<PyArray>() {
        Ok(array) => Ok(array.clone()),
        Err(_) => ensure_array(obj),
    }
}

/// A 0-d array with the value of an array scalar, optionally cast
/// (`PyArray_FromScalar`).
pub fn from_scalar<'py>(obj: &Obj<'py>, dtype: Option<&DType>) -> PyResult<Arr<'py>> {
    let py = obj.py();
    if dtype.is_none() && scalar::api::is_void_view(obj) {
        return scalar::api::view_void(obj);
    }
    let own = scalar::api::value_descr(obj)?;
    // Empty strings leave their only byte alone.
    let zeroed = own.dtype().itemsize() == 0;
    let array = allocate(
        py,
        own.dtype(),
        &[],
        Layout::C,
        Options {
            zeroed,
            ..Options::default()
        },
    )?;
    // SAFETY: the array has one element of the scalar's dtype.
    unsafe { scalar::api::write_value(obj, array.data())? };
    let Some(dtype) = dtype else { return Ok(array) };
    let own = array.dtype().clone();
    if own.equiv(dtype) {
        // SAFETY: equivalent dtypes, and nobody else has seen the array.
        unsafe { super::set_descr(&array, &PyDescr::from_dtype(py, dtype)) };
        return Ok(array);
    }
    cast_to(&array, dtype, Order::C)
}

/// Converts objects that support one of the array protocols, or returns `None`
/// (`_array_from_array_like`). Protocols are tried in this order: buffers,
/// `__array_struct__`, `__array_interface__` and `__array__`.
pub fn from_array_like<'py>(
    obj: &Obj<'py>,
    requested: Option<&Descr<'py>>,
    writeable: bool,
    copy: CopyMode,
    copied: &mut bool,
) -> PyResult<Option<Arr<'py>>> {
    let py = obj.py();
    // SAFETY: a protocol check on a live object.
    if unsafe { ffi::PyObject_CheckBuffer(obj.as_ptr()) } != 0
        && !obj.is_instance_of::<PyBytes>()
        && !obj.is_instance_of::<PyString>()
    {
        // Objects that fail to give a buffer may still support another way.
        // SAFETY: returns a new reference or fails.
        let view =
            unsafe { Bound::from_owned_ptr_or_err(py, ffi::PyMemoryView_FromObject(obj.as_ptr())) };
        if let Ok(view) = view {
            let array = buffer::from_memoryview(&view)?;
            if writeable {
                array.require_writeable("PEP 3118 buffer")?;
            }
            return Ok(Some(array));
        }
    }
    let mut array = interface::from_struct(obj)?;
    if array.is_none() {
        array = interface::from_interface(obj)?;
    }
    if array.is_none() {
        array = from_array_method(obj, requested, copy, copied)?;
    }
    if writeable && let Some(array) = &array {
        array.require_writeable("array interface object")?;
    }
    Ok(array)
}

/// Calls `obj.__array__()` if there is such a method
/// (`PyArray_FromArrayAttr_int`).
pub fn from_array_method<'py>(
    obj: &Obj<'py>,
    requested: Option<&Descr<'py>>,
    copy: CopyMode,
    copied: &mut bool,
) -> PyResult<Option<Arr<'py>>> {
    let py = obj.py();
    let Some(method) = attr::special_on_instance(obj, intern!(py, "__array__"))? else {
        return Ok(None);
    };
    if attr::is_unbound(obj, &method) {
        return Ok(None);
    }
    let call = |kwargs: Option<&Bound<'py, PyDict>>| match requested {
        Some(descr) => method.call((descr,), kwargs),
        None => method.call((), kwargs),
    };
    let kwargs = match copy {
        CopyMode::IfNeeded => None,
        copy => {
            let kwargs = PyDict::new(py);
            kwargs.set_item(intern!(py, "copy"), copy == CopyMode::Always)?;
            Some(kwargs)
        }
    };
    let result = match call(kwargs.as_ref()) {
        Ok(result) => {
            *copied |= copy == CopyMode::Always;
            result
        }
        Err(err) => {
            // Methods written for NumPy 1 do not know about `copy`.
            let unsupported = kwargs.is_some()
                && err.is_instance_of::<PyTypeError>(py)
                && err
                    .value(py)
                    .str()?
                    .to_string_lossy()
                    .contains("__array__() got an unexpected keyword argument 'copy'");
            if !unsupported {
                return Err(err);
            }
            crate::support::deprecated(
                py,
                "__array__ implementation doesn't accept a copy keyword, so passing copy=False failed. __array__ \
                 must implement 'dtype' and 'copy' keyword arguments. To learn more, see the migration guide \
                 https://numpy.org/devdocs/numpy_2_0_migration_guide.html#adapting-to-changes-in-the-copy-keyword",
            )?;
            if copy == CopyMode::Never {
                return Err(no_copy_error());
            }
            call(None)?
        }
    };
    match result.cast_into::<PyArray>() {
        Ok(array) => Ok(Some(array)),
        Err(_) => Err(PyValueError::new_err(
            "object __array__ method not producing an array",
        )),
    }
}

impl PyArray {
    /// Wraps an engine allocation, which the array takes over.
    pub fn from_allocated<'py>(py: Python<'py>, array: Allocated) -> PyResult<Arr<'py>> {
        PyArray::from_allocated_as(py, array, None, None)
    }

    /// Like [`PyArray::from_allocated`] for a subclass; `finalize` is passed to
    /// `__array_finalize__`.
    pub fn from_allocated_as<'py>(
        py: Python<'py>,
        array: Allocated,
        subtype: Option<&Bound<'py, PyType>>,
        finalize: Option<&Obj<'py>>,
    ) -> PyResult<Arr<'py>> {
        let dtype = &array.raw().dtype;
        if dtype.num().is_string() && dtype.is_unsized() {
            // New arrays have room for at least one character.
            let options = Options {
                subtype,
                finalize,
                zeroed: true,
                ..Options::default()
            };
            return allocate(py, dtype, &array.raw().shape, Layout::C, options);
        }
        PyArray::wrap_allocated(py, array, subtype, finalize)
    }

    /// Like [`PyArray::from_allocated_as`], but strings may have the length 0.
    pub fn wrap_allocated<'py>(
        py: Python<'py>,
        array: Allocated,
        subtype: Option<&Bound<'py, PyType>>,
        finalize: Option<&Obj<'py>>,
    ) -> PyResult<Arr<'py>> {
        let descr = PyDescr::from_dtype(py, &array.raw().dtype);
        let (mut raw, buffer) = array.into_parts();
        raw.flags |= ArrayFlags::OWNDATA;
        let how = NewArray {
            subtype,
            base: None,
            finalize,
        };
        // SAFETY: the block and its allocator belong to this array.
        unsafe { super::new_array_object(&descr, (&raw).into(), how, Some(buffer)) }
    }

    /// A view of other memory with `base` keeping it alive.
    ///
    /// # Safety
    /// `raw` must describe memory that stays valid as long as `base` lives.
    pub unsafe fn from_raw<'py>(
        raw: &RawArray,
        base: &Obj<'py>,
        subtype: Option<&Bound<'py, PyType>>,
        finalize: Option<&Obj<'py>>,
    ) -> PyResult<Arr<'py>> {
        let descr = PyDescr::from_dtype(base.py(), &raw.dtype);
        let mut raw = raw.clone();
        raw.flags = raw
            .flags
            .without(ArrayFlags::OWNDATA | ArrayFlags::WRITEBACKIFCOPY);
        let how = NewArray {
            subtype,
            base: Some(base.clone()),
            finalize,
        };
        // SAFETY: guaranteed by the caller.
        unsafe { new_array(&descr, &raw, how) }
    }

    /// `np.empty(shape, dtype)`. Object elements are null, which reads as `None`.
    pub fn empty<'py>(
        py: Python<'py>,
        shape: &[isize],
        dtype: &DType,
        order: Order,
    ) -> PyResult<Arr<'py>> {
        PyArray::from_allocated(
            py,
            Allocated::uninit(shape, dtype.clone(), order).or_raise()?,
        )
    }

    /// `np.zeros(shape, dtype)`.
    pub fn zeros<'py>(
        py: Python<'py>,
        shape: &[isize],
        dtype: &DType,
        order: Order,
    ) -> PyResult<Arr<'py>> {
        PyArray::from_allocated(
            py,
            Allocated::zeros(shape, dtype.clone(), order).or_raise()?,
        )
    }
}

/// An object that a function of the engine converts to an array when it gets to
/// it.
#[derive(Clone, Copy)]
pub struct ObjectArg<'a, 'py>(pub &'a Obj<'py>);

/// What an [`ObjectArg`] was converted to.
pub struct ConvertedArg<'py> {
    raw: RawArray,
    _array: Arr<'py>,
}

impl std::borrow::Borrow<RawArray> for ConvertedArg<'_> {
    fn borrow(&self) -> &RawArray {
        &self.raw
    }
}

impl<'py> rustynumpy_core::index::Argument for ObjectArg<'_, 'py> {
    type Array = ConvertedArg<'py>;

    fn into_array(
        self,
        dtype: &DType,
        casting: Casting,
    ) -> rustynumpy_core::Result<ConvertedArg<'py>> {
        let array = match self.0.cast_exact::<PyArray>() {
            // The engine casts it.
            Ok(array) if requested_class(dtype).is_none() => array.clone(),
            // This includes subclasses, whose `__array_finalize__` is told about a cast.
            _ => {
                let flags = match casting {
                    Casting::Unsafe => ArrayFlags::FORCECAST,
                    _ => ArrayFlags::NONE,
                };
                let wanted = Requirements {
                    flags,
                    same_kind: casting == Casting::SameKind,
                };
                from_any(self.0, &Wanted::from(dtype), 0, 0, wanted)
                    .map_err(foreign)?
                    .0
            }
        };
        Ok(ConvertedArg {
            raw: array.raw().detached(),
            _array: array,
        })
    }
}
