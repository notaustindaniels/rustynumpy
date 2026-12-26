//! `numpy.flatiter` (the first part of `_core/src/multiarray/iterators.c`).

use std::mem::offset_of;

use pyo3::exceptions::{PyIndexError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyTuple;
use rustynumpy_core::args::{Dims, Strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::TypeNum;
use rustynumpy_core::index::{Index, Slice};
use rustynumpy_core::iter::FlatIter;
use rustynumpy_core::warnings::Category;

use crate::array::{self, NDARRAY, compare, create, this};
use crate::index::{FlatIndex, parse_flat};
use crate::runtime::types::Instance;
use crate::runtime::{
    Member, Method, Object, OrRaise, Payload, Property, Slot, StaticType, TypeBuilder, slot, types,
    warnings,
};
use crate::{coerce, parse_tuple, scalars};

/// The elements of an array one after the other.
pub struct Flat {
    /// The array itself, also for iterators that belong to a `broadcast`.
    array: Py<PyAny>,
    iter: FlatIter,
}

// SAFETY: the type is made with `instances_of`.
unsafe impl Payload for Flat {
    type Head = ffi::PyObject;
    const CLASS: &'static StaticType = &FLATITER;
}

/// `numpy.flatiter`
pub static FLATITER: StaticType = StaticType::new(|py| {
    TypeBuilder::new(c"numpy.flatiter")
        .instances_of::<Flat>()
        .not_instantiable()
        .slots(SLOTS)
        .methods(METHODS)
        .members(MEMBERS)
        .properties(PROPERTIES)
        .build(py)
});

static SLOTS: &[Slot] = &[
    slot::tp_iter_self(),
    slot::tp_iternext(next),
    slot::mp_length(|slf| Ok(iter(slf).len() as isize)),
    slot::mp_subscript(subscript),
    slot::mp_ass_subscript(assign),
    slot::tp_richcompare(|slf, other, op| compare::rich_compare(&to_array(slf)?, other, op)),
];

static METHODS: &[Method] = &[
    // The arguments are ignored.
    Method::varargs_keywords(c"__array__", |slf, _, _| to_array(slf)),
    Method::varargs(c"copy", |slf, args| {
        parse_tuple!(args, c"",);
        create(
            slf.py(),
            &array_of(slf).get_type(),
            iter(slf).copy().or_raise()?,
            Some(array_of(slf)),
            None,
        )
    }),
];

static MEMBERS: &[Member] = &[
    // SAFETY: `Py` is a pointer.
    unsafe {
        let offset = Instance::<Flat>::DATA + offset_of!(Flat, array);
        Member::read_only(c"base", ffi::Py_T_OBJECT_EX, offset)
    },
];

static PROPERTIES: &[Property] = &[
    Property::read_only(c"index", |slf| Ok(iter(slf).index().into_pyobject(slf.py())?.into_any())),
    Property::read_only(c"coords", |slf| {
        Ok(PyTuple::new(slf.py(), iter(slf).coords().to_vec())?.into_any())
    }),
];

/// `array.flat` (`PyArray_IterNew`)
pub fn flatiter<'py>(array: &Object<'py>) -> PyResult<Object<'py>> {
    let iter = FlatIter::new(&this(array).borrow()).or_raise()?;
    flatiter_with(array, iter)
}

/// The object for an iterator over `array` that exists already.
pub fn flatiter_with<'py>(array: &Object<'py>, iter: FlatIter) -> PyResult<Object<'py>> {
    types::new_instance(array.py(), None, Flat { array: array.clone().unbind(), iter })
}

fn get<'a>(slf: &'a Object<'_>) -> &'a Flat {
    // SAFETY: the slots and methods are only called for instances.
    unsafe { types::data_unchecked(slf) }
}

fn iter<'a>(slf: &'a Object<'_>) -> &'a FlatIter {
    &get(slf).iter
}

/// The array of an iterator.
pub fn array_of<'a, 'py>(slf: &'a Object<'py>) -> &'a Object<'py> {
    get(slf).array.bind(slf.py())
}

/// The scalar for an element of the array that `iter` walks through. `array` is that array for Python.
/// It can have got other memory or another dtype since the iterator was made, which goes on with what
/// there was.
///
/// # Safety
/// `at` must be the address of an element of `iter`.
pub unsafe fn scalar<'py>(
    iter: &FlatIter,
    array: &Object<'py>,
    at: *mut u8,
) -> PyResult<Object<'py>> {
    let own = iter.base();
    let dtype = own.dtype();
    if dtype.num() == TypeNum::Void {
        // SAFETY: a single element.
        let element = unsafe { own.view_raw(at, dtype.clone(), Dims::new(), Strides::new()) };
        return scalars::from_element(element, array);
    }
    // SAFETY: `iter` keeps its elements. For these types `array` is not used.
    unsafe { scalars::from_ptr(dtype, at, array) }
}

fn next<'py>(slf: &Object<'py>) -> PyResult<Option<Object<'py>>> {
    let iter = iter(slf);
    // SAFETY: the address comes from the iterator.
    iter.next_ptr().map(|at| unsafe { scalar(iter, array_of(slf), at) }).transpose()
}

/// The array in one dimension: a view if it is contiguous, else a copy that cannot be changed
/// (`iter_array`).
fn to_array<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let array = array_of(slf);
    let elements = iter(slf).to_array().or_raise()?;
    let is_view = elements.data_ptr() == this(array).borrow().data_ptr();
    let base = is_view.then(|| array.clone());
    create(slf.py(), &NDARRAY.get(slf.py())?, elements, Some(array), base)
}

fn warn_flag(slf: &Object<'_>) -> PyResult<()> {
    warnings::warn(
        slf.py(),
        Category::Deprecation,
        "Indexing flat iterators with a 0-dimensional boolean index is deprecated and may be \
         removed in a future version. (Deprecated NumPy 2.4)",
    )
}

/// What selects several elements, for the core crate.
fn several(index: FlatIndex) -> PyResult<Index> {
    Ok(match index {
        FlatIndex::Slice(slice) => Index::Slice(slice),
        FlatIndex::Mask(mask) if mask.ndim() != 1 => {
            return Err(PyValueError::new_err("boolean index array should have 1 dimension"));
        }
        FlatIndex::Mask(array) | FlatIndex::Fancy(array) => Index::Array(array),
        FlatIndex::Whole => Index::Slice(Slice::default()),
        FlatIndex::Element(i) => Index::Int(i),
        FlatIndex::Wrong(error) => return Err(error),
        FlatIndex::Flag(_) => unreachable!("has been handled"),
    })
}

/// `flat[index]` (`iter_subscript`)
fn subscript<'py>(slf: &Object<'py>, key: &Object<'py>) -> PyResult<Object<'py>> {
    let (iter, array) = (iter(slf), array_of(slf));
    let items = match parse_flat(iter.len(), key)? {
        FlatIndex::Flag(flag) => {
            warn_flag(slf)?;
            if flag {
                // Wherever the iterator is.
                let at = iter.element_ptr(iter.index()).or_raise()?;
                // SAFETY: the address of an element.
                return unsafe { scalar(iter, array, at) };
            }
            NdArray::zeros(0, iter.base().dtype().clone()).or_raise()?
        }
        FlatIndex::Element(i) => {
            iter.reset();
            let at = iter.element_ptr(i).or_raise()?;
            // SAFETY: the address of an element.
            return unsafe { scalar(iter, array, at) };
        }
        index => {
            // Also an index that is not possible moves the iterator back to the start.
            iter.reset();
            iter.get(several(index)?).or_raise()?
        }
    };
    create(slf.py(), &array.get_type(), items, Some(array), None)
}

/// `flat[index] = value` and `del flat[index]` (`iter_ass_subscript`)
fn assign<'py>(slf: &Object<'py>, key: &Object<'py>, value: Option<&Object<'py>>) -> PyResult<()> {
    let Some(value) = value else {
        return Err(PyTypeError::new_err("Cannot delete iterator elements"));
    };
    let (iter, array) = (iter(slf), array_of(slf));
    array::require_writeable(array, "underlying array")?;
    let own = iter.base();
    let store = |at: *mut u8| {
        // SAFETY: an element of the iterator, which keeps it.
        unsafe { coerce::store(value, own, at) }
    };
    let index = match parse_flat(iter.len(), key)? {
        FlatIndex::Whole if key.is_instance_of::<PyTuple>() => {
            return Err(PyIndexError::new_err(
                "Assigning to a flat iterator with a 0-D index is not supported",
            ));
        }
        FlatIndex::Flag(flag) => {
            warn_flag(slf)?;
            return match flag {
                true => store(iter.element_ptr(iter.index()).or_raise()?),
                false => Ok(()),
            };
        }
        FlatIndex::Element(i) => {
            iter.reset();
            let at = iter.element_ptr(i).or_raise()?;
            return store(at)
                .map_err(|_| PyValueError::new_err("Error setting single item of array."));
        }
        index => index,
    };
    iter.reset();
    let values = coerce::to_array(value, Some(own.dtype()))?;
    if values.size() == 0 {
        return Ok(());
    }
    iter.set(several(index)?, values).or_raise()
}
