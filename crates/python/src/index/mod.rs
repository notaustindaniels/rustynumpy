//! From Python index objects to indices of the core crate (`prepare_index` in
//! `_core/src/multiarray/mapping.c`), and the index functions of the module
//! (`item_selection.c`, `compiled_base.c`).

pub mod functions;

use std::borrow::Cow;

use pyo3::exceptions::{PyIndexError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyList, PySlice, PyString, PyTuple};
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::index::funcs::flatnonzero;
use rustynumpy_core::index::{Index, Indices, Slice};
use rustynumpy_core::warnings::Category;

use crate::runtime::args::int_from_index;
use crate::runtime::{Object, OrRaise, warnings};
use crate::{array, coerce};

/// What an index selects, which decides about the type of the result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// One element, given by an integer for each axis: a scalar.
    Element,
    /// `...` alone: a view of everything.
    Whole,
    /// A view.
    View,
    /// Like a view, but with arrays without dimensions in place of integers: a copy.
    ScalarArrays,
    /// Elements picked by arrays of integers or booleans: a copy.
    Fancy,
}

/// Read the object between the brackets of `array[index]` into the empty list `parts`, and say what
/// it amounts to (`prepare_index`). Whether integers are in bounds and arrays of integers fit
/// together is checked when the index is used.
pub fn parse(array: &NdArray, index: &Object<'_>, parts: &mut Indices) -> PyResult<Kind> {
    let mut own = Vec::new();
    let items = unpack(index, &mut own)?;
    let (mut integers, mut others, mut scalar_arrays) = (0, 0, false);
    // Axes that the index uses, axes of the result, and those of arrays among them.
    let (mut used, mut added, mut fancy, mut ellipsis) = (0, 0, None, false);
    let mut wrong_slice = None;
    for item in items {
        let part = part(array.ndim(), item, None)?;
        let part = match part {
            Part::WrongSlice(error) => {
                wrong_slice.get_or_insert((parts.len(), error));
                Part::Other(Index::Slice(Slice::default()))
            }
            part => part,
        };
        match part {
            Part::WrongSlice(_) => unreachable!("replaced above"),
            Part::Integer(i) => {
                integers += 1;
                used += 1;
                parts.push(Index::Int(i));
                continue;
            }
            Part::ScalarArray(i) => {
                scalar_arrays = true;
                used += 1;
                parts.push(Index::Int(i));
                continue;
            }
            Part::Other(part) => {
                match &part {
                    Index::Ellipsis if ellipsis => {
                        return Err(PyIndexError::new_err(
                            "an index can only have a single ellipsis ('...')",
                        ));
                    }
                    Index::Ellipsis => ellipsis = true,
                    Index::NewAxis => added += 1,
                    Index::Array(a) if a.dtype().num().is_bool() => {
                        used += a.ndim();
                        fancy = fancy.max(Some(1));
                    }
                    Index::Array(a) => {
                        used += 1;
                        fancy = fancy.max(Some(a.ndim()));
                    }
                    _ => {
                        used += 1;
                        added += 1;
                    }
                }
                parts.push(part);
            }
        }
        others += 1;
    }
    let ndim = array.ndim();
    if used > ndim {
        return Err(PyIndexError::new_err(format!(
            "too many indices for array: array is {ndim}-dimensional, but {used} were indexed"
        )));
    }
    let result = ndim - used + added + fancy.unwrap_or(0);
    if result > MAXDIMS {
        return Err(PyIndexError::new_err(format!(
            "number of dimensions must be within [0, {MAXDIMS}], indexing result would have \
             {result}"
        )));
    }
    if fancy.is_some() {
        check_masks(array.shape(), parts, ndim - used)?;
    }
    if let Some((at, error)) = wrong_slice {
        // Slices are read when the view is made: integers in front of them come first.
        let later = parts[at..].iter_mut().filter(|part| matches!(part, Index::Int(_)));
        later.for_each(|part| *part = Index::Slice(Slice::default()));
        check_integers(array, parts)?;
        return Err(error);
    }
    Ok(if fancy.is_some() {
        Kind::Fancy
    } else if others == 0 && parts.len() == array.ndim() {
        Kind::Element
    } else if parts.is_empty() {
        Kind::Whole
    } else if scalar_arrays {
        Kind::ScalarArrays
    } else if integers == 0 && matches!(parts[..], [Index::Ellipsis]) {
        Kind::Whole
    } else {
        Kind::View
    })
}

/// The items of an index: those of a tuple, or the object itself (`unpack_indices`). `own` keeps
/// items that nobody else does.
fn unpack<'a, 'py>(
    index: &'a Object<'py>,
    own: &'a mut Vec<Object<'py>>,
) -> PyResult<&'a [Object<'py>]> {
    let items: &[Object<'py>] = match index.cast::<PyTuple>() {
        Ok(tuple) if tuple.is_exact_instance_of::<PyTuple>() => tuple.as_slice(),
        Ok(_) => {
            // Subclasses may have another `__iter__`.
            // SAFETY: a valid object.
            let tuple = unsafe {
                Bound::from_owned_ptr_or_err(index.py(), ffi::PySequence_Tuple(index.as_ptr()))?
            };
            own.extend(tuple.cast::<PyTuple>()?.iter());
            own
        }
        Err(_) => std::slice::from_ref(index),
    };
    if items.len() > 2 * MAXDIMS {
        return Err(PyIndexError::new_err("too many indices for array"));
    }
    Ok(items)
}

/// Do the arrays of booleans have the lengths of the axes that they select from? `rest` axes belong
/// to `...`.
fn check_masks(shape: &[usize], parts: &[Index], rest: usize) -> PyResult<()> {
    let mut axis = 0;
    for part in parts {
        match part {
            Index::Ellipsis => axis += rest,
            Index::NewAxis => {}
            Index::Array(mask) if mask.dtype().num().is_bool() => {
                for &n in mask.shape() {
                    // NumPy cannot tell an axis of length zero from an array of integers.
                    if n != 0 && n != shape[axis] {
                        return Err(PyIndexError::new_err(format!(
                            "boolean index did not match indexed array along axis {axis}; size of \
                             axis is {} but size of corresponding boolean axis is {n}",
                            shape[axis]
                        )));
                    }
                    axis += 1;
                }
            }
            _ => axis += 1,
        }
    }
    Ok(())
}

/// Fail if one of the integers next to the arrays of a [`Kind::Fancy`] index is out of bounds.
pub fn check_integers(array: &NdArray, parts: &[Index]) -> PyResult<()> {
    let mut basic = Indices::new();
    for part in parts {
        match part {
            Index::Array(a) => {
                let axes = if a.dtype().num().is_bool() { a.ndim() } else { 1 };
                basic.extend((0..axes).map(|_| Index::from(..)));
            }
            part => basic.push(part.clone()),
        }
    }
    array.basic_view(&basic).or_raise().map(drop)
}

enum Part {
    Integer(isize),
    /// The value of an array without dimensions.
    ScalarArray(isize),
    Other(Index),
    /// The bounds of a slice are no integers. Other errors in the index come first.
    WrongSlice(PyErr),
}

/// One item of an index for something of `ndim` dimensions. `flat` is given for flat iterators: is
/// the whole index a Python `bool`?
fn part(ndim: usize, item: &Object<'_>, flat: Option<bool>) -> PyResult<Part> {
    let py = item.py();
    if ndim != 0
        && item.is_exact_instance_of::<pyo3::types::PyInt>()
        && let Ok(i) = int_from_index(item)
    {
        return Ok(Part::Integer(i));
    }
    if item.is(pyo3::types::PyEllipsis::get(py)) {
        return Ok(Part::Other(Index::Ellipsis));
    }
    if item.is_none() {
        return Ok(Part::Other(Index::NewAxis));
    }
    if let Ok(slice) = item.cast::<PySlice>() {
        return Ok(match bounds(slice) {
            Ok(slice) => Part::Other(Index::Slice(slice)),
            Err(error) => Part::WrongSlice(error),
        });
    }
    let given = array::extract(item);
    // Every integer is wrong for an array without dimensions, but a boolean is not.
    if ndim != 0
        && given.is_none()
        && let Ok(i) = int_from_index(item)
    {
        return Ok(Part::Integer(i));
    }

    let is_array = given.is_some();
    let array = match given {
        Some(array) => array,
        None => to_index_array(item, flat)?,
    };
    let num = array.dtype().num();
    if num.is_bool() {
        return Ok(Part::Other(Index::Array(array)));
    }
    if !num.is_integer() {
        return Err(match is_array {
            true => {
                PyIndexError::new_err("arrays used as indices must be of integer (or boolean) type")
            }
            false => invalid(flat.is_some()),
        });
    }
    if array.ndim() == 0 {
        // SAFETY: the only element.
        let value = unsafe { crate::runtime::objects::load(py, array.dtype(), array.data_ptr())? };
        return Ok(Part::ScalarArray(int_from_index(&value)?));
    }
    Ok(Part::Other(Index::Array(array)))
}

/// The array for an object that is none, for example a list.
fn to_index_array(item: &Object<'_>, flat: Option<bool>) -> PyResult<NdArray> {
    let found = coerce::to_array(item, None)?;
    let num = found.dtype().num();
    // These used to be handled as integers.
    if flat == Some(false) && num.is_bool() {
        return Err(PyIndexError::new_err(
            "boolean indices for iterators are not supported because of previous behavior that was \
             confusing (valid boolean indices are expected to work in the future)",
        ));
    }
    let odd = flat.is_some() && !num.is_integer() && !num.is_bool();
    // An empty list has no integers in it, but should be fine.
    if found.size() != 0 && !odd {
        return Ok(found);
    }
    let cast = found.astype(DType::I64).or_raise().map_err(|e| {
        if e.is_instance_of::<PyValueError>(item.py()) { invalid(flat.is_some()) } else { e }
    })?;
    if odd && found.size() != 0 {
        warnings::warn(
            item.py(),
            Category::Deprecation,
            "Invalid non-array indices for iterator objects are deprecated and will be removed in \
             a future version. (Deprecated NumPy 2.4)",
        )?;
    }
    Ok(cast)
}

fn invalid(flat: bool) -> PyErr {
    PyIndexError::new_err(match flat {
        true => {
            "only integers, slices (`:`), ellipsis (`...`) and integer or boolean arrays are valid \
             indices"
        }
        false => {
            "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or \
             boolean arrays are valid indices"
        }
    })
}

/// What an index selects from a flat iterator.
pub enum FlatIndex {
    /// Everything, also for the empty tuple.
    Whole,
    Element(isize),
    Slice(Slice),
    /// `True` or `False` alone.
    Flag(bool),
    /// An array of booleans with one for each element.
    Mask(NdArray),
    /// An array of integers.
    Fancy(NdArray),
    /// Not possible. An assignment converts the value before it says so.
    Wrong(PyErr),
}

/// Read the object between the brackets of `array.flat[index]` for `size` elements.
pub fn parse_flat(size: usize, index: &Object<'_>) -> PyResult<FlatIndex> {
    let mut own = Vec::new();
    let items = unpack(index, &mut own)?;
    let plain_bool = index.is_instance_of::<PyBool>();
    let (mut used, mut added, mut ellipsis, mut picked) = (0, 0, false, 0);
    let mut first = None;
    let (mut wrong_size, mut wrong_slice) = (None, None);
    let mut only_arrays = true;
    for item in items {
        let part = part(1, item, Some(plain_bool))?;
        only_arrays &= matches!(part, Part::Other(Index::Array(_)));
        let part = match part {
            Part::Integer(i) | Part::ScalarArray(i) => {
                used += 1;
                Some(FlatIndex::Element(i))
            }
            Part::Other(Index::Ellipsis) => {
                if ellipsis {
                    return Err(PyIndexError::new_err(
                        "an index can only have a single ellipsis ('...')",
                    ));
                }
                ellipsis = true;
                Some(FlatIndex::Whole)
            }
            Part::WrongSlice(error) => {
                (used, added) = (used + 1, added + 1);
                wrong_slice.get_or_insert(error);
                Some(FlatIndex::Slice(Slice::default()))
            }
            Part::Other(Index::Slice(slice)) => {
                (used, added) = (used + 1, added + 1);
                Some(FlatIndex::Slice(slice))
            }
            Part::Other(Index::Array(array)) if array.dtype().num().is_bool() => {
                picked = picked.max(1);
                if array.ndim() == 0 {
                    Some(FlatIndex::Flag(array.item::<bool>().or_raise()?))
                } else {
                    let length = array.shape()[0];
                    // Booleans for no elements at all always fit.
                    if used == 0 && length != size && length != 0 {
                        wrong_size = Some(length);
                    }
                    used += array.ndim();
                    Some(match length == size {
                        true => FlatIndex::Mask(array),
                        false => FlatIndex::Fancy(array.astype(DType::I64).or_raise()?),
                    })
                }
            }
            Part::Other(Index::Array(array)) => {
                used += 1;
                picked = picked.max(array.ndim());
                Some(FlatIndex::Fancy(array))
            }
            Part::Other(_) => {
                added += 1;
                None
            }
        };
        first.get_or_insert(part);
    }
    if used > 1 {
        return Err(PyIndexError::new_err(format!(
            "too many indices for flat iterator: flat iterator is 1-dimensional, but {used} were \
             indexed"
        )));
    }
    // What is not mentioned is there as a whole.
    let dimensions = added + 1 - used + picked;
    if dimensions > MAXDIMS {
        return Err(PyIndexError::new_err(format!(
            "number of dimensions must be within [0, {MAXDIMS}], indexing result would have \
             {dimensions}"
        )));
    }
    if let Some(length) = wrong_size {
        return Err(PyIndexError::new_err(format!(
            "boolean index did not match indexed flat iterator along axis 0; size of axis is \
             {size} but size of corresponding boolean axis is {length}"
        )));
    }
    if let (Some(error), 1) = (wrong_slice, items.len()) {
        return Ok(FlatIndex::Wrong(error));
    }
    Ok(match first {
        None => FlatIndex::Whole,
        // NumPy looks at nothing else than the first item here.
        Some(Some(FlatIndex::Flag(flag))) => FlatIndex::Flag(flag),
        Some(Some(part)) if items.len() == 1 => part,
        // The others can only be `True` and `False`, which change nothing.
        Some(Some(FlatIndex::Fancy(array))) if only_arrays => FlatIndex::Fancy(array),
        Some(Some(FlatIndex::Mask(mask))) if only_arrays => {
            FlatIndex::Fancy(flatnonzero(&mask).or_raise()?)
        }
        Some(None) => return Err(invalid(true)),
        _ => FlatIndex::Wrong(invalid(true)),
    })
}

/// The entry for a slice. Bounds that no length can reach are cut off.
pub fn bounds(slice: &Bound<'_, PySlice>) -> PyResult<Slice> {
    let (mut start, mut stop, mut step) = (0, 0, 0);
    // SAFETY: a slice, and variables to write to.
    let failed =
        unsafe { ffi::PySlice_Unpack(slice.as_ptr(), &mut start, &mut stop, &mut step) < 0 };
    if failed {
        return Err(PyErr::fetch(slice.py()));
    }
    Ok(Slice { start: Some(start), stop: Some(stop), step: Some(step) })
}

/// The view for `array[name]` and `array[[name, ...]]` if the index looks like that
/// (`_get_field_view`). The array must have fields.
pub fn field_view(array: &NdArray, index: &Object<'_>) -> PyResult<Option<NdArray>> {
    fn name<'a>(text: &'a Bound<'_, PyString>) -> PyResult<Cow<'a, str>> {
        // Names with surrogates are never those of a field.
        Ok(text.to_str().map_or_else(|_| crate::runtime::text::lossy(text).into(), Cow::Borrowed))
    }
    if let Ok(text) = index.cast::<PyString>() {
        return array.field_view(&name(text)?).or_raise().map(Some);
    }
    // SAFETY: a valid object.
    let is_sequence = unsafe { ffi::PySequence_Check(index.as_ptr()) } != 0;
    if !is_sequence || index.is_instance_of::<PyTuple>() || array::is_array(index) {
        return Ok(None);
    }
    // Things that are no sequences of names after all are left to the other rules.
    let names = |object: &Object<'_>| -> PyResult<Option<Vec<String>>> {
        let length = object.len()?;
        let mut names = Vec::with_capacity(length);
        for i in 0..length {
            let item = object.get_item(i)?;
            let Ok(text) = item.cast::<PyString>() else { return Ok(None) };
            names.push(name(text)?.into_owned());
        }
        Ok((length > 0).then_some(names))
    };
    if let Ok(list) = index.cast::<PyList>()
        && !list.get_item(0).is_ok_and(|first| first.is_instance_of::<PyString>())
    {
        return Ok(None);
    }
    match names(index) {
        Ok(Some(names)) => array.i(Index::Fields(names)).or_raise().map(Some),
        _ => Ok(None),
    }
}
