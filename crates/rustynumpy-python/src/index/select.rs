//! Selecting, sorting and accumulating (`item_selection.c`, `calculation.c`).

use super::mapping;
use crate::array::assign;
use crate::array::coercion::dtype_after;
use crate::array::convert::cast_to;
use crate::array::creation::is_fortran;
use crate::array::ctors::*;
use crate::array::number::{Op, ufunc_of};
use crate::array::object::writing_to;
use crate::array::shape::{raveled, transposed};
use crate::casting::{invalid_cast_error, op_type, update_operand_for_scalar, weak_class};
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::scalar;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::*;
use crate::support::detach_unless;
use crate::ufunc::lookup;
use pyo3::basic::CompareOp;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::PyFloat;
use rustynumpy_core::conditional;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::dtype::{can_cast_pyscalar, result_type};
use rustynumpy_core::flags::{ClipMode, SearchSide, SortFlags};
use rustynumpy_core::index::{self, Argument};
use rustynumpy_core::select;
use std::borrow::Borrow;

/// The array and axis that a function works on; `None` stands for the elements in
/// C order (`PyArray_CheckAxis`).
pub(crate) fn along_axis<'py>(
    array: &Arr<'py>,
    axis: Option<isize>,
) -> PyResult<(Arr<'py>, usize)> {
    let nd = array.ndim();
    if axis.is_some() && nd != 0 {
        return Ok((array.clone(), normalize_axis(axis.unwrap_or(0), nd)?));
    }
    let flat = if nd == 1 {
        array.clone()
    } else {
        raveled(array, Order::C)?
    };
    // Raveled matrices have two dimensions.
    let last = flat.ndim() as isize - 1;
    let axis = normalize_axis(axis.unwrap_or(last), flat.ndim())?;
    Ok((flat, axis))
}

/// The same with a copy of the array if its memory does not have these flags. The engine does
/// not need that, but instances of subclasses notice it.
fn with_plain_memory<'py>(
    (array, axis): (Arr<'py>, usize),
    flags: ArrayFlags,
) -> PyResult<(Arr<'py>, usize)> {
    if array.is_base_class() {
        return Ok((array, axis));
    }
    let array = check_from_any(&array, &Wanted::ANYTHING, 0, MAXDIMS, flags.into())?;
    Ok((array, axis))
}

/// A result of the engine as an array of the same class as `like`.
pub fn like<'py>(like: &Arr<'py>, result: Allocated) -> PyResult<Arr<'py>> {
    if like.is_base_class() {
        return PyArray::from_allocated(like.py(), result);
    }
    PyArray::from_allocated_as(
        like.py(),
        result,
        Some(&like.get_type()),
        Some(like.as_any()),
    )
}

/// What a function with an `out` argument returns.
fn finish<'py>(
    array: &Arr<'py>,
    result: Option<Allocated>,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let unwrap = result.is_some();
    let array = finish_array(array, result, out)?;
    if unwrap {
        unwrap_0d(array)
    } else {
        Ok(array.into_any())
    }
}

// C entry points such as PyArray_TakeFrom return the array before the
// Python method can unbox it. A scalar loses object dtype and byte order.
fn finish_array<'py>(
    array: &Arr<'py>,
    result: Option<Allocated>,
    out: Option<&Arr<'py>>,
) -> PyResult<Arr<'py>> {
    match (result, out) {
        (Some(result), _) => like(array, result),
        (None, Some(out)) => Ok(out.clone()),
        (None, None) => unreachable!("a new array unless there is `out`"),
    }
}

/// Converts an argument up front, so that the rest can do without the interpreter.
fn convert<'py>(obj: &Obj<'py>, dtype: &DType, casting: Casting) -> PyResult<ConvertedArg<'py>> {
    ObjectArg(obj).into_array(dtype, casting).or_raise()
}

fn none(py: Python<'_>) -> Obj<'_> {
    py.None().into_bound(py)
}

/// The array that NumPy looks for extremes in: its last axis is the one that counts, and has all
/// elements next to each other. The engine does not need that, but instances of subclasses
/// notice it.
fn with_axis_last<'py>(array: &Arr<'py>, axis: usize) -> PyResult<Arr<'py>> {
    let last = array.ndim() - 1;
    let array = if axis == last {
        array.clone()
    } else {
        let others = (0..=last).filter(|&i| i != axis);
        let axes: Dims = others.chain([axis]).map(|i| i as isize).collect();
        transposed(array, Some(&axes))?
    };
    let native = array.dtype().to_native();
    let flags = ArrayFlags::DEFAULT.into();
    Ok(from_any(&array, &Wanted::from(&native), 0, 0, flags)?.0)
}

fn arg_extreme<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>, max: bool) -> PyResult<Obj<'py>> {
    let name = if max { "argmax" } else { "argmin" };
    let [axis, out, keepdims] = args.parse(name, ["|axis", "|out", "$keepdims"])?;
    let (axis, out, keepdims) = (axis_arg(axis)?, out_arg(out)?, bool_arg(keepdims, false)?);
    let (mut array, mut index, mut template) = (slf.clone(), axis, slf.clone());
    if !slf.is_base_class() {
        let (flat, position) = along_axis(slf, axis)?;
        template = with_axis_last(&flat, position)?;
        // Raveled matrices have two dimensions, but `keepdims` counts on the original shape.
        if !keepdims || axis.is_some() && slf.ndim() > 0 {
            (array, index) = (flat, Some(position as isize));
        }
    }
    let (raw, raw_out) = (array.raw(), out.map(|out| out.raw()));
    let needs_api =
        raw.dtype.needs_api() || raw_out.as_deref().is_some_and(|out| out.dtype.needs_api());
    let find = if max { select::argmax } else { select::argmin };
    let result = writing_to(out.as_slice(), || {
        // SAFETY: the arrays are valid.
        detach_unless(slf.py(), needs_api, raw.size(), || unsafe {
            find(&raw, index, raw_out.as_deref(), keepdims)
        })
    });
    finish(&template, result.or_raise()?, out)
}

pub fn argmax<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    arg_extreme(slf, args, true)
}

pub fn argmin<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    arg_extreme(slf, args, false)
}

/// The `order` argument of sorting functions: the names of all fields, in the order in which they
/// are to be compared.
struct FieldOrder(Option<Vec<String>>);

impl FieldOrder {
    /// Can run Python code, which may change the array.
    fn new<'py>(array: &Arr<'py>, order: Option<&Obj<'py>>) -> PyResult<FieldOrder> {
        let Some(order) = order.filter(|order| !order.is_none()) else {
            return Ok(FieldOrder(None));
        };
        if array.dtype().any_fields().is_none() {
            return Err(PyValueError::new_err(
                "Cannot specify order when the array has no fields.",
            ));
        }
        let names = imported!(array.py(), "._core._internal", "_newnames")?
            .call1((array.descr(), order))?;
        Ok(FieldOrder(Some(names.extract()?)))
    }

    /// The array with its fields in this order.
    fn apply<'a>(&self, array: &'a Arr<'_>) -> PyResult<Raw<'a>> {
        let mut raw = array.raw();
        // Other types than `void` are not compared by their fields.
        if let Some(names) = &self.0
            && raw.dtype.has_fields()
        {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            raw.dtype = select::with_field_order(&raw.dtype, &names).or_raise()?;
        }
        Ok(raw)
    }
}

fn sort_flags(
    kind: Option<&Obj<'_>>,
    stable: Option<&Obj<'_>>,
    descending: Option<&Obj<'_>>,
) -> PyResult<impl FnOnce() -> PyResult<SortFlags>> {
    let kind = sortkind_arg(kind)?;
    let given = |obj: Option<&Obj<'_>>| obj.is_some_and(|obj| !obj.is_none());
    let any = given(stable) || given(descending);
    let (stable, descending) = (
        optional_bool_arg(stable, false)?,
        optional_bool_arg(descending, false)?,
    );
    Ok(move || match kind {
        Some(_) if any => Err(PyValueError::new_err(
            "`kind` and keyword parameters can't be provided at the same time. Use only one of them.",
        )),
        Some(kind) => Ok(kind),
        None => {
            let mut flags = SortFlags::NONE;
            flags.set(SortFlags::STABLE, stable);
            flags.set(SortFlags::DESCENDING, descending);
            Ok(flags)
        }
    })
}

pub fn sort<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis, kind, order, stable, descending] = args.parse(
        "sort",
        ["|axis", "|kind", "|order", "$stable", "$descending"],
    )?;
    let axis = axis.map_or(Ok(-1), python_int_arg)? as isize;
    let flags = sort_flags(kind, stable, descending)?()?;
    let raw = FieldOrder::new(slf, order)?.apply(slf)?;
    let axis = normalize_axis(axis, raw.ndim())? as isize;
    slf.require_writeable("sort array")?;
    // SAFETY: the array is valid.
    detach_unless(slf.py(), raw.dtype.needs_api(), raw.size(), || unsafe {
        select::sort(&raw, axis, flags)
    })
    .or_raise()?;
    Ok(none(slf.py()))
}

pub fn argsort<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [axis, kind, order, stable, descending] = args.parse(
        "argsort",
        ["|axis", "|kind", "|order", "$stable", "$descending"],
    )?;
    let axis = axis.map_or(Ok(Some(-1)), |axis| axis_arg(Some(axis)))?;
    let flags = sort_flags(kind, stable, descending)?()?;
    let order = FieldOrder::new(slf, order)?;
    select::check_argsort(&order.apply(slf)?.dtype, flags).or_raise()?;
    let (array, axis) = along_axis(slf, axis)?;
    let raw = order.apply(&array)?;
    let result = detach_unless(slf.py(), raw.dtype.needs_api(), raw.size(), || {
        // SAFETY: the array is valid.
        unsafe { select::argsort(&raw, Some(axis as isize), flags) }
    });
    finish(&array, Some(result.or_raise()?), None)
}

pub fn partition<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (kth, axis, order) = args.parse_with(
        "partition",
        ["kth", "|axis", "|kind", "|order"],
        |[kth, axis, kind, order]| {
            let axis = axis.map_or(Ok(-1), python_int_arg)? as isize;
            check_selectkind(kind)?;
            Ok((kth, axis, order))
        },
    )?;
    let kth = kth.expect("a required argument");
    let order = FieldOrder::new(slf, order)?;
    order.apply(slf)?;
    let (kth, _) = from_any(kth, &Wanted::ANYTHING, 0, 1, ArrayFlags::DEFAULT.into())?;
    let kth = kth.raw();
    // The conversion may have changed the array.
    let raw = order.apply(slf)?;
    let axis = normalize_axis(axis, raw.ndim())? as isize;
    slf.require_writeable("partition array")?;
    // SAFETY: the arrays are valid.
    detach_unless(slf.py(), raw.dtype.needs_api(), raw.size(), || unsafe {
        select::partition(&raw, &kth, axis)
    })
    .or_raise()?;
    Ok(none(slf.py()))
}

pub fn argpartition<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (kth, axis, order) = args.parse_with(
        "argpartition",
        ["kth", "|axis", "|kind", "|order"],
        |[kth, axis, kind, order]| {
            let axis = axis.map_or(Ok(Some(-1)), |axis| axis_arg(Some(axis)))?;
            check_selectkind(kind)?;
            Ok((kth, axis, order))
        },
    )?;
    let kth = kth.expect("a required argument");
    let order = FieldOrder::new(slf, order)?;
    order.apply(slf)?;
    let (kth, _) = from_any(kth, &Wanted::ANYTHING, 0, 1, ArrayFlags::DEFAULT.into())?;
    let kth = kth.raw();
    let (array, axis) = along_axis(slf, axis)?;
    let raw = order.apply(&array)?;
    let result = detach_unless(slf.py(), raw.dtype.needs_api(), raw.size(), || {
        // SAFETY: the arrays are valid.
        unsafe { select::argpartition(&raw, &kth, Some(axis as isize)) }
    });
    finish(&array, Some(result.or_raise()?), None)
}

pub fn searchsorted<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (keys, side, sorter) = args.parse_with(
        "searchsorted",
        ["v", "|side", "|sorter"],
        |[keys, side, sorter]| Ok((keys, searchside_arg(side, SearchSide::Left)?, sorter)),
    )?;
    let keys = keys.expect("a required argument");
    let sorter = sorter.filter(|sorter| !sorter.is_none());
    let dtype = dtype_after(slf.dtype(), keys)?;
    let flags = ArrayFlags::CARRAY_RO | ArrayFlags::NOTSWAPPED;
    let keys = check_from_any(keys, &Wanted::from(&dtype), 0, MAXDIMS, flags.into())?;
    // Keys in an array have kept their dtype if the common one is a time without a unit.
    let flags = ArrayFlags::ALIGNED | ArrayFlags::NOTSWAPPED;
    let haystack = check_from_any(slf, &Wanted::from(keys.dtype()), 1, 1, flags.into())?;
    let sorter = match sorter {
        None => None,
        Some(sorter) => {
            match check_from_any(sorter, &Wanted::ANYTHING, 1, 1, ArrayFlags::ALIGNED.into()) {
                Ok(sorter) => Some(sorter),
                Err(_) => return Err(PyTypeError::new_err("could not parse sorter argument")),
            }
        }
    };
    let (haystack, keys) = (haystack.raw(), keys.raw());
    let sorter = sorter.as_ref().map(|sorter| sorter.raw());
    let needs_api = keys.dtype.needs_api();
    let result = detach_unless(slf.py(), needs_api, keys.size() + haystack.size(), || {
        // SAFETY: the arrays are valid.
        unsafe { select::searchsorted(&haystack, &keys, side, sorter.as_deref()) }
    });
    unwrap_0d(PyArray::from_allocated(slf.py(), result.or_raise()?)?)
}

pub fn lexsort<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([keys], [axis]) = args.parse_required("lexsort", ["keys"], ["|axis"])?;
    let axis = axis.map_or(Ok(-1), python_int_arg)? as isize;
    unwrap_0d(lexsort_array(py, keys, axis)?)
}

pub(crate) fn lexsort_array<'py>(
    py: Python<'py>,
    keys: &Obj<'py>,
    axis: isize,
) -> PyResult<Arr<'py>> {
    // Without any keys, the calculation reports the mistake.
    let count = if is_sequence(keys) {
        sequence_len(keys).unwrap_or(0)
    } else {
        0
    };
    let mut arrays: Vec<Arr<'py>> = vec_for(count)?;
    for i in 0..count {
        let array = as_any_array(&sequence_item(keys, i as isize)?)?;
        if arrays
            .first()
            .is_some_and(|first| first.dims() != array.dims())
        {
            return Err(PyValueError::new_err("all keys need to be the same shape"));
        }
        arrays.push(array);
    }
    let raws: Vec<RawArray> = arrays.iter().map(|array| array.raw().detached()).collect();
    let keys: Vec<&RawArray> = raws.iter().collect();
    let needs_api = raws.iter().any(|raw| raw.dtype.needs_api());
    let size = raws.first().map_or(0, RawArray::size);
    // SAFETY: the arrays are valid.
    let result = detach_unless(py, needs_api, size, || unsafe {
        select::lexsort(&keys, axis)
    })
    .or_raise()?;
    PyArray::from_allocated(py, result)
}

pub fn take<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (indices, axis, out, mode) = args.parse_with(
        "take",
        ["indices", "|axis", "|out", "|mode"],
        |[indices, axis, out, mode]| {
            Ok((indices, axis_arg(axis)?, out_arg(out)?, clipmode_arg(mode)?))
        },
    )?;
    let indices = indices.expect("a required argument");
    unwrap_result(take_from(slf, indices, axis, out, mode)?.into_any(), out)
}

pub(crate) fn take_from<'py>(
    slf: &Arr<'py>,
    indices: &Obj<'py>,
    axis: Option<isize>,
    out: Option<&Arr<'py>>,
    mode: ClipMode,
) -> PyResult<Arr<'py>> {
    let (array, axis) = with_plain_memory(along_axis(slf, axis)?, ArrayFlags::CARRAY_RO)?;
    let indices = convert(indices, &DType::intp(), Casting::SameKind)?;
    let indices: &RawArray = indices.borrow();
    let (raw, raw_out) = (array.raw(), out.map(|out| out.raw()));
    let needs_api = [Some(&*raw), Some(indices), raw_out.as_deref()]
        .iter()
        .flatten()
        .any(|a| a.dtype.needs_api());
    let result = writing_to(out.as_slice(), || {
        detach_unless(slf.py(), needs_api, indices.size(), || {
            // SAFETY: the arrays are valid.
            unsafe { index::take(&raw, indices, Some(axis as isize), raw_out.as_deref(), mode) }
        })
    });
    finish_array(&array, result.or_raise()?, out)
}

pub fn compress<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (condition, axis, out) = args.parse_c_with(
        "compress",
        ["condition"],
        ["axis", "out"],
        |[condition], [axis, out]| Ok((condition?, axis_arg(axis)?, out_arg(out)?)),
    )?;
    let boolean = Wanted::from(&DType::boolean());
    let condition = match condition.cast::<PyArray>() {
        // Of any dtype.
        Ok(array) => array.clone(),
        Err(_) => from_any(condition, &boolean, 0, 0, Requirements::NONE)?.0,
    };
    let condition: &RawArray = &condition.raw();
    if condition.ndim() != 1 {
        return Err(PyValueError::new_err("condition must be a 1-d array"));
    }
    let (array, axis) = with_plain_memory(along_axis(slf, axis)?, ArrayFlags::CARRAY_RO)?;
    let (raw, raw_out) = (array.raw(), out.map(|out| out.raw()));
    let needs_api = [Some(&*raw), Some(condition), raw_out.as_deref()]
        .iter()
        .flatten()
        .any(|a| a.dtype.needs_api());
    let result = writing_to(out.as_slice(), || {
        detach_unless(slf.py(), needs_api, condition.size(), || {
            // SAFETY: the arrays are valid.
            unsafe { index::compress(&raw, condition, Some(axis as isize), raw_out.as_deref()) }
        })
    });
    finish(&array, result.or_raise()?, out)
}

pub fn repeat<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (repeats, axis) =
        args.parse_c_with("repeat", ["repeats"], ["axis"], |[repeats], [axis]| {
            Ok((repeats?, axis_arg(axis)?))
        })?;
    // Errors in the counts come before those in the axis.
    let wanted = Wanted::from(&DType::intp());
    let (repeats, _) = from_any(repeats, &wanted, 0, 1, Requirements::NONE)?;
    let (array, axis) = with_plain_memory(along_axis(slf, axis)?, ArrayFlags::CARRAY)?;
    let (raw, repeats) = (array.raw(), repeats.raw());
    let result = detach_unless(slf.py(), raw.dtype.needs_api(), raw.size(), || {
        // SAFETY: the arrays are valid.
        unsafe { index::repeat(&raw, &*repeats, Some(axis as isize)) }
    });
    finish(&array, Some(result.or_raise()?), None)
}

pub fn put<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (indices, values, mode) = args.parse_c_with(
        "put",
        ["indices", "values"],
        ["mode"],
        |[indices, values], [mode]| Ok((indices?, values?, clipmode_arg(mode)?)),
    )?;
    slf.require_writeable("put: output array")?;
    // This may change the array.
    let indices = convert(indices, &DType::intp(), Casting::Safe)?;
    let indices: &RawArray = indices.borrow();
    // SAFETY: the array is valid.
    unsafe { index::put(&slf.raw(), indices, ObjectArg(values), mode) }.or_raise()?;
    Ok(none(slf.py()))
}

pub fn putmask<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [array, mask, values] = args.parse("putmask", ["", "mask", "values"])?;
    let [array, mask, values] = [array, mask, values].map(|arg| arg.expect("required arguments"));
    let Ok(array) = array.cast::<PyArray>() else {
        return Err(PyTypeError::new_err(
            "putmask: first argument must be an array",
        ));
    };
    array.require_writeable("putmask: output array")?;
    // This may change the array.
    let mask = convert(mask, &DType::boolean(), Casting::Unsafe)?;
    let mask: &RawArray = mask.borrow();
    // SAFETY: the array is valid.
    unsafe { index::putmask(&array.raw(), mask, ObjectArg(values)) }.or_raise()?;
    Ok(none(py))
}

/// The choices with a common dtype, that dtype, and the arrays that own the memory of the choices
/// (`PyArray_ConvertToCommonType`).
pub(crate) fn choices_of<'py>(
    choices: &Obj<'py>,
) -> PyResult<(Vec<RawArray>, DType, Vec<Arr<'py>>)> {
    let count = sequence_len(choices)?;
    if count == 0 {
        return Err(PyValueError::new_err("0-length sequence."));
    }
    if count > i32::MAX as usize {
        return Err(PyValueError::new_err(
            "sequence too large to convert in common type.",
        ));
    }
    let raws = |arrays: &[Arr<'py>]| arrays.iter().map(|array| array.raw().detached()).collect();
    if let Ok(array) = choices.cast::<PyArray>() {
        // Instances of subclasses may choose the shape of their rows, like those of `np.matrix`.
        let mut rows = vec_for(count)?;
        for i in 0..count {
            rows.push(mapping::row(array, i as isize)?);
        }
        if !array.is_base_class() && !array.flags().contains(ArrayFlags::CARRAY) {
            // Only they notice that these are copies.
            for row in &mut rows {
                *row = new_copy(row, Order::C)?;
            }
        }
        return Ok((raws(&rows), array.dtype().clone(), rows));
    }
    let mut arrays = vec_for(count)?;
    let mut types = vec_for(count)?;
    for i in 0..count {
        let choice = sequence_item(choices, i as isize)?;
        let array = as_any_array(&choice)?;
        types.push(op_type(&choice, &array));
        arrays.push(array);
    }
    // Nothing is promoted for a single choice, so that a Python number has the dtype of an
    // array of it, which may be `uint64` or `object`.
    let dtype = match &arrays[..] {
        [only] => only.dtype().to_native(),
        _ => result_type(&types).or_raise()?,
    };
    for (array, from) in arrays.iter_mut().zip(&types) {
        // Dates and times have a common dtype, too.
        if !can_cast_pyscalar(from, &dtype, Casting::Safe) {
            let is_scalar = array.ndim() == 0;
            return Err(invalid_cast_error(
                array.dtype(),
                &dtype,
                Casting::Safe,
                is_scalar,
            ));
        }
        // The engine does not need them to be contiguous, but instances of subclasses notice it.
        let flags = match array.is_base_class() {
            true => ArrayFlags::FORCECAST,
            false => ArrayFlags::CARRAY | ArrayFlags::FORCECAST,
        };
        *array = from_array(array, Some(&dtype), flags.into())?;
    }
    // This can be another one than above, as arrays are not converted to an equivalent dtype.
    let dtype = arrays[0].dtype().clone();
    Ok((raws(&arrays), dtype, arrays))
}

pub fn choose<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let spread;
    let choices = match args.positional {
        [] => {
            return Err(PyTypeError::new_err(
                "choose() takes exactly 1 argument (0 given)",
            ));
        }
        [choices] => choices,
        _ => {
            spread = args.positional_tuple()?.into_any();
            &spread
        }
    };
    let (out, mode) = args.parse_keywords(["out", "mode"], |[out, mode]| {
        Ok((out_arg(out)?, clipmode_arg(mode)?))
    })?;
    unwrap_result(choose_from(slf, choices, out, mode)?.into_any(), out)
}

pub(crate) fn choose_from<'py>(
    slf: &Arr<'py>,
    choices: &Obj<'py>,
    out: Option<&Arr<'py>>,
    mode: ClipMode,
) -> PyResult<Arr<'py>> {
    let (raws, dtype, _owners) = choices_of(choices)?;
    let array = as_intp(slf)?;
    let (raw, raw_out) = (array.raw(), out.map(|out| out.raw()));
    let arrays = raws.iter().chain([&*raw]).chain(raw_out.as_deref());
    let needs_api = dtype.needs_api() || arrays.into_iter().any(|a| a.dtype.needs_api());
    let result = writing_to(out.as_slice(), || {
        detach_unless(slf.py(), needs_api, raw.size(), || {
            // SAFETY: the arrays are valid.
            unsafe { index::choose(&raw, &raws, &dtype, raw_out.as_deref(), mode) }
        })
    });
    finish_array(&array, result.or_raise()?, out)
}

/// `np.asanyarray(array, np.intp)`, without casts that are not safe.
fn as_intp<'py>(array: &Arr<'py>) -> PyResult<Arr<'py>> {
    let wanted = Wanted::from(&DType::intp());
    Ok(from_any(array, &wanted, 0, MAXDIMS, Requirements::NONE)?.0)
}

/// `PyArray_Diagonal`
fn diagonal_of<'py>(slf: &Arr<'py>, offset: i32, axis1: i32, axis2: i32) -> PyResult<Arr<'py>> {
    let (offset, axis1, axis2) = (offset as isize, axis1 as isize, axis2 as isize);
    let view = index::diagonal(&slf.raw(), offset, axis1, axis2).or_raise()?;
    let class = slf.get_type();
    let memory = Memory {
        data: view.data,
        strides: Some(&view.strides),
        flags: slf.flags(),
        base: Some(slf.clone().into_any()),
        subtype: Some(&class),
        finalize: Some(slf.as_any()),
    };
    // SAFETY: the diagonal is within the memory that `slf` keeps alive.
    let diagonal = unsafe { view_memory(slf.descr(), &view.shape, memory)? };
    diagonal.set_flag(ArrayFlags::WRITEABLE, false);
    Ok(diagonal)
}

pub fn diagonal<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let int = |obj: Option<&Obj<'py>>, default| obj.map_or(Ok(default), parsed_int);
    let (offset, axis1, axis2) = args.parse_c_with(
        "diagonal",
        [],
        ["offset", "axis1", "axis2"],
        |[], [offset, axis1, axis2]| Ok((int(offset, 0)?, int(axis1, 0)?, int(axis2, 1)?)),
    )?;
    diagonal_of(slf, offset, axis1, axis2).map(Bound::into_any)
}

/// The `dtype` argument of functions that only look at its type number
/// (`_CHKTYPENUM`).
fn plain_dtype<'py>(obj: Option<&Obj<'py>>) -> PyResult<Option<Descr<'py>>> {
    let descr = optional_descr(obj)?;
    Ok(descr.map(|descr| PyDescr::builtin(descr.py(), descr.dtype().num())))
}

/// Calls a method of a ufunc for one axis (`PyArray_GenericReduceFunction`,
/// `PyArray_GenericAccumulateFunction`).
pub(crate) fn ufunc_method<'py>(
    ufunc: &Obj<'py>,
    method: &Bound<'py, PyString>,
    array: &Arr<'py>,
    axis: isize,
    dtype: Option<Descr<'py>>,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    let keywords = PyDict::new(py);
    if let Some(dtype) = dtype {
        keywords.set_item(intern!(py, "dtype"), dtype)?;
    }
    if let Some(out) = out {
        keywords.set_item(intern!(py, "out"), out)?;
    }
    let keywords = (!keywords.is_empty()).then_some(&keywords);
    ufunc.call_method(method, (array, axis), keywords)
}

/// `value in array`: whether any element of `array == value` is true. Subclasses can have their
/// own method `any`, which does not matter here.
pub fn contains(array: &Arr<'_>, value: &Obj<'_>) -> PyResult<bool> {
    let py = array.py();
    let equal = ensure_any_array(&array.as_any().rich_compare(value, CompareOp::Eq)?)?;
    let (equal, axis) = along_axis(&equal, None)?;
    let dtype = PyDescr::builtin(py, TypeNum::Bool);
    let reduce = intern!(py, "reduce");
    ufunc_method(
        ufunc_of(py, Op::logical_or).as_any(),
        reduce,
        &equal,
        axis as isize,
        Some(dtype),
        None,
    )?
    .is_truthy()
}

pub fn trace<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let [offset, axis1, axis2, dtype, out] =
        args.parse("trace", ["|offset", "|axis1", "|axis2", "|dtype", "|out"])?;
    let int = |obj: Option<&Obj<'py>>, default| obj.map_or(Ok(default), python_int_arg);
    let (offset, axis1, axis2) = (int(offset, 0)?, int(axis1, 0)?, int(axis2, 1)?);
    let (dtype, out) = (plain_dtype(dtype)?, out_arg(out)?);
    let diagonal = diagonal_of(slf, offset, axis1, axis2)?;
    unwrap_result(
        ufunc_method(
            ufunc_of(slf.py(), Op::add).as_any(),
            intern!(slf.py(), "reduce"),
            &diagonal,
            -1,
            dtype,
            out,
        )?,
        out,
    )
}

/// `PyArray_Return` for a result that may be anything, unless it is `out`.
fn unwrap_result<'py>(result: Obj<'py>, out: Option<&Arr<'py>>) -> PyResult<Obj<'py>> {
    match result.cast_into::<PyArray>() {
        Ok(array) if out.is_none() => unwrap_0d(array),
        Ok(array) => Ok(array.into_any()),
        Err(err) => Ok(err.into_inner()),
    }
}

fn accumulated<'py>(
    slf: &Arr<'py>,
    args: &Args<'_, 'py>,
    name: &str,
    op: Op,
) -> PyResult<Obj<'py>> {
    let (axis, dtype, out) = args.parse_c_with(
        name,
        [],
        ["axis", "dtype", "out"],
        |[], [axis, dtype, out]| Ok((axis_arg(axis)?, plain_dtype(dtype)?, out_arg(out)?)),
    )?;
    let (array, axis) = along_axis(slf, axis)?;
    ufunc_method(
        ufunc_of(slf.py(), op).as_any(),
        intern!(slf.py(), "accumulate"),
        &array,
        axis as isize,
        dtype,
        out,
    )
}

pub fn cumsum<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    accumulated(slf, args, "cumsum", Op::add)
}

pub fn cumprod<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    accumulated(slf, args, "cumprod", Op::multiply)
}

pub fn conjugate<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.between("conjugate", 0, 1)?;
    let out = out_arg(args.positional.first())?;
    let num = slf.dtype().num();
    let is_numeric = match num {
        TypeNum::User(user) => user.class().is_numeric(),
        num => num.is_number() || num.is_bool(),
    };
    // Old user-defined types do not say whether they are complex numbers.
    let is_unknown = num.is_user() && num.is_legacy() && !is_numeric;
    if num.is_complex() || num.is_object() || is_unknown {
        let conjugate = lookup(slf.py(), "conjugate")?;
        return match out {
            None => conjugate.call1((slf,)),
            Some(out) => conjugate.call1((slf, out)),
        };
    }
    if !is_numeric {
        return Err(PyTypeError::new_err("cannot conjugate non-numeric dtype"));
    }
    match out {
        None => Ok(slf.clone().into_any()),
        Some(out) => {
            assign::assign_array(out, &slf.raw(), None, Casting::SameKind)?;
            Ok(out.clone().into_any())
        }
    }
}

/// A power of ten as the C code computes it, which rounds more than once.
fn power_of_ten(n: i32) -> f64 {
    const POWERS: [f64; 9] = [1e0, 1e1, 1e2, 1e3, 1e4, 1e5, 1e6, 1e7, 1e8];
    match POWERS.get(n as usize) {
        Some(power) => *power,
        // More factors do not make a difference to infinity.
        None => (9..n.min(400)).fold(1e9, |power, _| power * 10.0),
    }
}

/// `PyArray_Round`
pub(crate) fn rounded<'py>(
    array: &Arr<'py>,
    decimals: i32,
    out: Option<&Arr<'py>>,
) -> PyResult<Obj<'py>> {
    let py = array.py();
    if out.is_some_and(|out| out.size() != array.size()) {
        return Err(PyValueError::new_err("invalid output shape"));
    }
    let num = array.dtype().num();
    if num.is_complex() {
        let result = match out {
            Some(out) => out.clone(),
            None => new_copy(array, Order::Keep)?,
        };
        for part in [intern!(py, "real"), intern!(py, "imag")] {
            let value = ensure_any_array(&array.getattr(part)?)?;
            result.setattr(part, rounded(&value, decimals, None)?)?;
        }
        return Ok(result.into_any());
    }
    if decimals >= 0 && num.is_integer() {
        return match out {
            None => new_copy(array, Order::Keep).map(Bound::into_any),
            Some(out) => {
                assign::assign_array(out, &array.raw(), None, Casting::SameKind)?;
                Ok(out.clone().into_any())
            }
        };
    }
    let rint = lookup(py, "rint")?;
    if decimals == 0 {
        return match out {
            None => rint.call1((array,)),
            Some(out) => rint.call1((array, out)),
        };
    }
    let (multiply, divide) = (ufunc_of(py, Op::multiply), ufunc_of(py, Op::divide));
    let (first, second) = if decimals >= 0 {
        (multiply, divide)
    } else {
        (divide, multiply)
    };
    let to_integer = out.is_none() && num.is_integer();
    let order = if is_fortran(array) {
        Order::F
    } else {
        Order::C
    };
    let out = match out {
        Some(out) => out.clone(),
        None if to_integer => PyArray::empty(py, array.dims(), &DType::of::<f64>(), order)?,
        None => PyArray::empty(py, array.dims(), array.dtype(), order)?,
    };
    let decimals = if decimals == i32::MIN {
        i32::MAX
    } else {
        decimals.abs()
    };
    let factor = PyFloat::new(py, power_of_ten(decimals));
    let result = first.call1((array, &factor, &out))?;
    rint.call1((&result, &result))?;
    second.call1((&result, &factor, &result))?;
    if to_integer {
        let result = result.cast::<PyArray>().map_err(PyErr::from)?;
        return cast_to(result, array.dtype(), order).map(Bound::into_any);
    }
    Ok(result)
}

pub fn round<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let (decimals, out) =
        args.parse_c_with("round", [], ["decimals", "out"], |[], [decimals, out]| {
            let decimals = decimals.map_or(Ok(0), parsed_int)?;
            Ok((decimals, out_arg(out)?))
        })?;
    unwrap_result(rounded(slf, decimals, out)?, out)
}

pub fn dot<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([b], [out]) = args.parse_required("dot", ["b"], ["|out"])?;
    crate::products::matrix_product(slf.as_any(), b, out)
}

/// `PyArray_Nonzero`: one index array for each axis, which are views of one array.
fn nonzero_of<'py>(array: &Arr<'py>) -> PyResult<Obj<'py>> {
    let py = array.py();
    let raw = array.raw();
    // SAFETY: the array is valid.
    let found = detach_unless(py, raw.dtype.needs_api(), raw.size(), || unsafe {
        index::nonzero(&raw)
    })
    .or_raise()?;
    let indices = PyArray::from_allocated(py, found)?;
    let raw_indices = indices.raw();
    let columns = (0..raw.ndim()).map(|axis| {
        // SAFETY: the views are within the memory of `indices`.
        unsafe {
            PyArray::from_raw(
                &index::nonzero_column(&raw_indices, axis),
                indices.as_any(),
                None,
                None,
            )
        }
    });
    Ok(PyTuple::new(py, columns.collect::<PyResult<Vec<_>>>()?)?.into_any())
}

pub fn nonzero<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    args.exactly::<0>("")?;
    nonzero_of(slf)
}

pub fn count_nonzero<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([array], []) = args.parse_required("count_nonzero", [""], [])?;
    let array = array_arg(array)?;
    let raw = array.raw();
    let count = detach_unless(py, raw.dtype.needs_api(), raw.size(), || {
        // SAFETY: the array is valid.
        unsafe { select::count_nonzero(&raw) }
    });
    Ok(scalar::new_scalar(py, count.or_raise()? as i64))
}

pub fn where_<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([condition], [x, y]) = args.parse_required("where", [""], ["|x", "|y"])?;
    let condition = as_any_array(condition)?;
    let (x, y) = match (x, y) {
        (None, None) => return nonzero_of(&condition),
        (Some(x), Some(y)) => (x, y),
        _ => {
            return Err(PyValueError::new_err(
                "either both or neither of x and y should be given",
            ));
        }
    };
    let arrays = [as_any_array(x)?, as_any_array(y)?];
    let types = [op_type(x, &arrays[0]), op_type(y, &arrays[1])];
    let dtype = result_type(&types).or_raise()?;
    let [ax, ay] = arrays;
    let ax = if weak_class(x).is_some() {
        update_operand_for_scalar(ax, x, &dtype, Casting::Safe)?
    } else {
        ax
    };
    let ay = if weak_class(y).is_some() {
        update_operand_for_scalar(ay, y, &dtype, Casting::Safe)?
    } else {
        ay
    };
    let result = {
        let (condition, x, y) = (condition.raw(), ax.raw(), ay.raw());
        let needs_api = [&condition.dtype, &x.dtype, &y.dtype, &dtype]
            .iter()
            .any(|dtype| dtype.needs_api());
        let size = condition.size().max(x.size()).max(y.size());
        detach_unless(py, needs_api, size, || {
            // SAFETY: the arrays are valid.
            unsafe { conditional::choose(&condition, &x, &y, &dtype) }
        })
        .or_raise()?
    };
    Ok(PyArray::from_allocated(py, result)?.into_any())
}
