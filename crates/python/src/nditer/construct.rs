//! Reading the arguments of `np.nditer` and `np.nested_iters` (the converters and `npyiter_init` in
//! `_core/src/multiarray/nditer_pywrap.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyList, PySequence, PyString, PyTuple};
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::iter::{IterFlags, OpFlags};

use crate::coerce::{self, Need, Request};
use crate::runtime::args::int;
use crate::runtime::{Object, OrRaise};
use crate::{array, dtype};

/// Tuples and lists; nothing else counts as a sequence here.
fn sequence<'a, 'py>(object: &'a Object<'py>) -> Option<&'a Bound<'py, PySequence>> {
    if object.is_instance_of::<PyTuple>() || object.is_instance_of::<PyList>() {
        // SAFETY: both are sequences.
        Some(unsafe { object.cast_unchecked::<PySequence>() })
    } else {
        None
    }
}

/// The bytes of the name of a flag. The error of `bytes(object)` for other things.
fn name(object: &Object<'_>) -> PyResult<Vec<u8>> {
    let mut bytes = match object.cast::<PyString>() {
        Ok(text) => {
            // SAFETY: a string.
            let ascii = unsafe {
                Bound::from_owned_ptr_or_err(
                    object.py(),
                    pyo3::ffi::PyUnicode_AsASCIIString(text.as_ptr()),
                )?
            };
            ascii.cast::<PyBytes>()?.as_bytes().to_vec()
        }
        Err(_) => match object.cast::<PyBytes>() {
            Ok(bytes) => bytes.as_bytes().to_vec(),
            Err(_) => {
                return Err(PyTypeError::new_err(format!(
                    "expected bytes, {} found",
                    crate::runtime::objects::type_name(object)
                )));
            }
        },
    };
    // C strings end there.
    if let Some(end) = bytes.iter().position(|&b| b == 0) {
        bytes.truncate(end);
    }
    Ok(bytes)
}

/// `flags=` (`NpyIter_GlobalFlagsConverter`)
pub fn global_flags(object: &Object<'_>) -> PyResult<IterFlags> {
    if object.is_none() {
        return Ok(IterFlags::empty());
    }
    let Some(names) = sequence(object) else {
        return Err(PyValueError::new_err(
            "Iterator global flags must be a list or tuple of strings",
        ));
    };
    let mut flags = IterFlags::empty();
    for i in 0..names.len()? {
        let name = name(&names.get_item(i)?)?;
        let name = String::from_utf8_lossy(&name);
        // The name of the first implementation still works.
        flags |= if name == "grow_inner" { "growinner" } else { &name }.parse().or_raise()?;
    }
    Ok(flags)
}

fn no_flag_tuples() -> PyErr {
    PyValueError::new_err("op_flags must be a tuple or array of per-op flag-tuples")
}

/// The flags of one operand (`NpyIter_OpFlagsConverter`).
fn operand_flags(object: &Object<'_>) -> PyResult<OpFlags> {
    let names = sequence(object).ok_or_else(no_flag_tuples)?;
    let mut flags = OpFlags::empty();
    for i in 0..names.len()? {
        let item = names.get_item(i)?;
        let name = match item.is_instance_of::<PyString>() {
            true => name(&item)?,
            false => name(&item).map_err(|_| no_flag_tuples())?,
        };
        flags |= String::from_utf8_lossy(&name).parse::<OpFlags>().or_raise()?;
    }
    Ok(flags)
}

/// `op_flags=` for `n` operands: flags for each, or the same for all
/// (`npyiter_convert_op_flags_array`).
fn all_operand_flags(object: &Object<'_>, n: usize) -> PyResult<Vec<OpFlags>> {
    let given = sequence(object).ok_or_else(no_flag_tuples)?;
    if given.len()? != n {
        return Ok(vec![operand_flags(object)?; n]);
    }
    let mut flags = Vec::with_capacity(n);
    for i in 0..n {
        let item = given.get_item(i)?;
        if i == 0 && (item.is_instance_of::<PyBytes>() || item.is_instance_of::<PyString>()) {
            return Ok(vec![operand_flags(object)?; n]);
        }
        flags.push(operand_flags(&item)?);
    }
    Ok(flags)
}

/// `op_dtypes=` for `n` operands as dtype objects (`npyiter_convert_dtypes`).
pub fn dtypes<'py>(object: Option<&Object<'py>>, n: usize) -> PyResult<Vec<Option<Object<'py>>>> {
    let convert = |object: &Object<'py>| -> PyResult<Option<Object<'py>>> {
        match dtype::optional_from_object(object)? {
            Some(_) if dtype::of(object).is_some() => Ok(Some(object.clone())),
            Some(made) => dtype::object(object.py(), &made).map(Some),
            None => Ok(None),
        }
    };
    let Some(object) = object.filter(|o| !o.is_none()) else { return Ok(vec![None; n]) };
    if let Some(given) = sequence(object)
        && given.len()? == n
    {
        let mut dtypes = Vec::with_capacity(n);
        for i in 0..n {
            match convert(&given.get_item(i)?) {
                Ok(dtype) => dtypes.push(dtype),
                // Perhaps it describes a single dtype.
                Err(_) => break,
            }
        }
        if dtypes.len() == n {
            return Ok(dtypes);
        }
    }
    Ok(vec![convert(object)?; n])
}

/// `op_axes=` for `n` operands: axes for each, with -1 for a new one
/// (`npyiter_convert_op_axes`).
pub fn op_axes(object: &Object<'_>, n: usize) -> PyResult<Vec<Option<Vec<i32>>>> {
    let given = match sequence(object) {
        Some(given) if given.len()? == n => given,
        _ => {
            return Err(PyValueError::new_err(
                "op_axes must be a tuple/list matching the number of ops",
            ));
        }
    };
    let mut ndim = None;
    let mut all = Vec::with_capacity(n);
    for i in 0..n {
        let item = given.get_item(i)?;
        if item.is_none() {
            all.push(None);
            continue;
        }
        let Some(axes) = sequence(&item) else {
            return Err(PyValueError::new_err(
                "Each entry of op_axes must be None or a tuple/list",
            ));
        };
        let length = axes.len()?;
        if ndim.is_none() && length > MAXDIMS {
            return Err(PyValueError::new_err("Too many dimensions in op_axes"));
        }
        if *ndim.get_or_insert(length) != length {
            return Err(PyValueError::new_err("Each entry of op_axes must have the same size"));
        }
        let axis = |i| -> PyResult<i32> {
            let axis = axes.get_item(i)?;
            if axis.is_none() { Ok(-1) } else { int(&axis) }
        };
        all.push(Some((0..length).map(axis).collect::<PyResult<_>>()?));
    }
    if ndim.is_none() {
        return Err(PyValueError::new_err(
            "If op_axes is provided, at least one list of axes must be contained within it",
        ));
    }
    Ok(all)
}

/// The operands and their flags.
pub struct Operands<'py> {
    /// Arrays, and `None` for those to allocate.
    pub arrays: Vec<Option<Object<'py>>>,
    pub flags: Vec<OpFlags>,
}

/// `op=` with `op_flags=` (`npyiter_prepare_ops`, `npyiter_convert_ops`)
pub fn operands<'py>(given: &Object<'py>, flags: Option<&Object<'py>>) -> PyResult<Operands<'py>> {
    let objects = match sequence(given) {
        Some(items) => {
            let items = items.to_list()?.iter().collect::<Vec<_>>();
            if items.is_empty() {
                return Err(PyValueError::new_err("Must provide at least one operand"));
            }
            items
        }
        None => vec![given.clone()],
    };
    let flags = match flags.filter(|o| !o.is_none()) {
        Some(flags) => all_operand_flags(flags, objects.len())?,
        // To write to an operand that is given, one has to say so.
        None => objects
            .iter()
            .map(|o| match o.is_none() {
                true => OpFlags::WRITEONLY | OpFlags::ALLOCATE,
                false => OpFlags::READONLY,
            })
            .collect(),
    };
    let mut arrays = Vec::with_capacity(objects.len());
    for (object, flags) in objects.iter().zip(&flags) {
        if object.is_none() {
            arrays.push(None);
        } else if array::is_array(object) {
            arrays.push(Some(object.clone()));
        } else if flags.intersects(OpFlags::READWRITE | OpFlags::WRITEONLY) {
            let need = Need { writeback: true, ..Need::FORCE_CAST };
            let array = coerce::from_any_with(object, &Request::default(), 0, MAXDIMS, need)
                .map(|(a, _)| a);
            arrays.push(Some(array.map_err(
                |e| match e.is_instance_of::<PyTypeError>(object.py()) {
                    true => PyTypeError::new_err(
                        "Iterator operand is flagged as writeable, but is an object which cannot \
                         be written back to via WRITEBACKIFCOPY",
                    ),
                    false => e,
                },
            )?));
        } else {
            arrays.push(Some(coerce::from_any(object, None)?));
        }
    }
    Ok(Operands { arrays, flags })
}

/// `axes=` of `np.nested_iters`: axes of the operands for each iterator.
pub fn nested_axes(object: &Object<'_>) -> PyResult<Vec<Vec<isize>>> {
    let Some(given) = sequence(object) else {
        return Err(PyValueError::new_err("axes must be a tuple of axis arrays"));
    };
    let n = given.len()?;
    if n < 2 {
        return Err(PyValueError::new_err(
            "axes must have at least 2 entries for nested iteration",
        ));
    }
    let mut used = [false; MAXDIMS];
    let mut count = 0;
    let mut all = Vec::with_capacity(n);
    for i in 0..n {
        let item = given.get_item(i)?;
        let Some(axes) = sequence(&item) else {
            return Err(PyValueError::new_err("Each item in axes must be an integer tuple"));
        };
        let length = axes.len()?;
        count += length;
        if count > MAXDIMS {
            return Err(PyValueError::new_err("Too many axes given"));
        }
        let mut own = Vec::with_capacity(length);
        for i in 0..length {
            // Things that are no integers are out of bounds as well.
            let axis = axes.get_item(i)?.extract::<i64>().unwrap_or(-1);
            let Some(used) = usize::try_from(axis).ok().and_then(|axis| used.get_mut(axis)) else {
                return Err(PyValueError::new_err("An axis is out of bounds"));
            };
            if std::mem::replace(used, true) {
                return Err(PyValueError::new_err("An axis is used more than once"));
            }
            own.push(axis as isize);
        }
        all.push(own);
    }
    Ok(all)
}
