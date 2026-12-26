//! `numpy.dtype.__reduce__` and `__setstate__` (`arraydescr_reduce`, `arraydescr_setstate` in
//! `_core/src/multiarray/descriptor.c`).

use std::ffi::c_ulong;

use pyo3::exceptions::{PyRuntimeError, PySystemError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyInt, PyString, PyTuple};
use rustynumpy_core::dtype::{
    ByteOrder, DType, DTypeClass, ExtFlags, Field, NATIVE_ORDER_CHAR, Title, TypeNum,
};

use super::attributes::{fields, names, scalar_type};
use super::{DTYPE, attach, attached, builtin, datetime, descriptor, is_builtin, of, this};
use crate::parse_tuple;
use crate::runtime::args::{number, required};
use crate::runtime::{Object, OrRaise, text};
use crate::scalars::types as scalars;

/// Bits of `dtype.flags` that a pickle can tell us something with.
const ITEM_HASOBJECT: u64 = 0x01;
const NEEDS_INIT: u64 = 0x08;
const ALIGNED_STRUCT: u64 = 0x80;
const NOT_TRIVIALLY_COPYABLE: u64 = 0x100;

/// Dtypes whose pickle has the size and alignment (`PyTypeNum_ISEXTENDED`).
fn is_extended(dtype: &DType) -> bool {
    dtype.num().is_flexible() || dtype.num() == TypeNum::User
}

/// `__reduce__()`
pub(super) fn reduce<'py>(slf: &Object<'py>, _: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let dtype = this(slf);
    let none = || py.None().into_bound(py);
    let is_user = matches!(dtype.class(), DTypeClass::User(_)) && dtype.class().is_legacy();
    let Some(own_type) = scalar_type(py, dtype)?.filter(|_| dtype.class().is_legacy()) else {
        return Err(PyRuntimeError::new_err(
            "Custom dtypes cannot use the default pickle implementation for NumPy dtypes. Add a \
             custom pickle implementation to the DType to avoid this error",
        ));
    };
    let own_void = dtype.num() == TypeNum::Void && !own_type.is(&scalars::VOID.get(py)?);
    let spec = if is_user || own_void {
        own_type.into_any()
    } else {
        let unit = if dtype.num() == TypeNum::Unicode { 4 } else { 1 };
        PyString::new(py, &format!("{}{}", dtype.kind(), dtype.itemsize() / unit)).into_any()
    };
    let metadata = dtype.metadata().map(|m| attached(py, m));
    let last = if dtype.num().is_datetime() {
        let meta = datetime::meta_for_pickle(py, dtype.datetime_meta())?;
        Some((metadata.unwrap_or_else(none), meta).into_pyobject(py)?.into_any())
    } else {
        metadata
    };
    let order = match dtype.byteorder() {
        ByteOrder::Native => NATIVE_ORDER_CHAR,
        order => order.char(),
    };
    let or_none = |value: Option<Object<'py>>| value.unwrap_or_else(none);
    let sizes = match is_extended(dtype) {
        true => (dtype.itemsize() as isize, dtype.alignment() as isize),
        false => (-1, -1),
    };
    // Version 3 has no place for metadata.
    let version = if last.is_some() { 4 } else { 3 };
    let mut state = vec![
        PyInt::new(py, version).into_any(),
        PyString::new(py, &order.to_string()).into_any(),
        slf.getattr("subdtype")?,
        or_none(names(slf)?.map(|n| n.clone().into_any())),
        or_none(fields(slf)?.map(|f| f.clone().into_any())),
        PyInt::new(py, sizes.0).into_any(),
        PyInt::new(py, sizes.1).into_any(),
        PyInt::new(py, dtype.flags() & !NOT_TRIVIALLY_COPYABLE).into_any(),
    ];
    state.extend(last);
    let args = (spec, false, true).into_pyobject(py)?;
    Ok((DTYPE.get(py)?, args, PyTuple::new(py, state)?).into_pyobject(py)?.into_any())
}

/// The state of a pickle.
struct State<'py> {
    version: i32,
    order: Object<'py>,
    subarray: Object<'py>,
    names: Option<Object<'py>>,
    fields: Object<'py>,
    itemsize: isize,
    alignment: isize,
    flags: c_ulong,
    metadata: Option<Object<'py>>,
}

/// Take the argument of `__setstate__` apart, whose length depends on the version of NumPy that
/// made the pickle.
fn read_state<'py>(args: &Object<'py>) -> PyResult<State<'py>> {
    let state = args.cast::<PyTuple>()?.get_item(0)?;
    // One arm per layout: the variables have to be named in the order of the format.
    macro_rules! make {
        ($version:expr, $names:expr, $flags:expr, $metadata:expr, $order:ident, $subarray:ident,
         $fields:ident, $itemsize:ident, $alignment:ident) => {
            Ok(State {
                version: $version,
                order: $order,
                subarray: $subarray,
                names: $names,
                fields: $fields,
                itemsize: $itemsize,
                alignment: $alignment,
                flags: $flags,
                metadata: $metadata,
            })
        };
    }
    match state.cast::<PyTuple>()?.len() {
        9 => {
            let read = || -> PyResult<State<'py>> {
                parse_tuple!(args, c"(iOOOOnnkO):__setstate__", version: number(4i32),
                    order: required(), subarray: required(), names: required(),
                    fields: required(), itemsize: number(-1isize), alignment: number(-1isize),
                    flags: number(0 as c_ulong), metadata: required());
                make!(
                    version,
                    Some(names),
                    flags,
                    Some(metadata),
                    order,
                    subarray,
                    fields,
                    itemsize,
                    alignment
                )
            };
            // NumPy clears the error of its parser here.
            read().map_err(|_| {
                PySystemError::new_err("__setstate__ returned NULL without setting an exception")
            })
        }
        8 => {
            parse_tuple!(args, c"(iOOOOnnk):__setstate__", version: number(4i32),
                order: required(), subarray: required(), names: required(), fields: required(),
                itemsize: number(-1isize), alignment: number(-1isize),
                flags: number(0 as c_ulong));
            make!(version, Some(names), flags, None, order, subarray, fields, itemsize, alignment)
        }
        7 => {
            parse_tuple!(args, c"(iOOOOnn):__setstate__", version: number(4i32),
                order: required(), subarray: required(), names: required(), fields: required(),
                itemsize: number(-1isize), alignment: number(-1isize));
            make!(version, Some(names), 0, None, order, subarray, fields, itemsize, alignment)
        }
        6 => {
            parse_tuple!(args, c"(iOOOnn):__setstate__", version: number(4i32),
                order: required(), subarray: required(), fields: required(),
                itemsize: number(-1isize), alignment: number(-1isize));
            make!(version, None, 0, None, order, subarray, fields, itemsize, alignment)
        }
        5 => {
            parse_tuple!(args, c"(OOOnn):__setstate__", order: required(),
                subarray: required(), fields: required(), itemsize: number(-1isize),
                alignment: number(-1isize));
            make!(0, None, 0, None, order, subarray, fields, itemsize, alignment)
        }
        _ => Err(PyValueError::new_err(
            "Invalid state while unpickling. Is the pickle corrupted or created with a newer \
             NumPy version?",
        )),
    }
}

/// `__setstate__(state)`: gives a new object, which `__reduce__` told how to make, its value.
pub(super) fn setstate<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let own = this(slf).clone();
    if !own.class().is_legacy() {
        return Err(PyRuntimeError::new_err(
            "Cannot unpickle new style DType without custom methods.",
        ));
    }
    if is_builtin(&own) && builtin(py, own.num())?.is(slf) {
        return Ok(py.None().into_bound(py));
    }
    let bad_call = || PySystemError::new_err("bad argument to internal function");
    let list = args.cast::<PyTuple>()?;
    if list.len() != 1 || !list.get_item(0)?.is_instance_of::<PyTuple>() {
        return Err(bad_call());
    }
    let state = read_state(args)?;
    if !(0..=4).contains(&state.version) {
        return Err(PyValueError::new_err(format!(
            "can't handle version {} of numpy.dtype pickle",
            state.version
        )));
    }
    let names = match (&state.names, state.version) {
        (Some(names), 2..) => names.clone(),
        // The first versions had the names among the fields.
        _ if state.fields.is_none() => state.fields.clone(),
        _ => {
            let dict = state.fields.cast::<PyDict>().map_err(|_| bad_call())?;
            let names = dict.get_item(-1)?.ok_or_else(bad_call)?;
            dict.del_item(-1)?;
            names
        }
    };
    let order = byte_order(&state.order)?;
    if state.fields.is_none() != names.is_none() {
        return Err(PyValueError::new_err(
            "inconsistent fields and names in Numpy dtype unpickling",
        ));
    }
    if !names.is_none() && !names.is_instance_of::<PyTuple>() {
        return Err(PyValueError::new_err("non-tuple names in Numpy dtype unpickling"));
    }
    if !names.is_none() && !state.fields.is_instance_of::<PyDict>() {
        return Err(PyValueError::new_err("non-dict fields in Numpy dtype unpickling"));
    }
    // Before version 3 only the fields say what the element holds.
    let mut flags = state.flags as i64;
    if (-128..0).contains(&flags) {
        // It once was a `char`.
        flags += 128;
    }
    let Ok(flags) = u64::try_from(flags) else {
        return Err(PyValueError::new_err("incorrect value for flags variable (overflow)"));
    };
    let flags = if state.version < 3 { 0 } else { flags };

    let plain = plain_dtype(&own, &state, order)?;
    let mut dtype = if !state.subarray.is_none() {
        let (base, shape) = subarray(&state.subarray)?;
        let made = DType::subarray(base, &shape).or_raise()?;
        made.with_scalar_type(own.scalar_type().cloned())
    } else if let Ok(names) = names.cast::<PyTuple>() {
        let dict = state.fields.cast::<PyDict>()?;
        structure(&plain, names, dict, &state, flags)?
    } else {
        plain
    };
    let mut metadata = state.metadata.clone();
    if dtype.num().is_datetime() {
        let both = metadata.unwrap_or_else(|| py.None().into_bound(py));
        let (attached, unit) = match both.cast::<PyTuple>() {
            Ok(tuple) if tuple.len() == 2 => (tuple.get_item(0)?, tuple.get_item(1)?),
            _ => {
                let shown = text::lossy(&both.repr()?);
                return Err(PyValueError::new_err(format!(
                    "Invalid datetime dtype (metadata, c_metadata): {shown}"
                )));
            }
        };
        let meta = datetime::meta_from_tuple(&unit, true)?;
        let order = dtype.byteorder();
        dtype = match dtype.num() {
            TypeNum::DateTime => DType::datetime(meta),
            _ => DType::timedelta(meta),
        }
        .with_byteorder(order);
        metadata = Some(attached);
    }
    let metadata = metadata.filter(|m| !m.is_none()).map(|m| attach(&m));
    descriptor(slf).replace(dtype.with_metadata(metadata));
    Ok(py.None().into_bound(py))
}

fn byte_order(object: &Object<'_>) -> PyResult<ByteOrder> {
    let bytes = if object.is_instance_of::<PyString>() {
        // SAFETY: a string.
        unsafe {
            let ascii = ffi::PyUnicode_AsASCIIString(object.as_ptr());
            Bound::from_owned_ptr_or_err(object.py(), ascii)?
        }
    } else {
        object.clone()
    };
    let Ok(bytes) = bytes.cast::<PyBytes>() else {
        return Err(PyValueError::new_err("endian is not a string in Numpy dtype unpickling"));
    };
    match bytes.as_bytes() {
        [order @ (b'<' | b'>')] if *order as char != NATIVE_ORDER_CHAR => Ok(ByteOrder::Swapped),
        [_] => Ok(ByteOrder::Native),
        _ => Err(PyValueError::new_err("endian is not 1-char string in Numpy dtype unpickling")),
    }
}

/// The dtype without the parts of a structure or subarray.
fn plain_dtype(own: &DType, state: &State<'_>, order: ByteOrder) -> PyResult<DType> {
    let num = own.num();
    if num == TypeNum::User {
        return Ok(own.with_byteorder(order));
    }
    if !num.is_flexible() {
        let plain = match num {
            TypeNum::DateTime => DType::datetime(own.datetime_meta()),
            TypeNum::TimeDelta => DType::timedelta(own.datetime_meta()),
            _ => DType::builtin(num),
        };
        return Ok(plain.with_byteorder(order));
    }
    let size = i32::try_from(state.itemsize).ok().and_then(|n| usize::try_from(n).ok());
    let wrong = || PyValueError::new_err("incorrect itemsize in Numpy dtype unpickling");
    let size = size.ok_or_else(wrong)?;
    Ok(match num {
        TypeNum::String => DType::bytes(size),
        TypeNum::Unicode if size.is_multiple_of(4) => DType::str_(size / 4).with_byteorder(order),
        TypeNum::Unicode => return Err(wrong()),
        _ => DType::void(size).with_scalar_type(own.scalar_type().cloned()),
    })
}

/// The base and shape of a subarray.
fn subarray(both: &Object<'_>) -> PyResult<(DType, Vec<usize>)> {
    let wrong = || PyValueError::new_err("incorrect subarray in __setstate__");
    let both = both.cast::<PyTuple>().ok().filter(|b| b.len() == 2).ok_or_else(wrong)?;
    let base = both.get_item(0)?;
    let base = of(&base).cloned().ok_or_else(wrong)?;
    let shape = both.get_item(1)?;
    let wrong = || PyValueError::new_err("incorrect subarray shape in __setstate__");
    // SAFETY: a valid object.
    if unsafe { ffi::PyNumber_Check(shape.as_ptr()) } != 0 {
        let n = shape.call_method0("__int__")?.extract::<isize>()?;
        return Ok((base, vec![usize::try_from(n).map_err(|_| wrong())?]));
    }
    let shape = shape.cast::<PyTuple>().map_err(|_| wrong())?;
    let dimension = |n: Object<'_>| {
        let n = n.extract::<isize>().ok().and_then(|n| usize::try_from(n).ok());
        n.ok_or_else(wrong)
    };
    Ok((base, shape.iter().map(dimension).collect::<PyResult<_>>()?))
}

/// The dtype with these fields on top of `plain`.
fn structure(
    plain: &DType,
    names: &Bound<'_, PyTuple>,
    dict: &Bound<'_, PyDict>,
    state: &State<'_>,
    flags: u64,
) -> PyResult<DType> {
    let bad_entry = || PyTypeError::new_err("incorrect fields in Numpy dtype unpickling");
    let mut fields = Vec::with_capacity(names.len());
    let mut titles_dropped = false;
    for key in names.iter() {
        let entry = dict.get_item(&key)?.ok_or_else(|| {
            PySystemError::new_err("fields was missing the name it claimed to contain")
        })?;
        let entry = entry.cast::<PyTuple>().map_err(|_| bad_entry())?;
        if !(2..=3).contains(&entry.len()) {
            return Err(bad_entry());
        }
        // Names in pickles of Python 2 are bytes.
        let name = match key.cast::<PyString>() {
            Ok(name) => name.to_str()?.to_owned(),
            Err(_) => {
                let name = key.call_method1("decode", ("ascii", "strict"))?;
                name.cast::<PyString>()?.to_str()?.to_owned()
            }
        };
        let dtype = entry.get_item(0)?;
        let dtype = of(&dtype).cloned().ok_or_else(bad_entry)?;
        let offset =
            usize::try_from(entry.get_item(1)?.extract::<isize>()?).map_err(|_| bad_entry())?;
        let title = match entry.get_item(2) {
            Err(_) => None,
            Ok(title) => Some(match title.cast::<PyString>() {
                Ok(text) => {
                    titles_dropped |= !dict.contains(&title)?;
                    Title::Str(text.to_str()?.to_owned())
                }
                Err(_) => Title::Object(attach(&title)),
            }),
        };
        fields.push(Field { name, title, dtype, offset });
    }
    let mut end = 0;
    let mut gapless = true;
    for f in &fields {
        gapless &= f.offset == end;
        end = f.offset.saturating_add(f.dtype.itemsize());
    }
    let has_object = fields.iter().any(|f| f.dtype.has_object());
    let itemsize = plain.itemsize();
    let alignment = match plain.num().is_flexible() {
        true => usize::try_from(state.alignment).map_or(1, |n| n.max(1)),
        false => 1,
    };
    let aligned = flags & ALIGNED_STRUCT != 0;
    let view = DType::structured(fields, itemsize, alignment, aligned).or_raise()?;
    let flags = ExtFlags {
        titles_dropped,
        holes: !gapless || end != itemsize,
        hidden_refs: flags & ITEM_HASOBJECT != 0 && !has_object,
        hidden_init: flags & NEEDS_INIT != 0,
        ..ExtFlags::default()
    };
    // The base takes the fields over; a void one its size and alignment as well.
    let base = match plain.num() {
        TypeNum::Void => {
            let own_type = plain.scalar_type().cloned();
            return Ok(view.with_ext_flags(flags).with_scalar_type(own_type));
        }
        _ => plain,
    };
    base.with_view(&view.with_ext_flags(flags)).or_raise()
}
