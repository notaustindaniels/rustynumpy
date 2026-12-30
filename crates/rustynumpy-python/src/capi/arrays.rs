//! Creation, conversion, shape and storage entry points from __multiarray_api.h.

use super::*;
use crate::array::memory::raw;
use crate::array::{assign, coercion, convert, ctors, object as array_object, shape as shapes};
use crate::support::convert::{CopyMode, c_int_arg, int_arg, ravel_axis};
use rustynumpy_core::dtype::{self, can_cast_types};
use rustynumpy_core::transfer;

pub(super) fn install(a: &mut [Ptr]) {
    slots!(a,
        99 => multi_iter, 102 => broadcast, 118 => remove_smallest, 209 => multi_from,
        107 => all_but_axis, 127 => repeat, 168 => concatenate,
        176 => dimensions, 178 => axis, 179 => boolean, 181 => order_converter,
        186 => arange, 187 => arange_obj, 269 => casting_converter, 273 => result_type,
        45 => descr_from_type, 46 => type_object, 49 => cast_to_type, 50 => copy_into,
        51 => copy_any, 53 => can_cast_to, 54 => object_type,
        55 => descr_from_object, 57 => descr_scalar, 58 => descr_type_object,
        59 => size, 60 => scalar_from_memory, 61 => from_scalar, 62 => scalar_as_ctype,
        63 => cast_scalar, 64 => cast_direct, 65 => pack,
        69 => from_any, 70 => ensure_array, 71 => ensure_any_array, 76 => return_array,
        79 => byteswap, 84 => copy_object, 85 => new_copy, 86 => to_list, 87 => to_bytes,
        91 => valid_type, 92 => update_flags, 93 => new_array, 94 => new_from_descr,
        95 => descr_new, 96 => new_descr_type, 97 => priority, 98 => iter_new,
        100 => to_int, 101 => to_intp, 104 => fill, 108 => check_from_any, 109 => from_array,
        119 => element_strides, 123 => transpose, 134 => reshape, 135 => newshape,
        136 => squeeze, 137 => view, 138 => swapaxes, 156 => flatten, 157 => ravel,
        158 => multiply, 159 => multiply_int, 160 => ptr_at, 161 => compare_lists,
        166 => converter, 167 => intp_sequence, 174 => descr_converter, 175 => descr_converter2,
        182 => equiv_types, 183 => zeros, 184 => empty, 191 => equiv_nums,
        196 => int_tuple, 200 => broadcast_to, 203 => align_converter, 204 => align_converter2,
        207 => overflow_multiply, 271 => promote_types, 274 => can_cast_array, 275 => can_cast_type,
        277 => new_like, 282 => set_base, 286 => writeable,
        288 => raw::alloc, 289 => raw::free, 290 => raw::realloc, 299 => raw::calloc,
        302 => resolve_writeback, 303 => writeback_base, 304 => set_handler, 305 => handler,
    );
}

#[repr(C)]
pub(super) struct Dimensions {
    pub ptr: *mut isize,
    pub len: c_int,
}

impl Dimensions {
    pub(super) unsafe fn get<'a>(dims: *const Self) -> PyResult<&'a [isize]> {
        if dims.is_null() {
            return Err(null_error());
        }
        // SAFETY: PyArray_Dims holds a pointer and a count.
        unsafe { shape((*dims).ptr, (*dims).len) }
    }
}

pub(super) fn requirements(flags: c_int) -> ctors::Requirements {
    const SAME_KIND: c_int = 1 << 26;
    ctors::Requirements {
        flags: ArrayFlags(flags & !SAME_KIND),
        same_kind: flags & SAME_KIND != 0,
    }
}

fn allocate<'py>(
    py: Python<'py>,
    nd: c_int,
    dims: *const isize,
    dt: Object,
    fortran: c_int,
    zeroed: bool,
) -> PyResult<Arr<'py>> {
    let dt = if dt.is_null() {
        PyDescr::builtin(py, TypeNum::Double)
    } else {
        take_descr(py, dt)?
    };
    // SAFETY: PyArray_Empty and PyArray_Zeros take nd dimension lengths.
    let dims = unsafe { shape(dims, nd)? };
    let options = ctors::Options {
        zeroed,
        ..Default::default()
    };
    let result = ctors::allocate(
        py,
        dt.dtype(),
        dims,
        ctors::Layout::fortran(fortran != 0),
        options,
    )?;
    if !zeroed {
        ctors::fill_none(&result)?;
    }
    Ok(result)
}

fn create<'py>(
    py: Python<'py>,
    subtype: Object,
    dt: Descr<'py>,
    nd: c_int,
    dims: *const isize,
    strides: *const isize,
    data: *mut u8,
    flags: c_int,
    obj: Object,
) -> PyResult<Arr<'py>> {
    let ty = object(py, subtype)?.cast_into::<PyType>()?;
    if !ty.is_subclass_of::<PyArray>()? {
        return Err(PyTypeError::new_err("subtype must be a subtype of ndarray"));
    }
    // SAFETY: the C constructor requires nd entries, or NULL for automatic strides.
    let dims = unsafe { shape(dims, nd)? };
    let strides = if strides.is_null() {
        None
    } else {
        Some(unsafe { shape(strides, nd)? })
    };
    let finalize = unsafe { Bound::from_borrowed_ptr_or_opt(py, obj) };
    let subtype = Some(&ty);
    if data.is_null() {
        let layout = match strides {
            Some(s) => ctors::Layout::Strides(s),
            None => ctors::Layout::fortran(flags != 0),
        };
        let options = ctors::Options {
            subtype,
            finalize: finalize.as_ref(),
            ..Default::default()
        };
        ctors::allocate(py, dt.dtype(), dims, layout, options)
    } else {
        let memory = ctors::Memory {
            data,
            strides,
            flags: ArrayFlags(flags),
            base: None,
            subtype,
            finalize: finalize.as_ref(),
        };
        // SAFETY: as with NumPy, the C caller must keep the buffer alive,
        // normally by calling PyArray_SetBaseObject before releasing its owner.
        unsafe { ctors::view_memory(&dt, dims, memory) }
    }
}

fn convert_any(
    py: Python<'_>,
    obj: Object,
    dt: Object,
    min: c_int,
    max: c_int,
    flags: c_int,
    context: Object,
    check: bool,
) -> PyResult<Object> {
    let wanted = if dt.is_null() {
        ctors::Wanted::ANYTHING
    } else {
        ctors::Wanted::from(take_descr(py, dt)?.dtype())
    };
    if !context.is_null() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "'context' must be NULL",
        ));
    }
    let obj = object(py, obj)?;
    // The public functions interpret zero as unlimited, even though
    // the internal CheckFromAny implementation accepts a scalar limit.
    let max = if max == 0 || max > 64 { 64 } else { max };
    let limits = (min.max(0) as usize, max.max(0) as usize);
    let result = if check {
        ctors::check_from_any(&obj, &wanted, limits.0, limits.1, requirements(flags))?
    } else {
        ctors::from_any(&obj, &wanted, limits.0, limits.1, requirements(flags))?.0
    };
    Ok(result.into_ptr())
}

fn discover(obj: &Obj<'_>, before: Option<&DType>) -> PyResult<DType> {
    match before {
        None => coercion::common_dtype(&[obj]),
        Some(dt) => coercion::dtype_after(dt, obj),
    }
}

fn convert_descr(
    py: Python<'_>,
    obj: Object,
    out: *mut Object,
    align: bool,
    optional: bool,
) -> PyResult<c_int> {
    let value = if optional && (obj.is_null() || object(py, obj)?.is_none()) {
        null_mut()
    } else {
        descr::construct::from_object(&object(py, obj)?, align)?.into_ptr()
    };
    // SAFETY: output receives a new reference.
    unsafe {
        out.write(value);
    }
    Ok(1)
}

fn type_number_or_letter(id: c_int) -> Option<TypeNum> {
    TypeNum::from_number(id).or_else(|| u8::try_from(id).ok().and_then(TypeNum::from_char))
}

/// PyArray_New, PyArray_TypeObjectFromType and PyArray_DescrNewFromType
/// all use PyArray_DescrFromType. In particular, a letter can describe
/// more than a type number: 'c' requests a one-byte character.
fn descriptor_for_id(py: Python<'_>, id: c_int) -> PyResult<Option<Descr<'_>>> {
    // PyArray_FROM_OTF(op, NPY_NOTYPE, flags) relies on this returning
    // NULL without setting a Python exception, to request dtype discovery.
    if id == 25 {
        return Ok(None);
    }
    let kind = type_number_or_letter(id)
        .ok_or_else(|| PyValueError::new_err("Invalid data-type for array"))?;
    let dtype = match kind {
        TypeNum::VString => PyDescr::from_dtype(py, &descr::construct::string_dtype(None, true)?),
        TypeNum::String if id == b'c' as i32 => {
            PyDescr::from_dtype(py, &descr::construct::char_dtype().duplicate())
        }
        _ => PyDescr::builtin(py, kind),
    };
    Ok(Some(dtype))
}

unsafe extern "C" fn descr_from_type(id: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(descriptor_for_id(py, id)?.map_or(null_mut(), Bound::into_ptr))
    })
}
unsafe extern "C" fn type_object(id: c_int) -> Object {
    boundary(null_mut(), |py| {
        let Some(dt) = descriptor_for_id(py, id)? else {
            return Ok(null_mut());
        };
        Ok(dt.typeobj().into_ptr())
    })
}
unsafe extern "C" fn cast_to_type(src: Object, dt: Object, fortran: c_int) -> Object {
    boundary(null_mut(), |py| {
        let dt = take_descr(py, dt)?;
        let order = if fortran != 0 { Order::F } else { Order::C };
        Ok(convert::cast_to(&array(py, src)?, dt.dtype(), order)?.into_ptr())
    })
}
unsafe extern "C" fn copy_into(dst: Object, src: Object) -> c_int {
    boundary(-1, |py| {
        assign::assign_array(
            &array(py, dst)?,
            &array(py, src)?.raw(),
            None,
            Casting::Unsafe,
        )?;
        Ok(0)
    })
}
unsafe extern "C" fn copy_any(dst: Object, src: Object) -> c_int {
    boundary(-1, |py| {
        let (dst, src) = (array(py, dst)?, array(py, src)?);
        dst.require_writeable("destination")?;
        unsafe {
            transfer::copy_as_flat(&dst.raw(), &src.raw(), Order::C).or_raise()?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn can_cast_to(a: Object, b: Object) -> u8 {
    boundary(0, |py| {
        Ok(can_cast_types(descr(py, a)?.dtype(), descr(py, b)?.dtype(), Casting::Safe).into())
    })
}
unsafe extern "C" fn object_type(obj: Object, minimum: c_int) -> c_int {
    boundary(-1, |py| {
        let before = TypeNum::from_number(minimum).map(DType::builtin_ref);
        Ok(discover(&object(py, obj)?, before)?.num().number())
    })
}
unsafe extern "C" fn descr_from_object(obj: Object, before: Object) -> Object {
    boundary(null_mut(), |py| {
        let before = (!before.is_null()).then(|| descr(py, before)).transpose()?;
        let dtype = discover(&object(py, obj)?, before.as_ref().map(|dt| dt.dtype()))?;
        Ok(PyDescr::from_dtype(py, &dtype).into_ptr())
    })
}
unsafe extern "C" fn descr_scalar(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(scalar::api::descr_of(&object(py, obj)?)?.into_ptr())
    })
}
unsafe extern "C" fn descr_type_object(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(descr::construct::from_scalar_type(object(py, obj)?.cast::<PyType>()?)?.into_ptr())
    })
}
unsafe extern "C" fn size(obj: Object) -> isize {
    boundary(0, |py| {
        let obj = object(py, obj)?;
        Ok(match obj.cast::<PyArray>() {
            Ok(a) => a.size() as isize,
            Err(_) => 0,
        })
    })
}
unsafe extern "C" fn scalar_from_memory(data: *const u8, dt: Object, base: Object) -> Object {
    boundary(null_mut(), |py| {
        let dt = descr(py, dt)?;
        let base = unsafe { Bound::from_borrowed_ptr_or_opt(py, base) };
        Ok(unsafe { scalar::api::from_memory(data, &dt, base.as_ref())? }.into_ptr())
    })
}
unsafe extern "C" fn from_scalar(obj: Object, dt: Object) -> Object {
    boundary(null_mut(), |py| {
        let dt = (!dt.is_null()).then(|| take_descr(py, dt)).transpose()?;
        Ok(ctors::from_scalar(&object(py, obj)?, dt.as_ref().map(|dt| dt.dtype()))?.into_ptr())
    })
}
unsafe extern "C" fn scalar_as_ctype(obj: Object, out: *mut u8) {
    boundary((), |py| {
        let obj = object(py, obj)?;
        let dt = scalar::api::value_descr(&obj)?;
        if dt.dtype().num().is_flexible() {
            unsafe {
                out.cast::<*mut u8>()
                    .write_unaligned(scalar::api::data_of(&obj)?);
            }
        } else {
            unsafe {
                scalar::api::write_value(&obj, out)?;
            }
        }
        Ok(())
    })
}
/// Scalar casts read the value in the descriptor's storage, bypassing
/// Python conversion. For instance a datetime can become a Python datetime
/// in setitem, while its raw value casts to an integer count in its unit.
unsafe fn cast_scalar_value(
    obj: &Obj<'_>,
    source: Option<&DType>,
    out: *mut u8,
    dest: &DType,
) -> PyResult<c_int> {
    let actual = scalar::api::value_descr(obj)?;
    let source = source.unwrap_or_else(|| actual.dtype());
    if source.num() != actual.dtype().num() || source.itemsize() > actual.dtype().itemsize() {
        return Err(PyTypeError::new_err("incompatible scalar descriptor"));
    }
    if out.is_null() {
        return Err(null_error());
    }
    let data = scalar::api::data_of(obj)?;
    // SAFETY: obj keeps the checked source storage alive. Both public C
    // functions require writable storage for one destination element.
    unsafe { transfer::cast_element(source, data, dest, out) }.or_raise()?;
    Ok(0)
}

unsafe extern "C" fn cast_scalar(obj: Object, out: *mut u8, dt: Object) -> c_int {
    boundary(-1, |py| {
        let dest = descr(py, dt)?;
        // SAFETY: the caller supplies storage for one element of dt.
        unsafe { cast_scalar_value(&object(py, obj)?, None, out, dest.dtype()) }
    })
}
unsafe extern "C" fn cast_direct(obj: Object, src: Object, out: *mut u8, id: c_int) -> c_int {
    boundary(-1, |py| {
        let source = descr(py, src)?;
        let dest = DType::builtin_ref(num(id)?);
        // SAFETY: the caller supplies storage for one element of type id.
        unsafe { cast_scalar_value(&object(py, obj)?, Some(source.dtype()), out, dest) }
    })
}
unsafe extern "C" fn pack(dt: Object, out: *mut u8, obj: Object) -> c_int {
    boundary(-1, |py| {
        unsafe {
            coercion::pack(descr(py, dt)?.dtype(), &object(py, obj)?, out)?;
        }
        Ok(0)
    })
}
unsafe extern "C" fn from_any(
    obj: Object,
    dt: Object,
    min: c_int,
    max: c_int,
    flags: c_int,
    ctx: Object,
) -> Object {
    boundary(null_mut(), |py| {
        convert_any(py, obj, dt, min, max, flags, ctx, false)
    })
}
unsafe extern "C" fn ensure_array(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(ctors::ensure_array(&owned(py, obj)?)?.into_ptr())
    })
}
unsafe extern "C" fn ensure_any_array(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(ctors::ensure_any_array(&owned(py, obj)?)?.into_ptr())
    })
}
unsafe extern "C" fn return_array(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        if obj.is_null() {
            return Ok(null_mut());
        }
        let obj = owned(py, obj)?;
        Ok(match obj.cast_into::<PyArray>() {
            Ok(a) => scalar::api::unwrap_0d(a)?.into_ptr(),
            Err(err) => err.into_inner().into_ptr(),
        })
    })
}
unsafe extern "C" fn byteswap(obj: Object, inplace: u8) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, obj)?
            .call_method1("byteswap", (inplace != 0,))?
            .into_ptr())
    })
}
unsafe extern "C" fn copy_object(dst: Object, src: Object) -> c_int {
    boundary(-1, |py| {
        assign::copy_object(&array(py, dst)?, &object(py, src)?)?;
        Ok(0)
    })
}
unsafe extern "C" fn new_copy(obj: Object, layout: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(ctors::new_copy(&array(py, obj)?, order(layout)?)?.into_ptr())
    })
}
unsafe extern "C" fn to_list(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, obj)?.call_method0("tolist")?.into_ptr())
    })
}
unsafe extern "C" fn to_bytes(obj: Object, layout: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(convert::bytes_of(&array(py, obj)?, order(layout)?)?.into_ptr())
    })
}
unsafe extern "C" fn update_flags(obj: Object, flags: c_int) {
    boundary((), |py| {
        let arr = array(py, obj)?;
        let mut raw = arr.raw();
        raw.update_flags();
        let mask = ArrayFlags(flags)
            & (ArrayFlags::C_CONTIGUOUS | ArrayFlags::F_CONTIGUOUS | ArrayFlags::ALIGNED);
        unsafe {
            (*arr.as_array_ptr()).flags = (arr.flags().without(mask) | (raw.flags & mask)).0;
        }
        Ok(())
    })
}
unsafe extern "C" fn new_array(
    ty: Object,
    nd: c_int,
    dims: *const isize,
    id: c_int,
    strides: *const isize,
    data: *mut u8,
    itemsize: c_int,
    flags: c_int,
    obj: Object,
) -> Object {
    boundary(null_mut(), |py| {
        if ty.is_null() {
            return Err(PyValueError::new_err("subtype is NULL in PyArray_New"));
        }
        let Some(mut dt) = descriptor_for_id(py, id)? else {
            return Ok(null_mut());
        };
        if dt.dtype().looks_unsized() {
            if itemsize < 1 {
                return Err(PyValueError::new_err("data type must provide an itemsize"));
            }
            dt = PyDescr::from_dtype(py, &dt.dtype().with_itemsize(itemsize as usize));
        }
        Ok(create(py, ty, dt, nd, dims, strides, data, flags, obj)?.into_ptr())
    })
}
unsafe extern "C" fn new_from_descr(
    ty: Object,
    dt: Object,
    nd: c_int,
    dims: *const isize,
    strides: *const isize,
    data: *mut u8,
    flags: c_int,
    obj: Object,
) -> Object {
    boundary(null_mut(), |py| {
        if dt.is_null() {
            return Err(PyValueError::new_err(
                "descr is NULL in PyArray_NewFromDescr",
            ));
        }
        let dt = take_descr(py, dt)?;
        if ty.is_null() {
            return Err(PyValueError::new_err(
                "subtype is NULL in PyArray_NewFromDescr",
            ));
        }
        Ok(create(py, ty, dt, nd, dims, strides, data, flags, obj)?.into_ptr())
    })
}

fn copy_descriptor(dt: &Descr<'_>) -> PyResult<Object> {
    if !dt.dtype().num().is_legacy() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "cannot use `PyArray_DescrNew` on new style DTypes.",
        ));
    }
    Ok(PyDescr::copy_for_c(dt.py(), dt.dtype()).into_ptr())
}

unsafe extern "C" fn descr_new(obj: Object) -> Object {
    boundary(null_mut(), |py| copy_descriptor(&descr(py, obj)?))
}
unsafe extern "C" fn new_descr_type(id: c_int) -> Object {
    boundary(null_mut(), |py| {
        let Some(dt) = descriptor_for_id(py, id)? else {
            return Ok(null_mut());
        };
        copy_descriptor(&dt)
    })
}
unsafe extern "C" fn priority(obj: Object, default: f64) -> f64 {
    boundary(default, |py| {
        Ok(object(py, obj)?
            .getattr("__array_priority__")
            .and_then(|v| v.extract::<f64>())
            .unwrap_or(default))
    })
}
unsafe extern "C" fn iter_new(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(iter::flatiter::new(&array(py, obj)?)?.into_ptr())
    })
}
unsafe extern "C" fn to_int(obj: Object) -> c_int {
    boundary(-1, |py| c_int_arg(&object(py, obj)?))
}
unsafe extern "C" fn to_intp(obj: Object) -> isize {
    boundary(-1, |py| int_arg(&object(py, obj)?))
}
unsafe extern "C" fn fill(obj: Object, value: Object) -> c_int {
    boundary(-1, |py| {
        array(py, obj)?.call_method1("fill", (object(py, value)?,))?;
        Ok(0)
    })
}
unsafe extern "C" fn check_from_any(
    obj: Object,
    dt: Object,
    min: c_int,
    max: c_int,
    flags: c_int,
    ctx: Object,
) -> Object {
    boundary(null_mut(), |py| {
        convert_any(py, obj, dt, min, max, flags, ctx, true)
    })
}
unsafe extern "C" fn from_array(obj: Object, dt: Object, flags: c_int) -> Object {
    boundary(null_mut(), |py| {
        let dt = (!dt.is_null()).then(|| take_descr(py, dt)).transpose()?;
        Ok(ctors::from_array(
            &array(py, obj)?,
            dt.as_ref().map(|dt| dt.dtype()),
            requirements(flags),
        )?
        .into_ptr())
    })
}
unsafe extern "C" fn element_strides(obj: Object) -> c_int {
    boundary(0, |py| {
        let obj = object(py, obj)?;
        let Ok(a) = obj.cast::<PyArray>() else {
            return Ok(0);
        };
        let n = a.itemsize() as isize;
        Ok((n == 0 || a.strides().iter().all(|s| s % n == 0)).into())
    })
}
unsafe extern "C" fn transpose(obj: Object, axes: *const Dimensions) -> Object {
    boundary(null_mut(), |py| {
        let axes = (!axes.is_null())
            .then(|| unsafe { Dimensions::get(axes) })
            .transpose()?;
        Ok(shapes::transposed(&array(py, obj)?, axes)?.into_ptr())
    })
}
unsafe extern "C" fn reshape(obj: Object, dims: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(shapes::reshape_to_object(&array(py, obj)?, &object(py, dims)?)?.into_ptr())
    })
}
unsafe extern "C" fn newshape(obj: Object, dims: *const Dimensions, layout: c_int) -> Object {
    boundary(null_mut(), |py| {
        let dims = unsafe { Dimensions::get(dims)? };
        Ok(
            shapes::reshape_with(&array(py, obj)?, dims, order(layout)?, CopyMode::IfNeeded)?
                .into_ptr(),
        )
    })
}
unsafe extern "C" fn squeeze(obj: Object) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, obj)?.call_method0("squeeze")?.into_ptr())
    })
}
unsafe extern "C" fn view(obj: Object, dt: Object, ty: Object) -> Object {
    boundary(null_mut(), |py| {
        let dt = (!dt.is_null()).then(|| take_descr(py, dt)).transpose()?;
        let ty = (!ty.is_null())
            .then(|| object(py, ty)?.cast_into::<PyType>().map_err(PyErr::from))
            .transpose()?;
        let arr = array(py, obj)?;
        Ok(match dt {
            Some(dt) => convert::view_with_dtype(&arr, &dt, ty.as_ref())?,
            None => ctors::view_as(&arr, ty.as_ref())?,
        }
        .into_ptr())
    })
}
unsafe extern "C" fn swapaxes(obj: Object, a: c_int, b: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, obj)?.call_method1("swapaxes", (a, b))?.into_ptr())
    })
}
unsafe extern "C" fn flatten(obj: Object, layout: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(shapes::flattened(&array(py, obj)?, order(layout)?)?.into_ptr())
    })
}
unsafe extern "C" fn ravel(obj: Object, layout: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(shapes::raveled(&array(py, obj)?, order(layout)?)?.into_ptr())
    })
}
unsafe extern "C" fn converter(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| {
        // SAFETY: the converter receives a writable output slot, which is
        // set to NULL when the conversion fails.
        unsafe { out.write(null_mut()) };
        let obj = object(py, obj)?;
        // PyArray_Converter preserves existing arrays, including subclasses
        // and non-contiguous views. For other inputs PyArray_FROM_OF asks
        // for writable, aligned storage in C order.
        let result = match obj.cast::<PyArray>() {
            Ok(a) => a.clone(),
            Err(_) => ctors::check_from_any(
                &obj,
                &ctors::Wanted::ANYTHING,
                0,
                rustynumpy_core::dims::MAXDIMS,
                ArrayFlags::CARRAY.into(),
            )?,
        };
        // SAFETY: on success the converter returns a new reference.
        unsafe {
            out.write(result.into_ptr());
        }
        Ok(1)
    })
}
unsafe extern "C" fn intp_sequence(obj: Object, out: *mut isize, max: c_int) -> c_int {
    use crate::support::convert::{dimension, sequence_items, single_dimension};
    boundary(-1, |py| {
        let obj = object(py, obj)?;
        let capacity = max.max(0) as usize;
        if let Some(items) = sequence_items(&obj) {
            // The return value counts the whole sequence. Only convert the
            // prefix that fits, even when the sequence exceeds MAXDIMS.
            let n = items.len();
            for i in 0..n.min(capacity) {
                // A preceding __index__ may have changed the original list.
                let item = items.get(i).ok_or_else(|| {
                    pyo3::exceptions::PyIndexError::new_err("list index out of range")
                })?;
                let value = dimension(&item)?;
                // SAFETY: the caller provides space for max values.
                unsafe { out.add(i).write(value) };
            }
            Ok(n as c_int)
        } else {
            let value = single_dimension(&obj)?;
            if capacity > 0 {
                // SAFETY: the first element fits.
                unsafe { out.write(value) };
            }
            Ok(1)
        }
    })
}
unsafe extern "C" fn descr_converter(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| convert_descr(py, obj, out, false, false))
}
unsafe extern "C" fn descr_converter2(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| convert_descr(py, obj, out, false, true))
}
unsafe extern "C" fn equiv_types(a: Object, b: Object) -> u8 {
    boundary(0, |py| {
        Ok(descr(py, a)?.dtype().equiv(descr(py, b)?.dtype()).into())
    })
}
unsafe extern "C" fn zeros(nd: c_int, dims: *const isize, dt: Object, f: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(allocate(py, nd, dims, dt, f, true)?.into_ptr())
    })
}
unsafe extern "C" fn empty(nd: c_int, dims: *const isize, dt: Object, f: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(allocate(py, nd, dims, dt, f, false)?.into_ptr())
    })
}
unsafe extern "C" fn equiv_nums(a: c_int, b: c_int) -> u8 {
    boundary(0, |_py| {
        Ok(DType::builtin_ref(num(a)?)
            .equiv(DType::builtin_ref(num(b)?))
            .into())
    })
}
unsafe extern "C" fn int_tuple(n: c_int, ptr: *const isize) -> Object {
    boundary(null_mut(), |py| {
        Ok(PyTuple::new(py, unsafe { slice(ptr, n.max(0) as usize) })?.into_ptr())
    })
}
unsafe extern "C" fn broadcast_to(obj: Object, dims: *const isize, n: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(iter::flatiter::broadcast(&array(py, obj)?, unsafe { shape(dims, n)? })?.into_ptr())
    })
}
unsafe extern "C" fn align_converter(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| convert_descr(py, obj, out, true, false))
}
unsafe extern "C" fn align_converter2(obj: Object, out: *mut Object) -> c_int {
    boundary(0, |py| convert_descr(py, obj, out, true, true))
}
unsafe extern "C" fn promote_types(a: Object, b: Object) -> Object {
    boundary(null_mut(), |py| {
        let dtype =
            dtype::promote_types(descr(py, a)?.dtype(), descr(py, b)?.dtype()).or_raise()?;
        Ok(PyDescr::from_dtype(py, &dtype).into_ptr())
    })
}
unsafe extern "C" fn can_cast_array(a: Object, b: Object, rule: c_int) -> u8 {
    boundary(0, |py| {
        Ok(can_cast_types(array(py, a)?.dtype(), descr(py, b)?.dtype(), casting(rule)?).into())
    })
}
unsafe extern "C" fn can_cast_type(a: Object, b: Object, rule: c_int) -> u8 {
    boundary(0, |py| {
        Ok(can_cast_types(descr(py, a)?.dtype(), descr(py, b)?.dtype(), casting(rule)?).into())
    })
}
unsafe extern "C" fn new_like(a: Object, layout: c_int, dt: Object, subok: c_int) -> Object {
    boundary(null_mut(), |py| {
        let dt = (!dt.is_null()).then(|| take_descr(py, dt)).transpose()?;
        Ok(ctors::new_like(
            &array(py, a)?,
            order(layout)?,
            dt.as_ref().map(|dt| dt.dtype()),
            None,
            subok != 0,
        )?
        .into_ptr())
    })
}
unsafe extern "C" fn set_base(a: Object, base: Object) -> c_int {
    boundary(-1, |py| {
        if base.is_null() {
            return Err(PyValueError::new_err(
                "Cannot set the NumPy array 'base' dependency to NULL after initialization",
            ));
        }
        let base = owned(py, base)?;
        array::set_base_object(&array(py, a)?, base)?;
        Ok(0)
    })
}
unsafe extern "C" fn writeable(a: Object, name: *const c_char) -> c_int {
    boundary(-1, |py| {
        array(py, a)?.require_writeable(&text(name)?)?;
        Ok(0)
    })
}
unsafe extern "C" fn resolve_writeback(a: Object) -> c_int {
    // An optional output can be absent. In that case there is no copy to
    // resolve. This also preserves any error already set by the caller.
    if a.is_null() {
        return 0;
    }
    boundary(-1, |py| {
        Ok(array_object::resolve_writeback(&array(py, a)?)?.into())
    })
}
unsafe extern "C" fn writeback_base(a: Object, base: Object) -> c_int {
    boundary(-1, |py| {
        if base.is_null() {
            return Err(PyValueError::new_err(
                "Cannot WRITEBACKIFCOPY to NULL array",
            ));
        }
        let base = owned(py, base)?.cast_into::<PyArray>()?;
        array_object::set_writeback_base(&array(py, a)?, &base)?;
        Ok(0)
    })
}
unsafe extern "C" fn set_handler(value: Object) -> Object {
    boundary(null_mut(), |py| {
        let next = (!value.is_null()).then(|| object(py, value)).transpose()?;
        Ok(array::memory::set_handler(py, next.as_ref())?.into_ptr())
    })
}

unsafe extern "C" fn handler() -> Object {
    boundary(null_mut(), |py| {
        Ok(array::memory::current_handler(py)?.into_ptr())
    })
}

extern "C" fn valid_type(id: c_int) -> c_int {
    type_number_or_letter(id).is_some().into()
}

// These functions are also called without the GIL. Their buffers are
// supplied by C callers and must be valid for n entries.
unsafe extern "C" fn multiply(p: *const isize, n: c_int) -> isize {
    unsafe { slice(p, n.max(0) as usize) }
        .iter()
        .copied()
        .fold(1, isize::wrapping_mul)
}
unsafe extern "C" fn multiply_int(p: *const c_int, n: c_int) -> c_int {
    unsafe { slice(p, n.max(0) as usize) }
        .iter()
        .copied()
        .fold(1, c_int::wrapping_mul)
}
unsafe extern "C" fn overflow_multiply(p: *const isize, n: c_int) -> isize {
    unsafe { slice(p, n.max(0) as usize) }
        .iter()
        .copied()
        .try_fold(1, isize::checked_mul)
        .unwrap_or(-1)
}
unsafe extern "C" fn compare_lists(a: *const isize, b: *const isize, n: c_int) -> c_int {
    let n = n.max(0) as usize;
    unsafe { (slice(a, n) == slice(b, n)).into() }
}
unsafe extern "C" fn ptr_at(obj: *const array::ArrayObject, indices: *const isize) -> *mut u8 {
    // SAFETY: an ndarray and nd valid coordinates.
    unsafe {
        let mut p = (*obj).data;
        for i in 0..(*obj).nd as usize {
            p = p.wrapping_offset((*indices.add(i)).wrapping_mul(*(*obj).strides.add(i)));
        }
        p
    }
}
unsafe extern "C" fn all_but_axis(obj: Object, axis: *mut c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(iter::flatiter::all_but_axis(&array(py, obj)?, unsafe { &mut *axis })?.into_ptr())
    })
}
unsafe extern "C" fn repeat(obj: Object, times: Object, axis: c_int) -> Object {
    boundary(null_mut(), |py| {
        Ok(array(py, obj)?
            .call_method1("repeat", (object(py, times)?, ravel_axis(axis)))?
            .into_ptr())
    })
}
unsafe extern "C" fn concatenate(seq: Object, axis: c_int) -> Object {
    boundary(null_mut(), |py| {
        let args = [
            object(py, seq)?,
            ravel_axis(axis).into_pyobject(py)?.into_any(),
        ];
        Ok(array::concatenate::concatenate(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn dimensions(obj: Object, out: *mut Dimensions) -> c_int {
    boundary(0, |py| {
        unsafe {
            out.write(Dimensions {
                ptr: null_mut(),
                len: 0,
            });
        }
        let dims = crate::support::convert::shape_arg(&object(py, obj)?)?;
        if !dims.is_empty() {
            // PyDimMem_FREE in the public headers calls PyMem_RawFree.
            unsafe {
                let ptr = ffi::PyMem_RawMalloc(std::mem::size_of_val(&dims[..])).cast::<isize>();
                if ptr.is_null() {
                    return Err(pyo3::exceptions::PyMemoryError::new_err(()));
                }
                ptr.copy_from_nonoverlapping(dims.as_ptr(), dims.len());
                out.write(Dimensions {
                    ptr,
                    len: dims.len() as i32,
                });
            }
        }
        Ok(1)
    })
}
unsafe extern "C" fn axis(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        let value = if obj.is_null() || object(py, obj)?.is_none() {
            c_int::MIN
        } else {
            // The NumPy converter stores -1 even if conversion fails.
            unsafe { out.write(-1) };
            crate::support::convert::c_int_arg_or(
                &object(py, obj)?,
                "an integer is required for the axis",
            )?
        };
        unsafe {
            out.write(value);
        }
        Ok(1)
    })
}
unsafe extern "C" fn boolean(obj: Object, out: *mut u8) -> c_int {
    boundary(0, |py| {
        let value = object(py, obj)?.is_truthy()?;
        unsafe {
            out.write(value.into());
        }
        Ok(1)
    })
}
unsafe extern "C" fn order_converter(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        let obj = object(py, obj)?;
        if !obj.is_none() {
            let value = crate::support::convert::order_arg(Some(&obj), Order::C)?;
            unsafe {
                out.write(value as c_int);
            }
        }
        Ok(1)
    })
}
unsafe extern "C" fn arange(start: f64, stop: f64, step: f64, id: c_int) -> Object {
    boundary(null_mut(), |py| {
        let args = [
            start.into_pyobject(py)?.into_any(),
            stop.into_pyobject(py)?.into_any(),
            step.into_pyobject(py)?.into_any(),
            PyDescr::builtin(py, num(id)?).into_any(),
        ];
        Ok(array::creation::arange(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn arange_obj(start: Object, stop: Object, step: Object, dt: Object) -> Object {
    boundary(null_mut(), |py| {
        let value = |p: Object| {
            if p.is_null() {
                Ok(py.None().into_bound(py))
            } else {
                object(py, p)
            }
        };
        let args = [object(py, start)?, value(stop)?, value(step)?, value(dt)?];
        Ok(array::creation::arange(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}
unsafe extern "C" fn casting_converter(obj: Object, out: *mut c_int) -> c_int {
    boundary(0, |py| {
        let value =
            crate::support::convert::casting_arg(Some(&object(py, obj)?), Casting::SameKind)?;
        unsafe {
            out.write(value as c_int);
        }
        Ok(1)
    })
}
unsafe extern "C" fn result_type(
    n: isize,
    arrays: *const Object,
    m: isize,
    dtypes: *const Object,
) -> Object {
    boundary(null_mut(), |py| {
        let mut args = Vec::new();
        for &ptr in unsafe { slice(arrays, n.max(0) as usize) }
            .iter()
            .chain(unsafe { slice(dtypes, m.max(0) as usize) })
        {
            args.push(object(py, ptr)?);
        }
        Ok(crate::casting::result_type(py, &Args::from_slice(py, &args))?.into_ptr())
    })
}

unsafe extern "C" fn multi_iter(n: c_int, mut args: ...) -> Object {
    boundary(null_mut(), |py| {
        let n = iter::broadcast::count(n, 0)?;
        let mut objects = Vec::with_capacity(n);
        for _ in 0..n {
            // SAFETY: the caller supplies n PyObject * arguments.
            objects.push(object(py, unsafe { args.next_arg::<Object>() })?);
        }
        Ok(iter::broadcast::from_objects(py, &objects)?.into_ptr())
    })
}

unsafe extern "C" fn multi_from(
    items: *const Object,
    n: c_int,
    nadd: c_int,
    mut args: ...
) -> Object {
    boundary(null_mut(), |py| {
        let total = iter::broadcast::count(n, nadd)?;
        let mut objects = Vec::with_capacity(total);
        // SAFETY: n array entries, followed by nadd variadic PyObject * arguments.
        for &item in unsafe { slice(items, n as usize) } {
            objects.push(object(py, item)?);
        }
        for _ in 0..nadd {
            objects.push(object(py, unsafe { args.next_arg::<Object>() })?);
        }
        Ok(iter::broadcast::from_objects(py, &objects)?.into_ptr())
    })
}

unsafe extern "C" fn broadcast(obj: Object) -> c_int {
    boundary(-1, |py| {
        iter::broadcast::rebroadcast(&object(py, obj)?)?;
        Ok(0)
    })
}

unsafe extern "C" fn remove_smallest(obj: Object) -> c_int {
    boundary(-1, |py| {
        Ok(iter::broadcast::remove_smallest(&object(py, obj)?))
    })
}
