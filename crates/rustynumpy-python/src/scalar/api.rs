//! Conversions between scalars, elements and 0-d arrays (`scalarapi.c`).

use super::*;
use crate::array::element;
use crate::support::to_pyerr;
use rustynumpy_core::dtype::{Detail, LONG_IS_64};
use rustynumpy_core::{refs, transfer};
use std::ptr::copy_nonoverlapping;

/// Creates the array scalar for an element in memory (`PyArray_Scalar`).
///
/// Structured `void` scalars become views of `base` when one is given; all other
/// scalars copy the element. Object elements are returned as they are.
///
/// # Safety
/// `data` must point to a valid element. If `base` is given it must keep `data`
/// alive.
pub unsafe fn from_memory<'py>(
    data: *const u8,
    descr: &Descr<'py>,
    base: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = descr.py();
    let dtype = descr.dtype();
    let num = dtype.num();
    match num {
        // SAFETY: a bool element is one byte.
        TypeNum::Bool => return Ok(types::bool_singleton(py, unsafe { *data } != 0)),
        // SAFETY: guaranteed by the caller.
        TypeNum::Object | TypeNum::VString | TypeNum::User(_) => {
            return unsafe { element::getitem(py, dtype, data) };
        }
        // SAFETY: guaranteed by the caller.
        TypeNum::Unicode => return unsafe { new_str(descr, data) },
        // SAFETY: guaranteed by the caller.
        TypeNum::String => return unsafe { new_bytes(descr, data) },
        // SAFETY: guaranteed by the caller.
        TypeNum::Void => return unsafe { new_void(descr, data, base) },
        _ => {}
    }
    // SAFETY: the scalar's value has the element's native representation.
    unsafe {
        let ty = descr.typeobj().as_type_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        let obj = Bound::from_owned_ptr_or_err(py, ptr)?;
        if let Some(meta) = dtype.datetime_meta() {
            (*ptr.cast::<DatetimeScalarObject>()).obmeta = meta;
        }
        let value = value_ptr(ptr, num);
        if dtype.is_swapped() {
            transfer::cast_element(dtype, data, &dtype.to_native(), value).map_err(to_pyerr)?;
        } else {
            // One of the sizes of numbers, for which this is a load and a store.
            match dtype.itemsize() {
                8 => copy_nonoverlapping(data, value, 8),
                4 => copy_nonoverlapping(data, value, 4),
                size => copy_nonoverlapping(data, value, size),
            }
        }
        Ok(obj)
    }
}

unsafe fn new_str<'py>(descr: &Descr<'py>, data: *const u8) -> PyResult<Obj<'py>> {
    let py = descr.py();
    // SAFETY: a valid element; `str.__new__` makes the subclass instance.
    unsafe {
        let text = element::getitem(py, descr.dtype(), data)?;
        let ty = descr.typeobj().as_type_ptr();
        let args = PyTuple::new(py, [text])?;
        let new = (*ty).tp_new.expect("str has tp_new");
        Bound::from_owned_ptr_or_err(py, new(ty, args.as_ptr(), std::ptr::null_mut()))
    }
}

unsafe fn new_bytes<'py>(descr: &Descr<'py>, data: *const u8) -> PyResult<Obj<'py>> {
    // SAFETY: a valid element of `itemsize` bytes; a bytes object of `n` items
    // has room for `n` bytes and a terminator, which `tp_alloc` zeroed.
    unsafe {
        let bytes = std::slice::from_raw_parts(data, descr.dtype().itemsize());
        let n = bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1);
        let ty = descr.typeobj().as_type_ptr();
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, n as isize);
        let obj = Bound::from_owned_ptr_or_err(descr.py(), ptr)?;
        copy_nonoverlapping(data, ffi::PyBytes_AsString(ptr).cast(), n);
        Ok(obj)
    }
}

unsafe fn new_void<'py>(
    descr: &Descr<'py>,
    data: *const u8,
    base: Option<&Obj<'py>>,
) -> PyResult<Obj<'py>> {
    let py = descr.py();
    let dtype = descr.dtype();
    if matches!(dtype.detail(), Detail::Subarray { .. })
        || matches!(dtype.detail(), Detail::Plain) && dtype.has_refs()
    {
        // SAFETY: guaranteed by the caller.
        return unsafe { element::getitem(py, dtype, data) };
    }
    // SAFETY: the type has the layout of `void`. Every field is set before the object
    // is used. An owned copy gets its own references.
    unsafe {
        let ty = descr.typeobj().as_type_ptr();
        // C code can make a dtype with any type at all. In NumPy its scalars end up in
        // memory that is too small for them.
        if ffi::PyType_IsSubtype(ty, super::type_for(TypeNum::Void)) == 0 {
            return Err(pyo3::exceptions::PyTypeError::new_err(format!(
                "{} cannot be the type of a structured scalar because it does not derive from \
                 `np.void`",
                descr.typeobj().repr()?.to_string_lossy()
            )));
        }
        let ptr = ((*ty).tp_alloc.expect("types have tp_alloc"))(ty, 0);
        let obj = Bound::from_owned_ptr_or_err(py, ptr)?;
        let void = ptr.cast::<VoidScalarObject>();
        (*void).obval = std::ptr::null_mut();
        (*void).base = std::ptr::null_mut();
        (*void).buffer_info = std::ptr::null_mut();
        descr.note_use();
        (*void).descr = descr.clone().into_ptr();
        (*void).ob_base.ob_size = dtype.itemsize() as isize;
        let owned = ArrayFlags::CARRAY | ArrayFlags::F_CONTIGUOUS | ArrayFlags::OWNDATA;
        (*void).flags = owned.0;
        if let (Some(base), true) = (base, dtype.has_fields()) {
            let flags = base.cast::<PyArray>().map_or(owned, |a| a.flags());
            (*void).flags = flags.without(ArrayFlags::OWNDATA).0;
            (*void).base = Pinned::new(base).into_ptr();
            (*void).obval = data.cast_mut();
            return Ok(obj);
        }
        if dtype.itemsize() > 0 {
            let copy = libc::malloc(dtype.itemsize()).cast::<u8>();
            if copy.is_null() {
                return Err(pyo3::exceptions::PyMemoryError::new_err(()));
            }
            copy_nonoverlapping(data, copy, dtype.itemsize());
            refs::adopt_copy(dtype, copy);
            (*void).obval = copy;
        }
        Ok(obj)
    }
}

/// The type number of the dtype of an array scalar. Unlike for [`typenum_of`], it is the first
/// base that counts for a subclass: with a mixin class before the scalar type it is an object
/// like any other.
pub fn dtype_num(obj: &Obj<'_>) -> PyResult<TypeNum> {
    let ty = obj.get_type();
    match exact_typenum(ty.as_type_ptr()) {
        Some(num) => Ok(num),
        None => Ok(crate::descr::construct::from_scalar_type(&ty)?
            .dtype()
            .num()),
    }
}

/// The dtype of an array scalar (`PyArray_DescrFromScalar`), see [`dtype_num`].
pub fn descr_of<'py>(obj: &Obj<'py>) -> PyResult<Descr<'py>> {
    // SAFETY: only types that derive from those with a layout of their own have their numbers.
    unsafe { descr_with_num(obj, dtype_num(obj)?) }
}

/// The dtype of the value that an array scalar holds, whatever [`descr_of`] says.
///
/// NumPy always asks for the latter. It crashes when a mixin class makes it copy the value of a
/// scalar as if it was a reference to an object.
pub fn value_descr<'py>(obj: &Obj<'py>) -> PyResult<Descr<'py>> {
    let num = typenum_of(obj)
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("expected an array scalar"))?;
    // SAFETY: an instance of the scalar type with this number.
    unsafe { descr_with_num(obj, num) }
}

/// The dtype of an array scalar if its type number is known.
///
/// # Safety
/// The object must have the layout of the scalar type if that is flexible or has a unit.
unsafe fn descr_with_num<'py>(obj: &Obj<'py>, num: TypeNum) -> PyResult<Descr<'py>> {
    let py = obj.py();
    // SAFETY: guaranteed by the caller.
    unsafe {
        let dtype = match num {
            TypeNum::Void => {
                let descr = (*obj.as_ptr().cast::<VoidScalarObject>()).descr;
                return Ok(Bound::from_borrowed_ptr(py, descr).cast_into_unchecked());
            }
            TypeNum::Datetime => {
                DType::datetime64((*obj.as_ptr().cast::<DatetimeScalarObject>()).obmeta)
            }
            TypeNum::Timedelta => {
                DType::timedelta64((*obj.as_ptr().cast::<DatetimeScalarObject>()).obmeta)
            }
            TypeNum::String => DType::bytes(ffi::PyBytes_Size(obj.as_ptr()) as usize),
            TypeNum::Unicode => DType::unicode(ffi::PyUnicode_GetLength(obj.as_ptr()) as usize),
            _ => DType::builtin(num),
        };
        Ok(PyDescr::from_dtype(py, &dtype))
    }
}

/// Stores the value of an array scalar into an element of its own dtype
/// (`PyArray_ScalarAsCtype`, but for every type).
///
/// # Safety
/// `dst` must be a writable, valid or zeroed element of `value_descr(obj)`'s dtype.
pub unsafe fn write_value(obj: &Obj<'_>, dst: *mut u8) -> PyResult<()> {
    let descr = value_descr(obj)?;
    let dtype = descr.dtype();
    match dtype.num() {
        // Subclasses of `str_` can have a `__str__` that returns another text.
        // SAFETY: guaranteed by the caller.
        TypeNum::Unicode => unsafe { element::write_text(dtype, obj.clone(), dst) },
        // SAFETY: guaranteed by the caller.
        TypeNum::Object | TypeNum::User(_) => unsafe { element::setitem(dtype, obj, dst) },
        num => {
            // SAFETY: the scalar's value is a valid native element.
            unsafe { transfer::copy_element(dtype, value_ptr(obj.as_ptr(), num), dst) };
            Ok(())
        }
    }
}

/// `arr[()]`: 0-d arrays become scalars, other arrays are returned unchanged
/// (`PyArray_Return`).
pub fn unwrap_0d<'py>(array: Arr<'py>) -> PyResult<Obj<'py>> {
    if array.ndim() != 0 {
        return Ok(array.into_any());
    }
    // SAFETY: a 0-d array has exactly one element, which `array` keeps alive.
    unsafe { from_memory(array.data(), array.descr(), Some(array.as_any())) }
}

/// Whether an object is a `void` scalar that shares its memory with an array.
pub fn is_void_view(obj: &Obj<'_>) -> bool {
    typenum_of(obj) == Some(TypeNum::Void)
        // SAFETY: the type number determines the layout.
        && !ArrayFlags(unsafe { (*obj.as_ptr().cast::<VoidScalarObject>()).flags } as _).contains(ArrayFlags::OWNDATA)
}

/// A 0-d array that shares the memory of a `void` scalar.
pub fn view_void<'py>(obj: &Obj<'py>) -> PyResult<Arr<'py>> {
    debug_assert_eq!(typenum_of(obj), Some(TypeNum::Void));
    let descr = descr_of(obj)?;
    let scalar = obj.as_ptr().cast::<VoidScalarObject>();
    // SAFETY: the type number determines the layout; the scalar keeps its
    // memory alive.
    unsafe {
        let memory = crate::array::ctors::Memory {
            data: (*scalar).obval.cast(),
            strides: None,
            flags: ArrayFlags((*scalar).flags as _),
            base: Some(obj.clone()),
            subtype: None,
            finalize: None,
        };
        crate::array::ctors::view_memory(&descr, &[], memory)
    }
}

/// Address of the value of any scalar. For `str_` this is a UCS4 copy of the
/// text that the scalar keeps from then on (`scalar_value`).
pub fn data_of(obj: &Obj<'_>) -> PyResult<*mut u8> {
    let num = typenum_of(obj)
        .ok_or_else(|| pyo3::exceptions::PyTypeError::new_err("expected an array scalar"))?;
    if num != TypeNum::Unicode {
        // SAFETY: the type number belongs to the scalar.
        return Ok(unsafe { value_ptr(obj.as_ptr(), num) });
    }
    let scalar = obj.as_ptr().cast::<UnicodeScalarObject>();
    // SAFETY: the type number determines the layout.
    unsafe {
        if (*scalar).obval.is_null() {
            (*scalar).obval = ffi::PyUnicode_AsUCS4Copy(obj.as_ptr());
            if (*scalar).obval.is_null() {
                return Err(PyErr::fetch(obj.py()));
            }
        }
        Ok((*scalar).obval.cast())
    }
}

/// The value of a numeric scalar converted to Python numeric precision.
#[derive(Clone, Copy, Debug)]
pub enum Number {
    Int(i64),
    UInt(u64),
    Float(f64),
    Complex(f64, f64),
}

/// Reads a scalar of one of the number types, `bool` included.
pub fn number_of(obj: &Obj<'_>, num: TypeNum) -> Option<Number> {
    // SAFETY: the type number determines the layout.
    unsafe {
        Some(match num {
            TypeNum::Bool | TypeNum::UByte => Number::UInt(value::<u8>(obj).into()),
            TypeNum::Byte => Number::Int(value::<i8>(obj).into()),
            TypeNum::Short => Number::Int(value::<i16>(obj).into()),
            TypeNum::UShort => Number::UInt(value::<u16>(obj).into()),
            TypeNum::Int => Number::Int(value::<i32>(obj).into()),
            TypeNum::UInt => Number::UInt(value::<u32>(obj).into()),
            TypeNum::Long if !LONG_IS_64 => Number::Int(value::<i32>(obj).into()),
            TypeNum::ULong if !LONG_IS_64 => Number::UInt(value::<u32>(obj).into()),
            TypeNum::Long | TypeNum::LongLong => Number::Int(value(obj)),
            TypeNum::ULong | TypeNum::ULongLong => Number::UInt(value(obj)),
            TypeNum::Half => Number::Float(value::<rustynumpy_core::math::f16>(obj).to_f64()),
            TypeNum::Float => Number::Float(value::<f32>(obj).into()),
            TypeNum::Double => Number::Float(value(obj)),
            TypeNum::LongDouble => Number::Float(rustynumpy_core::math::fpstatus::suppress(|| {
                rustynumpy_core::math::Float::to_f64(value::<rustynumpy_core::math::LongDouble>(
                    obj,
                ))
            })),
            TypeNum::CFloat => {
                let z = value::<rustynumpy_core::math::c64>(obj);
                Number::Complex(z.re.into(), z.im.into())
            }
            TypeNum::CLongDouble => {
                use rustynumpy_core::math::{CLongDouble, Float, fpstatus};
                let z = value::<CLongDouble>(obj);
                fpstatus::suppress(|| Number::Complex(z.re.to_f64(), z.im.to_f64()))
            }
            TypeNum::CDouble => {
                let z = value::<rustynumpy_core::math::c128>(obj);
                Number::Complex(z.re, z.im)
            }
            _ => return None,
        })
    }
}
