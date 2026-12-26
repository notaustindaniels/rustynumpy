//! DLPack, a protocol by which array libraries share memory (`_core/src/multiarray/dlpack.c`,
//! `_core/src/common/dlpack/dlpack.h`).
//!
//! A tensor travels in a capsule. Whoever takes it out renames the capsule and calls `deleter` when
//! the memory is no longer needed; if nobody does, the capsule calls it.

use std::ffi::{CStr, c_int, c_long, c_void};
use std::ptr;
use std::sync::{Mutex, PoisonError};

use pyo3::exceptions::{PyBufferError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyTuple};
use rustynumpy_core::args::{MAXDIMS, Order};
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::dtype::{DType, TypeNum};

use super::converters::{self, CopyMode};
use super::memory::{Memory, wrong_ndim};
use crate::array::{self, this};
use crate::dtype::{self, DTYPE};
use crate::runtime::args::{any, number, typed};
use crate::runtime::text::lossy;
use crate::runtime::{Args, Object};
use crate::{parse_args, parse_tuple};

const CAPSULE: &CStr = c"dltensor";
const CAPSULE_VERSIONED: &CStr = c"dltensor_versioned";
const USED: &CStr = c"used_dltensor";
const USED_VERSIONED: &CStr = c"used_dltensor_versioned";
/// Capsules that are the base of an array.
const INTERNAL: &CStr = c"numpy_dltensor";
const INTERNAL_VERSIONED: &CStr = c"numpy_dltensor_versioned";

const CPU: c_int = 1;
/// Devices whose memory the CPU can read.
const READABLE: [c_int; 4] = [CPU, 3, 11, 13];

const READ_ONLY: u64 = 1;
const IS_COPIED: u64 = 2;

#[repr(C)]
#[derive(Clone, Copy, PartialEq)]
struct Device {
    kind: c_int,
    id: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct Tensor {
    data: *mut c_void,
    device: Device,
    ndim: i32,
    dtype: DataType,
    shape: *mut i64,
    /// In elements. Null for C order without gaps.
    strides: *mut i64,
    byte_offset: u64,
}

/// `DLManagedTensor`
#[repr(C)]
struct Plain {
    tensor: Tensor,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Plain)>,
}

/// `DLManagedTensorVersioned`
#[repr(C)]
struct Versioned {
    version: [u32; 2],
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    flags: u64,
    tensor: Tensor,
}

/// What the two structures have in common.
trait Managed: Sized {
    const CAPSULE: &'static CStr;
    const USED: &'static CStr;
    const INTERNAL: &'static CStr;

    /// Tell the owner that the tensor is no longer used.
    ///
    /// # Safety
    /// `this` must be a tensor that was not deleted yet.
    unsafe fn delete(this: *mut Self);
}

impl Managed for Plain {
    const CAPSULE: &'static CStr = CAPSULE;
    const USED: &'static CStr = USED;
    const INTERNAL: &'static CStr = INTERNAL;
    unsafe fn delete(this: *mut Self) {
        // SAFETY: passed on. There is no deleter if nothing has to be done.
        unsafe {
            if let Some(deleter) = (*this).deleter {
                deleter(this);
            }
        }
    }
}

impl Managed for Versioned {
    const CAPSULE: &'static CStr = CAPSULE_VERSIONED;
    const USED: &'static CStr = USED_VERSIONED;
    const INTERNAL: &'static CStr = INTERNAL_VERSIONED;
    unsafe fn delete(this: *mut Self) {
        // SAFETY: as above.
        unsafe {
            if let Some(deleter) = (*this).deleter {
                deleter(this);
            }
        }
    }
}

/// The destructor of a capsule for others: the tensor goes away unless somebody took it.
unsafe extern "C" fn drop_capsule<T: Managed>(capsule: *mut ffi::PyObject) {
    // SAFETY: Python passes the capsule, whose name says what is in it.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, T::USED.as_ptr()) == 0 {
            delete_content::<T>(capsule, T::CAPSULE);
        }
    }
}

/// The destructor of the base of an array.
unsafe extern "C" fn drop_internal<T: Managed>(capsule: *mut ffi::PyObject) {
    // SAFETY: as above.
    unsafe { delete_content::<T>(capsule, T::INTERNAL) }
}

/// # Safety
/// A capsule with the name `name` must hold a `T` that was not deleted yet.
unsafe fn delete_content<T: Managed>(capsule: *mut ffi::PyObject, name: &CStr) {
    // SAFETY: passed on.
    unsafe {
        let managed = ffi::PyCapsule_GetPointer(capsule, name.as_ptr());
        if managed.is_null() {
            ffi::PyErr_WriteUnraisable(ptr::null_mut());
        } else {
            T::delete(managed.cast());
        }
    }
}

// ---------------------------------------------------------------------------------------------
// dtypes of other packages

/// The dtypes for pairs `(code, bits)`, and the other way round.
struct Registry {
    imports: Py<PyDict>,
    exports: Py<PyDict>,
}

static REGISTRY: Mutex<Option<Registry>> = Mutex::new(None);

/// The dictionaries for importing and for exporting. They are not locked while Python code runs.
fn registry(py: Python<'_>) -> (Bound<'_, PyDict>, Bound<'_, PyDict>) {
    let mut registry = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner);
    let Registry { imports, exports } = registry.get_or_insert_with(|| Registry {
        imports: PyDict::new(py).unbind(),
        exports: PyDict::new(py).unbind(),
    });
    (imports.bind(py).clone(), exports.bind(py).clone())
}

/// `_register_dlpack_dtype((code, bits), dtype)`
pub fn register_dtype<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    parse_tuple!(args, c"(ll)O!:register_dlpack_dtype",
        code: number(0 as c_long), bits: number(0 as c_long), given: typed(&DTYPE.get(py)?));
    let Some(given) = given else { unreachable!("the argument is required") };
    if !(0..=255).contains(&code) {
        return Err(PyValueError::new_err("register_dlpack_dtype: DLPack code must be in 0..255."));
    }
    let itemsize = dtype::of(&given).map_or(0, DType::itemsize);
    if itemsize > 255 / 8 || itemsize as c_long * 8 != bits {
        return Err(PyValueError::new_err(
            "register_dlpack_dtype: number of bits must match the dtype's elsize and be <=255.",
        ));
    }
    let pair = (code, bits).into_pyobject(py)?;
    let (imports, exports) = registry(py);
    match exports.get_item(&given)? {
        Some(known) if !known.eq(&pair)? => {
            return Err(PyValueError::new_err(
                "register_dlpack_dtype: this NumPy dtype is already exported with a different \
                 DLPack (code, bits).",
            ));
        }
        Some(_) => {}
        None => exports.set_item(&given, &pair)?,
    }
    match imports.get_item(&pair)? {
        Some(known) if !known.is(&given) => Err(PyValueError::new_err(format!(
            "register_dlpack_dtype: the same (code, bits) already maps to a {} which is not \
             identical (it may be equal). The dtype->(code, bits) was, however, established.",
            lossy(&known.repr()?)
        ))),
        known => {
            if known.is_none() {
                imports.set_item(&pair, &given)?;
            }
            Ok(py.None().into_bound(py))
        }
    }
}

/// `_dlpack_registry_replace(imports, exports)`: returns the old dictionaries.
pub fn replace_registry<'py>(slf: &Object<'py>, args: &Object<'py>) -> PyResult<Object<'py>> {
    let py = slf.py();
    let dict = py.get_type::<PyDict>();
    parse_tuple!(args, c"O!O!: _dlpack_registry_replace",
        imports: typed(&dict), exports: typed(&dict));
    let (Some(imports), Some(exports)) = (imports, exports) else {
        unreachable!("the arguments are required")
    };
    let old = registry(py);
    let new = Registry {
        imports: imports.cast_into::<PyDict>()?.unbind(),
        exports: exports.cast_into::<PyDict>()?.unbind(),
    };
    let replaced = REGISTRY.lock().unwrap_or_else(PoisonError::into_inner).replace(new);
    drop(replaced);
    Ok(old.into_pyobject(py)?.into_any())
}

// ---------------------------------------------------------------------------------------------
// export

/// The tensor in a capsule with this name.
fn capsule_content<T: Managed>(capsule: &Object<'_>, name: &CStr) -> Option<*mut T> {
    // SAFETY: a valid object. The name is that of capsules with this structure.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule.as_ptr(), name.as_ptr()) == 0 {
            return None;
        }
        Some(ffi::PyCapsule_GetPointer(capsule.as_ptr(), name.as_ptr()).cast())
    }
}

/// Where the memory of an array lies: on the CPU unless it came from another library
/// (`array_get_dl_device`).
fn device_of(slf: &Object<'_>) -> Device {
    let py = slf.py();
    let mut base = this(slf).base(py);
    while let Some(array) = base.as_ref().filter(|base| array::is_array(base)) {
        base = this(array).base(py);
    }
    // SAFETY: capsules with these names are only made here, and hold a tensor.
    let device = base.and_then(|base| unsafe {
        capsule_content::<Plain>(&base, INTERNAL).map(|managed| (*managed).tensor.device).or_else(
            || {
                capsule_content::<Versioned>(&base, INTERNAL_VERSIONED)
                    .map(|managed| (*managed).tensor.device)
            },
        )
    });
    device.unwrap_or(Device { kind: CPU, id: 0 })
}

/// `device_converter`
fn requested_device(object: &Object<'_>, own: Device) -> PyResult<Device> {
    if object.is_none() {
        return Ok(own);
    }
    if !object.is_instance_of::<PyTuple>() {
        return Err(PyTypeError::new_err("dl_device must be a tuple"));
    }
    parse_tuple!(object, c"ii", kind: number(0 as c_int), id: number(0 as c_int));
    let device = Device { kind, id };
    if device == own || device == (Device { kind: CPU, id: 0 }) {
        return Ok(device);
    }
    Err(PyBufferError::new_err("unsupported device requested"))
}

/// `a.__dlpack_device__()`
pub fn dlpack_device<'py>(slf: &Object<'py>) -> PyResult<Object<'py>> {
    let device = device_of(slf);
    Ok((device.kind, device.id).into_pyobject(slf.py())?.into_any())
}

/// `a.__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)`
pub fn dlpack<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let own = device_of(slf);
    parse_args!(args, "__dlpack__",
        stream: "$stream" ? any,
        max_version: "$max_version" ? any,
        device: "$dl_device" => |object| requested_device(object, own); own,
        copy: "$copy" => converters::copy_mode; CopyMode::IfNeeded,
    );
    let major = match max_version {
        Some(version) if !version.is_none() => {
            let version = version.cast::<PyTuple>().ok().filter(|version| version.len() == 2);
            let Some(version) = version else {
                return Err(PyTypeError::new_err(
                    "max_version must be None or a tuple with two elements.",
                ));
            };
            version.get_item(0)?.extract::<c_long>()?
        }
        _ => 0,
    };
    if stream.is_some_and(|stream| !stream.is_none()) {
        return Err(PyValueError::new_err("NumPy only supports stream=None."));
    }
    let copied = copy == CopyMode::Always;
    let array = match copied {
        true => array::shape::new_copy(slf, Order::K)?,
        false => slf.clone(),
    };
    let handle = this(&array).handle();
    let writeable = handle.flags().contains(ArrayFlags::WRITEABLE);
    if major < 1 && !writeable {
        return Err(PyBufferError::new_err(
            "Cannot export readonly array since signalling readonly is unsupported by DLPack \
             (supported by newer DLPack version).",
        ));
    }
    let (tensor, mut lengths) = describe(&array, &handle, device)?;
    let tensor = Tensor {
        shape: if handle.ndim() == 0 { ptr::null_mut() } else { lengths.shape.as_mut_ptr() },
        strides: if handle.ndim() == 0 { ptr::null_mut() } else { lengths.strides.as_mut_ptr() },
        ..tensor
    };
    if major >= 1 {
        let mut flags = 0;
        if !writeable {
            flags |= READ_ONLY;
        }
        if copied {
            flags |= IS_COPIED;
        }
        let managed = Versioned {
            version: [1, 0],
            context: ptr::null_mut(),
            deleter: Some(drop_exported::<Versioned>),
            flags,
            tensor,
        };
        wrap(managed, lengths, array)
    } else {
        let deleter = Some(drop_exported::<Plain> as _);
        wrap(Plain { tensor, context: ptr::null_mut(), deleter }, lengths, array)
    }
}

/// What the pointers of an exported tensor lead to. The heap memory of the lists does not move.
struct Lengths {
    shape: Vec<i64>,
    strides: Vec<i64>,
}

/// A tensor and all that belongs to it. The tensor comes first, so that its address is that of the
/// whole.
#[repr(C)]
struct Exported<T> {
    managed: T,
    lengths: Lengths,
    array: Py<PyAny>,
}

/// The `deleter` of exported tensors, which any thread can call.
unsafe extern "C" fn drop_exported<T>(managed: *mut T) {
    // SAFETY: called once with the address that `wrap` got from `Box`. After the end of the
    // interpreter there is nobody to give the array back to.
    unsafe {
        if ffi::Py_IsInitialized() == 0 {
            return;
        }
        Python::attach(|_| drop(Box::from_raw(managed.cast::<Exported<T>>())));
    }
}

fn wrap<'py, T: Managed>(
    managed: T,
    lengths: Lengths,
    array: Object<'py>,
) -> PyResult<Object<'py>> {
    let py = array.py();
    let exported = Box::into_raw(Box::new(Exported { managed, lengths, array: array.unbind() }));
    // SAFETY: the capsule takes over the memory, unless it cannot be made.
    unsafe {
        let destructor = Some(drop_capsule::<T> as _);
        let capsule = ffi::PyCapsule_New(exported.cast(), T::CAPSULE.as_ptr(), destructor);
        Bound::from_owned_ptr_or_err(py, capsule).inspect_err(|_| drop(Box::from_raw(exported)))
    }
}

/// `fill_dl_tensor_information`, but the pointers to the lists are missing.
fn describe(array: &Object<'_>, handle: &NdArray, device: Device) -> PyResult<(Tensor, Lengths)> {
    let itemsize = handle.itemsize() as isize;
    let whole = |stride: isize| stride.checked_rem(itemsize).is_none_or(|rest| rest == 0);
    if !handle.is_c_contiguous()
        && handle.size() != 1
        && handle.shape().iter().zip(handle.strides()).any(|(&n, &stride)| n != 1 && !whole(stride))
    {
        return Err(PyBufferError::new_err(
            "DLPack only supports strides which are a multiple of itemsize.",
        ));
    }
    let (code, bits) = data_type(array, handle.dtype())?;
    let lengths = Lengths {
        shape: handle.shape().iter().map(|&n| n as i64).collect(),
        strides: handle
            .strides()
            .iter()
            .map(|&stride| stride.checked_div(itemsize).unwrap_or(0) as i64)
            .collect(),
    };
    let tensor = Tensor {
        // The header asks for an alignment that other libraries do not have either.
        data: handle.data_ptr().cast(),
        device,
        ndim: handle.ndim() as i32,
        dtype: DataType { code, bits, lanes: 1 },
        shape: ptr::null_mut(),
        strides: ptr::null_mut(),
        byte_offset: 0,
    };
    Ok((tensor, lengths))
}

fn data_type(array: &Object<'_>, own: &DType) -> PyResult<(u8, u8)> {
    let py = array.py();
    if !own.is_native() {
        return Err(PyBufferError::new_err("DLPack only supports native byte order."));
    }
    let num = own.num();
    if matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble) {
        return Err(PyBufferError::new_err(
            "DLPack only supports IEEE floating point types without padding (longdouble typically \
             is not IEEE).",
        ));
    }
    let code = match num {
        num if num.is_bool() => 6,
        num if num.is_signed() => 0,
        num if num.is_unsigned() => 1,
        num if num.is_float() => 2,
        num if num.is_complex() => 5,
        _ => {
            let (_, exports) = registry(py);
            let Some(pair) = exports.get_item(this(array).dtype_object(py)?)? else {
                return Err(PyBufferError::new_err(
                    "DLPack only supports signed/unsigned integers, float and complex dtypes (or \
                     dtypes registered by third-party packages).",
                ));
            };
            let pair = pair.cast::<PyTuple>().ok().filter(|pair| pair.len() == 2);
            let Some(pair) = pair else {
                return Err(pyo3::exceptions::PyRuntimeError::new_err(
                    "internal: dlpack export_registry values must be length-2 tuples",
                ));
            };
            let part = |i: usize| pair.get_item(i)?.extract::<c_long>().map(|n| n as u8);
            return Ok((part(0)?, part(1)?));
        }
    };
    Ok((code, (8 * own.itemsize()) as u8))
}

// ---------------------------------------------------------------------------------------------
// import

/// `np.from_dlpack(obj, *, copy=None, device=None)`
pub fn from_dlpack<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "from_dlpack",
        object: "obj" => any,
        copy: "$copy" ? any,
        device: "$device" ? any,
    );
    let py = slf.py();
    let copy = copy.filter(|copy| !copy.is_none());
    let device = device.filter(|device| !device.is_none());
    if let Some(device) = device {
        converters::device(device)?;
    }
    let method = object.getattr(pyo3::intern!(py, "__dlpack__"))?;
    let kwargs = PyDict::new(py);
    kwargs.set_item("dl_device", device.map(|_| (CPU, 0)))?;
    kwargs.set_item("copy", copy)?;
    kwargs.set_item("max_version", (1, 0))?;
    let capsule = match method.call((), Some(&kwargs)) {
        // Older versions of the protocol know none of the arguments.
        Err(error)
            if error.is_instance_of::<PyTypeError>(py) && device.is_none() && copy.is_none() =>
        {
            method.call0()?
        }
        result => result?,
    };
    if let Some(managed) = capsule_content::<Versioned>(&capsule, CAPSULE_VERSIONED) {
        // SAFETY: the capsule holds a tensor, whose first field tells whether the rest is known.
        let tensor = unsafe {
            if (*managed).version[0] > 1 {
                return Err(PyBufferError::new_err(
                    "from_dlpack(): the exported DLPack major version is too high to be imported \
                     by this version of NumPy.",
                ));
            }
            ((*managed).tensor, (*managed).flags & READ_ONLY == 0)
        };
        return import(&capsule, managed, tensor.0, tensor.1);
    }
    // SAFETY: a valid object. The call fails for everything that is no such capsule.
    let managed = unsafe {
        let managed = ffi::PyCapsule_GetPointer(capsule.as_ptr(), CAPSULE.as_ptr());
        if managed.is_null() {
            return Err(PyErr::fetch(py));
        }
        managed.cast::<Plain>()
    };
    // SAFETY: the capsule holds a tensor. Without a version it cannot tell if it is read-only.
    import(&capsule, managed, unsafe { (*managed).tensor }, false)
}

fn import<'py, T: Managed>(
    capsule: &Object<'py>,
    managed: *mut T,
    tensor: Tensor,
    writeable: bool,
) -> PyResult<Object<'py>> {
    let py = capsule.py();
    let error = |message: &'static str| Err(PyBufferError::new_err(message));
    if tensor.ndim > MAXDIMS as i32 {
        return error("maxdims of DLPack tensor is higher than the supported maxdims.");
    }
    if !READABLE.contains(&tensor.device.kind) {
        return error("Unsupported device in DLTensor.");
    }
    if tensor.dtype.lanes != 1 {
        return error("Unsupported lanes in DLTensor dtype.");
    }
    let (own, object) = imported_dtype(py, tensor.dtype)?;
    let ndim = usize::try_from(tensor.ndim).map_err(|_| wrong_ndim())?;
    if tensor.shape.is_null() && ndim > 0 {
        return error("DLTensor has dimensions but no shape.");
    }
    // SAFETY: null or lists with `ndim` numbers.
    let list = |list: *mut i64| unsafe {
        (!list.is_null() && ndim > 0).then(|| std::slice::from_raw_parts(list, ndim))
    };
    let shape: Vec<isize> = list(tensor.shape).unwrap_or(&[]).iter().map(|&n| n as isize).collect();
    let strides: Option<Vec<isize>> = list(tensor.strides).map(|strides| {
        strides.iter().map(|&n| (n as isize).wrapping_mul(own.itemsize() as isize)).collect()
    });

    // From here on the array owns the tensor. The new capsule has no destructor until the old one
    // has given it up.
    // SAFETY: `managed` is not null.
    let base = unsafe {
        let base = ffi::PyCapsule_New(managed.cast(), T::INTERNAL.as_ptr(), None);
        Bound::from_owned_ptr_or_err(py, base)?
    };
    let memory = Memory {
        data: tensor.data.cast::<u8>().wrapping_add(tensor.byte_offset as usize),
        dtype: &own,
        shape: &shape,
        strides: strides.as_deref(),
        fortran: false,
        writeable,
        base: base.clone(),
        owner: base.clone(),
    };
    // SAFETY: the other library promises that.
    let made = unsafe { memory.into_array()? };
    if let Some(object) = object {
        array::keep_dtype_object(&made, &object);
    }
    // SAFETY: both are capsules.
    unsafe {
        if ffi::PyCapsule_SetName(capsule.as_ptr(), T::USED.as_ptr()) < 0
            || ffi::PyCapsule_SetDestructor(base.as_ptr(), Some(drop_internal::<T>)) < 0
        {
            return Err(PyErr::fetch(py));
        }
    }
    Ok(made)
}

/// The dtype of a tensor, and its object if another package registered it.
fn imported_dtype<'py>(py: Python<'py>, given: DataType) -> PyResult<(DType, Option<Object<'py>>)> {
    let num = match (given.code, given.bits) {
        (6, 8) => TypeNum::Bool,
        (0, 8) => TypeNum::Byte,
        (0, 16) => TypeNum::Short,
        (0, 32) => TypeNum::Int,
        (0, 64) => TypeNum::Long,
        (1, 8) => TypeNum::UByte,
        (1, 16) => TypeNum::UShort,
        (1, 32) => TypeNum::UInt,
        (1, 64) => TypeNum::ULong,
        (2, 16) => TypeNum::Half,
        (2, 32) => TypeNum::Float,
        (2, 64) => TypeNum::Double,
        (5, 64) => TypeNum::CFloat,
        (5, 128) => TypeNum::CDouble,
        (code, bits) => {
            let (imports, _) = registry(py);
            let Some(known) = imports.get_item((code, bits))? else {
                return Err(PyBufferError::new_err("Unsupported dtype in DLTensor."));
            };
            return match dtype::of(&known) {
                Some(own) => Ok((own.clone(), Some(known))),
                None => Err(PyTypeError::new_err(
                    "from_dlpack(): DLPack dtype registry must only contain numpy.dtype instances; \
                     see numpy.dtypes.register_dlpack_dtype.",
                )),
            };
        }
    };
    Ok((DType::builtin(num), None))
}
