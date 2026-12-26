//! Sharing memory with other libraries by way of DLPack (`dlpack.c`).

use super::ctors::{Memory, new_copy, view_memory};
use crate::prelude::*;
use crate::support::convert::{
    CopyMode, c_int_arg, check_device, copy_arg, is_sequence, wrong_argument,
};
use pyo3::exceptions::{PyBufferError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::sync::PyOnceLock;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::math::{c64, c128, f16};
use std::ffi::{CStr, c_int, c_long, c_void};
use std::ptr::null_mut;
use std::sync::Mutex;

// The structures of `dlpack.h`, version 1.0.

#[repr(C)]
struct Version {
    major: u32,
    minor: u32,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Device {
    /// `DLDeviceType`
    kind: c_int,
    id: i32,
}

/// `kDLCPU`: main memory.
const CPU: Device = Device { kind: 1, id: 0 };
/// `kDLCPU`, `kDLCUDAHost`, `kDLROCMHost` and `kDLCUDAManaged`: all memory that the
/// processor can use.
const HOST_MEMORY: [c_int; 4] = [1, 3, 11, 13];

#[repr(C)]
#[derive(Clone, Copy)]
struct DataType {
    code: u8,
    bits: u8,
    lanes: u16,
}

/// `DLDataTypeCode`
mod code {
    pub const INT: u8 = 0;
    pub const UINT: u8 = 1;
    pub const FLOAT: u8 = 2;
    pub const COMPLEX: u8 = 5;
    pub const BOOL: u8 = 6;
}

/// `DLTensor`. Strides are given in elements.
#[repr(C)]
#[derive(Clone, Copy)]
struct Tensor {
    data: *mut c_void,
    device: Device,
    ndim: i32,
    dtype: DataType,
    shape: *mut i64,
    strides: *mut i64,
    byte_offset: u64,
}

/// `DLManagedTensor`: the form without a version, from before DLPack 1.0.
#[repr(C)]
struct Plain {
    tensor: Tensor,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Plain)>,
}

/// `DLManagedTensorVersioned`
#[repr(C)]
struct Versioned {
    version: Version,
    context: *mut c_void,
    deleter: Option<unsafe extern "C" fn(*mut Versioned)>,
    flags: u64,
    tensor: Tensor,
}

const READ_ONLY: u64 = 1;
const IS_COPIED: u64 = 2;

/// A tensor with the means to release it.
trait Managed: Sized {
    /// The name of a capsule with a tensor that nobody has taken yet.
    const NAME: &'static CStr;
    /// The name it gets when somebody takes the tensor.
    const USED: &'static CStr;
    /// The name of the capsule that keeps the tensor for an array.
    const INTERNAL: &'static CStr;

    fn new(tensor: Tensor, context: *mut c_void, flags: u64) -> Self;
    fn tensor(&self) -> &Tensor;
    /// Releases the tensor.
    ///
    /// # Safety
    /// It must not be used again.
    unsafe fn delete(this: *mut Self);
}

impl Managed for Plain {
    const NAME: &'static CStr = c"dltensor";
    const USED: &'static CStr = c"used_dltensor";
    const INTERNAL: &'static CStr = c"numpy_dltensor";

    fn new(tensor: Tensor, context: *mut c_void, _: u64) -> Plain {
        Plain {
            tensor,
            context,
            deleter: Some(delete_exported::<Plain>),
        }
    }

    fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    unsafe fn delete(this: *mut Plain) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if let Some(deleter) = (*this).deleter {
                deleter(this);
            }
        }
    }
}

impl Managed for Versioned {
    const NAME: &'static CStr = c"dltensor_versioned";
    const USED: &'static CStr = c"used_dltensor_versioned";
    const INTERNAL: &'static CStr = c"numpy_dltensor_versioned";

    fn new(tensor: Tensor, context: *mut c_void, flags: u64) -> Versioned {
        let version = Version { major: 1, minor: 0 };
        Versioned {
            version,
            context,
            deleter: Some(delete_exported::<Versioned>),
            flags,
            tensor,
        }
    }

    fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    unsafe fn delete(this: *mut Versioned) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            if let Some(deleter) = (*this).deleter {
                deleter(this);
            }
        }
    }
}

/// A tensor that describes one of our arrays, and what it refers to.
#[repr(C)]
struct Exported<M> {
    /// Must be the first field.
    managed: M,
    /// The shape followed by the strides.
    _dims: Vec<i64>,
    _array: Pinned,
}

/// The deleter of [`Exported`] tensors. The user of the tensor may call it from any
/// thread.
unsafe extern "C" fn delete_exported<M: Managed>(managed: *mut M) {
    // SAFETY: a plain call.
    if unsafe { ffi::Py_IsInitialized() } == 0 {
        return;
    }
    // At the end of the process, the array is simply left alone.
    let _ = Python::try_attach(|_| {
        // SAFETY: created by `export`, and nobody uses it any more.
        drop(unsafe { Box::from_raw(managed.cast::<Exported<M>>()) });
    });
}

/// Releases the tensor in a capsule.
///
/// # Safety
/// The capsule must be in the process of being deleted.
unsafe fn release<M: Managed>(capsule: *mut ffi::PyObject, name: &CStr) {
    // SAFETY: capsules of this name contain a pointer to a tensor.
    unsafe {
        let managed = ffi::PyCapsule_GetPointer(capsule, name.as_ptr()).cast::<M>();
        if managed.is_null() {
            ffi::PyErr_WriteUnraisable(null_mut());
        } else {
            M::delete(managed);
        }
    }
}

/// Destructor of the capsules that `__dlpack__` returns. Whoever renames the capsule
/// has become responsible for the tensor.
unsafe extern "C" fn drop_exported<M: Managed>(capsule: *mut ffi::PyObject) {
    // SAFETY: Python calls this for one of our capsules.
    unsafe {
        if ffi::PyCapsule_IsValid(capsule, M::USED.as_ptr()) == 0 {
            release::<M>(capsule, M::NAME);
        }
    }
}

/// Destructor of the capsules that keep a tensor alive for an array.
unsafe extern "C" fn drop_imported<M: Managed>(capsule: *mut ffi::PyObject) {
    // SAFETY: Python calls this for one of our capsules.
    unsafe { release::<M>(capsule, M::INTERNAL) }
}

/// The device of the tensor that an array was made from
/// (`array_get_dl_device`).
fn device_of(array: &Arr<'_>) -> Device {
    let mut base = array.base().cloned();
    while let Some(array) = base.as_ref().and_then(|base| base.cast::<PyArray>().ok()) {
        let next = array.base().cloned();
        base = next;
    }
    fn device<M: Managed>(base: &Obj<'_>) -> Option<Device> {
        // SAFETY: capsules of this name contain a pointer to a tensor.
        unsafe {
            if ffi::PyCapsule_IsValid(base.as_ptr(), M::INTERNAL.as_ptr()) == 0 {
                return None;
            }
            let managed =
                ffi::PyCapsule_GetPointer(base.as_ptr(), M::INTERNAL.as_ptr()).cast::<M>();
            Some((*managed).tensor().device)
        }
    }
    base.and_then(|base| device::<Plain>(&base).or_else(|| device::<Versioned>(&base)))
        .unwrap_or(CPU)
}

/// Types besides the usual numbers: from `(code, bits)` to the dtype and the other way
/// round.
fn registries(py: Python<'_>) -> &'static Mutex<[Py<PyDict>; 2]> {
    static REGISTRIES: PyOnceLock<Mutex<[Py<PyDict>; 2]>> = PyOnceLock::new();
    REGISTRIES.get_or_init(py, || {
        Mutex::new([PyDict::new(py).unbind(), PyDict::new(py).unbind()])
    })
}

/// The registries for `[import, export]`.
fn current_registries(py: Python<'_>) -> [Bound<'_, PyDict>; 2] {
    let registries = registries(py).lock().unwrap_or_else(|err| err.into_inner());
    registries
        .each_ref()
        .map(|registry| registry.bind(py).clone())
}

/// `dlpack_export_registry_lookup`
fn registered_type(descr: &Descr<'_>) -> PyResult<Option<DataType>> {
    let [_, registry] = current_registries(descr.py());
    let Some(entry) = registry.get_item(descr)? else {
        return Ok(None);
    };
    match entry.cast::<PyTuple>() {
        Ok(entry) if entry.len() == 2 => {
            let (code, bits) = (
                entry.get_item(0)?.extract::<c_long>()?,
                entry.get_item(1)?.extract::<c_long>()?,
            );
            Ok(Some(DataType {
                code: code as u8,
                bits: bits as u8,
                lanes: 1,
            }))
        }
        _ => Err(PyRuntimeError::new_err(
            "internal: dlpack export_registry values must be length-2 tuples",
        )),
    }
}

/// `dlpack_dtype_registry_lookup`
fn registered_descr<'py>(py: Python<'py>, dtype: DataType) -> PyResult<Descr<'py>> {
    let [registry, _] = current_registries(py);
    let Some(entry) = registry.get_item((dtype.code, dtype.bits))? else {
        return Err(PyBufferError::new_err("Unsupported dtype in DLTensor."));
    };
    entry.cast_into().map_err(|_| {
        PyTypeError::new_err(
            "from_dlpack(): DLPack dtype registry must only contain numpy.dtype instances; see \
             numpy.dtypes.register_dlpack_dtype.",
        )
    })
}

/// How an array describes its elements.
fn data_type(array: &Arr<'_>) -> PyResult<DataType> {
    let dtype = array.dtype();
    if dtype.is_swapped() {
        return Err(PyBufferError::new_err(
            "DLPack only supports native byte order.",
        ));
    }
    let itemsize = dtype.itemsize();
    let ieee = |code: u8, max: usize| {
        if itemsize > max {
            return Err(PyBufferError::new_err(
                "DLPack only supports IEEE floating point types without padding (longdouble typically is not \
                 IEEE).",
            ));
        }
        Ok(code)
    };
    let num = dtype.num();
    let code = if num == TypeNum::Bool {
        code::BOOL
    } else if num.is_signed() {
        code::INT
    } else if num.is_unsigned() {
        code::UINT
    } else if num.is_float() {
        ieee(code::FLOAT, 8)?
    } else if num.is_complex() {
        ieee(code::COMPLEX, 16)?
    } else {
        return registered_type(array.descr())?.ok_or_else(|| {
            PyBufferError::new_err(
                "DLPack only supports signed/unsigned integers, float and complex dtypes (or dtypes \
                 registered by third-party packages).",
            )
        });
    };
    Ok(DataType {
        code,
        bits: 8 * itemsize as u8,
        lanes: 1,
    })
}

/// A capsule with a tensor for an array (`create_dlpack_capsule`).
fn export<'py, M: Managed>(array: &Arr<'py>, device: Device, copied: bool) -> PyResult<Obj<'py>> {
    let itemsize = array.itemsize() as isize;
    let (shape, strides) = (array.dims(), array.strides());
    if !array.flags().contains(ArrayFlags::C_CONTIGUOUS)
        && array.size() != 1
        && shape
            .iter()
            .zip(strides)
            .any(|(&n, &stride)| n != 1 && stride.checked_rem(itemsize) != Some(0))
    {
        return Err(PyBufferError::new_err(
            "DLPack only supports strides which are a multiple of itemsize.",
        ));
    }
    let dtype = data_type(array)?;
    let steps = strides
        .iter()
        .map(|stride| stride.checked_div(itemsize).unwrap_or(0));
    let mut dims: Vec<i64> = shape
        .iter()
        .copied()
        .chain(steps)
        .map(|n| n as i64)
        .collect();
    let nd = shape.len();
    let (shape, strides) = match nd {
        0 => (null_mut(), null_mut()),
        // SAFETY: the strides follow the shape. Moving the vector does not move its
        // elements.
        _ => unsafe { (dims.as_mut_ptr(), dims.as_mut_ptr().add(nd)) },
    };
    let tensor = Tensor {
        data: array.data().cast(),
        device,
        ndim: nd as i32,
        dtype,
        shape,
        strides,
        byte_offset: 0,
    };
    let mut flags = 0;
    if !array.flags().contains(ArrayFlags::WRITEABLE) {
        flags |= READ_ONLY;
    }
    if copied {
        flags |= IS_COPIED;
    }
    let managed = M::new(tensor, array.as_ptr().cast(), flags);
    let exported = Box::into_raw(Box::new(Exported {
        managed,
        _dims: dims,
        _array: Pinned::new(array),
    }));
    // SAFETY: the capsule takes over the tensor.
    unsafe {
        let capsule =
            ffi::PyCapsule_New(exported.cast(), M::NAME.as_ptr(), Some(drop_exported::<M>));
        if capsule.is_null() {
            drop(Box::from_raw(exported));
        }
        Bound::from_owned_ptr_or_err(array.py(), capsule)
    }
}

/// `device_converter`: only the device where the data is can be asked for.
fn requested_device(obj: Option<&Obj<'_>>, device: Device) -> PyResult<Device> {
    let Some(obj) = obj.filter(|obj| !obj.is_none()) else {
        return Ok(device);
    };
    let Ok(pair) = obj.cast::<PyTuple>() else {
        return Err(PyTypeError::new_err("dl_device must be a tuple"));
    };
    if pair.len() != 2 {
        let len = pair.len();
        return Err(PyTypeError::new_err(format!(
            "function takes exactly 2 arguments ({len} given)"
        )));
    }
    let requested = Device {
        kind: c_int_arg(&pair.get_item(0)?)?,
        id: c_int_arg(&pair.get_item(1)?)?,
    };
    if requested != device && requested != CPU {
        return Err(PyBufferError::new_err("unsupported device requested"));
    }
    Ok(requested)
}

/// `ndarray.__dlpack__(*, stream=None, max_version=None, dl_device=None, copy=None)`
pub fn dlpack<'py>(slf: &Arr<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let device = device_of(slf);
    let [stream, max_version, dl_device, copy] = args.parse(
        "__dlpack__",
        ["$stream", "$max_version", "$dl_device", "$copy"],
    )?;
    let device = requested_device(dl_device, device)?;
    let copy = copy_arg(copy, CopyMode::IfNeeded)?;
    let major = match max_version.filter(|version| !version.is_none()) {
        None => 0,
        Some(version) => match version.cast::<PyTuple>() {
            Ok(version) if version.len() == 2 => version.get_item(0)?.extract::<c_long>()?,
            _ => {
                return Err(PyTypeError::new_err(
                    "max_version must be None or a tuple with two elements.",
                ));
            }
        },
    };
    if stream.is_some_and(|stream| !stream.is_none()) {
        return Err(PyValueError::new_err("NumPy only supports stream=None."));
    }
    let copied = copy == CopyMode::Always;
    let array = if copied {
        new_copy(slf, Order::Keep)?
    } else {
        slf.clone()
    };
    if major >= 1 {
        return export::<Versioned>(&array, device, copied);
    }
    if !array.flags().contains(ArrayFlags::WRITEABLE) {
        return Err(PyBufferError::new_err(
            "Cannot export readonly array since signalling readonly is unsupported by DLPack (supported by \
             newer DLPack version).",
        ));
    }
    export::<Plain>(&array, device, copied)
}

/// `ndarray.__dlpack_device__()`
pub fn dlpack_device<'py>(slf: &Arr<'py>) -> PyResult<Obj<'py>> {
    let device = device_of(slf);
    Ok((device.kind, device.id).into_pyobject(slf.py())?.into_any())
}

/// The tensor in a capsule, if it is one of that name.
fn tensor_in<'a, M: Managed>(capsule: &'a Obj<'_>) -> PyResult<&'a M> {
    // SAFETY: capsules of this name contain a pointer to a tensor.
    unsafe {
        let managed = ffi::PyCapsule_GetPointer(capsule.as_ptr(), M::NAME.as_ptr()).cast::<M>();
        if managed.is_null() {
            Err(PyErr::fetch(capsule.py()))
        } else {
            Ok(&*managed)
        }
    }
}

/// An array for the tensor in a capsule, which the array takes over.
fn import<'py, M: Managed>(capsule: &Obj<'py>, managed: &M, readonly: bool) -> PyResult<Obj<'py>> {
    let py = capsule.py();
    let tensor = managed.tensor();
    let nd = tensor.ndim.max(0) as usize;
    if nd > MAXDIMS {
        return Err(PyBufferError::new_err(
            "maxdims of DLPack tensor is higher than the supported maxdims.",
        ));
    }
    if !HOST_MEMORY.contains(&tensor.device.kind) {
        return Err(PyBufferError::new_err("Unsupported device in DLTensor."));
    }
    if tensor.dtype.lanes != 1 {
        return Err(PyBufferError::new_err(
            "Unsupported lanes in DLTensor dtype.",
        ));
    }
    let dtype = match (tensor.dtype.code, tensor.dtype.bits) {
        (code::BOOL, 8) => Some(DType::of::<bool>()),
        (code::INT, 8) => Some(DType::of::<i8>()),
        (code::INT, 16) => Some(DType::of::<i16>()),
        (code::INT, 32) => Some(DType::of::<i32>()),
        (code::INT, 64) => Some(DType::of::<i64>()),
        (code::UINT, 8) => Some(DType::of::<u8>()),
        (code::UINT, 16) => Some(DType::of::<u16>()),
        (code::UINT, 32) => Some(DType::of::<u32>()),
        (code::UINT, 64) => Some(DType::of::<u64>()),
        (code::FLOAT, 16) => Some(DType::of::<f16>()),
        (code::FLOAT, 32) => Some(DType::of::<f32>()),
        (code::FLOAT, 64) => Some(DType::of::<f64>()),
        (code::COMPLEX, 64) => Some(DType::of::<c64>()),
        (code::COMPLEX, 128) => Some(DType::of::<c128>()),
        _ => None,
    };
    let descr = match dtype {
        Some(dtype) => PyDescr::from_dtype(py, &dtype),
        None => registered_descr(py, tensor.dtype)?,
    };
    let itemsize = descr.dtype().itemsize() as isize;
    // SAFETY: the tensor has `nd` lengths, and as many strides unless there are none.
    let (shape, strides) = unsafe {
        let read = |ptr: *mut i64| -> Dims { (0..nd).map(|i| *ptr.add(i) as isize).collect() };
        let strides = (!tensor.strides.is_null()).then(|| read(tensor.strides));
        (read(tensor.shape), strides)
    };
    let strides = strides.map(|strides| {
        strides
            .iter()
            .map(|stride| stride * itemsize)
            .collect::<Dims>()
    });
    let tensor = std::ptr::from_ref(managed).cast_mut();
    // SAFETY: the new capsule takes over the tensor in the last step, when nothing can
    // fail any more. It keeps the memory alive for the array.
    unsafe {
        let owner = ffi::PyCapsule_New(tensor.cast(), M::INTERNAL.as_ptr(), None);
        let owner = Bound::from_owned_ptr_or_err(py, owner)?;
        let data = managed
            .tensor()
            .data
            .cast::<u8>()
            .wrapping_add(managed.tensor().byte_offset as usize);
        let memory = Memory {
            data,
            strides: strides.as_deref(),
            flags: if readonly {
                ArrayFlags::NONE
            } else {
                ArrayFlags::WRITEABLE
            },
            base: Some(owner.clone()),
            subtype: None,
            finalize: None,
        };
        let array = view_memory(&descr, &shape, memory)?;
        if ffi::PyCapsule_SetName(capsule.as_ptr(), M::USED.as_ptr()) != 0
            || ffi::PyCapsule_SetDestructor(owner.as_ptr(), Some(drop_imported::<M>)) != 0
        {
            return Err(PyErr::fetch(py));
        }
        Ok(array.into_any())
    }
}

/// `np.from_dlpack(obj, /, *, device=None, copy=None)`
pub fn from_dlpack<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([obj], [copy, device]) =
        args.parse_required("from_dlpack", ["obj"], ["$copy", "$device"])?;
    let given = |obj: Option<&Obj<'py>>| obj.filter(|obj| !obj.is_none()).cloned();
    let (copy, device) = (given(copy), given(device));
    check_device(device.as_ref())?;
    let method = intern!(py, "__dlpack__");
    let kwargs = PyDict::new(py);
    kwargs.set_item(
        intern!(py, "dl_device"),
        device.as_ref().map(|_| (CPU.kind, CPU.id)),
    )?;
    kwargs.set_item(intern!(py, "copy"), &copy)?;
    kwargs.set_item(intern!(py, "max_version"), (1, 0))?;
    let capsule = match obj.call_method(method, (), Some(&kwargs)) {
        // Libraries from before version 1.0 do not know these arguments.
        Err(err) if device.is_none() && copy.is_none() && err.is_instance_of::<PyTypeError>(py) => {
            obj.call_method0(method)?
        }
        result => result?,
    };
    // SAFETY: a plain check.
    if unsafe { ffi::PyCapsule_IsValid(capsule.as_ptr(), Versioned::NAME.as_ptr()) } == 0 {
        // There is no way to tell whether the memory may be written to.
        return import(&capsule, tensor_in::<Plain>(&capsule)?, true);
    }
    let managed = tensor_in::<Versioned>(&capsule)?;
    if managed.version.major > 1 {
        return Err(PyBufferError::new_err(
            "from_dlpack(): the exported DLPack major version is too high to be imported by this version of \
             NumPy.",
        ));
    }
    import(&capsule, managed, managed.flags & READ_ONLY != 0)
}

/// `_register_dlpack_dtype((code, bits), dtype)`
pub fn register_dtype<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    const NAME: &str = "register_dlpack_dtype";
    args.no_keywords("_register_dlpack_dtype")?;
    let [key, descr] = args.exactly(NAME)?;
    if !is_sequence(key) || key.is_instance_of::<PyString>() {
        return Err(wrong_argument(NAME, 1, "2-item sequence", key));
    }
    if key.len()? != 2 {
        let len = key.len()?;
        return Err(PyTypeError::new_err(format!(
            "{NAME}() argument 1 must be sequence of length 2, not {len}"
        )));
    }
    let (code, bits) = (
        key.get_item(0)?.extract::<c_long>()?,
        key.get_item(1)?.extract::<c_long>()?,
    );
    let Ok(descr) = descr.cast::<PyDescr>() else {
        return Err(wrong_argument(NAME, 2, full_name!(".dtype"), descr));
    };
    if !(0..=255).contains(&code) {
        return Err(PyValueError::new_err(
            "register_dlpack_dtype: DLPack code must be in 0..255.",
        ));
    }
    if descr.dtype().has_refs() {
        // Other libraries would take them for numbers, and could change them.
        return Err(PyValueError::new_err(
            "register_dlpack_dtype: elements of the dtype refer to other memory.",
        ));
    }
    let itemsize = descr.dtype().itemsize();
    if itemsize > 255 / 8 || itemsize as c_long * 8 != bits {
        return Err(PyValueError::new_err(
            "register_dlpack_dtype: number of bits must match the dtype's elsize and be <=255.",
        ));
    }
    let [imports, exports] = current_registries(py);
    let key = PyTuple::new(py, [code, bits])?;
    match exports.get_item(descr)? {
        None => exports.set_item(descr, &key)?,
        Some(existing) if existing.eq(&key)? => {}
        Some(_) => {
            return Err(PyValueError::new_err(
                "register_dlpack_dtype: this NumPy dtype is already exported with a different DLPack (code, \
                 bits).",
            ));
        }
    }
    match imports.get_item(&key)? {
        None => imports.set_item(&key, descr)?,
        Some(existing) if existing.is(descr) => {}
        Some(existing) => {
            return Err(PyValueError::new_err(format!(
                "register_dlpack_dtype: the same (code, bits) already maps to a {} which is not identical (it \
                 may be equal). The dtype->(code, bits) was, however, established.",
                existing.repr()?.to_string_lossy()
            )));
        }
    }
    Ok(py.None().into_bound(py))
}

/// `_dlpack_registry_replace(imports, exports)`: for tests.
pub fn registry_replace<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    const NAME: &str = " _dlpack_registry_replace";
    args.no_keywords("_dlpack_registry_replace")?;
    let [imports, exports] = args.exactly(NAME)?;
    let dict = |position: usize, obj: &Obj<'py>| match obj.cast::<PyDict>() {
        Ok(dict) => Ok(dict.clone().unbind()),
        Err(_) => Err(wrong_argument(NAME, position, "dict", obj)),
    };
    let new = [dict(1, imports)?, dict(2, exports)?];
    let mut registries = registries(py).lock().unwrap_or_else(|err| err.into_inner());
    let old = std::mem::replace(&mut *registries, new);
    drop(registries);
    Ok(PyTuple::new(py, old)?.into_any())
}
