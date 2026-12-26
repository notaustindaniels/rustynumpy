//! Arrays of memory that belongs to other objects (`PyArray_NewFromDescrAndBase` with data, and
//! `_array_from_buffer_3118` in `_core/src/multiarray/ctors.c`).

use std::ffi::CStr;
use std::mem::MaybeUninit;

use pyo3::exceptions::{PyBufferError, PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyMemoryView;
use rustynumpy_core::args::{Dims, MAXDIMS, Strides, c_strides, checked_nbytes, f_strides};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::create;
use rustynumpy_core::dtype::{DType, TypeNum, pep3118};
use rustynumpy_core::warnings::Category;

use crate::array::buffer::Chunk;
use crate::array::{self, NDARRAY, make};
use crate::dtype;
use crate::runtime::warnings::warn;
use crate::runtime::{Object, OrRaise, imports, objects};

/// Elements in memory of another object.
pub struct Memory<'a, 'py> {
    /// Address of the first element. If it is null, the array gets memory of its own, full of zeros.
    pub data: *mut u8,
    pub dtype: &'a DType,
    pub shape: &'a [isize],
    /// `None` for elements without gaps.
    pub strides: Option<&'a [isize]>,
    /// The order of the axes if there are no strides.
    pub fortran: bool,
    pub writeable: bool,
    /// `array.base`
    pub base: Object<'py>,
    /// Keeps the memory where it is.
    pub owner: Object<'py>,
}

impl<'py> Memory<'_, 'py> {
    /// An array of the elements, which are not copied.
    ///
    /// # Safety
    /// All elements must be valid as long as `owner` lives.
    pub unsafe fn into_array(self) -> PyResult<Object<'py>> {
        let py = self.base.py();
        let itemsize = self.dtype.itemsize();
        if self.shape.len() > MAXDIMS {
            return Err(wrong_ndim());
        }
        let shape: Dims = make::lengths(self.shape)?;
        if self.data.is_null() {
            let made = array::new(py, create::zeros(&shape, self.dtype).or_raise()?)?;
            array::set_base(&made, self.base)?;
            return Ok(made);
        }
        checked_nbytes(&shape, itemsize).or_raise()?;
        let strides: Strides = match self.strides {
            Some(strides) => Strides::from_slice(strides),
            None if self.fortran => f_strides(&shape, itemsize),
            None => c_strides(&shape, itemsize),
        };
        let (low, high) = extent(itemsize, &shape, &strides)
            .ok_or_else(|| PyValueError::new_err("strides lead to addresses that do not exist"))?;
        let chunk = Chunk {
            pointer: self.data.wrapping_offset(low),
            len: (high - low) as usize,
            writeable: self.writeable,
            base: self.base.clone().unbind(),
            owner: self.owner.unbind(),
        };
        let handle = make::foreign(chunk, -low, self.dtype, shape, strides)?;
        array::create(py, &NDARRAY.get(py)?, handle, None, Some(self.base))
    }
}

/// The error for a negative number of dimensions, or for too many.
pub fn wrong_ndim() -> PyErr {
    PyValueError::new_err(format!("number of dimensions must be within [0, {MAXDIMS}]"))
}

/// Where the elements begin and end, seen from the first one; `None` if that overflows.
pub fn extent(itemsize: usize, shape: &[usize], strides: &[isize]) -> Option<(isize, isize)> {
    if shape.contains(&0) {
        return Some((0, 0));
    }
    let (mut low, mut high) = (0isize, isize::try_from(itemsize).ok()?);
    for (&n, &stride) in shape.iter().zip(strides) {
        let reach = stride.checked_mul(isize::try_from(n).ok()? - 1)?;
        if reach > 0 {
            high = high.checked_add(reach)?;
        } else {
            low = low.checked_add(reach)?;
        }
    }
    high.checked_sub(low)?;
    Some((low, high))
}

/// A `memoryview` with all that its object tells about the memory.
struct View {
    raw: ffi::Py_buffer,
}

impl View {
    fn of(view: &Bound<'_, PyMemoryView>) -> PyResult<View> {
        let mut raw = MaybeUninit::uninit();
        // SAFETY: Python fills the buffer unless it fails.
        unsafe {
            let flags = ffi::PyBUF_FULL_RO;
            if ffi::PyObject_GetBuffer(view.as_ptr(), raw.as_mut_ptr(), flags) != 0 {
                return Err(PyErr::fetch(view.py()));
            }
            Ok(View { raw: raw.assume_init() })
        }
    }

    /// # Safety
    /// `list` must be null or point to `ndim` numbers that live as long as the view.
    unsafe fn list(&self, list: *mut isize) -> Option<&[isize]> {
        let length = usize::try_from(self.raw.ndim).ok()?;
        // SAFETY: passed on.
        (!list.is_null()).then(|| unsafe { std::slice::from_raw_parts(list, length) })
    }

    fn format(&self) -> Option<&CStr> {
        // SAFETY: null or a text that lives as long as the view.
        (!self.raw.format.is_null()).then(|| unsafe { CStr::from_ptr(self.raw.format) })
    }
}

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: the buffer was filled by Python and is released once.
        unsafe { ffi::PyBuffer_Release(&mut self.raw) }
    }
}

/// An array of the memory behind a `memoryview` (`_array_from_buffer_3118`).
pub fn from_memoryview<'py>(view: &Bound<'py, PyMemoryView>) -> PyResult<Object<'py>> {
    let py = view.py();
    let own = View::of(view)?;
    let raw = &own.raw;
    if !raw.suboffsets.is_null() {
        return Err(PyBufferError::new_err(
            "NumPy currently does not support importing buffers which include suboffsets as they \
             are not compatible with the NumPy memory layout without a copy.  Consider copying the \
             original before trying to convert it to a NumPy array.",
        ));
    }
    let format = own.format().map(|format| format.to_string_lossy());
    let mut dtype = match &format {
        Some(format) => pep3118::parse(Some(format)).or_raise()?,
        None => DType::bytes(raw.itemsize.max(0) as usize),
    };
    let mut ndim = raw.ndim;
    if dtype.itemsize() as isize != raw.itemsize {
        // `ctypes` has bugs, but nobody else has an excuse for a wrong format.
        let owner = view.getattr(pyo3::intern!(py, "obj"))?;
        let class = owner.get_type();
        let is_ctypes =
            imports::NPY_CTYPES_CHECK.get(py).and_then(|check| check.call1((&class,))?.is_truthy());
        if !is_ctypes.unwrap_or(false) {
            return Err(PyRuntimeError::new_err(format!(
                "Item size {} for PEP 3118 buffer format string {} does not match the dtype {} \
                 item size {}.",
                raw.itemsize,
                format.as_deref().unwrap_or("(null)"),
                dtype.char(),
                dtype.itemsize()
            )));
        }
        warn(
            py,
            Category::Runtime,
            "A builtin ctypes object gave a PEP3118 format string that does not match its \
             itemsize, so a best-guess will be made of the data type. Newer versions of python \
             may behave correctly.",
        )?;
        // This dtype contains the dimensions of an array.
        ndim = 0;
        dtype = dtype::from_object(class.as_any())?;
        if dtype.itemsize() as isize != raw.len {
            return Err(PyRuntimeError::new_err(
                "For the given ctypes object, neither the item size computed from the PEP 3118 \
                 buffer format nor from converting the type to a np.dtype matched the actual \
                 size. This is a bug both in python and numpy",
            ));
        }
    }
    // SAFETY: a view in one piece has lists of `ndim` numbers.
    let (shape, strides) = unsafe { (own.list(raw.shape), own.list(raw.strides)) };
    let one = [raw.len.checked_div(raw.itemsize).unwrap_or(0)];
    let (shape, strides) = match (shape, ndim) {
        (_, 0) => (&[][..], None),
        (Some(shape), _) if shape.len() > MAXDIMS => {
            return Err(PyRuntimeError::new_err(
                "PEP3118 dimensions do not satisfy 0 <= ndim <= NPY_MAXDIMS",
            ));
        }
        (Some(shape), _) => (shape, strides),
        (None, 1) => (&one[..], None),
        (None, _) => {
            return Err(PyRuntimeError::new_err(
                "ndim computed from the PEP 3118 buffer format is greater than 1, but shape is \
                 NULL.",
            ));
        }
    };
    let memory = Memory {
        data: raw.buf.cast(),
        dtype: &dtype,
        shape,
        strides,
        fortran: false,
        writeable: raw.readonly == 0,
        base: view.clone().into_any(),
        owner: view.clone().into_any(),
    };
    // SAFETY: the object describes its memory like this, and keeps it as long as the memoryview is
    // there.
    unsafe { memory.into_array() }
}

/// Replace the null pointers in a new array by `None`, for others who do not expect them
/// (`PyArray_SetObjectsToNone`). The elements of the array have to fill its block without gaps, in
/// the order of any of its axes, as those of new arrays do.
pub fn fill_with_none(array: &NdArray) {
    let dtype = array.dtype();
    if !dtype.is_refcounted() || matches!(dtype.num(), TypeNum::VString | TypeNum::User) {
        return;
    }
    debug_assert!(array.strides().iter().all(|&step| step >= 0));
    debug_assert!(array.nbytes() <= array.storage().nbytes());
    for i in 0..array.size() {
        // SAFETY: the elements lie one after the other.
        unsafe { fill_element_with_none(array.data_ptr().add(i * dtype.itemsize()), dtype) };
    }
}

/// # Safety
/// There must be an initialised element of the dtype at `at`.
unsafe fn fill_element_with_none(at: *mut u8, dtype: &DType) {
    // SAFETY: fields and elements of subarrays are inside of the element.
    unsafe {
        if dtype.num() == TypeNum::Object {
            Python::attach(|py| objects::to_element(py.None().into_bound(py)).store(at));
        } else if let Some(fields) = dtype.fields() {
            for field in fields.iter().filter(|field| field.dtype.is_refcounted()) {
                fill_element_with_none(at.add(field.offset), &field.dtype);
            }
        } else if let Some((base, shape)) = dtype.subarray_parts()
            && base.is_refcounted()
        {
            for i in 0..shape.iter().product() {
                fill_element_with_none(at.add(i * base.itemsize()), base);
            }
        }
    }
}
