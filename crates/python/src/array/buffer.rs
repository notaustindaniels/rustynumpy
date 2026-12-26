//! The buffer protocol: `memoryview(a)`, and memory of other objects
//! (`array_getbuffer` in `_core/src/multiarray/buffer.c`, `PyArray_BufferConverter` in
//! `conversion_utils.c`).

use std::ffi::{CString, c_char, c_int};
use std::ptr;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PyMemoryView;
use rustynumpy_core::array::{ArrayFlags, NdArray};
use rustynumpy_core::dtype::pep3118::{Placement, format_of};

use super::{Array, require_writeable, this};
use crate::runtime::{Object, OrRaise, Slot, slot};

/// What the buffers of an array point to. NumPy does not learn when a buffer is released, so all of
/// it stays until the array goes away.
#[derive(Default)]
pub(super) struct Exports {
    layouts: Vec<Layout>,
    /// Memory the array had when buffers were exported, and has no longer.
    memory: Vec<NdArray>,
    /// See [`toggle_overwritten`].
    overwritten: bool,
}

#[derive(PartialEq)]
struct Layout {
    shape: Vec<isize>,
    strides: Vec<isize>,
    format: Option<CString>,
}

impl Exports {
    /// The layout in a place where its lists and text stay as long as `self`.
    fn keep(&mut self, layout: Layout) -> &Layout {
        let same = |old: &Layout| {
            old.shape == layout.shape
                && old.strides == layout.strides
                && (old.format.is_none() || layout.format.is_none() || old.format == layout.format)
        };
        let i = match self.layouts.iter().position(same) {
            Some(i) => {
                if self.layouts[i].format.is_none() {
                    self.layouts[i].format = layout.format;
                }
                i
            }
            None => {
                self.layouts.push(layout);
                self.layouts.len() - 1
            }
        };
        &self.layouts[i]
    }
}

/// Mark an array as one whose instances a subclass in C made too small, so that something else is
/// where NumPy keeps the layouts of buffers, or remove the mark. Only a test does this. Returns false
/// if there are buffers already.
pub fn toggle_overwritten(slf: &Object<'_>) -> bool {
    let mut exports = this(slf).exports.borrow_mut();
    match exports.as_ref() {
        None => *exports = Some(Box::new(Exports { overwritten: true, ..Exports::default() })),
        Some(marked) if marked.overwritten => *exports = None,
        Some(_) => return false,
    }
    true
}

/// The error for marked arrays and scalars (`buffer_info_untag`).
#[cold]
pub fn overwritten(slf: &Object<'_>) -> PyErr {
    PyRuntimeError::new_err(format!(
        "Object of type {} appears to be C subclassed NumPy array, void scalar, or allocated in a \
         non-standard way. NumPy reserves the right to change the size of these structures. \
         Projects are required to take this into account by either recompiling against a specific \
         NumPy version or padding the struct and enforcing a maximum NumPy version.",
        slf.get_type()
    ))
}

/// Keep the memory of an array that is about to get other memory, if there are buffers of it.
pub(super) fn retire(array: &Array, handle: NdArray) {
    if let Some(exports) = &mut *array.exports.borrow_mut() {
        exports.memory.push(handle);
    }
}

pub(super) static SLOTS: &[Slot] = &[slot::bf_getbuffer(get_buffer)];

fn get_buffer(slf: &Object<'_>, view: &mut ffi::Py_buffer, flags: c_int) -> PyResult<()> {
    let wants = |flag: c_int| flags & flag == flag;
    let error = |message: &str| Err(PyValueError::new_err(message.to_owned()));
    let array = this(slf);
    let has = array.borrow().flags();
    let c = has.contains(ArrayFlags::C_CONTIGUOUS);
    if wants(ffi::PyBUF_C_CONTIGUOUS) && !c {
        return error("ndarray is not C-contiguous");
    }
    if wants(ffi::PyBUF_F_CONTIGUOUS) && !has.contains(ArrayFlags::F_CONTIGUOUS) {
        return error("ndarray is not Fortran contiguous");
    }
    if wants(ffi::PyBUF_ANY_CONTIGUOUS) && !has.forc() {
        return error("ndarray is not contiguous");
    }
    // Without strides the elements have to be in C order.
    if !wants(ffi::PyBUF_STRIDES) && !c {
        return error("ndarray is not C-contiguous");
    }
    if wants(ffi::PyBUF_WRITABLE) {
        require_writeable(slf, "buffer source array")?;
    }

    let handle = array.handle();
    let layout = Layout {
        shape: handle.shape().iter().map(|&n| n as isize).collect(),
        strides: exported_strides(&handle, wants(ffi::PyBUF_F_CONTIGUOUS)),
        format: match wants(ffi::PyBUF_FORMAT) {
            true => {
                let format = format_of(handle.dtype(), Placement::of(&handle)).or_raise()?;
                Some(CString::new(format).map_err(|e| PyValueError::new_err(e.to_string()))?)
            }
            false => None,
        },
    };
    let mut exports = array.exports.borrow_mut();
    if exports.as_ref().is_some_and(|e| e.overwritten) {
        return Err(overwritten(slf));
    }
    let layout = exports.get_or_insert_default().keep(layout);

    let dims = |values: &[isize]| match values.is_empty() {
        true => ptr::null_mut(),
        false => values.as_ptr().cast_mut(),
    };
    view.buf = handle.data_ptr().cast();
    view.suboffsets = ptr::null_mut();
    view.itemsize = handle.itemsize() as isize;
    let writeable = has.contains(ArrayFlags::WRITEABLE)
        && !this(slf).borrow().flags().contains(ArrayFlags::WARN_ON_WRITE);
    view.readonly = c_int::from(!writeable);
    view.internal = ptr::null_mut();
    view.len = handle.nbytes() as isize;
    view.format = match &layout.format {
        Some(format) if wants(ffi::PyBUF_FORMAT) => format.as_ptr().cast_mut() as *mut c_char,
        _ => ptr::null_mut(),
    };
    (view.ndim, view.shape) = match wants(ffi::PyBUF_ND) {
        true => (handle.ndim() as c_int, dims(&layout.shape)),
        false => (0, ptr::null_mut()),
    };
    view.strides = match wants(ffi::PyBUF_STRIDES) {
        true => dims(&layout.strides),
        false => ptr::null_mut(),
    };
    view.obj = slf.clone().into_ptr();
    Ok(())
}

/// The strides as others expect them: those of axes of length one, which mean nothing in NumPy, fit
/// to the rest if the array is contiguous.
fn exported_strides(handle: &NdArray, fortran: bool) -> Vec<isize> {
    let shape = handle.shape();
    let mut strides = handle.strides().to_vec();
    let mut step = handle.itemsize() as isize;
    let mut next = |axis: usize| {
        strides[axis] = step;
        step = step.wrapping_mul(shape[axis] as isize);
    };
    if handle.is_c_contiguous() && !(fortran && handle.is_f_contiguous()) {
        (0..shape.len()).rev().for_each(&mut next);
    } else if handle.is_f_contiguous() {
        (0..shape.len()).for_each(&mut next);
    }
    strides
}

/// A block of memory that belongs to another object (`PyArray_Chunk`).
pub struct Chunk {
    pub pointer: *mut u8,
    pub len: usize,
    pub writeable: bool,
    /// The object, or the one a `memoryview` was made from.
    pub base: Py<PyAny>,
    /// What keeps the memory where it is.
    pub owner: Py<PyAny>,
}

impl Chunk {
    /// The memory of an object, writeable if the object permits it; `None` for `None`
    /// (`PyArray_BufferConverter`).
    pub fn of(object: &Object<'_>) -> PyResult<Option<Chunk>> {
        if object.is_none() {
            return Ok(None);
        }
        let any = ffi::PyBUF_ANY_CONTIGUOUS;
        let (view, writeable) = match request(object, any | ffi::PyBUF_WRITABLE) {
            Ok(view) => (view, true),
            Err(_) => (request(object, any)?, false),
        };
        let base = match object.cast::<PyMemoryView>() {
            Ok(view) => view.getattr("obj")?,
            Err(_) => object.clone(),
        };
        let base = if base.is_none() { object.clone() } else { base };
        let owner = owner(object, &base)?;
        Ok(Some(Chunk { pointer: view.0, len: view.1, writeable, base: base.unbind(), owner }))
    }

    /// The memory of an object that exports it as plain bytes, writeable if the object permits it.
    pub fn plain(object: &Object<'_>) -> PyResult<Chunk> {
        let (view, writeable) = match request(object, ffi::PyBUF_WRITABLE) {
            Ok(view) => (view, true),
            Err(_) => (request(object, ffi::PyBUF_SIMPLE)?, false),
        };
        let base = object.clone().unbind();
        let owner = owner(object, object)?;
        Ok(Chunk { pointer: view.0, len: view.1, writeable, base, owner })
    }

    /// The memory of an object that exports it as plain bytes.
    pub fn simple(object: &Object<'_>) -> Option<Chunk> {
        let (pointer, len) = request(object, ffi::PyBUF_SIMPLE).ok()?;
        let base = object.clone().unbind();
        let owner = base.clone_ref(object.py());
        Some(Chunk { pointer, len, writeable: false, base, owner })
    }
}

/// The object that keeps the memory of `object` where it is, where `base` is the object it comes
/// from. An array of a `bytearray` keeps a `memoryview` of it. NumPy keeps only the object, and is
/// left with memory that was freed when that is resized.
///
/// Files in memory (`mmap`, and with it `SharedMemory`) can be closed like in NumPy, because that is
/// how they are used. The array must not be used after that.
fn owner(object: &Object<'_>, base: &Object<'_>) -> PyResult<Py<PyAny>> {
    // SAFETY: the types of live objects.
    let may_move = unsafe {
        let functions = (*ffi::Py_TYPE(object.as_ptr())).tp_as_buffer;
        !functions.is_null() && (*functions).bf_releasebuffer.is_some()
    };
    if !may_move || &*base.get_type().fully_qualified_name()?.to_cow()? == "mmap.mmap" {
        return Ok(base.clone().unbind());
    }
    Ok(PyMemoryView::from(object)?.into_any().unbind())
}

/// Can the memory of the object be written to? The last question of `_IsWriteable` in `common.c`.
pub fn is_writeable(object: &Object<'_>) -> bool {
    request(object, ffi::PyBUF_WRITABLE).is_ok()
}

/// Address and length of the memory. The buffer is released at once, see [`owner`].
fn request(object: &Object<'_>, flags: c_int) -> PyResult<(*mut u8, usize)> {
    let mut view = std::mem::MaybeUninit::<ffi::Py_buffer>::uninit();
    // SAFETY: Python fills the view unless it fails, and it is released once.
    unsafe {
        if ffi::PyObject_GetBuffer(object.as_ptr(), view.as_mut_ptr(), flags) != 0 {
            return Err(PyErr::fetch(object.py()));
        }
        let mut view = view.assume_init();
        let memory = (view.buf.cast::<u8>(), view.len as usize);
        ffi::PyBuffer_Release(&mut view);
        Ok(memory)
    }
}
