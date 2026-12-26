//! The buffer protocol (`buffer.c`).

use super::ctors::{Memory, view_memory};
use crate::descr::class_storage;
use crate::prelude::*;
use crate::scalar;
use crate::support::{type_name_of, warn_with};
use pyo3::exceptions::*;
use rustynumpy_core::dims::MAXDIMS;
use rustynumpy_core::dtype::{ByteOrder, ByteOrderChange, DTypeClass};
use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::ptr::null_mut;

/// The description of an array's memory that `Py_buffer`s point into.
///
/// Consumers may keep using it for as long as they hold the array, and there is no
/// way to tell when they are done with it. So every array collects the different
/// descriptions it gave out in a list, starting with the latest.
struct Info {
    format: Option<CString>,
    ndim: usize,
    /// The shape, followed by the strides.
    layout: Box<[isize]>,
    next: Option<Box<Info>>,
}

impl Info {
    /// What to put in the view of an array.
    fn of_array(slf: &Arr<'_>, flags: c_int) -> PyResult<Info> {
        let (ndim, shape) = (slf.ndim(), slf.dims());
        let has = |flag| slf.flags().contains(flag);
        let wants_f = asks_for(flags, ffi::PyBUF_F_CONTIGUOUS) && has(ArrayFlags::F_CONTIGUOUS);
        // The strides of axes of length one are arbitrary, but not every consumer
        // knows that. Unlike new arrays, these have strides of zero next to an axis
        // without elements.
        let mut strides = Dims::from_slice(slf.strides());
        let mut stride = slf.itemsize() as isize;
        let mut contiguous = |axis: usize| {
            strides[axis] = stride;
            stride *= shape[axis];
        };
        if has(ArrayFlags::C_CONTIGUOUS) && !wants_f {
            (0..ndim).rev().for_each(&mut contiguous);
        } else if has(ArrayFlags::F_CONTIGUOUS) {
            (0..ndim).for_each(&mut contiguous);
        }
        let format = asks_for(flags, ffi::PyBUF_FORMAT)
            .then(|| Format::describe(slf.dtype(), Some(slf)))
            .transpose()?;
        Ok(Info {
            format,
            ndim,
            layout: shape.iter().chain(&strides).copied().collect(),
            next: None,
        })
    }

    /// Whether two descriptions agree, ignoring a missing format.
    fn matches(&self, other: &Info) -> bool {
        let same_format = match (&self.format, &other.format) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        same_format && self.ndim == other.ndim && self.layout == other.layout
    }

    fn format_ptr(&self) -> *mut c_char {
        self.format
            .as_ref()
            .map_or(null_mut(), |format| format.as_ptr().cast_mut())
    }
}

/// Added to the pointers to [`Info`]s, to recognise objects of extension modules
/// that were compiled with a shorter struct.
const TAG: usize = 3;

/// The list that a tagged pointer stands for, which may be empty.
fn untag(tagged: *mut c_void, owner: &Obj<'_>) -> PyResult<*mut Info> {
    if tagged.is_null() {
        return Ok(null_mut());
    }
    if tagged as usize & 7 != TAG {
        return Err(PyRuntimeError::new_err(format!(
            "Object of type {} appears to be C subclassed NumPy array, void scalar, or allocated in a non-standard \
             way. NumPy reserves the right to change the size of these structures. Projects are required to take this \
             into account by either recompiling against a specific NumPy version or padding the struct and enforcing a \
             maximum NumPy version.",
            owner.get_type().str()?
        )));
    }
    Ok(tagged.wrapping_byte_sub(TAG).cast())
}

/// Finds or adds a description in the list at `slot` (`_buffer_get_info`).
///
/// # Safety
/// `slot` must be the buffer information of the living object `owner`.
unsafe fn remember<'a>(
    slot: *mut *mut c_void,
    owner: &'a Obj<'_>,
    info: Info,
) -> PyResult<&'a Info> {
    // SAFETY: the list only changes here, with the interpreter lock held, and its
    // nodes stay where they are until the object dies.
    unsafe {
        let first = untag(*slot, owner)?;
        let mut old = first.as_mut();
        if old.as_ref().is_some_and(|old| !info.matches(old)) {
            // Arrays that are contiguous in both orders alternate between two.
            old = old
                .and_then(|old| old.next.as_deref_mut())
                .filter(|next| info.ndim > 1 && info.matches(next));
        }
        if let Some(old) = old {
            if old.format.is_none() {
                old.format = info.format;
            }
            return Ok(old);
        }
        let next = (!first.is_null()).then(|| Box::from_raw(first));
        let node = Box::into_raw(Box::new(Info { next, ..info }));
        *slot = node.wrapping_byte_add(TAG).cast();
        Ok(&*node)
    }
}

/// Frees the buffer information of an object (`_buffer_info_free`).
///
/// # Safety
/// Only during deallocation, with what the object holds.
pub unsafe fn release_info(tagged: *mut c_void) {
    if tagged as usize & 7 == TAG {
        let first = tagged.wrapping_byte_sub(TAG).cast::<Info>();
        // SAFETY: guaranteed by the caller.
        let mut next = unsafe { Some(Box::from_raw(first)) };
        // A loop, because dropping a long list would recurse.
        while let Some(mut info) = next {
            next = info.next.take();
        }
    }
}

/// Builds PEP 3118 format strings.
struct Format<'a, 'py> {
    text: Vec<u8>,
    /// The byte order in effect at the end of the text.
    order: u8,
    /// The distance from the start of the element.
    offset: usize,
    /// The array that is described; scalars are always aligned.
    array: Option<&'a Arr<'py>>,
}

impl Format<'_, '_> {
    fn describe(dtype: &DType, array: Option<&Arr<'_>>) -> PyResult<CString> {
        let mut format = Format {
            text: Vec::new(),
            order: b'@',
            offset: 0,
            array,
        };
        format.add(dtype, true)?;
        CString::new(format.text).map_err(|_| PyValueError::new_err("invalid field name"))
    }

    fn switch_order(&mut self, order: u8) {
        if self.order != order {
            self.text.push(order);
            self.order = order;
        }
    }

    /// Whether the current field is aligned in all elements
    /// (`_is_natively_aligned_at`).
    fn is_aligned(&self, dtype: &DType, whole: bool) -> bool {
        let Some(array) = self.array else { return true };
        if whole {
            return array.flags().contains(ArrayFlags::ALIGNED);
        }
        let aligned = |distance: usize| distance.is_multiple_of(dtype.alignment());
        aligned(array.data() as usize)
            && aligned(self.offset)
            && aligned(dtype.itemsize())
            && array
                .dims()
                .iter()
                .zip(array.strides())
                .all(|(&n, &stride)| n <= 1 || aligned(stride.unsigned_abs()))
    }

    /// Appends a dtype (`_buffer_format_string`). `whole` says that it is the
    /// dtype of the array itself.
    fn add(&mut self, dtype: &DType, whole: bool) -> PyResult<()> {
        if let Some((base, shape)) = dtype.subarray_info() {
            let lengths: Vec<_> = shape.iter().map(isize::to_string).collect();
            self.text.extend(format!("({})", lengths.join(",")).bytes());
            let start = self.offset;
            self.add(base, false)?;
            self.offset = start + (self.offset - start) * shape.iter().product::<isize>() as usize;
            return Ok(());
        }
        if let Some(fields) = dtype.any_fields() {
            self.text.extend(b"T{");
            let start = self.offset;
            for field in fields {
                let offset = start + field.offset;
                if self.offset > offset {
                    return Err(PyValueError::new_err(
                        "dtypes with overlapping or out-of-order fields are not representable as buffers. Consider \
                         reordering the fields.",
                    ));
                }
                self.text
                    .extend(std::iter::repeat_n(b'x', offset - self.offset));
                self.offset = offset;
                self.add(&field.dtype, false)?;
                if field.name.contains(':') {
                    return Err(PyValueError::new_err(
                        "':' is not an allowed character in buffer field names",
                    ));
                }
                self.text.extend(format!(":{}:", field.name).bytes());
            }
            self.text.push(b'}');
            return Ok(());
        }
        let num = dtype.num();
        let native_only = matches!(num, TypeNum::LongDouble | TypeNum::CLongDouble);
        let mut standard_size = true;
        let aligned = self.is_aligned(dtype, whole);
        self.offset += dtype.itemsize();
        match dtype.byteorder() {
            ByteOrder::NotApplicable => {}
            ByteOrder::Native | ByteOrder::Explicit if aligned => {
                standard_size = false;
                self.switch_order(b'@');
            }
            ByteOrder::Native | ByteOrder::Explicit if native_only => {
                standard_size = false;
                self.switch_order(b'^');
            }
            order => {
                self.switch_order(order.char());
                if native_only {
                    return Err(PyValueError::new_err(format!(
                        "cannot expose native-only dtype '{}' in non-native byte order '{}' via buffer interface",
                        dtype.char() as char,
                        order.char() as char
                    )));
                }
            }
        }
        let size = dtype.itemsize();
        match num {
            // The standard size of `l` is four bytes.
            TypeNum::Long if standard_size => self.text.push(b'q'),
            TypeNum::ULong if standard_size => self.text.push(b'Q'),
            TypeNum::String => self.text.extend(format!("{size}s").bytes()),
            TypeNum::Unicode => self.text.extend(format!("{}w", size / 4).bytes()),
            TypeNum::Void => self.text.extend(format!("{size}x").bytes()),
            TypeNum::Object => self.text.push(b'O'),
            num => match number_format(num) {
                Some(format) => self.text.extend(format.to_bytes()),
                None => {
                    let name = if num.is_legacy() {
                        (dtype.char() as char).to_string()
                    } else {
                        let class = class_storage(DTypeClass::Num(num)).as_ptr();
                        // SAFETY: the name of a type that lives forever.
                        let name = unsafe { CStr::from_ptr((*class).tp_name) };
                        name.to_string_lossy().into_owned()
                    };
                    return Err(PyValueError::new_err(format!(
                        "cannot include dtype '{name}' in a buffer"
                    )));
                }
            },
        }
        Ok(())
    }
}

/// The native format of a type of numbers.
fn number_format(num: TypeNum) -> Option<&'static CStr> {
    Some(match num {
        TypeNum::Bool => c"?",
        TypeNum::Byte => c"b",
        TypeNum::UByte => c"B",
        TypeNum::Short => c"h",
        TypeNum::UShort => c"H",
        TypeNum::Int => c"i",
        TypeNum::UInt => c"I",
        TypeNum::Long => c"l",
        TypeNum::ULong => c"L",
        TypeNum::LongLong => c"q",
        TypeNum::ULongLong => c"Q",
        TypeNum::Half => c"e",
        TypeNum::Float => c"f",
        TypeNum::Double => c"d",
        TypeNum::LongDouble => c"g",
        TypeNum::CFloat => c"Zf",
        TypeNum::CDouble => c"Zd",
        TypeNum::CLongDouble => c"Zg",
        _ => return None,
    })
}

fn asks_for(flags: c_int, wanted: c_int) -> bool {
    flags & wanted == wanted
}

/// `bf_getbuffer` of arrays.
///
/// # Safety
/// `view` must be null or writable.
pub unsafe fn array_getbuffer(
    slf: &Arr<'_>,
    view: *mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    let has = |flag| slf.flags().contains(flag);
    let fail = |message: &'static str| Err(PyValueError::new_err(message));
    if asks_for(flags, ffi::PyBUF_C_CONTIGUOUS) && !has(ArrayFlags::C_CONTIGUOUS) {
        return fail("ndarray is not C-contiguous");
    }
    if asks_for(flags, ffi::PyBUF_F_CONTIGUOUS) && !has(ArrayFlags::F_CONTIGUOUS) {
        return fail("ndarray is not Fortran contiguous");
    }
    if asks_for(flags, ffi::PyBUF_ANY_CONTIGUOUS)
        && !has(ArrayFlags::C_CONTIGUOUS)
        && !has(ArrayFlags::F_CONTIGUOUS)
    {
        return fail("ndarray is not contiguous");
    }
    if !asks_for(flags, ffi::PyBUF_STRIDES) && !has(ArrayFlags::C_CONTIGUOUS) {
        // The consumer would assume that it is.
        return fail("ndarray is not C-contiguous");
    }
    if asks_for(flags, ffi::PyBUF_WRITEABLE) {
        slf.require_writeable("buffer source array")?;
    }
    if view.is_null() {
        return fail("NULL view in getbuffer");
    }
    // SAFETY: the array is alive, and `view` is writable.
    unsafe {
        let slot = &raw mut (*slf.as_array_ptr()).buffer_info;
        // Reports corrupted information before anything else can fail.
        untag(*slot, slf)?;
        let info = remember(slot, slf, Info::of_array(slf, flags)?)?;
        let has_shape = asks_for(flags, ffi::PyBUF_ND);
        let axes = |wanted: bool, start: usize| match wanted && info.ndim > 0 {
            true => info.layout[start..].as_ptr().cast_mut(),
            false => null_mut(),
        };
        let itemsize = slf.itemsize();
        view.write(ffi::Py_buffer {
            buf: slf.data().cast(),
            obj: slf.clone().into_ptr(),
            len: (slf.size() * itemsize) as isize,
            itemsize: itemsize as isize,
            // Writing to the memory should at least require a cast.
            readonly: (!has(ArrayFlags::WRITEABLE) || has(ArrayFlags::WARN_ON_WRITE)).into(),
            ndim: if has_shape { info.ndim as c_int } else { 0 },
            format: if asks_for(flags, ffi::PyBUF_FORMAT) {
                info.format_ptr()
            } else {
                null_mut()
            },
            shape: axes(has_shape, 0),
            strides: axes(asks_for(flags, ffi::PyBUF_STRIDES), info.ndim),
            suboffsets: null_mut(),
            internal: null_mut(),
        });
    }
    Ok(())
}

/// `bf_getbuffer` of array scalars other than `bytes_`, which is that of `bytes`.
///
/// # Safety
/// `view` must be writable.
pub unsafe fn scalar_getbuffer(
    slf: &Obj<'_>,
    view: *mut ffi::Py_buffer,
    flags: c_int,
) -> PyResult<()> {
    static EIGHT: isize = 8;
    let with_format = asks_for(flags, ffi::PyBUF_FORMAT);
    let num = scalar::typenum_of(slf);
    if num.is_none_or(TypeNum::is_user) && with_format {
        return Err(PyTypeError::new_err(format!(
            "NumPy scalar {} can only exported as a buffer without format.",
            slf.repr()?
        )));
    }
    if asks_for(flags, ffi::PyBUF_WRITEABLE) {
        return Err(PyBufferError::new_err("scalar buffer is readonly"));
    }
    let Some(num) = num else {
        return Err(PyTypeError::new_err("expected an array scalar"));
    };
    let is_time = matches!(num, TypeNum::Datetime | TypeNum::Timedelta);
    // SAFETY: the type number determines the layout, and `view` is writable.
    unsafe {
        let (size, format) = match num {
            TypeNum::Unicode => {
                let scalar = slf.as_ptr().cast::<scalar::UnicodeScalarObject>();
                let len = ffi::PyUnicode_GetLength(slf.as_ptr()) as usize;
                if with_format && (*scalar).buffer_fmt.is_null() {
                    let text = CString::new(format!("{len}w")).expect("no zeros in a number");
                    let bytes = text.as_bytes_with_nul();
                    let copy = ffi::PyMem_Malloc(bytes.len()).cast::<u8>();
                    if copy.is_null() {
                        return Err(PyMemoryError::new_err(()));
                    }
                    copy.copy_from_nonoverlapping(bytes.as_ptr(), bytes.len());
                    (*scalar).buffer_fmt = copy.cast();
                }
                (4 * len, (*scalar).buffer_fmt)
            }
            TypeNum::Void => {
                let void = slf.as_ptr().cast::<scalar::VoidScalarObject>();
                let descr = scalar::api::descr_of(slf)?;
                let format = if with_format {
                    let format = Format::describe(descr.dtype(), None)?;
                    let info = Info {
                        format: Some(format),
                        ndim: 0,
                        layout: Box::new([]),
                        next: None,
                    };
                    remember(&raw mut (*void).buffer_info, slf, info)?.format_ptr()
                } else {
                    null_mut()
                };
                (descr.dtype().itemsize(), format)
            }
            TypeNum::User(_) => (scalar::api::descr_of(slf)?.dtype().itemsize(), null_mut()),
            _ if is_time => (8, c"B".as_ptr().cast_mut()),
            num => (
                num.itemsize(),
                number_format(num).map_or(null_mut(), |format| format.as_ptr().cast_mut()),
            ),
        };
        view.write(ffi::Py_buffer {
            buf: scalar::api::data_of(slf)?.cast(),
            obj: slf.clone().into_ptr(),
            len: size as isize,
            itemsize: if is_time { 1 } else { size as isize },
            readonly: 1,
            ndim: is_time.into(),
            format: if with_format { format } else { null_mut() },
            shape: if is_time {
                (&raw const EIGHT).cast_mut()
            } else {
                null_mut()
            },
            strides: null_mut(),
            suboffsets: null_mut(),
            internal: null_mut(),
        });
    }
    Ok(())
}

/// The dtype for a format string (`_descriptor_from_pep3118_format`).
pub fn dtype_from_format<'py>(py: Python<'py>, format: &str) -> PyResult<Descr<'py>> {
    if let Some(dtype) = simple_format(format) {
        return Ok(PyDescr::from_dtype(py, &dtype));
    }
    // Spaces only matter in field names.
    let mut in_name = false;
    let format: String = format
        .chars()
        .filter(|&c| {
            in_name ^= c == ':';
            in_name || !(c.is_ascii_whitespace() || c == '\x0b')
        })
        .collect();
    let descr = imported!(py, "._core._internal", "_dtype_from_pep3118")?
        .call1((&format,))
        .map_err(|cause| {
            let err = PyValueError::new_err(format!(
                "'{format}' is not a valid PEP 3118 buffer format string"
            ));
            err.set_cause(py, Some(cause));
            err
        })?;
    descr.cast_into().map_err(|_| {
        PyRuntimeError::new_err(format!(
            "internal error: numpy._core._internal._dtype_from_pep3118 did not return a valid dtype, got {format}"
        ))
    })
}

/// Formats of a single number (`_descriptor_from_pep3118_format_fast`). The dtype keeps
/// the character for the byte order, unlike what `np.dtype` makes of the same text.
fn simple_format(format: &str) -> Option<DType> {
    let (mut order, mut native, mut num) = (ByteOrderChange::Ignore, true, None);
    let mut codes = format.bytes();
    while let Some(code) = codes.next() {
        match code {
            b'@' | b'^' => (order, native) = (ByteOrderChange::Ignore, true),
            b'=' => (order, native) = (ByteOrderChange::Ignore, false),
            b'<' => (order, native) = (ByteOrderChange::Little, false),
            b'>' | b'!' => (order, native) = (ByteOrderChange::Big, false),
            _ if num.is_some() => return None,
            b'Z' => num = Some(number_code(codes.next()?, native, true)?),
            code => num = Some(number_code(code, native, false)?),
        }
    }
    Some(DType::builtin(num?).new_byteorder(order))
}

/// `_pep3118_letter_to_type`. Standard sizes differ from native ones for `l` and `L`.
fn number_code(code: u8, native: bool, complex: bool) -> Option<TypeNum> {
    let integer = |native_num, size, signed| match native {
        true => Some(native_num),
        false => TypeNum::integer(size, signed),
    };
    Some(match code {
        b'?' => TypeNum::Bool,
        b'b' => TypeNum::Byte,
        b'B' => TypeNum::UByte,
        b'h' => integer(TypeNum::Short, 2, true)?,
        b'H' => integer(TypeNum::UShort, 2, false)?,
        b'i' => integer(TypeNum::Int, 4, true)?,
        b'I' => integer(TypeNum::UInt, 4, false)?,
        b'l' => integer(TypeNum::Long, 4, true)?,
        b'L' => integer(TypeNum::ULong, 4, false)?,
        b'q' => integer(TypeNum::LongLong, 8, true)?,
        b'Q' => integer(TypeNum::ULongLong, 8, false)?,
        b'n' if native => TypeNum::INTP,
        b'N' if native => TypeNum::UINTP,
        b'e' => TypeNum::Half,
        b'f' if complex => TypeNum::CFloat,
        b'f' => TypeNum::Float,
        b'd' if complex => TypeNum::CDouble,
        b'd' => TypeNum::Double,
        b'g' if native && complex => TypeNum::CLongDouble,
        b'g' if native => TypeNum::LongDouble,
        _ => return None,
    })
}

/// Holds a buffer for as long as its description is needed.
struct View(ffi::Py_buffer);

impl Drop for View {
    fn drop(&mut self) {
        // SAFETY: filled by `PyObject_GetBuffer` and released once.
        unsafe { ffi::PyBuffer_Release(&mut self.0) }
    }
}

/// An array around the memory of a `memoryview` (`_array_from_buffer_3118`).
pub fn from_memoryview<'py>(memoryview: &Obj<'py>) -> PyResult<Arr<'py>> {
    let py = memoryview.py();
    let mut view = View(ffi::Py_buffer::new());
    // SAFETY: the struct is only used if the call succeeds.
    if unsafe { ffi::PyObject_GetBuffer(memoryview.as_ptr(), &mut view.0, ffi::PyBUF_FULL_RO) } < 0
    {
        return Err(PyErr::fetch(py));
    }
    let view = &view.0;
    if !view.suboffsets.is_null() {
        return Err(PyBufferError::new_err(
            "NumPy currently does not support importing buffers which include suboffsets as they are not \
             compatible with the NumPy memory layout without a copy.  Consider copying the original before trying \
             to convert it to a NumPy array.",
        ));
    }
    let mut nd = view.ndim;
    // SAFETY: null or a C string that the view keeps alive.
    let format =
        (!view.format.is_null()).then(|| unsafe { CStr::from_ptr(view.format) }.to_string_lossy());
    let mut descr = match &format {
        Some(format) => dtype_from_format(py, format)?,
        None => PyDescr::from_dtype(py, &DType::bytes(view.itemsize as usize)),
    };
    if descr.dtype().itemsize() as isize != view.itemsize {
        let exporter = memoryview.getattr("obj")?;
        let ty = exporter.get_type();
        if !crate::descr::is_ctypes_type(&ty)? {
            return Err(PyRuntimeError::new_err(format!(
                "Item size {} for PEP 3118 buffer format string {} does not match the dtype {} item size {}.",
                view.itemsize,
                format.unwrap_or_default(),
                descr.dtype().num().char() as char,
                descr.dtype().itemsize()
            )));
        }
        warn_with(
            py.get_type::<PyRuntimeWarning>().as_any(),
            "A builtin ctypes object gave a PEP3118 format string that does not match its itemsize, so a best-guess \
             will be made of the data type. Newer versions of python may behave correctly.",
            1,
        )?;
        // A union or a struct with bit fields; ask the type itself.
        nd = 0;
        descr = crate::descr::construct::from_object(ty.as_any(), false)?;
        if descr.dtype().itemsize() as isize != view.len {
            return Err(PyRuntimeError::new_err(
                "For the given ctypes object, neither the item size computed from the PEP 3118 buffer format nor \
                 from converting the type to a np.dtype matched the actual size. This is a bug both in python and \
                 numpy",
            ));
        }
    }
    if !(0..=MAXDIMS as c_int).contains(&nd) {
        return Err(PyRuntimeError::new_err(
            "PEP3118 dimensions do not satisfy 0 <= ndim <= NPY_MAXDIMS",
        ));
    }
    let nd = nd as usize;
    let (mut shape, mut strides) = (Dims::new(), Dims::new());
    if !view.shape.is_null() {
        // SAFETY: arrays of `ndim` lengths.
        shape = Dims::from_slice(unsafe { std::slice::from_raw_parts(view.shape, nd) });
        if view.strides.is_null() {
            let mut stride = view.len;
            for &n in &shape {
                if n != 0 {
                    stride /= n;
                }
                strides.push(stride);
            }
        } else {
            // SAFETY: as above.
            strides = Dims::from_slice(unsafe { std::slice::from_raw_parts(view.strides, nd) });
        }
    } else if nd == 1 {
        shape.push(view.len / view.itemsize);
        strides.push(view.itemsize);
    } else if nd > 1 {
        return Err(PyRuntimeError::new_err(
            "ndim computed from the PEP 3118 buffer format is greater than 1, but shape is NULL.",
        ));
    }
    let mut flags = ArrayFlags::BEHAVED;
    flags.set(ArrayFlags::WRITEABLE, view.readonly == 0);
    let memory = Memory {
        data: view.buf.cast(),
        strides: Some(&strides),
        flags,
        base: Some(memoryview.clone()),
        subtype: None,
        finalize: None,
    };
    // SAFETY: the memoryview keeps the memory alive after our own view is
    // released.
    unsafe { view_memory(&descr, &shape, memory) }
}

/// The name of an object's type, for messages about buffers.
pub fn exporter_name(obj: &Obj<'_>) -> String {
    type_name_of(obj)
}
