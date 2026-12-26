//! `np.frombuffer` (`PyArray_FromBuffer` of `multiarray/ctors.c`).

use std::sync::Arc;

use crate::args::{Dims, MAXDIMS, c_strides, checked_nbytes};
use crate::array::NdArray;
use crate::bail;
use crate::dtype::{DType, IntoDType};
use crate::element::Element;
use crate::error::Result;
use crate::storage::Storage;

/// Memory that an array can be made of without copying it: a [`Storage`], a vector, shared or
/// static bytes, or the elements of a contiguous array.
#[derive(Clone)]
pub struct Buffer {
    storage: Storage,
    start: *mut u8,
    len: usize,
    writeable: bool,
    /// Whether the elements lie side by side in C order.
    contiguous: bool,
}

impl From<Storage> for Buffer {
    fn from(storage: Storage) -> Buffer {
        Buffer {
            start: storage.as_ptr(),
            len: storage.nbytes(),
            writeable: storage.is_writeable(),
            contiguous: true,
            storage,
        }
    }
}

impl<T: Element + Send + Sync> From<Vec<T>> for Buffer {
    fn from(v: Vec<T>) -> Buffer {
        Storage::from_vec(v).into()
    }
}

impl From<Arc<[u8]>> for Buffer {
    fn from(bytes: Arc<[u8]>) -> Buffer {
        let (p, n) = (bytes.as_ptr().cast_mut(), bytes.len());
        // SAFETY: the memory is only read and lives as long as this reference to it.
        unsafe { Storage::foreign(p, n, false, Box::new(bytes)) }.into()
    }
}

impl From<&'static [u8]> for Buffer {
    fn from(bytes: &'static [u8]) -> Buffer {
        // SAFETY: the memory is only read and lives forever.
        unsafe { Storage::foreign(bytes.as_ptr().cast_mut(), bytes.len(), false, Box::new(())) }
            .into()
    }
}

impl<const N: usize> From<&'static [u8; N]> for Buffer {
    fn from(bytes: &'static [u8; N]) -> Buffer {
        bytes.as_slice().into()
    }
}

/// The elements of the array, which must be contiguous. The new array shares them.
impl From<&NdArray> for Buffer {
    fn from(a: &NdArray) -> Buffer {
        Buffer {
            storage: a.storage().clone(),
            start: a.data_ptr(),
            len: a.nbytes(),
            writeable: a.is_writeable(),
            contiguous: a.is_c_contiguous(),
        }
    }
}

impl From<NdArray> for Buffer {
    fn from(a: NdArray) -> Buffer {
        (&a).into()
    }
}

/// Options of [`frombuffer_with`].
#[derive(Clone, Debug)]
pub struct FrombufferOpts {
    /// `float64` if there is none.
    pub dtype: Option<DType>,
    /// Number of elements; if it is negative, all that the buffer has.
    pub count: isize,
    /// Where to start, in bytes.
    pub offset: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for FrombufferOpts {
    fn default() -> Self {
        FrombufferOpts { dtype: None, count: -1, offset: 0, __more: () }
    }
}

/// Interpret memory as a one-dimensional array without copying it:
/// `np.frombuffer(buffer, dtype)`.
///
/// The array keeps the memory alive. It cannot be written to if the buffer is read-only.
///
/// ```
/// use rustynumpy_core::raw::frombuffer;
/// let a = frombuffer(b"\x01\x02\x03\x04", ">u2")?;
/// assert_eq!(a.to_vec::<u16>()?, [0x0102, 0x0304]);
/// assert!(!a.is_writeable());
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn frombuffer(buffer: impl Into<Buffer>, dtype: impl IntoDType) -> Result<NdArray> {
    let opts = FrombufferOpts { dtype: Some(dtype.into_dtype()?), ..Default::default() };
    frombuffer_with(buffer, &opts)
}

/// `np.frombuffer(buffer, dtype, count, offset)`
pub fn frombuffer_with(buffer: impl Into<Buffer>, opts: &FrombufferOpts) -> Result<NdArray> {
    let dtype = &opts.dtype.clone().unwrap_or(DType::F64);
    if dtype.is_refcounted() {
        bail!(Value, "cannot create an OBJECT array from memory buffer");
    }
    let itemsize = dtype.itemsize();
    if itemsize == 0 && !dtype.has_fields() {
        bail!(Value, "itemsize cannot be zero in type");
    }
    let buffer = buffer.into();
    if !buffer.contiguous {
        bail!(Value, "ndarray is not C-contiguous");
    }
    if buffer.storage.items_dtype().is_some() {
        // NumPy hands out the addresses of the objects.
        bail!(Type, "Cannot change data-type for array of references.");
    }
    let Some(offset) = usize::try_from(opts.offset).ok().filter(|&o| o <= buffer.len) else {
        bail!(
            Value,
            "offset must be non-negative and no greater than buffer length ({})",
            buffer.len
        );
    };
    let left = buffer.len - offset;
    let count = match usize::try_from(opts.count) {
        Ok(count) => {
            // NumPy does not notice the overflow here, but below.
            if (left as isize) < opts.count.wrapping_mul(itemsize as isize) {
                bail!(Value, "buffer is smaller than requested size");
            }
            count
        }
        Err(_) if itemsize == 0 => bail!(Value, "cannot determine count if itemsize is 0"),
        Err(_) if left % itemsize != 0 => {
            bail!(Value, "buffer size must be a multiple of element size")
        }
        Err(_) => left / itemsize,
    };
    // The dimensions of a subarray dtype become those of the array.
    let mut shape = Dims::from_slice(&[count]);
    let mut dtype = dtype;
    while let Some((base, dims)) = dtype.subarray_parts() {
        shape.extend_from_slice(dims);
        dtype = base;
    }
    if shape.len() > MAXDIMS {
        bail!(Value, "number of dimensions must be within [0, {MAXDIMS}]");
    }
    checked_nbytes(&shape, dtype.itemsize())?;
    let start = buffer.start.wrapping_add(offset);
    let strides = c_strides(&shape, dtype.itemsize());
    // SAFETY: the elements end within the buffer, whose memory is initialised and has no
    // references. All bytes are valid elements of dtypes without references.
    Ok(unsafe {
        let (storage, writeable) = (buffer.storage, buffer.writeable);
        NdArray::from_raw_parts(storage, start, dtype.clone(), shape, strides, writeable)
    })
}
