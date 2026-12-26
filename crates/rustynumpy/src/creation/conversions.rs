//! Arrays from other arrays and from bytes, with a certain dtype and layout in memory
//! (`numpy/_core/_asarray.py`, `numpy/lib/_function_base_impl.py`).

use crate::args::{IntoView, options::options};
use crate::array::with_axes_of;
use crate::error::Result;
use crate::{Array, ArrayLike, ArrayView, DType, IntoDType, calls};
use rustynumpy_core as engine;
use rustynumpy_core::{Error, Order};

/// `np.copy(a)`: an array that shares its memory with no other one, with the elements in the same
/// order in memory.
///
/// This is rarely necessary, since arrays never see changes of others.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn copy(a: impl ArrayLike) -> Result<Array> {
    Ok(a.asarray().duplicate()?)
}

/// `np.array(a, dtype, order=order, copy=None)`: only copies the elements if they have another dtype
/// or order.
fn converted<'a>(
    a: ArrayView<'a>,
    dtype: Option<&DType>,
    order: Order,
) -> engine::Result<ArrayView<'a>> {
    let has_order = match order {
        Order::C => a.is_c_contiguous(),
        Order::F => a.is_f_contiguous(),
        Order::Any | Order::Keep => true,
    };
    let has_dtype = match dtype {
        Some(dtype) => calls::adapt(&a, dtype)? == a.raw().dtype,
        None => true,
    };
    match has_order && has_dtype {
        true => Ok(a),
        false => Ok(calls::copy(&a, dtype, order)?.into()),
    }
}

/// `np.array(a, ndmin=ndim, copy=None)`: puts axes of length 1 in front if there are too few.
pub(crate) fn with_ndmin<'a>(a: &ArrayView<'a>, ndim: usize) -> engine::Result<ArrayView<'a>> {
    let mut shape = crate::dims_of(a.shape());
    while shape.len() < ndim {
        shape.insert(0, 1);
    }
    a.reshaped(&shape)
}

/// `np.ascontiguousarray(a, dtype)`: the array with its elements one after the other in memory, in
/// C order. This only copies them if they are not. The array has at least one dimension.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::array([[1, 2], [3, 4]]).t();
/// assert!(!a.is_c_contiguous());
/// assert!(np::ascontiguousarray(&a, ())?.is_c_contiguous());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be converted to the dtype, or there is not enough memory.
#[track_caller]
pub fn ascontiguousarray<'a>(a: impl IntoView<'a>, dtype: impl IntoDType) -> Result<ArrayView<'a>> {
    let a = converted(a.into_view(), dtype.into_dtype()?.as_ref(), Order::C)?;
    Ok(with_ndmin(&a, 1)?)
}

/// `np.asfortranarray(a, dtype)`: the array with its elements one after the other in memory, in
/// Fortran order. This only copies them if they are not. The array has at least one dimension.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::asfortranarray([[1, 2], [3, 4]], ())?;
/// assert_eq!(a.strides(), [8, 16]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the elements cannot be converted to the dtype, or there is not enough memory.
#[track_caller]
pub fn asfortranarray<'a>(a: impl IntoView<'a>, dtype: impl IntoDType) -> Result<ArrayView<'a>> {
    let a = converted(a.into_view(), dtype.into_dtype()?.as_ref(), Order::F)?;
    Ok(with_ndmin(&a, 1)?)
}

/// `np.require(a, dtype, requirements)`: an array with a certain dtype and layout in memory, for
/// functions of other languages. This only copies the elements if necessary.
///
/// ```
/// # use rustynumpy as np;
/// let a = np::require([[1, 2], [3, 4]], np::float32, ["F", "ALIGNED"])?;
/// assert_eq!(a.strides(), [4, 8]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// | | |
/// |---|---|
/// | `"C"`, `"C_CONTIGUOUS"`, `"CONTIGUOUS"` | C order without gaps |
/// | `"F"`, `"F_CONTIGUOUS"`, `"FORTRAN"` | Fortran order without gaps |
/// | `"A"`, `"ALIGNED"` | each element lies where the processor wants it |
/// | `"W"`, `"WRITEABLE"`, `"O"`, `"OWNDATA"`, `"E"`, `"ENSUREARRAY"` | true for every [`Array`] |
///
/// # Errors
/// If there is no such requirement, both orders are required, or the elements cannot be converted
/// to the dtype.
#[track_caller]
pub fn require<'a>(
    a: impl IntoView<'a>,
    dtype: impl IntoDType,
    requirements: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<Array> {
    let (mut c, mut f, mut aligned) = (false, false, false);
    for requirement in requirements {
        let name = requirement.as_ref().to_uppercase();
        match &name[..] {
            "C" | "C_CONTIGUOUS" | "CONTIGUOUS" => c = true,
            "F" | "F_CONTIGUOUS" | "FORTRAN" => f = true,
            "A" | "ALIGNED" => aligned = true,
            "W" | "WRITEABLE" | "O" | "OWNDATA" | "E" | "ENSUREARRAY" => {}
            _ => return Err(Error::new(engine::ErrorKind::Key, format!("'{name}'")))?,
        }
    }
    let order = match (c, f) {
        (true, true) => return Err(Error::value("Cannot specify both \"C\" and \"F\" order"))?,
        (true, false) => Order::C,
        (false, true) => Order::F,
        (false, false) => Order::Any,
    };
    let a = converted(a.into_view(), dtype.into_dtype()?.as_ref(), order)?;
    match aligned && !a.flags().aligned {
        true => Ok(calls::copy(&a, None, order)?),
        false => Ok(a.into_owned()),
    }
}

/// `np.asarray_chkfinite(a)`: the array as it is, if it contains neither infinities nor NaN.
///
/// ```
/// # use rustynumpy as np;
/// assert_eq!(np::asarray_chkfinite([1.0, 2.0])?, [1.0, 2.0]);
/// assert!(np::asarray_chkfinite([1.0, np::nan]).is_err());
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is such an element.
#[track_caller]
pub fn asarray_chkfinite<'a>(a: impl IntoView<'a>) -> Result<ArrayView<'a>> {
    let a = a.into_view();
    if a.dtype().kind().is_inexact() && !crate::isfinite(&a)?.all(())?.truth()? {
        return Err(Error::value("array must not contain infs or NaNs"))?;
    }
    Ok(a)
}

options! {
    /// Options of [`np::frombuffer`](crate::frombuffer). The dtype can also be given directly.
    FromBuffer from dtype {
        /// `dtype=`: what the bytes mean, `np::float64` by default.
        dtype: dtype;
        /// `count=`: how many elements to use. By default these are all of them.
        count: integer = -1;
        /// `offset=`: where to begin, in bytes.
        offset: integer;
    }
}

/// `np.frombuffer(buffer, dtype, count, offset)`: bytes as elements of an array. They are borrowed,
/// not copied.
///
/// ```
/// # use rustynumpy as np;
/// let bytes = [1, 0, 2, 0, 3, 0];
/// assert_eq!(np::frombuffer(&bytes, "<u2")?, [1, 2, 3]);
/// assert_eq!(np::frombuffer(&bytes, np::FromBuffer::new().dtype(">u2").offset(3).count(1))?, [3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This is the inverse of [`tobytes`](ArrayView::tobytes). For bytes that belong to something else,
/// such as a file that is mapped into memory, use [`Array::from_owner`] and
/// [`view_as`](ArrayView::view_as).
///
/// # Errors
/// If the bytes are not enough, or no whole number of elements.
#[track_caller]
pub fn frombuffer<'a>(buffer: &'a [u8], options: impl Into<FromBuffer>) -> Result<ArrayView<'a>> {
    Ok(elements_of(buffer, &options.into())?)
}

fn elements_of<'a>(buffer: &'a [u8], options: &FromBuffer) -> engine::Result<ArrayView<'a>> {
    let dtype = options.dtype.get()?.cloned().unwrap_or(crate::float64);
    if dtype.engine().has_refs() {
        return Err(Error::value(
            "cannot create an OBJECT array from memory buffer",
        ));
    }
    if dtype.engine().is_unsized() || dtype.itemsize() == 0 {
        return Err(Error::value("itemsize cannot be zero in type"));
    }
    let bytes = usize::try_from(options.offset)
        .ok()
        .and_then(|offset| buffer.get(offset..))
        .ok_or_else(|| {
            Error::value(format!(
                "offset must be non-negative and no greater than buffer length ({})",
                buffer.len()
            ))
        })?;
    let count = match usize::try_from(options.count) {
        Ok(count) => count,
        Err(_) if bytes.len().is_multiple_of(dtype.itemsize()) => bytes.len() / dtype.itemsize(),
        Err(_) => {
            return Err(Error::value(
                "buffer size must be a multiple of element size",
            ));
        }
    };
    let bytes = count
        .checked_mul(dtype.itemsize())
        .and_then(|size| bytes.get(..size))
        .ok_or_else(|| Error::value("buffer is smaller than requested size"))?;
    // Elements that are arrays become more axes.
    let (shape, dtype) = with_axes_of(&[count as isize], dtype.engine());
    calls::view_as(&ArrayView::of_slice(bytes), &DType::new(dtype)?)?.reshaped(&shape)
}
