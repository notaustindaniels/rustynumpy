//! `np.concatenate` (`multiarraymodule.c`).

use super::strides::{common_stride_order, strides_in_order};
use crate::alloc::Allocated;
use crate::dims::{Dims, normalize_axis};
use crate::dtype::{
    DType, OpType, can_cast_pyscalar, can_cast_types, concatenation_dtype, promote_to_class,
    requested_class,
};
use crate::error::{Error, Result};
use crate::flags::{ArrayFlags, Casting, Order};
use crate::raw::RawArray;
use crate::transfer::{self, invalid_cast_error};
use std::borrow::Borrow;

/// Arrays that are to be joined, for hosts that create the result themselves.
///
/// They choose its dtype with [`Concatenation::dtype`] and its strides with
/// [`Concatenation::strides`], or check an existing array with
/// [`Concatenation::check_output`]. Then [`Concatenation::run`] fills it.
pub struct Concatenation<'a, A> {
    arrays: &'a [A],
    /// What the arrays were made from.
    ops: &'a [OpType],
    /// `None` if the arrays are flattened.
    axis: Option<usize>,
    shape: Dims,
}

impl<'a, A: Borrow<RawArray>> Concatenation<'a, A> {
    /// The arrays must fit together, unless they are flattened, which is the case without an
    /// axis. `ops` has their dtypes, or which kind of Python number they were.
    pub fn new(
        arrays: &'a [A],
        ops: &'a [OpType],
        axis: Option<isize>,
    ) -> Result<Concatenation<'a, A>> {
        debug_assert_eq!(arrays.len(), ops.len());
        let Some((first, others)) = arrays.split_first() else {
            return Err(Error::value("need at least one array to concatenate"));
        };
        let Some(axis) = axis else {
            let mut size = 0isize;
            for array in arrays {
                size = size
                    .checked_add(array.borrow().size() as isize)
                    .ok_or_else(|| {
                        Error::value("total number of elements too large to concatenate")
                    })?;
            }
            let shape = Dims::from_elem(size, 1);
            return Ok(Concatenation {
                arrays,
                ops,
                axis: None,
                shape,
            });
        };
        let mut shape = first.borrow().shape.clone();
        let ndim = shape.len();
        if ndim == 0 {
            return Err(Error::value(
                "zero-dimensional arrays cannot be concatenated",
            ));
        }
        let axis = normalize_axis(axis, ndim)?;
        for (i, array) in others.iter().enumerate() {
            let array = array.borrow();
            if array.ndim() != ndim {
                return Err(Error::value(format!(
                    "all the input arrays must have same number of dimensions, but the array at \
                     index 0 has {ndim} dimension(s) and the array at index {} has {} \
                     dimension(s)",
                    i + 1,
                    array.ndim()
                )));
            }
            for (dim, (total, &len)) in shape.iter_mut().zip(&array.shape).enumerate() {
                if dim == axis {
                    // Too large a sum shows up as a negative length, for which there are no
                    // arrays. It must not become positive again.
                    *total = match *total {
                        ..0 => *total,
                        total => total.wrapping_add(len),
                    };
                } else if *total != len {
                    return Err(Error::value(format!(
                        "all the input array dimensions except for the concatenation axis must \
                         match exactly, but along dimension {dim}, the array at index 0 has \
                         size {total} and the array at index {} has size {len}",
                        i + 1
                    )));
                }
            }
        }
        Ok(Concatenation {
            arrays,
            ops,
            axis: Some(axis),
            shape,
        })
    }

    /// The shape of the result.
    pub fn shape(&self) -> &[isize] {
        &self.shape
    }

    /// Checks the shape of an array that is to become the result. NumPy does not say what it
    /// should be.
    pub fn check_output(&self, out: &RawArray) -> Result<()> {
        let message = match self.axis {
            Some(_) if out.ndim() != self.shape.len() => "Output array has wrong dimensionality",
            Some(_) if out.shape != self.shape => "Output array is the wrong shape",
            None if out.ndim() != 1 => "Output array must be 1D",
            None if out.shape != self.shape => "Output array is the wrong size",
            _ => return Ok(()),
        };
        Err(Error::value(message))
    }

    /// The dtype of a new result, for the `dtype` argument if there was one.
    pub fn dtype(&self, requested: Option<&DType>) -> Result<DType> {
        // For an explicit unsized dtype, NumPy adapts the actual descriptors.
        // Treating every Python integer as intp here can silently truncate
        // integers that were converted to object arrays.
        if let Some(class) = requested.and_then(requested_class) {
            return promote_to_class(self.arrays.iter().map(|a| &a.borrow().dtype), class);
        }
        match (self.arrays, requested) {
            // Nothing is promoted for a single array, so that a Python number has the dtype of
            // an array of it, which may be `uint64` or `object`.
            ([array], None) => Ok(array.borrow().dtype.to_native()),
            _ => concatenation_dtype(self.ops, requested),
        }
    }

    /// The strides of a new result with elements of this size, which has the memory layout of
    /// the arrays as far as they agree.
    pub fn strides(&self, itemsize: usize) -> Dims {
        let order = match self.axis {
            Some(_) => common_stride_order(self.arrays, self.shape.len()),
            None => (0..1).collect(),
        };
        strides_in_order(&self.shape, itemsize, &order)
    }

    /// Whether [`Concatenation::run`] stays inside of a new result to which the host has given
    /// another shape with the same size. If it does not, it is an error if one of the arrays
    /// cannot be broadcast to its part.
    pub fn fits(&self, out: &RawArray) -> Result<bool> {
        let Some(axis) = self.axis else {
            // The arrays can only be copied if the other axes have the length 1.
            return Ok(out.ndim() > 0);
        };
        if out.shape.get(axis).is_some_and(|&n| self.shape[axis] <= n) {
            return Ok(true);
        }
        for array in self.arrays {
            let array = array.borrow();
            let mut part = out.shape.clone();
            if let Some(len) = part.get_mut(axis) {
                *len = array.shape[axis];
            }
            array.broadcast_strides(&part)?;
        }
        Ok(false)
    }

    /// Copies the elements of all arrays to `out`, one after the other along the axis.
    ///
    /// # Safety
    /// The arrays must be readable. `out` must be writable if it says so, and its elements valid
    /// or zeroed. It has the right shape, or [`Concatenation::fits`].
    pub unsafe fn run(&self, out: &RawArray, casting: Casting) -> Result<()> {
        debug_assert!(self.check_output(out).is_ok() || self.fits(out).is_ok_and(|fits| fits));
        // This slides through the result.
        let mut window = out.clone();
        let axis = self.axis.unwrap_or(0);
        for (array, op) in self.arrays.iter().zip(self.ops) {
            let array = array.borrow();
            let len = match self.axis {
                Some(axis) => array.shape[axis],
                None => array.size() as isize,
            };
            window.shape[axis] = len;
            window.update_flags();
            // SAFETY: guaranteed by the caller. The window is a part of the output.
            unsafe {
                if self.axis.is_some() {
                    window.fail_unless_writeable("assignment destination")?;
                    transfer::assign_array(&window, array, None, casting)?;
                } else {
                    check_cast(array, op, &out.dtype, casting)?;
                    window.fail_unless_writeable("destination array")?;
                    transfer::copy_as_flat(&window, array, Order::C)?;
                }
            }
            // One warning is enough.
            window.flags.set(ArrayFlags::WARN_ON_WRITE, false);
            window.data = window
                .data
                .wrapping_offset(len.wrapping_mul(window.strides[axis]));
        }
        Ok(())
    }
}

/// `PyArray_CanCastArrayTo`, for numbers of Python by what they are.
fn check_cast(array: &RawArray, op: &OpType, dtype: &DType, casting: Casting) -> Result<()> {
    let is_possible = match op {
        OpType::Concrete(_) => can_cast_types(&array.dtype, dtype, casting),
        number => can_cast_pyscalar(number, dtype, casting),
    };
    match is_possible {
        true => Ok(()),
        false => Err(invalid_cast_error(
            &array.dtype,
            dtype,
            casting,
            array.ndim() == 0,
        )),
    }
}

/// `np.concatenate(arrays, axis=axis, out=out, dtype=dtype, casting=casting)`, where an axis of
/// `None` flattens the arrays. Returns a new array unless there is an output.
///
/// # Safety
/// The arrays must be readable. `out` must be writable if it says so, and its elements valid
/// or zeroed.
pub unsafe fn concatenate<A: Borrow<RawArray>>(
    arrays: &[A],
    axis: Option<isize>,
    out: Option<&RawArray>,
    dtype: Option<&DType>,
    casting: Casting,
) -> Result<Option<Allocated>> {
    if out.is_some() && dtype.is_some() {
        return Err(Error::type_(
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided.",
        ));
    }
    let ops: Vec<OpType> = arrays
        .iter()
        .map(|array| OpType::Concrete(array.borrow().dtype.clone()))
        .collect();
    let joined = Concatenation::new(arrays, &ops, axis)?;
    if let Some(out) = out {
        joined.check_output(out)?;
        // SAFETY: guaranteed by the caller.
        unsafe { joined.run(out, casting)? };
        return Ok(None);
    }
    let dtype = joined.dtype(dtype)?;
    let strides = joined.strides(dtype.itemsize());
    let result = Allocated::with_strides(joined.shape(), &strides, dtype, false)?;
    // SAFETY: as above, and the result is new.
    unsafe { joined.run(&result, casting)? };
    Ok(Some(result))
}
