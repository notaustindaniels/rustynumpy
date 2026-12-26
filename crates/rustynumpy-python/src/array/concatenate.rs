//! `np.concatenate` (`multiarraymodule.c`).

use super::ctors::{Layout, Options, allocate, as_any_array};
use crate::casting::{can_cast_array_to, invalid_cast_error, op_type};
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::support::binop::priority;
use crate::support::convert::{axis_arg, casting_arg, normalize_axis};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::PySequence;
use rustynumpy_core::dtype::{OpType, can_cast_pyscalar, concatenation_dtype};
use rustynumpy_core::transfer;

/// The arrays to join, and what they were made from as far as it matters for the
/// dtype of the result.
struct Parts<'py> {
    arrays: Vec<Arr<'py>>,
    ops: Vec<OpType>,
}

impl<'py> Parts<'py> {
    /// The class of the result: the one with the highest priority
    /// (`PyArray_GetSubType`).
    fn subtype(&self, py: Python<'py>) -> Bound<'py, PyType> {
        let mut class = py.get_type::<PyArray>();
        let mut highest = 0.0;
        for array in &self.arrays {
            if !array.get_type().is(&class) {
                let value = priority(array.as_any(), 0.0);
                if value > highest {
                    highest = value;
                    class = array.get_type();
                }
            }
        }
        class
    }

    fn allocate(
        &self,
        py: Python<'py>,
        dtype: Option<&DType>,
        shape: &[isize],
    ) -> PyResult<Arr<'py>> {
        let dtype = match (&self.arrays[..], dtype) {
            // Nothing is promoted for a single array, so that a Python number has the dtype of
            // an array of it, which may be `uint64` or `object`.
            ([array], None) => array.dtype().to_native(),
            _ => concatenation_dtype(&self.ops, dtype).or_raise()?,
        };
        let mut strides = Dims::from_elem(0, shape.len());
        let mut stride = dtype.itemsize() as isize;
        for &axis in self.stride_order(shape.len()).iter().rev() {
            strides[axis] = stride;
            stride = stride.wrapping_mul(shape[axis]);
        }
        let class = self.subtype(py);
        let options = Options {
            subtype: Some(&class),
            allow_empty_string: true,
            ..Options::default()
        };
        allocate(py, &dtype, shape, Layout::Strides(&strides), options)
    }

    /// The axes from the largest to the smallest stride.  C order wins if the
    /// arrays contradict each other (`PyArray_CreateMultiSortedStridePerm`).
    fn stride_order(&self, ndim: usize) -> SmallVec<[usize; 4]> {
        let mut order: SmallVec<[usize; 4]> = (0..ndim).collect();
        for i in 1..ndim {
            let axis = order[i];
            let mut position = i;
            for j in (0..i).rev() {
                let other = order[j];
                let mut larger = self
                    .arrays
                    .iter()
                    .filter(|array| array.dims()[axis] != 1 && array.dims()[other] != 1)
                    .map(|array| {
                        array.strides()[axis].unsigned_abs() > array.strides()[other].unsigned_abs()
                    })
                    .peekable();
                if larger.peek().is_none() {
                    // Nothing can be said about these two axes.
                    continue;
                }
                if !larger.all(|larger| larger) {
                    break;
                }
                position = j;
            }
            order[position..=i].rotate_right(1);
        }
        order
    }

    /// `PyArray_ConcatenateArrays`
    fn join(
        &self,
        py: Python<'py>,
        axis: isize,
        out: Option<&Arr<'py>>,
        dtype: Option<&DType>,
        casting: Casting,
    ) -> PyResult<Arr<'py>> {
        let first = &self.arrays[0];
        let ndim = first.ndim();
        if ndim == 0 {
            return Err(PyValueError::new_err(
                "zero-dimensional arrays cannot be concatenated",
            ));
        }
        let axis = normalize_axis(axis, ndim)?;
        let mut shape = Dims::from_slice(first.dims());
        for (i, array) in self.arrays.iter().enumerate().skip(1) {
            if array.ndim() != ndim {
                return Err(PyValueError::new_err(format!(
                    "all the input arrays must have same number of dimensions, but the array at index 0 has {ndim} \
                     dimension(s) and the array at index {i} has {} dimension(s)",
                    array.ndim()
                )));
            }
            for (dim, &size) in array.dims().iter().enumerate() {
                if dim == axis {
                    shape[dim] = shape[dim].checked_add(size).ok_or_else(too_large)?;
                } else if shape[dim] != size {
                    return Err(PyValueError::new_err(format!(
                        "all the input array dimensions except for the concatenation axis must match exactly, but \
                         along dimension {dim}, the array at index 0 has size {} and the array at index {i} has size \
                         {size}",
                        shape[dim]
                    )));
                }
            }
        }

        let result = match out {
            Some(out) if out.ndim() != ndim => {
                return Err(PyValueError::new_err(
                    "Output array has wrong dimensionality",
                ));
            }
            Some(out) if out.dims() != &shape[..] => {
                return Err(PyValueError::new_err("Output array is the wrong shape"));
            }
            Some(out) => out.clone(),
            None => self.allocate(py, dtype, &shape)?,
        };

        // A window that slides through the result.
        let mut window = result.raw().detached();
        for array in &self.arrays {
            window.shape[axis] = array.dims()[axis];
            window.update_flags();
            result.require_writeable("assignment destination")?;
            // SAFETY: the window has the shape of the array and lies in the result, which can be written to.
            unsafe { transfer::assign_array(&window, &array.raw(), None, casting).or_raise()? };
            window.data = window
                .data
                .wrapping_offset(window.shape[axis] * window.strides[axis]);
        }
        Ok(result)
    }

    /// `PyArray_ConcatenateFlattenedArrays`
    fn join_flat(
        &self,
        py: Python<'py>,
        out: Option<&Arr<'py>>,
        dtype: Option<&DType>,
        casting: Casting,
    ) -> PyResult<Arr<'py>> {
        let mut size = 0_isize;
        for array in &self.arrays {
            size = size
                .checked_add(array.size() as isize)
                .ok_or_else(too_large)?;
        }
        let result = match out {
            Some(out) if out.ndim() != 1 => {
                return Err(PyValueError::new_err("Output array must be 1D"));
            }
            Some(out) if out.dims()[0] != size => {
                return Err(PyValueError::new_err("Output array is the wrong size"));
            }
            Some(out) => out.clone(),
            None => self.allocate(py, dtype, &[size])?,
        };
        let mut window = result.raw().detached();
        for (array, op) in self.arrays.iter().zip(&self.ops) {
            let possible = match op {
                OpType::Concrete(_) => can_cast_array_to(array, result.dtype(), casting),
                scalar => can_cast_pyscalar(scalar, result.dtype(), casting),
            };
            if !possible {
                return Err(invalid_cast_error(
                    array.dtype(),
                    result.dtype(),
                    casting,
                    array.ndim() == 0,
                ));
            }
            window.shape[0] = array.size() as isize;
            window.update_flags();
            // SAFETY: the window has as many elements as the array, and the function checks that it can be
            // written to.
            unsafe { transfer::copy_as_flat(&window, &array.raw(), Order::C).or_raise()? };
            window.data = window
                .data
                .wrapping_offset(window.shape[0] * window.strides[0]);
        }
        Ok(result)
    }
}

#[cold]
fn too_large() -> PyErr {
    PyValueError::new_err("total number of elements too large to concatenate")
}

/// `a + b` of the sequence protocol. The number protocol comes first, so this
/// only explains what `operator.concat` cannot do.
pub fn concat<'py>(_: &Obj<'py>, _: &Obj<'py>) -> PyResult<Obj<'py>> {
    Err(PyTypeError::new_err(
        "Concatenation operation is not implemented for NumPy arrays, use np.concatenate() \
         instead. Please do not rely on this error; it may not be given on all Python \
         implementations.",
    ))
}

/// `concatenate(seq, axis=0, out=None, *, dtype=None, casting='same_kind')`
pub fn concatenate<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let ([seq], [axis, out, dtype, casting]) = args.parse_required(
        "concatenate",
        ["seq"],
        ["|axis", "|out", "$dtype", "$casting"],
    )?;
    let axis = if axis.is_some() {
        axis_arg(axis)?
    } else {
        Some(0)
    };
    let dtype = optional_descr(dtype)?;
    let casting = casting_arg(casting, Casting::SameKind)?;
    let out = match out
        .filter(|out| !out.is_none())
        .map(|out| out.cast::<PyArray>())
    {
        None => None,
        Some(Ok(out)) => Some(out),
        Some(Err(_)) => return Err(PyTypeError::new_err("'out' must be an array")),
    };
    // SAFETY: a live object.
    if unsafe { ffi::PySequence_Check(seq.as_ptr()) } == 0 {
        return Err(PyTypeError::new_err(
            "The first input argument needs to be a sequence",
        ));
    }
    if out.is_some() && dtype.is_some() {
        return Err(PyTypeError::new_err(
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided.",
        ));
    }
    // SAFETY: just checked.
    let seq = unsafe { seq.cast_unchecked::<PySequence>() };
    let n = seq.len()?;
    if n > i32::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "concatenate() only supports up to {} arrays but got {n}.",
            i32::MAX
        )));
    }
    let mut parts = Parts {
        arrays: Vec::with_capacity(n),
        ops: Vec::with_capacity(n),
    };
    for i in 0..n {
        let item = seq.get_item(i)?;
        let array = as_any_array(&item)?;
        parts.ops.push(op_type(&item, &array));
        parts.arrays.push(array);
    }
    if n == 0 {
        return Err(PyValueError::new_err(
            "need at least one array to concatenate",
        ));
    }
    let dtype = dtype.as_ref().map(|dtype| dtype.dtype());
    let result = match axis {
        Some(axis) => parts.join(py, axis, out, dtype, casting)?,
        None => parts.join_flat(py, out, dtype, casting)?,
    };
    Ok(result.into_any())
}
