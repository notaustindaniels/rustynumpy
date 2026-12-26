//! The functions of the module that make arrays like others and join them (`array_empty_like` and
//! `array_concatenate` in `_core/src/multiarray/multiarraymodule.c`).

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::PySequence;
use rustynumpy_core::args::{Axis, Casting, Order};
use rustynumpy_core::create::{self, ConcatenateOpts, LikeOpts};
use rustynumpy_core::dtype::TypeArg;
use rustynumpy_core::operand::Operand;
use smallvec::SmallVec;

use crate::array::{self, NDARRAY, lookup, make};
use crate::coerce::{self, Request, converters};
use crate::runtime::args::any;
use crate::runtime::{Args, Object, OrRaise};
use crate::{dtype, parse_args};

/// `np.empty_like(prototype, dtype=None, order='K', subok=True, shape=None, *, device=None)`
pub fn empty_like<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "empty_like",
        prototype: "prototype" => |o| coerce::from_any(o, None),
        request: "|dtype" => Request::parse; Request::default(),
        order: "|order" => converters::order; None,
        subok: "|subok" => crate::runtime::args::int; 1,
        shape: "|shape" => converters::optional_shape; None,
        _device: "$device" ? converters::device,
    );
    let opts = LikeOpts {
        dtype: match &request.arg {
            Some(TypeArg::Class(class)) => Some(class.default_dtype()),
            Some(TypeArg::Instance(dtype)) => Some(dtype.clone()),
            None => None,
        },
        order: order.unwrap_or(Order::K),
        shape: shape.map(|shape| make::lengths(&shape)).transpose()?.map(|shape| shape.to_vec()),
        ..Default::default()
    };
    let handle = array::this(&prototype).handle();
    let made = create::empty_like_with(&handle, &opts).or_raise()?;
    coerce::memory::fill_with_none(&made);
    let made = match subok != 0 {
        true => array::create(slf.py(), &prototype.get_type(), made, Some(&prototype), None)?,
        false => array::new(slf.py(), made)?,
    };
    request.keep(&made);
    Ok(made)
}

/// `np.concatenate((a1, a2, ...), axis=0, out=None, dtype=None, casting='same_kind')`
pub fn concatenate<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "concatenate",
        arrays: "seq" => any,
        axis: "|axis" => converters::axis; Some(0),
        out: "|out" ? any,
        dtype: "$dtype" => dtype::optional_from_object; None,
        casting: "$casting" => converters::casting; Casting::SameKind,
    );
    let py = slf.py();
    let out = out_array(out)?;
    // SAFETY: a valid object.
    if unsafe { ffi::PySequence_Check(arrays.as_ptr()) } == 0 {
        return Err(PyTypeError::new_err("The first input argument needs to be a sequence"));
    }
    if out.is_some() && dtype.is_some() {
        return Err(PyTypeError::new_err(
            "concatenate() only takes `out` or `dtype` as an argument, but both were provided.",
        ));
    }
    // SAFETY: checked above; the type only gives access to the functions for sequences.
    let sequence = unsafe { arrays.cast_unchecked::<PySequence>() };
    let n = sequence.len()?;
    if n > i32::MAX as usize {
        return Err(PyValueError::new_err(format!(
            "concatenate() only supports up to {} arrays but got {n}.",
            i32::MAX
        )));
    }
    let mut operands = SmallVec::<[Operand; 8]>::new();
    // The result is of the class with the highest priority above that of `ndarray`.
    let (mut class, mut highest) = (NDARRAY.get(py)?, lookup::PRIORITY);
    for i in 0..n {
        let item = sequence.get_item(i)?;
        if array::is_array(&item) && !array::is_exact(&item) && !item.get_type().is(&class) {
            let priority = lookup::priority(&item, lookup::PRIORITY);
            if priority > highest {
                (class, highest) = (item.get_type(), priority);
            }
        }
        operands.push(coerce::operand(&item)?);
    }
    let opts = ConcatenateOpts {
        out: out.map(|out| array::this(out).handle()),
        // A class of dtypes is `object` here, as in `np.dtype(class)`.
        dtype,
        casting,
        ..Default::default()
    };
    let made = create::concatenate_operands(&operands, Axis::from(axis), &opts).or_raise()?;
    if let Some(out) = out {
        return Ok(out.clone());
    }
    let total = made.size();
    let made = array::create(py, &class, made, None, None)?;
    if axis.is_none() && !array::is_exact(&made) {
        // NumPy fills the result part by part along the first axis. That fails for classes with
        // more dimensions, like `numpy.matrix`.
        let row = array::this(&made).borrow().shape().iter().skip(1).product::<usize>();
        let size = |operand: &Operand| match operand {
            Operand::Array(array) => array.size(),
            _ => 1,
        };
        if let (true, Some(size)) =
            (row != 1 && total > 0, operands.iter().map(size).find(|&size| size > 0))
        {
            return Err(PyValueError::new_err(format!(
                "cannot copy from array of size {size} into an array of size {}",
                size * row
            )));
        }
    }
    Ok(made)
}

/// `out=` of functions that check it themselves.
pub(super) fn out_array<'a, 'py>(
    out: Option<&'a Object<'py>>,
) -> PyResult<Option<&'a Object<'py>>> {
    match out {
        Some(out) if out.is_none() => Ok(None),
        Some(out) if !array::is_array(out) => Err(PyTypeError::new_err("'out' must be an array")),
        out => Ok(out),
    }
}
