//! `c_einsum`, the part of `np.einsum` that does the sums (`multiarraymodule.c`).

use crate::array::ctors::{Memory, ensure_array, view_memory};
use crate::array::object::writing_to;
use crate::descr::construct::optional_descr;
use crate::prelude::*;
use crate::scalar::api::unwrap_0d;
use crate::support::convert::{FastSequence, casting_arg, int_arg, order_arg};
use crate::support::detach_unless;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::types::PyEllipsis;
use rustynumpy_core::einsum::{MAX_OPERANDS, Options, Sum, einsum};

/// The size of NumPy's buffer for subscripts that are given as lists.
const MAX_SUBSCRIPTS: usize = 256;

/// `c_einsum(subscripts, *operands, out, order='K', casting='safe', dtype=None)`, or with an
/// operand and a list of integers in turn, and perhaps a list for the result.
pub fn c_einsum<'py>(py: Python<'py>, args: &Args<'_, 'py>) -> PyResult<Obj<'py>> {
    let Some(first) = args.positional.first() else {
        return Err(PyValueError::new_err(
            "must specify the einstein sum subscripts string and at least one operand, or at least \
             one operand and its corresponding subscripts list",
        ));
    };
    let (subscripts, operands) =
        if first.is_instance_of::<PyBytes>() || first.is_instance_of::<PyString>() {
            operands_of_string(args)?
        } else {
            operands_and_lists(args)?
        };

    let [out, order, casting, dtype] =
        args.only_keywords("einsum", ["out", "order", "casting", "dtype"])?;
    let order = order_arg(order, Order::Keep)?;
    let casting = casting_arg(casting, Casting::Safe)?;
    let dtype = optional_descr(dtype)?;
    let out = match out.map(|out| out.cast::<PyArray>()) {
        None => None,
        Some(Ok(out)) => Some(out),
        Some(Err(_)) => {
            return Err(PyTypeError::new_err(
                "keyword parameter out must be an array for einsum",
            ));
        }
    };

    let sum = {
        let arrays: SmallVec<[RawArray; 4]> =
            operands.iter().map(|op| op.raw().detached()).collect();
        let raw_out = out.map(|out| out.raw());
        let options = Options {
            dtype: dtype.as_ref().map(|descr| descr.dtype()),
            order,
            casting,
            out: raw_out.as_deref(),
        };
        let dtypes = arrays.iter().map(|array| &array.dtype);
        let needs_api = dtypes
            .chain(options.dtype)
            .chain(options.out.map(|out| &out.dtype))
            .any(DType::needs_api);
        // At most this many products are computed.
        let size = arrays
            .iter()
            .fold(1usize, |size, array| size.saturating_mul(array.size()));
        // SAFETY: we hold references to the arrays. Other threads may write to them while
        // the interpreter is released, as in NumPy.
        writing_to(out.as_slice(), || {
            detach_unless(py, needs_api, size, || unsafe {
                einsum(&subscripts, &arrays, options)
            })
        })
        .or_raise()?
    };
    let result = match sum {
        Sum::Written => return Ok(out.expect("only written if given").clone().into_any()),
        Sum::New(array) => PyArray::from_allocated(py, array)?,
        Sum::View(view) => {
            let operand = &operands[0];
            let memory = Memory {
                data: view.data,
                strides: Some(&view.strides),
                flags: operand.flags() & ArrayFlags::WRITEABLE,
                base: Some(operand.clone().into_any()),
                subtype: None,
                finalize: Some(operand.as_any()),
            };
            // SAFETY: the view is a part of the operand, which it keeps alive.
            unsafe { view_memory(operand.descr(), &view.shape, memory)? }
        }
    };
    unwrap_0d(result)
}

type Operands<'py> = SmallVec<[Arr<'py>; 4]>;

/// The operands after a string (`einsum_sub_op_from_str`).
fn operands_of_string<'py>(args: &Args<'_, 'py>) -> PyResult<(Vec<u8>, Operands<'py>)> {
    let (first, operands) = args.positional.split_first().expect("a string");
    if operands.is_empty() {
        return Err(PyValueError::new_err(
            "must specify the einstein sum subscripts string and at least one operand",
        ));
    }
    check_number(operands.len())?;
    let bytes = if first.is_instance_of::<PyString>() {
        // SAFETY: returns a new reference or fails.
        unsafe {
            Bound::from_owned_ptr_or_err(args.py, ffi::PyUnicode_AsASCIIString(first.as_ptr()))?
        }
    } else {
        first.clone()
    };
    // It is a C string there.
    let text = bytes.cast::<PyBytes>()?.as_bytes();
    let text = text.split(|&c| c == 0).next().unwrap_or(text);
    let operands = operands
        .iter()
        .map(ensure_array)
        .collect::<PyResult<Operands<'py>>>()?;
    Ok((text.to_vec(), operands))
}

/// Operands in turn with lists of integers (`einsum_sub_op_from_lists`).
fn operands_and_lists<'py>(args: &Args<'_, 'py>) -> PyResult<(Vec<u8>, Operands<'py>)> {
    let (pairs, output) = args.positional.as_chunks::<2>();
    if pairs.is_empty() {
        return Err(PyValueError::new_err(
            "must provide at least an operand and a subscripts list to einsum",
        ));
    }
    check_number(pairs.len())?;
    let mut subscripts = Vec::new();
    let mut operands = Operands::new();
    for [operand, list] in pairs {
        if !operands.is_empty() {
            add(&mut subscripts, b",")?;
        }
        operands.push(ensure_array(operand)?);
        add_list(&mut subscripts, list)?;
    }
    if let [list] = output {
        add(&mut subscripts, b"->")?;
        add_list(&mut subscripts, list)?;
    }
    Ok((subscripts, operands))
}

fn check_number(operands: usize) -> PyResult<()> {
    if operands > MAX_OPERANDS {
        return Err(PyValueError::new_err("too many operands"));
    }
    Ok(())
}

fn add(subscripts: &mut Vec<u8>, part: &[u8]) -> PyResult<()> {
    if subscripts.len() + part.len() >= MAX_SUBSCRIPTS {
        return Err(PyValueError::new_err("subscripts list is too long"));
    }
    subscripts.extend_from_slice(part);
    Ok(())
}

/// Adds a list of integers and ellipses as letters and dots (`einsum_list_to_subscripts`).
fn add_list(subscripts: &mut Vec<u8>, list: &Obj<'_>) -> PyResult<()> {
    let message = c"the subscripts for each operand must be a list or a tuple";
    let list = FastSequence::new(list, message)?;
    let mut has_ellipsis = false;
    let mut i = 0;
    while let Some(item) = list.get(i) {
        i += 1;
        if item.is(PyEllipsis::get(item.py())) {
            if has_ellipsis {
                return Err(PyValueError::new_err(
                    "each subscripts list may have only one ellipsis",
                ));
            }
            has_ellipsis = true;
            add(subscripts, b"...")?;
            continue;
        }
        let number = int_arg(&item).map_err(|_| {
            PyTypeError::new_err("each subscript must be either an integer or an ellipsis")
        })?;
        let letter = match number {
            0..26 => b'A' + number as u8,
            26..52 => b'a' + (number - 26) as u8,
            _ => 0,
        };
        add(subscripts, &[letter])?;
        if letter == 0 {
            return Err(PyValueError::new_err(
                "subscript is not within the valid range [0, 52)",
            ));
        }
    }
    Ok(())
}
