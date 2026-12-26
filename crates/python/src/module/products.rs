//! `inner`, `dot`, `vdot`, `c_einsum`, `correlate` and `correlate2` (their arguments in
//! `_core/src/multiarray/multiarraymodule.c` and `vdot.c`).

use pyo3::exceptions::{PyNotImplementedError, PyTypeError, PyValueError};
use pyo3::ffi;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyEllipsis, PyString};
use rustynumpy_core::args::{Casting, MAXARGS, MAXDIMS, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum, can_cast_dtypes};
use rustynumpy_core::index::Index;
use rustynumpy_core::linear::products::{self, CorrelateMode, CorrelateOpts, DotOpts};
use smallvec::SmallVec;

use crate::array::shape::raveled;
use crate::array::{self, is_array, scalar_or_array, this};
use crate::coerce::discover::discover;
use crate::coerce::{self, Need, Request, converters};
use crate::runtime::args::{any, int_from_index};
use crate::runtime::{Args, Object, OrRaise};
use crate::ufunc::ops;
use crate::{dtype, parse_args};

/// Both operands as arrays of the dtype of the product, with `ndim` dimensions if that is given.
fn operands<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    ndim: Option<usize>,
) -> PyResult<[Object<'py>; 2]> {
    // Lists without elements have no dtype.
    let dtype_of = |object: &Object<'py>| match array::extract(object) {
        Some(array) => PyResult::Ok(Some(array.dtype().clone())),
        None => Ok(discover(object, MAXDIMS, &Request::default(), Some(true))?.dtype),
    };
    let dtype = match (dtype_of(a)?, dtype_of(b)?) {
        (Some(a), Some(b)) => products::operand_dtype(&a, &b).or_raise()?,
        (Some(one), None) | (None, Some(one)) => one.canonical().or_raise()?,
        (None, None) => DType::F64,
    };
    let (least, most) = ndim.map_or((0, MAXDIMS), |n| (n, n));
    let request = Request::of(Some(&dtype));
    let convert = |object: &Object<'py>| {
        // Most operands are good as they are, which takes much less time to see here.
        if let Some(array) = array::extract(object)
            && (least..=most).contains(&array.ndim())
            && array.dtype().is_same(&dtype)
            && array.is_aligned()
        {
            return Ok(object.clone());
        }
        // `longdouble` as `complex128` is not safe for an array, but it is for a common dtype.
        let is_safe = |array: &NdArray| can_cast_dtypes(array.dtype(), &dtype, Casting::Safe);
        let force_cast = array::extract(object).as_ref().is_some_and(is_safe);
        let need = Need { force_cast, ..Need::ALIGNED };
        coerce::from_any_with(object, &request, least, most, need).map(|(made, _)| made)
    };
    Ok([convert(a)?, convert(b)?])
}

/// The class of the result of a product: that of the operand with the higher priority, or
/// `ndarray` (`new_array_for_sum`).
fn wrap<'py>(result: NdArray, a: &Object<'py>, b: &Object<'py>) -> PyResult<Object<'py>> {
    let py = a.py();
    let priority = |o| if is_array(o) { array::lookup::priority(o, 0.0) } else { 0.0 };
    let differ = !a.get_type().is(b.get_type());
    let like = if differ && priority(b) > priority(a) { b } else { a };
    if !is_array(like) || array::is_exact(like) {
        return array::new(py, result);
    }
    array::create(py, &like.get_type(), result, Some(like), None)
}

/// The array for an operand. Python numbers have their full type here, not a weak one.
fn operand(object: &Object<'_>) -> PyResult<NdArray> {
    coerce::to_array(object, None)
}

/// `np.inner(a, b)`
pub fn inner<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let args = Args::positional_only(slf.py(), args);
    parse_args!(args, "innerproduct", a: "" => any, b: "" => any);
    let [a, b] = operands(a, b, None)?;
    let (left, right) = (this(&a).handle(), this(&b).handle());
    scalar_or_array(product(&a, &b, None, || products::inner(&left, &right).or_raise())?)
}

/// Does the array act as a number in products of the types that BLAS knows?
fn is_number(array: &NdArray) -> bool {
    match *array.shape() {
        [] => true,
        [n] => n <= 1,
        [m, n] => m <= 1 && n == 1,
        _ => false,
    }
}

/// The result for operands that [`operands`] has made, which `compute` gives
/// (`PyArray_MatrixProduct2`).
fn product<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    out: Option<&Object<'py>>,
    compute: impl FnOnce() -> PyResult<NdArray>,
) -> PyResult<Object<'py>> {
    let (left, right) = (this(a).borrow(), this(b).borrow());
    let (m, n) = (left.ndim(), right.ndim());
    let blas = matches!(
        left.dtype().num(),
        TypeNum::Float | TypeNum::Double | TypeNum::CFloat | TypeNum::CDouble
    ) && m <= 2
        && n <= 2;
    let swapped = blas && is_number(&left);
    drop((left, right));
    if !blas && (m == 0 || n == 0) {
        let args = [Some(a), Some(b), out];
        let args: SmallVec<[&Object<'py>; 3]> = args.into_iter().flatten().collect();
        return ops::MULTIPLY.call(a.py(), &args);
    }
    let result = compute()?;
    match out {
        Some(out) => Ok(out.clone()),
        None if swapped => wrap(result, b, a),
        None => wrap(result, a, b),
    }
}

/// `np.dot(a, b, out=None)`
pub fn dot<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "dot", a: "a" => any, b: "b" => any, out: "|out" ? any);
    dot_of(a, b, out)
}

/// `a.dot(b, out)` and `np.dot(a, b, out)`
pub fn dot_of<'py>(
    a: &Object<'py>,
    b: &Object<'py>,
    out: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let out = out.filter(|out| !out.is_none());
    if out.is_some_and(|out| !is_array(out)) {
        return Err(PyTypeError::new_err("'out' must be an array"));
    }
    let [a, b] = operands(a, b, None)?;
    let (left, right) = (this(&a).handle(), this(&b).handle());
    let opts = DotOpts { out: out.map(|out| this(out).handle()), ..Default::default() };
    // Also the array that was given becomes a scalar.
    scalar_or_array(product(&a, &b, out, || products::dot_with(&left, &right, &opts).or_raise())?)
}

/// `np.vdot(a, b)`
pub fn vdot<'py>(slf: &Object<'py>, args: &[Object<'py>]) -> PyResult<Object<'py>> {
    let args = Args::positional_only(slf.py(), args);
    parse_args!(args, "vdot", a: "" => any, b: "" => any);
    let [a, b] = operands(a, b, None)?;
    let (left, right) = (this(&a).handle(), this(&b).handle());
    if array::is_exact(&a) && array::is_exact(&b) {
        let result = products::vdot(left, right).or_raise()?;
        return scalar_or_array(wrap(result, &a, &b)?);
    }
    // The number of elements of `a` is the shape for `b`.
    if left.size() != right.size() {
        return Err(PyValueError::new_err(format!(
            "cannot reshape array of size {} into shape ({},)",
            right.size(),
            left.size()
        )));
    }
    let (a, left) = line(&a)?;
    let (b, right) = line(&b)?;
    if left.shape()[0] != right.shape()[0] {
        return Err(PyValueError::new_err("vectors have different lengths"));
    }
    let result = products::vdot(left, right).or_raise()?;
    scalar_or_array(wrap(result, &a, &b)?)
}

/// An operand of `vdot` in one dimension, and its elements. If the class gives it more dimensions
/// all the same, as `numpy.matrix` does, these are only the ones along the first axis.
fn line<'py>(operand: &Object<'py>) -> PyResult<(Object<'py>, NdArray)> {
    let flat = raveled(operand, Order::C)?;
    let mut own = this(&flat).handle();
    while own.ndim() > 1 && own.size() > 0 {
        own = own.i([Index::Ellipsis, Index::Int(0)]).or_raise()?;
    }
    Ok((flat, own))
}

/// `correlate(a, v, mode=0)`, which does not conjugate
pub fn correlate<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "correlate",
        a: "a" => any,
        v: "v" => any,
        mode: "|mode" => converters::correlate_mode; CorrelateMode::Valid,
    );
    correlation(a, v, mode, false)
}

/// `correlate2(a, v, mode=0)`, which conjugates `v`
pub fn correlate2<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "correlate2",
        a: "a" => any,
        v: "v" => any,
        mode: "|mode" => converters::correlate_mode; CorrelateMode::Valid,
    );
    correlation(a, v, mode, true)
}

fn correlation<'py>(
    a: &Object<'py>,
    v: &Object<'py>,
    mode: CorrelateMode,
    conjugate: bool,
) -> PyResult<Object<'py>> {
    let [a, v] = operands(a, v, Some(1))?;
    let (left, right) = (this(&a).handle(), this(&v).handle());
    let result = if conjugate {
        products::correlate_with(
            &left,
            &right,
            &CorrelateOpts { mode: Some(mode), ..Default::default() },
        )
    } else {
        products::correlate_unconjugated(&left, &right, mode)
    };
    // The longer one is the first in any case.
    match left.size() < right.size() {
        true => wrap(result.or_raise()?, &v, &a),
        false => wrap(result.or_raise()?, &a, &v),
    }
}

// ---------------------------------------------------------------------------------------------
// einsum

/// Room for the subscripts in NumPy, with a zero at the end.
const SUBSCRIPTS: usize = 256;

fn value_error(text: &'static str) -> PyErr {
    PyValueError::new_err(text)
}

/// `c_einsum(subscripts, a, b, ...)` (`einsum_sub_op_from_str`)
fn from_text(args: &[Object<'_>]) -> PyResult<(String, Vec<NdArray>)> {
    if args.len() < 2 {
        return Err(value_error(
            "must specify the einstein sum subscripts string and at least one operand",
        ));
    }
    if args.len() > MAXARGS {
        return Err(value_error("too many operands"));
    }
    let mut subscripts = match args[0].cast::<PyString>() {
        // SAFETY: a string.
        Ok(text) => unsafe {
            Bound::from_owned_ptr_or_err(text.py(), ffi::PyUnicode_AsASCIIString(text.as_ptr()))?
                .cast::<PyBytes>()?
                .as_bytes()
                .to_vec()
        },
        Err(_) => args[0].cast::<PyBytes>()?.as_bytes().to_vec(),
    };
    // C strings end there.
    if let Some(end) = subscripts.iter().position(|&b| b == 0) {
        subscripts.truncate(end);
    }
    let operands = args[1..].iter().map(operand).collect::<PyResult<_>>()?;
    // Bytes that are not ASCII are no letters, whichever character they become.
    Ok((subscripts.iter().map(|&b| b as char).collect(), operands))
}

/// Add the letters for a list of numbers (`einsum_list_to_subscripts`).
fn add_subscripts(object: &Object<'_>, text: &mut String) -> PyResult<()> {
    let items = object.try_iter().map_err(|error| {
        match error.is_instance_of::<PyTypeError>(object.py()) {
            true => {
                PyTypeError::new_err("the subscripts for each operand must be a list or a tuple")
            }
            false => error,
        }
    })?;
    let items = items.collect::<PyResult<Vec<_>>>()?;
    let too_long = || value_error("subscripts list is too long");
    let mut ellipsis = false;
    for item in items {
        if item.is(PyEllipsis::get(object.py())) {
            if std::mem::replace(&mut ellipsis, true) {
                return Err(value_error("each subscripts list may have only one ellipsis"));
            }
            if text.len() + 3 >= SUBSCRIPTS {
                return Err(too_long());
            }
            text.push_str("...");
            continue;
        }
        let number = int_from_index(&item).map_err(|_| {
            PyTypeError::new_err("each subscript must be either an integer or an ellipsis")
        })?;
        if text.len() + 1 >= SUBSCRIPTS {
            return Err(too_long());
        }
        text.push(match number {
            0..26 => (b'A' + number as u8) as char,
            26..52 => (b'a' + number as u8 - 26) as char,
            _ => return Err(value_error("subscript is not within the valid range [0, 52)")),
        });
    }
    Ok(())
}

/// `c_einsum(a, [0], b, [1], ..., [0, 1])` (`einsum_sub_op_from_lists`)
fn from_lists(args: &[Object<'_>]) -> PyResult<(String, Vec<NdArray>)> {
    let n = args.len() / 2;
    if n == 0 {
        return Err(value_error(
            "must provide at least an operand and a subscripts list to einsum",
        ));
    }
    if n >= MAXARGS {
        return Err(value_error("too many operands"));
    }
    let (mut text, mut operands) = (String::new(), Vec::with_capacity(n));
    for (i, pair) in args.as_chunks::<2>().0.iter().enumerate() {
        if i != 0 {
            text.push(',');
            if text.len() >= SUBSCRIPTS {
                return Err(value_error("subscripts list is too long"));
            }
        }
        operands.push(operand(&pair[0])?);
        add_subscripts(&pair[1], &mut text)?;
    }
    if args.len() % 2 == 1 {
        if text.len() + 2 >= SUBSCRIPTS {
            return Err(value_error("subscripts list is too long"));
        }
        text.push_str("->");
        add_subscripts(&args[2 * n], &mut text)?;
    }
    Ok((text, operands))
}

/// `c_einsum(*operands, out=None, order='K', casting='safe', dtype=None)`
pub fn einsum<'py>(_: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    let given = args.positional();
    let Some(first) = given.first() else {
        return Err(value_error(
            "must specify the einstein sum subscripts string and at least one operand, or at \
             least one operand and its corresponding subscripts list",
        ));
    };
    let is_text = first.is_instance_of::<PyBytes>() || first.is_instance_of::<PyString>();
    let (subscripts, operands) = if is_text { from_text(given)? } else { from_lists(given)? };
    let keywords = args.keywords_only();
    parse_args!(keywords, "einsum",
        out: "$out" ? any,
        order: "$order" => converters::order; None,
        casting: "$casting" => converters::casting; Casting::Safe,
        dtype: "$dtype" => dtype::optional_from_object; None,
    );
    if out.is_some_and(|out| !is_array(out)) {
        return Err(PyTypeError::new_err("keyword parameter out must be an array for einsum"));
    }
    let handle = out.map(|out| this(out).handle());
    let order = order.unwrap_or(Order::K);
    // All that is missing is the computation, which the core crate does not have yet.
    let _call = (subscripts, operands, handle, order, casting, dtype);
    Err(PyNotImplementedError::new_err(
        "c_einsum: rustynumpy_core::linear::einsum is not ported yet",
    ))
}
