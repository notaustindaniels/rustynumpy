//! `bincount`, `_monotonicity`, `interp`, `interp_complex`, `packbits`, `unpackbits` and
//! `_unique_hash` (their arguments in `_core/src/multiarray/compiled_base.c` and `unique.cpp`).

use std::ffi::CStr;

use pyo3::exceptions::PyTypeError;
use pyo3::ffi;
use pyo3::prelude::*;
use rustynumpy_core::args::MAXDIMS;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::{DType, TypeNum};
use rustynumpy_core::element::c128;
use rustynumpy_core::raw::{
    self, BincountOpts, BitOrder, InterpOpts, PackbitsOpts, UnpackbitsOpts,
};

use crate::array::shape::check_axis;
use crate::array::{self, scalar_or_array};
use crate::coerce::{self, Need, Request, converters};
use crate::index::functions::contiguous;
use crate::runtime::args::{any, boolean, int_from_index, optional, required, text, with};
use crate::runtime::{Args, Object, OrRaise};
use crate::{parse_args, parse_tuple};

/// `np.bincount(list, weights=None, minlength=0)`
pub fn bincount<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "bincount",
        list: "list" => any,
        weights: "|weights" ? any,
        min_length: "|minlength" ? any,
    );
    let given = match array::is_array(list) {
        true => list.clone(),
        false => coerce::from_any_with(list, &Request::default(), 1, 1, Need::CONTIGUOUS)?.0,
    };
    let list = {
        let numbers = array::this(&given).borrow();
        // Lists without elements are no floats here.
        let force_cast =
            numbers.dtype().num().is_integer() || numbers.size() == 0 && !array::is_array(list);
        drop(numbers);
        let need = Need { force_cast, ..Need::CONTIGUOUS };
        let request = Request::of(Some(&DType::INTP));
        array::this(&coerce::from_any_with(&given, &request, 1, 1, need)?.0).handle()
    };
    let min_length = match min_length {
        None => 0,
        Some(n) if n.is_none() => {
            return Err(PyTypeError::new_err("use 0 instead of None for minlength"));
        }
        Some(n) => int_from_index(n)?,
    };
    let mut opts = BincountOpts { minlength: min_length, ..Default::default() };
    if let Some(weights) = weights.filter(|w| !w.is_none() && list.size() != 0) {
        // Errors in the list come before those in the weights.
        opts.weights = match contiguous(weights, Some(&DType::F64), 1..=1) {
            Ok(weights) => Some(weights),
            Err(error) => return raw::bincount_with(&list, &opts).or_raise().and(Err(error)),
        };
    }
    array::new(slf.py(), raw::bincount_with(&list, &opts).or_raise()?)
}

/// `_monotonicity(x)`: 1 if the numbers never fall, -1 if they never rise, else 0
pub fn monotonicity<'py>(
    slf: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O:_monotonicity", [c"x"], x: required());
    let x = contiguous(&x, Some(&DType::F64), 1..=1)?;
    Ok(raw::monotonicity(&x).or_raise()?.into_pyobject(slf.py())?.into_any())
}

/// The arrays for an interpolation, and values for places before and behind the points; `None` for
/// the default.
fn points<T>(
    [x, xp, fp]: [&Object<'_>; 3],
    dtype: &DType,
    beyond: [Option<&Object<'_>>; 2],
    read: impl Fn(&Object<'_>) -> PyResult<T>,
) -> PyResult<([NdArray; 3], [Option<T>; 2])> {
    let fp = contiguous(fp, Some(dtype), 1..=1)?;
    let xp = contiguous(xp, Some(&DType::F64), 1..=1)?;
    let x = contiguous(x, Some(&DType::F64), 0..=MAXDIMS)?;
    // The core crate tells what is wrong with the lengths, and that comes first.
    let mut values = [None, None];
    if x.size() != 0 && xp.size() != 0 && fp.size() == xp.size() {
        for (value, given) in values.iter_mut().zip(beyond) {
            *value = given.filter(|given| !given.is_none()).map(&read).transpose()?;
        }
    }
    Ok(([x, xp, fp], values))
}

/// `interp(x, xp, fp, left=None, right=None)`
pub fn interp<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "interp",
        x: "x" => any,
        xp: "xp" => any,
        fp: "fp" => any,
        left: "|left" ? any,
        right: "|right" ? any,
    );
    let read = |o: &Object<'_>| o.extract::<f64>().map(c128::from);
    let ([x, xp, fp], [left, right]) = points([x, xp, fp], &DType::F64, [left, right], read)?;
    let opts = InterpOpts { left, right, ..Default::default() };
    result(slf, raw::interp_with(&x, &xp, &fp, &opts).or_raise()?)
}

/// `interp_complex(x, xp, fp, left=None, right=None)`
pub fn interp_complex<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "interp_complex",
        x: "x" => any,
        xp: "xp" => any,
        fp: "fp" => any,
        left: "|left" ? any,
        right: "|right" ? any,
    );
    let complex = |o: &Object<'_>| {
        // SAFETY: a valid object.
        let value = unsafe { ffi::PyComplex_AsCComplex(o.as_ptr()) };
        match PyErr::take(o.py()) {
            Some(error) => Err(error),
            None => Ok(c128::new(value.real, value.imag)),
        }
    };
    let ([x, xp, fp], [left, right]) = points([x, xp, fp], &DType::C128, [left, right], complex)?;
    result(slf, raw::interp_complex(&x, &xp, &fp, left, right).or_raise()?)
}

fn result<'py>(slf: &Object<'py>, made: NdArray) -> PyResult<Object<'py>> {
    scalar_or_array(array::new(slf.py(), made)?)
}

/// The result of a function of one array, in the class of that array, which `__array_finalize__` does
/// not get to see.
fn like<'py>(object: &Object<'py>, made: NdArray) -> PyResult<Object<'py>> {
    array::create(object.py(), &object.get_type(), made, None, None)
}

fn bit_order(
    name: Option<&CStr>,
    parse: fn(&str) -> rustynumpy_core::Result<BitOrder>,
) -> PyResult<BitOrder> {
    name.map_or(Ok(BitOrder::Big), |name| parse(&name.to_string_lossy()).or_raise())
}

/// [`check_axis`] for an array with a dtype that the function takes. The core crate reports others
/// before the axis.
fn flat<'py>(
    object: Object<'py>,
    axis: Option<isize>,
    valid: bool,
) -> PyResult<(Object<'py>, Option<isize>)> {
    if valid { check_axis(&object, axis) } else { Ok((object, axis)) }
}

/// `np.packbits(a, axis=None, bitorder='big')`
pub fn packbits<'py>(
    _: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&s:pack", [c"in", c"axis", c"bitorder"],
        object: required(), axis: with(converters::axis), order: text());
    let bitorder = bit_order(order, |text| text.parse())?;
    let object = coerce::from_any(&object, None)?;
    let num = array::this(&object).borrow().dtype().num();
    let (object, axis) = flat(object, axis.flatten(), num.is_bool() || num.is_integer())?;
    let bits = array::this(&object).handle();
    let opts = PackbitsOpts { axis, bitorder, ..Default::default() };
    like(&object, raw::packbits_with(&bits, &opts).or_raise()?)
}

/// `np.unpackbits(a, axis=None, count=None, bitorder='big')`
pub fn unpackbits<'py>(
    _: &Object<'py>,
    args: &Object<'py>,
    kwargs: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    parse_tuple!(args, kwargs, c"O|O&Os:unpack", [c"in", c"axis", c"count", c"bitorder"],
        object: required(), axis: with(converters::axis), count: optional(), order: text());
    let bitorder = bit_order(order, BitOrder::parse_for_unpackbits)?;
    let object = coerce::from_any(&object, None)?;
    let num = array::this(&object).borrow().dtype().num();
    let (object, axis) = flat(object, axis.flatten(), num == TypeNum::UByte)?;
    let bytes = array::this(&object).handle();
    let mut opts = UnpackbitsOpts { axis, bitorder, ..Default::default() };
    if let Some(count) = count.filter(|n| !n.is_none()) {
        // Errors in the array and the axis come first.
        opts.count = match int_from_index(&count) {
            Ok(count) => Some(count),
            Err(error) => return raw::unpackbits_with(&bytes, &opts).or_raise().and(Err(error)),
        };
    }
    like(&object, raw::unpackbits_with(&bytes, &opts).or_raise()?)
}

/// `_unique_hash(arr, equal_nan=True)`: the different elements in any order, or `NotImplemented`
pub fn unique_hash<'py>(slf: &Object<'py>, args: Args<'_, 'py>) -> PyResult<Object<'py>> {
    parse_args!(args, "_unique_hash",
        array: "arr" => |o| coerce::to_array(o, None),
        equal_nan: "|equal_nan" => boolean; true,
    );
    match raw::unique_hash(&array, equal_nan).or_raise()? {
        Some(unique) => array::new(slf.py(), unique),
        None => Ok(slf.py().NotImplemented().into_bound(slf.py())),
    }
}
