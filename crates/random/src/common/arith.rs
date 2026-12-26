//! What `random/*.pyx` calculates with functions of NumPy: comparisons and sums over the arguments.

use std::cmp::Ordering;

use rustynumpy_core::args::{Casting, Dims, checked_nbytes};
use rustynumpy_core::array::{NdArray, broadcast_operands};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::element::Element;
use rustynumpy_core::error::Result;
use rustynumpy_core::{bail, errstate, umath};
use rustynumpy_math::fpe::FpFlags;

use super::walk::{Walk, cast, elements};

/// An array of integers or floating point numbers.
struct Numbers {
    array: NdArray,
    read: unsafe fn(*mut u8) -> Number,
}

#[derive(Clone, Copy)]
enum Number {
    Int(i128),
    Float(f64),
}

impl Number {
    fn compare(self, other: Number) -> Option<Ordering> {
        let float = |number| match number {
            Number::Int(value) => value as f64,
            Number::Float(value) => value,
        };
        match (self, other) {
            (Number::Int(a), Number::Int(b)) => Some(a.cmp(&b)),
            (a, b) => float(a).partial_cmp(&float(b)),
        }
    }
}

impl Numbers {
    /// `None` for arrays of anything else.
    fn new(array: &NdArray) -> Result<Option<Numbers>> {
        // SAFETY (for all three): `at` is the address of an element, and the arrays are aligned.
        unsafe fn signed(at: *mut u8) -> Number {
            Number::Int(unsafe { at.cast::<i64>().read() }.into())
        }
        unsafe fn unsigned(at: *mut u8) -> Number {
            Number::Int(unsafe { at.cast::<u64>().read() }.into())
        }
        unsafe fn floating(at: *mut u8) -> Number {
            Number::Float(unsafe { at.cast::<f64>().read() })
        }
        let num = array.dtype().num();
        let (dtype, read): (_, unsafe fn(*mut u8) -> Number) = if num.is_signed() {
            (DType::I64, signed)
        } else if num.is_unsigned() || num.is_bool() {
            (DType::U64, unsigned)
        } else if num.is_float() {
            (DType::F64, floating)
        } else {
            return Ok(None);
        };
        Ok(Some(Numbers { array: cast(array, &dtype, Casting::Unsafe)?, read }))
    }
}

/// The shape of `a + b`.
fn common_shape(a: &NdArray, b: &NdArray) -> Result<Dims> {
    let shape = broadcast_operands(&[a.shape(), b.shape()])?;
    checked_nbytes(&shape, size_of::<f64>())?;
    Ok(shape)
}

/// `np.any(np.name(a, b))` for a comparison: `less`, `less_equal`, `greater`, `greater_equal` or
/// `equal`. Panics for other names.
pub fn any(name: &'static str, a: &NdArray, b: &NdArray) -> Result<bool> {
    type Call = fn(&NdArray, &NdArray) -> Result<NdArray>;
    let (test, call): (fn(Ordering) -> bool, Call) = match name {
        "less" => (Ordering::is_lt, |a, b| umath::less(a, b)),
        "less_equal" => (Ordering::is_le, |a, b| umath::less_equal(a, b)),
        "greater" => (Ordering::is_gt, |a, b| umath::greater(a, b)),
        "greater_equal" => (Ordering::is_ge, |a, b| umath::greater_equal(a, b)),
        "equal" => (Ordering::is_eq, |a, b| umath::equal(a, b)),
        _ => panic!("{name} is not one of the comparisons"),
    };
    let (Some(x), Some(y)) = (Numbers::new(a)?, Numbers::new(b)?) else {
        return any_true(&call(a, b)?);
    };
    let shape = common_shape(a, b)?;
    let mut walk = Walk::new(&shape, [&x.array, &y.array]);
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of the arrays that the functions belong to.
        let order = unsafe { (x.read)(p).compare((y.read)(q)) };
        if order.is_some_and(test) {
            return Ok(true);
        }
    }
    Ok(false)
}

/// An empty vector with space for `n` elements, or the error of `np.empty(n, T)`.
pub fn space<T: Element>(n: usize) -> Result<Vec<T>> {
    let mut made = Vec::new();
    if made.try_reserve_exact(n).is_err() {
        NdArray::zeros(n, T::DTYPE)?;
        bail!(Memory, "Unable to allocate memory for {n} elements of type {}", T::DTYPE);
    }
    Ok(made)
}

/// `np.any(array)`
pub fn any_true(array: &NdArray) -> Result<bool> {
    let array = cast(array, &DType::BOOL, Casting::Unsafe)?;
    Ok(elements::<bool>(&array).any(|value| value))
}

/// `np.name(a, b)` for two arrays of `float64`, with the errors that `calculate` reports.
pub(super) fn float_op(
    name: &str,
    a: &NdArray,
    b: &NdArray,
    calculate: impl Fn(f64, f64) -> f64,
) -> Result<NdArray> {
    let shape = common_shape(a, b)?;
    let mut walk = Walk::new(&shape, [a, b]);
    let mut flags = FpFlags::EMPTY;
    let mut made = space(shape.iter().product())?;
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of aligned arrays of `float64`.
        let (x, y) = unsafe { (p.cast::<f64>().read(), q.cast::<f64>().read()) };
        let value = calculate(x, y);
        if value.is_finite() {
            // The usual case.
        } else if value.is_nan() && !x.is_nan() && !y.is_nan() {
            flags |= FpFlags::INVALID;
        } else if value.is_infinite() && x.is_finite() && y.is_finite() {
            flags |= FpFlags::OVERFLOW;
        }
        made.push(value);
    }
    errstate::report(name, flags)?;
    NdArray::from_shape_vec(&shape[..], made)
}

/// `np.add(a, b)` for two arrays of `int64`.
pub(super) fn add(a: &NdArray, b: &NdArray) -> Result<NdArray> {
    let shape = common_shape(a, b)?;
    let mut walk = Walk::new(&shape, [a, b]);
    let mut made = space(shape.iter().product())?;
    while let Some([p, q]) = walk.next() {
        // SAFETY: elements of aligned arrays of `int64`.
        made.push(unsafe { p.cast::<i64>().read().wrapping_add(q.cast::<i64>().read()) });
    }
    NdArray::from_shape_vec(&shape[..], made)
}
