//! Distributions whose parameters depend on each other: `uniform`, `triangular`, `hypergeometric`
//! and `negative_binomial`.

use pyo3::exceptions::{PyOverflowError, PyValueError};
use pyo3::prelude::*;
use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_random::dist;

use super::arrays::{any, float_op};
use super::common::{Constraint as C, Number, POISSON_LAM_MAX, Param, draws, is_number};
use super::convert::{self, elements};
use super::source::{Bits, Source};
use crate::runtime::Object;

fn error<T>(message: &str) -> PyResult<T> {
    Err(PyValueError::new_err(message.to_owned()))
}

/// Parameters as arrays, or as numbers if none of them has dimensions. `None` stands for a default
/// value.
enum Values<const N: usize> {
    Arrays([NdArray; N]),
    Numbers([Number; N]),
}

/// Where the values come from if all arrays turn out to have no dimensions.
#[derive(Clone, Copy)]
enum Single {
    /// The objects are converted again, as Cython does it for C types.
    Object,
    /// The arrays.
    Element,
}

fn values<'py, const N: usize>(
    params: [Result<&Object<'py>, f64>; N],
    dtype: &DType,
    single: Single,
) -> PyResult<Values<N>> {
    let integers = dtype.is_equivalent(&DType::I64);
    let mut arrays: [Option<NdArray>; N] = std::array::from_fn(|_| None);
    let mut numbers = [Number::default(); N];
    for i in 0..N {
        numbers[i] = match params[i] {
            Err(value) => Number::from_f64(value),
            Ok(object) if is_number(object) => number(object, integers)?,
            Ok(object) => {
                arrays[i] = Some(convert::to_array(object, dtype, Casting::Safe)?);
                continue;
            }
        };
    }
    if arrays.iter().flatten().all(|array| array.ndim() == 0) {
        for i in 0..N {
            if let (Some(array), Ok(object)) = (&arrays[i], params[i]) {
                numbers[i] = match single {
                    Single::Object => number(object, integers)?,
                    Single::Element => Number::from_array(array),
                };
            }
        }
        return Ok(Values::Numbers(numbers));
    }
    let mut numbers = numbers.iter();
    Ok(Values::Arrays(arrays.map(|array| {
        let number = numbers.next().copied().unwrap_or_default();
        match array {
            Some(array) => array,
            None if integers => NdArray::from_elem(number.i()),
            None => NdArray::from_elem(number.f()),
        }
    })))
}

fn number(object: &Object<'_>, integer: bool) -> PyResult<Number> {
    Ok(match integer {
        true => Number::from_i64(convert::int64(object)?),
        false => Number::from_f64(convert::double(object)?),
    })
}

/// `uniform(low, high, size)`. Only `Generator` refuses `high < low`.
pub fn uniform<'py>(
    source: &Source,
    py: Python<'py>,
    [low, high, size]: [Option<&Object<'py>>; 3],
    generator: bool,
) -> PyResult<Object<'py>> {
    let constraint = if generator { C::NonNegative } else { C::None };
    let draw = |bits: &mut Bits, [low, range]: [Number; 2]| dist::uniform(bits, low.f(), range.f());
    match values([low.ok_or(0.0), high.ok_or(1.0)], &DType::F64, Single::Object)? {
        Values::Numbers([low, high]) => {
            let range = high.f() - low.f();
            if !range.is_finite() {
                return Err(PyOverflowError::new_err(match generator {
                    true => "high - low range exceeds valid bounds",
                    false => "Range exceeds valid bounds",
                }));
            }
            let params = [
                Param::number(low.f(), "", C::None),
                Param::number(range, "high - low", constraint),
            ];
            draws(source, py, params, size, None, draw)
        }
        Values::Arrays([low, high]) => {
            let range = float_op("subtract", &high, &low, |high, low| high - low)?;
            if elements::<f64>(&range).any(|range| !range.is_finite()) {
                return Err(PyOverflowError::new_err("Range exceeds valid bounds"));
            }
            let params =
                [Param::array(&low, "", C::None), Param::array(&range, "high - low", constraint)];
            draws(source, py, params, size, None, draw)
        }
    }
}

/// `triangular(left, mode, right, size)`
pub fn triangular<'py>(
    source: &Source,
    py: Python<'py>,
    [left, mode, right]: [&Object<'py>; 3],
    size: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let draw = |bits: &mut Bits, [left, mode, right]: [Number; 3]| {
        dist::triangular(bits, left.f(), mode.f(), right.f())
    };
    match values([Ok(left), Ok(mode), Ok(right)], &DType::F64, Single::Object)? {
        Values::Numbers(numbers) => {
            let [left, mode, right] = numbers.map(Number::f);
            if left > mode {
                return error("left > mode");
            }
            if mode > right {
                return error("mode > right");
            }
            if left == right {
                return error("left == right");
            }
            let params = numbers.map(|value| Param::number(value.f(), "", C::None));
            draws(source, py, params, size, None, draw)
        }
        Values::Arrays([left, mode, right]) => {
            if any(py, "greater", &left, &mode)? {
                return error("left > mode");
            }
            if any(py, "greater", &mode, &right)? {
                return error("mode > right");
            }
            if any(py, "equal", &left, &right)? {
                return error("left == right");
            }
            let params = [&left, &mode, &right].map(|array| Param::array(array, "", C::None));
            draws(source, py, params, size, None, draw)
        }
    }
}

/// `hypergeometric(ngood, nbad, nsample, size)`. `max` is a limit for the first two.
pub fn hypergeometric<'py>(
    source: &Source,
    py: Python<'py>,
    [good, bad, sample]: [&Object<'py>; 3],
    size: Option<&Object<'py>>,
    max: Option<i64>,
    constraints: [C; 3],
    draw: fn(&mut Bits, i64, i64, i64) -> i64,
) -> PyResult<Object<'py>> {
    let names = ["ngood", "nbad", "nsample"];
    let too_large = |max: i64| error(&format!("both ngood and nbad must be less than {max}"));
    let too_few = || error("ngood + nbad < nsample");
    let draw = |bits: &mut Bits, [good, bad, sample]: [Number; 3]| {
        draw(bits, good.i(), bad.i(), sample.i())
    };
    match values([Ok(good), Ok(bad), Ok(sample)], &DType::I64, Single::Object)? {
        Values::Numbers(numbers) => {
            let [good, bad, sample] = numbers.map(Number::i);
            if let Some(max) = max.filter(|&max| good >= max || bad >= max) {
                return too_large(max);
            }
            if good.wrapping_add(bad) < sample {
                return too_few();
            }
            let params =
                std::array::from_fn(|i| Param::int(numbers[i].i(), names[i], constraints[i]));
            draws(source, py, params, size, None, draw)
        }
        Values::Arrays([good, bad, sample]) => {
            if let Some(max) = max
                && [&good, &bad].iter().any(|n| elements::<i64>(n).any(|n| n >= max))
            {
                return too_large(max);
            }
            let sum = super::arrays::add(&good, &bad)?;
            if any(py, "less", &sum, &sample)? {
                return too_few();
            }
            let arrays = [&good, &bad, &sample];
            let params = std::array::from_fn(|i| {
                Param::array(arrays[i], names[i], constraints[i]).integer()
            });
            draws(source, py, params, size, None, draw)
        }
    }
}

/// `Generator.negative_binomial(n, p, size)`
pub fn negative_binomial<'py>(
    source: &Source,
    py: Python<'py>,
    [n, p]: [&Object<'py>; 2],
    size: Option<&Object<'py>>,
) -> PyResult<Object<'py>> {
    let draw = |bits: &mut Bits, [n, p]: [Number; 2]| dist::negative_binomial(bits, n.f(), p.f());
    // The parameter of the Poisson distribution that the numbers come from can become too large.
    let too_large = || error("n too large or p too small, see Generator.negative_binomial Notes");
    match values([Ok(p), Ok(n)], &DType::F64, Single::Element)? {
        Values::Numbers([p, n]) => {
            let (n, p) = (n.f(), p.f());
            C::PositiveNotNan.check(n, "n")?;
            C::BoundedGt01.check(p, "p")?;
            if (1.0 - p) / p * (n + 10.0 * n.sqrt()) > POISSON_LAM_MAX {
                return too_large();
            }
            let params = [Param::number(n, "n", C::None), Param::number(p, "p", C::None)];
            draws(source, py, params, size, None, draw)
        }
        Values::Arrays([p, n]) => {
            C::PositiveNotNan.check_all(|| elements(&n), "n")?;
            C::BoundedGt01.check_all(|| elements(&p), "p")?;
            let odds = float_op("divide", &p, &p, |p, _| (1.0 - p) / p)?;
            let bound = float_op("multiply", &n, &n, |n, _| n + 10.0 * n.sqrt())?;
            let max = float_op("multiply", &odds, &bound, |a, b| a * b)?;
            if elements::<f64>(&max).any(|max| max > POISSON_LAM_MAX) {
                return too_large();
            }
            let params = [Param::array(&n, "n", C::None), Param::array(&p, "p", C::None)];
            draws(source, py, params, size, None, draw)
        }
    }
}
