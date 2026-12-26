//! Distributions whose parameters depend on each other: `uniform`, `triangular`, `hypergeometric`
//! and `negative_binomial`.

use rustynumpy_core::args::Casting;
use rustynumpy_core::array::NdArray;
use rustynumpy_core::bail;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{Error, Result};

use super::argument::{Argument, SizeArg};
use super::arith::{add, any, float_op};
use super::constraint::{Constraint as C, POISSON_LAM_MAX};
use super::draws::{Drawn, Number, Param, Stream, draws};
use super::walk::elements;
use crate::dist;

/// Parameters as arrays, or as numbers if none of them has dimensions.
enum Values<const N: usize> {
    Arrays([NdArray; N]),
    Numbers([Number; N]),
}

/// Where the values come from if all arrays turn out to have no dimensions.
#[derive(Clone, Copy)]
enum Single {
    /// The arguments are converted again, as Cython does it for C types.
    Argument,
    /// The arrays.
    Element,
}

/// Convert the parameters. Numbers instead of arguments are default values.
fn values<const N: usize>(
    params: [std::result::Result<&dyn Argument, f64>; N],
    dtype: &DType,
    single: Single,
) -> Result<Values<N>> {
    let integers = dtype.is_equivalent(&DType::I64);
    let mut arrays: [Option<NdArray>; N] = std::array::from_fn(|_| None);
    let mut numbers = [Number::default(); N];
    for i in 0..N {
        numbers[i] = match params[i] {
            Err(value) => Number::from_f64(value),
            Ok(given) if given.is_number() => number(given, integers)?,
            Ok(given) => {
                arrays[i] = Some(given.to_array(dtype, Casting::Safe)?);
                continue;
            }
        };
    }
    if arrays.iter().flatten().all(|array| array.ndim() == 0) {
        for i in 0..N {
            if let (Some(array), Ok(given)) = (&arrays[i], params[i]) {
                numbers[i] = match single {
                    Single::Argument => number(given, integers)?,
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

fn number(given: &dyn Argument, integer: bool) -> Result<Number> {
    Ok(match integer {
        true => Number::from_i64(given.to_i64()?),
        false => Number::from_f64(given.to_f64()?),
    })
}

/// `uniform(low, high, size)`. Only `Generator` refuses `high < low`.
pub fn uniform<S: Stream>(
    stream: &S,
    [low, high]: [Option<&dyn Argument>; 2],
    size: Option<&dyn SizeArg>,
    generator: bool,
) -> Result<Drawn> {
    let constraint = if generator { C::NonNegative } else { C::None };
    let draw =
        |bits: &mut S::Bits, [low, range]: [Number; 2]| dist::uniform(bits, low.f(), range.f());
    match values([low.ok_or(0.0), high.ok_or(1.0)], &DType::F64, Single::Argument)? {
        Values::Numbers([low, high]) => {
            let range = high.f() - low.f();
            if !range.is_finite() {
                return Err(Error::overflow(match generator {
                    true => "high - low range exceeds valid bounds",
                    false => "Range exceeds valid bounds",
                }));
            }
            let params = [
                Param::number(low.f(), "", C::None),
                Param::number(range, "high - low", constraint),
            ];
            draws(stream, params, size, None, draw)
        }
        Values::Arrays([low, high]) => {
            let range = float_op("subtract", &high, &low, |high, low| high - low)?;
            if elements::<f64>(&range).any(|range| !range.is_finite()) {
                bail!(Overflow, "Range exceeds valid bounds");
            }
            let params =
                [Param::array(&low, "", C::None), Param::array(&range, "high - low", constraint)];
            draws(stream, params, size, None, draw)
        }
    }
}

/// `triangular(left, mode, right, size)`
pub fn triangular<S: Stream>(
    stream: &S,
    [left, mode, right]: [&dyn Argument; 3],
    size: Option<&dyn SizeArg>,
) -> Result<Drawn> {
    let draw = |bits: &mut S::Bits, [left, mode, right]: [Number; 3]| {
        dist::triangular(bits, left.f(), mode.f(), right.f())
    };
    let check = |wrong: [bool; 3]| {
        let messages = ["left > mode", "mode > right", "left == right"];
        match wrong.iter().position(|&wrong| wrong) {
            Some(i) => Err(Error::value(messages[i])),
            None => Ok(()),
        }
    };
    match values([Ok(left), Ok(mode), Ok(right)], &DType::F64, Single::Argument)? {
        Values::Numbers(numbers) => {
            let [left, mode, right] = numbers.map(Number::f);
            check([left > mode, mode > right, left == right])?;
            let params = numbers.map(|value| Param::number(value.f(), "", C::None));
            draws(stream, params, size, None, draw)
        }
        Values::Arrays([left, mode, right]) => {
            check([any("greater", &left, &mode)?, false, false])?;
            check([false, any("greater", &mode, &right)?, false])?;
            check([false, false, any("equal", &left, &right)?])?;
            let params = [&left, &mode, &right].map(|array| Param::array(array, "", C::None));
            draws(stream, params, size, None, draw)
        }
    }
}

/// `hypergeometric(ngood, nbad, nsample, size)`. The first two have to be below `max`.
pub fn hypergeometric<S: Stream>(
    stream: &S,
    [good, bad, sample]: [&dyn Argument; 3],
    size: Option<&dyn SizeArg>,
    max: Option<i64>,
    constraints: [C; 3],
    draw: fn(&mut S::Bits, i64, i64, i64) -> i64,
) -> Result<Drawn> {
    let names = ["ngood", "nbad", "nsample"];
    let too_few = || Err(Error::value("ngood + nbad < nsample"));
    let draw = |bits: &mut S::Bits, [good, bad, sample]: [Number; 3]| {
        draw(bits, good.i(), bad.i(), sample.i())
    };
    match values([Ok(good), Ok(bad), Ok(sample)], &DType::I64, Single::Argument)? {
        Values::Numbers(numbers) => {
            let [good, bad, sample] = numbers.map(Number::i);
            if let Some(max) = max.filter(|&max| good >= max || bad >= max) {
                bail!(Value, "both ngood and nbad must be less than {max}");
            }
            if good.wrapping_add(bad) < sample {
                return too_few();
            }
            let params =
                std::array::from_fn(|i| Param::int(numbers[i].i(), names[i], constraints[i]));
            draws(stream, params, size, None, draw)
        }
        Values::Arrays([good, bad, sample]) => {
            if let Some(max) = max
                && [&good, &bad].iter().any(|n| elements::<i64>(n).any(|n| n >= max))
            {
                bail!(Value, "both ngood and nbad must be less than {max}");
            }
            if any("less", &add(&good, &bad)?, &sample)? {
                return too_few();
            }
            let arrays = [&good, &bad, &sample];
            let params = std::array::from_fn(|i| {
                Param::array(arrays[i], names[i], constraints[i]).integer()
            });
            draws(stream, params, size, None, draw)
        }
    }
}

/// `Generator.negative_binomial(n, p, size)`
pub fn negative_binomial<S: Stream>(
    stream: &S,
    [n, p]: [&dyn Argument; 2],
    size: Option<&dyn SizeArg>,
) -> Result<Drawn> {
    let draw =
        |bits: &mut S::Bits, [n, p]: [Number; 2]| dist::negative_binomial(bits, n.f(), p.f());
    // The parameter of the Poisson distribution that the numbers come from can become too large.
    let check = |too_large: bool| match too_large {
        true => bail!(Value, "n too large or p too small, see Generator.negative_binomial Notes"),
        false => Ok(()),
    };
    match values([Ok(p), Ok(n)], &DType::F64, Single::Element)? {
        Values::Numbers([p, n]) => {
            let (n, p) = (n.f(), p.f());
            C::PositiveNotNan.check(n, "n")?;
            C::BoundedGt01.check(p, "p")?;
            check((1.0 - p) / p * (n + 10.0 * n.sqrt()) > POISSON_LAM_MAX)?;
            let params = [Param::number(n, "n", C::None), Param::number(p, "p", C::None)];
            draws(stream, params, size, None, draw)
        }
        Values::Arrays([p, n]) => {
            C::PositiveNotNan.check_all(|| elements(&n), "n")?;
            C::BoundedGt01.check_all(|| elements(&p), "p")?;
            let odds = float_op("divide", &p, &p, |p, _| (1.0 - p) / p)?;
            let bound = float_op("multiply", &n, &n, |n, _| n + 10.0 * n.sqrt())?;
            let max = float_op("multiply", &odds, &bound, |a, b| a * b)?;
            check(elements::<f64>(&max).any(|max| max > POISSON_LAM_MAX))?;
            let params = [Param::array(&n, "n", C::None), Param::array(&p, "p", C::None)];
            draws(stream, params, size, None, draw)
        }
    }
}
