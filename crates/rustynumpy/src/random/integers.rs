//! Integers between two bounds: `_bounded_integers.pyx`.

use super::Parameter;
use super::bit_generators::Bits;
use super::draw::{Draw, Outcome, Values, filled, unsupported_dtype, whole_numbers};
use super::kernel::bounded::{
    BitBuffer, BoundedInt, check_integer_bounds, check_integer_bounds_broadcast, random_bounded,
    random_bounded_fill,
};
use crate::args::{Number, Operand};
use crate::warnings::{WarningKind, warn};
use crate::{Array, ArrayView, DType, Element, Endian, calls};
use rustynumpy_core as engine;
use rustynumpy_core::dims::{Dims, broadcast_shapes};
use std::ops::{Range, RangeInclusive};

/// What [`integers`](super::Generator::integers) and [`randint`](super::RandomState::randint) draw
/// from:
///
/// | in Python | here |
/// | --- | --- |
/// | `rng.integers(0, 10)` | `0..10` |
/// | `rng.integers(1, 6, endpoint=True)` | `1..=6` |
/// | `rng.integers(10)` | `10`, or `0..10` |
/// | `rng.integers([0, 5], [10, 20])` | `([0, 5], [10, 20])` |
///
/// Arrays are broadcast. The bounds can be of any integer type.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not a range of integers",
    label = "expected `0..10`, `1..=6`, an upper bound, or two bounds as a tuple"
)]
pub trait IntegerRange {
    /// `T` if the bounds are numbers, and an [`Array`] if there are arrays.
    type Drawn<T: Outcome>: Outcome;

    #[doc(hidden)]
    fn bounds(&self) -> Bounds<'_>;
}

#[doc(hidden)]
#[derive(Debug)]
pub struct Bounds<'a> {
    pub(super) low: Operand<'a>,
    pub(super) high: Operand<'a>,
    /// Whether the upper bound is one of the possible numbers.
    pub(super) is_closed: bool,
}

impl<P: Parameter> IntegerRange for Range<P> {
    type Drawn<T: Outcome> = P::Drawn<T>;

    fn bounds(&self) -> Bounds<'_> {
        Bounds {
            low: self.start.operand(),
            high: self.end.operand(),
            is_closed: false,
        }
    }
}

impl<P: Parameter> IntegerRange for RangeInclusive<P> {
    type Drawn<T: Outcome> = P::Drawn<T>;

    fn bounds(&self) -> Bounds<'_> {
        Bounds {
            low: self.start().operand(),
            high: self.end().operand(),
            is_closed: true,
        }
    }
}

impl<L: Parameter, H: Parameter> IntegerRange for (L, H) {
    type Drawn<T: Outcome> = L::Drawn<H::Drawn<T>>;

    fn bounds(&self) -> Bounds<'_> {
        Bounds {
            low: self.0.operand(),
            high: self.1.operand(),
            is_closed: false,
        }
    }
}

/// From zero up to this.
impl<P: Parameter> IntegerRange for P {
    type Drawn<T: Outcome> = P::Drawn<T>;

    fn bounds(&self) -> Bounds<'_> {
        Bounds {
            low: Operand::Number(Number::Int(0)),
            high: self.operand(),
            is_closed: false,
        }
    }
}

/// `Generator.integers`, or `RandomState.randint` with `use_masked`.
pub(super) fn integers(
    rng: &mut Bits,
    range: &impl IntegerRange,
    options: Draw,
    use_masked: bool,
) -> engine::Result<Values> {
    const NOT_NATIVE: &str = "Providing a dtype with a non-native byteorder is not supported. If \
                              you require platform-independent byteorder, call byteswap when \
                              required.";
    let (function, accepted): (_, &[_]) = match use_masked {
        true => ("randint", &[]),
        false => ("integers", &["endpoint"]),
    };
    options.only(function, accepted)?;
    let mut bounds = range.bounds();
    bounds.is_closed |= options.endpoint.unwrap_or(false);
    let source = Source { rng, use_masked };
    let Some(dtype) = options.dtype.get()? else {
        return source.integers::<i64>(bounds, options.size, Values::Int);
    };
    let mut dtype = dtype.clone();
    if !dtype.is_native() {
        if !use_masked {
            return Err(engine::Error::value(NOT_NATIVE));
        }
        let text = "In future version, providing byteorder will raise a ValueError";
        warn(WarningKind::Deprecation, format!("{NOT_NATIVE}\n{text}"));
        dtype = dtype.new_byteorder(Endian::Native);
    }
    macro_rules! dispatch {
        ($($t:ty)*) => {
            $(if dtype == DType::of::<$t>() {
                let one = |number: $t| Values::Array(Array::of_number(number));
                return source.integers::<$t>(bounds, options.size, one);
            })*
        };
    }
    dispatch!(bool i8 u8 i16 u16 i32 u32 i64 u64);
    Err(unsupported_dtype(&dtype, function))
}

/// The bits, and the algorithm that makes integers out of them.
struct Source<'a> {
    rng: &'a mut Bits,
    /// Rejection with a mask instead of the algorithm by Lemire.
    use_masked: bool,
}

impl Source<'_> {
    /// `_rand_int64` and so on. `one` is for a result that is not an array.
    fn integers<T: BoundedInt + Element>(
        self,
        bounds: Bounds<'_>,
        size: Option<Dims>,
        one: impl FnOnce(T) -> Values,
    ) -> engine::Result<Values> {
        let Source { rng, use_masked } = self;
        let is_closed = bounds.is_closed;
        if let Some(size) = &size
            && size.contains(&0)
        {
            return filled(size, |_: &mut [T]| {});
        }
        let (low, high) = (bound(bounds.low)?, bound(bounds.high)?);
        let (low, high) = match (low, high) {
            (Bound::One(low), Bound::One(high)) => {
                let (low, high) = check_integer_bounds::<T>(low, high, is_closed)?;
                let mut draw = |out: &mut [T]| random_bounded_fill(rng, low, high, use_masked, out);
                return match size {
                    Some(size) => filled(&size, draw),
                    None => {
                        let mut number = [low];
                        draw(&mut number);
                        Ok(one(number[0]))
                    }
                };
            }
            (low, high) => (low.into_list()?, high.into_list()?),
        };

        let (low_indices, high_indices) = (&low.indices, &high.indices);
        let shape = broadcast_shapes(&[&low_indices.raw().shape, &high_indices.raw().shape])?;
        let mut result = Array::zeroed(size.as_ref().unwrap_or(&shape), &DType::of::<T>())?;
        let shape = calls::broadcast_shape(&[low_indices, high_indices, &result])?;
        let low_indices = calls::broadcast_to(low_indices, &shape)?;
        let high_indices = calls::broadcast_to(high_indices, &shape)?;
        let pairs = || -> engine::Result<_> {
            let indices = low_indices.typed_view::<i64>()?.iter();
            let indices = indices.zip(high_indices.typed_view::<i64>()?);
            Ok(indices.map(|(&i, &j)| (low.numbers[i as usize], high.numbers[j as usize])))
        };
        let (all_low, all_high) = (low.numbers.iter().copied(), high.numbers.iter().copied());
        check_integer_bounds_broadcast::<T>(all_low, all_high, pairs()?, is_closed)?;

        let mut buffer = BitBuffer::default();
        // If the size has fewer elements than the bounds, the first ones count, as in NumPy.
        for (number, (low, high)) in result
            .elements_mut()?
            .typed_mut::<T>()?
            .iter_mut()
            .zip(pairs()?)
        {
            let (low, high) =
                check_integer_bounds::<T>(low, high, is_closed).expect("all bounds were checked");
            *number = random_bounded(rng, low, high, use_masked, &mut buffer);
        }
        Ok(Values::Array(result))
    }
}

/// A lower or upper bound.
enum Bound {
    One(i128),
    Each(List),
}

/// Many bounds.
struct List {
    numbers: Vec<i128>,
    /// An array of the original shape with the indices of the numbers.
    indices: ArrayView<'static>,
}

impl List {
    fn new(numbers: Vec<i128>, shape: &[isize]) -> engine::Result<List> {
        let indices = Array::of_vec((0..numbers.len() as i64).collect());
        let indices = indices.reshaped(shape)?;
        Ok(List { numbers, indices })
    }
}

impl Bound {
    fn into_list(self) -> engine::Result<List> {
        match self {
            Bound::One(number) => List::new(vec![number], &[]),
            Bound::Each(list) => Ok(list),
        }
    }
}

fn bound(operand: Operand<'_>) -> engine::Result<Bound> {
    let array = match operand {
        Operand::Number(Number::Int(number)) => return Ok(Bound::One(number)),
        operand => operand.into_view(),
    };
    let numbers = whole_numbers(&array)?;
    match (array.ndim(), &numbers[..]) {
        (0, &[number]) => Ok(Bound::One(number)),
        _ => List::new(numbers, &array.raw().shape).map(Bound::Each),
    }
}
