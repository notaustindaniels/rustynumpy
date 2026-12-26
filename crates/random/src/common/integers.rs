//! Integers from a range, for `Generator.integers` and `RandomState.randint`
//! (`random/_bounded_integers.pyx.in`).

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::{NdArray, broadcast};
use rustynumpy_core::create::{LikeOpts, empty_like_with};
use rustynumpy_core::dtype::{DType, can_cast_dtypes};
use rustynumpy_core::element::Element;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::{bail, err};

use super::argument::{Argument, SizeArg};
use super::arith::{any, any_true};
use super::draws::{Drawn, FillKernel, Stream, Target};
use super::walk::{Walk, cast, elements};
use crate::BitSource;
use crate::dist::{self, BoundedBuffer, BoundedInt};

/// A type of integers to draw.
trait Integer: BoundedInt + Element + Copy {
    const NAME: &'static str;
    const MIN: i128;
    const MAX: i128;
    /// The larger type for the upper limit (only for types of up to 32 bits).
    const UP: DType;
    /// The lowest bits.
    fn wrap(value: i128) -> Self;
    /// This number, or the one before it.
    fn limit(self, before: bool) -> Self;
}

macro_rules! integers {
    ($($t:ident $name:literal $up:ident),*) => {$(
        impl Integer for $t {
            const NAME: &'static str = $name;
            const MIN: i128 = $t::MIN as i128;
            const MAX: i128 = $t::MAX as i128;
            const UP: DType = DType::$up;
            #[inline]
            fn wrap(value: i128) -> $t {
                value as $t
            }
            #[inline]
            fn limit(self, before: bool) -> $t {
                self.wrapping_sub(before.into())
            }
        }
    )*};
}
integers!(
    i8 "int8" U16, i16 "int16" U32, i32 "int32" U64, i64 "int64" I64,
    u8 "uint8" U16, u16 "uint16" U32, u32 "uint32" U64, u64 "uint64" U64
);

impl Integer for bool {
    const NAME: &'static str = "bool";
    const MIN: i128 = 0;
    const MAX: i128 = 1;
    const UP: DType = DType::U8;
    #[inline]
    fn wrap(value: i128) -> bool {
        value & 1 != 0
    }
    #[inline]
    fn limit(self, before: bool) -> bool {
        self ^ before
    }
}

/// The arguments besides the dtype.
#[derive(Clone, Copy)]
pub struct Range<'a> {
    /// The lower limit, which can be drawn.
    pub low: &'a dyn Argument,
    /// The upper limit.
    pub high: &'a dyn Argument,
    /// The dimensions of the result.
    pub size: Option<&'a dyn SizeArg>,
    /// The method of `RandomState`: draw bits until they are in the range.
    pub masked: bool,
    /// Can the results be `high`?
    pub closed: bool,
}

/// Fills a slice with numbers between two limits.
struct Between<T> {
    low: T,
    high: T,
    masked: bool,
}

impl<T: Integer> FillKernel<T> for Between<T> {
    fn run<B: BitSource + ?Sized>(self, bits: &mut B, out: &mut [T]) {
        dist::bounded_fill(bits, self.low, self.high, self.masked, out);
    }
}

impl Range<'_> {
    /// Integers of a dtype, or `None` if it is not one of the nine that are possible. A single one
    /// is a [`Drawn::Scalar`].
    pub fn draw<S: Stream>(&self, stream: &S, dtype: &DType) -> Result<Option<Drawn>> {
        macro_rules! one_of {
            ($($t:ident)*) => {
                $(if dtype.is_equivalent(&<$t as Element>::DTYPE) {
                    return self.typed::<$t, S>(stream).map(Some);
                })*
            };
        }
        one_of!(i64 i32 i16 i8 u64 u32 u16 u8 bool);
        Ok(None)
    }

    fn typed<T: Integer, S: Stream>(&self, stream: &S) -> Result<Drawn> {
        if let Some(size) = self.size
            && size.is_empty()?
        {
            return Ok(Target::<T>::zeros(&size.dims()?)?.into_drawn());
        }
        let (low, high) = match (self.low.integer(), self.high.integer()) {
            (Some(low), Some(high)) => (low, high),
            _ => {
                let low = limits(self.low)?;
                let high = limits(self.high)?;
                if low.ndim() != 0 || high.ndim() != 0 {
                    return match size_of::<T>() {
                        8 => self.broadcast_64::<T, S>(stream, low, high),
                        _ => self.broadcast::<T, S>(stream, low, high),
                    };
                }
                (whole(self.low, &low)?, whole(self.high, &high)?)
            }
        };
        let high: i128 = if self.closed { high } else { high.saturating_sub(1) };
        if low < T::MIN {
            return Err(out_of_bounds::<T>("low"));
        }
        if high > T::MAX {
            return Err(out_of_bounds::<T>("high"));
        }
        if low > high {
            return Err(self.empty_range(low != 0));
        }
        let (low, high) = (T::wrap(low), T::wrap(high));
        let kernel = Between { low, high, masked: self.masked };
        let Some(size) = self.size else {
            let mut value = [low];
            stream.fill(kernel, &mut value)?;
            return Ok(Drawn::Scalar(NdArray::from_elem(value[0])));
        };
        let target = Target::<T>::zeros(&size.dims()?)?;
        // SAFETY: a new array.
        stream.fill(kernel, unsafe { target.slice() })?;
        Ok(target.into_drawn())
    }

    /// `format_bounds_error`. If `low` is 0, that is most likely its default.
    fn empty_range(&self, low: bool) -> Error {
        Error::value(match (low, self.closed) {
            (false, true) => "high < 0",
            (false, false) => "high <= 0",
            (true, true) => "low > high",
            (true, false) => "low >= high",
        })
    }

    /// Arrays of limits for types of up to 32 bits: comparisons with a larger type are exact.
    fn broadcast<T: Integer, S: Stream>(
        &self,
        stream: &S,
        low: NdArray,
        high: NdArray,
    ) -> Result<Drawn> {
        let outside = |array: &NdArray, name, limit: i128, dtype: &DType| -> Result<bool> {
            if can_cast_dtypes(array.dtype(), &T::DTYPE, Casting::Safe) {
                return Ok(false);
            }
            any(name, array, &NdArray::from_elem(limit as i64).astype(dtype)?)
        };
        if outside(&low, "less", T::MIN, &T::DTYPE)? {
            return Err(out_of_bounds::<T>("low"));
        }
        let above = if self.closed { "greater" } else { "greater_equal" };
        // Only a closed range reaches `high`.
        let too_high = if self.closed { "greater_equal" } else { "greater" };
        if outside(&high, too_high, T::MAX + 1, &T::UP)? {
            return Err(out_of_bounds::<T>("high"));
        }
        if any(above, &low, &high)? {
            return Err(self.empty_range(any_true(&low)?));
        }
        let low = cast(&low, &DType::I64, Casting::Unsafe)?;
        let high = cast(&high, &DType::I64, Casting::Unsafe)?;
        // SAFETY: elements of aligned arrays of `int64`.
        self.fill(stream, &low, &high, !self.closed, |at, open| unsafe {
            T::wrap(at.cast::<i64>().read().limit(open) as i128)
        })
    }

    /// Arrays of limits for the largest types. What cannot be cast goes through integers of any
    /// size.
    fn broadcast_64<T: Integer, S: Stream>(
        &self,
        stream: &S,
        low: NdArray,
        high: NdArray,
    ) -> Result<Drawn> {
        let mut open = !self.closed;
        let safe = |given: &dyn Argument, array: &NdArray| {
            huge(given).is_none() && can_cast_dtypes(array.dtype(), &T::DTYPE, Casting::Safe)
        };
        let low = if safe(self.low, &low) {
            cast(&low, &T::DTYPE, Casting::Safe)?
        } else {
            convert_all::<T>(self.low, &low, |value| match value < T::MIN || value > T::MAX {
                true => Err(out_of_bounds::<T>("low")),
                false => Ok(value),
            })?
        };
        let high = if safe(self.high, &high) {
            cast(&high, &T::DTYPE, Casting::Safe)?
        } else {
            let made = convert_all::<T>(self.high, &high, |value| {
                let value = value.saturating_sub(open.into());
                if value > T::MAX {
                    return Err(out_of_bounds::<T>("high"));
                }
                if value < T::MIN {
                    return Err(self.empty_range(any_true(&low)?));
                }
                Ok(value)
            })?;
            open = false;
            made
        };
        if any(if open { "greater_equal" } else { "greater" }, &low, &high)? {
            return Err(self.empty_range(any_true(&low)?));
        }
        // SAFETY: elements of aligned arrays of `T`.
        self.fill(stream, &low, &high, open, |at, open| unsafe {
            at.cast::<T>().read().limit(open)
        })
    }

    /// One integer for each pair of limits. `limit` reads an element, or the number before it.
    fn fill<T: Integer, S: Stream>(
        &self,
        stream: &S,
        low: &NdArray,
        high: &NdArray,
        open: bool,
        limit: impl Fn(*mut u8, bool) -> T,
    ) -> Result<Drawn> {
        let shape = match self.size {
            Some(size) => size.dims()?,
            None => broadcast(&[low.shape(), high.shape()])?,
        };
        let target = Target::<T>::zeros(&shape)?;
        // Unlike other methods this one does not mind if there are more limits than results.
        let shape = broadcast(&[low.shape(), high.shape(), &shape])?;
        let mut walk = Walk::new(&shape, [low, high]);
        // SAFETY: a new array.
        let out = unsafe { target.slice() };
        stream.draw(|bits| {
            let mut buffer = BoundedBuffer::new();
            for value in out {
                let Some([low, high]) = walk.next() else { break };
                let (low, high) = (limit(low, false), limit(high, open));
                *value = dist::bounded(bits, &mut buffer, low, high, self.masked);
            }
        })?;
        Ok(target.into_drawn())
    }
}

fn out_of_bounds<T: Integer>(what: &str) -> Error {
    err!(Value, "{what} is out of bounds for {}", T::NAME)
}

/// The value of an integer that fits neither `int64` nor `uint64`.
fn huge(given: &dyn Argument) -> Option<i128> {
    given.integer().filter(|&value| i64::try_from(value).is_err() && u64::try_from(value).is_err())
}

/// The array of an argument. An integer that is too large for one becomes the smallest or largest
/// `int64`: that is out of bounds for all smaller types, too, and [`huge`] finds it for the others.
fn limits(given: &dyn Argument) -> Result<NdArray> {
    match huge(given) {
        Some(value) => Ok(NdArray::from_elem(if value < 0 { i64::MIN } else { i64::MAX })),
        None => given.as_array(),
    }
}

/// `int(x)` for an argument whose array, made by [`limits`], has no dimensions. Numbers too large for
/// the result become the largest, which is out of bounds for every type.
fn whole(given: &dyn Argument, array: &NdArray) -> Result<i128> {
    if let Some(value) = given.integer() {
        return Ok(value);
    }
    if array.dtype().num().is_float() {
        let array = cast(array, &DType::F64, Casting::Unsafe)?;
        return truncate(elements::<f64>(&array).next().unwrap_or_default());
    }
    Ok(given.whole_numbers(array)?.first().copied().unwrap_or_default())
}

/// `int(value)`
pub fn truncate(value: f64) -> Result<i128> {
    if value.is_nan() {
        bail!(Value, "cannot convert float NaN to integer");
    }
    if value.is_infinite() {
        bail!(Overflow, "cannot convert float infinity to integer");
    }
    Ok(value as i128)
}

/// An array of `T` with `convert(int(x))` for each `x`.
///
/// The results are written one after the other to an array in the order in which the given one is
/// stored, although they are read in C order. NumPy mixes up the limits for arrays in Fortran order
/// that way, and existing programs get their numbers from that.
fn convert_all<T: Integer>(
    given: &dyn Argument,
    array: &NdArray,
    convert: impl Fn(i128) -> Result<i128>,
) -> Result<NdArray> {
    if let Some(value) = given.integer() {
        return Ok(NdArray::from_elem(T::wrap(convert(value)?)));
    }
    let opts = LikeOpts { order: Order::K, dtype: Some(T::DTYPE), ..Default::default() };
    let made = empty_like_with(array, &opts)?;
    let num = array.dtype().num();
    let mut places = {
        let to = made.data_ptr().cast::<T>();
        (0..made.size()).map(move |i| to.wrapping_add(i))
    };
    let mut add = |value: i128| -> Result<()> {
        let value = T::wrap(convert(value)?);
        if let Some(place) = places.next() {
            // SAFETY: the new array has as many elements, without gaps.
            unsafe { place.write(value) };
        }
        Ok(())
    };
    if num.is_float() {
        for value in elements::<f64>(&cast(array, &DType::F64, Casting::Unsafe)?) {
            add(truncate(value)?)?;
        }
    } else if num.is_signed() {
        for value in elements::<i64>(&cast(array, &DType::I64, Casting::Unsafe)?) {
            add(value.into())?;
        }
    } else if num.is_unsigned() || num.is_bool() {
        for value in elements::<u64>(&cast(array, &DType::U64, Casting::Unsafe)?) {
            add(value.into())?;
        }
    } else {
        given.whole_numbers(array)?.into_iter().try_for_each(add)?;
    }
    Ok(made)
}
