//! What all distributions have in common: how many numbers they make, from which parameters, and
//! in which order. This is `_common.pyx`.

use super::kernel::constraints::Constraint;
use crate::args::options::{options, unexpected};
use crate::args::{GivenDType, Integer, IntoShape, ListItem, Number, Operand};
use crate::math::f16;
use crate::{Array, ArrayLike, ArrayView, ArrayViewMut, DType, Element, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::dims::{Dims, shape_string};
use rustynumpy_core::select::check_safe_cast;

/// The last argument of a distribution: how many numbers to draw.
///
/// `()` is for a single one, and the result is a Rust number then. Everything that is a shape makes
/// an [`Array`] out of it.
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::default_rng(1)?;
/// let x: f64 = rng.normal(0.0, 1.0, ())?;
/// let y: np::Array = rng.normal(0.0, 1.0, (2, 3))?;
/// assert_eq!(y.shape(), [2, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a size",
    label = "expected `()` for one number, or a shape: an integer, or a tuple or list of integers"
)]
pub trait Size {
    /// `T` for `()`, and an [`Array`] for a shape.
    type Drawn<T: Outcome>: Outcome;

    #[doc(hidden)]
    fn into_size(self) -> Option<Dims>;
}

/// The [`Size`], or the options [`Draw`], for functions that have more of them, like
/// [`random`](super::Generator::random).
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be used as a size",
    label = "expected `()` for one number, a shape, or `np::random::Draw::new()` with options"
)]
pub trait IntoDraw {
    /// `T` for `()`, and an [`Array`] for everything else.
    type Drawn<T: Outcome>: Outcome;

    #[doc(hidden)]
    fn into_draw(self) -> Draw;
}

/// A parameter of a distribution: a number, or a list or array of numbers.
///
/// If one of the parameters is an array, the result is an [`Array`], too. They are broadcast, and
/// each of their elements is used for one number.
///
/// ```
/// # use rustynumpy as np;
/// let mut rng = np::random::default_rng(1)?;
/// let x: f64 = rng.normal(5.0, 1.0, ())?;
/// let y: np::Array = rng.normal([5.0, 50.0, 500.0], 1.0, ())?;
/// assert_eq!(y.shape(), [3]);
/// assert_eq!(rng.normal([5.0, 50.0, 500.0], 1.0, (100, 3))?.shape(), [100, 3]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` cannot be a parameter of a distribution",
    label = "neither a number, nor an array or list of numbers",
    note = "a `Result` needs a `?`"
)]
pub trait Parameter: ArrayLike {
    /// `T` if this is a number, and an [`Array`] if it is an array.
    type Drawn<T: Outcome>: Outcome;
}

/// The number types that can be a [`Parameter`]: all but complex ones.
///
/// This trait cannot be implemented by other crates.
pub trait Real: ArrayLike {}

/// What a distribution can return: a number, or an [`Array`].
///
/// This trait cannot be implemented by other crates.
pub trait Outcome {
    #[doc(hidden)]
    fn of(values: Values) -> Self;
}

/// What a distribution returns: a number of the type `T`, if the size `S` is `()` and the parameters
/// `A`, `B` and `C` are numbers, or else an [`Array`].
pub type Drawn<T, S, A = f64, B = f64, C = f64> = <A as Parameter>::Drawn<
    <B as Parameter>::Drawn<<C as Parameter>::Drawn<<S as IntoDraw>::Drawn<T>>>,
>;

#[doc(hidden)]
#[derive(Debug)]
pub enum Values {
    Float(f64),
    Int(i64),
    Raw(u64),
    Array(Array),
}

/// `method=` of [`standard_exponential`](super::Generator::standard_exponential).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum ExponentialMethod {
    /// `"zig"`: the Ziggurat method, which is faster.
    #[default]
    Zig,
    /// `"inv"`: the inverse of the distribution function, which needs exactly one number of the
    /// bit generator for each result.
    Inv,
}

options! {
    /// Options of [`random`](super::Generator::random),
    /// [`standard_normal`](super::Generator::standard_normal),
    /// [`standard_exponential`](super::Generator::standard_exponential),
    /// [`standard_gamma`](super::Generator::standard_gamma),
    /// [`integers`](super::Generator::integers) and
    /// [`randint`](super::RandomState::randint). They can take the place of the size, and the result
    /// is always an [`Array`] then.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::random::Draw;
    /// let mut rng = np::random::default_rng(1)?;
    /// let weights = rng.standard_normal(Draw::new().size((4, 5)).dtype(np::float32))?;
    /// assert_eq!((weights.shape(), weights.dtype()), (&[4, 5][..], np::float32));
    /// let pixels = rng.integers(0..256, Draw::new().size((8, 8)).dtype(np::uint8))?;
    /// assert_eq!(pixels.dtype(), np::uint8);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// A function that does not have one of the options fails if it is given.
    Draw {
        /// `size=`: the shape of the result. Without it, there is a single number, or as many as
        /// the parameters have elements.
        size: some_shape;
        /// `dtype=`: `np::float32` instead of `np::float64`, or for `integers` any integer type.
        dtype: dtype;
        /// `endpoint=`, for `integers`: whether the upper bound is one of the possible numbers.
        /// This is for bounds that are arrays; for numbers there is `1..=6`.
        endpoint: some(bool);
        /// `method=`, for `standard_exponential`.
        method: some(ExponentialMethod);
    }
}

impl Draw {
    /// Refuses the options that a function does not have, with the text of Python's error.
    pub(super) fn only(&self, function: &str, accepted: &[&str]) -> engine::Result<()> {
        let given = [
            ("endpoint", self.endpoint.is_some()),
            ("method", self.method.is_some()),
        ];
        for (name, is_given) in given {
            if is_given && !accepted.contains(&name) {
                return Err(unexpected(function, name));
            }
        }
        Ok(())
    }
}

impl Size for () {
    type Drawn<T: Outcome> = T;

    fn into_size(self) -> Option<Dims> {
        None
    }
}

macro_rules! sizes {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> Size for $t {
            type Drawn<T: Outcome> = Array;

            fn into_size(self) -> Option<Dims> {
                Some(self.into_shape().0)
            }
        }
    )*};
}

// One impl for all integers, and not one for each: the compiler has to know that `5` makes an
// array out of the result before it knows which type of integer this is.
sizes! {
    [I: Integer] I;
    [I: Integer] &[I];
    [I: Integer] Vec<I>;
    [I: Integer] &Vec<I>;
    [I: Integer, const N: usize] [I; N];
    [I: Integer, const N: usize] &[I; N];
    [A: Integer] (A,);
    [A: Integer, B: Integer] (A, B);
    [A: Integer, B: Integer, C: Integer] (A, B, C);
    [A: Integer, B: Integer, C: Integer, D: Integer] (A, B, C, D);
    [A: Integer, B: Integer, C: Integer, D: Integer, E: Integer] (A, B, C, D, E);
    [A: Integer, B: Integer, C: Integer, D: Integer, E: Integer, F: Integer] (A, B, C, D, E, F);
}

#[diagnostic::do_not_recommend]
impl<S: Size> IntoDraw for S {
    type Drawn<T: Outcome> = S::Drawn<T>;

    fn into_draw(self) -> Draw {
        Draw {
            size: self.into_size(),
            ..Draw::new()
        }
    }
}

impl IntoDraw for Draw {
    type Drawn<T: Outcome> = Array;

    fn into_draw(self) -> Draw {
        self
    }
}

#[diagnostic::do_not_recommend]
impl<R: Real> Parameter for R {
    type Drawn<T: Outcome> = T;
}

macro_rules! numbers {
    ($($(#[$cfg:meta])* $t:ty)*) => {$(
        $(#[$cfg])*
        impl Real for $t {}

        $(#[$cfg])*
        impl Parameter for &$t {
            type Drawn<T: Outcome> = T;
        }
    )*};
}

numbers! {
    i8 i16 i32 i64 isize u8 u16 u32 u64 usize f16 f32 f64
    #[cfg(feature = "half2")]
    half::f16
}

macro_rules! arrays {
    ($([$($generics:tt)*] $t:ty;)*) => {$(
        impl<$($generics)*> Parameter for $t {
            type Drawn<T: Outcome> = Array;
        }

        impl<$($generics)*> Parameter for &$t {
            type Drawn<T: Outcome> = Array;
        }
    )*};
}

arrays! {
    [] Array;
    [] ArrayView<'_>;
    [] ArrayViewMut<'_>;
    [I: ListItem] Vec<I>;
    [I: ListItem, const N: usize] [I; N];
}

impl<I: ListItem> Parameter for &[I] {
    type Drawn<T: Outcome> = Array;
}

impl Outcome for Array {
    fn of(values: Values) -> Array {
        match values {
            Values::Float(number) => Array::of_number(number),
            Values::Int(number) => Array::of_number(number),
            Values::Raw(number) => Array::of_number(number),
            Values::Array(array) => array,
        }
    }
}

/// The types of single results.
pub(super) trait Single: Element + Outcome + Default {
    fn into_values(self) -> Values;
}

macro_rules! outcomes {
    ($($t:ty: $variant:ident)*) => {$(
        impl Outcome for $t {
            #[inline]
            fn of(values: Values) -> $t {
                match values {
                    Values::$variant(number) => number,
                    _ => unreachable!("a size or a parameter makes an array out of the result"),
                }
            }
        }

        impl Single for $t {
            #[inline]
            fn into_values(self) -> Values {
                Values::$variant(self)
            }
        }
    )*};
}

outcomes!(f64: Float i64: Int u64: Raw);

/// The C types of parameters.
pub(super) trait ParameterType: Element + Default {
    /// A number without an array, or `None` if it has another type.
    fn of_number(number: Number) -> engine::Result<Option<Self>>;

    /// The elements of a list. Python converts each of them on its own.
    fn of_list(list: ArrayView<'_>) -> engine::Result<ArrayView<'_>>;

    fn as_f64(self) -> f64;
}

impl ParameterType for f64 {
    #[inline]
    fn of_number(number: Number) -> engine::Result<Option<f64>> {
        Ok(match number {
            Number::Int(number) => Some(number as f64),
            Number::Float(number) => Some(number),
            Number::Complex(_) => None,
        })
    }

    fn of_list(list: ArrayView<'_>) -> engine::Result<ArrayView<'_>> {
        converted::<f64>(list)
    }

    #[inline]
    fn as_f64(self) -> f64 {
        self
    }
}

/// Floats are truncated, unless they are in an array.
impl ParameterType for i64 {
    #[inline]
    fn of_number(number: Number) -> engine::Result<Option<i64>> {
        match number {
            Number::Int(number) => to_i64(number).map(Some),
            Number::Float(number) => to_i64(truncated(number)?).map(Some),
            Number::Complex(_) => Ok(None),
        }
    }

    fn of_list(list: ArrayView<'_>) -> engine::Result<ArrayView<'_>> {
        let numbers = whole_numbers(&list)?.into_iter().map(to_i64);
        let numbers = Array::of_vec(numbers.collect::<engine::Result<_>>()?);
        numbers.reshaped(&list.raw().shape)
    }

    #[inline]
    fn as_f64(self) -> f64 {
        self as f64
    }
}

fn to_i64(number: i128) -> engine::Result<i64> {
    number
        .try_into()
        .map_err(|_| engine::Error::overflow("Python int too large to convert to C long"))
}

/// `int(x)`
fn truncated(x: f64) -> engine::Result<i128> {
    if x.is_nan() {
        return Err(engine::Error::value("cannot convert float NaN to integer"));
    }
    if x.is_infinite() {
        return Err(engine::Error::overflow(
            "cannot convert float infinity to integer",
        ));
    }
    Ok(x as i128)
}

/// `int(x)` of each element.
pub(super) fn whole_numbers(array: &ArrayView<'_>) -> engine::Result<Vec<i128>> {
    match array.dtype().kind() {
        Kind::Bool | Kind::SignedInteger => {
            let numbers = array.cast_to(DType::of::<i64>().engine())?;
            Ok(numbers
                .to_vec::<i64>()?
                .into_iter()
                .map(i128::from)
                .collect())
        }
        Kind::UnsignedInteger => {
            let numbers = array.cast_to(DType::of::<u64>().engine())?;
            Ok(numbers
                .to_vec::<u64>()?
                .into_iter()
                .map(i128::from)
                .collect())
        }
        Kind::Float => {
            let numbers = array.cast_to(DType::of::<f64>().engine())?;
            numbers
                .to_vec::<f64>()?
                .into_iter()
                .map(truncated)
                .collect()
        }
        _ => Err(engine::Error::type_(format!(
            "expected integers, not elements of the type {}",
            array.dtype()
        ))),
    }
}

/// The values of a parameter.
#[derive(Clone, Debug)]
pub(super) enum Param<'a, T> {
    One(T),
    /// An array of this dtype.
    Each(ArrayView<'a>),
}

impl<'a, T: ParameterType> Param<'a, T> {
    #[inline]
    pub fn new(parameter: Operand<'a>) -> engine::Result<Param<'a, T>> {
        if let Operand::Number(number) = parameter
            && let Some(number) = T::of_number(number)?
        {
            return Ok(Param::One(number));
        }
        let array = match parameter {
            Operand::View(list) => T::of_list(list)?,
            array => converted::<T>(array.into_view())?,
        };
        Ok(match array.ndim() {
            0 => {
                let element = array.typed_view::<T>()?.iter().next().copied();
                Param::One(element.expect("an array without dimensions has one element"))
            }
            _ => Param::Each(array),
        })
    }

    pub fn into_array(self) -> ArrayView<'a> {
        match self {
            Param::One(number) => Array::of_number(number).into(),
            Param::Each(array) => array,
        }
    }

    /// `check_array_constraint`
    pub fn check_all(&self, name: &str, constraint: Constraint) -> engine::Result<()> {
        if constraint == Constraint::None {
            return Ok(());
        }
        match self {
            Param::One(number) => constraint.check_all(name, [number.as_f64()])?,
            Param::Each(array) => {
                let values = array.typed_view::<T>()?;
                constraint.check_all(name, values.iter().map(|number| number.as_f64()))?;
            }
        }
        Ok(())
    }
}

/// `np.PyArray_FROM_OTF(array, dtype, np.NPY_ARRAY_ALIGNED)`
pub(super) fn converted<T: Element>(array: ArrayView<'_>) -> engine::Result<ArrayView<'_>> {
    let dtype = DType::of::<T>();
    check_safe_cast(array.raw(), dtype.engine())?;
    if array.typed_view::<T>().is_ok() {
        return Ok(array);
    }
    Ok(array.cast_to(dtype.engine())?.into())
}

/// The numbers, if none of the parameters is an array.
#[inline]
pub(super) fn all_single<T: ParameterType, const N: usize>(
    params: &[Param<'_, T>; N],
) -> Option<[T; N]> {
    let mut numbers = [T::default(); N];
    for (number, param) in numbers.iter_mut().zip(params) {
        match param {
            Param::One(value) => *number = *value,
            Param::Each(_) => return None,
        }
    }
    Some(numbers)
}

/// Checks the parameters and draws from a distribution, given as a function that makes one
/// number (`cont` and `disc`).
#[inline]
pub(super) fn draw<P: ParameterType, T: Single, const N: usize>(
    params: [Param<'_, P>; N],
    constraints: [(&str, Constraint); N],
    size: Option<Dims>,
    mut f: impl FnMut([P; N]) -> T,
) -> engine::Result<Values> {
    if let Some(numbers) = all_single(&params) {
        for (number, (name, constraint)) in numbers.iter().zip(constraints) {
            constraint.check(name, number.as_f64())?;
        }
        return match size {
            None => Ok(f(numbers).into_values()),
            Some(size) => filled(&size, |out: &mut [T]| out.fill_with(|| f(numbers))),
        };
    }
    for (param, (name, constraint)) in params.iter().zip(constraints) {
        param.check_all(name, constraint)?;
    }
    draw_each(params, size, f).map(Values::Array)
}

/// Draws a number for each element of the broadcast parameters.
pub(super) fn draw_each<P: ParameterType, T: Element, const N: usize>(
    params: [Param<'_, P>; N],
    size: Option<Dims>,
    mut f: impl FnMut([P; N]) -> T,
) -> engine::Result<Array> {
    let params = params.map(Param::into_array);
    let (mut result, params) = broadcast::<T, N>(params.each_ref(), size)?;
    let mut iters = Vec::with_capacity(N);
    for param in &params {
        iters.push(param.typed_view::<P>()?.iter());
    }
    let mut next = |i: usize| *iters[i].next().expect("as many as there are results");
    for value in &mut result.elements_mut()?.typed_mut::<T>()? {
        *value = f(std::array::from_fn(&mut next));
    }
    Ok(result)
}

/// Makes the array for the results, and broadcasts the parameters to its shape.
pub(super) fn broadcast<'a, T: Element, const N: usize>(
    params: [&ArrayView<'a>; N],
    size: Option<Dims>,
) -> engine::Result<(Array, [ArrayView<'a>; N])> {
    let dtype = DType::of::<T>();
    let result = match size {
        None => Array::zeroed(&calls::broadcast_shape(&params)?, &dtype)?,
        Some(size) => {
            let result = Array::zeroed(&size, &dtype)?;
            let mut all = vec![&*result];
            all.extend(params);
            let shape = calls::broadcast_shape(&all)?;
            if shape != size {
                return Err(incompatible_size(&size, &shape));
            }
            result
        }
    };
    let mut arrays = std::array::from_fn(|_| ArrayView::default());
    for (array, param) in arrays.iter_mut().zip(params) {
        *array = calls::broadcast_to(param, &result.raw().shape)?;
    }
    Ok((result, arrays))
}

/// `validate_output_shape`
pub(super) fn incompatible_size(size: &[isize], shape: &[isize]) -> engine::Error {
    let tuple = |shape| shape_string(shape).replace(',', ", ").replace(", )", ",)");
    engine::Error::value(format!(
        "Output size {} is not compatible with broadcast dimensions of inputs {}.",
        tuple(size),
        tuple(shape)
    ))
}

/// A new array whose elements `f` writes.
pub(super) fn written<T: Element>(
    shape: &[isize],
    f: impl FnOnce(&mut [T]) -> engine::Result<()>,
) -> engine::Result<Array> {
    let mut array = Array::zeroed(shape, &DType::of::<T>())?;
    let mut elements = array.elements_mut()?;
    let mut elements = elements.typed_mut::<T>()?;
    f(elements.as_slice_mut().expect("new arrays are contiguous"))?;
    Ok(array)
}

/// [`written`] by a function that cannot fail.
pub(super) fn filled<T: Element>(
    size: &[isize],
    f: impl FnOnce(&mut [T]),
) -> engine::Result<Values> {
    let array = written(size, |out| {
        f(out);
        Ok(())
    })?;
    Ok(Values::Array(array))
}

/// A number, or an array of them, from a function that writes to a slice (`double_fill`).
pub(super) fn fill<T: Single>(
    size: Option<Dims>,
    f: impl FnOnce(&mut [T]),
) -> engine::Result<Values> {
    match size {
        Some(size) => filled(&size, f),
        None => {
            let mut number = [T::default()];
            f(&mut number);
            let [number] = number;
            Ok(number.into_values())
        }
    }
}

/// Whether to make `f32` instead of `f64`.
pub(super) fn is_single_precision(dtype: &GivenDType, function: &str) -> engine::Result<bool> {
    match dtype.get()? {
        None => Ok(false),
        Some(dtype) if *dtype == crate::float64 => Ok(false),
        Some(dtype) if *dtype == crate::float32 => Ok(true),
        Some(dtype) => Err(unsupported_dtype(dtype, function)),
    }
}

pub(super) fn unsupported_dtype(dtype: &DType, function: &str) -> engine::Error {
    engine::Error::type_(format!("Unsupported dtype {dtype:?} for {function}"))
}
