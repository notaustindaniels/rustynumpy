//! One variate, or one for each element of the parameters or of the output (`cont`, `cont_f`,
//! `disc`, `double_fill` and `float_fill` in `random/_common.pyx`).

use std::marker::PhantomData;
use std::ptr;

use rustynumpy_core::args::{Casting, Dims, fmt_tuple};
use rustynumpy_core::array::{NdArray, broadcast};
use rustynumpy_core::dtype::DType;
use rustynumpy_core::element::Element;
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::{bail, err};

use super::argument::{Argument, SizeArg};
use super::constraint::Constraint;
use super::walk::{Walk, elements};
use crate::BitSource;

/// A bit generator behind a lock.
pub trait Stream {
    /// What draws get their bits from.
    type Bits: BitSource + ?Sized;

    /// Run `body` with the lock held.
    fn locked<R>(&self, body: impl FnOnce(&mut Self::Bits) -> Result<R>) -> Result<R>;

    /// The same for code that cannot fail.
    #[inline]
    fn draw<R>(&self, body: impl FnOnce(&mut Self::Bits) -> R) -> Result<R> {
        self.locked(|bits| Ok(body(bits)))
    }

    /// Fill a slice with the lock held. An implementation that knows the type of the bit generator
    /// can compile the loop for it.
    #[inline]
    fn fill<T, K: FillKernel<T>>(&self, kernel: K, out: &mut [T]) -> Result<()> {
        self.draw(|bits| kernel.run(bits, out))
    }
}

/// A loop that fills a slice with variates.
pub trait FillKernel<T> {
    /// Fill the slice.
    fn run<B: BitSource + ?Sized>(self, bits: &mut B, out: &mut [T]);
}

/// The loops for distributions without parameters.
pub mod fills {
    use super::FillKernel;
    use crate::{BitSource, dist};

    macro_rules! fills {
        ($($(#[$doc:meta])* $name:ident($t:ty) = $function:ident;)*) => {$(
            $(#[$doc])*
            #[derive(Clone, Copy, Debug)]
            pub struct $name;
            impl FillKernel<$t> for $name {
                fn run<B: BitSource + ?Sized>(self, bits: &mut B, out: &mut [$t]) {
                    dist::$function(bits, out);
                }
            }
        )*};
    }
    fills! {
        /// Uniform numbers.
        Uniform(f64) = standard_uniform_fill;
        /// Uniform numbers of single precision.
        UniformF32(f32) = standard_uniform_fill_f32;
        /// The standard normal distribution.
        Normal(f64) = standard_normal_fill;
        /// The standard normal distribution in single precision.
        NormalF32(f32) = standard_normal_fill_f32;
        /// The standard exponential distribution, by the ziggurat method.
        Exponential(f64) = standard_exponential_fill;
        /// The same in single precision.
        ExponentialF32(f32) = standard_exponential_fill_f32;
        /// The standard exponential distribution, by inversion.
        ExponentialInv(f64) = standard_exponential_inv_fill;
        /// The same in single precision.
        ExponentialInvF32(f32) = standard_exponential_inv_fill_f32;
    }
}

/// What a method has drawn.
#[derive(Clone, Debug)]
pub enum Drawn {
    /// A single `float64`, which is a Python `float`.
    Float(f64),
    /// A single `float32`, which is a Python `float`, too.
    Single(f32),
    /// A single integer, which is a Python `int`.
    Int(i64),
    /// A single number that is a NumPy scalar, as an array without dimensions.
    Scalar(NdArray),
    /// An array, the one given as `out` if there is one.
    Array(NdArray),
}

impl Drawn {
    /// The result as an array, without dimensions for a single number.
    pub fn into_array(self) -> NdArray {
        match self {
            Drawn::Float(value) => NdArray::from_elem(value),
            Drawn::Single(value) => NdArray::from_elem(value),
            Drawn::Int(value) => NdArray::from_elem(value),
            Drawn::Scalar(array) | Drawn::Array(array) => array,
        }
    }
}

/// A type of variates.
pub trait Variate: Element + Default {
    /// A single variate as a result.
    fn drawn(self) -> Drawn;
}
impl Variate for f64 {
    #[inline]
    fn drawn(self) -> Drawn {
        Drawn::Float(self)
    }
}
impl Variate for f32 {
    #[inline]
    fn drawn(self) -> Drawn {
        Drawn::Single(self)
    }
}
impl Variate for i64 {
    #[inline]
    fn drawn(self) -> Drawn {
        Drawn::Int(self)
    }
}

/// The value of a parameter: a double or an `int64_t`.
#[derive(Clone, Copy, Default)]
pub struct Number(u64);

impl Number {
    /// An integer.
    pub fn from_i64(value: i64) -> Number {
        Number(value as u64)
    }
    /// A double.
    pub fn from_f64(value: f64) -> Number {
        Number(value.to_bits())
    }
    /// The first element of an array of `int64` or `float64`.
    pub(super) fn from_array(array: &NdArray) -> Number {
        Number(elements::<u64>(array).next().unwrap_or_default())
    }
    /// The value of a double.
    #[inline(always)]
    pub fn f(self) -> f64 {
        f64::from_bits(self.0)
    }
    /// The value of an integer.
    #[inline(always)]
    pub fn i(self) -> i64 {
        self.0 as i64
    }
}

/// A parameter of a distribution, with its limits and its name in errors.
#[derive(Clone, Copy)]
pub struct Param<'a> {
    value: Value<'a>,
    integer: bool,
    name: &'static str,
    constraint: Constraint,
}

#[derive(Clone, Copy)]
enum Value<'a> {
    Given(&'a dyn Argument),
    Number(Number),
    Array(&'a NdArray),
}

impl<'a> Param<'a> {
    /// An argument of a method.
    pub fn new(value: &'a dyn Argument, name: &'static str, constraint: Constraint) -> Self {
        Param { value: Value::Given(value), integer: false, name, constraint }
    }
    /// An argument that need not be given.
    pub fn or(
        value: Option<&'a dyn Argument>,
        default: f64,
        name: &'static str,
        constraint: Constraint,
    ) -> Self {
        match value {
            Some(value) => Param::new(value, name, constraint),
            None => Param::number(default, name, constraint),
        }
    }
    /// A number that is known already.
    pub fn number(value: f64, name: &'static str, constraint: Constraint) -> Self {
        let value = Value::Number(Number::from_f64(value));
        Param { value, integer: false, name, constraint }
    }
    /// The same for `int64_t`.
    pub fn int(value: i64, name: &'static str, constraint: Constraint) -> Self {
        let value = Value::Number(Number::from_i64(value));
        Param { value, integer: true, name, constraint }
    }
    /// An array of `float64`, unless [`integer`](Param::integer) says otherwise.
    ///
    /// Panics if the elements do not have eight bytes, the machine's byte order and alignment.
    pub fn array(value: &'a NdArray, name: &'static str, constraint: Constraint) -> Self {
        assert!(value.itemsize() == 8 && value.is_behaved());
        Param { value: Value::Array(value), integer: false, name, constraint }
    }
    /// A parameter of type `int64_t`. Arrays must have this type already.
    pub fn integer(mut self) -> Self {
        self.integer = true;
        self
    }

    #[inline]
    fn is_number(&self) -> bool {
        match self.value {
            Value::Number(_) => true,
            Value::Array(_) => false,
            Value::Given(value) => value.is_number(),
        }
    }

    /// The parameter as an array, unless it is clearly a single number: then this one becomes the
    /// value.
    fn convert(&mut self) -> Result<Option<NdArray>> {
        match self.value {
            Value::Number(_) => Ok(None),
            Value::Array(array) => Ok(Some(array.clone())),
            Value::Given(value) if value.is_number() => {
                self.value = Value::Number(self.to_number()?);
                Ok(None)
            }
            Value::Given(value) => {
                let dtype = if self.integer { DType::I64 } else { DType::F64 };
                value.to_array(&dtype, Casting::Safe).map(Some)
            }
        }
    }

    /// The single number, before it is checked. An array has no dimensions.
    #[inline]
    fn to_number(self) -> Result<Number> {
        Ok(match self.value {
            Value::Number(value) => value,
            Value::Array(array) => Number::from_array(array),
            Value::Given(value) if self.integer => Number::from_i64(value.to_i64()?),
            Value::Given(value) => Number::from_f64(value.to_f64()?),
        })
    }

    #[inline]
    fn check(&self, value: Number) -> Result<()> {
        let value = if self.integer { value.i() as f64 } else { value.f() };
        self.constraint.check(value, self.name)
    }
}

/// `cont` and `disc`: one draw for each element of the parameters, or for each of an array with the
/// dimensions `size` or of the array `out`. A single one is no array.
#[inline]
pub fn draws<S: Stream, T: Variate, const N: usize>(
    stream: &S,
    mut params: [Param<'_>; N],
    size: Option<&dyn SizeArg>,
    out: Option<&NdArray>,
    mut draw: impl FnMut(&mut S::Bits, [Number; N]) -> T,
) -> Result<Drawn> {
    if let Some(out) = out {
        check_output(Some(out), &T::DTYPE, size, N > 0)?;
    }
    if size.is_none() && out.is_none() && params.iter().all(Param::is_number) {
        // The way that is taken most often needs no arrays. All numbers are converted before the
        // first one is checked.
        let mut numbers = [Number::default(); N];
        for (number, param) in numbers.iter_mut().zip(&params) {
            *number = param.to_number()?;
        }
        params.iter().zip(numbers).try_for_each(|(param, number)| param.check(number))?;
        return Ok(stream.draw(|bits| draw(bits, numbers))?.drawn());
    }
    let mut arrays: [Option<NdArray>; N] = [const { None }; N];
    for (array, param) in arrays.iter_mut().zip(&mut params) {
        *array = param.convert()?;
    }
    if arrays.iter().flatten().any(|array| array.ndim() != 0) {
        return broadcast_draws(stream, params, arrays, size, out, draw);
    }
    let mut numbers = [Number::default(); N];
    // `binomial` converts both parameters before it checks the first one.
    let check_last = params.iter().any(|param| param.integer);
    for (number, param) in numbers.iter_mut().zip(&params) {
        *number = param.to_number()?;
        if !check_last {
            param.check(*number)?;
        }
    }
    if check_last {
        params.iter().zip(numbers).try_for_each(|(param, number)| param.check(number))?;
    }
    if size.is_none() && out.is_none() {
        return Ok(stream.draw(|bits| draw(bits, numbers))?.drawn());
    }
    let target = Target::<T>::of(size, out)?;
    // SAFETY: a contiguous array of `T` whose memory nobody else looks at while the draws run.
    stream.draw(|bits| unsafe { target.fill(|| draw(bits, numbers)) })?;
    Ok(target.into_drawn())
}

/// A contiguous array of `T` for results.
pub struct Target<T> {
    handle: NdArray,
    element: PhantomData<T>,
}

impl<T: Element> Target<T> {
    fn new(handle: NdArray) -> Target<T> {
        assert!(
            handle.dtype().is_equivalent(&T::DTYPE)
                && handle.is_aligned()
                && handle.is_writeable()
                && (handle.is_c_contiguous() || handle.is_f_contiguous())
        );
        Target { handle, element: PhantomData }
    }

    /// `np.zeros(shape, T)`
    pub fn zeros(shape: &[usize]) -> Result<Target<T>> {
        NdArray::zeros(shape, T::DTYPE).map(Target::new)
    }

    /// The array `out`, which has been checked, or a new one with the dimensions `size`.
    fn of(size: Option<&dyn SizeArg>, out: Option<&NdArray>) -> Result<Target<T>> {
        match (out, size) {
            (Some(out), _) => Ok(Target::new(out.clone())),
            (None, Some(size)) => Target::zeros(&size.dims()?),
            (None, None) => Target::zeros(&[]),
        }
    }

    /// The array.
    pub fn into_drawn(self) -> Drawn {
        Drawn::Array(self.handle)
    }

    /// Write every element.
    ///
    /// # Safety
    /// Nothing else may use the memory in the meantime, except for `next` itself.
    #[inline]
    pub unsafe fn fill(&self, mut next: impl FnMut() -> T) {
        let at = self.handle.data_ptr().cast::<T>();
        for i in 0..self.handle.size() {
            // SAFETY: an element of the contiguous, writeable array.
            unsafe { at.add(i).write(next()) };
        }
    }

    /// The elements.
    ///
    /// # Safety
    /// Nothing else may use the memory as long as the slice exists. If `T` is `bool`, the array
    /// must be new.
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self) -> &mut [T] {
        let n = self.handle.size();
        if n == 0 {
            return &mut [];
        }
        // SAFETY: the elements are contiguous, aligned and initialised.
        unsafe { std::slice::from_raw_parts_mut(self.handle.data_ptr().cast::<T>(), n) }
    }
}

fn broadcast_draws<S: Stream, T: Variate, const N: usize>(
    stream: &S,
    params: [Param<'_>; N],
    arrays: [Option<NdArray>; N],
    size: Option<&dyn SizeArg>,
    out: Option<&NdArray>,
    mut draw: impl FnMut(&mut S::Bits, [Number; N]) -> T,
) -> Result<Drawn> {
    let mut made = Vec::with_capacity(N);
    for (array, param) in arrays.into_iter().zip(&params) {
        // Single numbers take part as arrays without dimensions.
        let array = match array {
            Some(array) => array,
            None if param.integer => NdArray::from_elem(param.to_number()?.i()),
            None => NdArray::from_elem(param.to_number()?.f()),
        };
        made.push(array);
    }
    for (array, param) in made.iter().zip(&params) {
        param.constraint.check_array(array, param.name, param.integer)?;
    }
    let shapes: Vec<&[usize]> = made.iter().map(NdArray::shape).collect();
    let target = match (out, size) {
        (None, None) => Target::<T>::zeros(&broadcast(&shapes)?)?,
        _ => Target::of(size, out)?,
    };
    fits(target.handle.shape(), &shapes)?;
    let arrays: [&NdArray; N] = std::array::from_fn(|i| &made[i]);
    let mut walk = Walk::new(target.handle.shape(), arrays);
    let at = target.handle.data_ptr().cast::<T>();
    stream.draw(|bits| {
        let mut i = 0;
        while let Some(places) = walk.next() {
            // SAFETY: elements of the arrays, which have eight bytes and are aligned. The output is
            // contiguous and has as many elements as there are steps. It can be one of the arrays:
            // like NumPy this reads each element before it writes to it.
            unsafe {
                let numbers = places.map(|place| Number(place.cast::<u64>().read()));
                at.add(i).write(draw(bits, numbers));
            }
            i += 1;
        }
    })?;
    Ok(target.into_drawn())
}

/// Do arrays fit the shape of the output, which counts as the first one in errors
/// (`validate_output_shape`)?
fn fits(output: &[usize], shapes: &[&[usize]]) -> Result<()> {
    let all: Vec<&[usize]> = std::iter::once(output).chain(shapes.iter().copied()).collect();
    let inputs: Dims = broadcast(&all)?;
    if output == &inputs[..] {
        return Ok(());
    }
    Err(wrong_size(&fmt_tuple(output), &inputs))
}

/// The error for a size that is not the shape of the parameters.
pub(super) fn wrong_size(size: &str, inputs: &[usize]) -> Error {
    err!(
        Value,
        "Output size {size} is not compatible with broadcast dimensions of inputs {}.",
        fmt_tuple(inputs)
    )
}

/// Can results of the type `wanted` be written to the array `out`? `None` stands for something that
/// is no array at all (`check_output`).
pub fn check_output(
    out: Option<&NdArray>,
    wanted: &DType,
    size: Option<&dyn SizeArg>,
    c_order: bool,
) -> Result<()> {
    let Some(out) = out.filter(|out| {
        out.is_behaved()
            && out.is_writeable()
            && (out.is_c_contiguous() || (out.is_f_contiguous() && !c_order))
    }) else {
        bail!(
            Value,
            "Supplied output array must be {}contiguous, writable, aligned, and in machine \
             byte-order.",
            if c_order { "C-" } else { "" }
        );
    };
    if !out.dtype().is_equivalent(wanted) {
        bail!(
            Type,
            "Supplied output array has the wrong type. Expected {wanted}, got {}",
            out.dtype()
        );
    }
    if let Some(size) = size
        && !size.matches(out.shape())?
    {
        bail!(Value, "size must match out.shape when used together");
    }
    Ok(())
}

/// Fills an array to which there are other handles, by way of a buffer.
struct Buffered<'a, T, K> {
    kernel: K,
    target: &'a Target<T>,
}

impl<T: Element, K: FillKernel<T> + Copy> FillKernel<T> for Buffered<'_, T, K> {
    #[inline]
    fn run<B: BitSource + ?Sized>(self, bits: &mut B, buffer: &mut [T]) {
        let (n, to) = (self.target.handle.size(), self.target.handle.data_ptr().cast::<T>());
        for start in (0..n).step_by(buffer.len()) {
            let part = &mut buffer[..BUFFER.min(n - start)];
            self.kernel.run(bits, part);
            // SAFETY: elements of the contiguous, writeable array. The buffer is not part of it.
            unsafe { ptr::copy_nonoverlapping(part.as_ptr(), to.add(start), part.len()) };
        }
    }
}

/// The largest number of elements in the buffer of [`Buffered`].
const BUFFER: usize = 256;

/// `double_fill` and `float_fill`: variates without parameters.
#[inline]
pub fn fill<S: Stream, T: Variate, K: FillKernel<T> + Copy>(
    stream: &S,
    size: Option<&dyn SizeArg>,
    out: Option<&NdArray>,
    kernel: K,
) -> Result<Drawn> {
    if size.is_none() && out.is_none() {
        let mut value = [T::default()];
        stream.fill(kernel, &mut value)?;
        let [value] = value;
        return Ok(value.drawn());
    }
    if let Some(out) = out {
        check_output(Some(out), &T::DTYPE, size, false)?;
        // A bit generator from elsewhere could look at the array while it draws.
        let target = Target::new(out.clone());
        let mut buffer = [T::default(); BUFFER];
        let buffer = &mut buffer[..out.size().clamp(1, BUFFER)];
        stream.fill(Buffered { kernel, target: &target }, buffer)?;
        return Ok(target.into_drawn());
    }
    let target = Target::<T>::of(size, None)?;
    // SAFETY: a new array.
    stream.fill(kernel, unsafe { target.slice() })?;
    Ok(target.into_drawn())
}

/// `cont_f`: `float` draws with one parameter.
pub fn float_draws<S: Stream>(
    stream: &S,
    (value, name, constraint): (&dyn Argument, &'static str, Constraint),
    size: Option<&dyn SizeArg>,
    out: Option<&NdArray>,
    mut draw: impl FnMut(&mut S::Bits, f32) -> f32,
) -> Result<Drawn> {
    if let Some(out) = out {
        check_output(Some(out), &DType::F32, size, true)?;
    }
    let array = value.to_array(&DType::F32, Casting::Unsafe)?;
    if array.ndim() == 0 {
        let number = value.to_f64()? as f32;
        constraint.check(number as f64, name)?;
        if size.is_none() && out.is_none() {
            return Ok(stream.draw(|bits| draw(bits, number))?.drawn());
        }
        let target = Target::<f32>::of(size, out)?;
        // SAFETY: see `draws`.
        stream.draw(|bits| unsafe { target.fill(|| draw(bits, number)) })?;
        return Ok(target.into_drawn());
    }
    constraint.check_all(|| elements::<f32>(&array).map(f64::from), name)?;
    let target = match (out, size) {
        (None, None) => Target::<f32>::zeros(array.shape())?,
        _ => Target::of(size, out)?,
    };
    fits(target.handle.shape(), &[array.shape()])?;
    let mut walk = Walk::new(target.handle.shape(), [&array]);
    // SAFETY: as in `broadcast_draws`.
    stream.draw(|bits| unsafe {
        target.fill(|| match walk.next() {
            Some([at]) => draw(bits, at.cast::<f32>().read()),
            None => unreachable!("both have the same number of elements"),
        })
    })?;
    Ok(target.into_drawn())
}

/// The precision of methods that can draw `float32`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Float {
    /// `float32`
    Single,
    /// `float64`
    Double,
}

/// What the argument `dtype` of `method` asks for. A `TypeError` for anything but the two dtypes.
pub fn float_type(dtype: &DType, method: &str) -> Result<Float> {
    if dtype.is_equivalent(&DType::F64) {
        Ok(Float::Double)
    } else if dtype.is_equivalent(&DType::F32) {
        Ok(Float::Single)
    } else {
        Err(unsupported(dtype, method))
    }
}

/// The error for dtypes that `method` cannot draw.
pub fn unsupported(dtype: &DType, method: &str) -> Error {
    err!(Type, "Unsupported dtype {dtype:?} for {method}")
}
