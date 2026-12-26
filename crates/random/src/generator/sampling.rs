//! The methods of `Generator` that draw integers and elements of arrays, or put these in another
//! order.

use rustynumpy_core::args::{Axis, Casting, Order, normalize_axis_index};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::cast::cast_error;
use rustynumpy_core::create::arange;
use rustynumpy_core::dtype::{DType, can_cast_dtypes};
use rustynumpy_core::error::{Error, Result};
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::{bail, err};

use super::{ChoiceOpts, Generator, IntegersOpts, PermutedOpts};
use crate::common::{
    Argument, ChoiceMessages, Range, Size, Stream, cast, check_probabilities, different_indices,
    different_integers, elements, indices, permute_lines, shuffle_array, shuffle_with, unsupported,
};

const MESSAGES: ChoiceMessages = ChoiceMessages {
    dimensions: "p must be 1-dimensional",
    size: "a and p must have same size",
    nan: "Probabilities contain NaN",
    negative: "Probabilities are not non-negative",
    sum: "Probabilities do not sum to 1. See Notes section of docstring for more information.",
};

/// `operator.index(x)`, or `None` if `x` is no integer. An array counts as a scalar if it has no
/// dimensions.
pub(crate) fn index(x: &Operand) -> Result<Option<i128>> {
    Ok(match x {
        Operand::Weak(WeakScalar::Int(_)) => x.integer(),
        Operand::Array(array) if array.ndim() == 0 && array.dtype().num().is_integer() => {
            x.integer()
        }
        _ => None,
    })
}

impl Generator {
    /// Integers from `[low, high)`, of type `int64`.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let dice = default_rng(12345)?.integers(1, 7, 5)?;
    /// assert_eq!(dice.to_vec::<i64>()?, [5, 2, 5, 2, 2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn integers(
        &self,
        low: impl Into<Operand>,
        high: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let high = Some(high.into());
        self.integers_with(low, &IntegersOpts { high, size: size.into(), ..Default::default() })
    }

    /// `integers(low, high, size, dtype, endpoint)`: of any type of integers or `bool`, and with the
    /// upper limit. Without `high`, they are from `[0, low)`.
    ///
    /// ```
    /// use rustynumpy_core::DType;
    /// use rustynumpy_random::{default_rng, generator::IntegersOpts};
    /// let opts = IntegersOpts {
    ///     high: Some(255.into()),
    ///     size: 4.into(),
    ///     dtype: Some(DType::U8),
    ///     endpoint: true,
    ///     ..Default::default()
    /// };
    /// assert_eq!(default_rng(1)?.integers_with(0, &opts)?.dtype(), &DType::U8);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn integers_with(&self, low: impl Into<Operand>, opts: &IntegersOpts) -> Result<NdArray> {
        let (low, zero) = (low.into(), Operand::from(0));
        let (low, high) = match &opts.high {
            Some(high) => (&low, high),
            None => (&zero, &low),
        };
        let dtype = &opts.dtype.clone().unwrap_or(DType::I64);
        let range =
            Range { low, high, size: opts.size.arg(), masked: false, closed: opts.endpoint };
        match range.draw(&self.bits, dtype)? {
            Some(drawn) => Ok(drawn.into_array()),
            None if !dtype.is_native() => bail!(
                Value,
                "Providing a dtype with a non-native byteorder is not supported. If you require \
                 platform-independent byteorder, call byteswap when required."
            ),
            None => Err(unsupported(dtype, "integers")),
        }
    }

    /// Random bytes.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// assert_eq!(default_rng(12345)?.bytes(5)?, [157, 193, 255, 178, 141]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn bytes(&self, length: usize) -> Result<Vec<u8>> {
        bytes(length, |words| {
            self.integers_with(
                0,
                &IntegersOpts {
                    high: Some(Operand::from(1i64 << 32)),
                    size: words.into(),
                    dtype: Some(DType::U32),
                    ..Default::default()
                },
            )
        })
    }

    /// Elements of `a`, or integers from `[0, a)` if it is a number. The same one can be drawn more
    /// than once.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let a = NdArray::from_vec(vec![10, 20, 30]);
    /// let sample = default_rng(1)?.choice(&a, 100)?.to_vec::<i32>()?;
    /// assert!(sample.iter().all(|x| [10, 20, 30].contains(x)));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn choice(&self, a: impl Into<Operand>, size: impl Into<Size>) -> Result<NdArray> {
        self.choice_with(a, &ChoiceOpts { size: size.into(), ..Default::default() })
    }

    /// `choice(a, size, replace, p, axis, shuffle)`: with probabilities for the elements, or without
    /// drawing one again. The elements of an array with more than one dimension lie along `axis`,
    /// which is replaced by the axes of `size`.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::{default_rng, generator::ChoiceOpts};
    /// let opts = ChoiceOpts { size: 3.into(), replace: false, ..Default::default() };
    /// let mut sample = default_rng(1)?.choice_with(3, &opts)?.to_vec::<i64>()?;
    /// sample.sort();
    /// assert_eq!(sample, [0, 1, 2]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn choice_with(&self, a: impl Into<Operand>, opts: &ChoiceOpts) -> Result<NdArray> {
        let a = a.into();
        let size = opts.size.shape().unwrap_or(&[]);
        let is_empty = size.contains(&0);
        let array = match &a {
            Operand::Array(array) if array.ndim() > 0 => Some(array),
            _ => None,
        };
        let population = match array {
            None => {
                let Some(n) = index(&a)? else {
                    let class = match &a {
                        Operand::Weak(WeakScalar::Int(_)) => "int",
                        Operand::Weak(WeakScalar::Float(_)) => "float",
                        Operand::Weak(WeakScalar::Complex(_)) => "complex",
                        Operand::Array(_) => "numpy.ndarray",
                    };
                    bail!(Value, "a must be a sequence or an integer, not <class '{class}'>");
                };
                if n <= 0 && !is_empty {
                    bail!(Value, "a must be a positive integer unless no samples are taken");
                }
                n
            }
            Some(array) => {
                let ndim = array.ndim() as isize;
                let axis = if opts.axis < 0 { opts.axis + ndim } else { opts.axis };
                let n = usize::try_from(axis).ok().and_then(|axis| array.shape().get(axis));
                let Some(&n) = n else { bail!(Index, "tuple index out of range") };
                if n == 0 && !is_empty {
                    bail!(Value, "a cannot be empty unless no samples are taken");
                }
                n as i128
            }
        };
        let p = opts.p.as_ref().map(|p| {
            if p.ndim() == 0 {
                bail!(Type, "len() of unsized object");
            }
            let given = Some(p.dtype());
            check_probabilities(&cast(p, &DType::F64, Casting::Safe)?, given, population, &MESSAGES)
        });
        let p = p.transpose()?;

        let shape = Size::from(size);
        let found = if opts.replace {
            match &p {
                Some(p) => indices(p, &self.random(shape)?)?,
                None => {
                    // What does not fit is an error, whatever the number.
                    let high = match i64::try_from(population) {
                        Ok(high) => high.into(),
                        Err(_) => a.clone(),
                    };
                    self.integers(0, high, shape)?
                }
            }
        } else {
            let count = size.iter().try_fold(1usize, |all, &n| all.checked_mul(n));
            let Some(count) = count.filter(|&count| count as i128 <= population) else {
                bail!(Value, "Cannot take a larger sample than population when replace is False");
            };
            match p {
                Some(p) => different_indices(p, count, shape.arg(), |n| self.random(n))?,
                None => {
                    // An empty sample can be taken from a population of any size, even below 0.
                    let Ok(population) = i64::try_from(population) else {
                        bail!(Overflow, "Python int too large to convert to C long");
                    };
                    let population = population as usize;
                    let found = self
                        .bits
                        .locked(|bits| different_integers(bits, population, count, opts.shuffle))?;
                    NdArray::from_vec(found).reshape(size)?
                }
            }
        };
        match array {
            Some(array) => array.take(&found, opts.axis),
            None => Ok(found),
        }
    }

    /// Shuffle an array along an axis in place: the parts at the positions of the axis change
    /// places, but stay as they are.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let x = NdArray::from_vec((0..10).collect::<Vec<i64>>());
    /// default_rng(1)?.shuffle(&x, 0)?;
    /// let mut values = x.to_vec::<i64>()?;
    /// assert_ne!(values, (0..10).collect::<Vec<_>>());
    /// values.sort();
    /// assert_eq!(values, (0..10).collect::<Vec<_>>());
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn shuffle(&self, x: &NdArray, axis: isize) -> Result<()> {
        if x.ndim() == 0 {
            bail!(Type, "len() of unsized object");
        }
        if !x.is_writeable() {
            bail!(Value, "array is read-only");
        }
        shuffle_array(&self.bits, x, normalize_axis_index(axis, x.ndim(), None)?)
    }

    /// Shuffle a slice or vector, with the same result as for a list in Python. (Those for arrays
    /// are the same, too.)
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let mut words = vec!["a", "b", "c", "d"];
    /// default_rng(12345)?.shuffle_slice(&mut words)?;
    /// words.sort();
    /// assert_eq!(words, ["a", "b", "c", "d"]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn shuffle_slice<T>(&self, x: &mut [T]) -> Result<()> {
        shuffle_with(&self.bits, x.len(), |j, i| {
            x.swap(i, j);
            Ok(())
        })
    }

    /// A shuffled copy of an array, see [`shuffle`](Generator::shuffle), or the shuffled integers
    /// below `x` if this is one.
    ///
    /// ```
    /// use rustynumpy_random::default_rng;
    /// let mut order = default_rng(1)?.permutation(4, 0)?.to_vec::<i64>()?;
    /// order.sort();
    /// assert_eq!(order, [0, 1, 2, 3]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn permutation(&self, x: impl Into<Operand>, axis: isize) -> Result<NdArray> {
        let x = x.into();
        if let Some(numbers) = numbers_below(&x)? {
            self.shuffle(&numbers, 0)?;
            return Ok(numbers);
        }
        let array = Operand::to_array(&x)?;
        let axis = normalize_axis_index(axis, array.ndim(), None)?;
        if array.ndim() == 1 {
            let copy = array.copy_order(Order::K)?;
            self.shuffle(&copy, 0)?;
            return Ok(copy);
        }
        let order = numbers(array.shape()[axis] as i128)?;
        self.shuffle(&order, 0)?;
        array.take(&order, axis as isize)
    }

    /// A copy whose elements have changed places along `axis`, those of each line on their own.
    /// Without an axis, `None`, all elements change places with each other.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::default_rng;
    /// let x = NdArray::from_shape_vec((2, 3), vec![0, 1, 2, 3, 4, 5])?;
    /// let mut y = default_rng(1)?.permuted(&x, 1)?.to_vec::<i32>()?;
    /// y[..3].sort();
    /// y[3..].sort();
    /// assert_eq!(y, [0, 1, 2, 3, 4, 5]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn permuted(&self, x: &NdArray, axis: impl Into<Axis>) -> Result<NdArray> {
        let axis = match axis.into() {
            Axis::None => None,
            Axis::One(axis) => Some(axis),
            Axis::Many(_) => {
                bail!(Type, "'tuple' object cannot be interpreted as an integer")
            }
        };
        self.permuted_with(x, &PermutedOpts { axis, ..Default::default() })
    }

    /// `permuted(x, axis, out)`
    pub fn permuted_with(&self, x: &NdArray, opts: &PermutedOpts) -> Result<NdArray> {
        let out = match &opts.out {
            None => x.copy_order(Order::K)?,
            Some(out) => {
                out.require_writeable("out")?;
                if out.shape() != x.shape() {
                    bail!(Value, "out must have the same shape as x");
                }
                let (from, to) = (x.dtype(), out.dtype());
                if !from.is_same(to) && !can_cast_dtypes(from, to, Casting::Safe) {
                    return Err(cast_error(from, to, Casting::Safe, x.ndim() == 0));
                }
                out.assign(x)?;
                out.clone()
            }
        };
        if let Some(axis) = opts.axis {
            permute_lines(&self.bits, &out, normalize_axis_index(axis, out.ndim(), None)?)?;
        } else if out.ndim() <= 1 {
            self.shuffle(&out, 0)?;
        } else if out.is_c_contiguous() || out.is_f_contiguous() {
            self.shuffle(&out.ravel_order(Order::A)?, 0)?;
        } else {
            let copy = out.copy_order(Order::C)?;
            self.shuffle(&copy.ravel()?, 0)?;
            out.assign(&copy)?;
        }
        Ok(out)
    }
}

/// `bytes(length)`, where `draw(n)` returns `n` integers of type `uint32`.
pub(crate) fn bytes(length: usize, draw: impl FnOnce(usize) -> Result<NdArray>) -> Result<Vec<u8>> {
    // Division as in C: for 0 bytes one word is drawn, too.
    let words = draw(if length == 0 { 1 } else { (length - 1) / 4 + 1 })?;
    let mut bytes = crate::common::space(words.size() * 4)?;
    for word in elements::<u32>(&words) {
        bytes.extend_from_slice(&word.to_le_bytes());
    }
    bytes.truncate(length);
    Ok(bytes)
}

/// The integers that `permutation(x)` shuffles, or `None` if `x` is no integer.
pub(crate) fn numbers_below(x: &Operand) -> Result<Option<NdArray>> {
    let Some(n) = index(x)? else { return Ok(None) };
    // The common type of `uint64` and `int64`, that of the other limit, is `float64`.
    Ok(Some(match x {
        Operand::Array(n) if n.dtype().is_equivalent(&DType::U64) => {
            arange(0.0, n.astype(DType::F64)?, 1.0)?
        }
        Operand::Weak(_) if i64::try_from(n).is_err() => arange(0, x.clone(), 1)?,
        _ => numbers(n)?,
    }))
}

/// `np.arange(n)`
pub(crate) fn numbers(n: i128) -> Result<NdArray> {
    let n = usize::try_from(n.max(0)).ok().and_then(|n| i64::try_from(n).ok());
    let Some(n) = n else { return Err(too_many()) };
    let mut made = crate::common::space(n as usize)?;
    made.extend(0..n);
    Ok(NdArray::from_vec(made))
}

fn too_many() -> Error {
    err!(Value, "Maximum allowed size exceeded")
}
