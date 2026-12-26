//! The methods of `RandomState` that draw integers and elements of arrays, or put these in another
//! order.

use num_bigint::BigInt;
use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::NdArray;
use rustynumpy_core::dtype::DType;
use rustynumpy_core::error::{ErrorKind, Result};
use rustynumpy_core::operand::{Operand, WeakScalar};
use rustynumpy_core::printing::array_format;
use rustynumpy_core::pyint::PyInt;
use rustynumpy_core::pytext::{repr_complex, repr_f64, repr_str};
use rustynumpy_core::scalar::Scalar;
use rustynumpy_core::warnings::{Category, warn};
use rustynumpy_core::{bail, err, s};

use super::{ChoiceOpts, Draws, RandintOpts, RandomIntegersOpts, RandomState};
use crate::common::{
    Argument, ChoiceMessages, Range, Size, cast, check_probabilities, different_indices, elements,
    indices, shuffle_array, shuffle_with, truncate, unsupported,
};
use crate::generator::{bytes, index, numbers, numbers_below};

const MESSAGES: ChoiceMessages = ChoiceMessages {
    dimensions: "'p' must be 1-dimensional",
    size: "'a' and 'p' must have same size",
    nan: "probabilities contain NaN",
    negative: "probabilities are not non-negative",
    sum: "probabilities do not sum to 1",
};

/// `int(x)`. Numbers that are too large become the smallest or largest `i128`.
fn int(x: &Operand) -> Result<i128> {
    if let Some(value) = x.integer() {
        return Ok(value);
    }
    let array = x.as_array()?;
    if array.ndim() > 0 {
        bail!(Type, "only 0-dimensional arrays can be converted to Python scalars");
    }
    if array.dtype().num().is_float() {
        let array = cast(&array, &DType::F64, Casting::Unsafe)?;
        return truncate(elements::<f64>(&array).next().unwrap_or_default());
    }
    let found =
        x.whole_numbers(&array).map_err(|error| match (error.kind(), array.to_scalar()) {
            // Conversions of arrays name the scalar, but `int` gets a plain string from this one.
            (ErrorKind::Value, Ok(Scalar::Str(text))) => {
                err!(Value, "invalid literal for int() with base 10: {}", repr_str(&text))
            }
            _ => error,
        })?;
    Ok(found.first().copied().unwrap_or_default())
}

/// How an f-string shows a number or an array.
fn formatted(x: &Operand) -> Result<String> {
    Ok(match x {
        Operand::Weak(WeakScalar::Int(value)) => value.to_bigint().to_string(),
        Operand::Weak(WeakScalar::Float(value)) => repr_f64(*value),
        Operand::Weak(WeakScalar::Complex(value)) => repr_complex(value.re, value.im),
        Operand::Array(array) => array_format(array, "")?,
    })
}

/// The integer that `choice` takes for a population, if `a` is one.
fn population(a: &Operand) -> Result<Option<i128>> {
    match a {
        // `a.item()` is a Python `bool`, which counts as an integer.
        Operand::Array(array) if array.ndim() == 0 && array.dtype().num().is_bool() => {
            int(a).map(Some)
        }
        _ => index(a),
    }
}

impl RandomState {
    /// Integers from `[low, high)`, of type `int64`.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let dice = RandomState::new(0)?.randint(1, 7, 5)?;
    /// assert_eq!(dice.to_vec::<i64>()?, [5, 6, 1, 4, 4]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn randint(
        &self,
        low: impl Into<Operand>,
        high: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let high = Some(high.into());
        self.randint_with(low, &RandintOpts { high, size: size.into(), ..Default::default() })
    }

    /// `randint(low, high, size, dtype)`: of any type of integers or `bool`. Without `high`, they are
    /// from `[0, low)`.
    ///
    /// A dtype with the byte order of other machines is a `DeprecationWarning`; the result has the
    /// byte order of this one.
    ///
    /// ```
    /// use rustynumpy_core::DType;
    /// use rustynumpy_random::{RandomState, mtrand::RandintOpts};
    /// let opts = RandintOpts { size: 4.into(), dtype: Some(DType::U8), ..Default::default() };
    /// let x = RandomState::new(1)?.randint_with(200, &opts)?;
    /// assert!(x.to_vec::<u8>()?.iter().all(|&x| x < 200));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn randint_with(&self, low: impl Into<Operand>, opts: &RandintOpts) -> Result<NdArray> {
        let (low, zero) = (low.into(), Operand::from(0));
        let (low, high) = match &opts.high {
            Some(high) => (&low, high),
            None => (&zero, &low),
        };
        let mut dtype = opts.dtype.clone().unwrap_or(DType::I64);
        if !dtype.is_native() {
            warn(
                Category::Deprecation,
                "Providing a dtype with a non-native byteorder is not supported. If you require \
                 platform-independent byteorder, call byteswap when required.\nIn future version, \
                 providing byteorder will raise a ValueError",
            )?;
            dtype = dtype.newbyteorder("S")?;
        }
        let range = Range { low, high, size: opts.size.arg(), masked: true, closed: false };
        match range.draw(&Draws::new(self), &dtype)? {
            Some(drawn) => Ok(drawn.into_array()),
            None => Err(unsupported(&dtype, "randint")),
        }
    }

    /// Integers from `[low, high]`, of type `int64`. Deprecated: this is
    /// [`randint(low, high + 1, size)`](RandomState::randint), and a `DeprecationWarning` says so.
    pub fn random_integers(
        &self,
        low: impl Into<Operand>,
        high: impl Into<Operand>,
        size: impl Into<Size>,
    ) -> Result<NdArray> {
        let opts =
            RandomIntegersOpts { high: Some(high.into()), size: size.into(), ..Default::default() };
        self.random_integers_with(low, &opts)
    }

    /// `random_integers(low, high, size)`. Without `high`, the integers are from `[1, low]`.
    pub fn random_integers_with(
        &self,
        low: impl Into<Operand>,
        opts: &RandomIntegersOpts,
    ) -> Result<NdArray> {
        let (low, one) = (low.into(), Operand::from(1));
        let (low, high) = match &opts.high {
            Some(high) => (&low, high),
            None => (&one, &low),
        };
        let message = format!(
            "This function is deprecated. Please call randint({}, {} + 1) instead",
            formatted(low)?,
            formatted(high)?
        );
        warn(Category::Deprecation, &message)?;
        let high = PyInt::from(BigInt::from(int(high)?) + 1);
        self.randint(low, high, opts.size.clone())
    }

    /// Random bytes.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// assert_eq!(RandomState::new(1234567890)?.bytes(4)?, [0x82, 0x55, 0x69, 0x9e]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn bytes(&self, length: usize) -> Result<Vec<u8>> {
        bytes(length, |words| {
            let opts = RandintOpts {
                high: Some(Operand::from(1i64 << 32)),
                size: words.into(),
                dtype: Some(DType::U32),
                ..Default::default()
            };
            self.randint_with(0, &opts)
        })
    }

    /// Elements of the vector `a`, or integers from `[0, a)` if it is a number. The same one can be
    /// drawn more than once.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::RandomState;
    /// let a = NdArray::from_vec(vec![10, 20, 30]);
    /// let sample = RandomState::new(1)?.choice(&a, 100)?.to_vec::<i32>()?;
    /// assert!(sample.iter().all(|x| [10, 20, 30].contains(x)));
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn choice(&self, a: impl Into<Operand>, size: impl Into<Size>) -> Result<NdArray> {
        self.choice_with(a, &ChoiceOpts { size: size.into(), ..Default::default() })
    }

    /// `choice(a, size, replace, p)`: with probabilities for the elements, or without drawing one
    /// again.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::{RandomState, mtrand::ChoiceOpts};
    /// let opts = ChoiceOpts { size: 3.into(), replace: false, ..Default::default() };
    /// let mut sample = RandomState::new(1)?.choice_with(3, &opts)?.to_vec::<i64>()?;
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
        let n = match array {
            None => {
                let Some(n) = population(&a)? else {
                    bail!(Value, "a must be 1-dimensional or an integer");
                };
                if n <= 0 && !is_empty {
                    bail!(Value, "a must be greater than 0 unless no samples are taken");
                }
                n
            }
            Some(array) if array.ndim() != 1 => bail!(Value, "a must be 1-dimensional"),
            Some(array) => {
                if array.size() == 0 && !is_empty {
                    bail!(Value, "'a' cannot be empty unless no samples are taken");
                }
                array.size() as i128
            }
        };
        let p = opts.p.as_ref().map(|p| {
            if p.ndim() == 0 {
                bail!(Type, "len() of unsized object");
            }
            let given = Some(p.dtype());
            check_probabilities(&cast(p, &DType::F64, Casting::Safe)?, given, n, &MESSAGES)
        });
        let p = p.transpose()?;

        let shape = Size::from(size);
        let found = if opts.replace {
            match &p {
                Some(p) => indices(p, &self.random_sample(shape)?)?,
                None => self.randint(0, PyInt::from(BigInt::from(n)), shape)?,
            }
        } else {
            let count = size.iter().try_fold(1usize, |all, &n| all.checked_mul(n));
            let Some(count) = count.filter(|&count| count as i128 <= n) else {
                bail!(Value, "Cannot take a larger sample than population when 'replace=False'");
            };
            match p {
                Some(p) => different_indices(p, count, shape.arg(), |n| self.random_sample(n))?,
                None => {
                    let all = self.permutation(PyInt::from(BigInt::from(n)))?;
                    // Copied, as a view would keep all of them in memory.
                    all.i(s![..count as isize])?.reshape(size)?.copy()?
                }
            }
        };
        match array {
            Some(array) => array.take(&found, 0),
            None => Ok(found),
        }
    }

    /// Shuffle an array along its first axis in place: the parts at the positions of the axis change
    /// places, but stay as they are.
    ///
    /// ```
    /// use rustynumpy_core::NdArray;
    /// use rustynumpy_random::RandomState;
    /// let x = NdArray::from_vec((0..10).collect::<Vec<i64>>());
    /// RandomState::new(1)?.shuffle(&x)?;
    /// assert_eq!(x.to_vec::<i64>()?, [2, 9, 6, 4, 0, 3, 1, 7, 8, 5]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn shuffle(&self, x: &NdArray) -> Result<()> {
        if x.ndim() == 0 {
            bail!(Type, "len() of unsized object");
        }
        shuffle_array(&Draws::new(self), x, 0)
    }

    /// Shuffle a slice or vector, with the same result as for a list in Python. (Those for arrays
    /// are the same, too.)
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let mut x = [Some(1), Some(2), Some(3), None];
    /// RandomState::new(12345)?.shuffle_slice(&mut x)?;
    /// assert_eq!(x, [Some(1), None, Some(2), Some(3)]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn shuffle_slice<T>(&self, x: &mut [T]) -> Result<()> {
        shuffle_with(&Draws::new(self), x.len(), |j, i| {
            x.swap(i, j);
            Ok(())
        })
    }

    /// A copy of an array that is [shuffled](RandomState::shuffle) along its first axis, or the
    /// shuffled integers below `x` if this is one.
    ///
    /// ```
    /// use rustynumpy_random::RandomState;
    /// let order = RandomState::new(1)?.permutation(5)?;
    /// assert_eq!(order.to_vec::<i64>()?, [2, 1, 4, 0, 3]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn permutation(&self, x: impl Into<Operand>) -> Result<NdArray> {
        let x = x.into();
        if let Some(numbers) = numbers_below(&x)? {
            self.shuffle(&numbers)?;
            return Ok(numbers);
        }
        let array = Operand::to_array(&x)?;
        if array.ndim() == 0 {
            return Err(err!(Index, "x must be an integer or at least 1-dimensional"));
        }
        if array.ndim() == 1 {
            let copy = array.copy_order(Order::K)?;
            self.shuffle(&copy)?;
            return Ok(copy);
        }
        let order = numbers(array.shape()[0] as i128)?;
        self.shuffle(&order)?;
        array.take(&order, 0)
    }
}
