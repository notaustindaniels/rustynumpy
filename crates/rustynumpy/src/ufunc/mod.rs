//! `np::ufunc`: the functions that work element by element, as objects with more methods.
//!
//! Each ufunc is a function in the root of the crate, like [`np::add`](crate::add), and an
//! object in this module, like [`ADD`]. The objects are for optional arguments, for writing to
//! an existing array, and for the methods that ufuncs have in Python:
//!
//! ```
//! # use rustynumpy as np;
//! use np::Call;
//! use np::ufunc::{ADD, MAXIMUM, MULTIPLY};
//!
//! let (a, b) = (np::array([1.0, 2.0, 3.0]), np::array([10.0, 20.0, 30.0]));
//!
//! // np.add(a, b, where=mask)
//! assert_eq!(ADD.call((&a, &b), Call::new().where_([true, false, true]))?, [11.0, 0.0, 33.0]);
//!
//! // np.add(a, b, out=sum)
//! let mut sum = np::zeros(3, ())?;
//! ADD.call_into((&a, &b), &mut sum, ())?;
//!
//! // np.multiply(sum, 2, out=sum)
//! MULTIPLY.update(&mut sum, 2, ())?;
//! assert_eq!(sum, [22.0, 44.0, 66.0]);
//!
//! assert_eq!(ADD.reduce(&a, ())?, 6.0);
//! assert_eq!(MAXIMUM.accumulate([1, 3, 2], ())?, [1, 3, 3]);
//! assert_eq!(MULTIPLY.outer(&a, [1, 10])?, [[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]]);
//! # Ok::<(), np::Error>(())
//! ```

pub(crate) mod functions;

pub use functions::objects::*;

use crate::args::{Accumulate, Call, IntoIndex, IntoShape, Operand, Outputs, Reduce, Writable};
use crate::error::Result;
use crate::{Array, ArrayLike, Elements, calls};
use rustynumpy_core::ufunc::{Ufunc, registry};
use rustynumpy_core::{self as engine};
use std::fmt;
use std::sync::{Arc, OnceLock};

/// A function that works element by element, with `NIN` inputs and `NOUT` outputs.
///
/// The [module](self) shows how to use it.
pub struct UFunc<const NIN: usize, const NOUT: usize> {
    name: &'static str,
    find: fn(&str) -> Option<&'static Arc<Ufunc>>,
    found: OnceLock<&'static Ufunc>,
}

impl<const NIN: usize, const NOUT: usize> UFunc<NIN, NOUT> {
    pub(crate) const fn new(name: &'static str) -> UFunc<NIN, NOUT> {
        UFunc::with_registry(name, registry::get)
    }

    /// A ufunc that is not in the engine's list of those of the main module.
    pub(crate) const fn with_registry(
        name: &'static str,
        find: fn(&str) -> Option<&'static Arc<Ufunc>>,
    ) -> UFunc<NIN, NOUT> {
        UFunc {
            name,
            find,
            found: OnceLock::new(),
        }
    }

    #[inline]
    pub(crate) fn engine(&self) -> &'static Ufunc {
        self.found.get_or_init(|| {
            let ufunc = (self.find)(self.name).expect("the engine has this ufunc");
            assert_eq!((ufunc.nin, ufunc.nout), (NIN, NOUT), "{}", self.name);
            ufunc
        })
    }

    /// `ufunc.__name__`
    pub fn name(&self) -> &'static str {
        self.name
    }
}

/// `repr(ufunc)`
impl<const NIN: usize, const NOUT: usize> fmt::Debug for UFunc<NIN, NOUT> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "<ufunc '{}'>", self.name)
    }
}

/// The inputs of a ufunc: one array-like, or a tuple `(x1, x2)`.
///
/// This trait cannot be implemented by other crates.
#[diagnostic::on_unimplemented(
    message = "`{Self}` is not {N} inputs of a ufunc",
    label = "expected an array or a number, or a tuple of {N} of these"
)]
pub trait Inputs<const N: usize> {
    #[doc(hidden)]
    fn operands(&mut self) -> [Operand<'_>; N];
}

impl<A: ArrayLike> Inputs<1> for A {
    fn operands(&mut self) -> [Operand<'_>; 1] {
        [self.take_operand()]
    }
}

impl<A: ArrayLike> Inputs<1> for (A,) {
    fn operands(&mut self) -> [Operand<'_>; 1] {
        [self.0.take_operand()]
    }
}

impl<A: ArrayLike, B: ArrayLike> Inputs<2> for (A, B) {
    fn operands(&mut self) -> [Operand<'_>; 2] {
        [self.0.take_operand(), self.1.take_operand()]
    }
}

impl<A: ArrayLike, B: ArrayLike, C: ArrayLike> Inputs<3> for (A, B, C) {
    fn operands(&mut self) -> [Operand<'_>; 3] {
        [
            self.0.take_operand(),
            self.1.take_operand(),
            self.2.take_operand(),
        ]
    }
}

impl<const NIN: usize, const NOUT: usize> UFunc<NIN, NOUT> {
    /// `ufunc(*inputs, out=out, ...)`: writes the results to existing arrays, `&mut c` or
    /// `(&mut q, &mut r)`.
    ///
    /// The dtype of the output is taken into account, and the shape can be larger than that of
    /// the inputs.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::ufunc::{DIVMOD, SQRT};
    /// let mut roots = np::zeros((2, 2), np::float32)?;
    /// SQRT.call_into([4.0, 9.0], &mut roots, ())?;
    /// assert_eq!(roots, [[2.0, 3.0], [2.0, 3.0]]);
    ///
    /// let (mut q, mut r) = (np::zeros(2, np::int64)?, np::zeros(2, np::int64)?);
    /// DIVMOD.call_into(([7, -7], 3), (&mut q, &mut r), ())?;
    /// assert_eq!((q, r), (np::array([2, -3]), np::array([1, 2])));
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the results do not fit the shape or dtype of the outputs, or there is no loop for the
    /// dtypes of the inputs.
    #[doc(alias = "out")]
    #[track_caller]
    pub fn call_into(
        &self,
        mut inputs: impl Inputs<NIN>,
        mut out: impl Outputs<NOUT>,
        options: impl Into<Call>,
    ) -> Result<()> {
        let options = options.into();
        let before = out.all_before();
        // Without a mask, everything there is will be replaced.
        let keep = options.where_.is_some();
        let result = out.targets(keep).and_then(|mut targets| {
            calls::ufunc_into(self.engine(), &inputs.operands(), &mut targets, &options)
        });
        if result.is_err() {
            out.restore_all(before);
        }
        Ok(result?)
    }
}

impl<const NIN: usize> UFunc<NIN, 1> {
    /// `ufunc(*inputs, ...)` with options.
    ///
    /// # Errors
    /// If the shapes do not fit together, or there is no loop for the dtypes.
    #[track_caller]
    pub fn call(&self, mut inputs: impl Inputs<NIN>, options: impl Into<Call>) -> Result<Array> {
        let mut results = calls::ufunc_with(self.engine(), &inputs.operands(), &options.into())?;
        Ok(results.pop().expect("there is one result"))
    }
}

impl<const NIN: usize> UFunc<NIN, 2> {
    /// `ufunc(*inputs, ...)` with options.
    ///
    /// # Errors
    /// If the shapes do not fit together, or there is no loop for the dtypes.
    #[track_caller]
    pub fn call(
        &self,
        mut inputs: impl Inputs<NIN>,
        options: impl Into<Call>,
    ) -> Result<(Array, Array)> {
        let results = calls::ufunc_with(self.engine(), &inputs.operands(), &options.into())?;
        Ok(two(results))
    }
}

/// The results of a ufunc with two of them.
fn two(results: calls::Results) -> (Array, Array) {
    let mut results = results.into_iter();
    let mut next = || results.next().expect("there are two results");
    (next(), next())
}

impl UFunc<1, 1> {
    /// `ufunc(a, out=a, ...)`: replaces the elements of an array by the results.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut a = np::array([1.0, 4.0, 9.0]);
    /// np::ufunc::SQRT.update(&mut a.slice_mut(1..)?, ())?;
    /// assert_eq!(a, [1.0, 2.0, 3.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the array cannot hold the results: the square root of integers is a float.
    #[track_caller]
    pub fn update(
        &self,
        array: &mut (impl Writable + ?Sized),
        options: impl Into<Call>,
    ) -> Result<()> {
        let mut elements = array.target(true)?;
        Ok(calls::update(
            self.engine(),
            &mut elements,
            &[],
            &options.into(),
        )?)
    }

    /// `ufunc.at(a, index)`: replaces the elements that an index selects, once for each time
    /// that it selects them.
    ///
    /// # Errors
    /// If the index does not fit the array, or there is no loop for the dtype.
    #[track_caller]
    pub fn at<'i>(
        &self,
        array: &mut (impl Writable + ?Sized),
        index: impl IntoIndex<'i>,
    ) -> Result<()> {
        let mut elements = array.target(true)?;
        Ok(calls::at(
            self.engine(),
            &mut elements,
            &index.into_index(),
            None,
        )?)
    }
}

impl UFunc<2, 1> {
    /// `ufunc(a, x, out=a, ...)`: replaces the elements of an array by the results. The
    /// operators do the same: `a += x` is `ADD.update(&mut a, x, ())?`, except that they panic
    /// if there is an error.
    ///
    /// # Errors
    /// If the array cannot hold the results: integers plus floats are floats.
    #[track_caller]
    pub fn update(
        &self,
        array: &mut (impl Writable + ?Sized),
        mut x: impl ArrayLike,
        options: impl Into<Call>,
    ) -> Result<()> {
        let mut x = x.take_operand();
        array.detach(&mut x)?;
        let mut elements = array.target(true)?;
        Ok(calls::update(
            self.engine(),
            &mut elements,
            &[x],
            &options.into(),
        )?)
    }

    /// `ufunc.at(a, index, x)`: like `a[index] = ufunc(a[index], x)`, but elements that the
    /// index selects several times are changed several times.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let mut counts = np::zeros(4, np::int64)?;
    /// np::ufunc::ADD.at(&mut counts, [0, 2, 2, 3, 2], 1)?;
    /// assert_eq!(counts, [1, 0, 3, 1]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the index does not fit the array, or `x` what it selects.
    #[track_caller]
    pub fn at<'i>(
        &self,
        array: &mut (impl Writable + ?Sized),
        index: impl IntoIndex<'i>,
        mut x: impl ArrayLike,
    ) -> Result<()> {
        let mut x = x.take_operand();
        array.detach(&mut x)?;
        let mut elements = array.target(true)?;
        Ok(calls::at(
            self.engine(),
            &mut elements,
            &index.into_index(),
            Some(&x),
        )?)
    }

    /// `ufunc.reduce(a, ...)`: applies the function to all elements along an axis, one after
    /// the other. `ADD.reduce` is the sum, `MULTIPLY.reduce` the product.
    ///
    /// As in NumPy, this is the first axis if the options do not say anything else, unlike in
    /// [`np::sum`](crate::sum). `None` stands for all axes.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// use np::ufunc::{ADD, LOGICAL_AND};
    /// let a = np::array([[1, 2], [3, 4]]);
    /// assert_eq!(ADD.reduce(&a, ())?, [4, 6]);
    /// assert_eq!(ADD.reduce(&a, 1)?, [3, 7]);
    /// assert_eq!(ADD.reduce(&a, np::axis(None).initial(100))?, 110);
    /// assert_eq!(LOGICAL_AND.reduce([true, false], ())?, false);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis, no loop for the dtype, or no element to begin with.
    #[track_caller]
    pub fn reduce(&self, a: impl ArrayLike, options: impl Into<Reduce>) -> Result<Array> {
        let options = first_axis(options.into());
        Ok(calls::reduce(self.engine(), &a.asarray(), &options)?)
    }

    /// `ufunc.reduce(a, out=out, ...)`: writes the result to an existing array.
    #[track_caller]
    pub fn reduce_into(
        &self,
        a: impl ArrayLike,
        out: &mut (impl Writable + ?Sized),
        options: impl Into<Reduce>,
    ) -> Result<()> {
        let options = first_axis(options.into());
        let before = out.before();
        let result = out.target(false).and_then(|mut target| {
            calls::reduce_into(self.engine(), &a.asarray(), &mut target, &options)
        });
        if let (Err(_), Some(before)) = (&result, before) {
            out.restore(before);
        }
        Ok(result?)
    }

    /// `ufunc.accumulate(a, axis, dtype)`: like [`reduce`](Self::reduce), but with all results
    /// on the way. The axis is the first one if it is not given.
    ///
    /// # Errors
    /// If there is no such axis, or no loop for the dtype.
    #[track_caller]
    pub fn accumulate(&self, a: impl ArrayLike, options: impl Into<Accumulate>) -> Result<Array> {
        let options = options.into();
        let axis = options.axis.one(Some(0))?.unwrap_or(0);
        let dtype = options.dtype.get()?;
        Ok(calls::accumulate(self.engine(), &a.asarray(), axis, dtype)?)
    }

    /// `ufunc.reduceat(a, indices, axis, dtype)`: reduces the parts of the array between each
    /// index and the next one.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::arange(8)?;
    /// assert_eq!(np::ufunc::ADD.reduceat(&a, [0, 4], ())?, [0 + 1 + 2 + 3, 4 + 5 + 6 + 7]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis, no loop for the dtype, or an index is out of bounds.
    #[track_caller]
    pub fn reduceat(
        &self,
        a: impl ArrayLike,
        indices: impl IntoShape,
        options: impl Into<Accumulate>,
    ) -> Result<Array> {
        let options = options.into();
        let axis = options.axis.one(Some(0))?.unwrap_or(0);
        let dtype = options.dtype.get()?;
        let indices = indices.into_shape().0;
        Ok(calls::reduceat(
            self.engine(),
            &a.asarray(),
            &indices,
            axis,
            dtype,
        )?)
    }

    /// `ufunc.outer(a, b)`: applies the function to each element of `a` with each of `b`.
    ///
    /// # Errors
    /// If there is no loop for the dtypes, or the result would be too large.
    #[track_caller]
    pub fn outer(&self, a: impl ArrayLike, b: impl ArrayLike) -> Result<Array> {
        let (a, b) = (a.asarray(), b.asarray());
        let mut shape = a.raw().shape.clone();
        shape.resize(a.ndim() + b.ndim(), 1);
        let a = a.reshaped(&shape)?;
        Ok(binary(self, Operand::Borrowed(&a), Operand::Borrowed(&b))?)
    }
}

/// `reduce` goes along the first axis if none is given.
fn first_axis(options: Reduce) -> Reduce {
    match options.axis.is_default() {
        true => options.axis(0),
        false => options,
    }
}

/// `f(x)`. The result may take the memory of `x` if that was given away.
#[inline]
pub(crate) fn unary(ufunc: &UFunc<1, 1>, x: Operand<'_>) -> engine::Result<Array> {
    calls::ufunc_one(ufunc.engine(), &mut [x])
}

/// `f(x1, x2)`. The result may take the memory of one of them if that was given away.
#[inline]
pub(crate) fn binary(
    ufunc: &UFunc<2, 1>,
    x1: Operand<'_>,
    x2: Operand<'_>,
) -> engine::Result<Array> {
    calls::ufunc_one(ufunc.engine(), &mut [x1, x2])
}

/// `f(x, out=(a, b))`
fn unary_with_two(ufunc: &UFunc<1, 2>, x: Operand<'_>) -> engine::Result<(Array, Array)> {
    calls::ufunc(ufunc.engine(), &[x]).map(two)
}

/// `f(x1, x2, out=(a, b))`
fn binary_with_two(
    ufunc: &UFunc<2, 2>,
    x1: Operand<'_>,
    x2: Operand<'_>,
) -> engine::Result<(Array, Array)> {
    calls::ufunc(ufunc.engine(), &[x1, x2]).map(two)
}

/// `a op= x`
pub(crate) fn update(
    ufunc: &UFunc<2, 1>,
    array: &mut Elements<'_>,
    x: Operand<'_>,
) -> engine::Result<()> {
    calls::update(ufunc.engine(), array, &[x], &Call::default())
}
