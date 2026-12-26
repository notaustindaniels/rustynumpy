//! Other shapes of the same elements, and several arrays in one.

use super::{Argument, MaskedArray, MaskedArrayList, MaskedLike, masks};
use crate::args::{Integer, IntoAxes, IntoInteger, IntoShape, Order};
use crate::error::{Result, unwrap};
use crate::{Array, ArrayLike, ArrayView, Join, Kind, Limit, Reshape, Sequence};
use rustynumpy_core as engine;

// ---- Inside of the module

/// Applies a function to the data and the masks of several arrays, if one of them has a mask.
fn join(
    arrays: &[Argument<'_>],
    f: impl Fn(&[Array]) -> engine::Result<Array>,
) -> engine::Result<MaskedArray> {
    let data: Vec<_> = arrays.iter().map(|array| array.data().to_owned()).collect();
    let data = f(&data)?;
    if arrays.iter().all(|array| array.mask().is_none()) {
        return Ok(data.into());
    }
    let dtype = masks::dtype_for(&data.dtype())?;
    let masks = arrays
        .iter()
        .map(|array| masks::converted(&array.full_mask()?, &dtype));
    let mask = f(&masks.collect::<engine::Result<Vec<_>>>()?)?;
    Ok(MaskedArray::from_parts(data, Some(mask)))
}

/// Memory order that fits both to the data and to the mask.
fn common_order(array: &MaskedArray, order: Order) -> Order {
    let data = array.data();
    match order {
        Order::A | Order::K if data.is_f_contiguous() && !data.is_c_contiguous() => Order::F,
        Order::A | Order::K => Order::C,
        order => order,
    }
}

/// A result for which NumPy makes a new masked array of the changed data and mask, which knows
/// nothing about the old one.
fn renewed(
    a: impl MaskedLike,
    f: impl Fn(&Array) -> engine::Result<Array>,
) -> engine::Result<MaskedArray> {
    let result = a.argument().into_masked_array().both(f)?;
    let mask = result.known_mask().cloned();
    Ok(MaskedArray::from_parts(result.data().clone(), mask))
}

// ---- The functions of NumPy

macro_rules! like_method {
    ($(
        $(#[$doc:meta])*
        $name:ident($($arg:ident: $Trait:ident),*) $signature:literal, $what:literal;
    )*) => {$(
        #[doc = concat!("`np.ma.", stringify!($name), $signature, "`: ", $what, " See [`MaskedArray::",
            stringify!($name), "`].")]
        ///
        $(#[$doc])*
        /// # Errors
        /// As for the method.
        #[track_caller]
        pub fn $name(a: impl MaskedLike $(, $arg: impl $Trait)*) -> Result<MaskedArray> {
            a.argument().into_masked_array().$name($($arg),*)
        }
    )*};
}

like_method! {
    clip(a_min: Limit, a_max: Limit) "(a, a_min, a_max)", "limits the elements.";
    copy() "(a)", "an array that shares its memory with no other one.";
    repeat(repeats: ArrayLike, axis: IntoAxes) "(a, repeats, axis)", "repeats elements.";
    squeeze(axis: IntoAxes) "(a, axis)", "removes axes of length 1.";
    swapaxes(axis1: Integer, axis2: Integer) "(a, axis1, axis2)", "exchanges two axes.";
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
    /// assert_eq!(np::ma::transpose(&m, ())?, [[Some(1), Some(3)], [None, Some(4)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    transpose(axes: IntoAxes) "(a, axes)", "another order of the axes.";
}

/// `np.ma.reshape(a, new_shape, order)`: the elements in another shape. See
/// [`MaskedArray::reshape`].
///
/// # Errors
/// If the number of elements is not the same.
#[track_caller]
pub fn reshape(
    a: impl MaskedLike,
    new_shape: impl IntoShape,
    options: impl Into<Reshape>,
) -> Result<MaskedArray> {
    let a = a.argument().into_masked_array();
    let mut options = options.into();
    options.order = common_order(&a, options.order);
    let shape = &new_shape.into_shape().0[..];
    Ok(a.both(|array| Ok(crate::reshape(array, shape, options.clone())?.into_owned()))?)
}

/// `np.ma.ravel(a, order)`: the elements in one dimension.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([[1, 2], [3, 4]], [[false, true], [false, false]])?;
/// assert_eq!(np::ma::ravel(&m, ())?, [Some(1), None, Some(3), Some(4)]);
/// assert_eq!(np::ma::ravel(&m, np::Order::F)?, [Some(1), Some(3), None, Some(4)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn ravel(a: impl MaskedLike, order: impl Into<Order>) -> Result<MaskedArray> {
    let a = a.argument().into_masked_array();
    let order = common_order(&a, order.into());
    Ok(a.both(|array| Ok(crate::ravel(array, order)?.into_owned()))?)
}

/// `np.ma.expand_dims(a, axis)`: adds axes of length 1, which will be at these places.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::expand_dims(&m, 0)?, [[Some(1), None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If there are not that many axes.
#[track_caller]
pub fn expand_dims(a: impl MaskedLike, axis: impl IntoShape) -> Result<MaskedArray> {
    let axis = &axis.into_shape().0[..];
    let a = a.argument().into_masked_array();
    Ok(a.both(|array| Ok(crate::expand_dims(array, axis)?.into_owned()))?)
}

macro_rules! at_least {
    ($($name:ident $n:literal;)*) => {$(
        #[doc = concat!("`np.ma.", stringify!($name), "(a)`: an array with at least ", $n, ", see \
            [`np::", stringify!($name), "`](crate::", stringify!($name), ").")]
        ///
        /// # Errors
        /// If there is not enough memory.
        #[track_caller]
        pub fn $name(a: impl MaskedLike) -> Result<MaskedArray> {
            Ok(renewed(a, |array| Ok(crate::$name(array).into_owned()))?)
        }
    )*};
}

at_least! {
    atleast_1d "one dimension";
    atleast_2d "two dimensions";
    atleast_3d "three dimensions";
}

/// `np.ma.concatenate(arrays, axis)`: joins arrays along an axis that exists already, which is the
/// first one by default. With `None`, they are flattened.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::concatenate((&m, [3, 4]), ())?, [Some(1), None, Some(3), Some(4)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes differ along other axes, or there is no such axis.
#[track_caller]
pub fn concatenate(arrays: impl MaskedArrayList, options: impl Into<Join>) -> Result<MaskedArray> {
    Ok(concatenated(&arrays.arguments(), &options.into())?)
}

fn concatenated(arrays: &[Argument<'_>], options: &Join) -> engine::Result<MaskedArray> {
    let joined = join(arrays, |arrays| {
        // The dtype is that of the data. The masks have the same one.
        let is_mask = arrays
            .iter()
            .all(|array| array.dtype().kind() == Kind::Bool);
        let options = match is_mask {
            true => Join::new().axis(options.axis.clone()),
            false => options.clone(),
        };
        Ok(crate::concatenate(arrays, options)?)
    })?;
    let mask = joined.known_mask().cloned().map(masks::shrunk);
    Ok(joined.with_mask(mask.transpose()?.flatten()))
}

/// `np.ma.append(a, b, axis)`: joins two arrays along an axis. Without an axis, both are flattened.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::append(&m, 3, ())?, [Some(1), None, Some(3)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes differ along other axes, or there is no such axis.
#[track_caller]
pub fn append(a: impl MaskedLike, b: impl MaskedLike, axis: impl IntoAxes) -> Result<MaskedArray> {
    let axis = axis.into_axes().one(None)?;
    let options = match axis {
        Some(axis) => Join::new().axis(axis),
        None => Join::new().axis(None),
    };
    Ok(concatenated(&[a.argument(), b.argument()], &options)?)
}

/// `np.ma.stack(arrays, axis)`: joins arrays of the same shape along a new axis, which is the first
/// one by default.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::stack((&m, [3, 4]), ())?, [[Some(1), None], [Some(3), Some(4)]]);
/// assert_eq!(np::ma::stack((&m, [3, 4]), 1)?, [[Some(1), Some(3)], [None, Some(4)]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the shapes differ, or there is no such axis.
#[track_caller]
pub fn stack(arrays: impl MaskedArrayList, axis: impl IntoAxes) -> Result<MaskedArray> {
    let options = Join::new().axis(axis);
    let arrays = arrays.arguments();
    Ok(join(&arrays, |arrays| {
        Ok(crate::stack(arrays, options.clone())?)
    })?)
}

macro_rules! stacks {
    ($($(#[$doc:meta])* $name:ident;)*) => {$(
        $(#[$doc])*
        ///
        /// # Errors
        /// If the shapes do not fit together.
        #[track_caller]
        pub fn $name(tup: impl MaskedArrayList) -> Result<MaskedArray> {
            Ok(join(&tup.arguments(), |arrays| Ok(crate::$name(arrays)?))?)
        }
    )*};
}

stacks! {
    /// `np.ma.hstack(tup)`: joins arrays along the second axis, or along the first one if they have
    /// one dimension.
    hstack;
    /// `np.ma.vstack(tup)`: joins arrays along the first axis. Those with one dimension become rows.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_equal([1, 2], 2)?;
    /// assert_eq!(np::ma::vstack((&m, [3, 4]))?, [[Some(1), None], [Some(3), Some(4)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    vstack;
    /// `np.ma.dstack(tup)`: joins arrays along the third axis.
    dstack;
    /// `np.ma.column_stack(tup)`: makes a matrix out of columns, which are arrays with one dimension,
    /// or matrices with several columns.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_equal([1, 2], 2)?;
    /// assert_eq!(np::ma::column_stack((&m, [3, 4]))?, [[Some(1), Some(3)], [None, Some(4)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    column_stack;
}

pub use self::vstack as row_stack;

/// `np.ma.hsplit(ary, indices_or_sections)`: splits an array along the second axis, or the only one,
/// into some number of equal parts, or before some indices.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2, 3, 4], 2)?;
/// let parts = np::ma::hsplit(&m, 2)?;
/// assert_eq!(parts[0], [Some(1), None]);
/// assert_eq!(parts[1], [3, 4]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array has no dimensions, or the parts would not be equal.
#[track_caller]
pub fn hsplit(
    ary: impl MaskedLike,
    indices_or_sections: impl Sequence,
) -> Result<Vec<MaskedArray>> {
    let ary = ary.argument().into_masked_array();
    let sections = indices_or_sections.sequence()?;
    let data = crate::hsplit(ary.data(), &sections)?;
    let data = data.into_iter().map(ArrayView::into_owned);
    let Some(mask) = ary.known_mask() else {
        return Ok(data.map(MaskedArray::from).collect());
    };
    let masks = crate::hsplit(mask, &sections)?;
    let masks = masks.into_iter().map(ArrayView::into_owned);
    let part = |(data, mask)| MaskedArray::from_parts(data, Some(mask));
    Ok(data.zip(masks).map(part).collect())
}

/// `np.ma.resize(x, new_shape)`: a new array with this shape. If it is larger, the elements are
/// repeated as often as necessary.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::masked_equal([1, 2], 2)?;
/// assert_eq!(np::ma::resize(&m, 5)?, [Some(1), None, Some(1), None, Some(1)]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If a dimension is negative, or there is not enough memory.
#[track_caller]
pub fn resize(x: impl MaskedLike, new_shape: impl IntoShape) -> Result<MaskedArray> {
    let shape = &new_shape.into_shape().0[..];
    Ok(renewed(x, |array| Ok(crate::resize(array, shape)?))?)
}

/// `np.ma.diag(v, k)`: the diagonal of a matrix, or a matrix with a diagonal, whose other elements
/// are 0. `k` counts from the main diagonal upwards.
///
/// ```
/// # use rustynumpy as np;
/// let m = np::ma::array([[1, 2], [3, 4]], [[true, false], [false, false]])?;
/// assert_eq!(np::ma::diag(&m, ())?, [None, Some(4)]);
/// assert_eq!(np::ma::diag([Some(1), None], ())?, [[Some(1), Some(0)], [Some(0), None]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the array does not have one or two dimensions.
#[track_caller]
pub fn diag(v: impl MaskedLike, k: impl IntoInteger) -> Result<MaskedArray> {
    let k = k.into_integer().unwrap_or(0);
    let v = v.argument().into_masked_array();
    let diagonal = |array: &Array| Ok(crate::diag(array, k)?.into_owned());
    Ok(match v.ndim() {
        1 => renewed(v, diagonal)?,
        // A part of the array keeps its fill value.
        _ => v.both(diagonal)?,
    })
}

/// `np.ma.diagflat(v, k)`: a matrix with the flattened elements on a diagonal.
///
/// # Errors
/// If there is not enough memory.
#[track_caller]
pub fn diagflat(v: impl MaskedLike, k: impl IntoInteger) -> Result<MaskedArray> {
    let k = k.into_integer().unwrap_or(0);
    Ok(renewed(v, |array| Ok(crate::diagflat(array, k)?))?)
}

/// A matrix with a column for each number in the fields.
fn columns(records: &ArrayView<'_>) -> engine::Result<Vec<Array>> {
    let mut found = Vec::new();
    if let Some(names) = records.dtype().names() {
        for name in names {
            found.extend(columns(&records.field(&name)?)?);
        }
        return Ok(found);
    }
    // Numbers as Python has them.
    let dtype = match records.dtype().kind() {
        Kind::SignedInteger | Kind::UnsignedInteger => crate::int64,
        Kind::Float => crate::float64,
        Kind::Complex => crate::complex128,
        _ => records.dtype(),
    };
    let rows = records.shape()[0];
    let width = records.shape()[1..].iter().product::<usize>();
    let numbers = records.reshape((rows, width))?;
    found.push(numbers.astype(dtype)?);
    Ok(found)
}

/// `np.ma.flatten_structured_array(a)`: an array without fields, with a new last axis for all numbers
/// that an element has.
///
/// ```
/// # use rustynumpy as np;
/// let mut m = np::ma::zeros(2, "i4,(2,)f4")?;
/// m.set_field("f0", [Some(1), None])?;
/// let flat = np::ma::flatten_structured_array(&m)?;
/// assert_eq!(flat, [[Some(1.0), Some(0.0), Some(0.0)], [None, Some(0.0), Some(0.0)]]);
/// # Ok::<(), np::Error>(())
/// ```
///
/// # Errors
/// If the fields have no common dtype.
#[track_caller]
pub fn flatten_structured_array(a: impl MaskedLike) -> Result<MaskedArray> {
    let a = a.argument().into_masked_array();
    let shape = match a.ndim() {
        0 => vec![1],
        _ => a.shape().to_vec(),
    };
    let result = a.both(|array| {
        let flat = crate::concatenate(columns(&array.ravel()?)?, 1)?;
        let shape = [&shape[..], &flat.shape()[1..]].concat();
        Ok(flat.reshape(shape)?.into_owned())
    })?;
    let mask = result.known_mask().cloned();
    Ok(MaskedArray::from_parts(result.data().clone(), mask))
}

// ---- The methods

/// # Other shapes
impl MaskedArray {
    /// `m.reshape(shape)`: the elements in another shape. One dimension may be -1, which stands for
    /// what is left.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_equal([1, 2, 3, 4], 2)?;
    /// assert_eq!(m.reshape((2, -1))?, [[Some(1), None], [Some(3), Some(4)]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the number of elements is not the same.
    #[track_caller]
    pub fn reshape(&self, shape: impl IntoShape) -> Result<MaskedArray> {
        reshape(self, shape, ())
    }

    /// `m.ravel()`: the elements in one dimension.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[doc(alias = "flatten")]
    #[track_caller]
    pub fn ravel(&self) -> Result<MaskedArray> {
        ravel(self, ())
    }

    fn with_view(
        &self,
        f: impl for<'a> Fn(&ArrayView<'a>) -> Result<ArrayView<'a>>,
    ) -> Result<MaskedArray> {
        Ok(self.both(|array| Ok(f(array)?.into_owned()))?)
    }

    /// `m.T`: the array with its axes in reverse order.
    #[doc(alias = "T")]
    pub fn t(&self) -> MaskedArray {
        unwrap(self.both(|array| Ok(array.t().into_owned())))
    }

    /// `m.mT`: the matrices in the last two axes, transposed. The result has the default fill value.
    ///
    /// # Errors
    /// If the array has less than two dimensions.
    #[doc(alias = "mT")]
    #[track_caller]
    pub fn mt(&self) -> Result<MaskedArray> {
        Ok(renewed(self, |array| Ok(array.mt()?.into_owned()))?)
    }

    /// `m.transpose(axes)`: another order of the axes, which is the reverse one by default.
    ///
    /// # Errors
    /// If this is no order of the axes.
    #[track_caller]
    pub fn transpose(&self, axes: impl IntoAxes) -> Result<MaskedArray> {
        let axes = axes.into_axes();
        self.with_view(|array| array.transpose(axes.clone()))
    }

    /// `m.swapaxes(axis1, axis2)`: exchanges two axes.
    ///
    /// # Errors
    /// If there are no such axes.
    #[track_caller]
    pub fn swapaxes(&self, axis1: impl Integer, axis2: impl Integer) -> Result<MaskedArray> {
        let (axis1, axis2) = (axis1.to_isize(), axis2.to_isize());
        self.with_view(|array| array.swapaxes(axis1, axis2))
    }

    /// `m.squeeze(axis)`: removes axes of length 1, by default all of them.
    ///
    /// # Errors
    /// If there is no such axis, or its length is not 1.
    #[track_caller]
    pub fn squeeze(&self, axis: impl IntoAxes) -> Result<MaskedArray> {
        let axis = axis.into_axes();
        self.with_view(|array| array.squeeze(axis.clone()))
    }

    /// `m.repeat(repeats, axis)`: repeats elements, or the parts along an axis. Without an axis, the
    /// array is flattened.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_equal([1, 2], 2)?;
    /// assert_eq!(m.repeat(2, ())?, [Some(1), Some(1), None, None]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If there is no such axis, or `repeats` has another length or negative elements.
    #[track_caller]
    pub fn repeat(&self, repeats: impl ArrayLike, axis: impl IntoAxes) -> Result<MaskedArray> {
        let axis = axis.into_axes();
        Ok(self.both(|array| Ok(array.repeat(&repeats, axis.clone())?))?)
    }

    /// `m.clip(min, max)`: limits the elements. `None` stands for no limit.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let m = np::ma::masked_equal([1, 2, 9], 2)?;
    /// assert_eq!(m.clip(None, 5)?, [Some(1), None, Some(5)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If the limits do not fit to the shape or the dtype.
    #[track_caller]
    pub fn clip(&self, min: impl Limit, max: impl Limit) -> Result<MaskedArray> {
        let data = self.data().clip(min, max)?;
        let mask = match self.known_mask() {
            Some(mask) => Some(mask.reshape(data.shape())?.into_owned()),
            None => None,
        };
        Ok(self.derive(data, mask))
    }

    fn part(&self, data: Result<ArrayView<'_>>) -> Result<MaskedArray> {
        let mask = self.known_mask().cloned();
        Ok(MaskedArray::from_parts(data?.into_owned(), mask))
    }

    /// `m.real`: the real parts.
    ///
    /// # Errors
    /// If the array has fields.
    #[track_caller]
    pub fn real(&self) -> Result<MaskedArray> {
        self.part(self.data().real())
    }

    /// `m.imag`: the imaginary parts, which are 0 if the elements are real.
    ///
    /// # Errors
    /// If the array has fields.
    #[track_caller]
    pub fn imag(&self) -> Result<MaskedArray> {
        self.part(self.data().imag())
    }

    /// `m.conj()`: the complex conjugates.
    ///
    /// # Errors
    /// If the elements are no numbers.
    #[track_caller]
    pub fn conj(&self) -> Result<MaskedArray> {
        let mask = self.known_mask().cloned();
        Ok(self.derive(self.data().conj()?.into_owned(), mask))
    }
}
