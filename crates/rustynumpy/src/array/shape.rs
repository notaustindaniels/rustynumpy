//! Other shapes of an array.

use super::{Array, ArrayView};
use crate::args::{Ellipsis, Integer, IntoAxes, IntoIndex, IntoShape, NewAxis};
use crate::error::Result;
use crate::{IntoDType, Kind, calls};
use rustynumpy_core as engine;
use rustynumpy_core::flags::{CopyMode, Order};

/// # Shapes
///
/// These share the memory of the array, except where it says something else.
impl<'a> ArrayView<'a> {
    /// The same elements in another shape, which has to fit.
    pub(crate) fn reshaped(&self, shape: &[isize]) -> engine::Result<ArrayView<'a>> {
        calls::reshape(self, shape, Order::C, CopyMode::IfNeeded)
    }

    /// `a.reshape(shape)`: the same elements in another shape. One dimension may be -1: it
    /// follows from the number of elements.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::arange(6)?.reshape((2, -1))?;
    /// assert_eq!(a, [[0, 1, 2], [3, 4, 5]]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// This copies the elements if they are not in the right order in memory.
    /// [`np::reshape`](crate::reshape) has more options.
    ///
    /// # Errors
    /// If the number of elements is not that of the shape.
    #[track_caller]
    pub fn reshape(&self, shape: impl IntoShape) -> Result<ArrayView<'a>> {
        Ok(self.reshaped(&shape.into_shape().0)?)
    }

    /// `a.T`: the array with its axes in reverse order.
    #[doc(alias = "T")]
    pub fn t(&self) -> ArrayView<'a> {
        let axes: Vec<isize> = (0..self.ndim() as isize).rev().collect();
        calls::transpose(self, Some(&axes)).expect("these are the axes")
    }

    /// `a.transpose(axes)`: the array with its axes in another order. `()` reverses them.
    ///
    /// # Errors
    /// If these are not the axes of the array, each of them once.
    #[track_caller]
    pub fn transpose(&self, axes: impl IntoAxes) -> Result<ArrayView<'a>> {
        Ok(calls::transpose(self, axes.into_axes().list())?)
    }

    /// `a.mT`: transposes the matrices in the last two axes.
    ///
    /// # Errors
    /// If the array has fewer than two dimensions.
    #[doc(alias = "mT")]
    #[track_caller]
    pub fn mt(&self) -> Result<ArrayView<'a>> {
        Ok(calls::matrix_transpose(self)?)
    }

    /// `a.swapaxes(axis1, axis2)`
    ///
    /// # Errors
    /// If there are no such axes.
    #[track_caller]
    pub fn swapaxes(&self, axis1: impl Integer, axis2: impl Integer) -> Result<ArrayView<'a>> {
        Ok(calls::swap_axes(self, axis1.to_isize(), axis2.to_isize())?)
    }

    /// `a.squeeze(axis)`: without the axes of length 1, or without the given ones.
    ///
    /// # Errors
    /// If one of the given axes has another length than 1.
    #[track_caller]
    pub fn squeeze(&self, axis: impl IntoAxes) -> Result<ArrayView<'a>> {
        Ok(calls::squeeze(self, axis.into_axes().list())?)
    }

    /// `a.ravel()`: all elements in one dimension. This only copies them if they are not in C
    /// order in memory.
    ///
    /// # Errors
    /// If there is not enough memory for a copy.
    #[track_caller]
    pub fn ravel(&self) -> Result<ArrayView<'a>> {
        Ok(calls::ravel(self, Order::C)?)
    }

    /// `a.flatten()`: a copy of all elements in one dimension. [`ravel`](Self::ravel) does the
    /// same without a copy, if possible.
    ///
    /// # Errors
    /// If there is not enough memory.
    #[track_caller]
    pub fn flatten(&self) -> Result<Array> {
        Ok(calls::flatten(self, Order::C)?)
    }

    /// `a.real`: the real parts of complex numbers. Other arrays are returned as they are.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([np::complex128::new(1.0, 2.0), np::complex128::new(3.0, 4.0)]);
    /// assert_eq!(a.real()?, [1.0, 3.0]);
    /// assert_eq!(a.imag()?, [2.0, 4.0]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// This does not fail; [`imag`](Self::imag) can.
    #[track_caller]
    pub fn real(&self) -> Result<ArrayView<'a>> {
        Ok(match self.part_of_complex(0)? {
            Some(part) => part,
            None => self.clone(),
        })
    }

    /// `a.imag`: the imaginary parts of complex numbers. For other arrays these are zeros, which
    /// do not share memory with the array.
    ///
    /// # Errors
    /// If there is not enough memory for the zeros.
    #[track_caller]
    pub fn imag(&self) -> Result<ArrayView<'a>> {
        Ok(match self.part_of_complex(1)? {
            Some(part) => part,
            None => self.zeroed_like()?.0,
        })
    }

    /// `a.conj()`: the complex conjugates. Other numbers stay as they are.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let z = np::array([np::complex128::new(1.0, 2.0)]);
    /// assert_eq!(z.conj()?, [np::complex128::new(1.0, -2.0)]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// # Errors
    /// If these are no numbers.
    #[doc(alias = "conjugate")]
    #[track_caller]
    pub fn conj(&self) -> Result<ArrayView<'a>> {
        match self.dtype().kind() {
            Kind::Complex => Ok(crate::conjugate(self)?.into()),
            kind if kind.is_number() || kind == Kind::Bool => Ok(self.clone()),
            _ => Err(engine::Error::type_("cannot conjugate non-numeric dtype"))?,
        }
    }

    pub(super) fn part_of_complex(&self, part: isize) -> engine::Result<Option<ArrayView<'a>>> {
        let float = match self.raw().dtype.num() {
            engine::TypeNum::COMPLEX64 => crate::float32,
            engine::TypeNum::COMPLEX128 => crate::float64,
            engine::TypeNum::CLongDouble => crate::longdouble,
            _ => return Ok(None),
        };
        let float = match self.raw().dtype.is_swapped() {
            true => float.new_byteorder(crate::Endian::Swapped),
            false => float,
        };
        // Two numbers lie behind each other in each element.
        let pairs = calls::get(self, &(Ellipsis, NewAxis).into_index())?;
        let pairs = calls::view_as(&pairs, &float)?;
        calls::get(&pairs, &(Ellipsis, part).into_index()).map(Some)
    }

    /// `a.view(dtype)`: the bytes of the elements as those of another dtype.
    ///
    /// ```
    /// # use rustynumpy as np;
    /// let a = np::array([1.0f32]);
    /// assert_eq!(a.view_as(np::uint32)?, [0x3f80_0000]);
    /// # Ok::<(), np::Error>(())
    /// ```
    ///
    /// If the elements get another size, the length of the last axis changes, along which they
    /// must be contiguous.
    ///
    /// # Errors
    /// If the size does not fit.
    #[doc(alias = "view")]
    #[track_caller]
    pub fn view_as(&self, dtype: impl IntoDType) -> Result<ArrayView<'a>> {
        let dtype = dtype.into_dtype()?.unwrap_or(crate::float64);
        Ok(calls::view_as(self, &dtype)?)
    }
}
