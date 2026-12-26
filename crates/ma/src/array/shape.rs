//! Shape, dtype, copies and counting: methods that treat data and mask alike (`ma/core.py`).

use rustynumpy_core::args::{Casting, IntoNewShape, NewShape, normalize_axis_tuple};
use rustynumpy_core::array::{AstypeOpts, ReshapeOpts};
use rustynumpy_core::create::{self, IntoArray};
use rustynumpy_core::dtype::IntoDType;
use rustynumpy_core::index::funcs::DiagonalOpts;
use rustynumpy_core::reductions::SumOpts;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, DType, Error, NdArray, Order, Result, bail, umath};

use super::{MaArg, MaskedArray};
use crate::masks::{Mask, make_mask_descr};

/// Options of [`MaskedArray::view_with`].
#[derive(Clone, Debug, Default)]
pub struct MaViewOpts {
    /// Dtype to read the bytes of the data with. The mask gets the shape and the dtype that belong
    /// to it, for which it must have as many elements as before.
    pub dtype: Option<DType>,
    /// Another fill value for the view. NumPy ignores it if the array does not have a fill value
    /// yet, that is, if nobody has set it or asked for it.
    pub fill_value: Option<MaArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// Options of [`MaskedArray::count_with`].
#[derive(Clone, Debug, Default)]
pub struct MaCountOpts {
    /// Keep the axes in the result, with length 1.
    pub keepdims: bool,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskedArray {
    /// A new masked array with the same data, mask and flags (`x.view()`), and with a copy of the
    /// fill value.
    pub fn view(&self) -> Result<MaskedArray> {
        MaskedArray::finalize(self.data.view(), self)
    }

    /// `x.view(dtype, fill_value=fill_value)`. A view with another dtype starts with the default
    /// fill value.
    pub fn view_with(&self, opts: &MaViewOpts) -> Result<MaskedArray> {
        let mut out = self.view()?;
        if let Some(dtype) = &opts.dtype {
            out.set_dtype_unwarned(dtype)?;
        }
        if out.raw_fill_value().is_some() {
            if let Some(value) = opts.fill_value.as_ref().filter(|v| !v.is_none()) {
                out.set_fill_value(value)?;
            } else if opts.dtype.is_some() {
                out.set_raw_fill_value(None);
            }
        }
        Ok(out)
    }

    /// `x.dtype = dtype`, which NumPy has deprecated: use [`view_with`](MaskedArray::view_with).
    pub fn set_dtype(&mut self, dtype: impl IntoDType) -> Result<()> {
        warnings::warn(
            Category::Deprecation,
            "Setting the dtype on a MaskedArray has been deprecated in NumPy 2.5.\nInstead of \
             changing the dtype on an array x, create a new array with x.view(new_dtype)",
        )?;
        self.set_dtype_unwarned(dtype)
    }

    /// [`set_dtype`](MaskedArray::set_dtype) without the warning (`x._set_dtype(dtype)`). The fill
    /// value stays as it is.
    pub fn set_dtype_unwarned(&mut self, dtype: impl IntoDType) -> Result<()> {
        let dtype = dtype.into_dtype()?;
        self.data.set_dtype_unwarned(dtype.clone())?;
        if let Mask::Array(m) = &self.mask {
            self.mask = m.view_dtype(make_mask_descr(&dtype)?)?.into();
            self.mask = self.mask.map(|m| m.reshape(self.data.shape()))?;
        }
        Ok(())
    }

    /// `x.shape = shape`: the shape of data and mask in place.
    pub fn set_shape(&mut self, shape: impl IntoNewShape) -> Result<()> {
        self.data.set_shape(shape)?;
        self.mask = self.mask.map(|m| m.reshape(self.data.shape()))?;
        Ok(())
    }

    /// A copy with new data, a new mask and the same fill value, in C order.
    pub fn copy(&self) -> Result<MaskedArray> {
        self.copy_order(Order::C)
    }
    /// `x.copy(order)`
    pub fn copy_order(&self, order: Order) -> Result<MaskedArray> {
        self.map(|a| a.copy_order(order))
    }

    /// The array with its elements converted to another dtype. The fill value is converted too; if
    /// that is impossible, the new array has the default.
    pub fn astype(&self, dtype: impl IntoDType) -> Result<MaskedArray> {
        self.astype_with(dtype, &AstypeOpts::default())
    }
    /// `x.astype(dtype, order, casting, copy=copy)`
    pub fn astype_with(&self, dtype: impl IntoDType, opts: &AstypeOpts) -> Result<MaskedArray> {
        let dtype = dtype.into_dtype()?;
        let like = match opts.casting {
            Casting::Unsafe => self.with_fill_value_for(&dtype)?,
            _ => self.clone(),
        };
        let data = self.data.astype_with(dtype, opts)?;
        if !opts.copy && data.data_ptr() == self.data.data_ptr() && data.dtype() == self.dtype() {
            return Ok(self.clone());
        }
        MaskedArray::finalize(data, &like)
    }

    /// Data and mask with another shape, as views if possible.
    pub fn reshape(&self, shape: impl IntoNewShape) -> Result<MaskedArray> {
        self.reshape_with(shape, &ReshapeOpts::default())
    }
    /// `x.reshape(shape, order=order)`
    pub fn reshape_order(&self, shape: impl IntoNewShape, order: Order) -> Result<MaskedArray> {
        self.reshape_with(shape, &ReshapeOpts { order, ..Default::default() })
    }
    /// `x.reshape(shape, order=order, copy=copy)`
    pub fn reshape_with(
        &self,
        shape: impl IntoNewShape,
        opts: &ReshapeOpts,
    ) -> Result<MaskedArray> {
        let shape: NewShape = shape.into_new_shape();
        self.map(|a| a.reshape_with(shape.clone(), opts))
    }

    /// One axis with all elements in C order, as a view if possible.
    pub fn ravel(&self) -> Result<MaskedArray> {
        self.ravel_order(Order::C)
    }
    /// `x.ravel(order)`. `A` and `K` both mean Fortran order if the data is contiguous in this order
    /// only, and C order otherwise, so that data and mask go together.
    pub fn ravel_order(&self, order: Order) -> Result<MaskedArray> {
        let order = match order {
            Order::A | Order::K if self.data.flags().fnc() => Order::F,
            Order::A | Order::K => Order::C,
            order => order,
        };
        let mut out = MaskedArray::from_ndarray(self.data.ravel_order(order)?)?;
        out.update_from(self)?;
        out.mask = self.mask.map(|m| m.ravel_order(order)?.reshape(out.data.shape()))?;
        Ok(out)
    }

    /// Always a `ValueError`: the data belongs to another array. Use the function `resize` of
    /// `numpy.ma` instead.
    pub fn resize(&mut self, _shape: impl IntoNewShape) -> Result<()> {
        bail!(
            Value,
            "A masked array does not own its data and therefore cannot be resized.\n\
             Use the numpy.ma.resize function instead."
        )
    }

    /// A view with the axes reversed (`x.T`).
    pub fn t(&self) -> Result<MaskedArray> {
        self.map(|a| Ok(a.t()))
    }
    /// A view with the axes in another order.
    pub fn transpose(&self, axes: impl Into<Axis>) -> Result<MaskedArray> {
        let axes = axes.into();
        self.map(|a| a.transpose(axes.clone()))
    }
    /// The last two axes exchanged (`x.mT`). In contrast to [`transpose`](MaskedArray::transpose),
    /// the result has the default fill value and a soft mask.
    pub fn m_t(&self) -> Result<MaskedArray> {
        if self.ndim() < 2 {
            bail!(Value, "matrix transpose with ndim < 2 is undefined");
        }
        match &self.mask {
            Mask::NoMask => MaskedArray::new(self.data.m_t()?),
            Mask::Array(m) => MaskedArray::with_mask(self.data.m_t()?, m.m_t()?),
        }
    }
    /// A view with two axes exchanged.
    pub fn swapaxes(&self, axis1: isize, axis2: isize) -> Result<MaskedArray> {
        self.map(|a| a.swapaxes(axis1, axis2))
    }
    /// A view without axes of length 1: all, or the given ones.
    pub fn squeeze(&self, axis: impl Into<Axis>) -> Result<MaskedArray> {
        let axis = axis.into();
        self.map(|a| a.squeeze(axis.clone()))
    }
    /// A copy with one axis, in C order.
    pub fn flatten(&self) -> Result<MaskedArray> {
        self.flatten_order(Order::C)
    }
    /// `x.flatten(order)`
    pub fn flatten_order(&self, order: Order) -> Result<MaskedArray> {
        self.map(|a| a.flatten_order(order))
    }
    /// Every element repeated, along `axis` or in the flattened array.
    pub fn repeat(&self, repeats: impl IntoArray, axis: impl Into<Axis>) -> Result<MaskedArray> {
        let (repeats, axis) = (repeats.into_nested(), axis.into());
        self.map(|a| a.repeat(repeats.clone(), axis.clone()))
    }
    /// The main diagonal of the first two axes, as a view.
    pub fn diagonal(&self) -> Result<MaskedArray> {
        self.diagonal_with(&DiagonalOpts::default())
    }
    /// `x.diagonal(offset, axis1, axis2)`
    pub fn diagonal_with(&self, opts: &DiagonalOpts) -> Result<MaskedArray> {
        self.map(|a| a.diagonal_with(opts))
    }

    /// The elements that are not masked, in C order, as a plain array with one axis.
    pub fn compressed(&self) -> Result<NdArray> {
        let data = self.data.ravel()?;
        match &self.mask {
            Mask::NoMask => Ok(data),
            Mask::Array(m) => data.compress(umath::logical_not(m.ravel()?)?, None),
        }
    }

    /// The number of elements along `axis` that are not masked, as `int64`. `None` counts all.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let x = MaskedArray::with_mask([[1, 2], [3, 4]], [[true, false], [true, true]])?;
    /// assert_eq!(x.count(None)?.item::<i64>()?, 1);
    /// assert_eq!(x.count(0)?.to_vec::<i64>()?, [0, 1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn count(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.count_with(axis, &MaCountOpts::default())
    }
    /// `x.count(axis, keepdims)`. Structured masks are a `TypeError`.
    pub fn count_with(&self, axis: impl Into<Axis>, opts: &MaCountOpts) -> Result<NdArray> {
        let axis = axis.into();
        if let Mask::Array(m) = &self.mask {
            let sum = SumOpts {
                dtype: Some(DType::INTP.to_type_arg()),
                keepdims: opts.keepdims,
                ..Default::default()
            };
            return umath::invert(m)?.sum_with(axis, &sum);
        }
        let count = |n: usize| NdArray::from_elem(n as i64);
        let axes = match (axis, self.ndim()) {
            (Axis::None | Axis::One(0), 0) => return Ok(count(1)),
            (Axis::One(axis), 0) => return Err(Error::axis(axis, 0, None)),
            (Axis::Many(axes), 0) => {
                let axes: Vec<String> = axes.iter().map(ToString::to_string).collect();
                let comma = if axes.len() == 1 { "," } else { "" };
                bail!(
                    Axis,
                    "axis ({}{comma}) is out of bounds for array of dimension 0",
                    axes.join(", ")
                )
            }
            (Axis::None, ndim) => {
                let ndim = if opts.keepdims { ndim } else { 0 };
                return count(self.size()).reshape(&NewShape::from_elem(1, ndim)[..]);
            }
            (Axis::One(axis), ndim) => normalize_axis_tuple(&[axis], ndim, None, false)?,
            (Axis::Many(axes), ndim) => normalize_axis_tuple(&axes, ndim, None, false)?,
        };
        let mut shape = Vec::new();
        let mut items = 1;
        for (i, &n) in self.shape().iter().enumerate() {
            if axes.contains(&i) {
                items *= n;
                if opts.keepdims {
                    shape.push(1);
                }
            } else {
                shape.push(n);
            }
        }
        create::full(&shape[..], items as i64)
    }
}
