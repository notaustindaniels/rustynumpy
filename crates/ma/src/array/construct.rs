//! Making masked arrays from data and masks (`MaskedArray.__new__`).

use rustynumpy_core::create::{self, ArrayOpts, Nested};
use rustynumpy_core::{DType, NdArray, Order, Result, bail, umath};

use super::{MASKED, MaArg, MaskedArray, check_fill_value};
use crate::masks::{
    Mask, MaskArg, getmaskarray, is_structured, make_mask_descr, none_like, or_fields_into,
    repeat_for_fields,
};

/// Options of [`MaskedArray::new_with`].
#[derive(Clone, Debug)]
pub struct MaskedArrayOpts {
    /// Which elements are masked: `nomask`, one value for all, or an array of the size of the data.
    pub mask: MaskArg,
    /// Dtype of the data. By default that of `data`.
    pub dtype: Option<DType>,
    /// Copy data and mask. By default they are shared if possible.
    pub copy: bool,
    /// Smallest number of axes; missing ones are put in front.
    pub ndmin: isize,
    /// Fill value, by default that of `data`.
    pub fill_value: Option<MaArg>,
    /// Combine `mask` with the mask of `data`, instead of replacing that.
    pub keep_mask: bool,
    /// Is the mask hard? By default as in `data`.
    pub hard_mask: Option<bool>,
    /// Without `keep_mask`: no mask at all instead of one that is all false. Python's `shrink`.
    pub shrink: bool,
    /// Memory layout, as in [`create::ArrayOpts`].
    pub order: Order,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaskedArrayOpts {
    fn default() -> Self {
        MaskedArrayOpts {
            mask: MaskArg::NoMask,
            dtype: None,
            copy: false,
            ndmin: 0,
            fill_value: None,
            keep_mask: true,
            hard_mask: None,
            shrink: true,
            order: Order::K,
            __more: (),
        }
    }
}

impl MaskedArray {
    /// `np.ma.MaskedArray(data)`: shares the data and the mask of arrays and masked arrays. Masked
    /// values in lists are masked in the array.
    pub fn new(data: impl Into<MaArg>) -> Result<MaskedArray> {
        MaskedArray::new_with(data, &MaskedArrayOpts::default())
    }

    /// `np.ma.MaskedArray(data, mask)`. What `data` has masked itself stays masked.
    pub fn with_mask(data: impl Into<MaArg>, mask: impl Into<MaskArg>) -> Result<MaskedArray> {
        MaskedArray::new_with(data, &MaskedArrayOpts { mask: mask.into(), ..Default::default() })
    }

    /// `np.ma.MaskedArray(data, mask, dtype, copy, ...)`
    ///
    /// ```
    /// use rustynumpy_core::{DType, NdArray};
    /// use rustynumpy_ma::{MaskedArray, array::MaskedArrayOpts};
    /// let opts = MaskedArrayOpts {
    ///     mask: [0, 1, 0].into(),
    ///     dtype: Some(DType::F32),
    ///     fill_value: Some((-1.0).into()),
    ///     ..Default::default()
    /// };
    /// let x = MaskedArray::new_with([1, 2, 3], &opts)?;
    /// assert_eq!(x.filled_default()?.to_vec::<f32>()?, [1.0, -1.0, 3.0]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn new_with(data: impl Into<MaArg>, opts: &MaskedArrayOpts) -> Result<MaskedArray> {
        let data = data.into();
        let mut copy = opts.copy;
        let array_opts = ArrayOpts {
            dtype: opts.dtype.clone(),
            copy: copy.then_some(true),
            order: opts.order,
            ndmin: opts.ndmin,
            ..Default::default()
        };
        let source = data.as_masked_array();
        let mut out = match &source {
            Some(a) => {
                let like = match &opts.dtype {
                    Some(dtype) => &a.with_fill_value_for(dtype)?,
                    None => a,
                };
                let new = create::array_with(&a.data, &array_opts)?;
                copy |= new.shape() != a.shape();
                let mut out = MaskedArray::finalize(new, like)?;
                if is_structured(out.dtype()) {
                    out.mask_array()?;
                }
                out
            }
            None => MaskedArray::from_ndarray(data.to_ndarray_with(&array_opts)?)?,
        };
        if matches!(opts.mask, MaskArg::NoMask) {
            if !opts.keep_mask {
                let shrink = opts.shrink;
                out.mask = if shrink { Mask::NoMask } else { none_like(&out.data)?.into() };
            } else if let Some(items) = data.as_list() {
                if let Some(mask) = mask_of_list(items, out.dtype())? {
                    out.mask = mask.into();
                    out.shared_mask = false;
                }
            } else if !matches!(data, MaArg::Nested(Nested::List(_) | Nested::Tuple(_))) {
                out.shared_mask = !copy;
                if copy {
                    out.mask = out.mask.map(|m| m.copy())?;
                }
            }
        } else {
            // `None` is false like every other object without elements.
            let mask = if opts.mask.is_none() { &MaskArg::All(false) } else { &opts.mask };
            out.add_mask(mask, copy, opts.keep_mask)?;
        }
        let source = source.as_ref();
        let fill_value = opts.fill_value.clone().filter(|v| !v.is_none());
        let inherited = || source.and_then(|a| a.fill_value.get()).map(MaArg::from);
        if let Some(value) = fill_value.or_else(inherited) {
            let value = check_fill_value(Some(&value), out.dtype())?;
            out.set_raw_fill_value(Some(value));
        }
        out.hard_mask =
            opts.hard_mask.unwrap_or_else(|| source.is_some_and(|source| source.hard_mask));
        Ok(out)
    }

    /// Apply the argument `mask` of the constructor.
    fn add_mask(&mut self, mask: &MaskArg, mut copy: bool, keep_mask: bool) -> Result<()> {
        let dtype = make_mask_descr(self.dtype())?;
        let mut mask = match mask {
            MaskArg::All(value) if dtype.num().is_bool() => {
                if *value {
                    create::ones(self.shape(), &dtype)?
                } else {
                    create::zeros(self.shape(), &dtype)?
                }
            }
            mask => {
                let copy = copy.then_some(true);
                let opts = ArrayOpts { dtype: Some(dtype.clone()), copy, ..Default::default() };
                match mask.to_ndarray_with(&opts) {
                    Err(e) if e.is_type_error() => {
                        repeat_for_fields(mask.to_nested(&dtype)?, &dtype)?
                    }
                    mask => mask?,
                }
            }
        };
        if mask.shape() != self.shape() {
            let (size, mask_size) = (self.size(), mask.size());
            mask = if mask_size == 1 {
                create::resize(&mask, self.shape())?
            } else if mask_size == size {
                mask.reshape(self.shape())?
            } else {
                bail!(
                    Mask,
                    "Mask and data not compatible: data size is {size}, mask size is {mask_size}."
                );
            };
            copy = true;
        }
        match &self.mask {
            Mask::Array(current) if keep_mask => {
                if is_structured(self.dtype()) {
                    or_fields_into(current, &mask)?;
                } else {
                    let both = umath::logical_or(&mask, current)?;
                    // The scalar `False`, which a ufunc returns here, is `nomask`.
                    let none = both.ndim() == 0 && !both.item::<bool>()?;
                    self.mask = if none { Mask::NoMask } else { both.into() };
                }
                self.shared_mask = false;
            }
            _ => {
                self.mask = mask.into();
                self.shared_mask = !copy;
            }
        }
        Ok(())
    }
}

/// The mask of an array made from a list with masked arrays in it, if something is masked. Only
/// the items of the list itself count, not those of lists inside of it.
fn mask_of_list(items: &[MaArg], dtype: &DType) -> Result<Option<NdArray>> {
    let masks = || -> Result<NdArray> {
        let mut masks = Vec::with_capacity(items.len());
        let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ..Default::default() };
        for item in items {
            let mask = match item.as_masked_array() {
                Some(a) if a.dtype() == dtype => getmaskarray(a)?,
                Some(a) => {
                    let like = a.with_fill_value_for(dtype)?;
                    getmaskarray(MaskedArray::finalize(a.data.astype(dtype)?, &like)?)?
                }
                None => none_like(&item.to_ndarray_with(&opts)?)?,
            };
            masks.push(Nested::Array(mask));
        }
        let opts = ArrayOpts { dtype: Some(make_mask_descr(dtype)?), ..Default::default() };
        create::array_with(Nested::List(masks), &opts)
    };
    let mask = match masks() {
        Ok(mask) => mask,
        Err(e) if e.is_type_error() || e.is_value_error() => return Ok(None),
        Err(e) => return Err(e),
    };
    // A mask with fields is not used.
    let used = mask.dtype().num().is_bool() && mask.any(None)?.item::<bool>()?;
    Ok(used.then_some(mask))
}

/// `np.ma.masked_array(data)`, another name for [`MaskedArray::new`].
pub fn masked_array(data: impl Into<MaArg>) -> Result<MaskedArray> {
    MaskedArray::new(data)
}

/// `np.ma.masked_array(data, mask, ...)`, another name for [`MaskedArray::new_with`].
pub fn masked_array_with(data: impl Into<MaArg>, opts: &MaskedArrayOpts) -> Result<MaskedArray> {
    MaskedArray::new_with(data, opts)
}

/// Options of [`array_with`]: those of [`MaskedArrayOpts`] with another default for `hard_mask`.
#[derive(Clone, Debug)]
pub struct MaArrayOpts {
    /// See [`MaskedArrayOpts::dtype`].
    pub dtype: Option<DType>,
    /// See [`MaskedArrayOpts::copy`].
    pub copy: bool,
    /// See [`MaskedArrayOpts::order`].
    pub order: Order,
    /// See [`MaskedArrayOpts::mask`].
    pub mask: MaskArg,
    /// See [`MaskedArrayOpts::fill_value`].
    pub fill_value: Option<MaArg>,
    /// See [`MaskedArrayOpts::keep_mask`].
    pub keep_mask: bool,
    /// Is the mask hard? `None` means as in `data`, but the default is `Some(false)`.
    pub hard_mask: Option<bool>,
    /// See [`MaskedArrayOpts::shrink`].
    pub shrink: bool,
    /// See [`MaskedArrayOpts::ndmin`].
    pub ndmin: isize,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaArrayOpts {
    fn default() -> Self {
        MaArrayOpts {
            dtype: None,
            copy: false,
            order: Order::K,
            mask: MaskArg::NoMask,
            fill_value: None,
            keep_mask: true,
            hard_mask: Some(false),
            shrink: true,
            ndmin: 0,
            __more: (),
        }
    }
}

/// `np.ma.array(data)`: like [`MaskedArray::new`], but the mask of the result is always soft.
pub fn array(data: impl Into<MaArg>) -> Result<MaskedArray> {
    array_with(data, &MaArrayOpts::default())
}

/// `np.ma.array(data, dtype, copy, order, mask, ...)`
pub fn array_with(data: impl Into<MaArg>, opts: &MaArrayOpts) -> Result<MaskedArray> {
    let opts = opts.clone();
    MaskedArray::new_with(
        data,
        &MaskedArrayOpts {
            mask: opts.mask,
            dtype: opts.dtype,
            copy: opts.copy,
            ndmin: opts.ndmin,
            fill_value: opts.fill_value,
            keep_mask: opts.keep_mask,
            hard_mask: opts.hard_mask,
            shrink: opts.shrink,
            order: opts.order,
            __more: (),
        },
    )
}

/// `np.ma.asarray(a)`: a masked array in C order. Data and mask are shared if possible.
pub fn asarray(a: impl Into<MaArg>) -> Result<MaskedArray> {
    asarray_with(a, None, Order::C)
}

/// `np.ma.asarray(a, dtype, order)`
pub fn asarray_with(
    a: impl Into<MaArg>,
    dtype: Option<&DType>,
    order: Order,
) -> Result<MaskedArray> {
    let opts = MaskedArrayOpts { dtype: dtype.cloned(), order, ..Default::default() };
    MaskedArray::new_with(a, &opts)
}

/// `np.ma.asanyarray(a)`: a masked array comes back as it is, everything else becomes one. The
/// constant [`MASKED`] is an array here, where Python gives the constant itself.
pub fn asanyarray(a: impl Into<MaArg>) -> Result<MaskedArray> {
    asanyarray_with(a, None, Order::K)
}

/// `np.ma.asanyarray(a, dtype, order)`: a masked array comes back as it is if it has the dtype
/// and the memory layout already.
pub fn asanyarray_with(
    a: impl Into<MaArg>,
    dtype: Option<&DType>,
    order: Order,
) -> Result<MaskedArray> {
    let a = a.into();
    if let Some(a) = a.as_masked_array()
        && dtype.is_none_or(|dtype| dtype == a.dtype())
        && match order {
            Order::A | Order::K => true,
            Order::C => a.data.flags().carray()?,
            Order::F => a.data.is_f_contiguous(),
        }
    {
        return Ok(a);
    }
    asarray_with(a, dtype, order)
}

/// `np.ma.copy(a)`: a copy of data and mask in C order.
pub fn copy(a: impl Into<MaArg>) -> Result<MaskedArray> {
    match a.into() {
        MaArg::Masked => Ok(MASKED.to_array()),
        a => asanyarray(a)?.copy(),
    }
}

/// `np.ma.getdata(a)`: the data of a masked array without the mask, and an array of anything else.
/// The memory is shared if possible.
pub fn getdata(a: impl Into<MaArg>) -> Result<NdArray> {
    a.into().to_ndarray()
}
