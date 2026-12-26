//! Sorting (`MaskedArray.sort` and its neighbours in `ma/core.py`).

use rustynumpy_core::create::IntoArray;
use rustynumpy_core::manip::take_along_axis;
use rustynumpy_core::sorting::{PartitionOpts, SortKind, SortOpts};
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{Axis, Index, NdArray, Result, bail, create};

use super::args::data_of;
use super::extrema::filled_or_default;
use crate::array::{maximum_fill_value, minimum_fill_value};
use crate::masks::Mask;
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`sort_with`] and [`argsort_with`].
#[derive(Clone, Debug)]
pub struct MaSortOpts {
    pub kind: Option<SortKind>,
    /// Names of the fields of a structured array in the order in which they are compared.
    pub order: Option<Vec<String>>,
    /// Masked elements come last, otherwise first. More precisely, they take the place of the
    /// largest or smallest value of the dtype: the result mixes them with unmasked elements that
    /// have this value.
    pub endwith: bool,
    /// The value that masked elements stand for, in place of the one that `endwith` chooses.
    pub fill_value: Option<MaArg>,
    /// Only for plain arrays: see [`SortOpts::stable`]. `Some(true)` is an error for masked arrays.
    pub stable: Option<bool>,
    /// Only for plain arrays: see [`SortOpts::descending`]. `Some(true)` is an error for masked
    /// arrays.
    pub descending: Option<bool>,
    #[doc(hidden)]
    pub __more: (),
}

impl Default for MaSortOpts {
    fn default() -> Self {
        MaSortOpts {
            kind: None,
            order: None,
            endwith: true,
            fill_value: None,
            stable: None,
            descending: None,
            __more: (),
        }
    }
}

impl MaSortOpts {
    /// Only the options that masked arrays know.
    fn plain(&self) -> Result<SortOpts> {
        if self.stable == Some(true) {
            bail!(Value, "`stable` parameter is not supported for masked arrays.");
        }
        if self.descending == Some(true) {
            bail!(Value, "`descending` parameter is not supported for masked arrays.");
        }
        Ok(SortOpts { kind: self.kind, order: self.order.clone(), ..Default::default() })
    }

    fn all(&self) -> SortOpts {
        SortOpts {
            kind: self.kind,
            order: self.order.clone(),
            stable: self.stable,
            descending: self.descending,
            ..Default::default()
        }
    }
}

/// The axis that `argsort` uses in NumPy if none is given: the last one, or all with a warning if
/// there are several.
pub fn default_argsort_axis(a: impl Into<MaArg>) -> Result<Axis> {
    if data_of(&a.into())?.ndim() <= 1 {
        return Ok(Axis::One(-1));
    }
    warnings::warn(
        Category::MaskedArrayFuture,
        "In the future the default for argsort will be axis=-1, not the current None, to match its \
         documentation and np.argsort. Explicitly pass -1 or None to silence this warning.",
    )?;
    Ok(Axis::None)
}

impl MaskedArray {
    /// Sort the array itself along `axis`, -1 by default in NumPy. Masked elements come last.
    ///
    /// Without a mask, any axis but `None` is possible. With one, the elements move together with
    /// their masks, and a [hard](MaskedArray::harden_mask) mask protects what is below it. A mask
    /// that is shared with other arrays changes there, too.
    ///
    /// ```
    /// use rustynumpy_ma::MaskedArray;
    /// let mut x = MaskedArray::with_mask([3, 1, 2], [false, true, false])?;
    /// x.sort(-1)?;
    /// assert_eq!(x.filled(-1)?.to_vec::<i64>()?, [2, 3, -1]);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn sort(&mut self, axis: impl Into<Axis>) -> Result<()> {
        self.sort_with(axis, &MaSortOpts::default())
    }
    /// `x.sort(axis, kind, order, endwith, fill_value)`
    pub fn sort_with(&mut self, axis: impl Into<Axis>, opts: &MaSortOpts) -> Result<()> {
        let (axis, plain) = (axis.into(), opts.plain()?);
        let Mask::Array(mask) = self.mask() else {
            if matches!(axis, Axis::None) {
                bail!(Type, "'NoneType' object cannot be interpreted as an integer");
            }
            return self.data().sort_with(axis, &plain);
        };
        let positions = self.argsort_with(axis.clone(), opts)?;
        if matches!(axis, Axis::None) {
            bail!(Value, "`indices` and `arr` must have the same number of dimensions");
        }
        let data = take_along_axis(self.data(), &positions, axis.clone())?;
        let mask = take_along_axis(mask, &positions, axis)?;
        let sorted = MaskedArray::wrap(data, mask.into(), self)?;
        self.set_index(&[Index::Ellipsis], sorted)
    }

    /// The positions of the elements in sorted order along `axis`; `None` stands for the flattened
    /// array. Masked elements come last. See [`default_argsort_axis`] for a call without an
    /// axis.
    pub fn argsort(&self, axis: impl Into<Axis>) -> Result<NdArray> {
        self.argsort_with(axis, &MaSortOpts::default())
    }
    /// `x.argsort(axis, kind, order, endwith, fill_value)`
    pub fn argsort_with(&self, axis: impl Into<Axis>, opts: &MaSortOpts) -> Result<NdArray> {
        let plain = opts.plain()?;
        let filler = match &opts.fill_value {
            Some(value) => Some(value.clone()),
            None if opts.endwith && self.dtype().num().is_float() => Some(f64::NAN.into()),
            None if opts.endwith => minimum_fill_value(self)?.map(MaArg::from),
            None => maximum_fill_value(self)?.map(MaArg::from),
        };
        filled_or_default(self, filler)?.argsort_with(axis, &plain)
    }

    /// Put the elements at positions `kth` where sorting would, smaller ones before them and larger
    /// ones after them. This ignores the mask, with a warning, and leaves it as it is.
    pub fn partition(&mut self, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<()> {
        self.partition_with(kth, axis, &PartitionOpts::default())
    }
    /// `x.partition(kth, axis, kind, order)`
    pub fn partition_with(
        &mut self,
        kth: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &PartitionOpts,
    ) -> Result<()> {
        warn_ignored("partition")?;
        self.data().partition_with(kth, axis, opts)
    }

    /// The positions of the elements after [`partition`](MaskedArray::partition), as an array with
    /// the attributes of this one, and with its mask if the shape allows it.
    pub fn argpartition(&self, kth: impl IntoArray, axis: impl Into<Axis>) -> Result<MaskedArray> {
        self.argpartition_with(kth, axis, &PartitionOpts::default())
    }
    /// `x.argpartition(kth, axis, kind, order)`
    pub fn argpartition_with(
        &self,
        kth: impl IntoArray,
        axis: impl Into<Axis>,
        opts: &PartitionOpts,
    ) -> Result<MaskedArray> {
        warn_ignored("argpartition")?;
        MaskedArray::finalize(self.data().argpartition_with(kth, axis, opts)?, self)
    }
}

fn warn_ignored(name: &str) -> Result<()> {
    let message = format!("Warning: '{name}' will ignore the 'mask' of the MaskedArray.");
    warnings::warn(Category::User, &message)
}

/// A sorted copy: see [`MaskedArray::sort`]. `None` stands for the flattened array. Anything but a
/// masked array gives a plain array.
pub fn sort(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
    sort_with(a, axis, &MaSortOpts::default())
}
/// `np.ma.sort(a, axis, kind, order, endwith, fill_value, stable=stable, descending=descending)`
pub fn sort_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaSortOpts,
) -> Result<MaskedValue> {
    let (a, axis) = (a.into(), axis.into());
    let flat = matches!(axis, Axis::None);
    let axis = if flat { Axis::One(0) } else { axis };
    let Some(x) = a.as_masked_array() else {
        let mut data = create::array(&data_of(&a)?)?;
        if flat {
            data = data.flatten()?;
        }
        data.sort_with(axis, &opts.all())?;
        return Ok(MaskedValue::Value(data));
    };
    let mut x = MaskedArray::finalize(x.data().copy_order(rustynumpy_core::Order::K)?, &x)?;
    if flat {
        x = x.flatten()?;
    }
    x.sort_with(axis, opts)?;
    Ok(x.into())
}

/// The positions of the elements in sorted order: see [`MaskedArray::argsort`].
pub fn argsort(a: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<NdArray> {
    argsort_with(a, axis, &MaSortOpts::default())
}
/// `np.ma.argsort(a, axis, kind, order, endwith, fill_value, stable=stable,
/// descending=descending)`
pub fn argsort_with(
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaSortOpts,
) -> Result<NdArray> {
    let a = a.into();
    match a.as_masked_array() {
        Some(x) => x.argsort_with(axis, opts),
        None => data_of(&a)?.argsort_with(axis, &opts.all()),
    }
}
