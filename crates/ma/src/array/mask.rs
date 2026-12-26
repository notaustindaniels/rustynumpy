//! The attributes of a masked array that concern its mask (`ma/core.py`).

use rustynumpy_core::create::{self, ArrayOpts, IntoArray, Nested};
use rustynumpy_core::{NdArray, Operand, Result, TypeNum, bail, ufuncs};

use super::{MaArg, MaskedArray};
use crate::masks::{
    Mask, MaskArg, all_fields, assign_flat, field_names, is_structured, or_into, repeat_for_fields,
};

impl MaskedArray {
    /// The mask (`x.mask`). It shares its memory with the array: writing to the elements masks and
    /// unmasks.
    pub fn mask(&self) -> &Mask {
        &self.mask
    }

    /// The mask as an array, all false if there is none (`np.ma.getmaskarray(x)`).
    pub fn full_mask(&self) -> Result<NdArray> {
        self.mask.to_array(self)
    }

    /// `x.mask = mask`, also known as `x.__setmask__(mask)`
    ///
    /// The elements of the mask change in place, which other arrays see that share it. Only an
    /// array without a mask gets a new one. One value stands for all elements,
    /// [`MASKED`](super::MASKED) for `true`, and too few values are repeated. If the mask is
    /// [hard](MaskedArray::harden_mask), elements can be masked but not unmasked.
    ///
    /// ```
    /// use rustynumpy_ma::{MASKED, MaskedArray};
    /// let mut x = MaskedArray::new([1.0, 2.0, 3.0])?;
    /// x.set_mask([false, true, false])?;
    /// assert_eq!(x.count(None)?.item::<i64>()?, 2);
    /// x.set_mask(MASKED)?;
    /// assert_eq!(x.count(None)?.item::<i64>()?, 0);
    /// # Ok::<(), rustynumpy_core::Error>(())
    /// ```
    pub fn set_mask(&mut self, mask: impl Into<MaskArg>) -> Result<()> {
        let mut mask = mask.into();
        if matches!(mask, MaskArg::Like(MaArg::Masked)) {
            mask = MaskArg::All(true);
        }
        if self.mask.is_nomask() && matches!(mask, MaskArg::NoMask) {
            return Ok(());
        }
        let hard = self.hard_mask;
        let current = self.mask_array()?.clone();
        if mask.is_none() {
            if hard && !is_structured(self.dtype()) {
                bail!(
                    UFuncOutputCasting,
                    "Cannot cast ufunc 'bitwise_or' output from dtype('O') to dtype('bool') with \
                     casting rule 'same_kind'"
                );
            }
            mask = MaskArg::All(false);
        }
        if is_structured(self.dtype()) {
            let mask = self.structured_mask(&mask, &current)?;
            if !hard {
                return assign_flat(&current, &mask);
            }
            for name in field_names(self.dtype()) {
                or_into(&current.field_view(&name)?, &mask.field_view(&name)?)?;
            }
            return Ok(());
        }
        if hard {
            let mask: Operand = match &mask {
                MaskArg::NoMask => false.into(),
                MaskArg::All(value) => (*value).into(),
                MaskArg::Like(m) => m.to_operand()?,
            };
            return ufuncs::BITWISE_OR.call_into([(&current).into(), mask], &current);
        }
        let dtype = Some(current.dtype().clone());
        let opts = ArrayOpts { dtype, copy: None, ..Default::default() };
        let is_scalar = match &mask {
            MaskArg::NoMask | MaskArg::All(_) => true,
            MaskArg::Like(MaArg::Nested(Nested::Scalars(a) | Nested::Values(a))) => a.ndim() == 0,
            MaskArg::Like(MaArg::Nested(Nested::Int(_))) => true,
            MaskArg::Like(_) => false,
        };
        let mask = mask.to_ndarray_with(&opts)?;
        // The two ways to write have different errors for a read-only mask.
        if is_scalar { current.assign(&mask) } else { assign_flat(&current, &mask) }
    }

    /// A mask for data with fields in the dtype of `current`: values without fields count for all
    /// fields.
    fn structured_mask(&self, mask: &MaskArg, current: &NdArray) -> Result<NdArray> {
        let dtype = current.dtype();
        let mask = mask.to_ndarray()?;
        if mask.ndim() == 0 {
            if !mask.dtype().num().is_bool() {
                return mask.astype(dtype);
            }
            let all = vec![mask.item::<bool>()?.into_nested(); field_names(dtype).len()];
            let opts = ArrayOpts { dtype: Some(dtype.clone()), ..Default::default() };
            return create::array_with(Nested::Tuple(all), &opts);
        }
        let opts = ArrayOpts { dtype: Some(dtype.clone()), copy: None, ..Default::default() };
        match create::array_with(&mask, &opts) {
            Err(e) if e.is_type_error() => repeat_for_fields(mask.into_nested(), dtype),
            result => result,
        }
    }

    /// Replace the mask without checks (`x._mask = mask`). It must have the shape of the data and
    /// the dtype that [`make_mask_descr`](crate::masks::make_mask_descr) gives.
    pub fn set_raw_mask(&mut self, mask: impl Into<Mask>) {
        self.mask = mask.into();
    }

    /// The mask of whole records (`x.recordmask`): for a structured dtype, those are masked whose
    /// fields are all masked.
    pub fn recordmask(&self) -> Result<Mask> {
        match &self.mask {
            Mask::Array(m) if m.dtype().num() == TypeNum::Void && m.dtype().has_fields() => {
                Ok(all_fields(m)?.into())
            }
            mask => mask.map(|m| Ok(m.view())),
        }
    }

    /// `x.recordmask = mask`, which NumPy does not support yet.
    pub fn set_recordmask(&mut self, _mask: impl Into<MaskArg>) -> Result<()> {
        bail!(NotImplemented, "Coming soon: setting the mask per records!")
    }

    /// Make the mask hard: assignments do not unmask elements any more, nor change their data.
    pub fn harden_mask(&mut self) -> &mut MaskedArray {
        self.hard_mask = true;
        self
    }

    /// Make the mask soft, which it is by default: assigning a value to an element unmasks it.
    pub fn soften_mask(&mut self) -> &mut MaskedArray {
        self.hard_mask = false;
        self
    }

    /// Is the mask hard? See [`harden_mask`](MaskedArray::harden_mask).
    pub fn hard_mask(&self) -> bool {
        self.hard_mask
    }

    /// Give the array a mask of its own if it may share it with others
    /// ([`shared_mask`](MaskedArray::shared_mask)).
    pub fn unshare_mask(&mut self) -> Result<&mut MaskedArray> {
        if self.shared_mask {
            self.mask = self.mask.map(|m| m.copy())?;
            self.shared_mask = false;
        }
        Ok(self)
    }

    /// May the mask be shared with other arrays (`x.sharedmask`)? The flag follows the rules of
    /// NumPy: it is true for the results of indexing and for arrays made from a mask without a
    /// copy, but false for the array that was indexed.
    pub fn shared_mask(&self) -> bool {
        self.shared_mask
    }

    /// Set the flag behind [`shared_mask`](MaskedArray::shared_mask) (`x._sharedmask = value`).
    pub fn set_shared_mask(&mut self, shared: bool) {
        self.shared_mask = shared;
    }

    /// Drop the mask if nothing is masked. Structured masks stay.
    pub fn shrink_mask(&mut self) -> Result<&mut MaskedArray> {
        self.mask = self.mask.clone().shrunk()?;
        Ok(self)
    }
}
