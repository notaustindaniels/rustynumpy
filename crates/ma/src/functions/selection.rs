//! Picking and replacing elements (`where`, `choose`, `take`, `put` and their neighbours in
//! `ma/core.py`).

use rustynumpy_core::create::{self, ArrayOpts, Nested};
use rustynumpy_core::index::funcs::{
    self, ChooseOpts, ClipMode, CompressOpts, PutOpts, Sequence, TakeOpts,
};
use rustynumpy_core::{Axis, DType, NdArray, Operand, Result, bail, ufuncs};

use super::args::{
    MaOut, condition, copy_where, data_of, filled_default_of, filled_of, masked_of, not,
    scalar_type_name, type_name,
};
use crate::masks::{MakeMaskOpts, Mask, getmaskarray, make_mask_with, mask_or, none_like};
use crate::{MaArg, MaskedArray, MaskedValue};

/// Keyword arguments of [`take_with`].
#[derive(Clone, Debug, Default)]
pub struct MaTakeOpts {
    /// Array for the result. It must have the right shape.
    pub out: Option<MaOut>,
    /// What to do with positions that are out of bounds.
    pub mode: ClipMode,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`compress_with`].
#[derive(Clone, Debug, Default)]
pub struct MaCompressOpts {
    /// Array for the data of the result. It must have the right shape.
    pub out: Option<MaOut>,
    #[doc(hidden)]
    pub __more: (),
}

/// Keyword arguments of [`choose_with`].
#[derive(Clone, Debug, Default)]
pub struct MaChooseOpts {
    /// Array for the result. It must have the right shape.
    pub out: Option<MaOut>,
    /// What to do with numbers for which there is no choice.
    pub mode: ClipMode,
    #[doc(hidden)]
    pub __more: (),
}

impl MaskedArray {
    /// The elements at the given positions along `axis`; without an axis the array is flattened.
    /// The result is masked where the element is, or the position.
    pub fn take(&self, indices: impl Into<MaArg>, axis: impl Into<Axis>) -> Result<MaskedValue> {
        self.take_with(indices, axis, &MaTakeOpts::default())
    }
    /// `x.take(indices, axis, out, mode)`. This fails for structured arrays, as in NumPy.
    pub fn take_with(
        &self,
        indices: impl Into<MaArg>,
        axis: impl Into<Axis>,
        opts: &MaTakeOpts,
    ) -> Result<MaskedValue> {
        let (indices, axis) = (indices.into(), axis.into());
        let MaTakeOpts { out, mode, __more: () } = opts;
        let mode = *mode;
        let hidden = indices.mask();
        let indices = match &indices {
            v if hidden.is_nomask() => v.to_nested(&DType::INTP)?,
            v => Nested::Array(filled_of(v, 0)?),
        };
        let take = |a: &NdArray, out: Option<NdArray>| {
            a.take_with(
                indices.clone(),
                axis.clone(),
                &TakeOpts { out, mode, ..Default::default() },
            )
        };
        let mut result = match out {
            None => MaskedArray::from_ndarray(take(self.data(), None)?)?,
            Some(MaOut::Array(out)) => {
                return Ok(MaskedValue::Value(take(self.data(), Some(out.clone()))?));
            }
            Some(MaOut::Masked(out)) => {
                take(self.data(), Some(out.data().clone()))?;
                out.clone()
            }
        };
        let mask = match self.mask() {
            Mask::NoMask => hidden,
            Mask::Array(m) => {
                let mask = take(m, None)?;
                let hidden = match hidden {
                    Mask::NoMask => NdArray::from_elem(false),
                    Mask::Array(hidden) => hidden,
                };
                ufuncs::BITWISE_OR.call_into([(&mask).into(), hidden.into()], &mask)?;
                mask.into()
            }
        };
        result.set_mask(mask)?;
        if let (None, 0, kind @ ('S' | 'U')) = (out, result.ndim(), result.dtype().kind()) {
            // Scalars of NumPy that are strings of Python have no `[...]`.
            match kind {
                'S' => bail!(Type, "byte indices must be integers or slices, not ellipsis"),
                _ => bail!(Type, "string indices must be integers, not 'ellipsis'"),
            }
        }
        result.index(&[])
    }

    /// Replace the elements of the flattened array at the given positions. `values` repeats if it
    /// is too short. Masked values mask elements, others make them visible, and a mask without
    /// any masked element goes away.
    ///
    /// A [hard](MaskedArray::harden_mask) mask protects what is below it. As in NumPy, this needs
    /// values of the same number as positions, unless they are a list, which is filled up with
    /// zeros, and works for arrays with one axis only.
    pub fn put(&mut self, indices: impl Into<MaArg>, values: impl Into<MaArg>) -> Result<()> {
        self.put_mode(indices, values, ClipMode::default())
    }
    /// `x.put(indices, values, mode)`
    pub fn put_mode(
        &mut self,
        indices: impl Into<MaArg>,
        values: impl Into<MaArg>,
        mode: ClipMode,
    ) -> Result<()> {
        let (indices, values) = (indices.into(), values.into());
        let mut hidden = values.mask();
        let mut positions = indices.to_nested(&DType::INTP)?;
        let data = if let (true, Mask::Array(mask)) = (self.hard_mask(), self.mask()) {
            let given = indices.to_ndarray()?;
            let index = match &indices {
                MaArg::Nested(Nested::Int(_)) => given.item::<i64>()?.into(),
                // An empty list is a list of positions.
                MaArg::Nested(Nested::List(v)) if v.is_empty() => {
                    given.astype(&DType::INTP)?.into()
                }
                _ => given.clone().into(),
            };
            let keep = not(&mask.index(&[index])?)?;
            let data = resized(&values, values.to_ndarray()?, given.shape())?;
            positions = Nested::Array(given.index(&[keep.clone().into()])?);
            hidden = hidden.map(|m| m.index(&[keep.clone().into()]))?;
            Nested::Array(data.index(&[keep.into()])?)
        } else {
            values.to_nested(self.dtype())?
        };
        let opts = PutOpts { mode, ..Default::default() };
        self.data().put_with(positions.clone(), data, &opts)?;
        if self.mask().is_nomask() && hidden.is_nomask() {
            return Ok(());
        }
        let mask = getmaskarray(&*self)?;
        let hidden = match hidden {
            Mask::NoMask => NdArray::from_elem(false),
            Mask::Array(m) => m,
        };
        mask.put_with(positions, &hidden, &opts)?;
        self.set_raw_mask(Mask::Array(mask).shrunk()?);
        Ok(())
    }

    /// The elements for which `condition` is true along `axis`, or of the flattened array.
    pub fn compress(
        &self,
        condition: impl Into<MaArg>,
        axis: impl Into<Axis>,
    ) -> Result<MaskedArray> {
        self.compress_with(condition, axis, &MaCompressOpts::default())
    }
    /// `x.compress(condition, axis, out)`. As in NumPy, `out` gets the data only. The result shares
    /// its memory, and the mask too if this array has none.
    pub fn compress_with(
        &self,
        condition: impl Into<MaArg>,
        axis: impl Into<Axis>,
        opts: &MaCompressOpts,
    ) -> Result<MaskedArray> {
        let (condition, axis) = (condition.into().to_ndarray()?, axis.into());
        let out = opts.out.as_ref().map(|out| out.data().clone());
        let data_opts = CompressOpts { out, ..Default::default() };
        let data = self.data().compress_with(&condition, axis.clone(), &data_opts)?;
        let mut result = match &opts.out {
            Some(MaOut::Masked(out)) => out.view()?,
            _ => MaskedArray::from_ndarray(data)?,
        };
        result.update_from(self)?;
        if let Mask::Array(m) = self.mask() {
            result.set_raw_mask(m.compress(&condition, axis)?);
        }
        Ok(result)
    }

    /// The positions of the elements that are neither zero nor masked: one array per axis.
    pub fn nonzero(&self) -> Result<Vec<NdArray>> {
        self.filled(0)?.nonzero()
    }

    /// Are the elements one after the other in memory, in C order? (`x.iscontiguous()`)
    pub fn iscontiguous(&self) -> bool {
        self.data().is_c_contiguous()
    }
}

/// `values.resize(shape)`, which only works for an array that nobody else has.
fn resized(values: &MaArg, data: NdArray, shape: &[usize]) -> Result<NdArray> {
    match values {
        MaArg::Masked | MaArg::Array(_) => bail!(
            Value,
            "A masked array does not own its data and therefore cannot be resized.\nUse the \
             numpy.ma.resize function instead."
        ),
        MaArg::Nested(Nested::Array(_)) if data.size() != shape.iter().product::<usize>() => {
            bail!(
                Value,
                "cannot resize an array that references or is referenced\nby another object in \
                 this way.\nUse the np.resize function to get a new resized copy or\n set \
                 refcheck=False to disable this check"
            )
        }
        _ => {}
    }
    if data.shape() == shape {
        return Ok(data);
    }
    let out = create::zeros(shape, data.dtype())?;
    let n = data.size().min(out.size());
    let part = |a: &NdArray| a.ravel()?.index(&[(..n).into()]);
    part(&out)?.assign(&part(&data)?)?;
    Ok(out)
}

/// The elements at the given positions: see [`MaskedArray::take`].
pub fn take(
    a: impl Into<MaArg>,
    indices: impl Into<MaArg>,
    axis: impl Into<Axis>,
) -> Result<MaskedValue> {
    take_with(a, indices, axis, &MaTakeOpts::default())
}
/// `np.ma.take(a, indices, axis, out, mode)`
pub fn take_with(
    a: impl Into<MaArg>,
    indices: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaTakeOpts,
) -> Result<MaskedValue> {
    MaskedArray::new(a)?.take_with(indices, axis, opts)
}

/// Replace elements at the given positions: see [`MaskedArray::put`]. For a plain array, use
/// [`NdArray::put`] with the data of the values.
pub fn put(a: &mut MaskedArray, indices: impl Into<MaArg>, values: impl Into<MaArg>) -> Result<()> {
    a.put(indices, values)
}
/// `np.ma.put(a, indices, values, mode)`
pub fn put_mode(
    a: &mut MaskedArray,
    indices: impl Into<MaArg>,
    values: impl Into<MaArg>,
    mode: ClipMode,
) -> Result<()> {
    a.put_mode(indices, values, mode)
}

/// Replace the elements for which `mask` is true by those of `values`, which has to broadcast to
/// the array. Masked values mask elements, others make them visible.
///
/// A [hard](MaskedArray::harden_mask) mask stays, but does not protect the data, as in NumPy. For
/// a plain array, give [`MaskedArray::from_ndarray`] of it: the data is shared.
pub fn putmask(
    a: &mut MaskedArray,
    mask: impl Into<MaArg>,
    values: impl Into<MaArg>,
) -> Result<()> {
    let (mask, values) = (condition(&mask.into())?, values.into());
    let (data, hidden) = (data_of(&values)?, values.mask());
    match (a.mask().clone(), hidden) {
        (Mask::NoMask, Mask::NoMask) => {}
        (Mask::NoMask, Mask::Array(hidden)) => {
            a.set_shared_mask(true);
            let new = none_like(a.data())?;
            a.set_raw_mask(new.clone());
            copy_where(&new, hidden, &mask)?;
        }
        (Mask::Array(_), Mask::NoMask) if a.hard_mask() => {}
        (Mask::Array(own), Mask::Array(hidden)) if a.hard_mask() => {
            let new = own.copy()?;
            copy_where(&new, hidden, &mask)?;
            let both = rustynumpy_core::umath::bitwise_or(own, new)?;
            a.set_mask(both)?;
        }
        (Mask::Array(own), Mask::NoMask) => copy_where(&own, getmaskarray(&values)?, &mask)?,
        (Mask::Array(own), Mask::Array(hidden)) => copy_where(&own, hidden, &mask)?,
    }
    copy_where(a.data(), data, &mask)
}

/// The elements for which `condition` is true: see [`MaskedArray::compress`].
pub fn compress(
    condition: impl Into<MaArg>,
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
) -> Result<MaskedArray> {
    masked_of(a)?.compress(condition, axis)
}
/// `np.ma.compress(condition, a, axis, out)`
pub fn compress_with(
    condition: impl Into<MaArg>,
    a: impl Into<MaArg>,
    axis: impl Into<Axis>,
    opts: &MaCompressOpts,
) -> Result<MaskedArray> {
    masked_of(a)?.compress_with(condition, axis, opts)
}

/// The elements that are not masked, as a plain array with one axis: see
/// [`MaskedArray::compressed`].
pub fn compressed(x: impl Into<MaArg>) -> Result<NdArray> {
    masked_of(x)?.compressed()
}

/// The positions of the elements that are neither zero nor masked: see [`MaskedArray::nonzero`].
/// This is also what `np.ma.where(condition)` returns.
pub fn nonzero(a: impl Into<MaArg>) -> Result<Vec<NdArray>> {
    masked_of(a)?.nonzero()
}

/// Elements of `x` where `condition` is true, elements of `y` elsewhere: `np.ma.where(condition,
/// x, y)`. The result is masked where the chosen element or the condition is.
///
/// ```
/// use rustynumpy_ma::MASKED;
/// use rustynumpy_ma::functions::where_;
/// let y = where_([true, false, true], [1, 2, 3], MASKED)?;
/// assert_eq!(y.filled(-1)?.to_vec::<i64>()?, [1, -1, 3]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn where_(
    condition: impl Into<MaArg>,
    x: impl Into<MaArg>,
    y: impl Into<MaArg>,
) -> Result<MaskedArray> {
    let (condition, x, y) = (condition.into(), x.into(), y.into());
    let chosen = filled_of(&condition, false)?;
    let (mut dx, mut dy) = (data_of(&x)?, data_of(&y)?);
    let hidden = getmaskarray(&condition)?;
    let (mut mx, mut my) = (getmaskarray(&x)?, getmaskarray(&y)?);
    // The constant fits every dtype.
    match (x.is_masked_constant(), y.is_masked_constant()) {
        (true, false) => {
            dx = create::zeros((), dy.dtype())?;
            mx = create::ones((), my.dtype())?;
        }
        (false, true) => {
            dy = create::zeros((), dx.dtype())?;
            my = create::ones((), mx.dtype())?;
        }
        _ => {}
    }
    let data = funcs::where_(&chosen, dx, dy)?;
    let mask = funcs::where_(&chosen, mx, my)?;
    let ones = create::ones((), mask.dtype())?;
    let mask = funcs::where_(hidden, ones, mask)?;
    MaskedArray::with_mask(data, Mask::Array(mask).shrunk()?)
}

/// The items along the first axis of a list or an array.
fn items(choices: MaArg) -> Result<Vec<MaArg>> {
    let name = type_name(&choices, true);
    let array = match choices {
        MaArg::List(v) | MaArg::Tuple(v) => return Ok(v),
        MaArg::Nested(Nested::List(v) | Nested::Tuple(v)) => {
            return Ok(v.into_iter().map(MaArg::Nested).collect());
        }
        MaArg::Nested(v) => {
            let a = create::array_with(v, &ArrayOpts { copy: None, ..Default::default() })?;
            let Some(items) = Sequence::Array(a).items() else {
                match name.as_str() {
                    "numpy.ndarray" => bail!(Type, "iteration over a 0-d array"),
                    name => bail!(Type, "'{name}' object is not iterable"),
                }
            };
            let array = |item: Operand| Ok(Nested::Array(item.to_array()?).into());
            return items.into_iter().map(array).collect();
        }
        a => masked_of(a)?,
    };
    if array.ndim() == 0 {
        bail!(Type, "iteration over a 0-d array");
    }
    (0..array.shape()[0]).map(|i| Ok(array.i(i)?.into())).collect()
}

/// Pick each element from one of the choices: that whose number is in `indices`. `choices` is a
/// list of arrays and values, or an array whose first axis counts the choices.
///
/// The result is masked where the chosen element or its number is.
pub fn choose(indices: impl Into<MaArg>, choices: impl Into<MaArg>) -> Result<MaskedValue> {
    choose_with(indices, choices, &MaChooseOpts::default())
}
/// `np.ma.choose(indices, choices, out, mode)`. As in NumPy, a single element needs an array for
/// the result.
pub fn choose_with(
    indices: impl Into<MaArg>,
    choices: impl Into<MaArg>,
    opts: &MaChooseOpts,
) -> Result<MaskedValue> {
    let (indices, choices) = (indices.into(), items(choices.into())?);
    let MaChooseOpts { out, mode, __more: () } = opts;
    let numbers = filled_of(&indices, 0)?;
    let truth = || NdArray::from_elem(true).into();
    let masks = choices.iter().map(|x| match x.mask() {
        _ if x.is_masked_constant() => truth(),
        Mask::NoMask => NdArray::from_elem(false).into(),
        Mask::Array(m) => Operand::Array(m),
    });
    let masks = Sequence::List(masks.collect());
    let data = choices
        .iter()
        .map(|x| Ok(if x.is_masked_constant() { truth() } else { filled_default_of(x)?.into() }));
    let data = Sequence::List(data.collect::<Result<_>>()?);
    let mask =
        funcs::choose_with(&numbers, masks, &ChooseOpts { mode: *mode, ..Default::default() })?;
    let mask = make_mask_with(mask_or(mask, indices.mask())?, &MakeMaskOpts::default())?;
    let data_out = out.as_ref().map(|out| out.data().clone());
    let data = funcs::choose_with(
        &numbers,
        data,
        &ChooseOpts { out: data_out, mode: *mode, ..Default::default() },
    )?;
    let mut result = match out.clone() {
        Some(MaOut::Array(out)) => return Ok(MaskedValue::Value(out)),
        Some(MaOut::Masked(out)) => out,
        None if data.ndim() == 0 => bail!(
            Attribute,
            "'{}' object has no attribute '__setmask__'",
            scalar_type_name(data.dtype(), true)
        ),
        None => MaskedArray::from_ndarray(data)?,
    };
    result.set_mask(mask)?;
    Ok(result.into())
}
