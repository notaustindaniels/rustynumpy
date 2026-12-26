//! `x.flat` (`MaskedIterator` in `ma/core.py`), with the indexing of `ndarray.flat`
//! (`_core/src/multiarray/iterators.c`).

use std::cell::Cell;

use rustynumpy_core::array::may_share_memory;
use rustynumpy_core::create::{self, ArrayOpts, Nested, arange};
use rustynumpy_core::index::IntoIndex;
use rustynumpy_core::index::funcs::unravel_index;
use rustynumpy_core::warnings::{self, Category};
use rustynumpy_core::{DType, Index, NdArray, Result, bail, err};

use super::{MVoid, MaArg, MaskedArray, MaskedValue};
use crate::masks::{Mask, getmaskarray, is_structured};

const INVALID_INDEX: &str = "only integers, slices (`:`), ellipsis (`...`) and integer or boolean \
                             arrays are valid indices";
/// Iterators have not grown with the number of dimensions that arrays can have.
const MAXDIMS_LEGACY: usize = 32;

/// All elements of a masked array in C order (`x.flat`). It can be iterated over, and indexed like
/// an array with one dimension. Reading gives copies, except for records.
///
/// ```
/// use rustynumpy_core::s;
/// use rustynumpy_ma::{MASKED, MaskedArray};
/// let x = MaskedArray::with_mask([[1i64, 2], [3, 4]], [[false, true], [false, false]])?;
/// let mut flat = x.flat()?;
/// assert!(flat.get(1)?.is_masked());
/// assert_eq!(flat.get(s![1..])?.to_string(), "[-- 3 4]");
/// flat.set(3, MASKED)?;
/// flat.set(1, 20)?;
/// let texts = flat.map(|v| Ok(v?.to_string()));
/// assert_eq!(texts.collect::<rustynumpy_core::Result<Vec<_>>>()?, ["1", "20", "3", "--"]);
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
#[derive(Clone, Debug)]
pub struct MaskedIterator {
    array: MaskedArray,
    position: Cell<usize>,
}

/// What an index selects.
enum Selection {
    /// An element, after a check of its position.
    Element(isize),
    /// The element that comes next, for `True`.
    Current,
    /// Nothing, for `False`.
    Nothing,
    /// Positions as they were given, with the dtype `intp`: some can be negative or too large.
    Many(NdArray),
    /// Valid for arrays, but not here.
    Invalid,
}

/// `check_and_adjust_index`
fn checked(index: isize, size: usize) -> Result<usize> {
    let n = size as isize;
    if index < -n || index >= n {
        bail!(Index, "index {index} is out of bounds for size {size}");
    }
    Ok(if index < 0 { index + n } else { index } as usize)
}

/// What the index of a flat iterator over `size` elements stands for
/// (`prepare_index_noarray` and `iter_subscript`).
fn select(index: &[Index], size: usize) -> Result<Selection> {
    let is_flag = |a: &NdArray| a.dtype().num().is_bool();
    let mut axes = 0;
    for (i, entry) in index.iter().enumerate() {
        match entry {
            Index::Array(a) if is_flag(a) => axes += a.ndim(),
            Index::Array(a) if a.dtype().num().is_integer() => axes += 1,
            Index::Array(_) => {
                bail!(Index, "arrays used as indices must be of integer (or boolean) type")
            }
            Index::Int(_) | Index::Slice(_) => axes += 1,
            Index::Ellipsis if index[..i].iter().any(|e| matches!(e, Index::Ellipsis)) => {
                bail!(Index, "an index can only have a single ellipsis ('...')")
            }
            Index::Ellipsis | Index::NewAxis => {}
            _ => bail!(Index, "{INVALID_INDEX}"),
        }
    }
    if axes > 1 {
        bail!(
            Index,
            "too many indices for flat iterator: flat iterator is 1-dimensional, but {axes} were \
             indexed"
        );
    }
    for entry in index {
        if let Index::Array(a) = entry
            && is_flag(a)
            && a.ndim() == 1
            && a.size() != size
            && a.size() != 0
        {
            bail!(
                Index,
                "boolean index did not match indexed flat iterator along axis 0; size of axis is \
                 {size} but size of corresponding boolean axis is {}",
                a.size()
            );
        }
    }
    let positions = || arange(0i64, size as i64, 1)?.astype(DType::INTP);
    let no_axis = |e: &Index| matches!(e, Index::Array(a) if is_flag(a) && a.ndim() == 0);
    match index {
        [Index::NewAxis, ..] => bail!(Index, "{INVALID_INDEX}"),
        [] | [Index::Ellipsis] => return Ok(Selection::Many(positions()?)),
        [Index::Array(a), ..] if is_flag(a) && a.ndim() == 0 => {
            warnings::warn(
                Category::Deprecation,
                "Indexing flat iterators with a 0-dimensional boolean index is deprecated and may \
                 be removed in a future version. (Deprecated NumPy 2.4)",
            )?;
            return Ok(if a.item::<bool>()? { Selection::Current } else { Selection::Nothing });
        }
        [Index::Slice(_)] => return Ok(Selection::Many(positions()?.index(index)?)),
        [Index::Int(i)] => return Ok(Selection::Element(*i)),
        // Truth values without dimensions change nothing after an array.
        [Index::Array(a), rest @ ..] if rest.iter().all(no_axis) => {
            if is_flag(a) {
                return Ok(Selection::Many(a.nonzero()?.swap_remove(0).astype(DType::INTP)?));
            }
            let a = a.astype(DType::INTP)?;
            if a.ndim() > 0 {
                return Ok(Selection::Many(a));
            }
            if rest.is_empty() {
                return Ok(Selection::Element(a.item::<i64>()? as isize));
            }
        }
        _ => {}
    }
    Ok(Selection::Invalid)
}

/// The index of an element for an array with several axes.
fn coordinates(mut position: usize, shape: &[usize]) -> Vec<Index> {
    let mut index = vec![Index::Int(0); shape.len()];
    for (entry, &n) in index.iter_mut().zip(shape).rev() {
        *entry = Index::Int((position % n) as isize);
        position /= n;
    }
    index
}

/// The elements at valid positions, as an index for all axes and the array to use it with, which
/// always has an axis.
fn target(a: &NdArray, positions: &NdArray) -> Result<(NdArray, Vec<Index>)> {
    if a.is_c_contiguous() {
        return Ok((a.reshape(a.size())?, vec![Index::Array(positions.clone())]));
    }
    let index = unravel_index(positions, a.shape())?;
    Ok((a.clone(), index.into_iter().map(Index::Array).collect()))
}

/// How many of the first positions are valid, and the first one that is not.
fn valid(positions: &NdArray, size: usize) -> Result<(usize, Result<()>)> {
    for (i, p) in positions.to_vec::<i64>()?.into_iter().enumerate() {
        if let Err(e) = checked(p as isize, size) {
            return Ok((i, Err(e)));
        }
    }
    Ok((positions.size(), Ok(())))
}

/// Positions without negative ones.
fn adjusted(positions: &NdArray, size: usize) -> Result<NdArray> {
    let n = size as i64;
    let all: Vec<i64> =
        positions.to_vec::<i64>()?.iter().map(|&p| p + n * (p < 0) as i64).collect();
    NdArray::from(all).reshape(positions.shape())
}

fn read(a: &NdArray, positions: &NdArray) -> Result<NdArray> {
    valid(positions, a.size())?.1?;
    if positions.size() == 0 {
        return create::empty(positions.shape(), a.dtype());
    }
    let (a, index) = target(a, &adjusted(positions, a.size())?)?;
    a.index(&index)
}

/// Write one element.
fn write_element(a: &NdArray, position: usize, value: Nested) -> Result<()> {
    match a.ndim() {
        0 => a.reshape(1)?.set_index(&[Index::Int(0)], value),
        _ => a.set_index(&coordinates(position, a.shape()), value),
    }
}

/// `a.flat[index] = values`
fn write(a: &NdArray, index: &[Index], position: &Cell<usize>, values: Nested) -> Result<()> {
    a.require_writeable("underlying array")?;
    if index.is_empty() {
        bail!(Index, "Assigning to a flat iterator with a 0-D index is not supported");
    }
    let selection = select(index, a.size())?;
    match selection {
        Selection::Current => {
            let current = checked(position.get() as isize, a.size())?;
            return write_element(a, current, values);
        }
        Selection::Nothing => return Ok(()),
        _ => position.set(0),
    }
    if let Selection::Element(i) = selection {
        return write_element(a, checked(i, a.size())?, values)
            .map_err(|_| err!(Value, "Error setting single item of array."));
    }
    let opts = ArrayOpts { dtype: Some(a.dtype().clone()), copy: None, ..Default::default() };
    let values = create::array_with(values, &opts)?;
    if values.size() == 0 {
        return Ok(());
    }
    let Selection::Many(positions) = selection else { bail!(Index, "{INVALID_INDEX}") };
    let (count, done) = valid(&positions, a.size())?;
    let positions =
        adjusted(&positions.ravel()?.index(&[Index::from(..count as isize)])?, a.size())?;
    if may_share_memory(a, &values, None)? {
        // Elements that have just been written can be read again.
        for (k, p) in positions.to_vec::<i64>()?.into_iter().enumerate() {
            let value = values.index(&coordinates(k % values.size(), values.shape()))?.copy()?;
            write_element(a, p as usize, Nested::Array(value))?;
        }
    } else if count > 0 {
        let (a, index) = target(a, &positions)?;
        a.set_index(&index, create::resize(&values, count)?)?;
    }
    done
}

impl MaskedArray {
    /// All elements in C order (`x.flat`), to iterate over and to index.
    pub fn flat(&self) -> Result<MaskedIterator> {
        if self.ndim() > MAXDIMS_LEGACY {
            bail!(
                Runtime,
                "this function only supports up to {MAXDIMS_LEGACY} dimensions but the array has \
                 {}.",
                self.ndim()
            );
        }
        Ok(MaskedIterator { array: self.clone(), position: Cell::new(0) })
    }
}

impl MaskedIterator {
    /// The array that the elements belong to.
    pub fn base(&self) -> &MaskedArray {
        &self.array
    }

    fn element(&self, i: usize) -> Result<MaskedValue> {
        let index = coordinates(i, self.array.shape());
        let data = self.array.data().index(&index)?;
        Ok(match self.array.mask().map(|m| m.index(&index))? {
            Mask::Array(m) if is_structured(m.dtype()) => {
                MVoid::new(data, m.into(), self.array.hard_mask())?.into()
            }
            Mask::Array(m) if m.item::<bool>()? => MaskedValue::Masked,
            _ => MaskedValue::Value(data),
        })
    }

    /// `x.flat[index]`: an element for an integer, otherwise a masked array with a copy of data
    /// and mask. The index is an integer, a slice, `...`, or an array of integers or of truth
    /// values for all elements.
    ///
    /// As in NumPy, indexing also starts the iteration again from the first element.
    pub fn get(&self, index: impl IntoIndex) -> Result<MaskedValue> {
        let index = index.into_index();
        let (data, size) = (self.array.data(), self.array.size());
        let select = || -> Result<(Selection, usize)> {
            let (selection, current) = (select(&index, size)?, self.position.get());
            if !matches!(selection, Selection::Current | Selection::Nothing) {
                self.position.set(0);
            }
            Ok((selection, current))
        };
        let (selection, current) = select()?;
        let element = match selection {
            Selection::Element(i) => Some(checked(i, size)?),
            Selection::Current => Some(checked(current as isize, size)?),
            Selection::Invalid => bail!(Index, "{INVALID_INDEX}"),
            _ => None,
        };
        if !self.array.mask().is_nomask() {
            // The mask is indexed too, with the same warnings.
            select()?;
        }
        if let Some(i) = element {
            return self.element(i);
        }
        let positions = match selection {
            Selection::Many(positions) => positions,
            _ => create::empty(0, DType::INTP)?,
        };
        let mut out = MaskedArray::from_ndarray(read(data, &positions)?)?;
        if let Mask::Array(m) = self.array.mask() {
            out.set_raw_mask(read(m, &positions)?);
        }
        Ok(out.into())
    }

    /// `x.flat[index] = value`: too few values are used again from the start. This changes the
    /// data also if the mask is hard. If the array has no mask, nothing is masked.
    pub fn set(&mut self, index: impl IntoIndex, value: impl Into<MaArg>) -> Result<()> {
        let (index, value) = (index.into_index(), value.into());
        let data = self.array.data();
        let current = self.position.clone();
        write(data, &index, &self.position, Nested::Array(value.to_ndarray()?))?;
        if let Mask::Array(m) = self.array.mask() {
            write(m, &index, &current, Nested::Array(getmaskarray(value)?))?;
        }
        Ok(())
    }
}

impl Iterator for MaskedIterator {
    type Item = Result<MaskedValue>;

    fn next(&mut self) -> Option<Result<MaskedValue>> {
        let position = self.position.get();
        if position == self.array.size() {
            return None;
        }
        self.position.set(position + 1);
        Some(self.element(position))
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let rest = self.array.size() - self.position.get();
        (rest, Some(rest))
    }
}
