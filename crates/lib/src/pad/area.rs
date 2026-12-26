//! The padded array and views of it (`_pad_simple`, `_view_roi`, `_set_pad_area` and
//! `_get_edges` in `lib/_arraypad_impl.py`).

use rustynumpy_core::args::Order;
use rustynumpy_core::create::{IntoArray, empty_order};
use rustynumpy_core::index::Slice;
use rustynumpy_core::{Index, NdArray, Result, bail, errstate};
use rustynumpy_math::fpe::FpFlags;

use crate::statistics::scalars::{at_axis, slice};

/// An array with space around the elements of another one.
pub(super) struct Padded {
    pub array: NdArray,
    /// Where these elements are along each axis.
    original: Vec<(usize, usize)>,
}

impl Padded {
    pub fn new(array: &NdArray, widths: &[(usize, usize)]) -> Result<Padded> {
        let mut shape = Vec::with_capacity(array.ndim());
        // A width for all axes is a NumPy integer, whose sum with the length overflows.
        let is_scalar = widths.windows(2).all(|pair| pair[0] == pair[1]);
        for (&n, &(before, after)) in array.shape().iter().zip(widths) {
            match before.checked_add(n).and_then(|n| n.checked_add(after)) {
                Some(n) if isize::try_from(n).is_ok() => shape.push(n),
                _ if is_scalar => {
                    errstate::report("scalar add", FpFlags::OVERFLOW)?;
                    bail!(Value, "negative dimensions are not allowed");
                }
                _ => bail!(Value, "Maximum allowed dimension exceeded"),
            }
        }
        let order = if array.flags().fnc() { Order::F } else { Order::C };
        let padded = empty_order(shape, array.dtype(), order)?;
        let original: Vec<_> = array
            .shape()
            .iter()
            .zip(widths)
            .map(|(&n, &(before, _))| (before, before + n))
            .collect();
        let place: Vec<Index> = original
            .iter()
            .map(|&(start, stop)| slice(start as isize, stop as isize).into())
            .collect();
        padded.set_index(&place, array)?;
        Ok(Padded { array: padded, original })
    }

    /// [`Padded::new`] with a value in the space around the elements.
    pub fn filled(array: &NdArray, widths: &[(usize, usize)], value: i64) -> Result<Padded> {
        let padded = Padded::new(array, widths)?;
        for (axis, &width) in widths.iter().enumerate() {
            padded.axis(axis, width)?.set(value, value)?;
        }
        Ok(padded)
    }

    /// The part of the array to work on for one axis: earlier axes have been filled, later ones
    /// have not and are left out.
    pub fn axis(&self, axis: usize, width: (usize, usize)) -> Result<Area> {
        let earlier = (0..=axis).map(|_| Index::from(..));
        let later = self.original[axis + 1..]
            .iter()
            .map(|&(start, stop)| slice(start as isize, stop as isize).into());
        let array = self.array.index(&earlier.chain(later).collect::<Vec<Index>>())?;
        Ok(Area { array, axis, before: width.0 as isize, after: width.1 as isize })
    }

    /// The whole array with an axis to work on.
    pub fn whole(&self, axis: usize, width: (usize, usize)) -> Area {
        let array = self.array.clone();
        Area { array, axis, before: width.0 as isize, after: width.1 as isize }
    }
}

/// An axis with elements to set at both ends.
pub(super) struct Area {
    pub array: NdArray,
    pub axis: usize,
    /// The number of elements to set at the start.
    pub before: isize,
    /// The number of elements to set at the end.
    pub after: isize,
}

impl Area {
    /// The length of the axis.
    pub fn len(&self) -> isize {
        self.array.shape()[self.axis] as isize
    }

    /// The elements from `start` to `stop`, both of which count from the front.
    pub fn part(&self, start: isize, stop: isize) -> Result<NdArray> {
        self.array.index(&at_axis(self.axis, slice(start, stop)))
    }

    /// The `n` elements before position `stop`, in reverse.
    pub fn reversed(&self, stop: isize, n: isize) -> Result<NdArray> {
        self.part(stop - n, stop)?.index(&at_axis(self.axis, Slice::from(..).by(-1)))
    }

    pub fn set_part(&self, start: isize, stop: isize, value: impl IntoArray) -> Result<()> {
        self.array.set_index(&at_axis(self.axis, slice(start, stop)), value)
    }

    /// Set the elements at both ends.
    pub fn set(&self, before: impl IntoArray, after: impl IntoArray) -> Result<()> {
        self.set_part(0, self.before, before)?;
        self.set_part(self.len() - self.after, self.len(), after)
    }

    /// The first and the last of the elements that are set.
    pub fn edges(&self) -> Result<(NdArray, NdArray)> {
        let (first, end) = (self.before, self.len() - self.after);
        Ok((self.part(first, first + 1)?, self.part(end - 1, end)?))
    }
}
