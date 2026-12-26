//! Visiting the elements an index selects, one after the other, for `ufunc.at`
//! (`PyArray_MapIterArrayCopyIfOverlap`, `PyArray_MapIterNext` and
//! `PyArray_MapIterSwapAxes` in `mapping.c`).
//!
//! Unlike indexing itself this visits an element once for each time the index
//! names it, in C order, and hands out its address, so that an operation can
//! read what earlier visits have left there.

use super::argument::Input;
use super::fancy::FancyAxes;
use super::indices::{INTP, Line, Raise, Rule, add_offsets};
use super::prepare::Index;
use super::view::subspace;
use super::walk::{Operand, Walk};
use super::{IndexKind, shares_memory};
use crate::alloc::Allocated;
use crate::dims::{Dims, index_out_of_bounds};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::raw::RawArray;
use crate::transfer::{assign_array, check_writeable};
use smallvec::SmallVec;

/// An array together with the elements selected from it by an index
/// (`PyArrayMapIterObject`).
///
/// `np.add.at(a, idx, b)` amounts to this:
///
/// ```text
/// let mut iter = MapIter::new(&a, index, Some(&b))?;    // checks the index
/// let b = iter.broadcast(&b)?;                          // checks the shape of b
/// iter.for_each_run(Some(&b), |run| ...)?;              // run.item += run.other
/// iter.finish()                                         // if a had to be copied
/// ```
pub struct MapIter {
    /// What is being modified: the array or, if it overlaps with the index or
    /// the other operand, a copy of it.
    array: RawArray,
    /// The copy, and the original it goes to in the end.
    copy: Option<(Allocated, RawArray)>,
    axes: FancyAxes,
    /// Owns index arrays that `axes` refers to.
    _index: Index,
    /// Address of the element at index 0 along all axes with index arrays.
    base: *mut u8,
    /// Strides of the subspace, if it has to be iterated. One with a single
    /// element only affects the shape.
    subspace: Option<Dims>,
}

/// Elements at regular intervals, so that one call of a strided loop can
/// process them.
#[derive(Clone, Copy, Debug)]
pub struct Run {
    /// The first selected element.
    pub item: *mut u8,
    pub item_stride: isize,
    /// The corresponding element of the other operand, or null without one.
    pub other: *mut u8,
    pub other_stride: isize,
    pub count: usize,
}

/// Indices into a single axis, for loops that do the indexing themselves
/// (`contiguous_indexed_loop`). All indices are in bounds, and none is negative.
#[derive(Clone, Copy, Debug)]
pub struct IndexedRun {
    /// The element at index 0; the one at index `i` is `i * stride` bytes on.
    pub base: *mut u8,
    pub stride: isize,
    pub len: isize,
    pub index: *const isize,
    /// Bytes from one index to the next.
    pub index_stride: isize,
    /// The corresponding element of the other operand, or null without one.
    pub other: *mut u8,
    pub other_stride: isize,
    pub count: usize,
}

impl Index {
    /// Whether `array` shares memory with an index array or with `other`, so that a [`MapIter`]
    /// has to modify a copy of it.
    pub fn overlaps(&self, array: &RawArray, other: Option<&RawArray>) -> bool {
        self.arrays
            .iter()
            .any(|a| matches!(a, Input::Given(a) if shares_memory(array, a)))
            || other.is_some_and(|other| shares_memory(array, other))
    }
}

impl MapIter {
    /// Prepares to visit `array[index]`, checking that all indices are in
    /// bounds. If `array` shares memory with an index array or with `other`,
    /// which is what the elements will be combined with, a copy is modified in
    /// its place until [`finish`](Self::finish).
    ///
    /// # Safety
    /// `array`, `other` and the index arrays must be readable, `array` also
    /// writable, until the iterator is gone. Copying arrays that hold objects
    /// requires the host's interpreter lock.
    pub unsafe fn new(array: &RawArray, index: Index, other: Option<&RawArray>) -> Result<MapIter> {
        // SAFETY: forwarded.
        let mut index = unsafe { index.expand_mask(&array.shape)? };
        let copy = if index.overlaps(array, other) {
            let copy = Allocated::like(array, Order::Any, None, None)?;
            // SAFETY: a fresh array of the same shape and dtype.
            unsafe { assign_array(&copy, array, None, Casting::Unsafe)? };
            array.fail_unless_writeable("WRITEBACKIFCOPY base")?;
            Some((copy, array.clone()))
        } else {
            None
        };
        let array = copy.as_ref().map_or(array, |(copy, _)| copy).clone();
        let subspace = if index.kind == IndexKind::FANCY {
            None
        } else {
            Some(subspace(&mut index, &array)?)
        };
        let subspace_strides = subspace
            .as_ref()
            .filter(|subspace| subspace.size() != 1)
            .map(|subspace| subspace.strides.clone());
        // SAFETY: the index keeps its arrays readable.
        let axes = unsafe { FancyAxes::new(&index, &index.arrays, &array, subspace.as_ref())? };
        axes.check_size()?;
        // NumPy notices this only if it iterates over a subspace, and otherwise
        // goes on to change the array.
        let name = "operand array with iterator write flag set";
        if subspace_strides.is_some() {
            array.fail_unless_writeable(name)?;
        } else {
            check_writeable(&array, name)?;
        }
        // SAFETY: as above.
        unsafe { axes.check_indices(&index, &index.arrays)? };
        Ok(MapIter {
            base: subspace
                .as_ref()
                .map_or(array.data, |subspace| subspace.data),
            subspace: subspace_strides,
            array,
            copy,
            axes,
            _index: index,
        })
    }

    /// The array whose elements are visited; not the original one if that had to
    /// be copied, so its alignment and memory layout may differ.
    pub fn array(&self) -> &RawArray {
        &self.array
    }

    /// The shape in which elements are visited, in C order: first the dimensions
    /// of the index arrays, then those not indexed by arrays.
    pub fn shape(&self) -> &[isize] {
        &self.axes.shape
    }

    /// Number of visits.
    pub fn size(&self) -> usize {
        crate::dims::product(&self.axes.shape) as usize
    }

    /// Arranges `other` for the iteration: moves its axes if NumPy's rules put
    /// the dimensions of the index arrays somewhere else than first, and
    /// broadcasts it to [`shape`](Self::shape).
    pub fn broadcast(&self, other: &RawArray) -> Result<RawArray> {
        let strides = if self.axes.consec != 0 {
            // NumPy reshapes the operand before it moves the axes, which drops extra
            // leading ones. (It works by luck, as there is no room for these where
            // the new shape is put together, and only for some results.)
            self.axes.strides_for_value(other)
        } else {
            self.axes.strides_for_operand(&other.shape, &other.strides)
        };
        let strides =
            strides.ok_or_else(|| Error::value("array is not broadcastable to correct shape"))?;
        Ok(RawArray::new(
            other.data,
            &self.axes.shape,
            &strides,
            other.dtype.clone(),
            false,
        ))
    }

    /// Calls `f` for all selected elements in runs, together with the elements
    /// of `other`, which must come from [`broadcast`](Self::broadcast). Runs
    /// have a single element unless there are axes without index arrays.
    ///
    /// The closure is what accesses the memory; see [`new`](Self::new) for how
    /// long it is valid.
    pub fn for_each_run(
        &self,
        other: Option<&RawArray>,
        mut f: impl FnMut(Run) -> Result<()>,
    ) -> Result<()> {
        if self.axes.is_empty() {
            return Ok(());
        }
        let mut outer = self.walk_indices(other);
        let (sub_shape, sub_strides): (&[isize], &[isize]) = self
            .subspace
            .as_ref()
            .map_or((&[], &[]), |strides| (self.axes.sub_shape(), strides));
        let sub_other = other.map(|other| {
            (
                other.data,
                &other.strides[self.axes.nd_fancy..][..sub_shape.len()],
            )
        });
        let ops: SmallVec<[Operand<'_>; 2]> = std::iter::once((self.base, sub_strides))
            .chain(sub_other)
            .collect();
        let mut inner = Walk::c_order(sub_shape, &ops);
        let nindex = self.axes.axes.len();
        loop {
            let (ptrs, strides, n) = outer.run();
            for i in 0..n as isize {
                let mut offset = 0;
                for ((ptr, stride), axis) in ptrs.iter().zip(strides).zip(&self.axes.axes) {
                    // SAFETY: the loop stays within the index arrays, which are aligned.
                    let index = unsafe { ptr.offset(i * stride).cast::<isize>().read() };
                    // `f` may have changed the index since it was checked.
                    let Some(position) = Raise.position(index, axis.len) else {
                        return Err(index_out_of_bounds(index, axis.len, axis.number()));
                    };
                    offset += position * axis.stride;
                }
                let other_offset = other.map_or(0, |other| {
                    ptrs[nindex] as isize - other.data as isize + i * strides[nindex]
                });
                loop {
                    let (ptrs, strides, count) = inner.run();
                    f(Run {
                        item: ptrs[0].wrapping_offset(offset),
                        item_stride: strides[0],
                        other: ptrs.get(1).map_or(std::ptr::null_mut(), |ptr| {
                            ptr.wrapping_offset(other_offset)
                        }),
                        other_stride: strides.get(1).copied().unwrap_or(0),
                        count,
                    })?;
                    if !inner.advance() {
                        break;
                    }
                }
            }
            if !outer.advance() {
                return Ok(());
            }
        }
    }

    /// Whether there is only one index array to iterate over, which is what
    /// [`for_each_indexed_run`](Self::for_each_indexed_run) needs, or nothing at
    /// all, because an index without arrays selects a single element.
    pub fn is_single_index(&self) -> bool {
        self.axes.axes.len() <= 1 && self.subspace.is_none()
    }

    /// Calls `f` for runs of indices instead of selected elements, together with
    /// the elements of `other`, which must come from
    /// [`broadcast`](Self::broadcast). Only for a [single
    /// index](Self::is_single_index).
    pub fn for_each_indexed_run(
        &self,
        other: Option<&RawArray>,
        mut f: impl FnMut(IndexedRun) -> Result<()>,
    ) -> Result<()> {
        if !self.is_single_index() {
            return Err(Error::runtime("indexed loops need exactly one index array"));
        }
        if self.axes.is_empty() {
            return Ok(());
        }
        let Some(axis) = self.axes.axes.first() else {
            // NumPy also makes up an index for this case.
            return f(IndexedRun {
                base: self.base,
                stride: 0,
                len: 1,
                index: &0,
                index_stride: 0,
                other: other.map_or(std::ptr::null_mut(), |other| other.data),
                other_stride: 0,
                count: 1,
            });
        };
        let mut outer = self.walk_indices(other);
        // The loops rely on the indices, but another thread may change them. So they get copies.
        let mut positions = [0; 512];
        loop {
            let (ptrs, strides, count) = outer.run();
            for start in (0..count).step_by(positions.len()) {
                let count = positions.len().min(count - start);
                let positions = &mut positions[..count];
                positions.fill(0);
                let first = |i: usize| ptrs[i].wrapping_offset(start as isize * strides[i]);
                let indices = Line {
                    data: first(0),
                    stride: strides[0],
                };
                // SAFETY: the loop stays within the index array, which is aligned.
                unsafe { add_offsets(indices, axis.len, axis.number(), 1, positions)? };
                let (other, other_stride) = match strides.get(1) {
                    Some(&stride) => (first(1), stride),
                    None => (std::ptr::null_mut(), 0),
                };
                f(IndexedRun {
                    base: self.base,
                    stride: axis.stride,
                    len: axis.len,
                    index: positions.as_ptr(),
                    index_stride: INTP,
                    other,
                    other_stride,
                    count,
                })?;
            }
            if !outer.advance() {
                return Ok(());
            }
        }
    }

    /// Loops over the index arrays and `other` along their common dimensions.
    fn walk_indices(&self, other: Option<&RawArray>) -> Walk {
        let fancy = self.axes.nd_fancy;
        let indices = self
            .axes
            .axes
            .iter()
            .map(|axis| (axis.data, &axis.strides[..]));
        let ops: SmallVec<[Operand<'_>; 4]> = indices
            .chain(other.map(|other| (other.data, &other.strides[..fancy])))
            .collect();
        Walk::c_order(self.axes.fancy_shape(), &ops)
    }

    /// Writes the results back if the array had to be copied. Without calling
    /// this, as after an error, the original array then stays unchanged.
    ///
    /// # Safety
    /// As for [`new`](Self::new).
    pub unsafe fn finish(mut self) -> Result<()> {
        if let Some((copy, original)) = self.copy.take() {
            // SAFETY: forwarded; both arrays have the same shape and dtype.
            unsafe { assign_array(&original, &copy, None, Casting::Unsafe)? };
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::IndexItem;
    use super::*;
    use crate::dtype::DType;

    fn floats(data: &mut [f64], shape: &[isize]) -> RawArray {
        RawArray::contiguous(data.as_mut_ptr().cast(), shape, DType::of::<f64>(), true)
    }

    fn ints(data: &[isize], shape: &[isize]) -> IndexItem {
        IndexItem::Array(RawArray::contiguous(
            data.as_ptr() as *mut u8,
            shape,
            DType::intp(),
            false,
        ))
    }

    /// `np.add.at`
    fn add_at(array: &RawArray, items: Vec<IndexItem>, other: &RawArray) -> Result<()> {
        // SAFETY: the tests pass valid arrays.
        unsafe {
            let iter = MapIter::new(array, Index::new(&array.shape, items)?, Some(other))?;
            let other = iter.broadcast(other)?;
            iter.for_each_run(Some(&other), |run| {
                for i in 0..run.count as isize {
                    *run.item.offset(i * run.item_stride).cast::<f64>() +=
                        *run.other.offset(i * run.other_stride).cast::<f64>();
                }
                Ok(())
            })?;
            iter.finish()
        }
    }

    #[test]
    fn repeated_indices_accumulate() {
        let (mut a, mut b) = ([0.0; 4], [1.0, 10.0, 100.0]);
        add_at(
            &floats(&mut a, &[4]),
            vec![ints(&[1, 1, -1], &[3])],
            &floats(&mut b, &[3]),
        )
        .unwrap();
        assert_eq!(a, [0.0, 11.0, 0.0, 100.0]);
    }

    #[test]
    fn operands_follow_the_axes_of_the_result() {
        // np.add.at(np.zeros((2, 3)), (slice(None), [0, 2, 2]), [[1, 2, 3], [10, 20, 30]])
        let (mut a, mut b) = ([0.0; 6], [1.0, 2.0, 3.0, 10.0, 20.0, 30.0]);
        let all = IndexItem::Slice {
            start: None,
            stop: None,
            step: None,
        };
        let items = vec![all, ints(&[0, 2, 2], &[3])];
        add_at(&floats(&mut a, &[2, 3]), items, &floats(&mut b, &[2, 3])).unwrap();
        assert_eq!(a, [1.0, 0.0, 5.0, 10.0, 0.0, 50.0]);
    }

    #[test]
    fn extra_leading_axes_of_operands() {
        // np.add.at(np.zeros((3, 4)), (slice(None), 3), [[1, 2, 3]])
        let (mut a, mut b) = ([0.0; 12], [1.0, 2.0, 3.0]);
        let (raw, b) = (floats(&mut a, &[3, 4]), floats(&mut b, &[1, 3]));
        let all = IndexItem::Slice {
            start: None,
            stop: None,
            step: None,
        };
        add_at(&raw, vec![all, IndexItem::Integer(3)], &b).unwrap();
        // Only if axes are moved, though.
        let error = add_at(
            &raw,
            vec![ints(&[0, 1, 2], &[3]), IndexItem::Integer(3)],
            &b,
        );
        assert_eq!(
            error.unwrap_err().message(),
            "array is not broadcastable to correct shape"
        );
        assert_eq!([a[3], a[7], a[11]], [1.0, 2.0, 3.0]);
        assert_eq!(a.iter().sum::<f64>(), 6.0);
    }

    #[test]
    fn overlapping_operands_are_read_before_any_change() {
        // a = np.array([1., 2, 3]); np.add.at(a, [0, 1, 2], a[::-1])
        let mut a = [1.0, 2.0, 3.0];
        let array = floats(&mut a, &[3]);
        let reversed = RawArray::new(
            array.data.wrapping_add(16),
            &[3],
            &[-8],
            DType::of::<f64>(),
            true,
        );
        add_at(&array, vec![ints(&[0, 1, 2], &[3])], &reversed).unwrap();
        assert_eq!(a, [4.0, 4.0, 4.0]);
    }

    #[test]
    fn indexed_runs_repeat_the_other_operand() {
        let (mut a, mut b) = ([0.0; 6], [1.0, 2.0, 3.0]);
        let (a, b) = (floats(&mut a, &[6]), floats(&mut b, &[3]));
        let mut seen = vec![];
        unsafe {
            let index = Index::new(&[6], vec![ints(&[0, 1, 2, 3, 4, -1], &[2, 3])]).unwrap();
            let iter = MapIter::new(&a, index, Some(&b)).unwrap();
            assert!(iter.is_single_index());
            let b = iter.broadcast(&b).unwrap();
            iter.for_each_indexed_run(Some(&b), |run| {
                for i in 0..run.count as isize {
                    let index = *run.index.byte_offset(i * run.index_stride);
                    seen.push((index, *run.other.offset(i * run.other_stride).cast::<f64>()));
                }
                Ok(())
            })
            .unwrap();
        }
        assert_eq!(
            seen,
            [(0, 1.0), (1, 2.0), (2, 3.0), (3, 1.0), (4, 2.0), (-1, 3.0)]
        );
    }

    #[test]
    fn single_elements_have_an_indexed_run() {
        let mut a = [1.0, 2.0, 3.0];
        let a = floats(&mut a, &[3]);
        // SAFETY: the array is alive.
        unsafe {
            let index = Index::new(&[3], vec![IndexItem::Integer(-1)]).unwrap();
            let iter = MapIter::new(&a, index, None).unwrap();
            assert!(iter.is_single_index());
            let mut seen = vec![];
            iter.for_each_indexed_run(None, |run| {
                assert_eq!((run.count, *run.index), (1, 0));
                seen.push(*run.base.cast::<f64>());
                Ok(())
            })
            .unwrap();
            assert_eq!(seen, [3.0]);
            let index = Index::new(&[3], vec![IndexItem::Ellipsis]).unwrap();
            assert!(!MapIter::new(&a, index, None).unwrap().is_single_index());
        }
    }

    #[test]
    fn indices_without_arrays() {
        let (mut a, mut b) = ([0.0; 6], [5.0]);
        let (a_raw, b) = (floats(&mut a, &[2, 3]), floats(&mut b, &[]));
        add_at(
            &a_raw,
            vec![IndexItem::Integer(1), IndexItem::Integer(-1)],
            &b,
        )
        .unwrap();
        add_at(&a_raw, vec![IndexItem::Integer(0)], &b).unwrap();
        assert_eq!(a, [5.0, 5.0, 5.0, 0.0, 0.0, 5.0]);
    }

    #[test]
    fn errors() {
        let (mut a, mut b) = ([0.0; 12], [0.0; 24]);
        let a = floats(&mut a, &[3, 4]);
        let message =
            |items, other: &RawArray| add_at(&a, items, other).unwrap_err().message().to_string();
        let one = floats(&mut b, &[]);
        assert_eq!(
            message(vec![ints(&[0, 3], &[2])], &one),
            "index 3 is out of bounds for axis 0 with size 3"
        );
        assert_eq!(
            message(vec![ints(&[0, 1], &[1, 2]), ints(&[0, 1, 2], &[3])], &one),
            "shape mismatch: indexing arrays could not be broadcast together with shapes (1,2) (3,) "
        );
        let all = || IndexItem::Slice {
            start: None,
            stop: None,
            step: None,
        };
        assert_eq!(
            message(
                vec![all(), ints(&[0, 1], &[2])],
                &floats(&mut b, &[2, 3, 2])
            ),
            "array is not broadcastable to correct shape"
        );
    }
}
