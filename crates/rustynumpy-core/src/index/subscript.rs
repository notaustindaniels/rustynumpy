//! `arr[index]` and `arr[index] = value` (`array_subscript` and
//! `array_assign_subscript` in `mapping.c`, `mapiter_get` and `mapiter_set` in
//! `lowlevel_strided_loops.c.src`).

use super::argument::Input;
use super::boolean::Masked;
use super::copy::{CopyItem, Mover, is_like_uint, with_mover};
use super::fancy::{FancyAxes, FancyAxis, is_plain_intp, place_of_new_axes, swap_first_axes};
use super::indices::{Axis, Line, Raise, add_offsets, check_run, copy_indexed};
use super::nonzero::walk_strides;
use super::prepare::Index;
use super::view::{element, subspace};
use super::walk::{AxisPerm, Operand, Walk, compatible_strides, keep_order};
use super::{IndexKind, shares_memory};
use crate::alloc::{Allocated, sorted_stride_perm};
use crate::dims::{Dims, MAXDIMS, product, shape_string};
use crate::dtype::DType;
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::nditer::{DiscoverDType, IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::overlap::{trivial_stride, trivially_iterable};
use crate::raw::RawArray;
use crate::transfer::{LoopFlags, assign_array, to_new};
use crate::{errstate, index::prepare::Entry};
use smallvec::SmallVec;

/// What an index refers to, from [`Index::select`].
pub enum Selection<'a> {
    /// A single element. NumPy returns it as a scalar, and assigns to it with the
    /// rules for scalars (`PyArray_Pack`).
    Element(*mut u8),
    /// A view of the array.
    View(RawArray),
    /// Integers given as 0-d arrays make a view behave like index arrays:
    /// `arr[index]` is a copy of it in [`Order::Keep`]. Assignments change the
    /// array as with [`View`](Self::View).
    CopiedView(RawArray),
    /// The elements for which a boolean array is true.
    Masked(Masked<'a>),
    /// The elements selected by index arrays, possibly together with other
    /// entries.
    Fancy(Fancy<'a>),
}

/// The value of `arr[index]`.
#[derive(Debug)]
pub enum Subscript {
    /// The address of a single element, which NumPy returns as a scalar.
    Element(*mut u8),
    /// A view of the array.
    View(RawArray),
    /// A new array.
    New(Allocated),
}

impl Index {
    /// Evaluates integers and slices for `array`, whose shape must be the one
    /// the index was made for. Index arrays are only looked at when the result is
    /// used.
    pub fn select<'a>(&'a self, array: &'a RawArray) -> Result<Selection<'a>> {
        if self.kind == IndexKind::INTEGER {
            let index: Dims = self
                .entries
                .iter()
                .filter_map(|entry| match entry {
                    Entry::Integer(i) => Some(*i),
                    _ => None,
                })
                .collect();
            return Ok(Selection::Element(element(array, &index)?));
        }
        if self.kind == IndexKind::BOOL {
            return Ok(Selection::Masked(Masked::new(array, &self.arrays[0])));
        }
        if self.kind == IndexKind::FANCY {
            return Ok(Selection::Fancy(Fancy {
                array,
                index: self,
                subspace: None,
            }));
        }
        let view = subspace(self, array)?;
        Ok(if self.kind.contains(IndexKind::SCALAR_ARRAY) {
            Selection::CopiedView(view)
        } else if self.kind.contains(IndexKind::FANCY) {
            Selection::Fancy(Fancy {
                array,
                index: self,
                subspace: Some(view),
            })
        } else {
            Selection::View(view)
        })
    }
}

/// `array[index]`
///
/// # Safety
/// `array` and the index arrays must be readable. Arrays holding objects require
/// the host's interpreter lock.
pub unsafe fn get(array: &RawArray, index: Index) -> Result<Subscript> {
    // SAFETY: forwarded.
    unsafe {
        Ok(match index.select(array)? {
            Selection::Element(item) => Subscript::Element(item),
            Selection::View(view) => Subscript::View(view),
            Selection::CopiedView(view) => {
                Subscript::New(to_new(&view, &view.dtype.of_new_array(), Order::Keep)?)
            }
            Selection::Masked(masked) => Subscript::New(masked.get()?),
            Selection::Fancy(fancy) => {
                let mut array = fancy.get()?;
                if let Some(view) = fancy.in_result_order(&array) {
                    array.set_layout(&view.shape, &view.strides);
                }
                Subscript::New(array)
            }
        })
    }
}

/// `array[index] = value` for a value that is an array.
///
/// A single element is treated like a 0-d array here, whereas NumPy stores what
/// the value converts to as a scalar.
///
/// # Safety
/// As for [`get`]; `array` must also be writable.
pub unsafe fn set(array: &RawArray, index: Index, value: &RawArray) -> Result<()> {
    // SAFETY: forwarded.
    unsafe {
        match index.select(array)? {
            Selection::Element(item) => {
                let item = RawArray::scalar(item, array.dtype.clone());
                assign_array(&item, value, None, Casting::Unsafe)
            }
            Selection::View(view) | Selection::CopiedView(view) => {
                assign_array(&view, value, None, Casting::Unsafe)
            }
            Selection::Masked(masked) => masked.set(value),
            Selection::Fancy(fancy) => fancy.set(value, None),
        }
    }
}

/// Elements of an array selected by index arrays.
pub struct Fancy<'a> {
    array: &'a RawArray,
    index: &'a Index,
    /// The part of the array at position 0 of the indexed axes, unless there
    /// are no other axes.
    subspace: Option<RawArray>,
}

impl Fancy<'_> {
    /// A new array holding the selected elements. The dimensions of the index arrays come
    /// first in it, and [`in_result_order`](Self::in_result_order) moves them.
    ///
    /// # Safety
    /// The array and the index arrays must be readable. Arrays holding objects
    /// require the host's interpreter lock.
    pub unsafe fn get(&self) -> Result<Allocated> {
        // SAFETY: forwarded.
        unsafe {
            let arrays = &self.index.arrays;
            if let Some(indices) = self.only_array(arrays) {
                return self.get_along_axis(indices);
            }
            let axes = self.axes(arrays)?;
            let out = self.allocate(&axes)?;
            // All of them are checked while they are used, too, but the elements that one of several
            // arrays selects are no reason to report an index of another one first.
            if axes.axes.len() > 1 || axes.is_empty() {
                axes.check_indices(self.index, arrays)?;
            }
            if !axes.is_empty() {
                let mover = Mover::new(&self.array.dtype, &out.dtype, false, true)?;
                self.copy::<false>(&axes, &mover, &out, &out.strides)?;
            }
            Ok(out)
        }
    }

    /// A view of what [`get`](Self::get) has returned with all dimensions in their place
    /// (`PyArray_MapIterSwapAxes`), or `None` if they are there already.
    pub fn in_result_order(&self, array: &RawArray) -> Option<RawArray> {
        let before = place_of_new_axes(&self.index.entries);
        if before == 0 {
            return None;
        }
        let others = self.subspace.as_ref().map_or(0, RawArray::ndim);
        let perm = swap_first_axes(array.ndim() - others, before, array.ndim());
        Some(array.transpose(&perm))
    }

    /// Assigns `value`, broadcast and converted as necessary. All indices are
    /// checked before anything is written. If an element is selected more than
    /// once, the last value wins, going by NumPy's order of iteration.
    ///
    /// `discover` is needed for a value that holds objects if the dtype of the array has no
    /// unit (see [`IterOptions::discover_dtype`]).
    ///
    /// # Safety
    /// The array must be writable, `value` and the index arrays readable. Arrays
    /// holding objects require the host's interpreter lock.
    pub unsafe fn set(&self, value: &RawArray, discover: Option<&DiscoverDType<'_>>) -> Result<()> {
        // SAFETY: forwarded.
        unsafe {
            let copied;
            let mut source = value;
            if shares_memory(self.array, value) {
                copied = to_new(value, &value.dtype, Order::Any)?;
                source = &copied;
            }
            let copies = self.copy_overlapping()?;
            let arrays = copies.as_deref().unwrap_or(&self.index.arrays);
            if let Some(indices) = self.only_array(arrays)
                && source.dtype == self.array.dtype
                && (source.ndim() == 0 || is_iterated_alike(source, indices))
            {
                return self.set_along_axis(indices, source);
            }
            let axes = self.axes(arrays)?;
            let strides = axes.strides_for_value(source).ok_or_else(|| {
                Error::value(format!(
                    "shape mismatch: value array of shape {} could not be broadcast to indexing result of shape {}",
                    shape_string(&value.shape),
                    shape_string(&axes.result_shape())
                ))
            })?;
            self.check_count(&axes)?;
            axes.check_size()?;
            if self.inner().is_none() && source.dtype != self.array.dtype {
                return self.convert_and_set(&axes, arrays, source, &strides, discover);
            }
            axes.check_indices(self.index, arrays)?;
            self.scatter(&axes, source, &strides)
        }
    }

    /// Assigns values of another dtype to single elements. An iterator converts them in a
    /// buffer, so that nothing is written if one of the first few thousand is invalid. It also
    /// has its own idea of what to convert them to if the dtype has no unit: that of the values.
    ///
    /// # Safety
    /// As for [`set`](Self::set); neither the value nor the index arrays may overlap with the
    /// array. `strides` are those of the value in the order of iteration.
    unsafe fn convert_and_set(
        &self,
        axes: &FancyAxes,
        arrays: &[Input],
        value: &RawArray,
        strides: &[isize],
        discover: Option<&DiscoverDType<'_>>,
    ) -> Result<()> {
        let dtype = &self.array.dtype;
        let intp = DType::intp();
        let mut ops: SmallVec<[IterOperand; 4]> = self
            .index
            .positions()
            .map(|position| IterOperand {
                array: Some(RawArray::clone(&arrays[position])),
                flags: OpFlags::READONLY | OpFlags::NBO | OpFlags::ALIGNED,
                dtype: Some(intp.clone()),
            })
            .collect();
        let count = ops.len();
        // A value without axes is converted right away, but transposing it gives it some.
        let array = match value.ndim() == 0 && axes.consec == 0 {
            true => value.clone(),
            false => value.with_layout(axes.fancy_shape(), &strides[..axes.nd_fancy]),
        };
        ops.push(IterOperand {
            array: Some(array),
            flags: OpFlags::READONLY,
            dtype: Some(dtype.clone()),
        });
        let mut flags = IterFlags::EXTERNAL_LOOP
            | IterFlags::BUFFERED
            | IterFlags::DELAY_BUFALLOC
            | IterFlags::GROWINNER
            | IterFlags::REFS_OK
            | IterFlags::ZEROSIZE_OK;
        // NumPy guarantees logical order for the most common kind of index.
        let keep_direction = count == 1 && axes.nd_fancy == 1;
        flags.set(IterFlags::DONT_NEGATE_STRIDES, keep_direction);
        let options = IterOptions {
            discover_dtype: discover,
            ..IterOptions::default()
        };
        // SAFETY: forwarded.
        let mut iter = unsafe { NdIter::new(&ops, flags, Order::Keep, Casting::Unsafe, options)? };
        // SAFETY: as above.
        unsafe { axes.check_indices(self.index, arrays)? };
        let whole = [self.array, value]
            .iter()
            .all(|a| is_like_uint(a.data, &a.shape, &a.strides, a.itemsize()));
        let mover = Mover::new(&iter.dtypes()[count], dtype, self.array.is_aligned(), whole)?;
        if axes.is_empty() {
            return Ok(());
        }
        let may_raise = !iter.transfer_flags().contains(LoopFlags::NO_FP_ERRORS);
        errstate::checked("cast", may_raise || mover.may_raise(), || {
            iter.reset()?;
            loop {
                let run = (
                    iter.data_ptrs(),
                    iter.inner_strides(),
                    iter.inner_size() as usize,
                );
                // SAFETY: the iterator gives as many values as indices.
                unsafe {
                    with_mover!(&mover, item => {
                        copy_run::<_, true>(item, run, self.base(), &axes.axes)?
                    });
                }
                if !iter.iternext()? {
                    return Ok(());
                }
            }
        })
    }

    /// Like [`set`](Self::set) for a value that is not an array but fits into
    /// one, such as a nested list assigned to an array of objects. NumPy does not
    /// convert it on its own because the shape could not be found out. `fill`
    /// gets a new array with the shape of the selection and has to assign the
    /// value to it.
    ///
    /// # Safety
    /// As for [`set`](Self::set).
    pub unsafe fn set_with(&self, fill: impl FnOnce(&RawArray) -> Result<()>) -> Result<()> {
        // SAFETY: forwarded.
        unsafe {
            let copies = self.copy_overlapping()?;
            let arrays = copies.as_deref().unwrap_or(&self.index.arrays);
            let axes = self.axes(arrays)?;
            let value = self.allocate(&axes)?;
            fill(self.in_result_order(&value).as_ref().unwrap_or(&value))?;
            axes.check_indices(self.index, arrays)?;
            self.scatter(&axes, &value, &value.strides)
        }
    }

    /// The index array, if there is just one and a single loop goes through its
    /// indices as they are. That is a lot cheaper to set up than a [`Walk`].
    fn only_array<'a>(&self, arrays: &'a [Input]) -> Option<&'a RawArray> {
        let [Entry::Fancy { .. }] = self.index.entries[..] else {
            return None;
        };
        let indices = &*arrays[0];
        (is_plain_intp(indices) && trivially_iterable(indices)).then_some(indices)
    }

    /// The axis that the [only](Self::only_array) index array refers to.
    fn only_axis(&self) -> Axis {
        let items = Line {
            data: self.array.data,
            stride: self.array.strides[0],
        };
        Axis {
            items,
            len: self.array.shape[0],
            number: Some(0),
        }
    }

    /// [`get`](Self::get) for the [only](Self::only_array) index array
    /// (`mapiter_trivial_get`).
    unsafe fn get_along_axis(&self, indices: &RawArray) -> Result<Allocated> {
        let fortran = indices.is_f_contiguous() && !indices.is_c_contiguous();
        let order = if fortran { Order::F } else { Order::C };
        let dtype = &self.array.dtype;
        let out = Allocated::uninit(&indices.shape, dtype.of_new_array(), order)?;
        let mover = Mover::new(dtype, &out.dtype, false, true)?;
        let to = Line {
            data: out.data,
            stride: out.itemsize() as isize,
        };
        // SAFETY: forwarded; there is room for one element per index.
        unsafe {
            with_mover!(&mover, item => {
                copy_along_axis::<_, false>(item, single_line(indices), indices.size(), self.only_axis(), to)
            })?;
        }
        Ok(out)
    }

    /// [`set`](Self::set) for the [only](Self::only_array) index array and a value
    /// of the array's own dtype, which has no dimensions or is
    /// [iterated alike](is_iterated_alike) (`mapiter_trivial_set`).
    unsafe fn set_along_axis(&self, indices: &RawArray, value: &RawArray) -> Result<()> {
        let mover = self.mover_from(value)?;
        let (axis, n, line) = (self.only_axis(), indices.size(), single_line(indices));
        // SAFETY: forwarded.
        unsafe {
            check_run(line, n, axis.len, axis.number)?;
            with_mover!(&mover, item => {
                copy_along_axis::<_, true>(item, line, n, axis, single_line(value))
            })
        }
    }

    /// The way from elements of `value` to single elements of the array.
    fn mover_from(&self, value: &RawArray) -> Result<Mover> {
        let whole = self.inner().is_none()
            && [self.array, value]
                .iter()
                .all(|a| is_like_uint(a.data, &a.shape, &a.strides, a.itemsize()));
        let aligned = self.array.is_copy_aligned() && value.is_copy_aligned();
        Mover::new(&value.dtype, &self.array.dtype, aligned, whole)
    }

    unsafe fn axes(&self, arrays: &[Input]) -> Result<FancyAxes> {
        // SAFETY: forwarded.
        unsafe { FancyAxes::new(self.index, arrays, self.array, self.subspace.as_ref()) }
    }

    /// The index arrays with copies of those that may change along with the
    /// array, or `None` if there are not any.
    unsafe fn copy_overlapping(&self) -> Result<Option<SmallVec<[Input; 1]>>> {
        let arrays = &self.index.arrays;
        let overlaps =
            |array: &Input| matches!(array, Input::Given(raw) if shares_memory(self.array, raw));
        if !arrays.iter().any(overlaps) {
            return Ok(None);
        }
        let copy = |array: &Input| {
            Ok(if overlaps(array) {
                // SAFETY: forwarded.
                Input::Made(unsafe { to_new(array, &array.dtype, Order::C)? })
            } else {
                Input::Given(RawArray::clone(array))
            })
        };
        arrays.iter().map(copy).collect::<Result<_>>().map(Some)
    }

    /// The subspace if it has to be iterated over. One with a single element only
    /// has an effect on the shape.
    fn inner(&self) -> Option<&RawArray> {
        self.subspace
            .as_ref()
            .filter(|subspace| subspace.size() != 1)
    }

    /// NumPy's iterator has to have room for the values besides the index arrays.
    fn check_count(&self, axes: &FancyAxes) -> Result<()> {
        if self.inner().is_none() && axes.axes.len() > MAXDIMS - 1 {
            return Err(Error::index(format!(
                "when no subspace is given, the number of index arrays cannot be above {}, but {} index arrays found",
                MAXDIMS - 1,
                axes.axes.len()
            )));
        }
        Ok(())
    }

    /// An array for the selected elements in the memory layout of NumPy's
    /// results, but with the axes in the order of iteration.
    fn allocate(&self, axes: &FancyAxes) -> Result<Allocated> {
        let dtype = self.array.dtype.of_new_array();
        // New elements for strings without a size have one, but NumPy calculates the
        // strides before that.
        let itemsize = self.array.dtype.itemsize() as isize;
        let Some(subspace) = &self.subspace else {
            self.check_count(axes)?;
            axes.check_size()?;
            let perm = keep_order(axes.nd_fancy, axes.axes.iter().map(|axis| &axis.key[..]));
            let strides = compatible_strides(&perm, &axes.shape, itemsize);
            return Allocated::with_strides(&axes.shape, &strides, dtype, false);
        };
        let perm = match self.inner() {
            Some(_) => (0..axes.nd_fancy).rev().collect::<AxisPerm>(),
            None => keep_order(axes.nd_fancy, axes.axes.iter().map(|axis| &axis.key[..])),
        };
        let block = itemsize.wrapping_mul(product(&subspace.shape));
        let mut strides = compatible_strides(&perm, axes.fancy_shape(), block);
        strides.resize(axes.shape.len(), 0);
        let mut stride = itemsize;
        for &axis in sorted_stride_perm(&subspace.strides).iter().rev() {
            strides[axes.nd_fancy + axis] = stride;
            stride = stride.wrapping_mul(subspace.shape[axis]);
        }
        let out = Allocated::with_strides(&axes.shape, &strides, dtype, false)?;
        self.check_count(axes)?;
        axes.check_size()?;
        Ok(out)
    }

    /// Writes values to the selected elements. `strides` are those of `value` in
    /// the order of iteration.
    ///
    /// # Safety
    /// As for [`set`](Self::set); the array must not overlap with the value or the
    /// index arrays.
    unsafe fn scatter(&self, axes: &FancyAxes, value: &RawArray, strides: &[isize]) -> Result<()> {
        let mover = self.mover_from(value)?;
        if axes.is_empty() {
            return Ok(());
        }
        // With a subspace, NumPy looks for errors even if the cast says that it raises none.
        // Those of objects, which have been reported one by one, come up again.
        let may_raise = self.inner().is_some() || mover.may_raise();
        // SAFETY: forwarded.
        errstate::checked("cast", may_raise, || unsafe {
            self.copy::<true>(axes, &mover, value, strides)
        })
    }

    /// Loops over index arrays and another operand without a subspace, in the
    /// order in which `nditer` does it. `SET` as for [`copy`](Self::copy).
    fn walk_items<const SET: bool>(
        &self,
        axes: &FancyAxes,
        other: *mut u8,
        strides: &[isize],
    ) -> Walk {
        let strides = &strides[..axes.nd_fancy];
        let shape = axes.fancy_shape();
        // The stride along an axis of length 1 has no meaning.
        let key: Dims = shape
            .iter()
            .zip(strides)
            .map(|(&len, &stride)| if len == 1 { 0 } else { stride })
            .collect();
        let keys: SmallVec<[&[isize]; 4]> = axes
            .axes
            .iter()
            .map(|axis| &axis.key[..])
            .chain([&key[..]])
            .collect();
        // NumPy guarantees logical order for the most common kind of index. It
        // also never reverses axes if the iterator makes the result by itself.
        let keep_direction =
            axes.axes.len() == 1 && axes.nd_fancy == 1 || !SET && self.subspace.is_none();
        Walk::keep_order(
            shape,
            &keys,
            keep_direction,
            &operands(axes, other, strides),
        )
    }

    /// Address of the elements at position 0 of all indexed axes.
    fn base(&self) -> *mut u8 {
        self.subspace.as_ref().unwrap_or(self.array).data
    }

    /// Copies the selected elements to `other`, or from there to the selected
    /// elements if `SET`. `strides` describes `other` in the order of iteration.
    ///
    /// # Safety
    /// As for [`get`](Self::get) or [`set`](Self::set).
    unsafe fn copy<const SET: bool>(
        &self,
        axes: &FancyAxes,
        mover: &Mover,
        other: &RawArray,
        strides: &[isize],
    ) -> Result<()> {
        let base = self.base();
        let Some(subspace) = self.inner() else {
            let mut walk = self.walk_items::<SET>(axes, other.data, strides);
            // SAFETY: all operands were broadcast to the shape of the loop.
            return unsafe {
                with_mover!(mover, item => copy_items::<_, SET>(item, &mut walk, base, &axes.axes))
            };
        };
        let (outer_strides, inner_strides) = strides.split_at(axes.nd_fancy);
        let mut outer = Walk::c_order(
            axes.fancy_shape(),
            &operands(axes, other.data, outer_strides),
        );
        let key: Dims = subspace
            .shape
            .iter()
            .zip(inner_strides)
            .map(|(&len, &stride)| if len == 1 { 0 } else { stride })
            .collect();
        let mut inner = Walk::keep_order(
            &subspace.shape,
            &[&walk_strides(subspace), &key],
            false,
            &[(base, &subspace.strides), (other.data, inner_strides)],
        );
        if let (Mover::Bytes(size), (ptrs, strides, n)) = (mover, inner.run())
            && inner.is_one_run()
            && strides.iter().all(|&stride| stride == *size as isize)
        {
            // The subspace is a block of memory on both sides, which can be
            // copied like one big element.
            let block = Mover::Bytes(size * n);
            let (base, shift) = (ptrs[0], ptrs[1] as isize - other.data as isize);
            outer.shift(axes.axes.len(), shift);
            // SAFETY: as above.
            return unsafe {
                with_mover!(&block, item => copy_items::<_, SET>(item, &mut outer, base, &axes.axes))
            };
        }
        // SAFETY: as above.
        unsafe {
            with_mover!(mover, item => {
                let mut copy = |offsets: &[isize], ptr: *mut u8, stride: isize| {
                    for (i, &offset) in offsets.iter().enumerate() {
                        let shift = ptr as isize - other.data as isize + i as isize * stride;
                        loop {
                            let (ptrs, strides, n) = inner.run();
                            let selected = ptrs[0].wrapping_offset(offset);
                            let other = ptrs[1].wrapping_offset(shift);
                            if SET {
                                item.run(other, strides[1], selected, strides[0], n)?;
                            } else {
                                item.run(selected, strides[0], other, strides[1], n)?;
                            }
                            if !inner.advance() {
                                break;
                            }
                        }
                    }
                    Ok(())
                };
                loop {
                    for_each_block(outer.run(), &axes.axes, &mut [0; BLOCK], &mut copy)?;
                    if !outer.advance() {
                        return Ok(());
                    }
                }
            })
        }
    }
}

/// The elements of a [trivially iterable](trivially_iterable) array in the order of
/// memory.
fn single_line(array: &RawArray) -> Line {
    Line {
        data: array.data,
        stride: trivial_stride(array),
    }
}

/// Whether the [single lines](single_line) of two arrays, of which the second is
/// trivially iterable, have corresponding elements at the same places
/// (`PyArray_EQUIVALENTLY_ITERABLE`).
fn is_iterated_alike(a: &RawArray, b: &RawArray) -> bool {
    a.shape == b.shape
        && (a.ndim() == 1
            || a.is_c_contiguous() && b.is_c_contiguous()
            || a.is_f_contiguous() && b.is_f_contiguous())
}

/// Copies elements from an axis to `other`, or the other way around if `SET`. This
/// checks the indices whether or not that has been done, because it hardly takes
/// any time.
///
/// # Safety
/// The indices must be readable and aligned, and the elements valid on both
/// sides.
#[inline]
pub(super) unsafe fn copy_along_axis<I: CopyItem, const SET: bool>(
    item: &I,
    indices: Line,
    n: usize,
    axis: Axis,
    other: Line,
) -> Result<()> {
    // SAFETY: forwarded.
    unsafe {
        copy_indexed::<_, SET>(Raise, indices, n, axis, other, I::SIZE, |from, to| {
            item.copy(from, to)
        })
    }
}

/// Number of elements whose offsets are worked out together.
const BLOCK: usize = 128;

/// The index arrays, followed by another operand.
fn operands<'a>(
    axes: &'a FancyAxes,
    other: *mut u8,
    strides: &'a [isize],
) -> SmallVec<[Operand<'a>; 4]> {
    let indices = axes.axes.iter().map(|axis| (axis.data, &axis.strides[..]));
    indices.chain([(other, strides)]).collect()
}

/// An inner loop: a pointer and a stride for each operand, and the number of elements.
type Run<'a> = (&'a [*mut u8], &'a [isize], usize);

/// Turns the indices of an inner loop into offsets from position 0, some at a time, and hands
/// them to `f` together with a pointer to the corresponding elements of the operand that
/// follows the index arrays, and the stride between them.
///
/// # Safety
/// The index arrays must be readable.
#[inline]
unsafe fn for_each_block(
    (ptrs, strides, n): Run<'_>,
    axes: &[FancyAxis],
    offsets: &mut [isize; BLOCK],
    mut f: impl FnMut(&[isize], *mut u8, isize) -> Result<()>,
) -> Result<()> {
    let mut start = 0;
    while start < n {
        let count = BLOCK.min(n - start);
        let offsets = &mut offsets[..count];
        offsets.fill(0);
        for (axis, (ptr, &stride)) in axes.iter().zip(ptrs.iter().zip(strides)) {
            // SAFETY: within the index array.
            unsafe {
                let data = ptr.offset(start as isize * stride);
                let indices = Line { data, stride };
                add_offsets(indices, axis.len, axis.number(), axis.stride, offsets)?;
            }
        }
        let stride = strides[axes.len()];
        f(
            offsets,
            ptrs[axes.len()].wrapping_offset(start as isize * stride),
            stride,
        )?;
        start += count;
    }
    Ok(())
}

/// Copies single elements between where the index arrays point and the last
/// operand of an inner loop.
///
/// # Safety
/// As for [`for_each_block`]; the elements must be valid on both sides.
unsafe fn copy_run<I: CopyItem, const SET: bool>(
    item: &I,
    run: Run<'_>,
    base: *mut u8,
    axes: &[FancyAxis],
) -> Result<()> {
    if let [axis] = axes {
        let (ptrs, strides, n) = run;
        let [indices, other] = [0, 1].map(|i| Line {
            data: ptrs[i],
            stride: strides[i],
        });
        let items = Line {
            data: base,
            stride: axis.stride,
        };
        let axis = Axis {
            items,
            len: axis.len,
            number: axis.number(),
        };
        // SAFETY: forwarded.
        return unsafe { copy_along_axis::<_, SET>(item, indices, n, axis, other) };
    }
    let copy = |offsets: &[isize], other: *mut u8, stride| {
        for (i, &offset) in offsets.iter().enumerate() {
            // SAFETY: forwarded; the offsets lead to elements of the array.
            unsafe {
                let selected = base.offset(offset);
                let other = other.offset(i as isize * stride);
                if SET {
                    item.copy(other, selected)?;
                } else {
                    item.copy(selected, other)?;
                }
            }
        }
        Ok(())
    };
    // SAFETY: forwarded.
    unsafe { for_each_block(run, axes, &mut [0; BLOCK], copy) }
}

/// [`copy_run`] for all inner loops of `walk`.
///
/// # Safety
/// As for [`copy_run`].
unsafe fn copy_items<I: CopyItem, const SET: bool>(
    item: &I,
    walk: &mut Walk,
    base: *mut u8,
    axes: &[FancyAxis],
) -> Result<()> {
    loop {
        // SAFETY: forwarded.
        unsafe { copy_run::<_, SET>(item, walk.run(), base, axes)? };
        if !walk.advance() {
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::IndexItem;
    use super::super::testing::*;
    use super::*;
    use IndexItem::{Bool, Converted, Ellipsis, Integer, NewAxis};

    /// Checks `np.arange(24).reshape(2, 3, 4)[items]`, which must be a new array.
    #[track_caller]
    fn check<const N: usize>(
        items: impl Fn() -> Vec<IndexItem>,
        shape: &[isize],
        strides: &[isize],
        expected: [i64; N],
    ) {
        both_ways(&arange(&[2, 3, 4]), |array| {
            let result = match subscript(array, items()).unwrap() {
                Subscript::New(result) => result,
                other => panic!("{other:?}"),
            };
            assert_array(&result, shape, strides, expected);
        });
    }

    #[test]
    fn dimensions_of_index_arrays_come_first_or_replace_them() {
        let i = |values: &'static [isize]| array(values, &[values.len() as isize]);
        // a[[0, 1], [2, 0]]
        let rows = [8, 9, 10, 11, 12, 13, 14, 15];
        check(|| vec![i(&[0, 1]), i(&[2, 0])], &[2, 4], &[32, 8], rows);
        // a[:, [2, 0]]
        let expected = [8, 9, 10, 11, 0, 1, 2, 3, 20, 21, 22, 23, 12, 13, 14, 15];
        check(
            || vec![all(), i(&[2, 0])],
            &[2, 2, 4],
            &[32, 64, 8],
            expected,
        );
        // a[:, [2, 0], [1, 1]]
        let items = || vec![all(), i(&[2, 0]), i(&[1, 1])];
        check(items, &[2, 2], &[8, 16], [9, 1, 21, 13]);
        // a[[1, 0], :, [3, 1]]
        let items = || vec![i(&[1, 0]), all(), i(&[3, 1])];
        check(items, &[2, 3], &[24, 8], [15, 19, 23, 1, 5, 9]);
        // a[[1, 0], 1, [3, 1]]
        let items = || vec![i(&[1, 0]), Integer(1), i(&[3, 1])];
        check(items, &[2], &[8], [19, 5]);
        // a[[1, 0], None, [2, 1]]
        let items = || vec![i(&[1, 0]), NewAxis, i(&[2, 1])];
        let expected = [20, 21, 22, 23, 4, 5, 6, 7];
        check(items, &[2, 1, 4], &[32, 8, 8], expected);
        // a[..., None, [3, 1]]
        let items = || vec![Ellipsis, NewAxis, i(&[3, 1])];
        let expected = [3, 1, 7, 5, 11, 9, 15, 13, 19, 17, 23, 21];
        check(items, &[2, 3, 1, 2], &[24, 8, 8, 48], expected);
    }

    #[test]
    fn index_arrays_broadcast() {
        // a[[[0], [1]], [2, 0, 1]]
        let items = || vec![array(&[0, 1], &[2, 1]), array(&[2, 0, 1], &[3])];
        let expected = [2, 0, 1, 5, 3, 4]
            .into_iter()
            .flat_map(|row| row * 4..row * 4 + 4);
        let expected: [i64; 24] = Vec::from_iter(expected).try_into().unwrap();
        check(items, &[2, 3, 4], &[96, 32, 8], expected);
    }

    #[test]
    fn boolean_arrays_select_along_their_axes() {
        // a[[[True, False, True], [False, True, False]]]
        let mask = || array(&[true, false, true, false, true, false], &[2, 3]);
        let expected = [0, 1, 2, 3, 8, 9, 10, 11, 16, 17, 18, 19];
        check(|| vec![mask()], &[3, 4], &[32, 8], expected);
        // a[:, [True, False, True], 1]
        let items = || vec![all(), array(&[true, false, true], &[3]), Integer(1)];
        check(items, &[2, 2], &[8, 16], [1, 9, 13, 21]);
        // a[True, 1]
        let expected = std::array::from_fn(|i| i as i64 + 12);
        let items = || vec![Bool(true), Integer(1)];
        check::<12>(items, &[1, 3, 4], &[96, 32, 8], expected);
        // a[False]
        check(|| vec![Bool(false)], &[0, 2, 3, 4], &[0, 0, 0, 0], []);
    }

    /// The result has its axes in the same order as the index, the part that is
    /// not indexed by arrays in the order of the array.
    #[test]
    fn memory_layout_follows_the_operands() {
        // a[np.array([[0, 1, 1], [1, 0, 0]], order='F'), 0, 0]
        let index = || {
            let index = view(&[0isize, 1, 1, 0, 1, 0], &[2, 3]);
            IndexItem::Array(RawArray::new(
                index.data,
                &[2, 3],
                &[8, 16],
                index.dtype,
                false,
            ))
        };
        let items = || vec![index(), Integer(0), Integer(0)];
        check(items, &[2, 3], &[8, 16], [0, 12, 12, 12, 0, 0]);
        // np.arange(5)[index]
        let result = subscript(&arange(&[5]), vec![index()]);
        let Subscript::New(result) = result.unwrap() else {
            panic!();
        };
        assert_array(&result, &[2, 3], &[8, 16], [0, 1, 1, 1, 0, 0]);
        // a.T[[1, 3]]
        let a = arange(&[2, 3, 4]);
        let items = vec![array(&[1isize, 3], &[2])];
        let result = subscript(&a.transpose(&[2, 1, 0]), items);
        let Subscript::New(result) = result.unwrap() else {
            panic!();
        };
        let expected = [1, 13, 5, 17, 9, 21, 3, 15, 7, 19, 11, 23];
        assert_array(&result, &[2, 3, 2], &[48, 8, 24], expected);
    }

    #[test]
    fn arrays_without_dimensions_make_a_copy() {
        // a[np.array(1), :, ::2]
        let items = || vec![array(&[1isize], &[]), all(), slice(None, None, 2)];
        let expected = [12, 14, 16, 18, 20, 22];
        check(items, &[3, 2], &[16, 8], expected);
        // a[np.array(1), 2, 3]
        let a = arange(&[2, 3, 4]);
        let items = vec![array(&[1isize], &[]), Integer(2), Integer(3)];
        let Subscript::Element(item) = subscript(&a, items).unwrap() else {
            panic!();
        };
        assert_eq!(item, a.data.wrapping_add(23 * 8));
    }

    #[test]
    fn views() {
        // a[1, ..., None, ::-2]
        let array = arange(&[2, 3, 4]);
        let items = vec![Integer(1), Ellipsis, NewAxis, slice(None, None, -2)];
        let Subscript::View(view) = subscript(&array, items).unwrap() else {
            panic!();
        };
        assert_array(&view, &[3, 1, 2], &[32, 0, -16], [15, 13, 19, 17, 23, 21]);
        assert_eq!(view.data, array.data.wrapping_add(15 * 8));
        assert!(view.is_writeable());
        // a[5:2, 1] points to the start of the axis.
        let items = vec![slice(5, 2, None), Integer(1)];
        let Subscript::View(view) = subscript(&array, items).unwrap() else {
            panic!();
        };
        assert_array(&view, &[0, 4], &[96, 8], []);
        assert_eq!(view.data, array.data.wrapping_add(4 * 8));
    }

    #[test]
    fn errors_come_in_the_order_of_numpys() {
        let a = arange(&[2, 3, 4]);
        let error = |items| message(subscript(&a, items)).1;
        let i = |values: &'static [isize]| array(values, &[values.len() as isize]);
        assert_eq!(
            error(vec![all(), i(&[0, -4])]),
            "index -4 is out of bounds for axis 1 with size 3"
        );
        assert_eq!(
            error(vec![i(&[0, 1]), array(&[0, 1, 1], &[3, 1]), i(&[1, 2, 3])]),
            "shape mismatch: indexing arrays could not be broadcast together with shapes (2,) (3,1) (3,) "
        );
        // Integers and slices are evaluated before index arrays.
        assert_eq!(
            error(vec![i(&[5]), Integer(7)]),
            "index 7 is out of bounds for axis 1 with size 3"
        );
        assert_eq!(
            error(vec![i(&[5]), slice(None, None, 0)]),
            "slice step cannot be zero"
        );
        // Without any index, integers still have to be in bounds.
        assert_eq!(
            error(vec![array(&[] as &[isize], &[0, 3]), Integer(5)]),
            "index 5 is out of bounds for axis 1 with size 3"
        );
        assert_eq!(
            error(vec![array(&[0.5], &[1])]),
            "arrays used as indices must be of integer (or boolean) type"
        );
        // Axes are not reversed to follow the memory, not even if the elements
        // have no size.
        let rows = view(&[0isize, -4, 6, -2], &[2, 2]);
        let last_row = rows.data.wrapping_add(16);
        let backwards = RawArray::new(last_row, &[2, 2], &[-16, 8], rows.dtype.clone(), false);
        for dtype in ["V0", "i8"] {
            let memory = [0i64; 3];
            let dtype = dtype.parse().unwrap();
            let array = RawArray::contiguous(memory.as_ptr() as *mut u8, &[3], dtype, false);
            assert_eq!(
                message(subscript(&array, vec![IndexItem::Array(backwards.clone())])).1,
                "index 6 is out of bounds for axis 0 with size 3"
            );
        }
        let from_list = Converted(view(&[0.5], &[1]));
        assert_eq!(
            error(vec![from_list]),
            "only integers, slices (`:`), ellipsis (`...`), numpy.newaxis (`None`) and integer or boolean \
             arrays are valid indices"
        );
    }

    /// Assigns to a copy of `np.arange(24).reshape(2, 3, 4)` and returns the
    /// positions and values of the elements that were changed.
    fn assign(items: Vec<IndexItem>, value: &RawArray) -> Result<Vec<(usize, i64)>> {
        let array = arange(&[2, 3, 4]);
        // SAFETY: tests pass valid arrays.
        let result = unsafe { set(&array, Index::new(&array.shape, items)?, value) };
        let changed = values::<i64>(&array)
            .into_iter()
            .enumerate()
            .filter(|&(i, value)| value != i as i64)
            .collect::<Vec<_>>();
        assert!(result.is_ok() || changed.is_empty());
        result.map(|()| changed)
    }

    #[test]
    fn converted_indices_keep_broadcast_strides() {
        let index = view(&[0i16, 1], &[2, 1]).broadcast_to(&[2, 3]).unwrap();
        let value = view(&[11i64, 12, 13, 14, 15, 16], &[2, 3]);
        let items = vec![Integer(0), Integer(0), IndexItem::Array(index)];
        assert_eq!(assign(items, &value).unwrap(), [(0, 13), (1, 16)]);
    }

    #[test]
    fn broadcast_index_overflow_precedes_the_empty_axis() {
        let count = 1isize << (isize::BITS - 3);
        let index = view(&[0i8], &[]).broadcast_to(&[count]).unwrap();
        let target = zeros(&[1, 8, 0]);
        let value = view(&[1i64], &[]);
        // SAFETY: the broadcast view refers to a live scalar, the target is empty.
        let result = unsafe {
            let key = Index::new(&target.shape, [IndexItem::Array(index)]).unwrap();
            set(&target, key, &value)
        };
        assert_eq!(
            message(result).1,
            "advanced indexing operation result is too large"
        );
    }

    #[test]
    fn the_last_value_wins() {
        let zero = || Integer(0);
        // a[0, 0, [1, 1, 1]] = [7, 8, 9]
        let index = array(&[1isize, 1, 1], &[3]);
        let value = view(&[7i64, 8, 9], &[3]);
        let changed = assign(vec![zero(), zero(), index], &value);
        assert_eq!(changed.unwrap(), [(1, 9)]);
        // a[0, [1, 1]] = [[1], [2]]
        let index = array(&[1isize, 1], &[2]);
        let changed = assign(vec![zero(), index], &view(&[1i64, 2], &[2, 1]));
        assert_eq!(changed.unwrap(), [(4, 2), (5, 2), (6, 2), (7, 2)]);
        // A value in Fortran order does not change the order of a C index ...
        let value = view(&[5i64, 7, 6, 8], &[2, 2]).transpose(&[1, 0]);
        let index = array(&[1isize, 1, 1, 2], &[2, 2]);
        let changed = assign(vec![zero(), zero(), index], &value);
        assert_eq!(changed.unwrap(), [(1, 7), (2, 8)]);
    }

    #[test]
    fn values_are_broadcast_and_converted() {
        // a[0, 0, [0, 1]] = np.full((1, 1, 2), 5.5)
        let index = || array(&[0isize, 1], &[2]);
        let changed = assign(
            vec![Integer(0), Integer(0), index()],
            &view(&[5.5, 5.5], &[1, 1, 2]),
        );
        assert_eq!(changed.unwrap(), [(0, 5), (1, 5)]);
        // a[:, [2, 0], 0] = [[100, 200], [300, 400]]
        let changed = assign(
            vec![all(), array(&[2isize, 0], &[2]), Integer(0)],
            &view(&[100i64, 200, 300, 400], &[2, 2]),
        );
        let expected = [(0, 200), (8, 100), (12, 400), (20, 300)];
        assert_eq!(changed.unwrap(), expected);
        let zeros = [0i64; 20];
        assert_eq!(
            message(assign(vec![all(), index()], &view(&zeros[..12], &[3, 4]))).1,
            "shape mismatch: value array of shape (3,4) could not be broadcast to indexing result of shape \
             (2,2,4)"
        );
        assert_eq!(
            message(assign(vec![index(), index()], &view(&zeros, &[4, 5]))).1,
            "shape mismatch: value array of shape (4,5) could not be broadcast to indexing result of shape \
             (2,4)"
        );
    }

    #[test]
    fn nothing_is_written_if_an_index_is_out_of_bounds() {
        for value in [&view(&[7i64, 8], &[2]), &view(&[7.0, 8.0], &[2])] {
            let items = vec![Integer(0), Integer(0), array(&[1isize, 4], &[2])];
            assert_eq!(
                message(assign(items, value)).1,
                "index 4 is out of bounds for axis 2 with size 4"
            );
        }
    }

    #[test]
    fn overlapping_operands_are_copied() {
        // a = np.arange(6); a[[1, 2, 3, 4, 5]] = a[:-1]
        let a = arange(&[6]);
        let value = RawArray::new(a.data, &[5], &[8], a.dtype.clone(), false);
        let index = array(&[1isize, 2, 3, 4, 5], &[5]);
        // SAFETY: valid arrays.
        unsafe { set(&a, Index::new(&[6], [index]).unwrap(), &value).unwrap() };
        assert_eq!(values::<i64>(&a), [0, 0, 1, 2, 3, 4]);
        // a = np.array([2, 0, 1, 3]); a[a] = [10, 11, 12, 13]
        let mut data = [2isize, 0, 1, 3];
        let a = view_mut(&mut data, &[4]);
        let index = IndexItem::Array(a.clone());
        let value = view(&[10i64, 11, 12, 13], &[4]);
        // SAFETY: as above.
        unsafe { set(&a, Index::new(&[4], [index]).unwrap(), &value).unwrap() };
        assert_eq!(data, [11, 12, 10, 13]);
    }

    /// Values pass through a buffer of 8192 elements, so that this many are
    /// written before NumPy finds the first one that cannot be converted.
    #[test]
    fn conversions_happen_in_batches() {
        for bad in [8191, 8192] {
            let mut text = vec![b'1'; 10000];
            text[bad] = b'x';
            let value =
                RawArray::contiguous(text.as_mut_ptr(), &[10000], "S1".parse().unwrap(), false);
            let mut data = vec![0i8; 10000];
            let array = view_mut(&mut data, &[10000]);
            let positions: Vec<isize> = (0..10000).collect();
            let index = IndexItem::Array(view(&positions, &[10000]));
            // SAFETY: valid arrays.
            let result = unsafe { set(&array, Index::new(&[10000], [index]).unwrap(), &value) };
            assert_eq!(message(result).0, crate::ErrorKind::Value);
            let written = if bad == 8192 { 8192 } else { 0 };
            assert_eq!(data.iter().filter(|&&x| x == 1).count(), written);
        }
    }

    #[test]
    fn values_can_be_filled_in_later() {
        // a[:, [2, 0], 0] = something that is assigned to an array of shape (2, 2)
        let a = arange(&[2, 3, 4]);
        let items = vec![all(), array(&[2isize, 0], &[2]), Integer(0)];
        // SAFETY: valid arrays.
        unsafe {
            let index = Index::new(&a.shape, items).unwrap();
            let Selection::Fancy(fancy) = index.select(&a).unwrap() else {
                panic!();
            };
            fancy
                .set_with(|value| {
                    assert_eq!(value.shape[..], [2, 2]);
                    let source = view(&[100i64, 200, 300, 400], &[2, 2]);
                    assign_array(value, &source, None, Casting::Safe)
                })
                .unwrap();
        }
        let changed = values::<i64>(&a);
        assert_eq!([0, 8, 12, 20].map(|i| changed[i]), [200, 100, 400, 300]);
    }
}
