//! Working on one axis of an array at a time.
//!
//! The sorting kernels need aligned, contiguous elements in native byte order.
//! This module walks over the lanes of an array, the one-dimensional pieces along
//! an axis, and copies those that are not like that to a buffer first. Ported from
//! `_new_sortlike` and `_new_argsortlike` in `multiarray/item_selection.c` and
//! `PyArray_CheckAxis` in `multiarray/ctors.c`.

use crate::alloc::{Allocated, Buffer};
use crate::dims::{Dims, normalize_axis};
use crate::dtype::{ByteOrderChange, DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::Order;
use crate::object::{self, ObjPtr};
use crate::raw::{RawArray, StridedLoop};
use crate::refs;
use crate::transfer::{self, Request, Transfer, swap_bytes};
use std::borrow::Cow;

/// The error for `PyErr_NoMemory`, which has no message.
#[cold]
pub(crate) fn no_memory() -> Error {
    Error::memory("")
}

/// Zeroed memory for the indices of `len` elements.
pub(super) fn indices(len: usize) -> Result<Vec<isize>> {
    let mut indices = Vec::new();
    indices.try_reserve_exact(len).map_err(|_| no_memory())?;
    indices.resize(len, 0);
    Ok(indices)
}

/// Fails if an array may not be written to (`PyArray_FailUnlessWriteable`).
pub(crate) fn check_writeable(array: &RawArray, name: &str) -> Result<()> {
    if array.is_writeable() {
        return Ok(());
    }
    Err(Error::value(format!("{name} is read-only")))
}

/// Iterates over the first elements of all lanes along `axis` in C order
/// (`PyArray_IterAllButAxis`).
pub(crate) fn lanes<const N: usize>(
    shape: &[isize],
    axis: usize,
    ops: [(*mut u8, &[isize]); N],
) -> StridedLoop<N> {
    let without_axis = |dims: &[isize]| -> Dims {
        dims[..axis]
            .iter()
            .chain(&dims[axis + 1..])
            .copied()
            .collect()
    };
    let strides = ops.map(|(_, strides)| without_axis(strides));
    StridedLoop::new_c_order(
        &without_axis(shape),
        std::array::from_fn(|i| (ops[i].0, &strides[i][..])),
    )
}

/// The type of elements after they were copied to a [`Scratch`]: `dtype` in native
/// byte order. The fields of structs keep the order they have.
pub(super) fn native(dtype: &DType) -> DType {
    if dtype.is_swapped() {
        dtype.new_byteorder(ByteOrderChange::Native)
    } else {
        dtype.clone()
    }
}

/// A private copy of elements that is contiguous, aligned and in native byte order.
///
/// Comparing objects can run arbitrary code, including code that replaces objects
/// in the array being sorted. The copy owns references to the objects in it, so
/// they survive that.
pub(crate) struct Scratch {
    buffer: Buffer,
    itemsize: usize,
    swap: Swap,
    copy: Box<dyn Transfer>,
    /// Where in an element there are references to objects.
    objects: Box<[usize]>,
    /// The number of elements in the buffer whose references it owns.
    held: usize,
}

/// How to change the byte order of elements.
enum Swap {
    /// Reverses the bytes of units of this size.
    Units(usize),
    /// Calls a function of a user-defined class for every element.
    Each(unsafe fn(*mut u8)),
}

impl Swap {
    /// For elements that are not in native byte order. Does nothing for others.
    fn new(dtype: &DType) -> Swap {
        let itemsize = dtype.itemsize();
        Swap::Units(match dtype.num() {
            _ if !dtype.is_swapped() => 1,
            TypeNum::Unicode => 4,
            num if num.is_complex() => itemsize / 2,
            TypeNum::User(user) => match user.class().functions().swap {
                Some(swap) => return Swap::Each(swap),
                None => 1,
            },
            _ => itemsize,
        })
    }

    /// # Safety
    /// There must be `n` writable elements of this size at `data`.
    unsafe fn run(&self, data: *mut u8, itemsize: usize, n: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe {
            match self {
                Swap::Units(size) => {
                    swap_bytes(std::slice::from_raw_parts_mut(data, n * itemsize), *size);
                }
                Swap::Each(swap) => (0..n).for_each(|i| swap(data.add(i * itemsize))),
            }
        }
    }
}

impl Scratch {
    /// Makes room for `capacity` elements.
    pub fn new(dtype: &DType, capacity: usize) -> Result<Scratch> {
        let itemsize = dtype.itemsize();
        let size = capacity.checked_mul(itemsize).ok_or_else(no_memory)?;
        // Copying plain bytes keeps variable-width strings valid as long as every
        // element ends up in exactly one place again.
        let bytes = DType::void(itemsize);
        let objects = refs::owners(dtype)
            .into_iter()
            .filter(|&(_, num)| num == TypeNum::Object);
        Ok(Scratch {
            buffer: Buffer::uninit(size).map_err(|_| no_memory())?,
            itemsize,
            swap: Swap::new(dtype),
            copy: transfer::find(&Request::new(&bytes, &bytes))?,
            objects: objects.map(|(offset, _)| offset).collect(),
            held: 0,
        })
    }

    /// Makes room for one lane if the kernels cannot work on the array directly.
    pub fn if_needed(array: &RawArray, axis: usize, len: usize) -> Result<Option<Scratch>> {
        let has_objects = array.dtype.has_refs() && array.dtype.num() != TypeNum::VString;
        if !has_objects && is_in_place(array, axis) {
            return Ok(None);
        }
        Scratch::new(&array.dtype, len).map(Some)
    }

    pub fn as_ptr(&self) -> *mut u8 {
        self.buffer.as_ptr()
    }

    /// Replaces the contents by `n` strided elements.
    ///
    /// # Safety
    /// The elements must be readable, and no more than the capacity.
    pub unsafe fn load(&mut self, src: *const u8, stride: isize, n: usize) -> Result<()> {
        self.release();
        // SAFETY: guaranteed by the caller.
        unsafe { self.append(0, src, stride, n) }
    }

    /// Copies `n` elements to position `at`, where there must not be any yet.
    unsafe fn append(&mut self, at: usize, src: *const u8, stride: isize, n: usize) -> Result<()> {
        // SAFETY: the elements fit into the buffer, and every byte of it that is
        // looked at here was just written.
        unsafe {
            let dst = self.buffer.as_ptr().add(at * self.itemsize);
            self.copy.run(src, stride, dst, self.itemsize as isize, n)?;
            self.swap.run(dst, self.itemsize, n);
            if !self.objects.is_empty() {
                let incref = object::vtable()?.incref;
                for i in 0..n {
                    for offset in &self.objects {
                        let object = dst
                            .add(i * self.itemsize + offset)
                            .cast::<ObjPtr>()
                            .read_unaligned();
                        if !object.is_null() {
                            incref(object);
                        }
                    }
                }
                self.held += n;
            }
        }
        Ok(())
    }

    /// Moves the elements back to where they came from.
    ///
    /// # Safety
    /// The arguments must be those of the last [`load`](Self::load), and the buffer
    /// must hold a permutation of what was loaded.
    unsafe fn store(&mut self, dst: *mut u8, stride: isize, n: usize) -> Result<()> {
        // SAFETY: as documented.
        unsafe {
            self.swap.run(self.buffer.as_ptr(), self.itemsize, n);
            if self.objects.is_empty() {
                return self
                    .copy
                    .run(self.buffer.as_ptr(), self.itemsize as isize, dst, stride, n);
            }
            // The references in the buffer move to the array. Those in the array are
            // moved to the buffer, to be released when the array is valid again:
            // that may run code which looks at it.
            for i in 0..n {
                let (a, b) = (
                    self.buffer.as_ptr().add(i * self.itemsize),
                    dst.offset(i as isize * stride),
                );
                std::ptr::swap_nonoverlapping(a, b, self.itemsize);
            }
            self.release();
        }
        Ok(())
    }

    /// Gives up the references to objects.
    fn release(&mut self) {
        let held = std::mem::take(&mut self.held);
        if held == 0 {
            return;
        }
        let Ok(vtable) = object::vtable() else { return };
        for i in 0..held {
            for offset in &self.objects {
                // SAFETY: the buffer owns the references in its first elements.
                unsafe {
                    let item = self.buffer.as_ptr().add(i * self.itemsize + offset);
                    let object = item.cast::<ObjPtr>().read_unaligned();
                    if !object.is_null() {
                        (vtable.decref)(object);
                    }
                }
            }
        }
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        self.release();
    }
}

/// Whether the elements along an axis are aligned, contiguous and native.
fn is_in_place(array: &RawArray, axis: usize) -> bool {
    array.is_behaved_ro() && array.strides[axis] == array.itemsize() as isize
}

/// Rearranges the elements of every lane with `f`, which gets a pointer to the
/// contiguous elements (`_new_sortlike`).
///
/// If `f` fails, lanes that did not need a buffer in NumPy are left the way `f` left
/// them, and others are not changed. The remaining lanes are only done for variable-width
/// strings, where NumPy looks for errors at the very end.
///
/// # Safety
/// The array must be readable and writable. `f` must leave a permutation of the
/// elements behind, also when it fails.
pub(super) unsafe fn permute_lanes(
    array: &RawArray,
    axis: usize,
    mut f: impl FnMut(*mut u8) -> Result<()>,
) -> Result<()> {
    let (len, stride) = (array.shape[axis] as usize, array.strides[axis]);
    if len <= 1 || array.size() == 0 {
        return Ok(());
    }
    let mut scratch = Scratch::if_needed(array, axis, len)?;
    let ends_early = array.dtype.num() != TypeNum::VString;
    let keep_partial = !ends_early || is_in_place(array, axis);
    let mut outcome = Ok(());
    lanes(&array.shape, axis, [(array.data, &array.strides)]).for_each(|[p], [step], n| {
        for i in 0..n as isize {
            let lane = p.wrapping_offset(i * step);
            let result = match &mut scratch {
                None => f(lane),
                // SAFETY: the lane is part of the array.
                Some(scratch) => unsafe {
                    scratch.load(lane, stride, len)?;
                    let result = f(scratch.as_ptr());
                    if result.is_ok() || keep_partial {
                        scratch.store(lane, stride, len)?;
                    }
                    result
                },
            };
            if let Err(error) = result {
                if ends_early {
                    return Err(error);
                }
                outcome = Err(error);
            }
        }
        Ok(())
    })?;
    outcome
}

/// Computes one permutation of indices for every lane (`_new_argsortlike`). `f` gets
/// a pointer to the contiguous elements and fills the slice.
///
/// # Safety
/// The array must be readable.
pub(super) unsafe fn index_lanes(
    array: &RawArray,
    axis: usize,
    mut f: impl FnMut(*const u8, &mut [isize]) -> Result<()>,
) -> Result<Allocated> {
    let (len, stride) = (array.shape[axis] as usize, array.strides[axis]);
    let out = Allocated::zeros(&array.shape, DType::intp(), Order::C)?;
    if len <= 1 || array.size() == 0 {
        return Ok(out);
    }
    let mut scratch = Scratch::if_needed(array, axis, len)?;
    let out_stride = out.strides[axis];
    let in_place = out_stride == size_of::<isize>() as isize;
    let mut perm = indices(if in_place { 0 } else { len })?;
    let ops = [
        (array.data, &array.strides[..]),
        (out.data, &out.strides[..]),
    ];
    lanes(&array.shape, axis, ops).for_each(|[p, q], [step, out_step], n| {
        for i in 0..n as isize {
            let lane = p.wrapping_offset(i * step);
            let out_lane = q.wrapping_offset(i * out_step).cast::<isize>();
            // SAFETY: the lanes are parts of the arrays. The result was allocated
            // here, so nothing else refers to it.
            unsafe {
                let values = match &mut scratch {
                    Some(scratch) => {
                        scratch.load(lane, stride, len)?;
                        scratch.as_ptr()
                    }
                    None => lane,
                };
                if in_place {
                    f(values, std::slice::from_raw_parts_mut(out_lane, len))?;
                } else {
                    f(values, &mut perm)?;
                    for (j, &index) in perm.iter().enumerate() {
                        out_lane.byte_offset(j as isize * out_stride).write(index);
                    }
                }
            }
        }
        Ok(())
    })?;
    Ok(out)
}

/// An array to work on instead of another one, and the memory it was copied to.
pub(crate) struct AxisView<'a> {
    array: Cow<'a, RawArray>,
    _copy: Option<Scratch>,
}

impl std::ops::Deref for AxisView<'_> {
    type Target = RawArray;
    fn deref(&self) -> &RawArray {
        &self.array
    }
}

/// Resolves an axis argument (`PyArray_CheckAxis`). For `None` the result is a
/// one-dimensional array of all elements in C order. 0-d arrays always turn into
/// arrays with one element.
///
/// # Safety
/// The array must be readable.
pub(crate) unsafe fn check_axis(
    array: &RawArray,
    axis: Option<isize>,
) -> Result<(AxisView<'_>, usize)> {
    if (axis.is_some() && array.ndim() > 0) || array.ndim() == 1 {
        let axis = normalize_axis(axis.unwrap_or(0), array.ndim())?;
        return Ok((
            AxisView {
                array: Cow::Borrowed(array),
                _copy: None,
            },
            axis,
        ));
    }
    let axis = normalize_axis(axis.unwrap_or(0), 1)?;
    let size = array.size();
    let flat = |data, dtype| {
        Cow::Owned(RawArray::contiguous(
            data,
            &[size as isize],
            dtype,
            array.is_writeable(),
        ))
    };
    if array.is_c_contiguous() {
        let array = flat(array.data, array.dtype.clone());
        return Ok((AxisView { array, _copy: None }, axis));
    }
    let too_large = |_| {
        let bytes = size.saturating_mul(array.itemsize());
        Error::array_memory(bytes, &[size as isize], &array.dtype)
    };
    let mut copy = Scratch::new(&array.dtype, size).map_err(too_large)?;
    let mut done = 0;
    let elements = StridedLoop::new_c_order(&array.shape, [(array.data, &array.strides)]);
    elements.for_each(|[p], [stride], n| {
        // SAFETY: the loop visits every element of the array once.
        unsafe { copy.append(done, p, stride, n)? };
        done += n;
        Ok(())
    })?;
    let array = flat(copy.as_ptr(), native(&array.dtype));
    Ok((
        AxisView {
            array,
            _copy: Some(copy),
        },
        axis,
    ))
}
