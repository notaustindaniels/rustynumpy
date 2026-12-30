//! Applying transfers to whole arrays.
//!
//! Ported from `multiarray/array_assign_array.c`, `multiarray/array_assign_scalar.c`,
//! `PyArray_CastRawArrays` in `multiarray/dtype_transfer.c`, and the copying functions of
//! `multiarray/ctors.c` and `multiarray/convert.c`.

use super::{LoopFlags, Request, Transfer, find, for_true_runs};
use crate::alloc::Allocated;
use crate::dims::Dims;
use crate::dtype::{DType, TypeNum, can_cast_types};
use crate::error::{CastError, Error, Result};
use crate::errstate;
use crate::flags::{Casting, Order};
use crate::object::{self, ObjPtr};
use crate::raw::{RawArray, StridedLoop, broadcast_strides, is_aligned_for};
use crate::refs;
use smallvec::SmallVec;

/// Fails unless `casting` allows converting an array of `src` to `dst`.
pub fn check_cast(src: &DType, dst: &DType, casting: Casting) -> Result<()> {
    if can_cast_types(src, dst, casting) {
        return Ok(());
    }
    Err(invalid_cast_error(src, dst, casting, false))
}

/// [`check_cast`] for scalars and 0-d arrays, about which the message differs.
pub fn check_scalar_cast(src: &DType, dst: &DType, casting: Casting) -> Result<()> {
    if can_cast_types(src, dst, casting) {
        return Ok(());
    }
    Err(invalid_cast_error(src, dst, casting, true))
}

/// Says that a cast is not allowed (`npy_set_invalid_cast_error`).
#[cold]
pub fn invalid_cast_error(src: &DType, dst: &DType, casting: Casting, scalar: bool) -> Error {
    Error::cast(CastError::Forbidden {
        from: src.clone(),
        to: dst.clone(),
        casting,
        scalar,
    })
}

/// `PyArray_FailUnlessWriteable`. It is up to the host to warn about arrays that will not
/// be writeable in future versions (`array_might_be_written`).
pub fn check_writeable(array: &RawArray, name: &str) -> Result<()> {
    if array.is_writeable() {
        Ok(())
    } else {
        Err(Error::value(format!("{name} is read-only")))
    }
}

/// Whether all elements are aligned for their dtype as well as for the integers that NumPy
/// copies them with (`copycast_isaligned`). Elements that have not the size of a number never
/// are.
pub fn is_copy_aligned(data: *const u8, shape: &[isize], strides: &[isize], dtype: &DType) -> bool {
    let integer = match dtype.itemsize() {
        1 => 1,
        2 => align_of::<u16>(),
        4 => align_of::<u32>(),
        8 | 16 => align_of::<u64>(),
        _ => return false,
    };
    is_aligned_for(data, shape, strides, integer.max(dtype.alignment()))
}

/// The elements that one side of an assignment consists of, with the strides for the shape of
/// the other side.
#[derive(Clone, Copy)]
struct Side<'a> {
    dtype: &'a DType,
    data: *mut u8,
    strides: &'a [isize],
}

/// `raw_array_assign_array`, `raw_array_wheremasked_assign_array`, and the same for scalars,
/// for which all strides are 0.
///
/// # Safety
/// All operands must be valid for the shape, the target must be writable.
unsafe fn assign_raw(
    shape: &[isize],
    dst: Side<'_>,
    src: Side<'_>,
    mask: Option<Side<'_>>,
    request: Request<'_>,
) -> Result<()> {
    if let Some(mask) = &mask
        && !matches!(mask.dtype.num(), TypeNum::Bool | TypeNum::UByte)
    {
        return Err(Error::type_("Only bool and uint8 masks are supported."));
    }
    // This may fail or warn even if there is nothing to do.
    let transfer = find(&request)?;
    let check = !transfer.flags().contains(LoopFlags::NO_FP_ERRORS);
    let (d, s) = ((dst.data, dst.strides), (src.data, src.strides));
    errstate::checked("cast", check, || match mask {
        None => StridedLoop::new(shape, [d, s])
            .against_overwriting()
            .for_each(
                // SAFETY: the loop stays within both operands.
                |[d, s], [ds, ss], n| unsafe { transfer.run(s, ss, d, ds, n) },
            ),
        Some(mask) => StridedLoop::new(shape, [d, s, (mask.data, mask.strides)])
            .against_overwriting()
            .for_each(|[d, s, m], [ds, ss, ms], n| {
                // SAFETY: the loop stays within all three operands.
                unsafe {
                    for_true_runs(m, ms, n, |start, len| {
                        let start = start as isize;
                        transfer.run(s.offset(start * ss), ss, d.offset(start * ds), ds, len)
                    })
                }
            }),
    })
}

/// The strides of a mask for an array of the given shape.
fn mask_strides(mask: Option<&RawArray>, shape: &[isize]) -> Result<Dims> {
    match mask {
        Some(mask) => broadcast_strides(shape, &mask.shape, &mask.strides, "where mask"),
        None => Ok(Dims::new()),
    }
}

/// `dst[...] = src` with broadcasting, casting and overlap handling
/// (`PyArray_AssignArray`, or `PyArray_CopyInto` for [`Casting::Unsafe`]). With a mask of
/// dtype bool or uint8, only elements where it is not zero are written.
///
/// Memory that the operands share is handled like by NumPy: what is assigned are the values
/// before the call, except for one-dimensional arrays with different steps, which are copied
/// element by element.
///
/// # Safety
/// `src` and `mask` must be readable. `dst` must be writable if it says so, and its elements
/// valid or zeroed.
pub unsafe fn assign_array(
    dst: &RawArray,
    src: &RawArray,
    mask: Option<&RawArray>,
    casting: Casting,
) -> Result<()> {
    if src.ndim() == 0 {
        // SAFETY: a 0-d array is one element.
        return unsafe { assign_scalar(dst, &src.dtype, src.data, mask, casting) };
    }
    if is_same_view(dst, src) {
        return Ok(());
    }
    check_writeable(dst, "assignment destination")?;
    check_cast(&src.dtype, &dst.dtype, casting)?;

    // The loop over one-dimensional arrays can deal with overlaps if both go into the same
    // direction, but not if elements are converted a part at a time.
    let copied;
    let needs_order = match dst.strides[..] {
        [] => false,
        [step] => step.signum() * src.strides[src.ndim() - 1].signum() < 0,
        _ => true,
    };
    let src = if (needs_order || dst.dtype.has_fields()) && dst.may_overlap(src) {
        copied = Allocated::like(dst, Order::Keep, None, None)?;
        // SAFETY: a fresh array of the shape and dtype of `dst`.
        unsafe { assign_array(&copied, src, None, Casting::Unsafe)? };
        &*copied
    } else {
        src
    };

    let src_strides = src.broadcast_strides(&dst.shape)?;
    let mask = match mask {
        Some(mask) if mask.ndim() == 0 && mask.dtype.num() == TypeNum::Bool => {
            // SAFETY: the caller vouches for the mask, which has one element.
            if unsafe { *mask.data } == 0 {
                return Ok(());
            }
            None
        }
        mask => mask,
    };
    let aligned = is_copy_aligned(dst.data, &dst.shape, &dst.strides, &dst.dtype)
        && is_copy_aligned(src.data, &dst.shape, &src_strides, &src.dtype);
    let mask_strides = mask_strides(mask, &dst.shape)?;
    let request = Request {
        aligned,
        same_value: casting == Casting::SameValue,
        ..Request::new(&src.dtype, &dst.dtype)
    };
    // SAFETY: the strides are those of the operands, broadcast to the shape of `dst`.
    unsafe {
        assign_raw(
            &dst.shape,
            Side {
                dtype: &dst.dtype,
                data: dst.data,
                strides: &dst.strides,
            },
            Side {
                dtype: &src.dtype,
                data: src.data,
                strides: &src_strides,
            },
            mask.map(|mask| Side {
                dtype: &mask.dtype,
                data: mask.data,
                strides: &mask_strides,
            }),
            request,
        )
    }
}

/// Whether two arrays have the same elements in the same positions, and the very same dtype.
pub fn is_same_view(a: &RawArray, b: &RawArray) -> bool {
    a.data == b.data && a.dtype.ptr_eq(&b.dtype) && a.shape == b.shape && a.strides == b.strides
}

/// Memory for one element of any dtype, aligned for all of them.
struct Item(SmallVec<[u128; 2]>);

impl Item {
    fn zeroed(dtype: &DType) -> Item {
        Item(SmallVec::from_elem(
            0,
            dtype.itemsize().div_ceil(size_of::<u128>()),
        ))
    }

    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr().cast()
    }
}

/// `dst[...] = value` for a single element (`PyArray_AssignRawScalar`).
///
/// # Safety
/// `value` must be a valid element of `dtype`. Otherwise as for [`assign_array`].
pub unsafe fn assign_scalar(
    dst: &RawArray,
    dtype: &DType,
    value: *const u8,
    mask: Option<&RawArray>,
    casting: Casting,
) -> Result<()> {
    check_writeable(dst, "assignment destination")?;
    check_scalar_cast(dtype, &dst.dtype, casting)?;

    // Convert it once instead of for every element, unless that makes the new value own
    // something.
    let mut item;
    let is_ready = *dtype == dst.dtype && is_copy_aligned(value, &[], &[], dtype);
    let (dtype, value) = if !is_ready && dst.size() > 1 && !dst.dtype.has_refs() {
        item = Item::zeroed(&dst.dtype);
        // SAFETY: a single element each.
        unsafe { cast_raw_arrays(1, value, item.as_mut_ptr(), 0, 0, dtype, &dst.dtype)? };
        (&dst.dtype, item.as_mut_ptr().cast_const())
    } else {
        (dtype, value)
    };
    // SAFETY: the caller's promise, also for the converted value.
    unsafe { repeat_scalar(dst, dtype, value, mask, casting) }
}

/// The same without checks, and with a conversion for every element
/// (`raw_array_assign_scalar`). If a floating-point warning about it is an exception, all
/// elements have been written.
///
/// # Safety
/// `dst` must be writable. Otherwise as for [`assign_scalar`].
pub unsafe fn repeat_scalar(
    dst: &RawArray,
    dtype: &DType,
    value: *const u8,
    mask: Option<&RawArray>,
    casting: Casting,
) -> Result<()> {
    let mask_strides = mask_strides(mask, &dst.shape)?;
    let zeros: Dims = SmallVec::from_elem(0, dst.ndim());
    let request = Request {
        aligned: is_copy_aligned(dst.data, &dst.shape, &dst.strides, &dst.dtype)
            && is_copy_aligned(value, &[], &[], dtype),
        src_stride: Some(0),
        same_value: casting == Casting::SameValue,
        ..Request::new(dtype, &dst.dtype)
    };
    // SAFETY: the value is read again and again. The strides of the mask are broadcast to the
    // shape of `dst`.
    unsafe {
        assign_raw(
            &dst.shape,
            Side {
                dtype: &dst.dtype,
                data: dst.data,
                strides: &dst.strides,
            },
            Side {
                dtype,
                data: value.cast_mut(),
                strides: &zeros,
            },
            mask.map(|mask| Side {
                dtype: &mask.dtype,
                data: mask.data,
                strides: &mask_strides,
            }),
            request,
        )
    }
}

/// Sets all elements to zero, which is the integer 0 for objects (`PyArray_AssignZero`).
///
/// # Safety
/// As for [`assign_array`].
pub unsafe fn assign_zero(dst: &RawArray, mask: Option<&RawArray>) -> Result<()> {
    if dst.dtype.num() != TypeNum::Object {
        // SAFETY: a valid bool.
        return unsafe {
            assign_scalar(
                dst,
                DType::builtin_ref(TypeNum::Bool),
                &0,
                mask,
                Casting::Safe,
            )
        };
    }
    let vtable = object::vtable()?;
    let zero = 0isize;
    // SAFETY: the integer is a valid element, and the new object lives until the end.
    unsafe {
        let zero = (vtable.getitem)(DType::builtin_ref(TypeNum::INTP), (&raw const zero).cast())?;
        let result = assign_scalar(
            dst,
            &dst.dtype,
            (&raw const zero).cast(),
            mask,
            Casting::Safe,
        );
        (vtable.decref)(zero);
        result
    }
}

/// `arr.fill(object)`: converts a host object to an element, like assigning it to a single
/// one does, and copies that everywhere (`PyArray_FillWithScalar`).
///
/// # Safety
/// `object` must be valid. Otherwise as for [`assign_array`].
pub unsafe fn fill_with_object(dst: &RawArray, object: ObjPtr) -> Result<()> {
    if dst.dtype.num() == TypeNum::Object {
        let value = (&raw const object).cast();
        // SAFETY: a valid object is a valid element.
        return unsafe { assign_scalar(dst, &dst.dtype, value, None, Casting::Unsafe) };
    }
    check_writeable(dst, "assignment destination")?;
    let vtable = object::vtable()?;
    let mut item = Item::zeroed(&dst.dtype);
    let value = item.as_mut_ptr();
    // SAFETY: the item is a zeroed element, which is valid until it is cleared.
    unsafe {
        let result = (vtable.setitem)(&dst.dtype, object, value)
            .and_then(|()| assign_scalar(dst, &dst.dtype, value, None, Casting::Unsafe));
        refs::clear_strided(&dst.dtype, value, 0, 1);
        result
    }
}

/// Converts `count` elements at the given distances (`PyArray_CastRawArrays`).
///
/// # Safety
/// `src` must be readable and `dst` writable, with valid or zeroed elements.
pub unsafe fn cast_raw_arrays(
    count: usize,
    src: *const u8,
    dst: *mut u8,
    src_stride: isize,
    dst_stride: isize,
    src_dtype: &DType,
    dst_dtype: &DType,
) -> Result<()> {
    // Elements without bytes are no distance apart.
    if dst_stride == 0 && count > 1 && dst_dtype.itemsize() > 0 {
        return Err(Error::value("NumPy CastRawArrays cannot do a reduction"));
    }
    if count == 0 {
        return Ok(());
    }
    let shape = [count as isize];
    let aligned = is_copy_aligned(dst, &shape, &[dst_stride], dst_dtype)
        && is_copy_aligned(src, &shape, &[src_stride], src_dtype);
    let request = Request {
        aligned,
        src_stride: Some(src_stride),
        dst_stride: Some(dst_stride),
        ..Request::new(src_dtype, dst_dtype)
    };
    // SAFETY: guaranteed by the caller.
    unsafe { run_checked(&*find(&request)?, src, src_stride, dst, dst_stride, count) }
}

/// Runs a transfer and reports its floating point errors.
///
/// # Safety
/// See [`Transfer::run`].
unsafe fn run_checked(
    transfer: &dyn Transfer,
    src: *const u8,
    src_stride: isize,
    dst: *mut u8,
    dst_stride: isize,
    n: usize,
) -> Result<()> {
    let check = !transfer.flags().contains(LoopFlags::NO_FP_ERRORS);
    // SAFETY: guaranteed by the caller.
    errstate::checked("cast", check, || unsafe {
        transfer.run(src, src_stride, dst, dst_stride, n)
    })
}

/// Converts one element (`npy_cast_raw_scalar_item`).
///
/// # Safety
/// `src` must be a valid element and `dst` a valid or zeroed, writable one.
pub unsafe fn cast_element(from: &DType, src: *const u8, to: &DType, dst: *mut u8) -> Result<()> {
    let request = Request {
        src_stride: Some(0),
        dst_stride: Some(0),
        ..Request::new(from, to)
    };
    // SAFETY: guaranteed by the caller.
    unsafe { run_checked(&*find(&request)?, src, 0, dst, 0, 1) }
}

/// Copies one element without conversion, duplicating what it owns.
///
/// # Safety
/// `src` must be a valid element, `dst` a valid or zeroed, writable one.
pub unsafe fn copy_element(dtype: &DType, src: *const u8, dst: *mut u8) {
    // SAFETY: as documented. The temporary holds the new references while the old ones are
    // dropped.
    unsafe {
        if dtype.vstring_info().is_some() {
            // An offset copied into a temporary would lose its allocator.
            let copy = crate::vstring::duplicate(src).unwrap_or(crate::vstring::VString::MISSING);
            crate::vstring::store(dst, copy);
        } else if dtype.has_refs() {
            let mut item = Item::zeroed(dtype);
            let item = item.as_mut_ptr();
            std::ptr::copy_nonoverlapping(src, item, dtype.itemsize());
            refs::adopt_copy(dtype, item);
            refs::clear_strided(dtype, dst, 0, 1);
            std::ptr::copy_nonoverlapping(item, dst, dtype.itemsize());
        } else {
            std::ptr::copy(src, dst, dtype.itemsize());
        }
    }
}

/// A new array holding `src` converted to `dtype`, laid out in `order`
/// (`PyArray_NewCopy`, `astype`).
///
/// # Safety
/// `src` must be readable.
pub unsafe fn to_new(src: &RawArray, dtype: &DType, order: Order) -> Result<Allocated> {
    let out = Allocated::like(src, order, Some(dtype.clone()), None)?;
    // SAFETY: `out` is a fresh array of the same shape.
    unsafe { assign_array(&out, src, None, Casting::Unsafe)? };
    Ok(out)
}

/// Copies between arrays with the same number of elements but any shapes, taking the elements
/// of both in the given order (`PyArray_CopyAsFlat`). `Keep` means the order in memory of each.
/// This is how `ravel` and `flatten` copy.
///
/// The arrays must not overlap, or else elements may be read after they were overwritten.
///
/// # Safety
/// As for [`assign_array`].
pub unsafe fn copy_as_flat(dst: &RawArray, src: &RawArray, order: Order) -> Result<()> {
    check_writeable(dst, "destination array")?;
    if matches!(order, Order::C | Order::F) && dst.shape == src.shape {
        // SAFETY: guaranteed by the caller.
        return unsafe { assign_array(dst, src, None, Casting::Unsafe) };
    }
    let (dst_size, src_size) = (dst.size(), src.size());
    if dst_size != src_size {
        return Err(Error::value(format!(
            "cannot copy from array of size {src_size} into an array of size {dst_size}"
        )));
    }
    if dst_size == 0 {
        return Ok(());
    }
    let (mut to, mut from) = (FlatRuns::new(dst, order), FlatRuns::new(src, order));
    let transfer = find(&Request {
        aligned: src.is_copy_aligned() && dst.is_copy_aligned(),
        src_stride: Some(from.stride()),
        dst_stride: Some(to.stride()),
        ..Request::new(&src.dtype, &dst.dtype)
    })?;
    let check = !transfer.flags().contains(LoopFlags::NO_FP_ERRORS);
    errstate::checked("cast", check, || {
        let mut left = dst_size;
        while left > 0 {
            let count = to.run_len().min(from.run_len());
            // SAFETY: both runs are part of the arrays.
            unsafe { transfer.run(from.data, from.stride(), to.data, to.stride(), count)? };
            to.advance(count);
            from.advance(count);
            left -= count;
        }
        Ok(())
    })
}

/// Goes through the elements of an array in a certain order, in runs along the innermost axis.
struct FlatRuns {
    /// Innermost axis first. There is at least one.
    shape: Dims,
    strides: Dims,
    index: Dims,
    /// The next element.
    data: *mut u8,
}

impl FlatRuns {
    fn new(array: &RawArray, order: Order) -> FlatRuns {
        let mut axes: SmallVec<[(isize, isize); 4]> = array
            .shape
            .iter()
            .copied()
            .zip(array.strides.iter().copied())
            .filter(|axis| axis.0 != 1)
            .collect();
        match order {
            Order::F => {}
            Order::Any if array.is_f_contiguous() => {}
            Order::C | Order::Any => axes.reverse(),
            Order::Keep => {
                axes.reverse();
                sort_by_stride(&mut axes);
            }
        }
        let mut runs = FlatRuns {
            shape: Dims::new(),
            strides: Dims::new(),
            index: Dims::new(),
            data: array.data,
        };
        for (dim, stride) in axes {
            match (runs.shape.last_mut(), runs.strides.last()) {
                (Some(last), Some(step)) if step.wrapping_mul(*last) == stride => *last *= dim,
                _ => {
                    runs.shape.push(dim);
                    runs.strides.push(stride);
                }
            }
        }
        if runs.shape.is_empty() {
            runs.shape.push(1);
            runs.strides.push(0);
        }
        runs.index = SmallVec::from_elem(0, runs.shape.len());
        runs
    }

    /// The distance of the elements within runs.
    fn stride(&self) -> isize {
        self.strides[0]
    }

    /// How many elements are left of the current run.
    fn run_len(&self) -> usize {
        (self.shape[0] - self.index[0]) as usize
    }

    /// Skips elements of the current run, and goes on to the next one if it is finished.
    fn advance(&mut self, count: usize) {
        let mut step = count as isize;
        for axis in 0..self.shape.len() {
            self.index[axis] += step;
            self.data = self
                .data
                .wrapping_offset(step.wrapping_mul(self.strides[axis]));
            if self.index[axis] < self.shape[axis] {
                return;
            }
            self.data = self
                .data
                .wrapping_offset(-self.shape[axis].wrapping_mul(self.strides[axis]));
            self.index[axis] = 0;
            step = 1;
        }
    }
}

/// Sorts axes, given innermost first with their lengths and strides, by the size of the
/// strides, like the iterator of NumPy does for a single operand. Axes without a stride do not
/// decide anything and may keep others from being sorted.
fn sort_by_stride(axes: &mut [(isize, isize)]) {
    for i in 1..axes.len() {
        let stride = axes[i].1.unsigned_abs();
        let mut position = i;
        if stride != 0 {
            for j in (0..i).rev() {
                let other = axes[j].1.unsigned_abs();
                if other != 0 {
                    if other <= stride {
                        break;
                    }
                    position = j;
                }
            }
        }
        axes[position..=i].rotate_right(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Element;
    use crate::dtype::LONG_IS_64;

    fn view<T: Element>(data: &mut [T], shape: &[isize]) -> RawArray {
        RawArray::contiguous(data.as_mut_ptr().cast(), shape, DType::of::<T>(), true)
    }

    /// `data[start::step]` with `len` elements.
    fn slice<T: Element>(data: &mut [T], start: isize, step: isize, len: isize) -> RawArray {
        let size = size_of::<T>() as isize;
        let start = data.as_mut_ptr().cast::<u8>().wrapping_offset(start * size);
        RawArray::new(start, &[len], &[step * size], DType::of::<T>(), true)
    }

    #[test]
    fn one_dimensional_overlaps() {
        let assign = |dst: (isize, isize, isize), src: (isize, isize, isize)| {
            let mut a: Vec<i64> = (0..20).collect();
            let (dst, src) = (
                slice(&mut a, dst.0, dst.1, dst.2),
                slice(&mut a, src.0, src.1, src.2),
            );
            // SAFETY: both are parts of the vector.
            unsafe { assign_array(&dst, &src, None, Casting::No).unwrap() };
            a
        };
        // a = np.arange(20); a[2:] = a[:-2]
        let shifted: Vec<i64> = [0, 1].into_iter().chain(0..18).collect();
        assert_eq!(assign((2, 1, 18), (0, 1, 18)), shifted);
        // a[:-2] = a[2:]
        let shifted: Vec<i64> = (2..20).chain([18, 19]).collect();
        assert_eq!(assign((0, 1, 18), (2, 1, 18)), shifted);
        // a[:] = a[::-1]
        assert_eq!(
            assign((0, 1, 20), (19, -1, 20)),
            (0..20).rev().collect::<Vec<_>>()
        );
        // NumPy does not get these right: a[::2] = a[:10]
        let expected = [
            0, 1, 1, 3, 1, 5, 3, 7, 1, 9, 5, 11, 3, 13, 7, 15, 1, 17, 9, 19,
        ];
        assert_eq!(assign((0, 2, 10), (0, 1, 10)), expected);
        // a[1::2] = a[:10]
        let expected = [
            0, 0, 2, 1, 4, 2, 6, 3, 8, 4, 10, 5, 12, 6, 14, 7, 16, 8, 18, 9,
        ];
        assert_eq!(assign((1, 2, 10), (0, 1, 10)), expected);
        // a[5:15] = a[::2]
        let expected = [
            0, 1, 2, 3, 4, 0, 2, 4, 6, 8, 10, 18, 18, 16, 18, 15, 16, 17, 18, 19,
        ];
        assert_eq!(assign((5, 1, 10), (0, 2, 10)), expected);
    }

    #[test]
    fn overlaps_of_more_dimensions_are_copied() {
        let mut a: Vec<i32> = (0..9).collect();
        let dst = view(&mut a, &[3, 3]);
        // a[...] = a.T
        // SAFETY: valid arrays.
        unsafe { assign_array(&dst, &dst.reversed(), None, Casting::No).unwrap() };
        assert_eq!(a, [0, 3, 6, 1, 4, 7, 2, 5, 8]);
    }

    #[test]
    fn masks() {
        let mut a = [0f32; 6];
        let mut mask = [true, false, true];
        let (dst, mask_view) = (view(&mut a, &[2, 3]), view(&mut mask, &[3]));
        let value = 5i16;
        let dtype = DType::of::<i16>();
        let value = (&raw const value).cast();
        // SAFETY: valid arrays.
        unsafe { assign_scalar(&dst, &dtype, value, Some(&mask_view), Casting::Safe).unwrap() };
        assert_eq!(a, [5.0, 0.0, 5.0, 5.0, 0.0, 5.0]);

        let mut no = [0i8; 3];
        let error = |mask: &RawArray, src: &RawArray| {
            // SAFETY: valid arrays.
            unsafe { assign_array(&dst, src, Some(mask), Casting::Unsafe) }.unwrap_err()
        };
        let error_of_dtype = error(&view(&mut no, &[3]), &dst.index_axis(0, 0));
        assert_eq!(
            error_of_dtype.to_string(),
            "Only bool and uint8 masks are supported."
        );
        let error_of_shape = error(&view(&mut mask[..2], &[2]), &dst.index_axis(0, 0));
        let expected = "could not broadcast where mask from shape (2,) into shape (2,3)";
        assert_eq!(error_of_shape.to_string(), expected);
    }

    #[test]
    fn errors_in_order() {
        let mut a = [0i32; 3];
        let mut b = [1.5f64; 3];
        let mut dst = view(&mut a, &[3]);
        let src = view(&mut b, &[3]);
        // SAFETY: valid arrays.
        let assign = |dst: &RawArray, src: &RawArray| unsafe {
            assign_array(dst, src, None, Casting::SameKind)
                .unwrap_err()
                .to_string()
        };
        assert_eq!(
            assign(&dst, &src),
            "Cannot cast array data from dtype('float64') to dtype('int32') according to the rule 'same_kind'"
        );
        assert_eq!(
            assign(&dst, &src.index_axis(0, 0)),
            "Cannot cast scalar from dtype('float64') to dtype('int32') according to the rule 'same_kind'"
        );
        dst.flags.set(crate::flags::ArrayFlags::WRITEABLE, false);
        assert_eq!(assign(&dst, &src), "assignment destination is read-only");
        // The same array again is fine, though.
        // SAFETY: valid arrays.
        unsafe { assign_array(&dst, &dst, None, Casting::No).unwrap() };
    }

    #[test]
    fn same_value() {
        let mut a = [0i32; 3];
        let mut b = [1.0f64, 2.0, 2.5];
        let (dst, src) = (view(&mut a, &[3]), view(&mut b, &[3]));
        // SAFETY: valid arrays.
        let error = unsafe { assign_array(&dst, &src, None, Casting::SameValue) }.unwrap_err();
        let int = if LONG_IS_64 { "int" } else { "long" };
        assert_eq!(
            error.to_string(),
            format!("could not cast 'same_value' double to {int}")
        );
        assert_eq!(a, [1, 2, 0]);
    }

    #[test]
    fn flat_copies() {
        let mut a: Vec<i16> = (0..24).collect();
        let a = view(&mut a, &[2, 3, 4]);
        let flat = |src: &RawArray, order| {
            let mut out = vec![0i64; src.size()];
            // SAFETY: valid arrays of the same size.
            unsafe { copy_as_flat(&view(&mut out, &[src.size() as isize]), src, order).unwrap() };
            out
        };
        // b = np.arange(24).reshape(2, 3, 4).transpose(2, 0, 1)
        let b = a.transpose(&[2, 0, 1]);
        assert_eq!(flat(&b, Order::Keep), (0..24).collect::<Vec<_>>());
        let expected = [
            0, 4, 8, 12, 16, 20, 1, 5, 9, 13, 17, 21, 2, 6, 10, 14, 18, 22, 3, 7, 11, 15, 19, 23,
        ];
        assert_eq!(flat(&b, Order::C), expected);
        assert_eq!(flat(&b, Order::Any), expected);
        let expected = [
            0, 1, 2, 3, 12, 13, 14, 15, 4, 5, 6, 7, 16, 17, 18, 19, 8, 9, 10, 11, 20, 21, 22, 23,
        ];
        assert_eq!(flat(&b, Order::F), expected);
        assert_eq!(flat(&a.reversed(), Order::Any), (0..24).collect::<Vec<_>>());
        // np.broadcast_to(np.arange(3)[:, None], (3, 2)).flatten("K")
        let mut c = [0i16, 1, 2];
        let c = view(&mut c, &[3, 1]).broadcast_to(&[3, 2]).unwrap();
        assert_eq!(flat(&c, Order::Keep), [0, 0, 1, 1, 2, 2]);
        // A target with several axes: out = np.zeros((3, 8), order="F"), np.copyto-like
        let mut out = [0i64; 24];
        let target = RawArray::new(
            out.as_mut_ptr().cast(),
            &[3, 8],
            &[8, 24],
            DType::of::<i64>(),
            true,
        );
        // SAFETY: valid arrays of the same size.
        unsafe { copy_as_flat(&target, &a, Order::C).unwrap() };
        assert_eq!(out[..6], [0, 8, 16, 1, 9, 17]);
        // SAFETY: as above.
        let error = unsafe { copy_as_flat(&target, &c, Order::C) }.unwrap_err();
        assert_eq!(
            error.to_string(),
            "cannot copy from array of size 6 into an array of size 24"
        );
    }

    #[test]
    fn zeros() {
        let mut a = [1f64; 3];
        let mut mask = [true, false, true];
        // SAFETY: valid arrays.
        unsafe { assign_zero(&view(&mut a, &[3]), Some(&view(&mut mask, &[3]))).unwrap() };
        assert_eq!(a, [0.0, 1.0, 0.0]);
    }
}
