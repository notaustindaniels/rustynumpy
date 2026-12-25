//! Moving elements between strided memory of any two dtypes.
//!
//! [`find`] picks a [`Transfer`] for a pair of dtypes; the functions below it
//! apply transfers to whole arrays with broadcasting, masks and overlap
//! handling (`dtype_transfer.c`, `array_assign_*.c`).

mod datetime;
pub mod numcast;
mod vstring;

use crate::alloc::Allocated;
use crate::dtype::{DType, TypeNum, can_cast_types};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order, bit_flags};
use crate::object::{self, ObjPtr};
use crate::raw::{RawArray, StridedLoop, is_aligned_for};
use crate::{errstate, match_numeric, refs};
use numcast::{Bool, CastTo};
use std::marker::PhantomData;

bit_flags! {
    /// What a strided loop needs from its caller (`NPY_ARRAYMETHOD_FLAGS`).
    LoopFlags: u32 {
        /// Uses the host's objects: keep its interpreter lock.
        NEEDS_HOST = 0x1;
        /// Raises no meaningful floating point flags: skip the check.
        NO_FP_ERRORS = 0x2;
        /// Works on unaligned data.
        UNALIGNED_OK = 0x4;
        /// The result of a reduction does not depend on the order.
        REORDERABLE = 0x8;
    }
}

/// A one-dimensional copy or cast from one dtype to another.
///
/// Destination elements must be valid or zeroed before the call, because what
/// they own is released when they are overwritten.
pub trait Transfer: Send + Sync {
    /// Converts `n` elements.
    ///
    /// # Safety
    /// Both runs must be valid for the dtypes the transfer was made for, and
    /// aligned if it was requested for aligned data. They may not overlap unless
    /// they are identical.
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()>;

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS
    }
}

/// What [`find`] needs to know.
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub src: &'a DType,
    pub dst: &'a DType,
    /// Whether both sides are aligned for their dtypes.
    pub aligned: bool,
    /// Strides if they are the same for every call, for picking faster loops.
    pub src_stride: Option<isize>,
    pub dst_stride: Option<isize>,
    /// Fail when a value does not survive the round trip
    /// (`casting="same_value"`).
    pub same_value: bool,
}

impl<'a> Request<'a> {
    pub fn new(src: &'a DType, dst: &'a DType) -> Request<'a> {
        Request { src, dst, aligned: false, src_stride: None, dst_stride: None, same_value: false }
    }
}

/// Finds the loop that converts between two dtypes
/// (`PyArray_GetDTypeTransferFunction`). Whether the cast is *allowed* is the
/// caller's business.
pub fn find(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let Request { src, dst, .. } = *request;
    if src == dst && !src.has_refs() {
        return Ok(Box::new(CopyBytes(src.itemsize())));
    }
    if dst.num() == TypeNum::Object && !dst.is_swapped() {
        return Ok(if src.num() == TypeNum::Object {
            Box::new(CopyObjects)
        } else {
            Box::new(ToObject(src.clone()))
        });
    }
    if src.num() == TypeNum::Object {
        return Ok(Box::new(FromObject(dst.clone())));
    }
    if src.num().is_numeric() && dst.num().is_numeric() {
        let inner = numeric(src.num(), dst.num());
        if request.aligned && !src.is_swapped() && !dst.is_swapped() {
            return Ok(inner);
        }
        return Ok(Box::new(ThroughNative {
            inner,
            src_size: src.itemsize(),
            dst_size: dst.itemsize(),
            src_swap: swap_unit(src),
            dst_swap: swap_unit(dst),
        }));
    }
    if src.num() == dst.num() && src.num().is_string() {
        return Ok(Box::new(ResizeString {
            src: src.itemsize(),
            dst: dst.itemsize(),
            swap: if src.is_swapped() != dst.is_swapped() { 4 } else { 1 },
        }));
    }
    let either = |test: fn(TypeNum) -> bool| test(src.num()) || test(dst.num());
    if either(TypeNum::is_datetime)
        && let Some(transfer) = datetime::find(request)?
    {
        return Ok(transfer);
    }
    if either(|num| num == TypeNum::VString)
        && let Some(transfer) = vstring::find(request)?
    {
        return Ok(transfer);
    }
    Err(Error::not_implemented(format!("casting from {src} to {dst}")))
}

/// Size of the units whose bytes are reversed in non-native data; 1 for none.
fn swap_unit(dtype: &DType) -> usize {
    match dtype.is_swapped() {
        false => 1,
        true if dtype.num().is_complex() => dtype.itemsize() / 2,
        true if dtype.num() == TypeNum::Unicode => 4,
        true => dtype.itemsize(),
    }
}

struct CopyBytes(usize);

impl Transfer for CopyBytes {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        let size = self.0 as isize;
        // SAFETY: the caller vouches for both runs. `copy` permits identical runs.
        unsafe {
            if ss == size && ds == size {
                std::ptr::copy(src, dst, n * self.0);
                return Ok(());
            }
            macro_rules! by_size {
                ($($k:literal)*) => {
                    match self.0 {
                        $($k => for i in 0..n as isize {
                            let item = src.offset(i * ss).cast::<[u8; $k]>().read();
                            dst.offset(i * ds).cast::<[u8; $k]>().write(item);
                        },)*
                        size => for i in 0..n as isize {
                            std::ptr::copy(src.offset(i * ss), dst.offset(i * ds), size);
                        },
                    }
                };
            }
            by_size!(1 2 4 8 16);
        }
        Ok(())
    }
}

struct Numeric<S, D>(PhantomData<fn(S) -> D>);

/// Whether a conversion can raise floating point errors worth reporting.
fn may_fail(src: TypeNum, dst: TypeNum) -> bool {
    src.is_inexact() && !crate::dtype::can_cast_safely(src, dst) && !dst.is_bool()
        || src.is_integer() && dst == TypeNum::Half
}

struct Flagged<T>(T, LoopFlags);

impl<S, D> Transfer for Flagged<Numeric<S, D>>
where
    S: CastTo<D> + Copy + 'static,
    D: Copy + 'static,
{
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        // SAFETY: the caller guarantees aligned, valid runs.
        unsafe {
            if ss == size_of::<S>() as isize && ds == size_of::<D>() as isize {
                let (src, dst) = (src.cast::<S>(), dst.cast::<D>());
                for i in 0..n {
                    dst.add(i).write(src.add(i).read().cast());
                }
            } else {
                for i in 0..n as isize {
                    dst.offset(i * ds).cast::<D>().write(src.offset(i * ss).cast::<S>().read().cast());
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.1
    }
}

/// The aligned, native loop between two numeric types.
fn numeric(src: TypeNum, dst: TypeNum) -> Box<dyn Transfer> {
    let flags = if may_fail(src, dst) { LoopFlags::NONE } else { LoopFlags::NO_FP_ERRORS };
    fn to<S>(dst: TypeNum, flags: LoopFlags) -> Box<dyn Transfer>
    where
        S: Copy + 'static + CastTo<Bool>,
        S: CastTo<i8> + CastTo<u8> + CastTo<i16> + CastTo<u16> + CastTo<i32> + CastTo<u32>,
        S: CastTo<i64> + CastTo<u64> + CastTo<rnp_math::f16> + CastTo<f32> + CastTo<f64>,
        S: CastTo<rnp_math::c64> + CastTo<rnp_math::c128>,
    {
        if dst == TypeNum::Bool {
            return Box::new(Flagged(Numeric::<S, Bool>(PhantomData), flags));
        }
        match_numeric!(dst, D => Box::new(Flagged(Numeric::<S, D>(PhantomData), flags)), _ => unreachable!("numeric dtype"))
    }
    match_numeric!(src, S => to::<S>(dst, flags), _ => unreachable!("numeric dtype"))
}

/// Runs an aligned native loop on unaligned or byte-swapped data, a block at a
/// time (`wrap_aligned_transferfunction`).
struct ThroughNative {
    inner: Box<dyn Transfer>,
    src_size: usize,
    dst_size: usize,
    src_swap: usize,
    dst_swap: usize,
}

impl Transfer for ThroughNative {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        const BLOCK: usize = 128;
        #[repr(align(16))]
        struct Aligned([u8; BLOCK * 16]);
        let mut from = Aligned([0; BLOCK * 16]);
        let mut to = Aligned([0; BLOCK * 16]);
        let mut done = 0;
        while done < n {
            let count = BLOCK.min(n - done);
            // SAFETY: the blocks have room for `BLOCK` elements of at most 16
            // bytes; the caller vouches for the runs.
            unsafe {
                let src = src.offset(done as isize * ss);
                CopyBytes(self.src_size).run(src, ss, from.0.as_mut_ptr(), self.src_size as isize, count)?;
                swap_bytes(&mut from.0[..count * self.src_size], self.src_swap);
                self.inner.run(
                    from.0.as_ptr(),
                    self.src_size as isize,
                    to.0.as_mut_ptr(),
                    self.dst_size as isize,
                    count,
                )?;
                swap_bytes(&mut to.0[..count * self.dst_size], self.dst_swap);
                let dst = dst.offset(done as isize * ds);
                CopyBytes(self.dst_size).run(to.0.as_ptr(), self.dst_size as isize, dst, ds, count)?;
            }
            done += count;
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.inner.flags() | LoopFlags::UNALIGNED_OK
    }
}

/// Reverses the bytes of every `unit`-sized group.
pub fn swap_bytes(data: &mut [u8], unit: usize) {
    match unit {
        0 | 1 => {}
        2 => data.chunks_exact_mut(2).for_each(|c| c.swap(0, 1)),
        _ => data.chunks_exact_mut(unit).for_each(<[u8]>::reverse),
    }
}

/// Pads with zeros or truncates fixed-width strings.
struct ResizeString {
    src: usize,
    dst: usize,
    swap: usize,
}

impl Transfer for ResizeString {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        let keep = self.src.min(self.dst);
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let to = dst.offset(i * ds);
                std::ptr::copy(src.offset(i * ss), to, keep);
                std::ptr::write_bytes(to.add(keep), 0, self.dst - keep);
                swap_bytes(std::slice::from_raw_parts_mut(to, self.dst), self.swap);
            }
        }
        Ok(())
    }
}

struct CopyObjects;

impl Transfer for CopyObjects {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs; the new reference is
            // taken before the old one is given up.
            unsafe {
                let object = src.offset(i * ss).cast::<ObjPtr>().read_unaligned();
                if !object.is_null() {
                    (vtable.incref)(object);
                }
                let to = dst.offset(i * ds).cast::<ObjPtr>();
                let old = to.read_unaligned();
                to.write_unaligned(object);
                if !old.is_null() {
                    (vtable.decref)(old);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NEEDS_HOST | LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

struct ToObject(DType);

impl Transfer for ToObject {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let object = (vtable.getitem)(&self.0, src.offset(i * ss))?;
                let to = dst.offset(i * ds).cast::<ObjPtr>();
                let old = to.read_unaligned();
                to.write_unaligned(object);
                if !old.is_null() {
                    (vtable.decref)(old);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NEEDS_HOST | LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

struct FromObject(DType);

impl Transfer for FromObject {
    unsafe fn run(&self, src: *const u8, ss: isize, dst: *mut u8, ds: isize, n: usize) -> Result<()> {
        let vtable = object::vtable()?;
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs. A null object means None.
            unsafe {
                let object = src.offset(i * ss).cast::<ObjPtr>().read_unaligned();
                if object.is_null() {
                    let none = (vtable.none)();
                    let result = (vtable.setitem)(&self.0, none, dst.offset(i * ds));
                    (vtable.decref)(none);
                    result?;
                } else {
                    (vtable.setitem)(&self.0, object, dst.offset(i * ds))?;
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NEEDS_HOST | LoopFlags::UNALIGNED_OK
    }
}

/// Fails unless `casting` allows converting `src` to `dst`
/// (`npy_set_invalid_cast_error`).
pub fn check_cast(src: &DType, dst: &DType, casting: Casting) -> Result<()> {
    if can_cast_types(src, dst, casting) {
        return Ok(());
    }
    Err(Error::type_(format!(
        "Cannot cast array data from {src:?} to {dst:?} according to the rule '{casting}'"
    )))
}

/// `dst[...] = src` with broadcasting, casting and overlap handling
/// (`PyArray_AssignArray`). With a mask, only elements where it is true are
/// written.
///
/// # Safety
/// `src` and `mask` must be readable and `dst` writable; `mask` is a bool array.
pub unsafe fn assign_array(
    dst: &RawArray,
    src: &RawArray,
    mask: Option<&RawArray>,
    casting: Casting,
) -> Result<()> {
    check_cast(&src.dtype, &dst.dtype, casting)?;
    if dst.size() == 0 {
        return Ok(());
    }
    // Reading elements that were already overwritten must not happen.
    let copied;
    let src = if dst.may_overlap(src) && !same_view(dst, src) {
        copied = Allocated::like(src, Order::Keep, None, None)?;
        // SAFETY: a fresh array of the same shape and dtype.
        unsafe { assign_array(&copied, src, None, Casting::No)? };
        &*copied
    } else {
        src
    };
    let src_strides = src.broadcast_strides(&dst.shape)?;
    let request = Request {
        src: &src.dtype,
        dst: &dst.dtype,
        aligned: src.is_aligned() && dst.is_aligned(),
        src_stride: None,
        dst_stride: None,
        same_value: casting == Casting::SameValue,
    };
    let transfer = find(&request)?;
    let check = !transfer.flags().contains(LoopFlags::NO_FP_ERRORS);
    errstate::checked("cast", check, || match mask {
        None => StridedLoop::new(&dst.shape, [(dst.data, &dst.strides), (src.data, &src_strides)])
            // SAFETY: the loop stays within both arrays.
            .for_each(|[d, s], [ds, ss], n| unsafe { transfer.run(s, ss, d, ds, n) }),
        Some(mask) => {
            let mask_strides = mask.broadcast_strides(&dst.shape)?;
            let ops = [(dst.data, &dst.strides[..]), (src.data, &src_strides[..]), (mask.data, &mask_strides[..])];
            StridedLoop::new(&dst.shape, ops).for_each(|[d, s, m], [ds, ss, ms], n| {
                // SAFETY: the loop stays within all three arrays.
                unsafe {
                    for_true_runs(m, ms, n, |start, len| {
                        let start = start as isize;
                        transfer.run(s.offset(start * ss), ss, d.offset(start * ds), ds, len)
                    })
                }
            })
        }
    })
}

/// Calls `f(start, len)` for every run of true mask values.
///
/// # Safety
/// The mask must be readable for `n` elements.
pub unsafe fn for_true_runs(
    mask: *const u8,
    stride: isize,
    n: usize,
    mut f: impl FnMut(usize, usize) -> Result<()>,
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    let at = |i: usize| unsafe { *mask.offset(i as isize * stride) != 0 };
    let mut i = 0;
    while i < n {
        while i < n && !at(i) {
            i += 1;
        }
        let start = i;
        while i < n && at(i) {
            i += 1;
        }
        if i > start {
            f(start, i - start)?;
        }
    }
    Ok(())
}

/// Whether two arrays are the same elements in the same positions.
fn same_view(a: &RawArray, b: &RawArray) -> bool {
    a.data == b.data && a.shape == b.shape && a.strides == b.strides && a.itemsize() == b.itemsize()
}

/// `dst[...] = value` for a single element (`PyArray_AssignRawScalar`).
///
/// # Safety
/// `value` must be a valid element of `dtype` and `dst` writable.
pub unsafe fn assign_scalar(
    dst: &RawArray,
    dtype: &DType,
    value: *const u8,
    mask: Option<&RawArray>,
    casting: Casting,
) -> Result<()> {
    let src = RawArray::scalar(value.cast_mut(), dtype.clone());
    // SAFETY: a 0-d array broadcasts to any shape.
    unsafe { assign_array(dst, &src, mask, casting) }
}

/// Converts one element (`npy_cast_raw_scalar_item`).
///
/// # Safety
/// `src` must be a valid element and `dst` a valid or zeroed, writable one.
pub unsafe fn cast_element(from: &DType, src: *const u8, to: &DType, dst: *mut u8) -> Result<()> {
    let aligned = is_aligned_for(src, &[], &[], from.alignment()) && is_aligned_for(dst, &[], &[], to.alignment());
    let transfer = find(&Request { aligned, ..Request::new(from, to) })?;
    let check = !transfer.flags().contains(LoopFlags::NO_FP_ERRORS);
    // SAFETY: single valid elements.
    errstate::checked("cast", check, || unsafe { transfer.run(src, 0, dst, 0, 1) })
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

/// Copies one element without conversion, duplicating what it owns.
///
/// # Safety
/// `src` must be a valid element, `dst` a valid or zeroed, writable one.
pub unsafe fn copy_element(dtype: &DType, src: *const u8, dst: *mut u8) {
    // SAFETY: as documented; the temporary holds the new references while the
    // old ones are dropped.
    unsafe {
        if dtype.has_refs() {
            let mut item: SmallItem = smallvec::SmallVec::from_elem(0, dtype.itemsize());
            std::ptr::copy_nonoverlapping(src, item.as_mut_ptr(), dtype.itemsize());
            refs::adopt_copy(dtype, item.as_mut_ptr());
            refs::clear_strided(dtype, dst, 0, 1);
            std::ptr::copy_nonoverlapping(item.as_ptr(), dst, dtype.itemsize());
        } else {
            std::ptr::copy(src, dst, dtype.itemsize());
        }
    }
}

type SmallItem = smallvec::SmallVec<[u8; 32]>;

#[cfg(test)]
mod tests {
    use super::*;

    fn cast<S: crate::Element, D: crate::Element>(values: &[S]) -> Vec<D> {
        let src = RawArray::contiguous(values.as_ptr() as *mut u8, &[values.len() as isize], DType::of::<S>(), false);
        let out = unsafe { to_new(&src, &DType::of::<D>(), Order::C) }.unwrap();
        unsafe { std::slice::from_raw_parts(out.raw().data.cast::<D>(), values.len()) }.to_vec()
    }

    #[test]
    fn numeric_arrays_convert() {
        assert_eq!(cast::<f64, i32>(&[1.9, -2.9, 3.0]), [1, -2, 3]);
        assert_eq!(cast::<i64, u8>(&[1, 256, -1]), [1, 0, 255]);
        assert_eq!(cast::<u8, bool>(&[0, 1, 7]), [false, true, true]);
    }

    #[test]
    fn swapped_and_reversed() {
        let values = [1u16, 2, 0x0304];
        let swapped = DType::of::<u16>().new_byteorder(crate::dtype::ByteOrderChange::Swap);
        let src = RawArray::new(unsafe { values.as_ptr().add(2) } as *mut u8, &[3], &[-2], DType::of::<u16>(), false);
        let out = unsafe { to_new(&src, &swapped, Order::C) }.unwrap();
        let bytes = unsafe { std::slice::from_raw_parts(out.raw().data, 6) };
        let expected: Vec<u8> = [0x0304u16, 2, 1].iter().flat_map(|v| v.swap_bytes().to_ne_bytes()).collect();
        assert_eq!(bytes, expected);
    }

    #[test]
    fn overlapping_assignment_reads_original_values() {
        let mut data = [1i32, 2, 3, 4, 5];
        let p = data.as_mut_ptr();
        let src = RawArray::contiguous(p.cast(), &[4], DType::of::<i32>(), true);
        let dst = RawArray::contiguous(unsafe { p.add(1) }.cast(), &[4], DType::of::<i32>(), true);
        unsafe { assign_array(&dst, &src, None, Casting::No) }.unwrap();
        assert_eq!(data, [1, 1, 2, 3, 4]);
    }

    #[test]
    fn masks_select_elements() {
        let mut dst = [0f32; 4];
        let mask = [true, false, true, true];
        let d = RawArray::contiguous(dst.as_mut_ptr().cast(), &[4], DType::of::<f32>(), true);
        let m = RawArray::contiguous(mask.as_ptr() as *mut u8, &[4], DType::boolean(), false);
        let value = 5i16;
        unsafe {
            assign_scalar(&d, &DType::of::<i16>(), (&raw const value).cast(), Some(&m), Casting::Safe).unwrap();
        }
        assert_eq!(dst, [5.0, 0.0, 5.0, 5.0]);
    }
}
