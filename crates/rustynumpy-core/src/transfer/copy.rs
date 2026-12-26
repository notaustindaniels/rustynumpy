//! Copies of elements without a conversion, and to the other byte order.
//!
//! Ported from the copy and swap functions of
//! `multiarray/lowlevel_strided_loops.c.src`.

use super::{LoopFlags, Transfer};
use crate::dims::product;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::raw::{RawArray, StridedLoop};
#[cfg(target_arch = "x86_64")]
use rnp_math::simd;
use std::marker::PhantomData;
use std::slice;

const FLAGS: LoopFlags = LoopFlags::NO_FP_ERRORS.with(LoopFlags::UNALIGNED_OK);

/// The loop that copies elements of `size` bytes which own nothing.
pub(super) fn copy_bytes(size: usize) -> Box<dyn Transfer> {
    match size {
        1 => Box::new(CopyFixed::<1>),
        2 => Box::new(CopyFixed::<2>),
        4 => Box::new(CopyFixed::<4>),
        8 => Box::new(CopyFixed::<8>),
        16 => Box::new(CopyFixed::<16>),
        size => Box::new(CopyBytes(size)),
    }
}

/// The loop that copies numbers of `size` bytes and reverses the bytes of each of their
/// `unit`-sized parts.
pub(super) fn copy_swapped(size: usize, unit: usize) -> Box<dyn Transfer> {
    match (unit, size) {
        (2, 2) => Box::new(CopySwapped::<u16, 1>(PhantomData)),
        (4, 4) => Box::new(CopySwapped::<u32, 1>(PhantomData)),
        (8, 8) => Box::new(CopySwapped::<u64, 1>(PhantomData)),
        (4, 8) => Box::new(CopySwapped::<u32, 2>(PhantomData)),
        (8, 16) => Box::new(CopySwapped::<u64, 2>(PhantomData)),
        _ => {
            debug_assert_eq!(unit, 1, "numbers have one or two parts");
            copy_bytes(size)
        }
    }
}

/// The size of the parts of an element whose bytes a different byte order reverses.
pub(super) fn order_unit(dtype: &DType) -> usize {
    match dtype.num() {
        TypeNum::Unicode => 4,
        num if num.is_complex() => num.itemsize() / 2,
        num if num.has_byteorder() => num.itemsize(),
        _ => 1,
    }
}

/// The size of the parts whose bytes have to be reversed to get to the native byte
/// order; 1 for native data.
pub(super) fn swap_unit(dtype: &DType) -> usize {
    if dtype.is_swapped() {
        order_unit(dtype)
    } else {
        1
    }
}

/// Reverses the bytes of every `unit`-sized group.
pub fn swap_bytes(data: &mut [u8], unit: usize) {
    fn swap_all<const N: usize>(data: &mut [u8]) {
        for group in data.as_chunks_mut::<N>().0 {
            group.reverse();
        }
    }
    match unit {
        0 | 1 => {}
        2 => swap_all::<2>(data),
        4 => swap_all::<4>(data),
        8 => swap_all::<8>(data),
        _ => data.chunks_exact_mut(unit).for_each(<[u8]>::reverse),
    }
}

/// Reverses the bytes of all numbers in an array, but not its dtype (`PyArray_Byteswap`). This is
/// done for one field after the other and one element after the other, which makes a difference if
/// they have bytes in common.
///
/// # Safety
/// The array must be writable.
pub unsafe fn swap_in_place(array: &RawArray) -> Result<()> {
    array.dtype.check_swappable()?;
    let run = StridedLoop::new(&array.shape, [(array.data, &array.strides)]);
    run.for_each(|[data], [stride], n| {
        // SAFETY: the loop stays within the array.
        unsafe { swap_run(&array.dtype, data, stride, n) };
        Ok(())
    })
}

/// Reverses the bytes of all numbers in `n` elements (`copyswapn` without a source).
///
/// # Safety
/// The elements must be writable.
unsafe fn swap_run(dtype: &DType, data: *mut u8, stride: isize, n: usize) {
    let size = dtype.itemsize();
    let elements = (0..n as isize).map(|i| data.wrapping_offset(i * stride));
    // SAFETY: fields and the parts of subarrays are within the elements.
    unsafe {
        if let (TypeNum::Void, Some(fields)) = (dtype.num(), dtype.fields()) {
            for field in fields {
                swap_run(&field.dtype, data.add(field.offset), stride, n);
            }
        } else if let Some((base, shape)) = dtype.subarray_info() {
            for part in elements {
                swap_run(
                    base,
                    part,
                    base.itemsize() as isize,
                    product(shape) as usize,
                );
            }
        } else if let Some(user) = dtype.user() {
            let swap = user.class().functions().swap.unwrap_or(|_| ());
            elements.for_each(|element| swap(element));
        } else if stride == size as isize {
            swap_bytes(slice::from_raw_parts_mut(data, n * size), order_unit(dtype));
        } else {
            for element in elements {
                swap_bytes(slice::from_raw_parts_mut(element, size), order_unit(dtype));
            }
        }
    }
}

/// Copies elements of any size.
pub(super) struct CopyBytes(pub(super) usize);

impl Transfer for CopyBytes {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let size = self.0;
        // SAFETY: the caller vouches for both runs.
        unsafe {
            if ss == size as isize && ds == ss {
                std::ptr::copy(src, dst, n * size);
            } else {
                for i in 0..n as isize {
                    copy_item(src.offset(i * ss), dst.offset(i * ds), size);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

/// Copies the `len` bytes of one element, which may overlap. Calling `memmove` would take longer
/// than that if there are only a few.
///
/// # Safety
/// The bytes must be readable and writable.
#[inline(always)]
pub(super) unsafe fn copy_item(src: *const u8, dst: *mut u8, len: usize) {
    /// Copies one or two integers, which have some bytes in common if `len` is not a multiple of
    /// their size. Both are read before anything is written.
    #[inline(always)]
    unsafe fn copy_ends<T: Copy>(src: *const u8, dst: *mut u8, len: usize) {
        let second = len - size_of::<T>();
        // SAFETY: `len` is between one and two times the size of an integer.
        unsafe {
            let first = src.cast::<T>().read_unaligned();
            let last = src.add(second).cast::<T>().read_unaligned();
            dst.cast::<T>().write_unaligned(first);
            dst.add(second).cast::<T>().write_unaligned(last);
        }
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        match len {
            0 => {}
            1 => dst.write(src.read()),
            2..=4 => copy_ends::<u16>(src, dst, len),
            5..=8 => copy_ends::<u32>(src, dst, len),
            9..=16 => copy_ends::<u64>(src, dst, len),
            17..=32 => copy_ends::<[u64; 2]>(src, dst, len),
            _ => std::ptr::copy(src, dst, len),
        }
    }
}

/// Sets the `len` bytes at the end of an element to zero, like [`copy_item`].
///
/// # Safety
/// The bytes must be writable.
#[inline(always)]
pub(super) unsafe fn zero_item(dst: *mut u8, len: usize) {
    #[inline(always)]
    unsafe fn zero_ends<T>(dst: *mut u8, len: usize) {
        // SAFETY: as for `copy_ends`.
        unsafe {
            std::ptr::write_bytes(dst, 0, size_of::<T>());
            std::ptr::write_bytes(dst.add(len - size_of::<T>()), 0, size_of::<T>());
        }
    }
    // SAFETY: guaranteed by the caller.
    unsafe {
        match len {
            0 => {}
            1 => dst.write(0),
            2..=4 => zero_ends::<u16>(dst, len),
            5..=8 => zero_ends::<u32>(dst, len),
            9..=16 => zero_ends::<u64>(dst, len),
            17..=32 => zero_ends::<[u64; 2]>(dst, len),
            _ => std::ptr::write_bytes(dst, 0, len),
        }
    }
}

/// Copies elements of a size known to the compiler.
struct CopyFixed<const N: usize>;

impl<const N: usize> Transfer for CopyFixed<N> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        // SAFETY: the caller vouches for both runs.
        unsafe {
            if ss == N as isize && ds == ss {
                std::ptr::copy(src, dst, n * N);
            } else if ss == 0 && n >= MIN_FILL && are_disjoint((src, 0, N), (dst, ds, N), n) {
                fill(src.cast::<[u8; N]>().read(), dst, ds, n);
            } else {
                for i in 0..n as isize {
                    let item = src.offset(i * ss).cast::<[u8; N]>().read();
                    dst.offset(i * ds).cast::<[u8; N]>().write(item);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

/// The length of runs from which on it pays off to find out whether a value can be kept in a
/// register while it is copied to all of their elements.
pub(super) const MIN_FILL: usize = 8;

/// Whether two runs of `n` elements share no memory.
#[inline(always)]
pub(super) fn are_disjoint(
    a: (*const u8, isize, usize),
    b: (*const u8, isize, usize),
    n: usize,
) -> bool {
    let bounds = |(ptr, stride, size): (*const u8, isize, usize)| {
        let last = ptr
            .addr()
            .wrapping_add_signed(stride.wrapping_mul(n as isize - 1));
        (ptr.addr().min(last), ptr.addr().max(last) + size)
    };
    let (a, b) = (bounds(a), bounds(b));
    a.1 <= b.0 || b.1 <= a.0
}

/// Whether NumPy could copy the elements of a run as integers.
fn is_aligned(ptr: *const u8, stride: isize, size: usize, n: usize) -> bool {
    let stride = if n > 1 { stride as usize } else { 0 };
    matches!(size, 1 | 2 | 4 | 8 | 16) && (ptr.addr() | stride).is_multiple_of(size.min(8))
}

/// Whether a single number that is copied to all of a run is read before any element is
/// written. This matters if it is among them: then NumPy does so only if the data is aligned,
/// and never for complex numbers.
fn is_read_once<const PARTS: usize>(
    src: *const u8,
    dst: *mut u8,
    ds: isize,
    n: usize,
    size: usize,
) -> bool {
    let step = if n > 1 { ds as usize } else { 0 };
    let is_aligned = (src.addr() | dst.addr() | step).is_multiple_of(size);
    n > 0 && (PARTS == 1 && is_aligned || are_disjoint((src, 0, size), (dst, ds, size), n))
}

/// Reads some elements before it writes the first of them if the runs overlap. This is the
/// effect of the buffers that NumPy uses if a loop does not work on the data as it is.
pub(super) struct ReadAhead {
    pub(super) inner: Box<dyn Transfer>,
    pub(super) src_size: usize,
    pub(super) dst_size: usize,
    /// How many elements to read at once.
    pub(super) block: usize,
}

impl Transfer for ReadAhead {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let size = self.src_size;
        if n == 0 || are_disjoint((src, ss, size), (dst, ds, self.dst_size), n) {
            // SAFETY: forwarded.
            return unsafe { self.inner.run(src, ss, dst, ds, n) };
        }
        // This is rare enough to not keep the memory. The elements remain unaligned if they
        // were, because what is written before an error can depend on it.
        let offset = usize::from(!is_aligned(src, ss, size, n));
        let mut memory = vec![0u64; (offset + self.block.min(n) * size).div_ceil(8)];
        for start in (0..n).step_by(self.block) {
            let count = self.block.min(n - start);
            // SAFETY: the caller vouches for both runs, and there is room for `count` elements
            // after the offset. They are plain data for the loops that need this.
            unsafe {
                let block = memory.as_mut_ptr().cast::<u8>().add(offset);
                for i in 0..count {
                    let item = src.offset((start + i) as isize * ss);
                    std::ptr::copy_nonoverlapping(item, block.add(i * size), size);
                }
                let dst = dst.offset(start as isize * ds);
                self.inner.run(block, size as isize, dst, ds, count)?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.inner.flags()
    }
}

/// Stores the same value in `n` elements, which need not be aligned.
///
/// # Safety
/// The elements must be writable.
#[inline(always)]
pub(super) unsafe fn fill<T: Copy>(value: T, dst: *mut u8, stride: isize, n: usize) {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if stride == size_of::<T>() as isize {
            for i in 0..n {
                dst.cast::<T>().add(i).write_unaligned(value);
            }
        } else {
            for i in 0..n as isize {
                dst.offset(i * stride).cast::<T>().write_unaligned(value);
            }
        }
    }
}

/// Integers whose bytes can be reversed.
pub(super) trait SwapBytes: Copy + 'static {
    fn swap(self) -> Self;
}

macro_rules! swap_bytes {
    ($($int:ty)*) => {$(
        impl SwapBytes for $int {
            #[inline(always)]
            fn swap(self) -> $int {
                self.swap_bytes()
            }
        }
    )*};
}
swap_bytes!(u16 u32 u64);

/// Copies elements that consist of `K` parts of type `T`, reversing the bytes of each.
struct CopySwapped<T, const K: usize>(PhantomData<fn(T)>);

/// Copies adjacent integers of any alignment with their bytes reversed.
///
/// # Safety
/// The integers must be readable and writable.
#[inline]
pub(super) unsafe fn swap_adjacent<T: SwapBytes>(src: *const T, dst: *mut T, n: usize) {
    #[inline(always)]
    unsafe fn swap_all<T: SwapBytes>(src: *const T, dst: *mut T, n: usize) {
        for i in 0..n {
            // SAFETY: guaranteed by the caller.
            unsafe {
                dst.add(i)
                    .write_unaligned(src.add(i).read_unaligned().swap())
            };
        }
    }
    /// The same, compiled for CPUs that can shuffle bytes.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn swap_all_avx2<T: SwapBytes>(src: *const T, dst: *mut T, n: usize) {
        // SAFETY: guaranteed by the caller.
        unsafe { swap_all(src, dst, n) }
    }
    #[cfg(target_arch = "x86_64")]
    if n >= 16 && simd::level() >= simd::Level::X86V3 {
        // SAFETY: the CPU has AVX2; otherwise guaranteed by the caller.
        return unsafe { swap_all_avx2(src, dst, n) };
    }
    // SAFETY: guaranteed by the caller.
    unsafe { swap_all(src, dst, n) }
}

/// # Safety
/// The element must be readable.
#[inline(always)]
unsafe fn read_swapped<T: SwapBytes, const K: usize>(src: *const u8) -> [T; K] {
    // SAFETY: guaranteed by the caller.
    let mut item = unsafe { src.cast::<[T; K]>().read_unaligned() };
    for part in &mut item {
        *part = part.swap();
    }
    item
}

/// Copies elements one after the other and reverses the bytes of their parts.
///
/// # Safety
/// As for [`Transfer::run`].
#[inline]
unsafe fn swap_strided<T: SwapBytes, const K: usize>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) {
    #[inline(always)]
    unsafe fn swap_all<T: SwapBytes, const K: usize>(
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) {
        for i in 0..n as isize {
            // SAFETY: guaranteed by the caller.
            unsafe {
                let item = read_swapped::<T, K>(src.offset(i * ss));
                dst.offset(i * ds).cast::<[T; K]>().write_unaligned(item);
            }
        }
    }
    /// The same, compiled for CPUs that can shuffle the bytes of several parts at once.
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn swap_all_avx2<T: SwapBytes, const K: usize>(
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) {
        // SAFETY: guaranteed by the caller.
        unsafe { swap_all::<T, K>(src, ss, dst, ds, n) }
    }
    #[cfg(target_arch = "x86_64")]
    if K > 1 && n >= 16 && simd::level() >= simd::Level::X86V3 {
        // SAFETY: the CPU has AVX2; otherwise guaranteed by the caller.
        return unsafe { swap_all_avx2::<T, K>(src, ss, dst, ds, n) };
    }
    // SAFETY: guaranteed by the caller.
    unsafe { swap_all::<T, K>(src, ss, dst, ds, n) }
}

impl<T: SwapBytes, const K: usize> Transfer for CopySwapped<T, K> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let size = (K * size_of::<T>()) as isize;
        // SAFETY: the caller vouches for both runs.
        unsafe {
            if ss == size && ds == size {
                swap_adjacent(src.cast::<T>(), dst.cast::<T>(), n * K);
            } else if ss == 0 && is_read_once::<K>(src, dst, ds, n, size as usize) {
                fill(read_swapped::<T, K>(src), dst, ds, n);
            } else {
                swap_strided::<T, K>(src, ss, dst, ds, n);
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        FLAGS
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::StructBuilder;

    /// Copies seven elements in all combinations of strides and compares with a
    /// simple loop.
    fn check(transfer: &dyn Transfer, size: usize, unit: usize) {
        let src: Vec<u8> = (0..7 * 3 * size).map(|i| i as u8).collect();
        let item = |start: usize| {
            let mut item = src[start..start + size].to_vec();
            swap_bytes(&mut item, unit);
            item
        };
        for (src_step, dst_step) in [
            (1, 1),
            (1, 2),
            (3, 1),
            (0, 1),
            (0, 3),
            (2, 2),
            (-1, 1),
            (3, -2),
        ] {
            let start = |step: isize| {
                if step < 0 {
                    (-step) as usize * 6 * size
                } else {
                    0
                }
            };
            let (ss, ds) = (src_step * size as isize, dst_step * size as isize);
            let mut dst = vec![0xaa; src.len()];
            let mut expected = dst.clone();
            for i in 0..7 {
                let from = (start(src_step) as isize + i * ss) as usize;
                let to = (start(dst_step) as isize + i * ds) as usize;
                expected[to..to + size].copy_from_slice(&item(from));
            }
            // SAFETY: within both buffers.
            unsafe {
                let (src, dst) = (
                    src.as_ptr().add(start(src_step)),
                    dst.as_mut_ptr().add(start(dst_step)),
                );
                transfer.run(src, ss, dst, ds, 7).unwrap();
            }
            assert_eq!(dst, expected, "size {size}, strides {ss} and {ds}");
        }
    }

    #[test]
    fn copies() {
        for size in [1, 2, 3, 4, 8, 12, 16, 40] {
            check(&*copy_bytes(size), size, 1);
        }
        for (text, unit) in [
            (">i2", 2),
            (">f4", 4),
            (">i8", 8),
            (">c8", 4),
            (">c16", 8),
            (">M8[s]", 8),
        ] {
            let dtype = DType::parse(text).unwrap();
            assert_eq!(
                (swap_unit(&dtype), order_unit(&dtype.to_native())),
                (unit, unit)
            );
            check(
                &*copy_swapped(dtype.itemsize(), unit),
                dtype.itemsize(),
                unit,
            );
        }
    }

    #[test]
    fn single_elements() {
        for len in 0..70 {
            let data: Vec<u8> = (1..=140).collect();
            // Forwards and backwards within the same memory.
            for (from, to) in [(0, 70), (0, 1), (1, 0), (5, 9), (9, 5), (3, 3)] {
                let mut found = data.clone();
                let start = found.as_mut_ptr();
                // SAFETY: at most 140 bytes are used.
                unsafe { copy_item(start.add(from), start.add(to), len) };
                let mut expected = data.clone();
                expected.copy_within(from..from + len, to);
                assert_eq!(found, expected);
            }
            let mut found = data.clone();
            // SAFETY: as above.
            unsafe { zero_item(found.as_mut_ptr().add(2), len) };
            let mut expected = data;
            expected[2..2 + len].fill(0);
            assert_eq!(found, expected);
        }
    }

    #[test]
    fn long_runs_are_swapped() {
        let src: Vec<u32> = (0..1001).collect();
        let mut dst = vec![0u32; 1001];
        // SAFETY: both have the same length.
        unsafe {
            copy_swapped(4, 4)
                .run(src.as_ptr().cast(), 4, dst.as_mut_ptr().cast(), 4, 1001)
                .unwrap();
        }
        assert!(dst.iter().zip(&src).all(|(d, s)| d.swap_bytes() == *s));
    }

    #[test]
    fn overlapping_runs_are_copied_in_order() {
        let mut data: Vec<u32> = (0..10).collect();
        let start = data.as_mut_ptr().cast::<u8>();
        // a = np.arange(10, dtype="u4"); a[::2] = a[:5]
        // SAFETY: within the buffer.
        unsafe { copy_bytes(4).run(start, 4, start, 8, 5).unwrap() };
        assert_eq!(data, [0, 1, 1, 3, 1, 5, 3, 7, 1, 9]);
    }

    #[test]
    fn one_element_of_the_target_for_all() {
        let values = [0x0102_0304u32; 3];
        let swapped = values[0].swap_bytes();
        // a[...] = a[1]
        let repeat = |transfer: &dyn Transfer, shift: usize| {
            let mut memory = [0u32; 4];
            let start = memory.as_mut_ptr().cast::<u8>().wrapping_add(shift);
            // SAFETY: within the memory.
            unsafe {
                std::ptr::copy_nonoverlapping(values.as_ptr().cast(), start, 12);
                transfer.run(start.add(4), 0, start, 4, 3).unwrap();
                start.cast::<[u32; 3]>().read_unaligned()
            }
        };
        assert_eq!(repeat(&*copy_bytes(4), 0), values);
        assert_eq!(repeat(&*copy_bytes(4), 1), values);
        assert_eq!(repeat(&*copy_swapped(4, 4), 0), [swapped; 3]);
        // Without alignment, NumPy sees what it has written.
        assert_eq!(
            repeat(&*copy_swapped(4, 4), 1),
            [swapped, swapped, values[0]]
        );

        // Complex numbers are read again in any case.
        let mut memory = [1u32, 2, 1, 2, 1, 2];
        let start = memory.as_mut_ptr().cast::<u8>();
        // SAFETY: within the memory.
        unsafe {
            copy_swapped(8, 4)
                .run(start.add(8), 0, start, 8, 3)
                .unwrap()
        };
        let (one, two) = (1u32.swap_bytes(), 2u32.swap_bytes());
        assert_eq!(memory, [one, two, one, two, 1, 2]);
    }

    /// Shared bytes are reversed as often as there are fields or elements that have them.
    #[test]
    fn swapping_in_place() {
        let swap = |bytes: &mut [u8], shape: &[isize], strides: &[isize], dtype: DType| {
            let array = RawArray::new(bytes.as_mut_ptr(), shape, strides, dtype, true);
            // SAFETY: the elements are within the slice.
            unsafe { swap_in_place(&array).unwrap() };
        };
        let mut fields = StructBuilder::new(false);
        for (name, dtype, offset) in [("a", "i4", 0), ("b", "i2", 3), ("c", "i2", 5)] {
            let dtype = DType::parse(dtype).unwrap();
            fields
                .place(None, dtype, Some(offset), || Ok(name.into()))
                .unwrap();
        }
        let dtype = fields.finish().unwrap();
        let mut bytes = [0, 1, 2, 3, 4, 5, 6];
        swap(&mut bytes, &[1], &[7], dtype);
        assert_eq!(bytes, [3, 2, 1, 4, 0, 6, 5]);

        for n in 0..4 {
            let mut bytes = [0, 1];
            swap(&mut bytes, &[n], &[0], DType::of::<i16>());
            assert_eq!(bytes, if n % 2 == 1 { [1, 0] } else { [0, 1] });
        }
    }

    #[test]
    fn reading_ahead() {
        // Writes twice as fast as it reads.
        let widen = |block| {
            let transfer = ReadAhead {
                inner: super::super::numeric(TypeNum::UByte, TypeNum::UShort, true),
                src_size: 1,
                dst_size: 2,
                block,
            };
            let mut memory: Vec<u8> = (0..16).collect();
            let start = memory.as_mut_ptr();
            // SAFETY: within the memory.
            unsafe { transfer.run(start.add(4), 1, start, 2, 6).unwrap() };
            // SAFETY: as above, for six elements.
            unsafe { start.cast::<[u16; 6]>().read_unaligned() }
        };
        assert_eq!(widen(1), [4, 5, 6, 7, 8, 0]);
        assert_eq!(widen(2), [4, 5, 6, 7, 8, 9]);
        assert_eq!(widen(128), [4, 5, 6, 7, 8, 9]);
    }
}
