//! Copying elements one at a time.
//!
//! What an index selects is scattered over memory, so that elements have to be
//! moved one by one. The loops doing that are compiled for each of the common
//! element sizes, where a copy is an instruction or two, and once for each other
//! way of copying. [`with_mover`] picks the right one before the loop starts.

use crate::dtype::{DType, ItemFlags, TypeNum};
use crate::error::Result;
use crate::object::{self, ObjPtr, ObjectVTable};
use crate::raw::is_aligned_for;
use crate::transfer::{LoopFlags, Request, Transfer, find};

/// Copies an element from one place to another.
pub(super) trait CopyItem {
    /// The size of an element if the compiler knows it, otherwise 0.
    const SIZE: isize = 0;
    /// Whether elements are plain data, so that several of them can be copied as if
    /// they were one big element.
    const PLAIN: bool = false;
    /// Whether it pays to look for elements that can be copied together.
    const PREFERS_RUNS: bool = false;

    /// # Safety
    /// `src` must be a valid element and `dst` a writable one that is valid or
    /// zeroed. They may be the same element but not overlap otherwise.
    unsafe fn copy(&self, src: *const u8, dst: *mut u8) -> Result<()>;

    /// Copies `n` elements at regular intervals.
    ///
    /// # Safety
    /// As for [`copy`](Self::copy), for all of them. The runs may be the same but
    /// not overlap otherwise.
    #[inline]
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        // SAFETY: forwarded.
        if unsafe { self.run_at_once(src, src_stride, dst, dst_stride, n) } {
            return Ok(());
        }
        for i in 0..n as isize {
            // SAFETY: within both runs.
            unsafe { self.copy(src.offset(i * src_stride), dst.offset(i * dst_stride))? };
        }
        Ok(())
    }

    /// Does the same as [`run`](Self::run) if there is a quicker way than going
    /// through the elements one by one, and returns whether there was.
    ///
    /// # Safety
    /// As for [`run`](Self::run).
    #[inline(always)]
    unsafe fn run_at_once(
        &self,
        _src: *const u8,
        _src_stride: isize,
        _dst: *mut u8,
        _dst_stride: isize,
        _n: usize,
    ) -> bool {
        false
    }

    /// Writes `n` copies of an element of `size` bytes one after the other. The
    /// `spare` bytes that follow them may change as well.
    ///
    /// # Safety
    /// As for [`copy`](Self::copy), for each of the copies. The spare bytes must be
    /// writable.
    #[inline]
    unsafe fn fill(
        &self,
        src: *const u8,
        dst: *mut u8,
        size: usize,
        n: usize,
        _spare: usize,
    ) -> Result<()> {
        // SAFETY: forwarded.
        unsafe { self.run(src, 0, dst, size as isize, n) }
    }
}

/// Plain data of a size known to the compiler.
pub(super) struct Fixed<const N: usize>;

impl<const N: usize> CopyItem for Fixed<N> {
    const SIZE: isize = N as isize;
    const PLAIN: bool = true;

    #[inline(always)]
    unsafe fn copy(&self, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: both elements have `N` bytes.
        unsafe { dst.cast::<[u8; N]>().write(src.cast::<[u8; N]>().read()) };
        Ok(())
    }

    #[inline(always)]
    unsafe fn run_at_once(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> bool {
        if dst_stride != N as isize {
            return false;
        }
        // SAFETY: within both runs.
        unsafe {
            if src_stride == N as isize {
                std::ptr::copy(src, dst, n * N);
                return true;
            }
            if src_stride == 0 && n > 0 {
                let item = src.cast::<[u8; N]>().read();
                for i in 0..n {
                    dst.cast::<[u8; N]>().add(i).write(item);
                }
                return true;
            }
        }
        false
    }

    #[inline(always)]
    unsafe fn fill(
        &self,
        src: *const u8,
        dst: *mut u8,
        _: usize,
        n: usize,
        spare: usize,
    ) -> Result<()> {
        if N > HALF_BLOCK || !N.is_power_of_two() || spare < 2 * HALF_BLOCK {
            // SAFETY: forwarded.
            return unsafe { self.run(src, 0, dst, N as isize, n) };
        }
        // SAFETY: the element is valid, and there is room for a block after the last
        // copy.
        unsafe {
            if N == HALF_BLOCK {
                fill_with_blocks(src.cast::<u128>().read_unaligned(), dst, n * N);
            } else {
                fill_with_blocks([repeated::<N>(src); 2], dst, n * N);
            }
        }
        Ok(())
    }
}

/// Copies of small elements are written in blocks of twice this many bytes.
const HALF_BLOCK: usize = 16;

/// Writes copies of `half`, two at a time, until at least `len` bytes are filled.
/// The first two are always written: that takes no longer than finding out that
/// there is nothing to do, and `len` is hard to predict for the processor if it
/// keeps changing.
///
/// # Safety
/// There must be room for `len` bytes, rounded up to a whole block, and for one
/// block in any case.
#[inline(always)]
unsafe fn fill_with_blocks<T: Copy>(half: T, dst: *mut u8, len: usize) {
    const { assert!(size_of::<T>() == HALF_BLOCK) };
    let mut offset = 0;
    loop {
        // SAFETY: the block starts before the end or is the first one.
        unsafe {
            let block = dst.add(offset).cast::<T>();
            block.write_unaligned(half);
            block.add(1).write_unaligned(half);
        }
        offset += 2 * HALF_BLOCK;
        if offset >= len {
            return;
        }
    }
}

/// Copies of an element of `N` bytes, a power of two up to 8, that fill 8 bytes.
///
/// # Safety
/// The element must be readable.
#[inline(always)]
unsafe fn repeated<const N: usize>(item: *const u8) -> u64 {
    const WORD: usize = size_of::<u64>();
    let len = N.min(WORD);
    let mut word = [0; WORD];
    // SAFETY: guaranteed by the caller.
    word[..len].copy_from_slice(&unsafe { item.cast::<[u8; N]>().read() }[..len]);
    // Multiplying the lowest `N` bytes by this puts copies of them in the others.
    let factor = u64::MAX / (u64::MAX >> (8 * (WORD - len)));
    u64::from_ne_bytes(u64::from_le_bytes(word).wrapping_mul(factor).to_le_bytes())
}

/// Plain data of any size.
pub(super) struct Bytes(pub usize);

impl CopyItem for Bytes {
    const PLAIN: bool = true;
    const PREFERS_RUNS: bool = true;

    #[inline]
    unsafe fn copy(&self, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: both elements have this many bytes.
        unsafe { std::ptr::copy(src, dst, self.0) };
        Ok(())
    }

    #[inline]
    unsafe fn run_at_once(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> bool {
        let is_block = src_stride == self.0 as isize && dst_stride == src_stride;
        if is_block {
            // SAFETY: within both runs.
            unsafe { std::ptr::copy(src, dst, n * self.0) };
        }
        is_block
    }

    #[inline]
    unsafe fn fill(
        &self,
        src: *const u8,
        dst: *mut u8,
        size: usize,
        n: usize,
        _spare: usize,
    ) -> Result<()> {
        // The copies there are so far can be copied all at once, but only a cache's
        // worth of them.
        const MOST: usize = 4096;
        let (mut together, mut done) = (0, 0);
        while done < n {
            // SAFETY: the first copies are complete, and the next ones come after
            // them.
            unsafe {
                let next = dst.add(done * size);
                if done < 2 {
                    std::ptr::copy_nonoverlapping(src, next, size);
                    done += 1;
                } else {
                    let count = together.min(n - done);
                    std::ptr::copy_nonoverlapping(dst, next, count * size);
                    done += count;
                }
            }
            if together * size < MOST {
                together = done;
            }
        }
        Ok(())
    }
}

/// References to host objects.
#[derive(Clone, Copy)]
pub(super) struct Objects(&'static ObjectVTable);

impl CopyItem for Objects {
    const SIZE: isize = size_of::<ObjPtr>() as isize;

    #[inline]
    unsafe fn copy(&self, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: both elements hold null or an object. The new reference is
        // taken first, in case the old one was all that kept it alive.
        unsafe {
            let object = src.cast::<ObjPtr>().read_unaligned();
            if !object.is_null() {
                (self.0.incref)(object);
            }
            let old = dst.cast::<ObjPtr>().read_unaligned();
            dst.cast::<ObjPtr>().write_unaligned(object);
            if !old.is_null() {
                (self.0.decref)(old);
            }
        }
        Ok(())
    }
}

/// Everything else, including conversions.
pub(super) struct Through<'a>(pub &'a dyn Transfer);

impl CopyItem for Through<'_> {
    const PREFERS_RUNS: bool = true;

    #[inline]
    unsafe fn copy(&self, src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: forwarded.
        unsafe { self.0.run(src, 0, dst, 0, 1) }
    }

    #[inline]
    unsafe fn run(
        &self,
        src: *const u8,
        src_stride: isize,
        dst: *mut u8,
        dst_stride: isize,
        n: usize,
    ) -> Result<()> {
        // SAFETY: forwarded.
        unsafe { self.0.run(src, src_stride, dst, dst_stride, n) }
    }
}

/// How elements get from one array to another.
pub(super) enum Mover {
    /// As they are, all of this many bytes.
    Bytes(usize),
    Objects(Objects),
    Transfer(Box<dyn Transfer>),
}

impl Mover {
    /// The way from elements of `src` to elements of `dst`. `whole` tells that
    /// bytes which do not belong to any field of a structure may be copied too.
    pub fn new(src: &DType, dst: &DType, aligned: bool, whole: bool) -> Result<Mover> {
        if src.num() == TypeNum::Object && src == dst {
            return Ok(Mover::Objects(Objects(object::vtable()?)));
        }
        if !src.has_refs() && (whole || is_trivially_copyable(src)) && src == dst {
            return Ok(Mover::Bytes(src.itemsize()));
        }
        Ok(Mover::Transfer(find(&Request {
            aligned,
            ..Request::new(src, dst)
        })?))
    }

    /// Whether floating point errors have to be reported.
    pub fn may_raise(&self) -> bool {
        match self {
            Mover::Transfer(transfer) => !transfer.flags().contains(LoopFlags::NO_FP_ERRORS),
            _ => false,
        }
    }
}

/// Whether all bytes of an element belong to it. Those between the fields of a
/// structure may belong to another field of the array it is a view of.
pub(super) fn is_trivially_copyable(dtype: &DType) -> bool {
    !dtype.flags().contains(ItemFlags::NOT_TRIVIALLY_COPYABLE)
}

/// Whether NumPy copies elements as if they were an unsigned integer of the
/// same size (`IsUintAligned` and the `switch` over element sizes in
/// `mapiter_get`), which includes the gaps between the fields of a structure.
pub(super) fn is_like_uint(
    data: *const u8,
    shape: &[isize],
    strides: &[isize],
    size: usize,
) -> bool {
    matches!(size, 1 | 2 | 4 | 8 | 16)
        && is_aligned_for(data, shape, strides, size.min(align_of::<u64>()))
}

/// Compiles `$body` for each kind of [`CopyItem`], bound to `$item`, and runs
/// the one for `$mover`.
macro_rules! with_mover {
    ($mover:expr, $item:ident => $body:expr) => {
        match $mover {
            $crate::index::copy::Mover::Bytes(1) => {
                let $item = &$crate::index::copy::Fixed::<1>;
                $body
            }
            $crate::index::copy::Mover::Bytes(2) => {
                let $item = &$crate::index::copy::Fixed::<2>;
                $body
            }
            $crate::index::copy::Mover::Bytes(4) => {
                let $item = &$crate::index::copy::Fixed::<4>;
                $body
            }
            $crate::index::copy::Mover::Bytes(8) => {
                let $item = &$crate::index::copy::Fixed::<8>;
                $body
            }
            $crate::index::copy::Mover::Bytes(12) => {
                let $item = &$crate::index::copy::Fixed::<12>;
                $body
            }
            $crate::index::copy::Mover::Bytes(16) => {
                let $item = &$crate::index::copy::Fixed::<16>;
                $body
            }
            $crate::index::copy::Mover::Bytes(24) => {
                let $item = &$crate::index::copy::Fixed::<24>;
                $body
            }
            $crate::index::copy::Mover::Bytes(32) => {
                let $item = &$crate::index::copy::Fixed::<32>;
                $body
            }
            $crate::index::copy::Mover::Bytes(size) => {
                let $item = &$crate::index::copy::Bytes(*size);
                $body
            }
            $crate::index::copy::Mover::Objects(objects) => {
                let $item = objects;
                $body
            }
            $crate::index::copy::Mover::Transfer(transfer) => {
                let $item = &$crate::index::copy::Through(&**transfer);
                $body
            }
        }
    };
}
pub(super) use with_mover;

#[cfg(test)]
mod tests {
    use super::*;

    /// Sizes that have a loop of their own, and some that share one.
    const SIZES: [usize; 10] = [1, 2, 3, 4, 8, 12, 16, 24, 32, 40];

    fn mover_for(size: usize) -> Mover {
        let dtype: DType = format!("V{size}").parse().unwrap();
        Mover::new(&dtype, &dtype, false, true).unwrap()
    }

    #[test]
    fn elements_of_any_size() {
        const COUNT: usize = 5;
        for size in SIZES {
            let mover = mover_for(size);
            let element = |i: usize| (0..size).map(move |j| (i * size + j + 1) as u8);
            let src: Vec<u8> = (0..COUNT).flat_map(element).collect();
            for gap in [0, 1] {
                for backwards in [false, true] {
                    let step = size + gap;
                    let mut dst = vec![0u8; COUNT * step];
                    let (first, stride) = if backwards {
                        ((COUNT - 1) * step, -(step as isize))
                    } else {
                        (0, step as isize)
                    };
                    with_mover!(&mover, item => {
                        let to = dst.as_mut_ptr().wrapping_add(first);
                        // SAFETY: the elements are within both vectors.
                        unsafe { item.run(src.as_ptr(), size as isize, to, stride, COUNT).unwrap() };
                    });
                    for (i, found) in dst.chunks(step).enumerate() {
                        let i = if backwards { COUNT - 1 - i } else { i };
                        let expected = element(i).chain(std::iter::repeat_n(0, gap));
                        assert_eq!(found, expected.collect::<Vec<_>>());
                    }
                }
            }
        }
    }

    #[test]
    fn many_copies_of_one_element() {
        for size in SIZES.into_iter().chain([1500]) {
            let mover = mover_for(size);
            let element: Vec<u8> = (1..=250).cycle().take(size).collect();
            for count in [0, 1, 2, 3, 7, 50] {
                // Whatever is not spare must stay as it is.
                for spare in [0, 31, 32, 100] {
                    let mut out = vec![0u8; count * size + spare + 1];
                    with_mover!(&mover, item => {
                        // SAFETY: the vector has room for all of it.
                        unsafe { item.fill(element.as_ptr(), out.as_mut_ptr(), size, count, spare).unwrap() };
                    });
                    assert!(
                        out[..count * size]
                            .chunks(size)
                            .all(|found| found == element)
                    );
                    assert_eq!(out[count * size + spare], 0);
                }
            }
            let mut out = vec![0u8; 4 * size];
            with_mover!(&mover, item => {
                // SAFETY: as above.
                unsafe { item.run(element.as_ptr(), 0, out.as_mut_ptr(), 2 * size as isize, 2).unwrap() };
            });
            let expected = [&element[..], &vec![0; size]].concat().repeat(2);
            assert_eq!(out, expected);
        }
    }
}
