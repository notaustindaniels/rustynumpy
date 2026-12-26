//! Building blocks of kernels: plain copies, byte swaps, and conversions in several steps
//! through small buffers (`_strided_to_strided_*` in `lowlevel_strided_loops.c.src`,
//! `strided_to_strided_multistep_cast` in `dtype_transfer.c`).

use std::mem::MaybeUninit;

use super::{CastFn, CastLoop};
use crate::dtype::DType;
use crate::error::Result;

/// Elements in a buffer (`NPY_LOWLEVEL_BUFFER_BLOCKSIZE`).
pub(super) const BLOCK: usize = 128;

/// Largest element of a numeric dtype.
const MAX_NUMBER: usize = 16;

/// Memory for one block of numbers.
#[repr(align(16))]
struct Buffer([MaybeUninit<u8>; BLOCK * MAX_NUMBER]);

impl Buffer {
    fn new() -> Buffer {
        Buffer([MaybeUninit::uninit(); BLOCK * MAX_NUMBER])
    }
    fn as_mut_ptr(&mut self) -> *mut u8 {
        self.0.as_mut_ptr() as *mut u8
    }
}

/// Room for one block of elements, on the stack if they are not larger than numbers.
pub(super) struct Room {
    on_stack: Buffer,
    on_heap: Vec<u128>,
}

impl Room {
    pub fn new() -> Room {
        Room { on_stack: Buffer::new(), on_heap: Vec::new() }
    }
    /// Uninitialised memory for a block of `n` elements of `size` bytes, or for all if they
    /// are fewer than a block.
    pub fn elements(&mut self, size: usize, n: usize) -> *mut u8 {
        if size <= MAX_NUMBER {
            return self.on_stack.as_mut_ptr();
        }
        self.on_heap.resize((size * n.min(BLOCK)).div_ceil(size_of::<u128>()), 0);
        self.on_heap.as_mut_ptr() as *mut u8
    }
}

/// `n` elements of `N` bytes each: `f` makes the new element from the old one.
#[inline(always)]
unsafe fn map<const N: usize>(
    (src, ss): (*const u8, isize),
    (dst, ds): (*mut u8, isize),
    n: usize,
    f: impl Fn(MaybeUninit<[u8; N]>) -> MaybeUninit<[u8; N]>,
) {
    // `MaybeUninit` copies padding and pointers faithfully.
    type Element<const N: usize> = MaybeUninit<[u8; N]>;
    let size = N as isize;
    // SAFETY: the caller guarantees `n` valid elements at these strides.
    unsafe {
        if ss == size && ds == size {
            for i in 0..n {
                let v = (src.add(i * N) as *const Element<N>).read();
                (dst.add(i * N) as *mut Element<N>).write(f(v));
            }
        } else if ss == 0 && ds == size && n > 0 {
            // One element to many: LLVM turns this into wide stores.
            let v = f((src as *const Element<N>).read());
            for i in 0..n {
                (dst.add(i * N) as *mut Element<N>).write(v);
            }
        } else {
            for i in 0..n as isize {
                let v = (src.wrapping_offset(i * ss) as *const Element<N>).read();
                (dst.wrapping_offset(i * ds) as *mut Element<N>).write(f(v));
            }
        }
    }
}

/// Plain byte copy of elements of `N` bytes; see [`CastFn`].
unsafe fn copy<const N: usize>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        if ss == N as isize && ds == N as isize {
            std::ptr::copy(src, dst, n * N);
        } else {
            map::<N>((src, ss), (dst, ds), n, |v| v);
        }
    }
    Ok(())
}

/// Plain byte copy of elements of `size` bytes.
pub fn copy_loop(size: usize) -> CastLoop {
    let direct: CastFn = match size {
        1 => copy::<1>,
        2 => copy::<2>,
        4 => copy::<4>,
        8 => copy::<8>,
        16 => copy::<16>,
        _ => {
            return CastLoop::from_closure(move |src, ss, dst, ds, n| {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    if ss == size as isize && ds == size as isize {
                        std::ptr::copy(src, dst, n * size);
                        return Ok(());
                    }
                    for i in 0..n as isize {
                        let to = dst.wrapping_offset(i * ds);
                        std::ptr::copy(src.wrapping_offset(i * ss), to, size);
                    }
                }
                Ok(())
            })
            .no_fpe();
        }
    };
    CastLoop::direct(direct).no_fpe()
}

/// Reverses the bytes of each unit of `UNIT` bytes, `N / UNIT` of which are an element.
unsafe fn swap<const N: usize, const UNIT: usize>(
    src: *const u8,
    ss: isize,
    dst: *mut u8,
    ds: isize,
    n: usize,
) -> Result<()> {
    // SAFETY: guaranteed by the caller. Numbers have no padding: all bytes are initialised.
    unsafe {
        let (mut src, mut dst, mut n) = (src, dst, n);
        if ss == N as isize && ds == N as isize {
            let done = swap_vectors::<UNIT>(src, dst, n * N);
            (src, dst, n) = (src.add(done), dst.add(done), n - done / N);
        }
        map::<N>((src, ss), (dst, ds), n, |v| {
            let mut bytes = v.assume_init();
            for unit in bytes.as_chunks_mut::<UNIT>().0 {
                unit.reverse();
            }
            MaybeUninit::new(bytes)
        });
    }
    Ok(())
}

/// Swaps most of `len` contiguous bytes in vectors and returns how many: a multiple of 32.
#[inline(always)]
unsafe fn swap_vectors<const UNIT: usize>(src: *const u8, dst: *mut u8, len: usize) -> usize {
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    // SAFETY: SSE2 is part of x86-64, and the caller guarantees `len` bytes on both sides.
    unsafe {
        use std::arch::x86_64::*;
        let swap = |at: usize| {
            let v = _mm_loadu_si128(src.add(at) as *const __m128i);
            // First the bytes of each 16 bit word, then the words of each unit.
            let v = _mm_or_si128(_mm_slli_epi16::<8>(v), _mm_srli_epi16::<8>(v));
            let v = match UNIT {
                2 => v,
                4 => _mm_shufflehi_epi16::<0b10_11_00_01>(_mm_shufflelo_epi16::<0b10_11_00_01>(v)),
                _ => _mm_shufflehi_epi16::<0b00_01_10_11>(_mm_shufflelo_epi16::<0b00_01_10_11>(v)),
            };
            _mm_storeu_si128(dst.add(at) as *mut __m128i, v);
        };
        let whole = len & !31;
        let mut at = 0;
        while at < whole {
            swap(at);
            swap(at + 16);
            at += 32;
        }
        whole
    }
    #[cfg(not(all(target_arch = "x86_64", not(miri))))]
    {
        let _ = (src, dst, len);
        0
    }
}

/// Bytes that change places when the byte order of a number changes: a complex number has
/// two parts.
pub(super) fn swap_unit(dtype: &DType) -> usize {
    if dtype.num().is_complex() { dtype.itemsize() / 2 } else { dtype.itemsize() }
}

/// Copy of elements of `size` bytes that changes the byte order of their units of `unit`
/// bytes: whole numbers, parts of complex numbers or characters.
pub(super) fn swap_loop(size: usize, unit: usize) -> CastLoop {
    let direct: CastFn = match (size, unit) {
        (2, 2) => swap::<2, 2>,
        (4, 4) => swap::<4, 4>,
        (8, 8) => swap::<8, 8>,
        (8, 4) => swap::<8, 4>,
        (16, 8) => swap::<16, 8>,
        _ if unit == 1 => return copy_loop(size),
        _ => {
            debug_assert!(unit == 4 && size.is_multiple_of(4));
            let (count, unit) = (size / unit, unit as isize);
            return CastLoop::from_closure(move |src, ss, dst, ds, n| {
                // SAFETY: guaranteed by the caller.
                unsafe {
                    if ss == size as isize && ds == size as isize {
                        return swap::<4, 4>(src, unit, dst, unit, n * count);
                    }
                    for i in 0..n as isize {
                        let (from, to) = (src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds));
                        swap::<4, 4>(from, unit, to, unit, count)?;
                    }
                }
                Ok(())
            })
            .no_fpe();
        }
    };
    CastLoop::direct(direct).no_fpe()
}

/// Are `n` elements of a dtype of `size` bytes aligned in the eyes of `copycast_isaligned`?
/// NumPy asks for the alignment of an unsigned integer of the same size, which is larger than
/// that of `complex64`. Sizes that no integer has are never aligned.
pub(super) fn is_aligned(ptr: *const u8, stride: isize, n: usize, size: usize) -> bool {
    let align = match size {
        1 | 2 | 4 | 8 => size,
        16 => 8,
        _ => return false,
    };
    let stride = if n > 1 { stride as usize } else { 0 };
    (ptr as usize | stride) & (align - 1) == 0
}

/// Conversion between the numeric dtypes `from` and `to` by a kernel for native byte order.
/// Swapped elements, on at least one side, go through a buffer, block by block.
pub(super) fn swapping(
    from: &DType,
    to: &DType,
    kernel: impl Fn(*const u8, isize, *mut u8, isize, usize) -> Result<()> + Send + Sync + 'static,
) -> CastLoop {
    let side = |dtype: &DType| {
        let size = dtype.itemsize();
        debug_assert!(size <= MAX_NUMBER);
        (size as isize, dtype.is_swapped().then(|| swap_loop(size, swap_unit(dtype))))
    };
    let ((from_size, read), (to_size, write)) = (side(from), side(to));
    CastLoop::from_closure(move |mut src, ss, mut dst, ds, mut n| {
        let (mut input, mut output) = (Buffer::new(), Buffer::new());
        let (input, output) = (input.as_mut_ptr(), output.as_mut_ptr());
        while n > 0 {
            let len = n.min(BLOCK);
            // SAFETY: the caller guarantees `n` valid elements, and the buffers have room
            // for a block of the largest numbers.
            unsafe {
                let (mut from, mut from_stride) = (src, ss);
                if let Some(read) = &read {
                    (from, from_stride) = (input, from_size);
                    read.call(src, ss, input, from_size, len)?;
                }
                if let Some(write) = &write {
                    kernel(from, from_stride, output, to_size, len)?;
                    write.call(output, to_size, dst, ds, len)?;
                } else {
                    kernel(from, from_stride, dst, ds, len)?;
                }
            }
            src = src.wrapping_offset(len as isize * ss);
            dst = dst.wrapping_offset(len as isize * ds);
            n -= len;
        }
        Ok(())
    })
}

/// `first`, then `second`, with elements of `size` bytes in between. These must not hold
/// references: nobody releases them after an error.
pub(super) fn chain(first: CastLoop, size: usize, second: CastLoop) -> CastLoop {
    let flags = first.flags & second.flags;
    let mut chained = CastLoop::from_closure(move |mut src, ss, mut dst, ds, mut n| {
        let mut room = Room::new();
        let middle = room.elements(size, n);
        while n > 0 {
            let len = n.min(BLOCK);
            // SAFETY: the caller guarantees `n` valid elements, and there is room for `len`
            // elements in the middle.
            unsafe {
                first.call(src, ss, middle, size as isize, len)?;
                second.call(middle, size as isize, dst, ds, len)?;
            }
            src = src.wrapping_offset(len as isize * ss);
            dst = dst.wrapping_offset(len as isize * ds);
            n -= len;
        }
        Ok(())
    });
    chained.flags = flags;
    chained
}
