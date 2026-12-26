//! Loops over positions: checking them, and moving elements from and to them
//! (`lowlevel_strided_loops.c.src`: `mapiter_get`, `mapiter_set`, `mapiter_trivial_get`,
//! `mapiter_trivial_set`).

use std::hint::select_unpredictable;
use std::mem::MaybeUninit;

use super::out_of_bounds;
use crate::cast::{CastLoop, CastOpts, get_cast};
use crate::dtype::DType;
use crate::error::Result;

/// Positions that are looked at together.
pub(crate) const CHUNK: usize = 512;

/// Is the position outside of `-n..n`? The sign bit of the result says so. Without
/// branches, so that many positions can be tested at a time.
#[inline(always)]
fn outside(i: isize, n: isize) -> isize {
    // -1, -2, ... become 0, 1, ...
    let from_either_end = i ^ (i >> (isize::BITS - 1));
    n - 1 - from_either_end
}

/// Position counted from the start, for one within bounds.
#[inline(always)]
pub(crate) fn wrap(i: isize, n: isize) -> isize {
    i + (n & (i >> (isize::BITS - 1)))
}

/// Position counted from the start, or `None` for one that is out of bounds. The usual case
/// of a position that is not negative takes a single test.
#[inline(always)]
pub(crate) fn checked(i: isize, n: isize) -> Option<isize> {
    if (i as usize) < n as usize {
        return Some(i);
    }
    let from_end = i.wrapping_add(n);
    (i < 0 && from_end >= 0).then_some(from_end)
}

/// Positions in memory: aligned and in native byte order.
#[derive(Clone, Copy)]
pub(crate) struct Positions {
    pub ptr: *const u8,
    pub stride: isize,
    pub count: usize,
}

impl Positions {
    /// # Safety
    /// `i < self.count`, and the memory must be valid.
    #[inline(always)]
    pub unsafe fn at(self, i: usize) -> isize {
        unsafe { (self.ptr.wrapping_offset(i as isize * self.stride) as *const isize).read() }
    }

    /// The positions from `start`, at most `count`.
    #[inline(always)]
    pub fn part(self, start: usize, count: usize) -> Positions {
        Positions {
            ptr: self.ptr.wrapping_offset(start as isize * self.stride),
            count: count.min(self.count - start),
            ..self
        }
    }

    #[inline(always)]
    unsafe fn any_outside(self, n: isize) -> bool {
        const SIZE: isize = size_of::<isize>() as isize;
        let mut bits = 0;
        // SAFETY: valid according to the caller.
        unsafe {
            if self.stride == SIZE {
                let p = self.ptr as *const isize;
                for i in 0..self.count {
                    bits |= outside(p.add(i).read(), n);
                }
            } else {
                for i in 0..self.count {
                    bits |= outside(self.at(i), n);
                }
            }
        }
        bits < 0
    }

    /// The first position that an axis of length `n` does not have.
    ///
    /// # Safety
    /// The memory must be valid.
    pub unsafe fn first_outside(self, n: usize) -> Option<isize> {
        let n = n as isize;
        let mut start = 0;
        while start < self.count {
            let part = self.part(start, CHUNK);
            // SAFETY: valid according to the caller.
            unsafe {
                if part.any_outside(n) {
                    return (0..part.count).map(|i| part.at(i)).find(|&i| outside(i, n) < 0);
                }
            }
            start += part.count;
        }
        None
    }
}

/// How single elements move from one array to another one of the same dtype.
pub(crate) enum Mover {
    /// Plain bytes: 1, 2, 4, 8 or 16 of them.
    Bytes(usize),
    /// Everything else, such as references, records and long strings.
    Loop(CastLoop),
}

/// Bytes of an element, which may contain padding and pointers.
type Bytes<const N: usize> = MaybeUninit<[u8; N]>;

/// Bytes of an element as one machine word, which the compiler can choose without a branch
/// and many at a time.
pub(crate) trait Element: Copy {
    /// `flag ? yes : no`
    fn select(flag: bool, yes: Self, no: Self) -> Self;
}

macro_rules! words {
    ($($word:ty)*) => {$(
        impl Element for MaybeUninit<$word> {
            #[inline(always)]
            fn select(flag: bool, yes: Self, no: Self) -> Self {
                select_unpredictable(flag, yes, no)
            }
        }
    )*};
}
words! { u8 u16 u32 u64 }

/// An element of two words.
pub(crate) type Pair = [MaybeUninit<u64>; 2];

impl Element for Pair {
    #[inline(always)]
    fn select(flag: bool, yes: Self, no: Self) -> Self {
        [select_unpredictable(flag, yes[0], no[0]), select_unpredictable(flag, yes[1], no[1])]
    }
}

/// Run `$body` with `$t` as the [`Element`] of 1, 2, 4, 8 or 16 bytes.
macro_rules! with_element {
    ($size:expr, $t:ident => $body:expr) => {{
        use std::mem::MaybeUninit as Word;
        macro_rules! run {
            ($element:ty) => {{
                type $t = $element;
                $body
            }};
        }
        match $size {
            1 => run!(Word<u8>),
            2 => run!(Word<u16>),
            4 => run!(Word<u32>),
            8 => run!(Word<u64>),
            _ => run!($crate::index::advanced::kernels::Pair),
        }
    }};
}
pub(crate) use with_element;

/// Call a function that is generic over the number of bytes.
macro_rules! by_size {
    ($size:expr, $f:ident($($arg:expr),*)) => {
        match $size {
            1 => $f::<1>($($arg),*),
            2 => $f::<2>($($arg),*),
            4 => $f::<4>($($arg),*),
            8 => $f::<8>($($arg),*),
            _ => $f::<16>($($arg),*),
        }
    };
}

impl Mover {
    pub fn new(from: &DType, to: &DType) -> Result<Mover> {
        let size = from.itemsize();
        let plain = !from.is_refcounted()
            && !from.is_structured()
            && from.is_equivalent(to)
            && matches!(size, 1 | 2 | 4 | 8 | 16);
        if plain {
            return Ok(Mover::Bytes(size));
        }
        Ok(Mover::Loop(get_cast(from, to, CastOpts::default())?))
    }

    /// `dst[k] = base[offsets[k]]`
    ///
    /// # Safety
    /// Sources and targets must be valid elements that do not overlap.
    #[inline]
    pub unsafe fn gather(
        &self,
        base: *const u8,
        offsets: &[isize],
        dst: *mut u8,
        step: isize,
    ) -> Result<()> {
        unsafe fn run<const N: usize>(
            base: *const u8,
            offsets: &[isize],
            dst: *mut u8,
            step: isize,
        ) {
            for (k, &offset) in offsets.iter().enumerate() {
                let to = dst.wrapping_offset(k as isize * step) as *mut Bytes<N>;
                // SAFETY: valid according to the caller; bytes need no alignment.
                unsafe { to.write((base.wrapping_offset(offset) as *const Bytes<N>).read()) };
            }
        }
        match self {
            // SAFETY: passed on to the caller.
            Mover::Bytes(size) => unsafe { by_size!(*size, run(base, offsets, dst, step)) },
            Mover::Loop(copy) => {
                for (k, &offset) in offsets.iter().enumerate() {
                    let to = dst.wrapping_offset(k as isize * step);
                    unsafe { copy.call(base.wrapping_offset(offset), 0, to, 0, 1)? };
                }
            }
        }
        Ok(())
    }

    /// `base[offsets[k]] = src[k]`
    ///
    /// # Safety
    /// Sources and targets must be valid elements that do not overlap.
    #[inline]
    pub unsafe fn scatter(
        &self,
        base: *mut u8,
        offsets: &[isize],
        src: *const u8,
        step: isize,
    ) -> Result<()> {
        unsafe fn run<const N: usize>(
            base: *mut u8,
            offsets: &[isize],
            src: *const u8,
            step: isize,
        ) {
            for (k, &offset) in offsets.iter().enumerate() {
                let from = src.wrapping_offset(k as isize * step) as *const Bytes<N>;
                // SAFETY: valid according to the caller; bytes need no alignment.
                unsafe { (base.wrapping_offset(offset) as *mut Bytes<N>).write(from.read()) };
            }
        }
        match self {
            // SAFETY: passed on to the caller.
            Mover::Bytes(size) => unsafe { by_size!(*size, run(base, offsets, src, step)) },
            Mover::Loop(copy) => {
                for (k, &offset) in offsets.iter().enumerate() {
                    let from = src.wrapping_offset(k as isize * step);
                    unsafe { copy.call(from, 0, base.wrapping_offset(offset), 0, 1)? };
                }
            }
        }
        Ok(())
    }
}

/// Elements along one axis.
#[derive(Clone, Copy)]
pub(crate) struct Line {
    pub ptr: *mut u8,
    pub stride: isize,
    pub count: usize,
}

/// `dst[k] = line[positions[k]]` for contiguous `dst`. Returns the first position that is
/// out of bounds instead of using it.
///
/// # Safety
/// All arguments must be valid, `mover` for the dtype of both sides, and the memory of
/// `dst` must not overlap with the others.
pub(crate) unsafe fn take_line(
    line: Line,
    positions: Positions,
    dst: *mut u8,
    itemsize: usize,
    mover: &Mover,
) -> Result<Option<isize>> {
    unsafe fn run<const N: usize>(line: Line, positions: Positions, dst: *mut u8) -> Option<isize> {
        // SAFETY: passed on to the caller.
        unsafe {
            if line.stride == N as isize {
                walk::<N>(line, N as isize, positions, dst)
            } else {
                walk::<N>(line, line.stride, positions, dst)
            }
        }
    }
    /// Checking and copying in one go is faster than one after the other.
    #[inline(always)]
    unsafe fn walk<const N: usize>(
        line: Line,
        stride: isize,
        positions: Positions,
        dst: *mut u8,
    ) -> Option<isize> {
        let n = line.count as isize;
        let dst = dst as *mut Bytes<N>;
        let contiguous = positions.stride == size_of::<isize>() as isize;
        for k in 0..positions.count {
            // SAFETY: valid according to the caller; bytes need no alignment.
            unsafe {
                let i = if contiguous {
                    (positions.ptr as *const isize).add(k).read()
                } else {
                    positions.at(k)
                };
                let Some(at) = checked(i, n) else { return Some(i) };
                let from = line.ptr.wrapping_offset(at * stride) as *const Bytes<N>;
                dst.add(k).write(from.read());
            }
        }
        None
    }
    // SAFETY: passed on to the caller.
    unsafe {
        match mover {
            Mover::Bytes(size) => Ok(by_size!(*size, run(line, positions, dst))),
            Mover::Loop(copy) => {
                for k in 0..positions.count {
                    let i = positions.at(k);
                    let Some(at) = checked(i, line.count as isize) else { return Ok(Some(i)) };
                    let from = line.ptr.wrapping_offset(at * line.stride);
                    copy.call(from, 0, dst.wrapping_add(k * itemsize), 0, 1)?;
                }
                Ok(None)
            }
        }
    }
}

/// `line[positions[k]] = src[k]` for positions within bounds. Only [`Mover::Loop`] checks
/// them again, since replacing an object can run code that changes any array.
///
/// # Safety
/// All arguments must be valid, `mover` for the dtype of both sides, and the memory of
/// `line` must not overlap with the others.
pub(crate) unsafe fn put_line(
    line: Line,
    positions: Positions,
    src: *const u8,
    step: isize,
    mover: &Mover,
) -> Result<()> {
    #[inline(always)]
    unsafe fn run<const N: usize>(line: Line, positions: Positions, src: *const u8, step: isize) {
        let n = line.count as isize;
        // SAFETY: valid according to the caller.
        unsafe {
            let put = |i: isize, v: Bytes<N>| {
                (line.ptr.wrapping_offset(wrap(i, n) * line.stride) as *mut Bytes<N>).write(v)
            };
            let contiguous = positions.stride == size_of::<isize>() as isize;
            if contiguous && step == 0 && positions.count > 0 {
                let v = (src as *const Bytes<N>).read();
                for k in 0..positions.count {
                    put((positions.ptr as *const isize).add(k).read(), v);
                }
            } else if contiguous && step == N as isize {
                for k in 0..positions.count {
                    let v = (src as *const Bytes<N>).add(k).read();
                    put((positions.ptr as *const isize).add(k).read(), v);
                }
            } else {
                for k in 0..positions.count {
                    let from = src.wrapping_offset(k as isize * step) as *const Bytes<N>;
                    put(positions.at(k), from.read());
                }
            }
        }
    }
    // SAFETY: passed on to the caller.
    unsafe {
        match mover {
            Mover::Bytes(size) => by_size!(*size, run(line, positions, src, step)),
            Mover::Loop(copy) => {
                for k in 0..positions.count {
                    let i = positions.at(k);
                    let Some(at) = checked(i, line.count as isize) else {
                        return Err(out_of_bounds(i, Some(0), line.count));
                    };
                    let from = src.wrapping_offset(k as isize * step);
                    copy.call(from, 0, line.ptr.wrapping_offset(at * line.stride), 0, 1)?;
                }
            }
        }
    }
    Ok(())
}
