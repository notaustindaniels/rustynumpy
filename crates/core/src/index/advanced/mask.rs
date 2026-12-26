//! `a[mask]` for a mask of the shape of `a` (`mapping.c`: `array_boolean_subscript`,
//! `array_assign_boolean_subscript`).

use std::borrow::Cow;
use std::mem::MaybeUninit;

use super::kernels::{Element, Mover, with_element};
use crate::args::Order;
use crate::array::NdArray;
use crate::array::overlap::arrays_overlap;
use crate::bail;
use crate::cast::CastLoop;
use crate::error::Result;
use crate::index::funcs::count_nonzero;
use crate::strided::{LoopNest, NestOrder};

/// `mask` for a run of elements: a pointer and the distance of two flags.
type Flags = (*const u8, isize);

/// Eight flags at once if they are contiguous.
#[inline(always)]
unsafe fn eight((mask, stride): Flags, i: usize, n: usize) -> Option<u64> {
    if stride != 1 || n - i < 8 {
        return None;
    }
    // SAFETY: there are eight more flags.
    Some(unsafe { (mask.add(i) as *const u64).read_unaligned() })
}

/// How many of eight flags are set, if they are 0 or 1.
#[inline(always)]
fn set_flags(word: u64) -> Option<u64> {
    (word & !ALL_SET == 0).then(|| word.wrapping_mul(ALL_SET) >> 56)
}

/// Eight flags that are all set. Flags other than 0 and 1 are left to slower paths.
const ALL_SET: u64 = 0x0101_0101_0101_0101;

/// Copy the elements of `src` whose flags are set to `dst`, of which `left` are missing.
/// Returns how many that were.
#[inline(always)]
unsafe fn compress<const N: usize>(
    (src, step): (*const u8, isize),
    mask: Flags,
    n: usize,
    dst: *mut u8,
    left: usize,
) -> usize {
    type Bytes<const N: usize> = MaybeUninit<[u8; N]>;
    let dst = dst as *mut Bytes<N>;
    // SAFETY (all blocks): valid according to the caller. `k < left` while elements are
    // written, also those that a later one replaces.
    let at =
        |i: usize| unsafe { (src.wrapping_offset(i as isize * step) as *const Bytes<N>).read() };
    let flag = |i: usize| unsafe { *mask.0.wrapping_offset(i as isize * mask.1) != 0 };
    let (mut i, mut k) = (0, 0);
    while i < n && k < left {
        if left - k >= 8
            && let Some(word) = unsafe { eight(mask, i, n) }
        {
            if word == ALL_SET {
                for j in 0..8 {
                    unsafe { dst.add(k + j).write(at(i + j)) };
                }
                k += 8;
            } else if word == 0 {
                // Few flags are set: look for the next one in larger steps.
                while n - i >= 40
                    && unsafe {
                        let next = mask.0.add(i + 8) as *const [u64; 4];
                        next.read_unaligned().iter().fold(0, |all, word| all | word) == 0
                    }
                {
                    i += 32;
                }
            } else if set_flags(word) == Some(1) {
                unsafe { dst.add(k).write(at(i + word.trailing_zeros() as usize / 8)) };
                k += 1;
            } else {
                for j in 0..8 {
                    unsafe { dst.add(k).write(at(i + j)) };
                    k += flag(i + j) as usize;
                }
            }
            i += 8;
        } else {
            unsafe { dst.add(k).write(at(i)) };
            k += flag(i) as usize;
            i += 1;
        }
    }
    k
}

/// Call `f(start, count)` for every run of flags that are set.
#[inline(always)]
unsafe fn runs(mask: Flags, n: usize, mut f: impl FnMut(usize, usize) -> Result<()>) -> Result<()> {
    // SAFETY (all blocks): valid according to the caller.
    let flag = |i: usize| unsafe { *mask.0.wrapping_offset(i as isize * mask.1) != 0 };
    let mut i = 0;
    while i < n {
        while unsafe { eight(mask, i, n) } == Some(0) {
            i += 8;
        }
        while i < n && !flag(i) {
            i += 1;
        }
        let start = i;
        while i < n && flag(i) {
            i += 1;
        }
        if i > start {
            f(start, i - start)?;
        }
    }
    Ok(())
}

/// `a[mask]`: the selected elements in C order.
pub(super) fn get(a: &NdArray, mask: &NdArray) -> Result<NdArray> {
    let count = count_nonzero(mask)?;
    let dtype = a.dtype();
    // SAFETY: as many elements are written as there are.
    let out = unsafe { NdArray::uninit(count, dtype, Order::C)? };
    if count == 0 {
        return Ok(out);
    }
    let size = a.itemsize();
    let mover = Mover::new(dtype, dtype)?;
    let ops = [(a.data_ptr(), a.strides()), (mask.data_ptr(), mask.strides())];
    let nest = LoopNest::new(a.shape(), &ops, NestOrder::C);
    let mut done = 0;
    // SAFETY: `out` is new, and has room for all elements whose flag is set.
    unsafe {
        nest.run(|p, s, n| {
            let to = out.data_ptr().wrapping_add(done * size);
            let (src, flags, left) =
                ((p[0] as *const u8, s[0]), (p[1] as *const u8, s[1]), count - done);
            done += match &mover {
                Mover::Bytes(1) => compress::<1>(src, flags, n, to, left),
                Mover::Bytes(2) => compress::<2>(src, flags, n, to, left),
                Mover::Bytes(4) => compress::<4>(src, flags, n, to, left),
                Mover::Bytes(8) => compress::<8>(src, flags, n, to, left),
                Mover::Bytes(_) => compress::<16>(src, flags, n, to, left),
                Mover::Loop(copy) => {
                    let mut k = 0;
                    runs(flags, n, |start, count| {
                        let from = src.0.wrapping_offset(start as isize * src.1);
                        // Objects may change the mask while they are copied.
                        let count = count.min(left - k);
                        copy.call(from, src.1, to.wrapping_add(k * size), size as isize, count)?;
                        k += count;
                        Ok(())
                    })?;
                    k
                }
            };
            Ok(())
        })?
    };
    Ok(out)
}

/// Write one value to all elements whose flags are set.
#[inline(always)]
unsafe fn fill<T: Element>(dst: *mut u8, step: isize, mask: Flags, n: usize, value: *const u8) {
    // SAFETY: valid according to the caller.
    unsafe {
        let v = (value as *const T).read_unaligned();
        if step == size_of::<T>() as isize && mask.1 == 1 {
            let dst = dst as *mut T;
            for i in 0..n {
                let old = dst.add(i).read_unaligned();
                dst.add(i).write_unaligned(T::select(*mask.0.add(i) != 0, v, old));
            }
            return;
        }
        for i in 0..n as isize {
            if *mask.0.wrapping_offset(i * mask.1) != 0 {
                (dst.wrapping_offset(i * step) as *mut T).write_unaligned(v);
            }
        }
    }
}

/// Write the values one after the other to the elements whose flags are set.
#[inline(always)]
unsafe fn expand<const N: usize>(
    (dst, step): (*mut u8, isize),
    mask: Flags,
    n: usize,
    (values, value_step): (*const u8, isize),
) -> usize {
    type Bytes<const N: usize> = MaybeUninit<[u8; N]>;
    let mut k = 0isize;
    let mut i = 0;
    // SAFETY: valid according to the caller.
    unsafe {
        let mut put = |i: usize| {
            let from = values.wrapping_offset(k * value_step) as *const Bytes<N>;
            (dst.wrapping_offset(i as isize * step) as *mut Bytes<N>).write(from.read());
            k += 1;
        };
        while i < n {
            if let Some(word) = eight(mask, i, n) {
                if word == ALL_SET {
                    (i..i + 8).for_each(&mut put);
                } else {
                    // One step per flag that is set.
                    let mut bits = word;
                    while bits != 0 {
                        let byte = bits.trailing_zeros() as usize / 8;
                        put(i + byte);
                        bits &= !(0xff << (8 * byte));
                    }
                }
                i += 8;
            } else {
                if *mask.0.wrapping_offset(i as isize * mask.1) != 0 {
                    put(i);
                }
                i += 1;
            }
        }
    }
    k as usize
}

/// `a[mask] = value`
pub(super) fn set(a: &NdArray, mask: &NdArray, value: &NdArray) -> Result<()> {
    if value.ndim() > 1 {
        bail!(
            Type,
            "NumPy boolean array indexing assignment requires a 0 or 1-dimensional input, input \
             has {} dimensions",
            value.ndim()
        );
    }
    let count = count_nonzero(mask)?;
    let single = matches!(value.shape(), [] | [1]);
    if !single && value.shape()[0] != count {
        bail!(
            Value,
            "NumPy boolean array indexing assignment cannot assign {} input values to the {count} \
             output values where the mask is true",
            value.shape()[0]
        );
    }
    if count == 0 {
        return Ok(());
    }
    // NumPy reads values and flags that it has overwritten before. Copies give the result
    // that was meant.
    let detach = |b: &NdArray| arrays_overlap(a, b).then(|| b.copy()).transpose();
    let same = |b: &NdArray| a.data_ptr() == b.data_ptr() && a.strides() == b.strides();
    let mut value = Cow::Borrowed(value);
    if let Some(copy) = detach(&value)? {
        value = Cow::Owned(copy);
    }
    let mask = match detach(mask)? {
        // Each flag is read before its own element is written.
        Some(copy) if !same(mask) => Cow::Owned(copy),
        _ => Cow::Borrowed(mask),
    };

    let mover = Mover::new(value.dtype(), a.dtype())?;
    let order = if single { NestOrder::K } else { NestOrder::C };
    let ops = [(a.data_ptr(), a.strides()), (mask.data_ptr(), mask.strides())];
    let nest = LoopNest::new(a.shape(), &ops, order);
    let step = if single { 0 } else { value.strides()[0] };
    let mut done = 0;
    let mut write = |cast: Option<&CastLoop>| {
        // SAFETY: there are as many values as flags that are set, and nothing overlaps
        // except for a mask that is the array itself.
        unsafe {
            nest.run(|p, s, n| {
                let from = value.data_ptr().wrapping_offset(done as isize * step) as *const u8;
                let (dst, flags) = ((p[0], s[0]), (p[1] as *const u8, s[1]));
                let Some(cast) = cast else {
                    if single {
                        with_element!(a.itemsize(), T => fill::<T>(p[0], s[0], flags, n, from));
                        return Ok(());
                    }
                    macro_rules! plain {
                        ($size:literal) => {
                            done += expand::<$size>(dst, flags, n, (from, step))
                        };
                    }
                    match a.itemsize() {
                        1 => plain!(1),
                        2 => plain!(2),
                        4 => plain!(4),
                        8 => plain!(8),
                        _ => plain!(16),
                    }
                    return Ok(());
                };
                runs(flags, n, |start, run| {
                    // Objects may change the mask while they are written.
                    let run = if single { run } else { run.min(count - done) };
                    let from = value.data_ptr().wrapping_offset(done as isize * step);
                    let to = p[0].wrapping_offset(start as isize * s[0]);
                    cast.call(from, step, to, s[0], run)?;
                    done += run;
                    Ok(())
                })
            })
        }
    };
    match &mover {
        Mover::Bytes(_) => write(None),
        Mover::Loop(cast) => cast.checked(|| write(Some(cast))),
    }
}
