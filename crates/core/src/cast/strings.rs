//! Conversions between `S`, `U` and numbers (`convert_datatype.c`: `cast_to_string_*`,
//! `string_to_string_*`; `arraytypes.c.src`: `STRING_setitem`, `UNICODE_setitem`, the
//! `*_getitem` functions and the cast functions made of them).
//!
//! NumPy makes a Python object of each element and stores that. The results and the errors
//! here are those of that detour.

pub(super) mod codec;
mod flags;
mod parse;

pub(crate) use codec::{check_ascii_bytes, check_ascii_chars, check_utf8_chars, decode_utf8};
pub(super) use flags::raise as raise_flags;
pub use parse::long_double_from_str;
pub(crate) use parse::longdouble_from_text;
pub(super) use parse::{strtold, void_to_number};

use super::steps::{BLOCK, Room, is_aligned, swap_loop, swap_unit};
use super::{CastInfo, CastLevel, CastLoop, Place, copy_loop, no_cast_error};
use crate::dtype::{DType, DTypeClass, TypeNum};
use crate::element::{Element, f16};
use crate::err;
use crate::error::Result;
use crate::printing::{TextKind, legacy_mode, write_number};
use codec::Layout;
use rustynumpy_math::fpe::{self, FpFlags};

/// Characters needed for the text of any element (`REQUIRED_STR_LEN` and the switch in
/// `cast_to_string_resolve_descriptors`).
fn required_chars(from: &DType) -> usize {
    use TypeNum::*;
    match from.num() {
        Bool => 5,
        n if n.is_integer() => {
            let digits = match n.itemsize() {
                1 => 3,
                2 => 5,
                4 => 10,
                _ => 20,
            };
            digits + n.is_signed() as usize
        }
        Half | Float | Double => 32,
        LongDouble => 48,
        CFloat | CDouble => 2 * 32,
        CLongDouble => 2 * 48,
        Unicode => from.itemsize() / 4,
        _ => from.itemsize(),
    }
}

/// The dtype of class `to` that has room for `chars` characters.
fn with_chars(to: TypeNum, chars: usize) -> Result<DType> {
    if to == TypeNum::String {
        return Ok(DType::bytes(chars));
    }
    if chars > i32::MAX as usize / 4 {
        return Err(err!(Type, "string of length {chars} is too large to store inside array."));
    }
    Ok(DType::str_(chars))
}

/// `cast_to_string_resolve_descriptors`: any dtype to `S` or `U`, except that both
/// are the same class.
pub(super) fn info_to_string(from: &DType, to: TypeNum, given: Option<&DType>) -> Result<CastInfo> {
    let needed = with_chars(to, required_chars(from))?;
    let to = given.unwrap_or(&needed);
    let level = if from.num() == TypeNum::Unicode {
        CastLevel::Unsafe // to `S`, which may fail
    } else if to.itemsize() >= needed.itemsize() {
        CastLevel::Safe
    } else {
        CastLevel::SameKind
    };
    Ok(CastInfo::new(to.clone(), level))
}

/// See [`super::cast_info`].
pub(super) fn cast_info(
    from: &DType,
    to: DTypeClass,
    given: Option<&DType>,
) -> Result<Option<CastInfo>> {
    use std::cmp::Ordering::*;
    let Some(t) = to.type_num() else { return Ok(None) };
    if !matches!(t, TypeNum::String | TypeNum::Unicode) {
        let to = given.cloned().unwrap_or_else(|| to.default_dtype());
        return Ok(Some(CastInfo::new(to, CastLevel::Unsafe)));
    }
    if t != from.num() {
        return info_to_string(from, t, given).map(Some);
    }

    let to = given.cloned().unwrap_or_else(|| from.to_native());
    let same_order = from.is_swapped() == to.is_swapped();
    let level = match from.itemsize().cmp(&to.itemsize()) {
        Less => CastLevel::Safe,
        Equal if same_order => CastLevel::No,
        Equal => CastLevel::Equiv,
        Greater => CastLevel::SameKind,
    };
    let mut info = CastInfo::new(to, level);
    if level == CastLevel::SameKind && same_order {
        info.view_offset = Some(0);
    }
    Ok(Some(info))
}

/// Calls `f` for the pairs of source and target elements until one fails.
///
/// # Safety
/// As for [`super::CastFn`]: `f` gets pointers to valid elements.
#[inline(always)]
unsafe fn each(
    (src, ss): (*const u8, isize),
    (dst, ds): (*mut u8, isize),
    n: usize,
    mut f: impl FnMut(*const u8, *mut u8) -> Result<()>,
) -> Result<()> {
    for i in 0..n as isize {
        f(src.wrapping_offset(i * ss), dst.wrapping_offset(i * ds))?;
    }
    Ok(())
}

/// Kernel for a conversion that can fail: `convert` makes one element of `to` from one of
/// `from`.
///
/// For targets that are swapped, misaligned or part of a structure, NumPy converts to a
/// buffer, so that an error leaves the whole block of elements as it was. `convert` gets the
/// exact target, and the byte order is changed by `finish` when the block is written.
pub(super) fn fallible_loop(
    from: &DType,
    to: &DType,
    place: Place,
    finish: Option<CastLoop>,
    convert: impl Fn(*const u8, *mut u8) -> Result<()> + Send + Sync + 'static,
) -> CastLoop {
    let always = place == Place::Structure || to.is_swapped();
    let (from_size, size) = (from.itemsize(), to.itemsize());
    let finish = finish.unwrap_or_else(|| copy_loop(size));
    CastLoop::from_closure(move |mut src, ss, mut dst, ds, mut n| {
        let aligned = is_aligned(src, ss, n, from_size) && is_aligned(dst, ds, n, size);
        if !always && aligned {
            // SAFETY: guaranteed by the caller.
            return unsafe { each((src, ss), (dst, ds), n, &convert) };
        }
        let mut room = Room::new();
        let buffer = room.elements(size, n);
        while n > 0 {
            let len = n.min(BLOCK);
            // SAFETY: the caller guarantees `n` valid elements, and there is room for `len`
            // elements in the buffer.
            unsafe {
                each((src, ss), (buffer, size as isize), len, &convert)?;
                finish.call(buffer, size as isize, dst, ds, len)?;
            }
            src = src.wrapping_offset(len as isize * ss);
            dst = dst.wrapping_offset(len as isize * ds);
            n -= len;
        }
        Ok(())
    })
}

/// See [`super::get_cast`].
pub(super) fn cast_loop(from: &DType, to: &DType, place: Place) -> Result<CastLoop> {
    match (Layout::of(from), Layout::of(to)) {
        (Some(f), Some(t)) if f.is_bytes == t.is_bytes => Ok(resize_loop(f, t)),
        (Some(f), Some(t)) => Ok(transcode_loop(from, f, to, t, place)),
        (Some(f), None) if to.num().is_number() => Ok(parse::parse_loop(from, f, to, place)),
        (None, Some(t)) if from.num().is_number() => number_to_text(from, t),
        _ => Err(no_cast_error(from, to)),
    }
}

/// The text of numbers, cut or filled up with NULs.
fn number_to_text(from: &DType, to: Layout) -> Result<CastLoop> {
    let num = from.num();
    let legacy = legacy_mode()?;
    let size = from.itemsize();
    let swap = from.is_swapped().then(|| swap_loop(size, swap_unit(from)));
    let kernel = CastLoop::from_closure(move |src, ss, dst, ds, n| {
        let mut out = String::new();
        let mut native = [0u128; 1];
        let native = native.as_mut_ptr() as *mut u8;
        // SAFETY: the elements are valid according to the caller, and no number is longer
        // than 16 bytes.
        unsafe {
            each((src, ss), (dst, ds), n, |s, d| {
                out.clear();
                if let Some(swap) = &swap {
                    swap.call(s, 0, native, 0, 1)?;
                } else {
                    std::ptr::copy_nonoverlapping(s, native, size);
                }
                // `str(np.float16)` compares with 0. It only shows next to a field of a
                // structure whose conversion reports errors.
                if num == TypeNum::Half && f16::read(native).is_nan() {
                    fpe::raise(FpFlags::INVALID);
                }
                write_number(&mut out, num, native, legacy, TextKind::Str);
                to.store(d, out.bytes().map(u32::from));
                Ok(())
            })
        }
    });
    Ok(kernel.no_fpe())
}

/// Between `S` and `U`.
fn transcode_loop(
    from: &DType,
    from_layout: Layout,
    to: &DType,
    to_layout: Layout,
    place: Place,
) -> CastLoop {
    fallible_loop(from, to, place, None, move |src, dst| {
        // SAFETY: `fallible_loop` passes valid elements.
        let text = unsafe { from_layout.read(src) }?;
        if from_layout.is_bytes {
            codec::check_ascii_bytes(&text)?;
        } else {
            codec::check_ascii_chars(&text)?;
        }
        // SAFETY: as above.
        unsafe { to_layout.store(dst, text.into_iter()) };
        Ok(())
    })
    .no_fpe()
}

/// Copy between lengths and byte orders of one class: cut or filled up with zeros, without
/// looking at the characters (`string_to_string_get_loop`).
fn resize_loop(from: Layout, to: Layout) -> CastLoop {
    let kept = Layout { width: from.width.min(to.width), ..from }.itemsize();
    let copy = match from.swapped == to.swapped {
        true => copy_loop(kept),
        false => swap_loop(kept, 4),
    };
    pad_loop(copy, kept, to.itemsize())
}

/// `copy`, which writes `kept` bytes per element, and zeros up to `size` bytes.
pub(super) fn pad_loop(copy: CastLoop, kept: usize, size: usize) -> CastLoop {
    if kept == size {
        return copy;
    }
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        // SAFETY: the elements are valid according to the caller.
        unsafe {
            copy.call(src, ss, dst, ds, n)?;
            for i in 0..n as isize {
                let rest = dst.wrapping_offset(i * ds).add(kept);
                std::ptr::write_bytes(rest, 0, size - kept);
            }
        }
        Ok(())
    })
    .no_fpe()
}

/// Copy of the text of `U` elements in native byte order, which has to be valid.
pub(super) fn checked_copy(dtype: &DType) -> CastLoop {
    let from = Layout::of(dtype).expect("a string dtype");
    let to = Layout { swapped: false, ..from };
    CastLoop::from_closure(move |src, ss, dst, ds, n| {
        // SAFETY: the elements are valid according to the caller.
        unsafe {
            each((src, ss), (dst, ds), n, |s, d| {
                to.store(d, from.read(s)?.into_iter());
                Ok(())
            })
        }
    })
    .no_fpe()
}
