//! Strings: `S`, `U` (`arraytypes.c.src`) and `StringDType`
//! (`stringdtype/dtype.c`, comparison loops of `umath/stringdtype_ufuncs.cpp`).

use std::cmp::Ordering;

use crate::bail;
use crate::dtype::{DType, NaKind};
use crate::error::Result;
use crate::strings::vstring;

/// A way to compare two strings.
pub(super) trait Order: 'static {
    /// # Safety
    /// As for [`CompareFn`](super::CompareFn).
    unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering>;
}

pub(super) unsafe fn compare<C: Order>(
    dtype: &DType,
    a: *const u8,
    b: *const u8,
) -> Result<Ordering> {
    unsafe { C::compare(dtype, a, b) }
}

/// The first largest (or smallest) string. A missing string is larger than any,
/// itself included: argmax finds the last one, argmin none.
pub(super) unsafe fn arg<C: Order, const MIN: bool>(
    dtype: &DType,
    p: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    let wanted = if MIN { Ordering::Less } else { Ordering::Greater };
    let element = |i: usize| p.wrapping_offset(i as isize * stride);
    let mut at = 0;
    for i in 1..n {
        if unsafe { C::compare(dtype, element(i), element(at)) }? == wanted {
            at = i;
        }
    }
    Ok(at)
}

/// Raw bytes, NULs included: `S`, and `V` without fields.
pub(super) enum Bytes {}
impl Order for Bytes {
    unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
        Ok(unsafe { compare_bytes(a, b, dtype.itemsize()) })
    }
}

/// `memcmp`
///
/// # Safety
/// Both pointers must be readable for `n` bytes.
pub(super) unsafe fn compare_bytes(a: *const u8, b: *const u8, n: usize) -> Ordering {
    // SAFETY: nothing else runs while the slices exist.
    unsafe { std::slice::from_raw_parts(a, n).cmp(std::slice::from_raw_parts(b, n)) }
}

/// `U`: code points as unsigned numbers.
pub(super) enum Ucs4<const SWAP: bool> {}
impl<const SWAP: bool> Order for Ucs4<SWAP> {
    unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
        for i in 0..dtype.itemsize() / 4 {
            let read = |p: *const u8| unsafe { (p as *const u32).add(i).read_unaligned() };
            let (x, y) = (read(a), read(b));
            if x != y {
                let order = if SWAP { x.swap_bytes().cmp(&y.swap_bytes()) } else { x.cmp(&y) };
                return Ok(order);
            }
        }
        Ok(Ordering::Equal)
    }
}

/// `StringDType`
pub(super) enum Variable {}
impl Order for Variable {
    unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
        let (a, b) = unsafe { (vstring::get(a), vstring::get(b)) };
        if let (Some(a), Some(b)) = (a, b) {
            return Ok(a.as_bytes().cmp(b.as_bytes()));
        }
        Ok(match na_kind(dtype) {
            // Not a mistake: a missing string is greater than another one.
            Some(NaKind::Nan) => {
                if a.is_none() {
                    Ordering::Greater
                } else {
                    Ordering::Less
                }
            }
            Some(NaKind::Other) => {
                bail!(Value, "Cannot compare null that is not a nan-like value")
            }
            Some(NaKind::Str(_)) | None => {
                let text = default_text(dtype);
                a.unwrap_or(text).as_bytes().cmp(b.unwrap_or(text).as_bytes())
            }
        })
    }
}

fn na_kind(dtype: &DType) -> Option<&NaKind> {
    dtype.vstring_params().na.as_deref().map(|na| &na.kind)
}

/// What a missing string reads as if the sentinel is a string, or if there is no
/// sentinel.
fn default_text(dtype: &DType) -> &str {
    match na_kind(dtype) {
        Some(NaKind::Str(text)) => text,
        _ => "",
    }
}

/// `==` as in the loop of `np.equal`, for which a missing string whose sentinel is
/// neither text nor like NaN equals the empty string.
pub(super) unsafe fn equal(dtype: &DType, a: *const u8, b: *const u8) -> bool {
    let (a, b) = unsafe { (vstring::get(a), vstring::get(b)) };
    match na_kind(dtype) {
        Some(NaKind::Nan) if a.is_none() || b.is_none() => false,
        _ => a.unwrap_or(default_text(dtype)) == b.unwrap_or(default_text(dtype)),
    }
}

/// `S` and `U` are true if any byte is set, whatever comes before it.
pub(super) unsafe fn any_byte(dtype: &DType, p: *const u8) -> Result<bool> {
    unsafe { Ok((0..dtype.itemsize()).any(|i| *p.add(i) != 0)) }
}

/// `StringDType`: strings are true unless empty. A missing one is false, even if
/// the sentinel is a string with text, unless it acts like NaN.
pub(super) unsafe fn nonzero(dtype: &DType, p: *const u8) -> Result<bool> {
    Ok(match unsafe { vstring::get(p) } {
        Some(text) => !text.is_empty(),
        None => matches!(na_kind(dtype), Some(NaKind::Nan)),
    })
}
