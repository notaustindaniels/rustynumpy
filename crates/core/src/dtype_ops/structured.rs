//! Structured, subarray and plain void elements (`VOID_compare`, `VOID_nonzero` of
//! `arraytypes.c.src`; equality as in `_void_compare` of `arrayobject.c`).

use std::cmp::Ordering;

use super::{compare_fn, elements_equal, is_true, number, text};
use crate::dtype::{DType, ExtKind, TypeNum};
use crate::element::f16;
use crate::err;
use crate::error::Result;
use crate::object::runtime;
use crate::strings::vstring;

/// Field by field; without fields byte by byte, even for a subarray of numbers.
pub(super) unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    unsafe {
        match dtype.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                for f in fields {
                    let order = compare_field(&f.dtype, a.add(f.offset), b.add(f.offset))?;
                    if order != Ordering::Equal {
                        return Ok(order);
                    }
                }
                Ok(Ordering::Equal)
            }
            _ => Ok(compare_memory(dtype, a, b)),
        }
    }
}

unsafe fn compare_field(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    unsafe {
        // Sorting plain arrays of these two does not use the functions of the dtype.
        match dtype.num() {
            TypeNum::Bool => return number::compare::<bool, false>(dtype, a, b),
            TypeNum::Half if dtype.is_swapped() => return Ok(compare_half::<true>(a, b)),
            TypeNum::Half => return Ok(compare_half::<false>(a, b)),
            _ => {}
        }
        let compare = compare_fn(dtype)
            .ok_or_else(|| err!(Type, "dtype {dtype} does not support comparison"))?;
        compare(dtype, a, b)
    }
}

/// `HALF_compare` puts NaN first, unlike every other type.
unsafe fn compare_half<const SWAP: bool>(a: *const u8, b: *const u8) -> Ordering {
    use number::{Number, read};
    let (a, b) = unsafe { (read::<f16, SWAP>(a), read::<f16, SWAP>(b)) };
    match (a.is_nan(), b.is_nan()) {
        (false, false) => a.order(b),
        (x, y) => y.cmp(&x),
    }
}

/// Elements of subarrays byte by byte, in the order of their memory, except for
/// `StringDType`. There NumPy's bytes are places in an arena if the text is long, and
/// ours are addresses. Comparing the text gives NumPy's order for strings of up to 15
/// bytes, and a meaningful one for longer strings.
unsafe fn compare_memory(dtype: &DType, a: *const u8, b: *const u8) -> Ordering {
    unsafe {
        if !holds(dtype, TypeNum::VString) {
            return text::compare_bytes(a, b, dtype.itemsize());
        }
        match dtype.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                let mut fields: Vec<_> = fields.iter().collect();
                fields.sort_by_key(|f| f.offset);
                fields
                    .into_iter()
                    .map(|f| compare_memory(&f.dtype, a.add(f.offset), b.add(f.offset)))
                    .find(|o| o.is_ne())
                    .unwrap_or(Ordering::Equal)
            }
            ExtKind::SubArray { base, .. } => (0..dtype.itemsize() / base.itemsize())
                .map(|i| i * base.itemsize())
                .map(|at| compare_memory(base, a.add(at), b.add(at)))
                .find(|o| o.is_ne())
                .unwrap_or(Ordering::Equal),
            _ => string_key(a).cmp(&string_key(b)),
        }
    }
}

/// What the 16 bytes of a short string in NumPy are ordered by: the text, filled up
/// with NULs, and then a byte with the flag for a missing string and the length.
unsafe fn string_key<'a>(p: *const u8) -> (&'a str, bool, usize) {
    let text = unsafe { vstring::get(p) };
    let missing = text.is_none();
    let text = text.unwrap_or("");
    (text.trim_end_matches('\0'), missing, text.len())
}

/// Any field that is true; without fields any byte that is not zero, so that a
/// subarray holding `-0.0` is true.
pub(super) unsafe fn nonzero(dtype: &DType, p: *const u8) -> Result<bool> {
    unsafe {
        match dtype.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                for f in fields {
                    if is_true(&f.dtype, p.add(f.offset))? {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            // The bytes of an object are its address, and `None` has one in NumPy.
            ExtKind::SubArray { .. }
                if holds(dtype, TypeNum::Object) && runtime().null_is_none() =>
            {
                Ok(true)
            }
            _ => text::any_byte(dtype, p),
        }
    }
}

/// Are there elements of the type `num` in an element of `dtype`?
fn holds(dtype: &DType, num: TypeNum) -> bool {
    match dtype.ext_kind() {
        ExtKind::Struct { fields, .. } => fields.iter().any(|f| holds(&f.dtype, num)),
        ExtKind::SubArray { base, .. } => dtype.itemsize() > 0 && holds(base, num),
        _ => dtype.num() == num,
    }
}

/// All fields and all elements of subarrays are equal. Like NumPy, which compares
/// whole arrays field by field, this looks at all of them: objects may fail.
pub(super) unsafe fn equal(dtype: &DType, a: *const u8, b: *const u8) -> Result<bool> {
    let mut all = true;
    unsafe {
        match dtype.ext_kind() {
            ExtKind::Struct { fields, .. } => {
                for f in fields {
                    all &= elements_equal(&f.dtype, a.add(f.offset), b.add(f.offset))?;
                }
            }
            ExtKind::SubArray { base, shape } => {
                for i in 0..shape.iter().product::<usize>() {
                    let at = i * base.itemsize();
                    all &= elements_equal(base, a.add(at), b.add(at))?;
                }
            }
            _ => all = text::compare_bytes(a, b, dtype.itemsize()).is_eq(),
        }
    }
    Ok(all)
}
