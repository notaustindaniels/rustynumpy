//! The storage of `StringDType` elements.
//!
//! Array elements use the packed ABI from NumPy's static_string.c.
//! Array memory can refer to the owning dtype's arena. Standalone values
//! use the same inline and heap representations.

use super::arena::{self, Arena, Slot};
use super::info::{Missing, VStringInfo};
use crate::error::{Error, Result};
use rnp_text::vstring::storage::flags::{INITIALIZED, LONG, MISSING, OUTSIDE_ARENA};
use std::cmp::Ordering;
use std::hash::{Hash, Hasher};

/// Bytes per element of a `StringDType` array.
pub const ITEMSIZE: usize = 16;
/// Longest string stored inside the element itself.
pub const MAX_INLINE: usize = ITEMSIZE - 1;

const TAG: usize = ITEMSIZE - 1;
const TAG_MISSING: u8 = MISSING;
const TAG_INLINE: u8 = INITIALIZED | OUTSIDE_ARENA;
const TAG_HEAP: u8 = TAG_INLINE | LONG;
// NpyString_pack accepts arbitrary bytes. Only invalid strings carry a
// second representation, so ordinary strings keep their layout and cost.
const TAG_INVALID: u8 = TAG_HEAP | 1;
/// Where the tag is in the second word.
const TAG_SHIFT: u32 = 56;
/// The largest length that leaves room for the tag, far beyond any address
/// space.
const MAX_LEN: u64 = (1 << TAG_SHIFT) - 1;

/// One element of a `StringDType` array: 16 bytes that hold a short UTF-8
/// string directly, or the offset or address of a longer one.
///
/// The last byte is a tag. Inline strings store their length there, and the
/// bytes they do not use are zero; zeroed memory is the empty string.
/// `TAG_HEAP` elements keep a `malloc`ed pointer in the first and the length in
/// the second word; `TAG_MISSING` marks a missing value.
///
/// Copying one does not copy the string behind it: like a raw pointer, a
/// `VString` says nothing about who frees it. A loaded value borrows its
/// data. A duplicate owns a new allocation when the data is long.
///
/// The type has two words, whose lowest bytes come first on any machine, since
/// compilers copy an array of bytes in pieces that are slow to read as a whole.
#[derive(Clone, Copy)]
#[repr(C, align(8))]
pub struct VString([u64; 2]);

impl VString {
    pub const EMPTY: VString = VString([0; 2]);
    pub const MISSING: VString = VString([0, ((TAG_MISSING as u64) << TAG_SHIFT).to_le()]);

    /// Word `i` as a number.
    #[inline(always)]
    fn word(&self, i: usize) -> u64 {
        u64::from_le(self.0[i])
    }

    /// All bytes, the first one in memory the lowest.
    #[inline(always)]
    fn bits(&self) -> u128 {
        u128::from(self.word(0)) | u128::from(self.word(1)) << 64
    }

    #[inline(always)]
    fn from_words(low: u64, high: u64) -> VString {
        VString([low.to_le(), high.to_le()])
    }

    #[inline(always)]
    fn tag(&self) -> u8 {
        (self.word(1) >> TAG_SHIFT) as u8
    }

    #[inline]
    pub fn is_missing(&self) -> bool {
        self.tag() & TAG_MISSING != 0
    }

    #[inline]
    fn is_inline(&self) -> bool {
        self.tag() == 0 || self.tag() & 0xf0 == TAG_INLINE
    }

    fn slot(&self) -> Option<Slot> {
        (self.tag() & (INITIALIZED | OUTSIDE_ARENA) == INITIALIZED).then(|| Slot {
            offset: self.word(0) as usize,
            wide: self.tag() & LONG != 0,
        })
    }

    /// Address and length of a string that is not stored inline.
    #[inline]
    fn heap(&self) -> Option<(*mut u8, usize)> {
        if !matches!(self.tag(), TAG_HEAP | TAG_INVALID) {
            return None;
        }
        Some((
            self.word(0) as usize as *mut u8,
            (self.word(1) & MAX_LEN) as usize,
        ))
    }

    /// A string of `len` bytes that `write` produces.
    ///
    /// # Safety
    /// `write` is given memory for `len` bytes and has to fill all of them, with
    /// valid UTF-8.
    #[inline]
    pub unsafe fn with_len(len: usize, write: impl FnOnce(*mut u8)) -> Result<VString> {
        if len <= MAX_INLINE {
            let mut bytes = [0; ITEMSIZE];
            write(bytes.as_mut_ptr());
            return Ok(VString::inline(u128::from_le_bytes(bytes), len));
        }
        // Reject a length that would occupy the tag byte before asking
        // the system allocator for an unrepresentable amount of memory.
        if len as u64 > MAX_LEN {
            return Err(out_of_memory());
        }
        // SAFETY: malloc has no preconditions.
        let ptr = unsafe { libc::malloc(len) } as *mut u8;
        if ptr.is_null() {
            return Err(out_of_memory());
        }
        write(ptr);
        Ok(VString::from_words(
            ptr as usize as u64,
            len as u64 | u64::from(TAG_HEAP) << TAG_SHIFT,
        ))
    }

    /// An inline string of `len` bytes. They are at the start of `text`, in the
    /// order of memory; the others have to be zero.
    #[inline]
    fn inline(text: u128, len: usize) -> VString {
        let tag = if len == 0 { 0 } else { TAG_INLINE | len as u8 };
        VString::from_words(
            text as u64,
            (text >> 64) as u64 | u64::from(tag) << TAG_SHIFT,
        )
    }

    /// Stores a string, allocating if it does not fit inline.
    #[inline]
    pub fn new(text: &str) -> Result<VString> {
        // SAFETY: valid UTF-8.
        unsafe { VString::from_utf8_unchecked(text.as_bytes()) }
    }

    /// Pack the bytes passed by a native consumer. Keep invalid UTF-8
    /// verbatim for the C interface, Python decoding and byte comparisons.
    /// The first string in the same allocation is a valid UTF-8 view for
    /// kernels that walk characters. Never construct a Rust str from the
    /// unchecked bytes. A single free releases both representations.
    pub fn pack(bytes: &[u8]) -> Result<VString> {
        if bytes.len() as u64 > MAX_LEN {
            return Err(out_of_memory());
        }
        if let Ok(text) = std::str::from_utf8(bytes) {
            return VString::new(text);
        }
        let safe = String::from_utf8_lossy(bytes);
        // The largest possible total is four times MAX_LEN plus a word.
        let prefix = safe.len();
        if prefix as u64 > MAX_LEN {
            return Err(out_of_memory());
        }
        let total = prefix + size_of::<usize>() + bytes.len();
        // SAFETY: both copies and the unaligned size fit the allocation.
        unsafe {
            let ptr = libc::malloc(total).cast::<u8>();
            if ptr.is_null() {
                return Err(out_of_memory());
            }
            std::ptr::copy_nonoverlapping(safe.as_ptr(), ptr, prefix);
            let count = ptr.add(prefix).cast::<usize>();
            count.write_unaligned(bytes.len());
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                count.wrapping_add(1).cast(),
                bytes.len(),
            );
            Ok(VString::from_words(
                ptr as usize as u64,
                prefix as u64 | u64::from(TAG_INVALID) << TAG_SHIFT,
            ))
        }
    }

    /// Exact bytes of an element, including ill-formed input from a C extension.
    ///
    /// # Safety
    /// As for [`Self::as_bytes`].
    pub unsafe fn packed_bytes(&self) -> Option<&[u8]> {
        // SAFETY: the value owns a single allocation in the format above,
        // or has the usual inline/heap representation.
        unsafe { packed(self.0.as_ptr().cast()) }
    }

    /// Like [`new`](Self::new), for bytes.
    ///
    /// # Safety
    /// They must be valid UTF-8.
    #[inline]
    pub unsafe fn from_utf8_unchecked(text: &[u8]) -> Result<VString> {
        if text.len() <= MAX_INLINE {
            return Ok(VString::inline(short_text(text), text.len()));
        }
        // SAFETY: fills all bytes.
        unsafe {
            VString::with_len(text.len(), |out| {
                std::ptr::copy_nonoverlapping(text.as_ptr(), out, text.len());
            })
        }
    }

    /// Joins two strings.
    #[inline]
    pub fn concat(a: &[u8], b: &[u8]) -> Result<VString> {
        // Slices cannot be large enough for the sum to overflow.
        // SAFETY: fills all bytes.
        unsafe {
            VString::with_len(a.len() + b.len(), |out| {
                std::ptr::copy_nonoverlapping(a.as_ptr(), out, a.len());
                std::ptr::copy_nonoverlapping(b.as_ptr(), out.add(a.len()), b.len());
            })
        }
    }

    /// Joins the strings of two elements that are not missing.
    ///
    /// # Safety
    /// The strings must be valid.
    #[inline]
    pub(crate) unsafe fn join(a: &VString, b: &VString) -> Result<VString> {
        let first = a.tag() & 0xf;
        let len = usize::from(first + (b.tag() & 0xf));
        if a.is_inline() && b.is_inline() && len <= MAX_INLINE {
            let text = |s: &VString| s.bits() << 8 >> 8;
            return Ok(VString::inline(text(a) | text(b) << (8 * first), len));
        }
        // SAFETY: guaranteed by the caller.
        let texts = unsafe { (a.as_bytes(), b.as_bytes()) };
        VString::concat(texts.0.unwrap_or_default(), texts.1.unwrap_or_default())
    }

    /// The UTF-8 bytes, or `None` for a missing value.
    ///
    /// # Safety
    /// The string must not be freed for as long as the result is used.
    #[inline]
    pub unsafe fn as_bytes(&self) -> Option<&[u8]> {
        // SAFETY: guaranteed by the caller.
        unsafe { text(self.0.as_ptr().cast()) }
    }

    /// The string, or `None` for a missing value.
    ///
    /// # Safety
    /// The string must not be freed for as long as the result is used.
    #[inline]
    pub unsafe fn as_str(&self) -> Option<&str> {
        // SAFETY: guaranteed by the caller; elements hold valid UTF-8.
        unsafe {
            self.as_bytes()
                .map(|text| std::str::from_utf8_unchecked(text))
        }
    }
}

/// Up to [`MAX_INLINE`] bytes with zeros behind them, such that the first byte is the
/// lowest. This is faster than copying a number of bytes that is not known.
#[inline]
fn short_text(text: &[u8]) -> u128 {
    let n = text.len();
    // The two halves may overlap, where they are the same.
    if let (Some(first), Some(last)) = (text.first_chunk(), text.last_chunk()) {
        let (first, last) = (u64::from_le_bytes(*first), u64::from_le_bytes(*last));
        u128::from(first) | u128::from(last) << (8 * (n - 8))
    } else if let (Some(first), Some(last)) = (text.first_chunk(), text.last_chunk()) {
        let (first, last) = (u32::from_le_bytes(*first), u32::from_le_bytes(*last));
        u128::from(first) | u128::from(last) << (8 * (n - 4))
    } else if n > 0 {
        let byte = |i: usize| u128::from(text[i]) << (8 * i);
        byte(0) | byte(n / 2) | byte(n - 1)
    } else {
        0
    }
}

#[cold]
fn out_of_memory() -> Error {
    Error::memory("Failed to allocate string")
}

/// Borrows the UTF-8 bytes of the element at `item`; `None` if it is missing.
///
/// # Safety
/// `item` must be a valid element, and neither it nor its string may be changed
/// while the result is used.
#[inline]
pub unsafe fn text<'a>(item: *const u8) -> Option<&'a [u8]> {
    // SAFETY: guaranteed by the caller. The tag tells where the bytes are.
    unsafe {
        let tag = *item.add(TAG);
        if tag == 0 || tag & 0xf0 == TAG_INLINE {
            return Some(std::slice::from_raw_parts(item, usize::from(tag & 0xf)));
        }
        let value = load(item);
        if value.tag() == 0 {
            return Some(&[]);
        }
        value
            .heap()
            .map(|(ptr, len)| std::slice::from_raw_parts(ptr, len))
    }
}

/// Bytes stored by NpyString_pack, including malformed input.
///
/// # Safety
/// As for [`text`].
#[inline]
pub unsafe fn packed<'a>(item: *const u8) -> Option<&'a [u8]> {
    // SAFETY: TAG_INVALID is used only for the double representation in pack.
    unsafe {
        if *item.add(TAG) == TAG_INVALID {
            let (ptr, offset) = load(item).heap()?;
            let count = ptr.add(offset).cast::<usize>();
            return Some(std::slice::from_raw_parts(
                count.wrapping_add(1).cast(),
                count.read_unaligned(),
            ));
        }
        text(item)
    }
}

/// As [`text`], but report a UnicodeDecodeError on malformed input.
///
/// # Safety
/// As for [`text`].
#[inline]
pub(crate) unsafe fn decoded<'a>(item: *const u8) -> Result<Option<&'a [u8]>> {
    // SAFETY: the caller keeps the packed string alive.
    unsafe {
        if *item.add(TAG) == TAG_INVALID {
            return Err(decode_error(
                packed(item).expect("invalid string is not missing"),
            ));
        }
        Ok(text(item))
    }
}

#[cold]
fn decode_error(bytes: &[u8]) -> Error {
    let err = std::str::from_utf8(bytes).expect_err("only invalid strings have this tag");
    let start = err.valid_up_to();
    let reason = if err.error_len().is_none() {
        "unexpected end of data"
    } else if (0xc2..=0xf4).contains(&bytes[start]) {
        "invalid continuation byte"
    } else {
        "invalid start byte"
    };
    Error::unicode_decode(crate::error::UnicodeDecodeError {
        encoding: "utf-8",
        object: bytes.into(),
        range: start..err.error_len().map_or(bytes.len(), |len| start + len),
        reason,
    })
}

/// Borrows the string at `item`; `None` if it is missing.
///
/// # Safety
/// As for [`text`].
#[inline]
pub unsafe fn get<'a>(item: *const u8) -> Option<&'a str> {
    // SAFETY: guaranteed by the caller; elements hold valid UTF-8.
    unsafe { text(item).map(|text| std::str::from_utf8_unchecked(text)) }
}

/// Replaces the element at `item` by a copy of `value`, or by a missing value.
///
/// # Safety
/// `item` must be a valid, writable element, and not the one that holds `value`: make a
/// [`VString`] of that and [`store`] it.
pub unsafe fn set(item: *mut u8, value: Option<&str>) -> Result<()> {
    let value = match value {
        Some(text) => VString::new(text)?,
        None => VString::MISSING,
    };
    // SAFETY: guaranteed by the caller.
    unsafe { store(item, value) };
    Ok(())
}

/// An explicit handle to the allocator of a descriptor. The C API also
/// accepts packed strings in buffers that do not belong to an array.
#[derive(Default)]
pub struct PackedStorage(std::sync::Arc<Arena>);

impl VStringInfo {
    /// Keep this descriptor's arena alive independently of the GIL.
    pub fn packed_storage(&self) -> PackedStorage {
        PackedStorage(self.arena.clone())
    }
}

impl PackedStorage {
    /// The raw bytes of a packed value, including malformed UTF-8.
    ///
    /// # Safety
    /// The item must have been initialized by this allocator or zeroed,
    /// and stay alive and unchanged until the result is no longer used.
    pub unsafe fn bytes(&self, item: *const u8) -> Result<Option<&[u8]>> {
        // SAFETY: the caller supplies a valid packed value.
        unsafe {
            let value = item.cast::<VString>().read_unaligned();
            if value.is_missing() {
                return Ok(None);
            }
            if let Some(slot) = value.slot() {
                let len = (value.word(1) & MAX_LEN) as usize;
                let ptr = self
                    .0
                    .address(slot, len)
                    .ok_or_else(|| Error::memory("Invalid string offset"))?;
                return Ok(Some(std::slice::from_raw_parts(ptr, len)));
            }
            Ok(packed(item))
        }
    }

    /// Replace a packed value, retaining its slot when possible.
    ///
    /// # Safety
    /// The item belongs to this allocator and is exclusively writable.
    /// The new value must be independently owned.
    pub unsafe fn store(&self, item: *mut u8, value: VString) {
        // SAFETY: guaranteed by the caller.
        unsafe { store_with(item, value, Some(&self.0)) }
    }
}

/// Looks up the offset of a long value while its element is still in
/// array memory. A sort can also pass the original arena for a scratch copy.
///
/// # Safety
/// The element and any backing storage must stay live and unmodified
/// while the result is borrowed.
unsafe fn load_with(item: *const u8, fallback: Option<&Arena>) -> VString {
    // SAFETY: valid, possibly unaligned element.
    let value = unsafe { item.cast::<VString>().read_unaligned() };
    if value.is_missing() {
        return VString::MISSING;
    }
    if let Some(slot) = value.slot() {
        let len = (value.word(1) & MAX_LEN) as usize;
        if len == 0 {
            return VString::EMPTY;
        }
        let owner = arena::lookup(item);
        let arena = owner.as_deref().or(fallback).expect("string arena");
        let ptr = arena.address(slot, len).expect("valid string offset");
        // A borrowed, directly addressable value. Its owner still holds
        // the slot and clear() always examines the original packed value.
        return VString::from_words(
            ptr as usize as u64,
            len as u64 | u64::from(TAG_HEAP) << TAG_SHIFT,
        );
    }
    if value.tag() == TAG_INLINE {
        return VString::EMPTY;
    }
    value
}

/// Reads the element at `item` without taking ownership.
///
/// # Safety
/// `item` and its backing allocation must outlive the borrowed value.
#[inline]
pub unsafe fn load(item: *const u8) -> VString {
    // SAFETY: guaranteed by the caller.
    unsafe { load_with(item, None) }
}

/// Replaces the element at `item`, freeing the string it held.
///
/// # Safety
/// `item` must be a valid, writable element, and `value` a fresh value
/// with no other owner.
#[inline]
pub unsafe fn store(item: *mut u8, value: VString) {
    // SAFETY: guaranteed by the caller.
    unsafe { store_with(item, value, None) }
}

/// # Safety
/// As for [`store`]. An explicit allocator must own the element.
unsafe fn store_with(item: *mut u8, mut value: VString, storage: Option<&Arena>) {
    // SAFETY: the old element owns its heap string or has exclusive
    // access to its assigned slot. A new long value owns its allocation
    // until the copy into the arena has succeeded.
    unsafe {
        let old = item.cast::<VString>().read_unaligned();
        if let Some((ptr, _)) = old.heap() {
            libc::free(ptr.cast());
        }
        let slot = old.slot();
        let first = old.tag() & INITIALIZED == 0;
        if value.is_missing() || value.tag() == 0 {
            // A null or empty string retains the location. An inline or
            // heap value has already lost its offset permanently.
            let missing = value.tag() & TAG_MISSING;
            let (word, flags) = if slot.is_some() {
                (old.word(0), old.tag() & (INITIALIZED | LONG))
            } else if first {
                (0, 0)
            } else {
                (0, TAG_INLINE)
            };
            value = VString::from_words(word, u64::from(flags | missing) << TAG_SHIFT);
        } else if value.tag() == TAG_HEAP && (first || slot.is_some()) {
            let owner = if storage.is_none() {
                arena::lookup(item)
            } else {
                None
            };
            if let Some(arena) = storage.or(owner.as_deref())
                && let Some((src, len)) = value.heap()
                && let Some(place) = arena.write(slot, std::slice::from_raw_parts(src, len))
            {
                libc::free(src.cast());
                let tag = if place.wide {
                    INITIALIZED | LONG
                } else {
                    INITIALIZED
                };
                value = VString::from_words(
                    place.offset as u64,
                    len as u64 | u64::from(tag) << TAG_SHIFT,
                );
            }
        }
        item.cast::<VString>().write_unaligned(value);
    }
}

/// Frees the string held by an element and leaves the empty string behind.
///
/// # Safety
/// `item` must be a valid, writable element.
#[inline]
pub unsafe fn clear(item: *mut u8) {
    // SAFETY: only a heap value owns a separate allocation. Unlike
    // assignment of "", teardown does not preserve an arena reservation.
    unsafe {
        let old = item.cast::<VString>().read_unaligned();
        item.cast::<VString>().write_unaligned(VString::EMPTY);
        if let Some((ptr, _)) = old.heap() {
            libc::free(ptr.cast());
        }
    }
}

/// An element of its own with the string at `item` (`NpyString_dup`).
///
/// # Safety
/// `item` must be a valid element.
#[inline]
pub unsafe fn duplicate(item: *const u8) -> Result<VString> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let original = load(item);
        if original.tag() == TAG_INVALID {
            return VString::pack(packed(item).expect("invalid string is not missing"));
        }
        match original.heap() {
            Some((ptr, len)) => VString::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)),
            None => Ok(original),
        }
    }
}

/// Gives a bitwise copy of an element its own copy of the string.
///
/// # Safety
/// `item` must be a bitwise copy of a live element. If it contains an
/// arena offset, the copy must be in storage bound to that same arena.
/// To copy across arenas, call `duplicate` at the source and `store` at
/// the destination instead.
pub unsafe fn adopt_copy(item: *mut u8) {
    // SAFETY: the original is valid, so its string can be read; the copy's
    // pointer is replaced without being freed.
    unsafe {
        // Out of memory degrades to a missing value rather than aliasing.
        let copy = duplicate(item).unwrap_or(VString::MISSING);
        item.cast::<VString>().write_unaligned(copy);
    }
}

/// Sets `n` elements to copies of `value`, which must not be one of them.
///
/// # Safety
/// The elements must be valid and writable, and `value` be valid.
pub unsafe fn fill(items: *mut u8, stride: isize, n: usize, value: &VString) -> Result<()> {
    let mut p = items;
    for _ in 0..n {
        // SAFETY: guaranteed by the caller.
        unsafe { store(p, duplicate(value.0.as_ptr().cast())?) };
        p = p.wrapping_offset(stride);
    }
    Ok(())
}

/// Orders two elements that are not missing by code points
/// (`NpyString_cmp`).
///
/// # Safety
/// The strings must be valid.
#[inline]
pub(crate) unsafe fn compare_present(a: &VString, b: &VString) -> Ordering {
    if a.is_inline() && b.is_inline() {
        // Bytes that are not used are zero, so the length only decides if the
        // shorter string is a prefix and the longer one continues with NULs.
        return a.bits().swap_bytes().cmp(&b.bits().swap_bytes());
    }
    // SAFETY: guaranteed by the caller.
    unsafe { a.packed_bytes().cmp(&b.packed_bytes()) }
}

/// Whether two elements that are not missing hold the same string.
///
/// # Safety
/// The strings must be valid.
#[inline]
pub(crate) unsafe fn equal_present(a: &VString, b: &VString) -> bool {
    if a.is_inline() || b.is_inline() {
        // An inline string is never equal to a longer one, whose tag differs.
        return a.0 == b.0;
    }
    // SAFETY: guaranteed by the caller.
    unsafe { a.packed_bytes() == b.packed_bytes() }
}

/// Which element sorts first (`_compare` in `stringdtype/dtype.c`): strings in
/// the order of their code points, after them missing values if they are like
/// NaN. Of two of those the first is the larger one.
///
/// Fails for missing values that are neither strings nor like NaN.
///
/// # Safety
/// Both must be valid elements of a dtype with these parameters. For elements of
/// different dtypes, use their [common](VStringInfo::common) parameters.
#[inline]
pub unsafe fn compare(info: &VStringInfo, a: *const u8, b: *const u8) -> Result<Ordering> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        let (x, y) = (
            load_with(a, Some(&info.arena)),
            load_with(b, Some(&info.arena)),
        );
        if (x.tag() | y.tag()) & TAG_MISSING == 0 {
            return Ok(compare_present(&x, &y));
        }
        compare_missing(info, x.as_bytes(), y.as_bytes())
    }
}

#[cold]
fn compare_missing(info: &VStringInfo, a: Option<&[u8]>, b: Option<&[u8]>) -> Result<Ordering> {
    info.null_policy()
        .compare(a, b)
        .map_err(|error| Error::value(error.message().to_string()))
}

/// Truth value of an element (`nonzero`): missing values like NaN are true, as in
/// Python; other missing values are false, even if a string stands for them.
///
/// # Safety
/// `item` must be a valid element of a dtype with these parameters.
#[inline]
pub unsafe fn is_nonzero(info: &VStringInfo, item: *const u8) -> bool {
    // SAFETY: guaranteed by the caller.
    let item = unsafe { load(item) };
    item.tag() != 0 && (!item.is_missing() || matches!(info.missing(), Missing::NanLike(_)))
}

/// Index of the first largest element (`argmax`), or the last missing value if
/// they are like NaN. 0 without elements.
///
/// # Safety
/// The elements must be valid and of a dtype with these parameters.
pub unsafe fn argmax(
    info: &VStringInfo,
    items: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    // SAFETY: guaranteed by the caller.
    unsafe { arg_extremum(info, items, stride, n, Ordering::Greater) }
}

/// Index of the first smallest element (`argmin`). 0 without elements.
///
/// # Safety
/// The elements must be valid and of a dtype with these parameters.
pub unsafe fn argmin(
    info: &VStringInfo,
    items: *const u8,
    stride: isize,
    n: usize,
) -> Result<usize> {
    // SAFETY: guaranteed by the caller.
    unsafe { arg_extremum(info, items, stride, n, Ordering::Less) }
}

unsafe fn arg_extremum(
    info: &VStringInfo,
    items: *const u8,
    stride: isize,
    n: usize,
    wanted: Ordering,
) -> Result<usize> {
    let mut best = 0;
    let mut best_item = items;
    for i in 1..n {
        let item = items.wrapping_offset(i as isize * stride);
        // SAFETY: guaranteed by the caller.
        if unsafe { compare(info, item, best_item)? } == wanted {
            best = i;
            best_item = item;
        }
    }
    Ok(best)
}

/// Feeds an element into a hasher, such that equal strings hash equally and
/// missing values all alike.
///
/// # Safety
/// `item` must be a valid element.
pub unsafe fn hash<H: Hasher>(item: *const u8, state: &mut H) {
    // SAFETY: guaranteed by the caller.
    unsafe { packed(item) }.hash(state);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn descriptor_offsets_survive_growth_and_reuse() {
        let info = VStringInfo::default();
        let storage = info.packed_storage();
        let mut a = VString::EMPTY;
        let mut b = VString::EMPTY;
        let mut c = VString::EMPTY;
        let (x, y, z) = (
            (&raw mut a).cast::<u8>(),
            (&raw mut b).cast::<u8>(),
            (&raw mut c).cast::<u8>(),
        );
        let medium = "s".repeat(255);
        let long = "t".repeat(256);
        // SAFETY: each packed value is exclusively owned, all writes
        // create independent copies and we release each one once.
        unsafe {
            storage.store(x, VString::new(&medium).unwrap());
            let saved = storage.bytes(x).unwrap().unwrap();
            storage.store(y, VString::new(&long).unwrap());
            assert_eq!(a.word(0), 1);
            assert_eq!(b.word(0), 256 + size_of::<usize>() as u64);
            assert_eq!(a.tag(), INITIALIZED);
            assert_eq!(b.tag(), INITIALIZED | LONG);
            assert_eq!(saved, medium.as_bytes());
            let offset = b.word(0);
            storage.store(y, VString::MISSING);
            assert!(storage.bytes(y).unwrap().is_none());
            storage.store(y, VString::new(&medium).unwrap());
            assert_eq!(b.word(0), offset);
            assert_eq!(b.tag(), INITIALIZED | LONG);
            assert_eq!(storage.bytes(y).unwrap().unwrap(), saved);
            storage.store(y, VString::new("small").unwrap());
            storage.store(y, VString::new(&medium).unwrap());
            assert_eq!(b.tag(), TAG_HEAP);
            storage.store(z, VString::new(&long.repeat(500)).unwrap());
            assert_eq!(saved, medium.as_bytes());
            clear(x);
            clear(y);
            clear(z);
        }
    }

    #[test]
    fn arrays_resolve_equal_offsets_independently() {
        use crate::alloc::Allocated;
        use crate::dtype::DType;
        use crate::flags::Order;

        let dtype = DType::vstring(VStringInfo::default());
        let mut a = Allocated::uninit(&[2], dtype.clone(), Order::C).unwrap();
        let b = Allocated::uninit(&[2], dtype, Order::C).unwrap();
        let value = "a multibyte string 🐿";
        let other = "a different string 🦀";
        // SAFETY: live, disjoint, initialized elements owned by the arrays.
        unsafe {
            set(a.data, Some(value)).unwrap();
            set(b.data, Some(other)).unwrap();
            let first = a.data.cast::<VString>().read_unaligned();
            let second = b.data.cast::<VString>().read_unaligned();
            assert_eq!(first.word(0), second.word(0));
            assert_eq!(get(a.data), Some(value));
            assert_eq!(get(b.data), Some(other));
            a.resize(&[4096]).unwrap();
            assert_eq!(get(a.data), Some(value));
            set(a.data, Some("")).unwrap();
            assert_eq!(get(a.data), Some(""));
            set(a.data, Some(value)).unwrap();
            assert_eq!(
                a.data.cast::<VString>().read_unaligned().word(0),
                first.word(0)
            );
            a.resize(&[1]).unwrap();
            assert_eq!(get(a.data), Some(value));
            assert_eq!(get(b.data), Some(other));
        }
    }

    #[test]
    fn packed_bytes_survive_copy_and_decode_errors() {
        for raw in [&b"ab\xffdef"[..], b"\xe0\xa0", &[0x80; 80], b"\xc3a"] {
            let mut original = VString::pack(raw).unwrap();
            let src = std::ptr::from_mut(&mut original).cast();
            // SAFETY: each allocation is released exactly once, after use.
            unsafe {
                assert_eq!(packed(src), Some(raw));
                assert!(std::str::from_utf8(text(src).unwrap()).is_ok());
                let mut copy = duplicate(src).unwrap();
                clear(src);
                let dst = std::ptr::from_mut(&mut copy).cast();
                assert_eq!(packed(dst), Some(raw));
                assert!(decoded(dst).is_err());
                clear(dst);
            }
        }
    }

    /// Owns some elements.
    pub struct Items(Vec<VString>);

    impl Items {
        pub fn new(strings: &[Option<&str>]) -> Items {
            let make = |s: &Option<&str>| s.map_or(VString::MISSING, |s| VString::new(s).unwrap());
            Items(strings.iter().map(make).collect())
        }

        fn item(&self, i: usize) -> *const u8 {
            (&raw const self.0[i]).cast()
        }
    }

    impl Drop for Items {
        fn drop(&mut self) {
            for item in &mut self.0 {
                unsafe { clear((&raw mut *item).cast()) };
            }
        }
    }

    const TEXTS: [&str; 6] = [
        "",
        "short",
        "exactly 15 byte",
        "sixteen bytes ok",
        "a considerably longer string",
        "\0a\0",
    ];

    #[test]
    fn elements_round_trip() {
        for text in TEXTS {
            let mut slot = VString::EMPTY;
            let p = (&raw mut slot).cast::<u8>();
            unsafe {
                store(p, VString::new(text).unwrap());
                assert_eq!(get(p), Some(text));
                let mut copy = load(p);
                let q = (&raw mut copy).cast::<u8>();
                adopt_copy(q);
                clear(p);
                assert_eq!(get(p), Some(""));
                assert_eq!(get(q), Some(text));
                // A string may be stored over itself, but `set` cannot borrow it from there.
                store(q, VString::new(get(q).unwrap()).unwrap());
                assert_eq!(get(q), Some(text));
                set(q, None).unwrap();
                assert_eq!(get(q), None);
            }
        }
        assert!(VString::MISSING.is_missing());
        assert!(unsafe { VString::MISSING.as_bytes() }.is_none());
    }

    #[test]
    fn all_short_lengths() {
        let text = "abcdefghijklmnopq";
        for n in 0..text.len() {
            let mut item = VString::new(&text[..n]).unwrap();
            assert_eq!(unsafe { item.as_str() }, Some(&text[..n]));
            assert_eq!(item.is_inline(), n <= MAX_INLINE);
            unsafe { clear((&raw mut item).cast()) };
        }
    }

    #[test]
    fn concatenation() {
        for a in TEXTS {
            for b in TEXTS {
                let expected = [a, b].concat();
                let items = Items::new(&[Some(a), Some(b)]);
                let joined = unsafe { VString::join(&items.0[0], &items.0[1]) }.unwrap();
                for mut joined in [VString::concat(a.as_bytes(), b.as_bytes()).unwrap(), joined] {
                    unsafe {
                        assert_eq!(joined.as_str(), Some(&*expected));
                        clear((&raw mut joined).cast());
                    }
                }
            }
        }
    }

    #[test]
    fn order_of_strings() {
        // Prefixes, NULs at the end and in the middle, both sides of 15 bytes.
        let texts = [
            "",
            "\0",
            "\0\0",
            "\0a",
            "a",
            "a\0",
            "a\0\0",
            "a\0b",
            "aa",
            "exactly 15 byte",
            "exactly 15 bytE",
            "exactly 15 byte\0",
            "exactly 15 byte and more",
            "exactly 15 byte and less",
            "z",
            "é",
            "\u{10ffff}",
        ];
        let items = Items::new(&texts.map(Some));
        let info = VStringInfo::default();
        for (i, a) in texts.iter().enumerate() {
            for (j, b) in texts.iter().enumerate() {
                let (p, q) = (items.item(i), items.item(j));
                assert_eq!(
                    unsafe { compare(&info, p, q) }.unwrap(),
                    a.cmp(b),
                    "{a:?} {b:?}"
                );
                assert_eq!(
                    unsafe { equal_present(&load(p), &load(q)) },
                    a == b,
                    "{a:?} {b:?}"
                );
            }
        }
    }

    #[test]
    fn missing_values_in_searches() {
        let items = Items::new(&[Some("b"), None, Some("a"), None]);
        let run = |missing| {
            let info = VStringInfo::without_host(missing, true);
            let arg = |f: unsafe fn(&VStringInfo, *const u8, isize, usize) -> Result<usize>| {
                unsafe { f(&info, items.item(0), ITEMSIZE as isize, 4) }.unwrap()
            };
            let nonzero = [0, 1, 2, 3].map(|i| unsafe { is_nonzero(&info, items.item(i)) });
            (arg(argmax), arg(argmin), nonzero)
        };
        // Values from the reference.
        assert_eq!(run(Missing::nan()), (3, 2, [true; 4]));
        assert_eq!(
            run(Missing::string("xx")),
            (1, 2, [true, false, true, false])
        );
        assert_eq!(run(Missing::None), (0, 1, [true, false, true, false]));
    }
}
