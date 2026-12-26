//! String algorithms on code point buffers (`umath/string_buffer.h` and the
//! element kernels of `umath/string_ufuncs.cpp`).
//!
//! Everything is generic over an [`Encoding`]: [`Ascii`] for `S`, [`Utf32`] for
//! `U` and [`Utf8`] for `StringDType`. Positions and lengths that users see count
//! characters. Sizes of stored results count *units*, that is bytes for `Ascii`
//! and `Utf8` and 4-byte units for `Utf32`.
//!
//! Fixed-width strings are padded with NULs, so trailing NULs do not belong to
//! the text. Functions that write into a [`BufferMut`] return the number of units
//! written; for fixed-width encodings they also zero the rest of the buffer. They
//! fail, without writing out of bounds, if the buffer is too small: the callers
//! find the necessary size with the `*_size` functions first.

use std::cmp::Ordering;
use std::marker::PhantomData;

use crate::error::{Error, Result};

use super::search::{self, Ucs4, Unit};
use super::unicode;

mod edit;
mod find;
pub mod utf8;

pub use edit::*;
pub use find::*;

mod sealed {
    pub trait Sealed {}
    impl Sealed for super::Ascii {}
    impl Sealed for super::Utf32 {}
    impl Sealed for super::Utf8 {}
}

/// How characters are stored and which of them belong to a class.
///
/// The trait is sealed, because the memory safety of [`Buffer`] and [`BufferMut`]
/// relies on its implementations: every bit pattern must be a valid `Unit`, and
/// [`encode`](Encoding::encode) must return at most 4.
///
/// ```compile_fail,E0277
/// use rustynumpy_core::strings::buffer::Encoding;
/// #[derive(Clone, Copy, Debug, Default)]
/// struct Mine;
/// impl Encoding for Mine {
///     type Unit = u8;
///     const FIXED: bool = true;
///     fn code_at(_: &[u8]) -> u32 { 0 }
///     fn len_at(_: &[u8]) -> usize { 1 }
///     fn len_before(_: &[u8]) -> usize { 1 }
///     fn count(units: &[u8]) -> usize { units.len() }
///     fn encode(_: u32, _: &mut [u8; 4]) -> usize { 1000 }
/// }
/// ```
pub trait Encoding: sealed::Sealed + Copy + Default + std::fmt::Debug + 'static {
    /// What the memory consists of: bytes or UTF-32 code units.
    type Unit: Unit;
    /// One unit per character, padded with NULs at the end.
    const FIXED: bool;

    /// The character at the start of `units`, which is not empty.
    fn code_at(units: &[Self::Unit]) -> u32;
    /// Length of the character at the start of `units`, which is not empty.
    fn len_at(units: &[Self::Unit]) -> usize;
    /// Length of the last character of `units`, which is not empty.
    fn len_before(units: &[Self::Unit]) -> usize;
    /// Number of characters.
    fn count(units: &[Self::Unit]) -> usize;
    /// Store `code` at the start of `out`; returns its length.
    fn encode(code: u32, out: &mut [Self::Unit; 4]) -> usize;

    fn is_alpha(code: u32) -> bool {
        unicode::is_alpha(code)
    }
    fn is_digit(code: u32) -> bool {
        unicode::is_digit(code)
    }
    fn is_space(code: u32) -> bool {
        unicode::is_space(code)
    }
    fn is_alnum(code: u32) -> bool {
        unicode::is_alnum(code)
    }
    fn is_lower(code: u32) -> bool {
        unicode::is_lower(code)
    }
    fn is_upper(code: u32) -> bool {
        unicode::is_upper(code)
    }
    fn is_title(code: u32) -> bool {
        unicode::is_title(code)
    }
}

/// Fixed-width byte strings (dtype `S`). Only ASCII letters and digits have a class.
#[derive(Clone, Copy, Debug, Default)]
pub struct Ascii;

/// Fixed-width UTF-32 strings in native byte order (dtype `U`).
#[derive(Clone, Copy, Debug, Default)]
pub struct Utf32;

/// Variable-width UTF-8 strings (`StringDType`). Any byte sequence is accepted
/// safely, but results are only meaningful for valid UTF-8.
#[derive(Clone, Copy, Debug, Default)]
pub struct Utf8;

macro_rules! fixed_width {
    ($unit:ty) => {
        type Unit = $unit;
        const FIXED: bool = true;

        #[inline(always)]
        fn code_at(units: &[$unit]) -> u32 {
            units[0].code()
        }
        #[inline(always)]
        fn len_at(_: &[$unit]) -> usize {
            1
        }
        #[inline(always)]
        fn len_before(_: &[$unit]) -> usize {
            1
        }
        #[inline(always)]
        fn count(units: &[$unit]) -> usize {
            units.len()
        }
        #[inline(always)]
        fn encode(code: u32, out: &mut [$unit; 4]) -> usize {
            out[0] = <$unit>::from_code(code);
            1
        }
    };
}

impl Encoding for Ascii {
    fixed_width!(u8);

    fn is_alpha(code: u32) -> bool {
        (code as u8).is_ascii_alphabetic()
    }
    fn is_digit(code: u32) -> bool {
        (code as u8).is_ascii_digit()
    }
    fn is_space(code: u32) -> bool {
        is_ascii_space(code)
    }
    fn is_alnum(code: u32) -> bool {
        (code as u8).is_ascii_alphanumeric()
    }
    fn is_lower(code: u32) -> bool {
        (code as u8).is_ascii_lowercase()
    }
    fn is_upper(code: u32) -> bool {
        (code as u8).is_ascii_uppercase()
    }
    fn is_title(_: u32) -> bool {
        false
    }
}

impl Encoding for Utf32 {
    fixed_width!(Ucs4);
}

impl Encoding for Utf8 {
    type Unit = u8;
    const FIXED: bool = false;

    #[inline]
    fn code_at(units: &[u8]) -> u32 {
        utf8::utf8_char_to_ucs4(units).0
    }
    #[inline]
    fn len_at(units: &[u8]) -> usize {
        utf8::utf8_char_len(units)
    }
    #[inline]
    fn len_before(units: &[u8]) -> usize {
        units.len() - utf8::find_previous_utf8_character(units, units.len(), 1)
    }
    #[inline]
    fn count(units: &[u8]) -> usize {
        utf8::num_codepoints_for_utf8_bytes(units).unwrap_or_else(|valid| valid)
    }
    #[inline]
    fn encode(code: u32, out: &mut [u8; 4]) -> usize {
        utf8::ucs4_code_to_utf8_char(code, out)
    }
}

/// `isspace` of the C locale, which stripping before comparisons uses for all
/// encodings.
#[inline]
pub fn is_ascii_space(code: u32) -> bool {
    matches!(code, 0x20 | 0x09..=0x0d)
}

/// Number of bytes up to the last one that is not 0.
#[inline]
fn size_without_nuls(mut bytes: &[u8]) -> usize {
    while let Some((rest, last)) = bytes.split_last_chunk::<8>() {
        let last = u64::from_le_bytes(*last);
        if last != 0 {
            return bytes.len() - last.leading_zeros() as usize / 8;
        }
        bytes = rest;
    }
    bytes.iter().rposition(|&b| b != 0).map_or(0, |i| i + 1)
}

/// A string to read: a cursor with an end.
///
/// It holds a raw pointer because array operands may share memory with the
/// destination of the same operation.
pub struct Buffer<'a, E: Encoding> {
    ptr: *const E::Unit,
    len: usize,
    lifetime: PhantomData<&'a [E::Unit]>,
}

impl<E: Encoding> Clone for Buffer<'_, E> {
    fn clone(&self) -> Self {
        *self
    }
}
impl<E: Encoding> Copy for Buffer<'_, E> {}

impl<'a, E: Encoding> Buffer<'a, E> {
    /// The string stored in `bytes`. Surplus bytes of an incomplete last UTF-32
    /// unit are ignored.
    pub fn new(bytes: &'a [u8]) -> Self {
        // SAFETY: the borrow keeps the memory valid and unchanged.
        unsafe { Self::from_raw(bytes.as_ptr(), bytes.len()) }
    }

    /// The string of `nbytes` bytes at `ptr`, which may be unaligned.
    ///
    /// # Safety
    /// For `'a` the bytes must be readable, and nobody but the functions of this
    /// module may write to them. If they overlap the output of such a function,
    /// the result is unspecified except when both start at the same address and
    /// the function only removes leading or trailing characters.
    #[inline]
    pub unsafe fn from_raw(ptr: *const u8, nbytes: usize) -> Self {
        const { assert!(align_of::<E::Unit>() == 1) };
        // An empty string may come with a null pointer.
        let ptr = if nbytes == 0 { std::ptr::dangling() } else { ptr };
        Buffer { ptr: ptr.cast(), len: nbytes / size_of::<E::Unit>(), lifetime: PhantomData }
    }

    /// Number of units, including padding (`buffer_width`).
    #[inline]
    pub fn width(&self) -> usize {
        self.len
    }

    /// The units as a slice. The borrow must end before anything is written.
    #[inline]
    fn units(&self) -> &[E::Unit] {
        // SAFETY: `from_raw` guarantees readable memory. No function of this module
        // keeps the slice across a write to an output that may overlap.
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    /// The units `start..end`, clamped to the buffer.
    #[inline]
    fn sub(&self, start: usize, end: usize) -> Self {
        let end = end.min(self.len);
        let start = start.min(end);
        // SAFETY: `start <= len`, so the pointer stays within the buffer.
        Buffer { ptr: unsafe { self.ptr.add(start) }, len: end - start, lifetime: PhantomData }
    }

    /// Without the NULs that pad a fixed-width string; UTF-8 is unchanged.
    #[inline]
    pub fn trimmed(&self) -> Self {
        if !E::FIXED {
            return *self;
        }
        let size = size_of::<E::Unit>();
        // SAFETY: the memory of the units, which have no padding.
        let bytes = unsafe { std::slice::from_raw_parts(self.ptr.cast::<u8>(), self.len * size) };
        Buffer { len: size_without_nuls(bytes).div_ceil(size), ..*self }
    }

    /// Length of the text in characters, as `np.strings.str_len` counts them.
    #[inline]
    pub fn num_codepoints(&self) -> usize {
        E::count(self.trimmed().units())
    }

    /// The character at the cursor, or `None` at the end.
    #[inline]
    pub fn first(&self) -> Option<u32> {
        (self.len > 0).then(|| E::code_at(self.units()))
    }

    /// Bytes taken by the character at the cursor, 0 at the end.
    #[inline]
    pub fn num_bytes_next_character(&self) -> usize {
        if self.len == 0 { 0 } else { E::len_at(self.units()) * size_of::<E::Unit>() }
    }

    /// Move the cursor `n` characters forward, but not beyond the end.
    #[inline]
    pub fn advance(&mut self, n: usize) {
        *self = self.sub(self.offset_of(n), self.len);
    }

    /// Position of the first unit equal to `ch` (`buffer_memchr`): for UTF-8 a
    /// byte position, and `ch` must be ASCII.
    #[inline]
    pub fn find_unit(&self, ch: u32) -> Option<usize> {
        search::find_char(self.units(), E::Unit::from_code(ch))
    }

    /// All characters, including padding.
    #[inline]
    pub fn chars(&self) -> Chars<'a, E> {
        Chars(*self)
    }

    /// The characters of the text, without padding.
    pub fn to_code_points(&self) -> Vec<u32> {
        self.trimmed().chars().collect()
    }

    /// Unit position of character number `index`, at most the end of the buffer.
    #[inline]
    fn offset_of(&self, index: usize) -> usize {
        if E::FIXED {
            return index.min(self.len);
        }
        let units = self.units();
        let mut at = 0;
        for _ in 0..index {
            if at >= units.len() {
                break;
            }
            at += E::len_at(&units[at..]);
        }
        at
    }

    /// Unit positions of the characters number `start <= end`.
    fn locate(&self, start: usize, end: usize) -> (usize, usize) {
        let from = self.offset_of(start);
        (from, from + self.sub(from, self.len).offset_of(end - start))
    }

    fn all(&self, class: impl Fn(u32) -> bool) -> bool {
        let text = self.trimmed();
        text.len > 0 && text.chars().all(class)
    }

    /// All characters are letters, and there is at least one.
    pub fn is_alpha(&self) -> bool {
        self.all(E::is_alpha)
    }
    /// All characters are decimal digits, and there is at least one.
    pub fn is_decimal(&self) -> bool {
        self.all(unicode::is_decimal)
    }
    /// All characters are digits, and there is at least one.
    pub fn is_digit(&self) -> bool {
        self.all(E::is_digit)
    }
    /// All characters are whitespace, and there is at least one.
    pub fn is_space(&self) -> bool {
        self.all(E::is_space)
    }
    /// All characters are letters or numbers, and there is at least one.
    pub fn is_alnum(&self) -> bool {
        self.all(E::is_alnum)
    }
    /// All characters have a numeric value, and there is at least one.
    pub fn is_numeric(&self) -> bool {
        self.all(unicode::is_numeric)
    }

    /// There are cased characters and all of them are lowercase.
    pub fn is_lower(&self) -> bool {
        let mut cased = false;
        for c in self.trimmed().chars() {
            if E::is_upper(c) || E::is_title(c) {
                return false;
            }
            cased = cased || E::is_lower(c);
        }
        cased
    }

    /// There are cased characters and all of them are uppercase.
    pub fn is_upper(&self) -> bool {
        let mut cased = false;
        for c in self.trimmed().chars() {
            if E::is_lower(c) || E::is_title(c) {
                return false;
            }
            cased = cased || E::is_upper(c);
        }
        cased
    }

    /// Every word starts with an uppercase or titlecase character and continues
    /// in lowercase, and there is at least one word.
    pub fn is_title(&self) -> bool {
        let (mut cased, mut previous_is_cased) = (false, false);
        for c in self.trimmed().chars() {
            let starts_word = E::is_upper(c) || E::is_title(c);
            if starts_word || E::is_lower(c) {
                if starts_word == previous_is_cased {
                    return false;
                }
                previous_is_cased = true;
                cased = true;
            } else {
                previous_is_cased = false;
            }
        }
        cased
    }

    /// Without trailing ASCII whitespace, and for fixed-width strings NULs.
    fn rstripped(&self) -> Self {
        // The lead byte of a multi-byte character is not whitespace, so looking at
        // single units is right for UTF-8 too.
        let keep = |c: &E::Unit| !(is_ascii_space(c.code()) || (E::FIXED && c.code() == 0));
        let len = self.units().iter().rposition(keep).map_or(0, |i| i + 1);
        Buffer { len, ..*self }
    }

    /// Order by code points. Trailing NULs are ignored; with `rstrip` trailing
    /// ASCII whitespace is, too, as `np.char` does it. This is the comparison of
    /// the dtypes `S` and `U`; `StringDType` compares the plain bytes instead, for
    /// which a trailing NUL is a character like any other.
    pub fn compare(&self, other: &Self, rstrip: bool) -> Ordering {
        if rstrip {
            return self.rstripped().compare(&other.rstripped(), false);
        }
        let (a, b) = (self.units(), other.units());
        let common = a.len().min(b.len());
        // UTF-8 sorts like the code points it encodes.
        let is_nul = |c: &E::Unit| *c == E::Unit::NUL;
        E::Unit::compare(&a[..common], &b[..common]).then_with(|| {
            if !a[common..].iter().all(is_nul) {
                Ordering::Greater
            } else if !b[common..].iter().all(is_nul) {
                Ordering::Less
            } else {
                Ordering::Equal
            }
        })
    }

    /// Same as `compare(..) == Equal`, but faster.
    pub fn equal(&self, other: &Self, rstrip: bool) -> bool {
        if rstrip {
            return self.rstripped().equal(&other.rstripped(), false);
        }
        let (a, b) = (self.units(), other.units());
        let common = a.len().min(b.len());
        let is_nul = |c: &E::Unit| *c == E::Unit::NUL;
        a[..common] == b[..common] && a[common..].iter().chain(&b[common..]).all(is_nul)
    }
}

impl<E: Encoding> std::fmt::Debug for Buffer<'_, E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_list().entries(self.units()).finish()
    }
}

/// Iterator over the characters of a [`Buffer`].
#[derive(Clone)]
pub struct Chars<'a, E: Encoding>(Buffer<'a, E>);

impl<E: Encoding> Iterator for Chars<'_, E> {
    type Item = u32;

    #[inline]
    fn next(&mut self) -> Option<u32> {
        let code = self.0.first()?;
        self.0 = self.0.sub(E::len_at(self.0.units()), self.0.len);
        Some(code)
    }
}

/// A string to write, filled from the front.
pub struct BufferMut<'a, E: Encoding> {
    ptr: *mut E::Unit,
    len: usize,
    lifetime: PhantomData<&'a mut [E::Unit]>,
}

impl<'a, E: Encoding> BufferMut<'a, E> {
    /// Write to `bytes`.
    pub fn new(bytes: &'a mut [u8]) -> Self {
        // SAFETY: the borrow keeps the memory valid and unaliased.
        unsafe { Self::from_raw(bytes.as_mut_ptr(), bytes.len()) }
    }

    /// Write to the `nbytes` bytes at `ptr`, which may be unaligned.
    ///
    /// # Safety
    /// The bytes must be writable for `'a`, and no Rust reference to them may be
    /// in use. They may overlap inputs; see [`Buffer::from_raw`].
    #[inline]
    pub unsafe fn from_raw(ptr: *mut u8, nbytes: usize) -> Self {
        const { assert!(align_of::<E::Unit>() == 1) };
        let ptr = if nbytes == 0 { std::ptr::dangling_mut() } else { ptr };
        BufferMut { ptr: ptr.cast(), len: nbytes / size_of::<E::Unit>(), lifetime: PhantomData }
    }

    /// Number of units.
    #[inline]
    pub fn width(&self) -> usize {
        self.len
    }

    fn writer(self) -> Writer<'a, E> {
        Writer { out: self, written: 0 }
    }
}

/// Appends to a [`BufferMut`]; every write is checked against its end.
struct Writer<'a, E: Encoding> {
    out: BufferMut<'a, E>,
    written: usize,
}

impl<E: Encoding> Writer<'_, E> {
    /// Room for `n` more units; the caller must fill all of it.
    #[inline]
    fn reserve(&mut self, n: usize) -> Result<*mut E::Unit> {
        if n > self.out.len - self.written {
            return Err(Error::value("output string is too small for the result"));
        }
        // SAFETY: `written <= len`.
        let to = unsafe { self.out.ptr.add(self.written) };
        self.written += n;
        Ok(to)
    }

    #[inline]
    fn put(&mut self, text: Buffer<'_, E>) -> Result<()> {
        let to = self.reserve(text.len)?;
        // SAFETY: both sides are `text.len` units long; `copy` allows overlap.
        unsafe { text.ptr.copy_to(to, text.len) };
        Ok(())
    }

    /// The `count` units of `text` that start at `first` and are `step` apart.
    #[inline]
    fn put_strided(
        &mut self,
        text: Buffer<'_, E>,
        first: usize,
        step: isize,
        count: usize,
    ) -> Result<()> {
        if count == 0 {
            return Ok(());
        }
        let last = step.checked_mul(count as isize - 1).and_then(|d| first.checked_add_signed(d));
        assert!(first < text.len && last.is_some_and(|last| last < text.len));
        let to = self.reserve(count)?;
        for i in 0..count {
            // SAFETY: `reserve` checked `count` units, and every position lies
            // between the first and the last one, which are inside of `text`.
            unsafe { to.add(i).write(text.ptr.offset(first as isize + i as isize * step).read()) };
        }
        Ok(())
    }

    #[inline]
    fn fill(&mut self, code: u32, times: usize) -> Result<()> {
        let mut encoded = [E::Unit::NUL; 4];
        let len = E::encode(code, &mut encoded);
        let to = self.reserve(len.saturating_mul(times))?;
        for i in 0..times {
            // SAFETY: `reserve` checked `len * times` units.
            unsafe { encoded.as_ptr().copy_to_nonoverlapping(to.add(i * len), len) };
        }
        Ok(())
    }

    /// Zero the rest of a fixed-width string; returns the length of the text.
    #[inline]
    fn finish(self) -> usize {
        if E::FIXED {
            // SAFETY: `written <= len`.
            unsafe { self.out.ptr.add(self.written).write_bytes(0, self.out.len - self.written) };
        }
        self.written
    }
}
