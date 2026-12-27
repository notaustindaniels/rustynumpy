//! Casts between fixed-width strings, and between them and numbers.
//!
//! NumPy leaves the conversion of numbers to Python: text is read like by `int()`,
//! `float()` and `complex()` and written with the `str()` of the scalars.
//!
//! Ported from the `STRING_to_*`, `UNICODE_to_*`, `*_to_STRING` and `*_to_UNICODE`
//! functions of `multiarray/arraytypes.c.src`, with what they use of its `*_setitem`
//! functions and of `PyArray_Scalar`, and from the zero-padding copies in
//! `multiarray/dtype_transfer.c`.

use super::copy::{
    ReadAhead, copy_bytes, copy_item, copy_swapped, order_unit, swap_adjacent, swap_bytes,
    swap_unit, zero_item,
};
use super::numcast::{Bool, CLongDouble, LongDouble};
use super::{BLOCK, LoopFlags, Request, Transfer, strtod};
use crate::dtype::{DType, TypeNum};
use crate::element::Element;
use crate::error::{Error, Result, UnicodeDecodeError, UnicodeEncodeError};
use crate::legacy::{self, LegacyMode};
use crate::math::fpstatus::{self, FpFlags};
use crate::math::{c64, c128, f16};
use crate::warn::{WarningKind, warn};
use crate::{errstate, match_numeric};
use rnp_format::parse::python::{
    CInteger, FromPythonInt, Literal, complex_from_bytes, complex_from_ucs4, float_from_bytes,
    float_from_double, float_from_ucs4, half_from_double, int_from_bytes, int_from_ucs4,
    native_longdouble_from_bytes as longdouble_from_bytes,
    native_longdouble_from_ucs4 as longdouble_from_ucs4,
};
use rnp_format::scalar::{complex_str, write_float_str};
use smallvec::SmallVec;
use std::marker::PhantomData;
use std::mem::MaybeUninit;

/// The cast between two dtypes that are strings or numbers, but not both numbers.
pub(super) fn find(request: &Request<'_>) -> Box<dyn Transfer> {
    let Request { src, dst, .. } = *request;
    let (from, to) = (src.num(), dst.num());
    if from == to {
        let same_order = src.is_swapped() == dst.is_swapped();
        return resize(
            src.itemsize(),
            dst.itemsize(),
            if same_order { 1 } else { 4 },
        );
    }
    // If a loop does not work on the data as it is, NumPy converts blocks of elements in
    // buffers. That can be seen after an error: nothing of the block has been written.
    let buffered = !request.aligned || dst.is_swapped();
    let inner: Box<dyn Transfer> = match (from, to) {
        (TypeNum::String, TypeNum::Unicode) => Box::new(Recode {
            from: BytesIn(src.itemsize()),
            to: Text::of(dst),
            buffered,
        }),
        (TypeNum::Unicode, TypeNum::String) => Box::new(Recode {
            from: Ucs4In::of(src),
            to: Text::of(dst),
            buffered,
        }),
        (TypeNum::String, _) => read_numbers(BytesIn(src.itemsize()), dst, buffered),
        (TypeNum::Unicode, _) => read_numbers(Ucs4In::of(src), dst, buffered),
        _ => write_numbers(from, src, Text::of(dst)),
    };
    let block = if buffered || src.is_swapped() {
        BLOCK
    } else if (from, to) == (TypeNum::String, TypeNum::Unicode) {
        // A character must not overwrite the ones that are still to be read.
        1
    } else {
        return inner;
    };
    Box::new(ReadAhead {
        inner,
        src_size: src.itemsize(),
        dst_size: dst.itemsize(),
        block,
    })
}

/// The loop that pads elements with zeros or cuts them off, and reverses the bytes of their
/// `unit`-sized parts (`PyArray_GetStridedZeroPadCopyFn`). This is how strings of one kind and
/// plain `void` elements are cast.
pub(super) fn resize(src: usize, dst: usize, unit: usize) -> Box<dyn Transfer> {
    if src == dst && unit == 1 {
        return copy_bytes(src);
    }
    Box::new(Resize { src, dst, unit })
}

struct Resize {
    src: usize,
    dst: usize,
    unit: usize,
}

impl Transfer for Resize {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let keep = self.src.min(self.dst);
        // SAFETY: the caller vouches for both runs.
        unsafe {
            if self.src == self.dst && self.unit == 4 && ss == keep as isize && ds == ss {
                swap_adjacent::<u32>(src.cast(), dst.cast(), n * keep / 4);
                return Ok(());
            }
            for i in 0..n as isize {
                let to = dst.offset(i * ds);
                copy_item(src.offset(i * ss), to, keep);
                zero_item(to.add(keep), self.dst - keep);
                if self.unit != 1 {
                    swap_bytes(std::slice::from_raw_parts_mut(to, keep), self.unit);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

/// Strings that are read, without the zeros at their end.
pub(super) trait Source: Send + Sync + 'static {
    type Char: Copy + Into<u32> + 'static;
    /// Where the characters go if they have to be converted.
    type Buffer: Default;

    /// # Safety
    /// `item` must be a valid element, and remain unchanged while the text is used.
    unsafe fn read<'a>(
        &self,
        item: *const u8,
        buffer: &'a mut Self::Buffer,
    ) -> Result<&'a [Self::Char]>;

    /// The error for text that cannot be converted to or from ASCII.
    fn not_ascii(text: &[Self::Char]) -> Error;
}

/// The part of a string before the zeros at its end.
#[inline]
fn stripped<T: Copy + PartialEq + Default>(text: &[T]) -> &[T] {
    let mut len = text.len();
    while len > 0 && text[len - 1] == T::default() {
        len -= 1;
    }
    &text[..len]
}

/// Elements of an `S` dtype of this size.
pub(super) struct BytesIn(pub(super) usize);

impl Source for BytesIn {
    type Char = u8;
    type Buffer = ();

    #[inline]
    unsafe fn read<'a>(&self, item: *const u8, _: &'a mut ()) -> Result<&'a [u8]> {
        // SAFETY: guaranteed by the caller.
        Ok(stripped(unsafe {
            std::slice::from_raw_parts(item, self.0)
        }))
    }

    #[cold]
    fn not_ascii(text: &[u8]) -> Error {
        undecodable(text)
    }
}

/// What Python says when it decodes bytes that are not all ASCII.
#[cold]
pub(crate) fn undecodable(text: &[u8]) -> Error {
    let start = text.iter().take_while(|c| c.is_ascii()).count();
    Error::unicode_decode(UnicodeDecodeError {
        encoding: "ascii",
        object: text.into(),
        range: start..start + 1,
        reason: "ordinal not in range(128)",
    })
}

/// Elements of a `U` dtype with this many characters.
pub(super) struct Ucs4In {
    len: usize,
    swap: bool,
}

impl Ucs4In {
    pub(super) fn of(dtype: &DType) -> Ucs4In {
        Ucs4In {
            len: dtype.itemsize() / 4,
            swap: dtype.is_swapped(),
        }
    }
}

impl Source for Ucs4In {
    type Char = u32;
    type Buffer = SmallVec<[u32; 32]>;

    #[inline]
    unsafe fn read<'a>(&self, item: *const u8, buffer: &'a mut Self::Buffer) -> Result<&'a [u32]> {
        buffer.clear();
        for i in 0..self.len {
            // SAFETY: guaranteed by the caller.
            let c = unsafe { item.cast::<u32>().add(i).read_unaligned() };
            buffer.push(if self.swap { c.swap_bytes() } else { c });
        }
        let text = stripped(buffer);
        // Python looks at the character of short strings only.
        if text.len() == 1 && text[0] > 0x10_ffff {
            return Err(invalid_character());
        }
        Ok(text)
    }

    #[cold]
    fn not_ascii(text: &[u32]) -> Error {
        let start = text.iter().take_while(|&&c| c < 128).count();
        let count = text[start..].iter().take_while(|&&c| c >= 128).count();
        Error::unicode_encode(UnicodeEncodeError {
            encoding: "ascii",
            object: text.into(),
            range: start..start + count,
            reason: "ordinal not in range(128)",
        })
    }
}

/// What Python says about a character beyond the last code point.
#[cold]
pub(super) fn invalid_character() -> Error {
    Error::new(
        crate::ErrorKind::System,
        "invalid maximum character passed to PyUnicode_New",
    )
}

/// Strings that are written.
#[derive(Clone, Copy)]
pub(super) struct Text {
    itemsize: usize,
    /// Whether characters take four bytes.
    ucs4: bool,
    swap: bool,
}

impl Text {
    fn of(dtype: &DType) -> Text {
        Text {
            itemsize: dtype.itemsize(),
            ucs4: dtype.num() == TypeNum::Unicode,
            swap: dtype.is_swapped(),
        }
    }

    /// Stores ASCII characters, as far as they fit.
    ///
    /// # Safety
    /// `item` must be a writable element.
    #[inline]
    unsafe fn write<C: Copy + Into<u32>>(&self, item: *mut u8, text: &[C]) {
        // SAFETY: guaranteed by the caller, and at most `itemsize` bytes are written.
        unsafe {
            if self.ucs4 {
                let len = text.len().min(self.itemsize / 4);
                for (i, &c) in text[..len].iter().enumerate() {
                    let c: u32 = c.into();
                    let c = if self.swap { c.swap_bytes() } else { c };
                    item.cast::<u32>().add(i).write_unaligned(c);
                }
                std::ptr::write_bytes(item.add(4 * len), 0, self.itemsize - 4 * len);
            } else {
                let len = text.len().min(self.itemsize);
                for (i, &c) in text[..len].iter().enumerate() {
                    item.add(i).write(c.into() as u8);
                }
                std::ptr::write_bytes(item.add(len), 0, self.itemsize - len);
            }
        }
    }
}

/// Converts between `S` and `U`, which is only possible for ASCII characters.
struct Recode<X> {
    from: X,
    to: Text,
    buffered: bool,
}

impl<X: Source> Recode<X> {
    /// # Safety
    /// See [`Source::read`].
    #[inline]
    unsafe fn read<'a>(&self, item: *const u8, buffer: &'a mut X::Buffer) -> Result<&'a [X::Char]> {
        // SAFETY: guaranteed by the caller.
        let text = unsafe { self.from.read(item, buffer)? };
        // This includes what will be cut off.
        if text.iter().any(|&c| c.into() >= 128) {
            return Err(X::not_ascii(text));
        }
        Ok(text)
    }
}

impl<X: Source> Transfer for Recode<X> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut buffer = X::Buffer::default();
        let block = if self.buffered { BLOCK } else { 1 };
        for start in (0..n).step_by(block) {
            let elements = (start..n.min(start + block)).map(|i| i as isize);
            // SAFETY: the caller vouches for both runs.
            unsafe {
                if self.buffered {
                    // Instead of filling a buffer, find the errors first.
                    for i in elements.clone() {
                        self.read(src.offset(i * ss), &mut buffer)?;
                    }
                }
                for i in elements {
                    let text = self.read(src.offset(i * ss), &mut buffer)?;
                    self.to.write(dst.offset(i * ds), text);
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

/// Numbers that can be read from text.
trait Parse: Element {
    /// See [`ReadNumber::WARNS`].
    const WARNS: bool = false;

    fn from_bytes(text: &[u8], how: &How) -> Result<Self>;
    fn from_ucs4(text: &[u32], how: &How) -> Result<Self>;
}

/// The variations of parsing.
struct How {
    /// How error messages show the text.
    literal: Literal,
    integer: CInteger,
}

/// The casts from strings to numbers.
fn read_numbers<X: Source>(from: X, dst: &DType, buffered: bool) -> Box<dyn Transfer>
where
    X::Char: Character,
{
    let how = How {
        literal: Literal::NumPy(legacy::mode()),
        integer: integer_range(dst.num()),
    };
    let reader = ReadText { from, how };
    match dst.num() {
        TypeNum::Bool => ReadNumbers::<_, Bool>::boxed(reader, dst, buffered),
        TypeNum::LongDouble => ReadNumbers::<_, LongDouble>::boxed(reader, dst, buffered),
        TypeNum::CLongDouble => ReadNumbers::<_, CLongDouble>::boxed(reader, dst, buffered),
        to => match_numeric!(
            to,
            T => ReadNumbers::<_, T>::boxed(reader, dst, buffered),
            _ => unreachable!("a numeric dtype")
        ),
    }
}

/// The type through which NumPy converts Python integers to an integer type, which decides
/// about the message if they are too large.
pub(super) fn integer_range(to: TypeNum) -> CInteger {
    match to {
        TypeNum::LongLong | TypeNum::ULongLong => CInteger::LongLong,
        _ => CInteger::Long,
    }
}

/// Makes numbers of type `T` from elements of another kind.
pub(super) trait ReadNumber<T>: Send + Sync + 'static {
    /// Whether that can report floating point errors.
    const WARNS: bool;
    /// Memory to work with.
    type Buffer: Default;

    /// # Safety
    /// `item` must be a valid element.
    unsafe fn read(&self, item: *const u8, buffer: &mut Self::Buffer) -> Result<T>;
}

/// Makes numbers from strings.
struct ReadText<X> {
    from: X,
    how: How,
}

/// The characters that numbers are read from.
trait Character: Sized {
    fn parse<T: Parse>(text: &[Self], how: &How) -> Result<T>;
}

impl Character for u8 {
    #[inline]
    fn parse<T: Parse>(text: &[u8], how: &How) -> Result<T> {
        T::from_bytes(text, how)
    }
}

impl Character for u32 {
    #[inline]
    fn parse<T: Parse>(text: &[u32], how: &How) -> Result<T> {
        T::from_ucs4(text, how)
    }
}

impl<X: Source, T: Parse> ReadNumber<T> for ReadText<X>
where
    X::Char: Character,
{
    const WARNS: bool = T::WARNS;
    type Buffer = X::Buffer;

    #[inline]
    unsafe fn read(&self, item: *const u8, buffer: &mut X::Buffer) -> Result<T> {
        // SAFETY: guaranteed by the caller.
        X::Char::parse(unsafe { self.from.read(item, buffer)? }, &self.how)
    }
}

/// The casts to numbers that may fail.
pub(super) struct ReadNumbers<R, T> {
    reader: R,
    /// Moves numbers from a buffer to where they belong.
    finish: Option<Box<dyn Transfer>>,
    of: PhantomData<fn() -> T>,
}

impl<R: ReadNumber<T>, T: Element> ReadNumbers<R, T> {
    /// If this is `buffered`, nothing of a block is written before all of it has been read.
    pub(super) fn boxed(reader: R, dst: &DType, buffered: bool) -> Box<dyn Transfer> {
        Box::new(ReadNumbers {
            reader,
            finish: buffered.then(|| copy_swapped(dst.itemsize(), swap_unit(dst))),
            of: PhantomData,
        })
    }
}

impl<R: ReadNumber<T>, T: Element> Transfer for ReadNumbers<R, T> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut buffer = R::Buffer::default();
        // SAFETY: the caller vouches for both runs, and the block has room for `BLOCK`
        // numbers.
        unsafe {
            let mut read = |i: usize| self.reader.read(src.offset(i as isize * ss), &mut buffer);
            let Some(finish) = &self.finish else {
                for i in 0..n {
                    let to = dst.offset(i as isize * ds).cast::<T>();
                    to.write_unaligned(read(i)?);
                }
                return Ok(());
            };
            let mut block = [const { MaybeUninit::<T>::uninit() }; BLOCK];
            let size = size_of::<T>() as isize;
            for start in (0..n).step_by(BLOCK) {
                let count = BLOCK.min(n - start);
                for i in 0..count {
                    block[i].write(read(start + i)?);
                }
                let dst = dst.offset(start as isize * ds);
                finish.run(block.as_ptr().cast(), size, dst, ds, count)?;
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // NumPy looks for floating point errors after all of these casts.
        let mut flags = LoopFlags::UNALIGNED_OK;
        // Warnings need the host.
        flags.set(LoopFlags::NEEDS_HOST, R::WARNS);
        flags
    }
}

impl Parse for Bool {
    #[inline]
    fn from_bytes(text: &[u8], _: &How) -> Result<Bool> {
        Ok(Bool(!text.is_empty() as u8))
    }

    #[inline]
    fn from_ucs4(text: &[u32], _: &How) -> Result<Bool> {
        Ok(Bool(!text.is_empty() as u8))
    }
}

/// Reads a few digits with an optional sign, which is what most integers are.
#[inline]
fn plain_integer<C: Copy + Into<u32>>(text: &[C]) -> Option<i64> {
    let (negative, digits) = match text {
        [sign, digits @ ..] if (*sign).into() == b'-'.into() => (true, digits),
        _ => (false, text),
    };
    // More digits could overflow.
    if !(1..=18).contains(&digits.len()) {
        return None;
    }
    let mut value = 0;
    for &c in digits {
        let digit = c.into().wrapping_sub(b'0'.into());
        if digit > 9 {
            return None;
        }
        value = 10 * value + i64::from(digit);
    }
    Some(if negative { -value } else { value })
}

macro_rules! integers {
    ($($int:ty)*) => {$(
        impl Parse for $int {
            #[inline]
            fn from_bytes(text: &[u8], how: &How) -> Result<$int> {
                match plain_integer(text).and_then(|value| <$int>::try_from(value).ok()) {
                    Some(value) => Ok(value),
                    None => Ok(<$int>::from_python_int(int_from_bytes(text)?, how.integer)?),
                }
            }

            #[inline]
            fn from_ucs4(text: &[u32], how: &How) -> Result<$int> {
                match plain_integer(text).and_then(|value| <$int>::try_from(value).ok()) {
                    Some(value) => Ok(value),
                    None => {
                        let value = int_from_ucs4(text, how.literal)?;
                        Ok(<$int>::from_python_int(value, how.integer)?)
                    }
                }
            }
        }
    )*};
}
integers!(i8 u8 i16 u16 i32 u32 i64 u64);

/// Reads numbers without spaces, underscores or words. Rust and Python agree on these.
#[inline]
fn plain_float(text: &[u8]) -> Option<f64> {
    let is_plain = |c: &u8| matches!(c, b'0'..=b'9' | b'+' | b'-' | b'.' | b'e' | b'E');
    if !text.iter().all(is_plain) {
        return None;
    }
    std::str::from_utf8(text).ok()?.parse().ok()
}

/// Reports the overflow that NumPy looks for after each number.
#[inline]
pub(super) fn narrowed<T>((value, overflow): (T, bool)) -> Result<T> {
    if overflow {
        errstate::report("cast", FpFlags::OVERFLOW)?;
    }
    Ok(value)
}

/// Reads a number from some characters, if there is room for them in ASCII.
#[inline]
fn plain_float_ucs4(text: &[u32]) -> Option<f64> {
    let mut ascii = [0; 32];
    let ascii = ascii.get_mut(..text.len())?;
    for (to, &c) in ascii.iter_mut().zip(text) {
        *to = u8::try_from(c).ok()?;
    }
    plain_float(ascii)
}

/// Python's `float()`.
#[inline]
pub(super) fn read_float(text: &[u8], literal: Literal) -> Result<f64> {
    let value = match plain_float(text) {
        Some(value) => value,
        None => float_from_bytes(text, literal)?,
    };
    if strtod::may_have_flags(value, text.len()) {
        strtod::raise_flags(text.iter().map(|&c| c.into()));
    }
    Ok(value)
}

impl Parse for f64 {
    #[inline]
    fn from_bytes(text: &[u8], how: &How) -> Result<f64> {
        read_float(text, how.literal)
    }

    #[inline]
    fn from_ucs4(text: &[u32], how: &How) -> Result<f64> {
        let value = match plain_float_ucs4(text) {
            Some(value) => value,
            None => float_from_ucs4(text, how.literal)?,
        };
        if strtod::may_have_flags(value, text.len()) {
            strtod::raise_flags(text.iter().copied());
        }
        Ok(value)
    }
}

macro_rules! narrow {
    ($($float:ty: $from_double:path;)*) => {$(
        impl Parse for $float {
            const WARNS: bool = true;

            #[inline]
            fn from_bytes(text: &[u8], how: &How) -> Result<$float> {
                narrowed($from_double(f64::from_bytes(text, how)?))
            }

            #[inline]
            fn from_ucs4(text: &[u32], how: &How) -> Result<$float> {
                narrowed($from_double(f64::from_ucs4(text, how)?))
            }
        }
    )*};
}
narrow! {
    f16: half_from_double;
    f32: float_from_double;
}

/// See [`strtod::may_have_flags`].
#[inline]
fn complex_may_have_flags(value: c128, len: usize) -> bool {
    strtod::may_have_flags(value.re, len) || strtod::may_have_flags(value.im, len)
}

impl Parse for c128 {
    fn from_bytes(text: &[u8], _: &How) -> Result<c128> {
        let value = complex_from_bytes(text)?;
        if complex_may_have_flags(value, text.len()) {
            strtod::raise_flags(text.iter().map(|&c| c.into()));
        }
        Ok(value)
    }

    fn from_ucs4(text: &[u32], how: &How) -> Result<c128> {
        let value = complex_from_ucs4(text, how.literal)?;
        if complex_may_have_flags(value, text.len()) {
            strtod::raise_flags(text.iter().copied());
        }
        Ok(value)
    }
}

/// `CFLOAT_setitem` for a number that has been read.
pub(super) fn narrow_complex(value: c128) -> Result<c64> {
    let ((re, re_overflow), (im, im_overflow)) =
        (float_from_double(value.re), float_from_double(value.im));
    narrowed((c64 { re, im }, re_overflow || im_overflow))
}

impl Parse for c64 {
    const WARNS: bool = true;

    fn from_bytes(text: &[u8], how: &How) -> Result<c64> {
        narrow_complex(c128::from_bytes(text, how)?)
    }

    fn from_ucs4(text: &[u32], how: &How) -> Result<c64> {
        narrow_complex(c128::from_ucs4(text, how)?)
    }
}

/// The part of `string_to_long_double` that comes after `strtold`.
fn long_double((value, range_error): (rnp_math::LongDouble, bool)) -> Result<LongDouble> {
    if range_error {
        // NumPy says the same about numbers that are too small.
        warn(
            WarningKind::Runtime,
            "overflow encountered in conversion from string",
        )?;
        if value.is_infinite() {
            fpstatus::raise_overflow();
        } else {
            fpstatus::raise_underflow();
        }
    }
    Ok(LongDouble(value))
}

impl Parse for LongDouble {
    const WARNS: bool = true;

    fn from_bytes(text: &[u8], _: &How) -> Result<LongDouble> {
        long_double(longdouble_from_bytes(text)?)
    }

    fn from_ucs4(text: &[u32], _: &How) -> Result<LongDouble> {
        let is_surrogate = |c: &u32| (0xd800..0xe000).contains(c);
        if let Some(start) = text.iter().position(is_surrogate) {
            let count = text[start..].iter().take_while(|c| is_surrogate(c)).count();
            return Err(Error::unicode_encode(UnicodeEncodeError {
                encoding: "utf-8",
                object: text.into(),
                range: start..start + count,
                reason: "surrogates not allowed",
            }));
        }
        long_double(longdouble_from_ucs4(text)?)
    }
}

impl Parse for CLongDouble {
    fn from_bytes(text: &[u8], how: &How) -> Result<CLongDouble> {
        c128::from_bytes(text, how).map(|z| CLongDouble(super::numcast::CastTo::cast_to(z)))
    }

    fn from_ucs4(text: &[u32], how: &How) -> Result<CLongDouble> {
        c128::from_ucs4(text, how).map(|z| CLongDouble(super::numcast::CastTo::cast_to(z)))
    }
}

/// Numbers that can be written as text.
trait Format: Element {
    /// Room for the text.
    type Buffer: Default;

    /// `str()` of the scalar, in ASCII.
    fn format(self, buffer: &mut Self::Buffer, legacy: LegacyMode) -> &[u8];
}

/// The casts from numbers to strings.
fn write_numbers(from: TypeNum, src: &DType, to: Text) -> Box<dyn Transfer> {
    let swap = src.is_swapped().then(|| order_unit(src));
    let legacy = legacy::mode();
    macro_rules! make {
        ($T:ty) => {
            Box::new(WriteNumbers::<$T> {
                swap,
                to,
                legacy,
                of: PhantomData,
            })
        };
    }
    match from {
        TypeNum::Bool => make!(Bool),
        _ => match_numeric!(from, T => make!(T), _ => unreachable!("a numeric dtype")),
    }
}

struct WriteNumbers<T> {
    /// The size of the parts of the number whose bytes are in reverse order.
    swap: Option<usize>,
    to: Text,
    legacy: LegacyMode,
    of: PhantomData<fn(T)>,
}

impl<T: Format> Transfer for WriteNumbers<T> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut buffer = T::Buffer::default();
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs.
            unsafe {
                let value = read_number::<T>(src.offset(i * ss), self.swap);
                self.to
                    .write(dst.offset(i * ds), value.format(&mut buffer, self.legacy));
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        LoopFlags::NO_FP_ERRORS | LoopFlags::UNALIGNED_OK
    }
}

/// Reads a number of any alignment, reversing the bytes of its parts of size `swap`.
///
/// # Safety
/// `src` must be a valid element.
#[inline]
unsafe fn read_number<T: Element>(src: *const u8, swap: Option<usize>) -> T {
    // SAFETY: guaranteed by the caller; any bytes are a number.
    unsafe {
        let Some(unit) = swap else {
            return src.cast::<T>().read_unaligned();
        };
        let mut value = MaybeUninit::<T>::uninit();
        let bytes = value.as_mut_ptr().cast::<u8>();
        std::ptr::copy_nonoverlapping(src, bytes, size_of::<T>());
        swap_bytes(std::slice::from_raw_parts_mut(bytes, size_of::<T>()), unit);
        value.assume_init()
    }
}

impl Format for Bool {
    type Buffer = ();

    #[inline]
    fn format(self, _: &mut (), _: LegacyMode) -> &[u8] {
        if self.0 != 0 { b"True" } else { b"False" }
    }
}

macro_rules! format_integers {
    ($($int:ty)*) => {$(
        impl Format for $int {
            /// `u64::MAX` and `i64::MIN` are the longest ones.
            type Buffer = [u8; 20];

            #[inline]
            fn format(self, buffer: &mut [u8; 20], _: LegacyMode) -> &[u8] {
                #[allow(unused_comparisons)]
                let negative = self < 0;
                let mut rest = if negative { (self as i64).unsigned_abs() } else { self as u64 };
                let mut start = buffer.len();
                loop {
                    start -= 1;
                    buffer[start] = b'0' + (rest % 10) as u8;
                    rest /= 10;
                    if rest == 0 {
                        break;
                    }
                }
                if negative {
                    start -= 1;
                    buffer[start] = b'-';
                }
                &buffer[start..]
            }
        }
    )*};
}
format_integers!(i8 u8 i16 u16 i32 u32 i64 u64);

macro_rules! format_floats {
    ($($float:ty: $raises:expr;)*) => {$(
        impl Format for $float {
            type Buffer = Vec<u8>;

            #[inline]
            fn format(self, buffer: &mut Vec<u8>, legacy: LegacyMode) -> &[u8] {
                let raises: fn($float) -> bool = $raises;
                if raises(self) {
                    fpstatus::raise_invalid();
                }
                buffer.clear();
                write_float_str(buffer, self, legacy);
                buffer
            }
        }
    )*};
}
// This is only noticed if something else in a structured dtype wants the flags checked.
format_floats! {
    f16: |x| x.is_nan();
    f32: |x| x.is_nan() && x.to_bits() & 0x40_0000 == 0;
    f64: |x| x.is_nan() && x.to_bits() & 0x8_0000_0000_0000 == 0;
}

macro_rules! format_complexes {
    ($($complex:ty)*) => {$(
        impl Format for $complex {
            type Buffer = Vec<u8>;

            fn format(self, buffer: &mut Vec<u8>, legacy: LegacyMode) -> &[u8] {
                *buffer = complex_str(self, legacy).into_bytes();
                buffer
            }
        }
    )*};
}
format_complexes!(c64 c128);

rnp_math::extended_only! {
    use rnp_math::{LongDouble as L, CLongDouble as C, Float};
    format_floats! { L: |x| x.is_nan() && x.to_bits() & (1 << (L::FRACTION_BITS-1)) == 0; }
    format_complexes!(C);

    impl Parse for L {
        const WARNS: bool = LongDouble::WARNS;
        fn from_bytes(text:&[u8],how:&How)->Result<Self>{ Ok(LongDouble::from_bytes(text, how)?.0) }
        fn from_ucs4(text:&[u32],how:&How)->Result<Self>{ Ok(LongDouble::from_ucs4(text, how)?.0) }
    }
    impl Parse for C {
        fn from_bytes(text:&[u8],how:&How)->Result<Self>{ Ok(CLongDouble::from_bytes(text, how)?.0) }
        fn from_ucs4(text:&[u32],how:&How)->Result<Self>{ Ok(CLongDouble::from_ucs4(text, how)?.0) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::{ByteOrderChange, LONG_IS_64};
    use crate::transfer::cast_element;

    fn s(text: &[u8]) -> (DType, Vec<u8>) {
        (DType::bytes(text.len()), text.to_vec())
    }

    fn u(text: &str) -> (DType, Vec<u8>) {
        let bytes = text.chars().flat_map(|c| u32::from(c).to_ne_bytes());
        (DType::unicode(text.chars().count()), bytes.collect())
    }

    fn cast((from, item): &(DType, Vec<u8>), to: &DType) -> Result<Vec<u8>> {
        let mut out = vec![0xaa; to.itemsize()];
        // SAFETY: both are single elements.
        unsafe { cast_element(from, item.as_ptr(), to, out.as_mut_ptr())? };
        Ok(out)
    }

    /// `np.array([text]).astype(D)`, for both kinds of strings.
    fn read<D: Element>(text: &str) -> [std::result::Result<D, String>; 2] {
        [s(text.as_bytes()), u(text)].map(|text| match cast(&text, &DType::of::<D>()) {
            // SAFETY: a number.
            Ok(out) => Ok(unsafe { out.as_ptr().cast::<D>().read_unaligned() }),
            Err(error) => Err(error.message().to_string()),
        })
    }

    #[test]
    fn numbers_from_text() {
        fn check<D: Element + PartialEq + std::fmt::Debug>(text: &str, expected: D) {
            assert_eq!(read(text), [Ok(expected), Ok(expected)], "{text}");
        }
        check(" -7 ", -7i32);
        check("1_000", 1000i64);
        check("1.5", 1.5f64);
        check("1e-400", 0.0f64);
        check("1e5000", f64::INFINITY);
        check("0.1", 0.1f32);
        check("(1+2j)", c128 { re: 1.0, im: 2.0 });
        check("", Bool(0));
        check("0", Bool(1));
    }

    #[test]
    fn text_that_is_no_number() {
        fn check<D: Element + PartialEq + std::fmt::Debug>(text: &str, expected: [&str; 2]) {
            assert_eq!(
                read::<D>(text),
                expected.map(|message| Err(message.to_string()))
            );
        }
        let bytes = "invalid literal for int() with base 10: b'x'";
        let text = "invalid literal for int() with base 10: np.str_('x')";
        check::<i32>("x", [bytes, text]);
        let bytes = "could not convert string to float: np.bytes_(b'')";
        let text = "could not convert string to float: np.str_('')";
        check::<f64>("", [bytes, text]);
        check::<c128>("x", ["complex() arg is a malformed string"; 2]);
        check::<i8>("300", ["Python integer 300 out of bounds for int8"; 2]);
        let large = "99999999999999999999";
        let error = if LONG_IS_64 {
            "Python int too large to convert to C long"
        } else {
            "int too big to convert"
        };
        check::<i64>(large, [error; 2]);
    }

    #[test]
    fn text_from_numbers() {
        fn check<S: Element>(value: S, len: usize, expected: &str) {
            // SAFETY: the bytes of a number.
            let bytes = unsafe {
                std::slice::from_raw_parts((&raw const value).cast::<u8>(), size_of::<S>())
            };
            let item = (DType::of::<S>(), bytes.to_vec());
            let out = cast(&item, &DType::bytes(len)).unwrap();
            assert_eq!(out, expected.as_bytes());
            // `U` in the other byte order
            let to = DType::unicode(len).new_byteorder(ByteOrderChange::Swap);
            let mut out = cast(&item, &to).unwrap();
            swap_bytes(&mut out, 4);
            assert_eq!(out, u(expected).1);
        }
        check(-128i8, 3, "-12");
        check(-128i8, 6, "-128\0\0");
        check(u64::MAX, 20, "18446744073709551615");
        check(i64::MIN, 20, "-9223372036854775808");
        check(Bool(1), 3, "Tru");
        check(Bool(0), 5, "False");
        check(1.5f32, 3, "1.5");
        check(f16::from_f32(0.1), 4, "0.1\0");
        check(1e16f64, 5, "1e+16");
        check(1e-5f64, 5, "1e-05");
        check(f64::NAN, 3, "nan");
        check(-0.0f64, 4, "-0.0");
        check(c64 { re: 1.0, im: 2.0 }, 6, "(1+2j)");
        check(c128 { re: 0.0, im: 2.0 }, 2, "2j");
    }

    #[test]
    fn between_strings() {
        let big = |n: usize| DType::unicode(n).new_byteorder(ByteOrderChange::Big);
        assert_eq!(cast(&u("ab"), &DType::bytes(5)).unwrap(), b"ab\0\0\0");
        assert_eq!(cast(&s(b"abc"), &big(2)).unwrap(), b"\0\0\0a\0\0\0b");
        assert_eq!(cast(&u("abc"), &big(2)).unwrap(), b"\0\0\0a\0\0\0b");
        assert_eq!(cast(&s(b"abc"), &DType::bytes(5)).unwrap(), b"abc\0\0");
        let error = |item, to| cast(&item, &to).unwrap_err().message().to_string();
        assert_eq!(
            error(u("a\u{e9}b"), DType::bytes(1)),
            r"'ascii' codec can't encode character '\xe9' in position 1: ordinal not in range(128)"
        );
        assert_eq!(
            error(u("a\u{e9}\u{e9}b\u{e9}"), DType::bytes(5)),
            "'ascii' codec can't encode characters in position 1-2: ordinal not in range(128)"
        );
        assert_eq!(
            error(s(b"a\xe9b\xff"), DType::unicode(1)),
            "'ascii' codec can't decode byte 0xe9 in position 1: ordinal not in range(128)"
        );
    }
}
