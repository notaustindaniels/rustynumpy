//! Casts from and to `StringDType` (`stringdtype/casts.cpp`).
//!
//! These loops read and write one element at a time, whatever its alignment and
//! byte order.

mod numbers;
mod times;

use super::copy::copy_bytes;
use super::steps::Steps;
use super::{BLOCK, LoopFlags, Request, Transfer};
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result, UnicodeEncodeError};
use crate::vstring::{self, Missing, VString, VStringInfo};
use rnp_text::vstring::utf8;
use std::sync::Arc;

/// Called by [`super::find`] when either side is a `StringDType` and neither is
/// `object`. `None` if there is no such cast.
pub(super) fn find(request: &Request<'_>) -> Result<Option<Box<dyn Transfer>>> {
    let Request { src, dst, .. } = *request;
    let direct = match (src.vstring_info(), dst.vstring_info()) {
        (Some(from), Some(to)) => return Ok(Some(each(Copy::new(from, to)))),
        (Some(from), None) => from_vstring(from, dst)?,
        (None, Some(to)) => to_vstring(request, to)?,
        (None, None) => None,
    };
    // Apart from the one above, NumPy's loops need aligned elements in native byte order.
    if request.aligned && !dst.is_swapped() {
        return Ok(direct);
    }
    Ok(direct.map(|main| -> Box<dyn Transfer> {
        match dst.num() {
            TypeNum::VString => Box::new(StoreBlocks(main)),
            _ => Box::new(Steps {
                before: None,
                main,
                after: Some(copy_bytes(dst.itemsize())),
                sizes: (src.itemsize(), dst.itemsize()),
                any_alignment: true,
            }),
        }
    }))
}

/// Makes a block of strings before it stores them, which makes a difference after an error:
/// nothing of the block has been stored.
struct StoreBlocks(Box<dyn Transfer>);

impl Transfer for StoreBlocks {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut block = [VString::EMPTY; BLOCK];
        for start in (0..n).step_by(BLOCK) {
            let block = &mut block[..BLOCK.min(n - start)];
            let items = block.as_mut_ptr().cast::<u8>();
            // SAFETY: the caller vouches for the runs. All strings of the block are given to
            // the target or freed.
            unsafe {
                let src = src.offset(start as isize * ss);
                let made = self
                    .0
                    .run(src, ss, items, vstring::ITEMSIZE as isize, block.len());
                if made.is_err() {
                    // Not through `items`: this borrows the block again.
                    for text in block {
                        vstring::clear(std::ptr::from_mut(text).cast());
                    }
                    return made;
                }
                for (i, text) in block.iter_mut().enumerate() {
                    let item = dst.offset((start + i) as isize * ds);
                    vstring::store(item, std::mem::replace(text, VString::EMPTY));
                }
            }
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        self.0.flags()
    }
}

fn from_vstring(info: &VStringInfo, dst: &DType) -> Result<Option<Box<dyn Transfer>>> {
    let texts = Texts::with_missing(info.missing_text());
    Ok(Some(match dst.num() {
        TypeNum::Bool => each(ToBool {
            missing: truth_of_missing(info),
        }),
        TypeNum::Unicode => each(ToUnicode {
            texts,
            length: dst.itemsize() / 4,
            swap: dst.is_swapped(),
        }),
        TypeNum::String => each(ToBytes {
            texts,
            size: dst.itemsize(),
            ascii: true,
        }),
        TypeNum::Void if dst.has_fields() || dst.subarray_info().is_some() => {
            return Err(Error::type_(
                "Casting from StringDType to a structured dtype is not supported.",
            ));
        }
        TypeNum::Void => each(ToBytes {
            texts,
            size: dst.itemsize(),
            ascii: false,
        }),
        num if num.is_datetime() => times::from_vstring(info, dst),
        num if num.is_numeric() => numbers::from_vstring(info, dst),
        _ => return Ok(None),
    }))
}

fn to_vstring(request: &Request<'_>, info: &VStringInfo) -> Result<Option<Box<dyn Transfer>>> {
    let src = request.src;
    Ok(Some(match src.num() {
        TypeNum::Bool => each(FromBool),
        TypeNum::Unicode => each(FromUnicode {
            length: src.itemsize() / 4,
            swap: src.is_swapped(),
        }),
        TypeNum::String => each(FromBytes {
            size: src.itemsize(),
            invalid: "Invalid UTF-8 bytes found, cannot convert to StringDType",
            out_of_memory: "Failed to allocate string in bytes to string cast",
        }),
        TypeNum::Void => from_void(request)?,
        num if num.is_datetime() => times::to_vstring(src, info),
        num if num.is_numeric() => numbers::to_vstring(src, info),
        _ => return Ok(None),
    }))
}

/// Takes the bytes of structs for text, but after their fields have been cast to the canonical
/// form of the dtype.
fn from_void(request: &Request<'_>) -> Result<Box<dyn Transfer>> {
    let canonical = request.src.to_native();
    let from_bytes = |size| {
        each(FromBytes {
            size,
            invalid: "Invalid UTF-8 bytes found, cannot convert to UTF-8",
            out_of_memory: "Failed to allocate string in void to string cast",
        })
    };
    // References would have to be counted, and addresses are not text in any case.
    if canonical == *request.src || canonical.has_refs() {
        return Ok(from_bytes(request.src.itemsize()));
    }
    let before = super::find(&Request {
        dst: &canonical,
        dst_stride: None,
        same_value: false,
        ..*request
    })?;
    Ok(Box::new(Steps {
        before: Some(before),
        main: from_bytes(canonical.itemsize()),
        after: None,
        sizes: (canonical.itemsize(), vstring::ITEMSIZE),
        any_alignment: true,
    }))
}

/// Converts single elements.
trait Convert: Send + Sync {
    /// Buffers and settings that are used for a whole run of elements.
    type Run: Default;

    /// # Safety
    /// `src` must be a valid element of the source and `dst` a valid, writable
    /// element of the target dtype. They need not be aligned.
    unsafe fn convert(&self, run: &mut Self::Run, src: *const u8, dst: *mut u8) -> Result<()>;

    /// Floating point errors that the conversion raises are reported if it returns
    /// true.
    fn checks_fp_errors(&self) -> bool {
        false
    }
}

struct Each<C>(C);

fn each(conversion: impl Convert + 'static) -> Box<dyn Transfer> {
    Box::new(Each(conversion))
}

impl<C: Convert> Transfer for Each<C> {
    unsafe fn run(
        &self,
        src: *const u8,
        ss: isize,
        dst: *mut u8,
        ds: isize,
        n: usize,
    ) -> Result<()> {
        let mut run = C::Run::default();
        for i in 0..n as isize {
            // SAFETY: the caller vouches for both runs of elements.
            unsafe {
                self.0
                    .convert(&mut run, src.offset(i * ss), dst.offset(i * ds))?
            };
        }
        Ok(())
    }

    fn flags(&self) -> LoopFlags {
        // Without the interpreter lock, other threads could free the strings (see
        // `DType::needs_api`).
        let mut flags = LoopFlags::UNALIGNED_OK | LoopFlags::NEEDS_HOST;
        flags.set(LoopFlags::NO_FP_ERRORS, !self.0.checks_fp_errors());
        flags
    }
}

/// Gives the text of elements.
struct Texts {
    /// Takes the place of missing elements.
    missing: Option<Arc<str>>,
}

impl Texts {
    fn with_missing(text: &str) -> Texts {
        Texts {
            missing: Some(text.into()),
        }
    }

    /// `None` for a missing element without a text.
    ///
    /// # Safety
    /// See [`vstring::text`].
    #[inline]
    unsafe fn get(&self, item: *const u8) -> Result<Option<&[u8]>> {
        // SAFETY: guaranteed by the caller.
        Ok(unsafe { vstring::decoded(item)? }.or_else(|| Some(self.missing.as_ref()?.as_bytes())))
    }
}

/// `string_to_string`
struct Copy {
    /// What missing elements become if the target cannot have any.
    missing: Option<Arc<str>>,
}

impl Copy {
    fn new(from: &VStringInfo, to: &VStringInfo) -> Copy {
        let lossy = from.has_missing() && !to.has_missing();
        Copy {
            missing: lossy.then(|| from.missing_name().into()),
        }
    }
}

impl Convert for Copy {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        if std::ptr::eq(src, dst) {
            return Ok(());
        }
        // SAFETY: guaranteed by the caller; the elements are distinct.
        unsafe {
            let copy = match &self.missing {
                Some(text) if vstring::load(src).is_missing() => VString::new(text),
                _ => vstring::duplicate(src),
            };
            let copy = copy
                .map_err(|_| Error::memory("Failed to allocate string in string to string cast"))?;
            vstring::store(dst, copy);
        }
        Ok(())
    }
}

/// Reads the character at an index of a `U` element.
///
/// # Safety
/// The element must have that many characters.
#[inline(always)]
unsafe fn unit<const SWAP: bool>(text: *const u8, index: usize) -> u32 {
    // SAFETY: guaranteed by the caller.
    let unit = unsafe { text.cast::<u32>().add(index).read_unaligned() };
    if SWAP { unit.swap_bytes() } else { unit }
}

/// `unicode_to_string`
struct FromUnicode {
    length: usize,
    swap: bool,
}

impl FromUnicode {
    /// # Safety
    /// `text` must have `self.length` characters.
    #[inline]
    unsafe fn encode<const SWAP: bool>(&self, text: *const u8) -> Result<VString> {
        // SAFETY: all indices are below `self.length`.
        let unit = |index| unsafe { unit::<SWAP>(text, index) };
        let mut length = self.length;
        while length > 0 && unit(length - 1) == 0 {
            length -= 1;
        }
        let mut size = 0;
        let mut invalid = false;
        for i in 0..length {
            let c = unit(i);
            size += 1 + usize::from(c > 0x7f) + usize::from(c > 0x7ff) + usize::from(c > 0xffff);
            invalid |= c & !0x7ff == 0xd800 || c > 0x10ffff;
        }
        if invalid {
            return Err(Error::type_("Invalid unicode code point found"));
        }
        // SAFETY: writes as many bytes as were counted; the encoded characters
        // are valid.
        let encoded = unsafe {
            VString::with_len(size, |out| {
                if size == length {
                    for i in 0..length {
                        out.add(i).write(unit(i) as u8);
                    }
                    return;
                }
                let mut out = out;
                for i in 0..length {
                    let c = utf8::encode_char(unit(i));
                    let bytes = c.as_bytes();
                    std::ptr::copy_nonoverlapping(bytes.as_ptr(), out, bytes.len());
                    out = out.add(bytes.len());
                }
            })
        };
        encoded.map_err(|_| Error::memory("Failed to allocate string in unicode to string cast"))
    }
}

impl Convert for FromUnicode {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let text = if self.swap {
                self.encode::<true>(src)?
            } else {
                self.encode::<false>(src)?
            };
            vstring::store(dst, text);
        }
        Ok(())
    }
}

/// `string_to_unicode`
struct ToUnicode {
    texts: Texts,
    length: usize,
    swap: bool,
}

impl ToUnicode {
    /// # Safety
    /// `text` must be valid UTF-8 and `dst` have room for `self.length` characters.
    #[inline]
    unsafe fn decode<const SWAP: bool>(&self, text: &[u8], dst: *mut u8) {
        let write = |index: usize, c: u32| {
            let c = if SWAP { c.swap_bytes() } else { c };
            // SAFETY: indices are below `self.length`.
            unsafe { dst.cast::<u32>().add(index).write_unaligned(c) };
        };
        let mut done = text.len().min(self.length);
        let head = &text[..done];
        if head.is_ascii() {
            for (i, &c) in head.iter().enumerate() {
                write(i, u32::from(c));
            }
        } else {
            // SAFETY: guaranteed by the caller.
            let text = unsafe { std::str::from_utf8_unchecked(text) };
            done = 0;
            for c in text.chars().take(self.length) {
                write(done, u32::from(c));
                done += 1;
            }
        }
        // SAFETY: the rest of the characters.
        unsafe { std::ptr::write_bytes(dst.add(4 * done), 0, 4 * (self.length - done)) };
    }
}

impl Convert for ToUnicode {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller; elements are valid UTF-8.
        unsafe {
            let text = self.texts.get(src)?.unwrap_or_default();
            if self.swap {
                self.decode::<true>(text, dst)
            } else {
                self.decode::<false>(text, dst)
            }
        }
        Ok(())
    }
}

/// `bytes_to_string` and `void_to_string`
struct FromBytes {
    size: usize,
    /// The messages for text that is not UTF-8 and for failed allocations.
    invalid: &'static str,
    out_of_memory: &'static str,
}

impl Convert for FromBytes {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller. What is stored has been checked.
        unsafe {
            let bytes = std::slice::from_raw_parts(src, self.size);
            let size = utf8::trimmed_size(bytes).ok_or_else(|| Error::type_(self.invalid))?;
            let text = VString::from_utf8_unchecked(&bytes[..size])
                .map_err(|_| Error::memory(self.out_of_memory))?;
            vstring::store(dst, text);
        }
        Ok(())
    }
}

/// `string_to_bytes` and `string_to_void`
struct ToBytes {
    texts: Texts,
    size: usize,
    /// Whether other characters are rejected.
    ascii: bool,
}

impl Convert for ToBytes {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let text = self.texts.get(src)?.unwrap_or_default();
            // This includes what does not fit.
            if self.ascii && !text.is_ascii() {
                return Err(not_ascii(text));
            }
            let size = text.len().min(self.size);
            std::ptr::copy_nonoverlapping(text.as_ptr(), dst, size);
            std::ptr::write_bytes(dst.add(size), 0, self.size - size);
        }
        Ok(())
    }
}

/// The error for text with other characters than ASCII.
#[cold]
fn not_ascii(text: &[u8]) -> Error {
    // The characters before the first offending one take one byte each.
    let start = text
        .iter()
        .position(|byte| !byte.is_ascii())
        .unwrap_or(text.len());
    Error::unicode_encode(UnicodeEncodeError {
        encoding: "ascii",
        object: String::from_utf8_lossy(text)
            .chars()
            .map(u32::from)
            .collect(),
        range: start..start + 1,
        reason: "ordinal not in range(128)",
    })
}

/// `string_to_bool`
struct ToBool {
    missing: bool,
}

/// What a missing element becomes as a bool. Like in Python a NaN is true. A
/// missing element that stands for a string is true if that string is empty, which
/// looks like a mistake in NumPy.
fn truth_of_missing(info: &VStringInfo) -> bool {
    match info.missing() {
        Missing::NanLike(_) => true,
        Missing::Other(_) => false,
        Missing::None | Missing::Str { .. } => info.default_string().is_empty(),
    }
}

impl Convert for ToBool {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let truth = vstring::text(src).map_or(self.missing, |text| !text.is_empty());
            dst.write(u8::from(truth));
        }
        Ok(())
    }
}

/// `bool_to_string`
struct FromBool;

impl Convert for FromBool {
    type Run = ();

    #[inline]
    unsafe fn convert(&self, _: &mut (), src: *const u8, dst: *mut u8) -> Result<()> {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let text = match src.read() {
                0 => "False",
                1 => "True",
                _ => {
                    return Err(Error::runtime(
                        "invalid value encountered in bool to string cast",
                    ));
                }
            };
            let text = VString::new(text)
                .map_err(|_| Error::memory("Failed to pack string in bool to string cast"))?;
            vstring::store(dst, text);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use crate::alloc::Allocated;
    use crate::dtype::{ByteOrderChange, LONG_IS_64};
    use crate::error::ErrorKind;
    use crate::flags::{Casting, Order};
    use crate::raw::RawArray;
    use crate::transfer::{assign_array, to_new};
    use crate::vstring::{self, Missing, VStringInfo};
    use crate::{DType, Error};

    fn strings(missing: Missing) -> DType {
        DType::vstring(VStringInfo::without_host(missing, true))
    }

    fn array(missing: Missing, items: &[Option<&str>]) -> Allocated {
        let array = Allocated::zeros(&[items.len() as isize], strings(missing), Order::C).unwrap();
        for (i, item) in items.iter().enumerate() {
            unsafe { vstring::set(array.raw().data.add(i * 16), *item) }.unwrap();
        }
        array
    }

    fn plain(items: &[&str]) -> Allocated {
        let items: Vec<_> = items.iter().map(|&s| Some(s)).collect();
        array(Missing::None, &items)
    }

    fn numbers<T: crate::Element>(values: &[T]) -> RawArray {
        let shape = [values.len() as isize];
        RawArray::contiguous(values.as_ptr() as *mut u8, &shape, DType::of::<T>(), false)
    }

    /// The elements of `array` after a cast to strings.
    fn texts(array: &RawArray, missing: Missing) -> Vec<Option<String>> {
        let out = unsafe { to_new(array, &strings(missing), Order::C) }.unwrap();
        (0..out.raw().size())
            .map(|i| unsafe { vstring::get(out.raw().data.add(i * 16)) }.map(str::to_string))
            .collect()
    }

    fn bytes(array: &RawArray, dtype: &DType) -> Result<Vec<u8>, Error> {
        let out = unsafe { to_new(array, dtype, Order::C) }?;
        let raw = out.raw();
        Ok(unsafe { std::slice::from_raw_parts(raw.data, raw.nbytes()) }.to_vec())
    }

    fn cast<T: crate::Element>(array: &Allocated, dtype: DType) -> Result<Vec<T>, Error> {
        let out = unsafe { to_new(array, &dtype, Order::C) }?;
        let raw = out.raw();
        Ok(unsafe { std::slice::from_raw_parts(raw.data.cast::<T>(), raw.size()) }.to_vec())
    }

    fn failure<T>(result: Result<T, Error>) -> (ErrorKind, String) {
        let error = result.err().expect("the cast fails");
        (error.kind(), error.message().to_string())
    }

    /// Elements that NumPy takes for unaligned are written when a block of them is ready.
    #[test]
    fn after_errors() {
        for (size, expected) in [(3, "."), (4, "1"), (5, "."), (8, "1")] {
            let text = plain(&["1", "é"]);
            let target = Allocated::zeros(&[2], DType::bytes(size), Order::C).unwrap();
            unsafe { std::ptr::write_bytes(target.raw().data, b'.', 2 * size) };
            unsafe { assign_array(target.raw(), text.raw(), None, Casting::Unsafe) }.unwrap_err();
            let first = unsafe { std::slice::from_raw_parts(target.raw().data, 1) };
            assert_eq!(first, expected.as_bytes(), "S{size}");

            // Strings that are too long for the element itself.
            let long = "a long string of text";
            let target = plain(&[long, long]);
            let bytes: Vec<u8> = (0..2 * size).map(|i| [b'1', 0xff][i / size]).collect();
            let bytes =
                RawArray::contiguous(bytes.as_ptr().cast_mut(), &[2], DType::bytes(size), false);
            unsafe { assign_array(target.raw(), &bytes, None, Casting::Unsafe) }.unwrap_err();
            let first = unsafe { vstring::get(target.raw().data) }.unwrap();
            let text = ["1".repeat(size), long.into()];
            assert_eq!(first, text[usize::from(expected == ".")], "S{size}");
        }
        // A number is stored before it is compared with the text.
        for (text, expected) in [("70000", 112), ("-1", 7), ("1.5", 7)] {
            let target = Allocated::zeros(&[1], DType::of::<u8>(), Order::C).unwrap();
            unsafe {
                *target.raw().data = 7;
                assign_array(target.raw(), plain(&[text]).raw(), None, Casting::Unsafe)
                    .unwrap_err();
                assert_eq!(*target.raw().data, expected, "{text}");
            }
        }
    }

    fn some(items: &[&str]) -> Vec<Option<String>> {
        items.iter().map(|s| Some(s.to_string())).collect()
    }

    fn swapped(dtype: DType) -> DType {
        dtype.new_byteorder(ByteOrderChange::Swap)
    }

    #[test]
    fn missing_elements_stay_missing_if_they_can() {
        let nan = array(Missing::nan(), &[Some("a"), None]);
        assert_eq!(texts(&nan, Missing::None), some(&["a", "nan"]));
        assert_eq!(
            texts(&nan, Missing::string("x")),
            [Some("a".to_string()), None]
        );
        let long = "longer than fifteen bytes";
        assert_eq!(
            texts(&plain(&[long, ""]), Missing::nan()),
            some(&[long, ""])
        );
    }

    #[test]
    fn unicode_both_ways() {
        let src = plain(&["aé€😀", "b\0c"]);
        let big = swapped(DType::unicode(3));
        let mut expected = Vec::new();
        for unit in [0x61u32, 0xe9, 0x20ac, 0x62, 0, 0x63] {
            expected.extend(unit.swap_bytes().to_ne_bytes());
        }
        assert_eq!(bytes(&src, &big).unwrap(), expected);
        for dtype in [DType::unicode(5), swapped(DType::unicode(5))] {
            let fixed = unsafe { to_new(&src, &dtype, Order::C) }.unwrap();
            assert_eq!(texts(&fixed, Missing::None), some(&["aé€😀", "b\0c"]));
        }
        let surrogate = [0xd800u32, 0];
        let shape = [1];
        let array = RawArray::contiguous(
            surrogate.as_ptr() as *mut u8,
            &shape,
            DType::unicode(2),
            false,
        );
        assert_eq!(
            failure(unsafe { to_new(&array, &strings(Missing::None), Order::C) }),
            (
                ErrorKind::Type,
                "Invalid unicode code point found".to_string()
            )
        );
    }

    #[test]
    fn bytes_both_ways() {
        let src = array(Missing::string("xyz"), &[Some("ab"), None]);
        assert_eq!(bytes(&src, &DType::bytes(2)).unwrap(), b"abxy");
        assert_eq!(bytes(&src, &DType::void(4)).unwrap(), b"ab\0\0xyz\0");
        assert_eq!(bytes(&plain(&["é"]), &DType::void(1)).unwrap(), b"\xc3");

        // Even though the character would be cut off.
        let error = bytes(&plain(&["ab€"]), &DType::bytes(1)).unwrap_err();
        assert_eq!(
            error.message(),
            "'ascii' codec can't encode character '\\u20ac' in position 2: ordinal not in range(128)"
        );
        let details = error.unicode_encode_details().unwrap();
        assert_eq!(
            (&details.object[..], details.range.clone()),
            (&[0x61, 0x62, 0x20ac][..], 2..3)
        );

        for (dtype, message) in [
            (
                DType::bytes(2),
                "Invalid UTF-8 bytes found, cannot convert to StringDType",
            ),
            (
                DType::void(2),
                "Invalid UTF-8 bytes found, cannot convert to UTF-8",
            ),
        ] {
            let array = |data: &[u8; 4]| {
                RawArray::contiguous(data.as_ptr() as *mut u8, &[2], dtype.clone(), false)
            };
            assert_eq!(texts(&array(b"a\0\0b"), Missing::None), some(&["a", "\0b"]));
            assert_eq!(
                failure(unsafe { to_new(&array(b"\xff\0ab"), &strings(Missing::None), Order::C) }),
                (ErrorKind::Type, message.to_string())
            );
        }
    }

    #[test]
    fn structs_are_rejected_as_targets() {
        let structured = DType::structured([("a", DType::of::<i32>())], false).unwrap();
        assert_eq!(
            failure(bytes(&plain(&["a"]), &structured)),
            (
                ErrorKind::Type,
                "Casting from StringDType to a structured dtype is not supported.".to_string()
            )
        );
    }

    #[test]
    fn truth() {
        let cast = |missing| {
            bytes(
                &array(missing, &[Some(""), Some("x"), None]),
                &DType::boolean(),
            )
        };
        assert_eq!(cast(Missing::nan()).unwrap(), [0, 1, 1]);
        assert_eq!(cast(Missing::string("s")).unwrap(), [0, 1, 0]);
        assert_eq!(cast(Missing::string("")).unwrap(), [0, 1, 1]);
        assert_eq!(
            texts(&numbers(&[true, false]), Missing::None),
            some(&["True", "False"])
        );
        let wrong = [2u8];
        let wrong = RawArray::contiguous(wrong.as_ptr() as *mut u8, &[1], DType::boolean(), false);
        assert_eq!(
            failure(unsafe { to_new(&wrong, &strings(Missing::None), Order::C) }),
            (
                ErrorKind::Runtime,
                "invalid value encountered in bool to string cast".to_string()
            )
        );
    }

    #[test]
    fn integers() {
        let src = plain(&[" -1_2 ", "٣"]);
        assert_eq!(cast::<i64>(&src, DType::of::<i64>()).unwrap(), [-12, 3]);
        assert_eq!(
            bytes(&src, &swapped(DType::of::<i16>())).unwrap(),
            [
                (-12i16).swap_bytes().to_ne_bytes(),
                3i16.swap_bytes().to_ne_bytes()
            ]
            .concat()
        );
        use ErrorKind::{Overflow, Value};
        for (text, dtype, kind, message) in [
            (
                "300",
                DType::of::<i8>(),
                Overflow,
                "Integer 300 is out of bounds for byte",
            ),
            (
                "-1",
                DType::of::<u64>(),
                Overflow,
                "can't convert negative int to unsigned",
            ),
            (
                "9223372036854775808",
                DType::of::<i64>(),
                Overflow,
                "int too big to convert",
            ),
            (
                "5000000000",
                DType::of::<u32>(),
                Overflow,
                if LONG_IS_64 {
                    "Integer 5000000000 is out of bounds for unsigned int"
                } else {
                    "Integer 5000000000 is out of bounds for unsigned long"
                },
            ),
            (
                "1.5",
                DType::of::<i32>(),
                Value,
                "invalid literal for int() with base 10: '1.5'",
            ),
        ] {
            assert_eq!(
                failure(bytes(&plain(&[text]), &dtype)),
                (kind, message.to_string())
            );
        }
        assert_eq!(
            failure(bytes(
                &array(Missing::string("1"), &[None]),
                &DType::of::<i64>()
            )),
            (
                Value,
                "Arrays with missing data cannot be converted to a non-nullable type".to_string()
            )
        );
        assert_eq!(
            texts(&numbers(&[i64::MIN, -10, 0, i64::MAX]), Missing::None),
            some(&["-9223372036854775808", "-10", "0", "9223372036854775807"])
        );
        assert_eq!(
            texts(&numbers(&[u64::MAX]), Missing::None),
            some(&["18446744073709551615"])
        );
    }

    #[test]
    fn floats() {
        let src = plain(&["1e3", " .5", "1e6"]);
        assert_eq!(
            cast::<f64>(&src, DType::of::<f64>()).unwrap(),
            [1e3, 0.5, 1e6]
        );
        assert_eq!(
            cast::<f32>(&src, DType::of::<f32>()).unwrap(),
            [1e3, 0.5, 1e6]
        );
        assert_eq!(
            bytes(&src, &DType::of::<crate::math::f16>()).unwrap(),
            [0x63d0u16, 0x3800, 0x7c00].map(u16::to_ne_bytes).concat()
        );
        // Only Python floats equal the missing value.
        let values = [1e16, 0.1, f64::NAN];
        assert_eq!(
            texts(&numbers(&values), Missing::nan()),
            [Some("1e+16".to_string()), Some("0.1".to_string()), None]
        );
        let single = values.map(|x| x as f32);
        assert_eq!(
            texts(&numbers(&single), Missing::nan()),
            some(&["1e+16", "0.1", "nan"])
        );

        let long = DType::builtin(crate::TypeNum::LongDouble);
        assert_eq!(
            cast::<rnp_math::LongDouble>(&plain(&["0x1p3"]), long.clone()).unwrap(),
            [<rnp_math::LongDouble as rnp_math::Float>::from_f64(8.0)]
        );
        assert_eq!(
            failure(bytes(&plain(&["1 "]), &long)),
            (
                ErrorKind::Value,
                "invalid literal for long double: 1  (Success)".to_string()
            )
        );
    }

    #[test]
    fn complex_numbers() {
        use crate::math::{c64, c128};
        let src = plain(&["(1-2j)", "j"]);
        let expected = [c64 { re: 1.0, im: -2.0 }, c64 { re: 0.0, im: 1.0 }];
        assert_eq!(cast::<c64>(&src, DType::of::<c64>()).unwrap(), expected);
        assert_eq!(
            texts(
                &numbers(&[c128 { re: 1.0, im: 2.0 }, c128 { re: 0.0, im: 1e20 }]),
                Missing::None
            ),
            some(&["(1+2j)", "1e+20j"])
        );
        assert_eq!(
            failure(bytes(&plain(&["1 + 2j"]), &DType::of::<c128>())),
            (
                ErrorKind::Value,
                "complex() arg is a malformed string".to_string()
            )
        );
    }

    #[test]
    fn datetimes() {
        const NAT: i64 = i64::MIN;
        let minutes = DType::parse("M8[m]").unwrap();
        let src = array(
            Missing::nan(),
            &[Some("2020-02-03 04:05"), Some("NaT"), Some(""), None],
        );
        let values = bytes(&src, &minutes).unwrap();
        assert_eq!(
            values,
            [26345045, NAT, NAT, NAT].map(i64::to_ne_bytes).concat()
        );
        assert_eq!(
            failure(bytes(&plain(&["2020-02-30"]), &minutes)),
            (
                ErrorKind::Value,
                "Day out of range in datetime string \"2020-02-30\"".to_string()
            )
        );
        let times = |dtype: DType, values: &[i64; 2]| {
            RawArray::contiguous(values.as_ptr() as *mut u8, &[2], dtype, false)
        };
        let values = [26346485, NAT];
        let array = times(minutes, &values);
        assert_eq!(
            texts(&array, Missing::nan()),
            [Some("2020-02-04T04:05".to_string()), None]
        );
        assert_eq!(
            texts(&array, Missing::None),
            some(&["2020-02-04T04:05", "NaT"])
        );

        let seconds = DType::parse("m8[s]").unwrap();
        assert_eq!(
            bytes(&plain(&[" 12", "nat"]), &swapped(seconds.clone())).unwrap(),
            [12i64, NAT].map(|v| v.swap_bytes().to_ne_bytes()).concat()
        );
        assert_eq!(
            texts(&times(seconds.clone(), &[-5, NAT]), Missing::None),
            some(&["-5", "NaT"])
        );
        assert_eq!(
            failure(bytes(&plain(&["9223372036854775808"]), &seconds)),
            (ErrorKind::Overflow, "int too big to convert".to_string())
        );
    }
}
