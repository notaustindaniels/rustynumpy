//! `np.strings.upper` and the like: the methods of `str` and `bytes` that
//! `_vec_string` (`multiarraymodule.c`) can do without Python.

use crate::alloc::Allocated;
use crate::dtype::TypeNum;
use crate::error::{Error, ErrorKind, Result};
use crate::flags::Order;
use crate::raw::{RawArray, StridedLoop};
use crate::vstring::{self, Missing, Nan, VString, VStringInfo};
use rnp_text::unicode;
use rnp_text::vstring::utf8;

/// A method of `str` and `bytes` that changes the case of letters.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CaseMethod {
    Upper,
    Lower,
    SwapCase,
    Capitalize,
    Title,
}

impl CaseMethod {
    /// The method with this name in Python.
    pub fn from_name(name: &str) -> Option<CaseMethod> {
        Some(match name {
            "upper" => CaseMethod::Upper,
            "lower" => CaseMethod::Lower,
            "swapcase" => CaseMethod::SwapCase,
            "capitalize" => CaseMethod::Capitalize,
            "title" => CaseMethod::Title,
            _ => return None,
        })
    }

    /// The method for `bytes`, which leaves everything but ASCII alone. For ASCII, that
    /// of `str` gives the same.
    fn apply_ascii<T: Unit>(self, text: &mut [T]) {
        #[inline(always)]
        fn toggle_if<T: Unit>(text: &mut [T], condition: impl Fn(T) -> bool) {
            for c in text {
                *c = if condition(*c) { c.toggled() } else { *c };
            }
        }
        match self {
            CaseMethod::Upper => toggle_if(text, T::is_lower),
            CaseMethod::Lower => toggle_if(text, T::is_upper),
            CaseMethod::SwapCase => toggle_if(text, |c| c.is_lower() || c.is_upper()),
            CaseMethod::Capitalize => {
                if let Some((first, rest)) = text.split_at_mut_checked(1) {
                    toggle_if(first, T::is_lower);
                    toggle_if(rest, T::is_upper);
                }
            }
            CaseMethod::Title => {
                let mut in_word = false;
                for c in text {
                    let is_letter = c.is_lower() || c.is_upper();
                    if is_letter && c.is_upper() == in_word {
                        *c = c.toggled();
                    }
                    in_word = is_letter;
                }
            }
        }
    }

    /// The method for `str`. The result can be longer.
    fn apply_unicode(self, text: &[u32]) -> Vec<u32> {
        match self {
            CaseMethod::Upper => unicode::upper(text),
            CaseMethod::Lower => unicode::lower(text),
            CaseMethod::SwapCase => unicode::swapcase(text),
            CaseMethod::Capitalize => unicode::capitalize(text),
            CaseMethod::Title => unicode::title(text),
        }
    }
}

/// A character of `S` or `U`.
trait Unit: Copy {
    /// Whether it is one of the lowercase letters of ASCII.
    fn is_lower(self) -> bool;
    /// Whether it is one of the uppercase letters of ASCII.
    fn is_upper(self) -> bool;
    /// The same letter in the other case.
    fn toggled(self) -> Self;
}

macro_rules! impl_unit {
    ($($t:ty),*) => {$(
        impl Unit for $t {
            #[inline(always)]
            fn is_lower(self) -> bool {
                self.wrapping_sub(<$t>::from(b'a')) < 26
            }

            #[inline(always)]
            fn is_upper(self) -> bool {
                self.wrapping_sub(<$t>::from(b'A')) < 26
            }

            #[inline(always)]
            fn toggled(self) -> $t {
                self ^ 0x20
            }
        }
    )*};
}
impl_unit!(u8, u32);

/// Applies a method to every element (`_vec_string` without arguments, asked for the
/// dtype of the array). The result is a new array in C order, whose strings are cut off
/// if they get too long.
///
/// `Ok(None)` means that it takes Python to find the result or the error, because there
/// are elements that are not strings. That can only happen for `StringDType` with an
/// `na_object` that is none.
///
/// # Safety
/// The array must have the dtype `S`, `U` or `StringDType` and be valid for reads.
pub unsafe fn map_case(array: &RawArray, method: CaseMethod) -> Result<Option<Allocated>> {
    // SAFETY: guaranteed by the caller.
    unsafe {
        match array.dtype.num() {
            TypeNum::String => map_bytes(array, method).map(Some),
            TypeNum::Unicode if array.dtype.is_swapped() => {
                map_unicode::<true>(array, method).map(Some)
            }
            TypeNum::Unicode => map_unicode::<false>(array, method).map(Some),
            _ => match array.dtype.vstring_info() {
                Some(info) => map_vstring(array, info, method),
                None => Err(Error::type_("string operation on non-string array")),
            },
        }
    }
}

/// A new array for the results. There are no strings of size 0 in new arrays.
fn output(array: &RawArray, unit: usize) -> Result<Allocated> {
    let dtype = match array.itemsize() {
        0 => array.dtype.with_itemsize(unit),
        _ => array.dtype.clone(),
    };
    Allocated::zeros(&array.shape, dtype, Order::C)
}

/// Calls `f` with a pointer to each element of the result and of the array.
fn for_each(
    out: &RawArray,
    array: &RawArray,
    mut f: impl FnMut(*mut u8, *const u8) -> Result<()>,
) -> Result<()> {
    let ops = [
        (out.data, &out.strides[..]),
        (array.data, &array.strides[..]),
    ];
    // In this order, the first error is the one that Python finds.
    StridedLoop::new_c_order(&array.shape, ops).for_each(|[mut out, mut item], steps, n| {
        for _ in 0..n {
            f(out, item)?;
            out = out.wrapping_offset(steps[0]);
            item = item.wrapping_offset(steps[1]);
        }
        Ok(())
    })
}

/// # Safety
/// See [`map_case`]; the dtype is `S`.
unsafe fn map_bytes(array: &RawArray, method: CaseMethod) -> Result<Allocated> {
    let result = output(array, 1)?;
    let size = array.itemsize();
    for_each(result.raw(), array, |out, item| {
        // SAFETY: both elements have this size, and the result is a new array.
        let text = unsafe {
            out.copy_from_nonoverlapping(item, size);
            std::slice::from_raw_parts_mut(out, size)
        };
        method.apply_ascii(text);
        Ok(())
    })?;
    Ok(result)
}

/// # Safety
/// See [`map_case`]; the dtype is `U`.
unsafe fn map_unicode<const SWAP: bool>(array: &RawArray, method: CaseMethod) -> Result<Allocated> {
    let result = output(array, 4)?;
    let length = array.itemsize() / 4;
    let mut text = Vec::with_capacity(length);
    for_each(result.raw(), array, |out, item| {
        text.clear();
        text.extend((0..length).map(|i| {
            // SAFETY: the element has this many characters.
            let c = unsafe { item.cast::<u32>().add(i).read_unaligned() };
            if SWAP { c.swap_bytes() } else { c }
        }));
        while text.last() == Some(&0) {
            text.pop();
        }
        let write = |text: &[u32]| {
            for (i, &c) in text.iter().take(length).enumerate() {
                let c = if SWAP { c.swap_bytes() } else { c };
                // SAFETY: as above, for the element of the result.
                unsafe { out.cast::<u32>().add(i).write_unaligned(c) };
            }
        };
        let largest = text.iter().fold(0, |largest, &c| largest | c);
        if largest < 0x80 {
            method.apply_ascii(&mut text);
            write(&text);
        } else if text.iter().any(|&c| c > 0x10_ffff) {
            // What creating a `str` gives.
            return Err(Error::new(
                ErrorKind::System,
                "invalid maximum character passed to PyUnicode_New",
            ));
        } else {
            write(&method.apply_unicode(&text));
        }
        Ok(())
    })?;
    Ok(result)
}

/// # Safety
/// See [`map_case`]; the dtype is `StringDType` with these parameters.
unsafe fn map_vstring(
    array: &RawArray,
    info: &VStringInfo,
    method: CaseMethod,
) -> Result<Option<Allocated>> {
    let missing = match info.missing() {
        Missing::None => None,
        Missing::Str { value, .. } => Some(value.as_bytes()),
        // `nan` is never equal to a string, unlike other objects perhaps.
        Missing::NanLike(Nan::Float(_)) => None,
        Missing::NanLike(Nan::Object(_)) | Missing::Other(_) => return Ok(None),
    };
    let result = output(array, vstring::ITEMSIZE)?;
    let no_memory = |_| Error::memory("Failed to pack string during StringDType setitem");
    let mut needs_python = false;
    let (mut chars, mut encoded) = (Vec::new(), Vec::new());
    for_each(result.raw(), array, |out, item| {
        // SAFETY: the array has valid elements.
        let Some(text) = (unsafe { vstring::text(item) }).or(missing) else {
            needs_python = true;
            return Ok(());
        };
        encoded.clear();
        encoded.extend_from_slice(text);
        if text.is_ascii() {
            method.apply_ascii(&mut encoded);
        } else {
            // SAFETY: the elements are valid UTF-8, and so is the `na_object`.
            let text = unsafe { std::str::from_utf8_unchecked(text) };
            chars.clear();
            chars.extend(text.chars().map(u32::from));
            encoded.clear();
            for c in method.apply_unicode(&chars) {
                encoded.extend_from_slice(utf8::encode_char(c).as_bytes());
            }
        }
        // Results are stored like any `str`: some may be the `na_object`.
        let value = if missing == Some(&encoded[..]) {
            VString::MISSING
        } else {
            // SAFETY: ASCII, or characters that were just encoded.
            unsafe { VString::from_utf8_unchecked(&encoded) }.map_err(no_memory)?
        };
        // SAFETY: the result has valid elements.
        unsafe { vstring::store(out, value) };
        Ok(())
    })?;
    Ok((!needs_python).then_some(result))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dtype::DType;
    use crate::strings::tests::{fixed, show, t};
    use CaseMethod::*;

    fn map(array: &Allocated, method: CaseMethod) -> String {
        // SAFETY: the array is valid.
        let result = unsafe { map_case(array.raw(), method) }.unwrap().unwrap();
        assert_eq!(result.raw().dtype, array.raw().dtype);
        show(result.raw())
    }

    #[test]
    fn ascii() {
        for dtype in ["S11", "U11", ">U11", "T"] {
            let array = fixed(dtype, "it's a b1C|AB\0cd|");
            for (method, expected) in [
                (Upper, "IT'S A B1C|AB\0CD|"),
                (Lower, "it's a b1c|ab\0cd|"),
                (SwapCase, "IT'S A B1c|ab\0CD|"),
                (Capitalize, "It's a b1c|Ab\0cd|"),
                (Title, "It'S A B1C|Ab\0Cd|"),
            ] {
                assert_eq!(map(&array, method), expected, "{method:?} of {dtype}");
            }
        }
    }

    #[test]
    fn unicode() {
        for (method, items, expected) in [
            (Upper, "straße|ﬁx", "STRASSE|FIX"),
            (Capitalize, "ﬁX|ǆaB|İB|ßa", "Fix|ǅab|İb|Ssa"),
            (Title, "they're bill's|ǆa ǆ", "They'Re Bill'S|ǅa ǅ"),
            (Lower, "ΣAΣ Σ|AΣ.", "σaς σ|aς."),
            (SwapCase, "ßA", "SSa"),
        ] {
            assert_eq!(map(&fixed("T", items), method), expected);
            assert_eq!(map(&fixed("U14", items), method), expected);
        }
        // Results are cut off.
        assert_eq!(map(&fixed("U6", "straße|ﬁx"), Upper), "STRASS|FIX");
        assert_eq!(map(&fixed(">U2", "ﬁX|ǆaB"), Capitalize), "Fi|ǅa");
    }

    #[test]
    fn unusual_characters() {
        let bytes = *b"\xe9aB\xc9";
        let array = RawArray::contiguous(bytes.as_ptr().cast_mut(), &[2], DType::bytes(2), false);
        // SAFETY: the array is valid.
        let result = unsafe { map_case(&array, SwapCase) }.unwrap().unwrap();
        // SAFETY: the result has four bytes.
        let bytes = unsafe { std::slice::from_raw_parts(result.raw().data, 4) };
        assert_eq!(bytes, b"\xe9Ab\xc9");

        let upper = |chars: &[u32; 2]| {
            let data = chars.as_ptr().cast_mut().cast();
            let array = RawArray::contiguous(data, &[1], DType::unicode(2), false);
            // SAFETY: the array is valid.
            let result = unsafe { map_case(&array, Upper) }?.unwrap();
            // SAFETY: the result has two characters.
            Ok::<_, Error>(unsafe { result.raw().data.cast::<[u32; 2]>().read() })
        };
        // Python allows surrogates in strings, but nothing beyond the last character.
        assert_eq!(upper(&[0xd800, 0x61]).unwrap(), [0xd800, 0x41]);
        let error = upper(&[0x61, 0x11_0000]).unwrap_err();
        assert_eq!(error.kind(), ErrorKind::System);
    }

    #[test]
    fn missing_strings() {
        let named = || t(Missing::string("XX"), "xx|~|a");
        // Results that are equal to the `na_object` are missing.
        assert_eq!(map(&named(), Upper), "~|~|A");
        assert_eq!(map(&named(), Lower), "xx|xx|a");
        assert_eq!(map(&t(Missing::nan(), "a|b"), Upper), "A|B");
        // Python knows what to say about `str.upper(nan)`.
        let array = t(Missing::nan(), "a|~");
        // SAFETY: the array is valid.
        assert!(unsafe { map_case(array.raw(), Upper) }.unwrap().is_none());
    }

    #[test]
    fn layouts() {
        let array = fixed("U2", "ab|c|d|e");
        let raw = array.raw();
        // Backwards, with the fastest axis first.
        // SAFETY: the array has four elements.
        let last = unsafe { raw.data.add(24) };
        let array = RawArray::new(last, &[2, 2], &[-8, -16], raw.dtype.clone(), false);
        // SAFETY: the array is valid.
        let result = unsafe { map_case(&array, Upper) }.unwrap().unwrap();
        assert_eq!(result.raw().strides[..], [16, 8]);
        assert_eq!(show(result.raw()), "E|C|D|AB");
        let array = Allocated::zeros(&[2], DType::bytes(0), Order::C).unwrap();
        // SAFETY: the array is valid.
        let result = unsafe { map_case(array.raw(), Upper) }.unwrap().unwrap();
        assert_eq!(result.raw().dtype, DType::bytes(1));
    }
}
