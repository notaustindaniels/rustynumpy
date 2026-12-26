//! Ufuncs that make new strings for `StringDType` (`stringdtype_ufuncs.cpp`).
//!
//! Every result is complete before it replaces the element of the output, which may be one of
//! the inputs. NumPy does the same if both have the same dtype instance.

use super::{
    Element, Late, Missing, all_strings, buffer, each, get, inputs, method, pattern,
    resolve_common, resolve_without_out, string_loop, text_and_integer,
};
use crate::dtype::TypeNum;
use crate::element::Element as Number;
use crate::error::Result;
use crate::strings::buffer::{self as kernels, BufferMut, Justify, StripType, Utf8};
use crate::strings::search;
use crate::ufunc::{LoopCtx, LoopFlags, LoopFn, UFuncBuilder};
use crate::{bail, err};

pub(super) fn register(ufunc: &str, b: &mut UFuncBuilder) {
    use TypeNum::*;
    match ufunc {
        "add" => {
            b.method(method([VString; 3], add, resolve_common));
            for types in ["TUT", "UTT", "UUT"] {
                b.promoter(pattern(types), all_strings);
            }
        }
        "multiply" => {
            let loops: [(TypeNum, LoopFn, LoopFn); 2] = [
                (Long, multiply::<i64, false>, multiply::<i64, true>),
                (ULong, multiply::<u64, false>, multiply::<u64, true>),
            ];
            for (number, text_first, number_first) in loops {
                b.method(method([VString, number, VString], text_first, resolve_common));
                b.method(method([number, VString, VString], number_first, resolve_common));
            }
            b.promoter(pattern("TiT"), text_and_integer);
            b.promoter(pattern("iTT"), text_and_integer);
        }
        "_lstrip_whitespace" | "_rstrip_whitespace" | "_strip_whitespace" => {
            b.method(method([VString; 2], strip_whitespace, resolve_common));
        }
        "_lstrip_chars" | "_rstrip_chars" | "_strip_chars" => {
            let def = method([VString; 3], strip_chars, resolve_common);
            b.method(def.flags(LoopFlags::LATE_ERRORS));
            b.promoter(pattern("TUT"), all_strings);
            b.promoter(pattern("UTT"), all_strings);
        }
        "_replace" => {
            let types = [VString, VString, VString, Long, VString];
            b.method(method(types, replace, resolve_common));
            for types in ["TUUiT", "UTUiT", "UUTiT", "TTUiT", "TUTiT", "UTTiT"] {
                b.promoter(pattern(types), string_loop);
            }
        }
        "_expandtabs" => {
            b.method(method([VString, Long, VString], expandtabs, resolve_common));
            b.promoter(pattern("TiT"), text_and_integer);
        }
        "_center" | "_ljust" | "_rjust" => {
            b.method(method([VString, Long, VString, VString], pad, resolve_common));
            for types in ["TiTT", "TiUT", "UiTT"] {
                b.promoter(pattern(types), string_loop);
            }
        }
        "_zfill" => {
            b.method(method([VString, Long, VString], zfill, resolve_common));
            b.promoter(pattern("TiT"), text_and_integer);
        }
        "_partition" | "_rpartition" => {
            b.method(method([VString; 5], partition, resolve_without_out));
        }
        "_slice" => {
            let types = [VString, Long, Long, Long, VString];
            b.method(method(types, slice, resolve_without_out));
            b.promoter(pattern("TiiiT"), string_loop);
        }
        _ => {}
    }
}

/// The element that a function for buffers writes.
///
/// # Safety
/// `write` has to write valid UTF-8, or fail.
#[inline(always)]
unsafe fn build(
    size: usize,
    operation: &str,
    write: impl FnOnce(BufferMut<'_, Utf8>) -> Result<usize>,
) -> Result<Element> {
    // SAFETY: guaranteed by the caller.
    unsafe { Element::build(size, operation, |out| write(BufferMut::new(out))) }
}

/// `add_strided_loop`
unsafe fn add(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller, and two texts one after the other
    // are a text.
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let result = match (missing.text(get(a)), missing.text(get(b))) {
                (Some(a), Some(b)) => Element::build(a.len() + b.len(), "add", |out| {
                    out[..a.len()].copy_from_slice(a.as_bytes());
                    out[a.len()..].copy_from_slice(b.as_bytes());
                    Ok(out.len())
                })?,
                _ if missing.is_nan() => Element::new(None),
                _ => bail!(Value, "Cannot add null that is not a nan-like value"),
            };
            result.store(out);
            Ok(())
        })
    }
}

/// `multiply_loop_core`
unsafe fn multiply<T: Number + TryInto<i64>, const NUMBER_FIRST: bool>(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller, and copies of a text are a text.
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let (text, number) = if NUMBER_FIRST { (b, a) } else { (a, b) };
            let result = match missing.text(get(text)) {
                Some(text) => {
                    let text = buffer(text);
                    // Only positive `uint64` numbers do not fit.
                    let factor: i64 = T::read(number).try_into().unwrap_or(i64::MAX);
                    let Some(size) = kernels::multiply_size(text, factor) else {
                        bail!(Overflow, "Overflow encountered in string multiply")
                    };
                    build(size, "multiply", |out| kernels::multiply(text, factor, out))?
                }
                None if missing.is_nan() => Element::new(None),
                None => bail!(Type, "Cannot multiply null that is not a nan-like value"),
            };
            result.store(out);
            Ok(())
        })
    }
}

fn strip_type(ctx: &LoopCtx) -> StripType {
    match ctx.ufunc.name().as_bytes()[1] {
        b'l' => StripType::Left,
        b'r' => StripType::Right,
        _ => StripType::Both,
    }
}

const STRIP_MISSING: &str = "Can only strip null values that are strings or NaN-like values";

/// `string_lrstrip_whitespace_strided_loop`
unsafe fn strip_whitespace(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (kind, name) = (strip_type(ctx), ctx.ufunc.name());
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller, and whole characters are removed.
    unsafe {
        each(args, dims, steps, |[a, out]| {
            let result = match missing.text(get(a)) {
                Some(text) => build(text.len(), name, |out| {
                    kernels::lrstrip_whitespace(buffer(text), kind, out)
                })?,
                None if missing.is_nan() => Element::new(None),
                None => bail!(Value, "{STRIP_MISSING}"),
            };
            result.store(out);
            Ok(())
        })
    }
}

/// `string_lrstrip_chars_strided_loop`
unsafe fn strip_chars(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let (kind, name) = (strip_type(ctx), ctx.ufunc.name());
    let missing = Missing::of(inputs(ctx));
    let mut late = Late::default();
    // SAFETY: as above.
    unsafe {
        each(args, dims, steps, |[a, b, out]| {
            let (text, chars) = (missing.text(get(a)), missing.text(get(b)));
            if text.is_none() || chars.is_none() {
                if !missing.is_nan() {
                    bail!(Value, "{STRIP_MISSING}");
                }
                if chars.is_none() {
                    late.set(err!(
                        Value,
                        "Cannot use a null string that is not a string as the {name} delimiter"
                    ));
                }
            }
            let result = match text {
                Some(text) => {
                    let chars = buffer(chars.unwrap_or(""));
                    build(text.len(), name, |out| {
                        kernels::lrstrip_chars(buffer(text), chars, kind, out)
                    })?
                }
                None => Element::new(None),
            };
            result.store(out);
            Ok(())
        })?;
    }
    late.finish()
}

/// `string_replace_strided_loop`
unsafe fn replace(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller. A pattern that is valid UTF-8 is
    // found at the boundaries of characters only.
    unsafe {
        each(args, dims, steps, |[text, old, new, count, out]| {
            let text = missing.text(get(text));
            let (old, new) = (missing.text(get(old)), missing.text(get(new)));
            let (Some(old), Some(new)) = (old, new) else {
                bail!(
                    Value,
                    "Null values are not supported as search patterns or replacement strings for \
                     replace"
                )
            };
            let result = match text {
                Some(text) => {
                    let (text, old, new) = (buffer(text), buffer(old), buffer(new));
                    let count = kernels::replace_count(text, old, i64::read(count));
                    let Some(size) = kernels::replace_size(text, old, new, count) else {
                        bail!(Memory, "Failed to allocate string in replace")
                    };
                    build(size, "replace", |out| kernels::replace(text, old, new, count, out))?
                }
                None if missing.is_nan() => Element::new(None),
                None => bail!(
                    Value,
                    "Only string or NaN-like null strings can be used as search strings for \
                     replace"
                ),
            };
            result.store(out);
            Ok(())
        })
    }
}

/// `string_expandtabs_strided_loop`
unsafe fn expandtabs(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller, and tabs are whole characters.
    unsafe {
        each(args, dims, steps, |[text, tabsize, out]| {
            let Some(text) = missing.text_only(get(text)) else {
                bail!(Value, "Null values are not supported arguments for expandtabs")
            };
            let (text, tabsize) = (buffer(text), i64::read(tabsize));
            let size = kernels::expandtabs_length(text, tabsize)? as usize;
            build(size, "expandtabs", |out| kernels::expandtabs(text, tabsize, out))?.store(out);
            Ok(())
        })
    }
}

/// `center_ljust_rjust_strided_loop`
unsafe fn pad(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let name = ctx.ufunc.name();
    let justify = match name {
        "_center" => Justify::Center,
        "_ljust" => Justify::Left,
        _ => Justify::Right,
    };
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller, and whole characters are added.
    unsafe {
        each(args, dims, steps, |[text, width, fill, out]| {
            let result = match (missing.text(get(text)), missing.text(get(fill))) {
                (Some(text), Some(fill)) => {
                    let (text, width) = (buffer(text), i64::read(width));
                    // C reads the end of an empty string.
                    let fill = buffer(fill).first().unwrap_or(0);
                    let Some(size) = kernels::pad_size(text, width, fill) else {
                        bail!(Overflow, "Overflow encountered in {name}")
                    };
                    build(size, name, |out| kernels::pad(text, width, fill, justify, out))?
                }
                _ if missing.is_nan() => Element::new(None),
                _ => bail!(Value, "Cannot {name} null that is not a nan-like value"),
            };
            result.store(out);
            Ok(())
        })
    }
}

/// `zfill_strided_loop`
unsafe fn zfill(ctx: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    let missing = Missing::of(inputs(ctx));
    // SAFETY: as above.
    unsafe {
        each(args, dims, steps, |[text, width, out]| {
            let result = match missing.text(get(text)) {
                Some(text) => {
                    let (text, width) = (buffer(text), i64::read(width));
                    let Some(size) = kernels::pad_size(text, width, '0' as u32) else {
                        bail!(Overflow, "Overflow encountered in zfill")
                    };
                    build(size, "zfill", |out| kernels::zfill(text, width, out))?
                }
                None if missing.is_nan() => Element::new(None),
                None => bail!(Type, "Cannot zfill null string that is not a nan-like value"),
            };
            result.store(out);
            Ok(())
        })
    }
}

/// `string_partition_strided_loop`
unsafe fn partition(
    ctx: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    let name = ctx.ufunc.name();
    let backwards = name == "_rpartition";
    let missing = Missing::of(inputs(ctx));
    // SAFETY: the operands are valid according to the caller. The outputs are new arrays.
    unsafe {
        each(args, dims, steps, |[text, sep, before, middle, after]| {
            let (text, sep) = (missing.text_only(get(text)), missing.text_only(get(sep)));
            let (Some(text), Some(sep)) = (text, sep) else {
                bail!(Value, "Null values are not supported in {name}")
            };
            if sep.is_empty() {
                bail!(Value, "empty separator");
            }
            let (bytes, sep_bytes) = (text.as_bytes(), sep.as_bytes());
            let at = match backwards {
                false => search::find(bytes, sep_bytes),
                true => search::rfind(bytes, sep_bytes),
            };
            let parts = match at {
                Some(at) => [&text[..at], sep, &text[at + sep.len()..]],
                None if backwards => ["", "", text],
                None => [text, "", ""],
            };
            for (out, part) in [before, middle, after].into_iter().zip(parts) {
                Element::new(Some(part)).store(out);
            }
            Ok(())
        })
    }
}

/// `slice_strided_loop`
unsafe fn slice(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    // SAFETY: the operands are valid according to the caller, and whole characters are copied.
    // The output is a new array.
    unsafe {
        each(args, dims, steps, |[text, start, stop, step, out]| {
            let [start, stop, step] = [start, stop, step].map(|p| i64::read(p));
            if step == 0 {
                bail!(Value, "slice step cannot be zero");
            }
            let Some(text) = get(text) else { bail!(Type, "Cannot slice null string") };
            let text = buffer(text);
            let size = kernels::slice_size(text, start, stop, step)?;
            build(size, "slice", |out| kernels::slice(text, start, stop, step, out))?.store(out);
            Ok(())
        })
    }
}
