//! `join`, and the functions whose results are lists: `split`, `rsplit`, `splitlines`.

use num_traits::ToPrimitive;

use crate::array::NdArray;
use crate::dtype::{DType, TypeNum};
use crate::error::Result;
use crate::object::{MethodCall, ObjectRef, runtime};
use crate::scalar::Scalar;
use crate::strings::buffer::is_ascii_space;
use crate::strings::fixed::StringArg;
use crate::strings::fixed::method::{object_at, text_object};
use crate::strings::fixed::text::{
    Calls, Text, as_index, check_strings, convert, raw_bytes, scalar_at, text_at, to_array, truth,
    type_name,
};
use crate::strings::search::{self, Unit};
use crate::strings::unicode;
use crate::{bail, err};

/// Put each string of `sep` between the characters of the string in `seq`.
///
/// ```
/// use rustynumpy_core::strings::chararray as char;
/// let text = char::join("-", "abc")?;
/// assert_eq!(text.to_scalar()?.as_text().unwrap(), "a-b-c");
/// # Ok::<(), rustynumpy_core::Error>(())
/// ```
pub fn join(sep: impl Into<StringArg>, seq: impl Into<StringArg>) -> Result<NdArray> {
    let (sep, seq) = (sep.into().array()?, seq.into().array()?);
    check_strings(&sep, "join")?;
    let calls = Calls::new(&sep, std::slice::from_ref(&seq))?;
    let seq = &calls.args[0];
    if seq.dtype().num() == TypeNum::Object && calls.size > 0 {
        for i in 0..calls.size {
            let sep = text_object(text_at(&calls.a, i, "join")?)?;
            call(&sep, "join", &[&object_at(seq, i)])?;
        }
        // NumPy cannot store the strings: there is no string dtype to follow.
        return convert(seq, 1, seq.dtype());
    }
    let texts = calls.collect(|i| {
        let sep = text_at(&calls.a, i, "join")?;
        let item = scalar_at(seq, i)?;
        let what = match sep {
            Text::Str(_) => "str instance",
            Text::Bytes(_) => "a bytes-like object",
        };
        let wrong = |found: &str| err!(Type, "sequence item 0: expected {what}, {found} found");
        match (sep, item) {
            (Text::Str(sep), Scalar::Str(s)) => Ok(Text::Str(joined(&sep, s))),
            (Text::Str(sep), Scalar::VString(Some(s))) => {
                Ok(Text::Str(joined(&sep, s.chars().map(u32::from))))
            }
            (Text::Bytes(sep), Scalar::Str(s)) if s.is_empty() => Ok(Text::Bytes(sep[..0].into())),
            (Text::Bytes(sep), Scalar::VString(Some(s))) if s.is_empty() => {
                Ok(Text::Bytes(sep[..0].into()))
            }
            (Text::Bytes(_), Scalar::Str(_) | Scalar::VString(Some(_))) => Err(wrong("str")),
            (Text::Str(_), Scalar::Bytes(b)) if b.is_empty() => Ok(Text::Str(Vec::new())),
            (Text::Bytes(_), Scalar::Bytes(b)) if b.is_empty() => Ok(Text::Bytes(Vec::new())),
            (_, Scalar::Bytes(_)) => Err(wrong("int")),
            _ => bail!(Type, "can only join an iterable"),
        }
    })?;
    to_array(&calls.shape, &texts, seq.dtype())
}

fn joined(sep: &[u32], items: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut out = Vec::new();
    for (i, item) in items.into_iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(sep);
        }
        out.push(item);
    }
    out
}

/// Options of [`split_with`] and [`rsplit_with`].
#[derive(Clone, Debug, Default)]
pub struct SplitOpts {
    /// The strings to split at. By default, any amount of whitespace separates two words.
    pub sep: Option<StringArg>,
    /// Integers: the largest number of splits. Negative ones stand for no limit, the default.
    pub maxsplit: Option<StringArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// The words of each string: an array of dtype `object` that contains lists of strings.
pub fn split(a: impl Into<StringArg>) -> Result<NdArray> {
    split_with(a, &SplitOpts::default())
}

/// The parts of each string between separators, as an array of lists of strings.
pub fn split_with(a: impl Into<StringArg>, opts: &SplitOpts) -> Result<NdArray> {
    split_all(a.into(), opts, "split", false)
}

/// [`split()`] from the right, which makes a difference only with `maxsplit`.
pub fn rsplit(a: impl Into<StringArg>) -> Result<NdArray> {
    rsplit_with(a, &SplitOpts::default())
}

/// [`split_with`] from the right: with `maxsplit`, the last parts are split off.
pub fn rsplit_with(a: impl Into<StringArg>, opts: &SplitOpts) -> Result<NdArray> {
    split_all(a.into(), opts, "rsplit", true)
}

fn split_all(a: StringArg, opts: &SplitOpts, method: &str, from_right: bool) -> Result<NdArray> {
    let a = a.array()?;
    check_strings(&a, method)?;
    // Python's `None` takes part in broadcasting, too.
    let none = || Ok(NdArray::from_elem(false));
    let mut args = vec![opts.sep.as_ref().map_or_else(none, StringArg::array)?];
    if let Some(maxsplit) = &opts.maxsplit {
        args.push(maxsplit.array()?);
    }
    let calls = Calls::new(&a, &args)?;
    let sep = opts.sep.as_ref().map(|_| &calls.args[0]);
    let maxsplit = calls.args.get(1);
    lists(&calls, |i| {
        let text = text_at(&calls.a, i, method)?;
        let is_object = |a: Option<&NdArray>| a.is_some_and(|a| a.dtype().num() == TypeNum::Object);
        if is_object(sep) || is_object(maxsplit) {
            let mut args = vec![match sep {
                Some(sep) => element_object(sep, i)?,
                None => ObjectRef::NONE,
            }];
            args.extend(maxsplit.map(|a| element_object(a, i)).transpose()?);
            return call(&text_object(text)?, method, &args.iter().collect::<Vec<_>>());
        }
        let max = match maxsplit {
            Some(max) => split_limit(&scalar_at(max, i)?)?,
            None => usize::MAX,
        };
        let sep = sep.map(|sep| scalar_at(sep, i)).transpose()?;
        list(match text {
            Text::Str(text) => {
                let parts = match sep {
                    None => words(&text, unicode::is_space, max, from_right),
                    Some(Scalar::Str(sep)) => split_at(&text, &sep, max, from_right)?,
                    Some(Scalar::VString(Some(sep))) => {
                        let sep: Vec<u32> = sep.chars().map(u32::from).collect();
                        split_at(&text, &sep, max, from_right)?
                    }
                    Some(sep) => bail!(Type, "must be str or None, not {}", type_name(&sep)),
                };
                parts.into_iter().map(|part| Text::Str(part.to_vec())).collect()
            }
            Text::Bytes(text) => {
                let parts = match sep {
                    None => words(&text, |c| is_ascii_space(c as u32), max, from_right),
                    Some(sep) => match raw_bytes(&sep) {
                        Some(sep) => split_at(&text, &sep, max, from_right)?,
                        None => bail!(
                            Type,
                            "a bytes-like object is required, not '{}'",
                            type_name(&sep)
                        ),
                    },
                };
                parts.into_iter().map(|part| Text::Bytes(part.to_vec())).collect()
            }
        })
    })
}

/// `maxsplit` as a number of splits.
fn split_limit(value: &Scalar) -> Result<usize> {
    let Some(value) = as_index(value) else {
        bail!(Type, "'{}' object cannot be interpreted as an integer", type_name(value));
    };
    match value.to_isize() {
        Some(max) => Ok(usize::try_from(max).unwrap_or(usize::MAX)),
        None => bail!(Overflow, "Python int too large to convert to C ssize_t"),
    }
}

/// Runs of characters between whitespace. What is left after `max` splits is one more part, from
/// which whitespace is only removed on the side of the splits.
fn words<T: Copy>(
    text: &[T],
    is_space: impl Fn(T) -> bool,
    max: usize,
    from_right: bool,
) -> Vec<&[T]> {
    let mut parts = Vec::new();
    let mut rest = text;
    if from_right {
        while let Some(end) = rest.iter().rposition(|&c| !is_space(c)) {
            rest = &rest[..=end];
            if parts.len() == max {
                parts.push(rest);
                break;
            }
            let start = rest.iter().rposition(|&c| is_space(c)).map_or(0, |i| i + 1);
            parts.push(&rest[start..]);
            rest = &rest[..start];
        }
        parts.reverse();
        return parts;
    }
    while let Some(start) = rest.iter().position(|&c| !is_space(c)) {
        rest = &rest[start..];
        if parts.len() == max {
            parts.push(rest);
            break;
        }
        let end = rest.iter().position(|&c| is_space(c)).unwrap_or(rest.len());
        parts.push(&rest[..end]);
        rest = &rest[end..];
    }
    parts
}

fn split_at<'a, T: Unit>(
    text: &'a [T],
    sep: &[T],
    max: usize,
    from_right: bool,
) -> Result<Vec<&'a [T]>> {
    let n = sep.len();
    if n == 0 {
        bail!(Value, "empty separator");
    }
    let mut parts = Vec::new();
    let mut rest = text;
    while parts.len() < max {
        let found = if from_right { search::rfind(rest, sep) } else { search::find(rest, sep) };
        let Some(at) = found else { break };
        let (before, after) = (&rest[..at], &rest[at + n..]);
        let (part, left) = if from_right { (after, before) } else { (before, after) };
        parts.push(part);
        rest = left;
    }
    parts.push(rest);
    if from_right {
        parts.reverse();
    }
    Ok(parts)
}

/// Options of [`splitlines_with`].
#[derive(Clone, Debug, Default)]
pub struct SplitlinesOpts {
    /// Do the lines keep the characters that end them? An array has an answer for each string.
    pub keepends: Option<StringArg>,
    #[doc(hidden)]
    pub __more: (),
}

/// The lines of each string: an array of dtype `object` that contains lists of strings.
pub fn splitlines(a: impl Into<StringArg>) -> Result<NdArray> {
    splitlines_with(a, &SplitlinesOpts::default())
}

/// [`splitlines`] that can keep the ends of the lines.
pub fn splitlines_with(a: impl Into<StringArg>, opts: &SplitlinesOpts) -> Result<NdArray> {
    let a = a.into().array()?;
    check_strings(&a, "splitlines")?;
    let args = opts.keepends.iter().map(StringArg::array).collect::<Result<Vec<_>>>()?;
    let calls = Calls::new(&a, &args)?;
    lists(&calls, |i| {
        let text = text_at(&calls.a, i, "splitlines")?;
        let keep = match calls.args.first() {
            Some(keep) => truth(&scalar_at(keep, i)?)?,
            None => false,
        };
        list(match text {
            Text::Str(text) => {
                let ends = |c| matches!(c, 0x0a..=0x0d | 0x1c..=0x1e | 0x85 | 0x2028 | 0x2029);
                lines(&text, ends, keep).map(|line| Text::Str(line.to_vec())).collect()
            }
            Text::Bytes(text) => {
                let ends = |c| c == 0x0a || c == 0x0d;
                lines(&text, ends, keep).map(|line| Text::Bytes(line.to_vec())).collect()
            }
        })
    })
}

fn lines<T: Copy + Into<u32>>(
    mut text: &[T],
    ends_line: impl Fn(u32) -> bool,
    keep: bool,
) -> impl Iterator<Item = &[T]> {
    std::iter::from_fn(move || {
        if text.is_empty() {
            return None;
        }
        let end = text.iter().position(|&c| ends_line(c.into())).unwrap_or(text.len());
        let is = |i: usize, c: u8| text.get(i).is_some_and(|&d| d.into() == c as u32);
        let next = match () {
            () if end == text.len() => end,
            () if is(end, b'\r') && is(end + 1, b'\n') => end + 2,
            () => end + 1,
        };
        let line = &text[..if keep { next } else { end }];
        text = &text[next..];
        Some(line)
    })
}

/// A Python list of strings.
fn list(items: Vec<Text>) -> Result<ObjectRef> {
    let items = items.into_iter().map(text_object).collect::<Result<_>>()?;
    runtime().sequence(items, false)
}

/// Array of what `f` returns for every string.
fn lists(calls: &Calls, mut f: impl FnMut(usize) -> Result<ObjectRef>) -> Result<NdArray> {
    let out = NdArray::zeros(&calls.shape[..], DType::OBJECT)?;
    for i in 0..calls.size {
        // SAFETY: an element of a new array of objects.
        unsafe { f(i)?.store(out.ptr_flat(i)) };
    }
    Ok(out)
}

fn element_object(a: &NdArray, i: usize) -> Result<ObjectRef> {
    match a.dtype().num() {
        TypeNum::Object => Ok(object_at(a, i)),
        _ => runtime().from_scalar(&scalar_at(a, i)?),
    }
}

fn call(object: &ObjectRef, method: &str, args: &[&ObjectRef]) -> Result<ObjectRef> {
    match runtime().call_method(object, method, args)? {
        MethodCall::Returned(value) => Ok(value),
        _ => {
            let name = runtime().type_name(object);
            bail!(Attribute, "'{name}' object has no attribute '{method}'")
        }
    }
}
