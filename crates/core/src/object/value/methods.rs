//! The methods of `str` and `bytes` that `numpy.char` calls for operands that are objects
//! (`Objects/unicodeobject.c`, `Objects/bytesobject.c` and `Objects/stringlib` of CPython 3.13).

use super::{Value, arrays, ops};
use crate::error::Result;
use crate::strings::buffer::is_ascii_space;
use crate::strings::unicode;
use crate::{bail, err};

/// `text.name(*args)`, or `None` if `text` is no `str` or `bytes` or there is no such method here.
pub(super) fn call(object: &Value, name: &str, args: &[&Value]) -> Result<Option<Value>> {
    let text = object.without_text_type();
    let from_right = name == "rsplit";
    Ok(match (name, &*text, text.code_points()) {
        ("split" | "rsplit", _, Some(chars)) => {
            let (sep, max) = split_args(name, args)?;
            let parts = match sep {
                None => words(&chars, unicode::is_space, max, from_right),
                Some(sep) => match sep.without_text_type().code_points() {
                    // Python sees at once that there is nothing to find, and returns the operand
                    // itself, which could be a `np.str_`.
                    Some(sep) if chars.len() < sep.len() || width(&chars) < width(&sep) => {
                        return Ok(Some(Value::List(vec![object.clone()])));
                    }
                    Some(sep) => split_at(&chars, &sep, max, from_right)?,
                    None => bail!(Type, "must be str or None, not {}", sep.type_name()),
                },
            };
            Some(Value::List(parts.into_iter().map(Value::text).collect()))
        }
        ("split" | "rsplit", Value::Bytes(bytes), _) => {
            let (sep, max) = split_args(name, args)?;
            let parts = match sep {
                None => words(bytes, |c| is_ascii_space(c.into()), max, from_right),
                Some(sep) => split_at(bytes, &bytes_like(sep)?, max, from_right)?,
            };
            Some(Value::List(parts.into_iter().map(|part| Value::Bytes(part.to_vec())).collect()))
        }
        ("join", _, Some(sep)) => {
            let items = join_items(object, args)?;
            let mut out = Vec::new();
            for (i, item) in items.iter().enumerate() {
                let Some(chars) = item.without_text_type().code_points() else {
                    let found = item.type_name();
                    bail!(Type, "sequence item {i}: expected str instance, {found} found");
                };
                if i > 0 {
                    out.extend_from_slice(&sep);
                }
                out.extend(chars);
            }
            Some(Value::text(&out))
        }
        ("join", Value::Bytes(sep), _) => {
            let items = join_items(object, args)?;
            let mut out = Vec::new();
            for (i, item) in items.iter().enumerate() {
                let Some(bytes) = arrays::buffer(item)? else {
                    let found = item.type_name();
                    bail!(Type, "sequence item {i}: expected a bytes-like object, {found} found");
                };
                if i > 0 {
                    out.extend_from_slice(sep);
                }
                out.extend(bytes);
            }
            Some(Value::Bytes(out))
        }
        _ => None,
    })
}

/// Bytes that Python needs for each character of the text.
fn width(text: &[u32]) -> usize {
    match text.iter().max() {
        Some(0x1_0000..) => 4,
        Some(0x100..) => 2,
        _ => 1,
    }
}

fn bytes_like(v: &Value) -> Result<Vec<u8>> {
    let error = || err!(Type, "a bytes-like object is required, not '{}'", v.type_name());
    arrays::buffer(v)?.ok_or_else(error)
}

/// The separator, unless it is `None`, and the largest number of splits.
fn split_args<'a>(name: &str, args: &[&'a Value]) -> Result<(Option<&'a Value>, usize)> {
    if args.len() > 2 {
        bail!(Type, "{name}() takes at most 2 arguments ({} given)", args.len());
    }
    let max = match args.get(1) {
        None => usize::MAX,
        Some(max) => match ops::index(max)? {
            None if matches!(max, Value::Array(_)) => {
                bail!(Type, "only integer scalar arrays can be converted to a scalar index")
            }
            None => {
                let found = max.type_name();
                bail!(Type, "'{found}' object cannot be interpreted as an integer")
            }
            Some(max) => match max.as_i64() {
                // Negative numbers stand for no limit.
                Some(max) => usize::try_from(max).unwrap_or(usize::MAX),
                None => bail!(Overflow, "Python int too large to convert to C ssize_t"),
            },
        },
    };
    Ok((args.first().copied().filter(|sep| !matches!(sep, Value::None)), max))
}

/// What the only argument of `join` iterates over.
fn join_items(sep: &Value, args: &[&Value]) -> Result<Vec<Value>> {
    let [items] = args else {
        let type_name = sep.type_name();
        let type_name = type_name.rsplit('.').next().unwrap_or_default();
        bail!(Type, "{type_name}.join() takes exactly one argument ({} given)", args.len());
    };
    let text = items.without_text_type();
    if let Some(chars) = text.code_points() {
        return Ok(chars.iter().map(|&c| Value::text(&[c])).collect());
    }
    Ok(match &*text {
        Value::Bytes(v) => v.iter().map(|&c| Value::Int(i64::from(c).into())).collect(),
        Value::Tuple(v) | Value::List(v) => v.clone(),
        v => match arrays::items(v)? {
            Some(items) => items,
            None => bail!(Type, "can only join an iterable"),
        },
    })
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
    loop {
        let start = rest.iter().position(|&c| !is_space(c));
        let end = rest.iter().rposition(|&c| !is_space(c));
        let (Some(start), Some(end)) = (start, end) else { break };
        rest = if from_right { &rest[..=end] } else { &rest[start..] };
        if parts.len() == max {
            parts.push(rest);
            break;
        }
        let (part, left) = if from_right {
            let start = rest.iter().rposition(|&c| is_space(c)).map_or(0, |i| i + 1);
            (&rest[start..], &rest[..start])
        } else {
            rest.split_at(rest.iter().position(|&c| is_space(c)).unwrap_or(rest.len()))
        };
        parts.push(part);
        rest = left;
    }
    if from_right {
        parts.reverse();
    }
    parts
}

fn split_at<'a, T: PartialEq>(
    text: &'a [T],
    sep: &[T],
    max: usize,
    from_right: bool,
) -> Result<Vec<&'a [T]>> {
    if sep.is_empty() {
        bail!(Value, "empty separator");
    }
    let mut parts = Vec::new();
    let mut rest = text;
    while parts.len() < max {
        let mut windows = rest.windows(sep.len());
        let found = match from_right {
            true => windows.rposition(|window| window == sep),
            false => windows.position(|window| window == sep),
        };
        let Some(at) = found else { break };
        let (before, after) = (&rest[..at], &rest[at + sep.len()..]);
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
