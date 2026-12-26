//! `pprint.pprint` with a width of 80 (`pprint.py` of Python 3.13), for `print_assert_equal`.

use rustynumpy_core::Result;
use rustynumpy_core::object::CmpOp;
use rustynumpy_core::operand::WeakScalar;
use rustynumpy_core::pytext::repr_bytes;

use super::item::Item;
use super::text::{is_space, len, quoted, split_lines};

const WIDTH: isize = 80;

/// The text that `pprint.pprint(item)` prints, with the line end.
pub(super) fn pretty(item: &Item) -> Result<String> {
    let mut text = String::new();
    write(item, &mut text, 0, 0, 0)?;
    text.push('\n');
    Ok(text)
}

/// Writes the item at column `indent`. `allowance` characters must fit behind it.
fn write(
    item: &Item,
    out: &mut String,
    indent: isize,
    allowance: isize,
    level: usize,
) -> Result<()> {
    let repr = sorted(item)?.repr()?;
    if len(&repr) as isize <= WIDTH - indent - allowance {
        out.push_str(&repr);
        return Ok(());
    }
    let level = level + 1;
    match item {
        Item::Dict(entries) => {
            out.push('{');
            let entries = in_order(entries)?;
            let last = entries.len() - 1;
            for (i, (key, value)) in entries.iter().enumerate() {
                let key = sorted(key)?.repr()?;
                out.push_str(&key);
                out.push_str(": ");
                let allowance = if i == last { allowance + 1 } else { 1 };
                write(value, out, indent + 1 + len(&key) as isize + 2, allowance, level)?;
                if i != last {
                    new_line(out, ",", indent + 1);
                }
            }
            out.push('}');
        }
        Item::List(items) => {
            out.push('[');
            write_items(items, out, indent, allowance + 1, level)?;
            out.push(']');
        }
        Item::Tuple(items) => {
            let end = if items.len() == 1 { ",)" } else { ")" };
            out.push('(');
            write_items(items, out, indent, allowance + end.len() as isize, level)?;
            out.push_str(end);
        }
        Item::Str(s) => write_str(s, out, indent, allowance, level),
        Item::Bytes(s) => write_bytes(s, out, indent, allowance, level),
        _ => out.push_str(&repr),
    }
    Ok(())
}

fn new_line(out: &mut String, end: &str, indent: isize) {
    out.push_str(end);
    out.push('\n');
    out.extend(std::iter::repeat_n(' ', indent as usize));
}

fn write_items(
    items: &[Item],
    out: &mut String,
    indent: isize,
    allowance: isize,
    level: usize,
) -> Result<()> {
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            new_line(out, ",", indent + 1);
        }
        let allowance = if i + 1 == items.len() { allowance } else { 1 };
        write(item, out, indent + 1, allowance, level)?;
    }
    Ok(())
}

/// A long string as several literals, which break at white space.
fn write_str(s: &str, out: &mut String, mut indent: isize, mut allowance: isize, level: usize) {
    let mut chunks = Vec::new();
    let lines = split_lines(s, true);
    if level == 1 {
        indent += 1;
        allowance += 1;
    }
    let width = WIDTH - indent;
    let mut repr = String::new();
    for (i, line) in lines.iter().enumerate() {
        let is_last = i + 1 == lines.len();
        repr = quoted(line);
        if len(&repr) as isize <= if is_last { width - allowance } else { width } {
            chunks.push(repr.clone());
            continue;
        }
        let words = words(line);
        let mut current = String::new();
        for (j, word) in words.iter().enumerate() {
            let is_last = is_last && j + 1 == words.len();
            let candidate = format!("{current}{word}");
            let width = if is_last { width - allowance } else { width };
            if len(&quoted(&candidate)) as isize > width {
                if !current.is_empty() {
                    chunks.push(quoted(&current));
                }
                current = (*word).to_owned();
            } else {
                current = candidate;
            }
        }
        if !current.is_empty() {
            chunks.push(quoted(&current));
        }
    }
    if chunks.len() == 1 {
        out.push_str(&repr);
        return;
    }
    if level == 1 {
        out.push('(');
    }
    for (i, chunk) in chunks.iter().enumerate() {
        if i > 0 {
            new_line(out, "", indent);
        }
        out.push_str(chunk);
    }
    if level == 1 {
        out.push(')');
    }
}

/// `re.findall(r'\S*\s*', line)` without the empty match at the end
fn words(line: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start = 0;
    let mut after_space = false;
    for (at, c) in line.char_indices() {
        if is_space(c) {
            after_space = true;
        } else if after_space {
            words.push(&line[start..at]);
            start = at;
            after_space = false;
        }
    }
    if start < line.len() {
        words.push(&line[start..]);
    }
    words
}

/// Long `bytes` as several literals, which break after a multiple of four bytes.
fn write_bytes(s: &[u8], out: &mut String, mut indent: isize, mut allowance: isize, level: usize) {
    if s.len() <= 4 {
        out.push_str(&repr_bytes(s));
        return;
    }
    if level == 1 {
        indent += 1;
        allowance += 1;
        out.push('(');
    }
    let mut width = WIDTH - indent;
    let mut current: &[u8] = &[];
    let mut is_first = true;
    let mut write = |chunk: &[u8]| {
        if !is_first {
            new_line(out, "", indent);
        }
        is_first = false;
        out.push_str(&repr_bytes(chunk));
    };
    let mut start = 0;
    for at in (0..s.len()).step_by(4) {
        if at == s.len() / 4 * 4 {
            width -= allowance;
        }
        let end = (at + 4).min(s.len());
        if repr_bytes(&s[start..end]).len() as isize > width {
            if !current.is_empty() {
                write(current);
            }
            start = at;
        }
        current = &s[start..end];
    }
    if !current.is_empty() {
        write(current);
    }
    if level == 1 {
        out.push(')');
    }
}

/// The item with sorted dicts, except for those in objects of other types.
fn sorted(item: &Item) -> Result<Item> {
    let all = |v: &[Item]| v.iter().map(sorted).collect::<Result<_>>();
    Ok(match item {
        Item::List(v) => Item::List(all(v)?),
        Item::Tuple(v) => Item::Tuple(all(v)?),
        Item::Dict(v) => {
            let entries = in_order(v)?;
            let entries = entries.into_iter().map(|(k, v)| Ok((sorted(k)?, sorted(v)?)));
            Item::Dict(entries.collect::<Result<_>>()?)
        }
        item => item.clone(),
    })
}

/// The entries of a dict sorted by their keys. Keys that Python cannot compare are sorted by
/// their types.
fn in_order(entries: &[(Item, Item)]) -> Result<Vec<(&Item, &Item)>> {
    // Such an order may be inconsistent, which the sort of the standard library does not allow.
    let mut result: Vec<(&Item, &Item)> = Vec::with_capacity(entries.len());
    for (key, value) in entries {
        let (mut low, mut high) = (0, result.len());
        while low < high {
            let middle = (low + high) / 2;
            let other = result[middle].0;
            let is_less = match less(key, other)? {
                Some(is_less) => is_less,
                None => key.type_repr() < other.type_repr(),
            };
            if is_less {
                high = middle;
            } else {
                low = middle + 1;
            }
        }
        result.insert(low, (key, value));
    }
    Ok(result)
}

/// The nearest floating point number; an error for integers beyond all of them.
fn to_float(v: &WeakScalar) -> Result<f64> {
    match v {
        WeakScalar::Int(v) => v.to_f64(),
        WeakScalar::Float(v) => Ok(*v),
        WeakScalar::Complex(v) => Ok(v.re),
    }
}

/// `a < b`; `None` if that is a `TypeError`.
fn less(a: &Item, b: &Item) -> Result<Option<bool>> {
    use WeakScalar::{Complex, Int};
    Ok(match (a, b) {
        (Item::Str(a), Item::Str(b)) => Some(a < b),
        (Item::Bytes(a), Item::Bytes(b)) => Some(a < b),
        (Item::Tuple(a), Item::Tuple(b)) | (Item::List(a), Item::List(b)) => {
            for (a, b) in a.iter().zip(b) {
                if !a.equals(b)? {
                    return less(a, b);
                }
            }
            Some(a.len() < b.len())
        }
        _ => match (a.number(), b.number()) {
            (Some(Complex(_)), _) | (_, Some(Complex(_))) => None,
            (Some(Int(a)), Some(Int(b))) => Some(match (a.as_i64(), b.as_i64()) {
                (Some(a), Some(b)) => a < b,
                _ => a.to_bigint() < b.to_bigint(),
            }),
            (Some(a), Some(b)) => match (to_float(&a), to_float(&b)) {
                (Ok(a), Ok(b)) => Some(a < b),
                // Beyond all floating point numbers
                (Err(_), _) => Some(matches!(a, Int(a) if a.is_negative())),
                (_, Err(_)) => Some(matches!(b, Int(b) if !b.is_negative())),
            },
            _ => match (a.operand(), b.operand()) {
                (Some(a), Some(b)) => match a.to_array()?.rich_compare(&b, CmpOp::Lt) {
                    Ok(result) => Some(result.item()?),
                    Err(e) if e.is_type_error() => None,
                    Err(e) => return Err(e),
                },
                _ => None,
            },
        },
    })
}
