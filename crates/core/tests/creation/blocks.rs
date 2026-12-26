//! Recorded lists as typed Rust vectors.

use rustynumpy_core::create::{IntoArray, Nested};
use rustynumpy_testkit::Value;

use crate::nested::nested;

/// Lists of one Rust type are converted at once.
pub fn blocks(value: Value) -> Nested {
    let Value::List(items) = value else { return nested(value) };
    fn all<T: IntoArray>(items: &[Value], get: impl Fn(&Value) -> Option<T>) -> Option<Nested> {
        Some(items.iter().map(get).collect::<Option<Vec<T>>>()?.into_nested())
    }
    // Lists of pairs, for blocks with two dimensions.
    fn pairs<T: IntoArray>(items: &[Value], get: impl Fn(&Value) -> Option<T>) -> Option<Nested> {
        all(items, |v| match v {
            Value::List(v) if v.len() == 2 => Some([get(&v[0])?, get(&v[1])?]),
            _ => None,
        })
    }
    fn int(v: &Value) -> Option<i64> {
        if let Value::Int(v) = v { v.try_into().ok() } else { None }
    }
    fn float(v: &Value) -> Option<f64> {
        if let Value::Float(v) = v { Some(*v) } else { None }
    }
    fn text(v: &Value) -> Option<String> {
        if let Value::Str(v) = v { v.iter().map(|&c| char::from_u32(c)).collect() } else { None }
    }
    fn boolean(v: &Value) -> Option<bool> {
        if let Value::Bool(v) = v { Some(*v) } else { None }
    }
    let block = (!items.is_empty())
        .then(|| {
            all(&items, int)
                .or_else(|| all(&items, float))
                .or_else(|| all(&items, text))
                .or_else(|| all(&items, boolean))
                .or_else(|| pairs(&items, int))
                .or_else(|| pairs(&items, float))
                .or_else(|| pairs(&items, text))
        })
        .flatten();
    block.unwrap_or_else(|| Nested::List(items.into_iter().map(blocks).collect()))
}
