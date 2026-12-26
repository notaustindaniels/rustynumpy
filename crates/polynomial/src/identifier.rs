//! `str.isidentifier`, which `_polybase.py` asks about the symbol of a series.

mod tables;

/// Is this a name that Python accepts, keywords included?
pub(crate) fn is_identifier(s: &str) -> bool {
    let within = |flips: &[u32], c: char| flips.partition_point(|&f| f <= c as u32) % 2 == 1;
    let mut chars = s.chars();
    chars.next().is_some_and(|c| within(&tables::FIRST_FLIPS, c))
        && chars.all(|c| within(&tables::LATER_FLIPS, c))
}

#[cfg(test)]
mod tests {
    use super::is_identifier;

    /// Expected values are those of `str.isidentifier` in Python 3.13.
    #[test]
    fn identifiers() {
        for good in ["x", "_", "x1", "lambda", "θ", "变量", "a\u{301}", "ℵ", "_0", "x\u{b7}"] {
            assert!(is_identifier(good), "{good:?}");
        }
        for bad in ["", "1x", " x", "x ", "x-y", "\u{301}a", "²", "x²", "\u{b7}", "🙂", "x\0"] {
            assert!(!is_identifier(bad), "{bad:?}");
        }
    }
}
