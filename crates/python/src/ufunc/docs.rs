//! The docstrings of NumPy's ufuncs (`_core/code_generators/ufunc_docstrings.py`,
//! `add_newdoc_ufunc` in `_core/src/umath/umathmodule.c`).
//!
//! NumPy compiles them into the module, so they are not part of the Python files that are taken
//! over. `docs.txt` is written by `tools/python/ufunc_docs.py`.

use rustynumpy_core::ufunc::UFunc;

/// Each docstring stands between two lines that start with the character `U+001E` and end with the
/// name of the ufunc.
static DOCS: &str = include_str!("docs.txt");

/// The docstring of a ufunc of the table, without the line with the arguments.
pub(super) fn find(ufunc: &UFunc) -> Option<&'static str> {
    let start = format!("\u{1e}{}\n", ufunc.name());
    let doc = &DOCS[DOCS.find(&start)? + start.len()..];
    Some(&doc[..doc.find('\u{1e}')? - 1])
}

#[cfg(test)]
mod tests {
    use rustynumpy_core::ufunc::table;

    #[test]
    fn every_ufunc_has_a_docstring() {
        for ufunc in table::ALL {
            assert!(super::find(ufunc).is_some(), "{}", ufunc.name());
        }
        assert!(super::find(&table::LOG).unwrap().starts_with("Natural logarithm, element-wise."));
        assert!(super::find(&table::LOG).unwrap().ends_with("-inf])"));
    }
}
