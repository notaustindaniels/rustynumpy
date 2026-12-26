//! The docstrings of the functions and types in `random/*.pyx`, and the lines they are defined at.
//!
//! The files under `docs/` are written by `tools/python/random_docs.py`.

use std::ffi::{CStr, CString};

use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::runtime::Object;

/// The docstrings of one module.
#[derive(Clone, Copy)]
pub struct Docs(&'static str);

pub static BIT_GENERATOR: Docs = Docs(include_str!("docs/bit_generator.txt"));
pub static MT19937: Docs = Docs(include_str!("docs/mt19937.txt"));
pub static PCG64: Docs = Docs(include_str!("docs/pcg64.txt"));
pub static PHILOX: Docs = Docs(include_str!("docs/philox.txt"));
pub static SFC64: Docs = Docs(include_str!("docs/sfc64.txt"));
pub static GENERATOR: Docs = Docs(include_str!("docs/generator.txt"));
pub static MTRAND: Docs = Docs(include_str!("docs/mtrand.txt"));

/// What starts a section, after a line break.
const MARK: &str = "@@@";

impl Docs {
    /// Name, line in the .pyx file and docstring of everything in the module.
    fn sections(self) -> impl Iterator<Item = (&'static str, u32, Option<&'static str>)> {
        let mut rest = self.0;
        std::iter::from_fn(move || {
            let (head, after) = rest.strip_prefix(MARK)?.split_once('\n')?;
            let mut head = head.split_whitespace();
            let (name, line) = (head.next()?, head.next()?.parse().ok()?);
            if head.next().is_some() {
                rest = after;
                return Some((name, line, None));
            }
            let end = after.find("\n@@@")?;
            rest = &after[end + 1..];
            Some((name, line, Some(&after[..end])))
        })
    }

    /// Line and docstring of the function `name`, which includes the name of its class.
    pub fn find(self, name: &str) -> (u32, Option<&'static str>) {
        match self.sections().find(|(found, ..)| *found == name) {
            Some((_, line, doc)) => (line, doc),
            None => (0, None),
        }
    }

    /// The docstring of a type or property, for the C structure that describes it. Types are made
    /// once per process, so the memory is not given back.
    pub fn text(self, name: &str) -> &'static CStr {
        let doc = self.find(name).1.unwrap_or_default();
        Box::leak(CString::new(doc).unwrap_or_default().into_boxed_c_str())
    }

    /// `__test__`: the docstrings with examples, for the module `doctest`.
    pub fn tests(self, py: Python<'_>) -> PyResult<Object<'_>> {
        let tests = PyDict::new(py);
        for (name, line, doc) in self.sections() {
            if let Some(doc) = doc.filter(|doc| line > 0 && doc.contains(">>>")) {
                // Cython puts a signature in front of this one, but not in the dictionary.
                let doc = doc.strip_prefix("default_rng(seed=None)\n\n").unwrap_or(doc);
                tests.set_item(format!("{name} (line {line})"), doc)?;
            }
        }
        Ok(tests.into_any())
    }
}
