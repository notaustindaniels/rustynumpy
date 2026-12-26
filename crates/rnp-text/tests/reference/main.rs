//! Compares the ufunc loops, the string storage, the substring search and the
//! text parsers with results of NumPy.
//!
//! The expected values are in `tests/data`.  `tests/gen_fixtures.py`, which
//! describes the format of the files, generated them.

mod fixtures;
mod search;
mod strings;
mod text;
mod vstrings;
