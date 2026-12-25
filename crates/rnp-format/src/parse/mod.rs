//! Number parsing with NumPy's rules.
//!
//! NumPy reads numbers from text in several places, and each has rules of its own:
//!
//! * [`numpyos`]: the C level primitives of `numpy/_core/src/common/numpyos.c`,
//!   which parse a prefix of the input and report where they stopped,
//! * [`fromstring`]: the text mode of `np.fromstring` and `np.fromfile`
//!   (`multiarray/arraytypes.c.src` and `multiarray/ctors.c`),
//! * [`python`]: Python's `int()`, `float()` and `complex()`, which string arrays
//!   are cast to numbers with,
//! * [`textreading`]: the fields of `np.loadtxt` (`multiarray/textreading`).
//!
//! Text is passed as slices.  The C code works on NUL terminated strings, whose end
//! acts like a NUL character; the end of a slice is treated the same.

pub mod fromstring;
pub mod numpyos;
pub mod python;
pub mod textreading;

/// The byte at `index`, or NUL behind the end of the text.
#[inline]
fn at(text: &[u8], index: usize) -> u8 {
    text.get(index).copied().unwrap_or(0)
}

/// `isspace` in the C locale, `Py_ISSPACE` and `NumPyOS_ascii_isspace`.
#[inline]
fn is_space(ch: u8) -> bool {
    matches!(ch, b'\t'..=b'\r' | b' ')
}

/// The number of whitespace characters at `text[start..]`.
#[inline]
fn count_spaces(text: &[u8], start: usize) -> usize {
    text[start..].iter().take_while(|&&ch| is_space(ch)).count()
}
