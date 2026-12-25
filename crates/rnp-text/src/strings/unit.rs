//! The code units of NumPy's fixed-width string dtypes and their character
//! classes (`codepoint_is*` in `_core/src/umath/string_buffer.h`).

use crate::unicode;

mod sealed {
    pub trait Sealed {}
    impl Sealed for u8 {}
    impl Sealed for u32 {}
}

/// One element of a fixed-width string: `u8` for `S` (and unstructured void),
/// `u32` for `U` in native byte order.
///
/// The character classes are ASCII only for `u8`, as for Python's `bytes`, and
/// follow CPython's Unicode database for `u32`.
pub trait CodeUnit:
    Copy + Eq + Ord + Default + std::fmt::Debug + Send + Sync + sealed::Sealed + 'static
{
    /// The padding character.
    const NUL: Self;

    /// Converts an ASCII character.
    fn from_ascii(c: u8) -> Self;
    /// Converts a character code, keeping only the low bits for `u8`.
    fn from_code(c: u32) -> Self;
    /// Numeric value of the character.
    fn to_u32(self) -> u32;

    /// Alphabetic character.
    fn is_alpha(self) -> bool;
    /// Decimal character.  Not available for `S` in NumPy; ASCII digits here.
    fn is_decimal(self) -> bool;
    /// Digit.
    fn is_digit(self) -> bool;
    /// Numeric character.  Not available for `S` in NumPy; ASCII digits here.
    fn is_numeric(self) -> bool;
    /// Alphanumeric character.
    fn is_alnum(self) -> bool;
    /// Whitespace.
    fn is_space(self) -> bool;
    /// Lower case character.
    fn is_lower(self) -> bool;
    /// Upper case character.
    fn is_upper(self) -> bool;
    /// Title case character; always false for `S`.
    fn is_title(self) -> bool;
}

/// `NumPyOS_ascii_isspace`.
#[inline]
pub(crate) fn is_ascii_space(c: u32) -> bool {
    matches!(c, 0x20 | 0x09..=0x0D)
}

impl CodeUnit for u8 {
    const NUL: Self = 0;

    #[inline]
    fn from_ascii(c: u8) -> Self {
        c
    }
    #[inline]
    fn from_code(c: u32) -> Self {
        c as u8
    }
    #[inline]
    fn to_u32(self) -> u32 {
        u32::from(self)
    }
    #[inline]
    fn is_alpha(self) -> bool {
        self.is_ascii_alphabetic()
    }
    #[inline]
    fn is_decimal(self) -> bool {
        self.is_ascii_digit()
    }
    #[inline]
    fn is_digit(self) -> bool {
        self.is_ascii_digit()
    }
    #[inline]
    fn is_numeric(self) -> bool {
        self.is_ascii_digit()
    }
    #[inline]
    fn is_alnum(self) -> bool {
        self.is_ascii_alphanumeric()
    }
    #[inline]
    fn is_space(self) -> bool {
        is_ascii_space(u32::from(self))
    }
    #[inline]
    fn is_lower(self) -> bool {
        self.is_ascii_lowercase()
    }
    #[inline]
    fn is_upper(self) -> bool {
        self.is_ascii_uppercase()
    }
    #[inline]
    fn is_title(self) -> bool {
        false
    }
}

impl CodeUnit for u32 {
    const NUL: Self = 0;

    #[inline]
    fn from_ascii(c: u8) -> Self {
        u32::from(c)
    }
    #[inline]
    fn from_code(c: u32) -> Self {
        c
    }
    #[inline]
    fn to_u32(self) -> u32 {
        self
    }
    #[inline]
    fn is_alpha(self) -> bool {
        unicode::is_alpha(self)
    }
    #[inline]
    fn is_decimal(self) -> bool {
        unicode::is_decimal(self)
    }
    #[inline]
    fn is_digit(self) -> bool {
        unicode::is_digit(self)
    }
    #[inline]
    fn is_numeric(self) -> bool {
        unicode::is_numeric(self)
    }
    #[inline]
    fn is_alnum(self) -> bool {
        unicode::is_alnum(self)
    }
    #[inline]
    fn is_space(self) -> bool {
        unicode::is_space(self)
    }
    #[inline]
    fn is_lower(self) -> bool {
        unicode::is_lower(self)
    }
    #[inline]
    fn is_upper(self) -> bool {
        unicode::is_upper(self)
    }
    #[inline]
    fn is_title(self) -> bool {
        unicode::is_title(self)
    }
}
