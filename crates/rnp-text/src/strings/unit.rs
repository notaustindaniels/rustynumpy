//! The code units of NumPy's fixed-width string dtypes and their character
//! classes (`codepoint_is*` in `_core/src/umath/string_buffer.h`).

use crate::unicode;

mod sealed {
    pub trait Sealed: Sized {
        /// Length without trailing NULs.
        fn trimmed_len(s: &[Self]) -> usize;

        /// Writes `count` copies of `c`.
        ///
        /// # Safety
        /// `ptr` must be aligned and valid for writes of `count` units.
        unsafe fn fill(ptr: *mut Self, c: Self, count: usize);
    }

    // Every operation starts with this for each of its operands.  For elements
    // of up to 16 characters there are no branches that depend on the length of
    // the string, which the processor could not predict.  The blocks that are
    // looked at may overlap.

    impl Sealed for u8 {
        #[inline]
        fn trimmed_len(s: &[u8]) -> usize {
            let mut rest = s;
            while rest.len() > 16
                && let Some((head, block)) = rest.split_last_chunk::<16>()
            {
                let bits = u128::from_le_bytes(*block);
                if bits != 0 {
                    return rest.len() - (bits.leading_zeros() / 8) as usize;
                }
                rest = head;
            }
            let n = rest.len();
            if let (Some(first), Some(last)) = (rest.first_chunk(), rest.last_chunk()) {
                let first = u128::from(u64::from_le_bytes(*first));
                let last = u128::from(u64::from_le_bytes(*last));
                let bits = first | last << (8 * (n - 8));
                return 16 - (bits.leading_zeros() / 8) as usize;
            }
            let bits = if let (Some(first), Some(last)) = (rest.first_chunk(), rest.last_chunk()) {
                let first = u64::from(u32::from_le_bytes(*first));
                let last = u64::from(u32::from_le_bytes(*last));
                first | last << (8 * (n - 4))
            } else if n > 0 {
                let byte = |i: usize| u64::from(rest[i]) << (8 * i);
                byte(0) | byte(n / 2) | byte(n - 1)
            } else {
                0
            };
            8 - (bits.leading_zeros() / 8) as usize
        }

        #[inline]
        unsafe fn fill(ptr: *mut u8, c: u8, count: usize) {
            // SAFETY: guaranteed by the caller.
            unsafe { ptr.write_bytes(c, count) };
        }
    }

    impl Sealed for u32 {
        #[inline]
        fn trimmed_len(s: &[u32]) -> usize {
            let mut rest = s;
            while rest.len() > 16
                && let Some((head, block)) = rest.split_last_chunk::<8>()
            {
                let bits = nonzero(block);
                if bits != 0 {
                    return head.len() + (32 - bits.leading_zeros()) as usize;
                }
                rest = head;
            }
            let n = rest.len();
            let ends = (rest.first_chunk::<8>(), rest.last_chunk::<8>());
            let bits = if let (Some(first), Some(last)) = ends {
                nonzero(first) | nonzero(last) << (n - 8)
            } else {
                nonzero_scalar(rest)
            };
            (32 - bits.leading_zeros()) as usize
        }

        #[inline]
        unsafe fn fill(ptr: *mut u32, c: u32, count: usize) {
            const BLOCK: usize = 4;
            // SAFETY: only the first `count` units are written.
            unsafe {
                if count >= BLOCK {
                    let block = ptr.cast::<[u32; BLOCK]>();
                    for i in 0..count / BLOCK {
                        block.add(i).write([c; BLOCK]);
                    }
                    // The last block may overlap the others.
                    ptr.add(count - BLOCK)
                        .cast::<[u32; BLOCK]>()
                        .write([c; BLOCK]);
                } else {
                    for i in 0..count {
                        ptr.add(i).write(c);
                    }
                }
            }
        }
    }

    /// Sets bit `i` if `s[i]` is not zero.
    #[inline]
    fn nonzero_scalar(s: &[u32]) -> u32 {
        s.iter()
            .enumerate()
            .fold(0, |bits, (i, &c)| bits | u32::from(c != 0) << i)
    }

    #[cfg(not(target_arch = "x86_64"))]
    use nonzero_scalar as nonzero;

    /// Sets bit `i` if `block[i]` is not zero.
    #[cfg(target_arch = "x86_64")]
    #[inline]
    fn nonzero(block: &[u32; 8]) -> u32 {
        use std::arch::x86_64::*;
        // SAFETY: every x86_64 processor has SSE2, and the block is as large as
        // two vectors.
        unsafe {
            let block = block.as_ptr().cast::<__m128i>();
            let nul = _mm_setzero_si128();
            let low = _mm_cmpeq_epi32(_mm_loadu_si128(block), nul);
            let high = _mm_cmpeq_epi32(_mm_loadu_si128(block.add(1)), nul);
            let is_nul = _mm_packs_epi16(_mm_packs_epi32(low, high), nul);
            _mm_movemask_epi8(is_nul) as u32 ^ 0xFF
        }
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Strings of every length up to `max_len`, with zero to three characters
    /// before the padding and an embedded NUL.
    fn check_trimmed_len<T: CodeUnit>(max_len: usize) {
        for len in 0..=max_len {
            for used in 0..=len {
                let mut s = vec![T::NUL; len];
                if used > 0 {
                    // Characters whose lowest or highest byte is zero.
                    for c in [0x01, 0x80, 0xFF, 0x100, 0x1_0000, 0x8000_0000] {
                        let c = T::from_code(c);
                        s[used - 1] = c;
                        let expected = if c == T::NUL { 0 } else { used };
                        assert_eq!(T::trimmed_len(&s), expected, "{len} {used}");
                    }
                    s[used - 1] = T::from_ascii(b'a');
                    s[0] = T::from_ascii(b'b');
                }
                assert_eq!(T::trimmed_len(&s), used, "{len} {used}");
            }
        }
    }

    #[test]
    fn trimmed_len_of_bytes() {
        check_trimmed_len::<u8>(70);
    }

    #[test]
    fn trimmed_len_of_characters() {
        check_trimmed_len::<u32>(70);
    }

    fn check_fill<T: CodeUnit>() {
        let (a, b) = (T::from_ascii(b'a'), T::from_ascii(b'b'));
        for count in 0..40 {
            let mut s = [a; 42];
            // SAFETY: there is room for `count` units after the first.
            unsafe { T::fill(s.as_mut_ptr().add(1), b, count) };
            assert!(s[1..=count].iter().all(|&c| c == b), "{count}");
            assert_eq!(s[0], a);
            assert!(s[count + 1..].iter().all(|&c| c == a), "{count}");
        }
    }

    #[test]
    fn fill_writes_exactly_the_given_units() {
        check_fill::<u8>();
        check_fill::<u32>();
    }

    #[test]
    fn character_classes_differ_between_the_types() {
        // A no-break space, a superscript two and a German eszett.
        for c in [0xA0u8, 0xB2, 0xDF] {
            assert!(!c.is_space() && !c.is_digit() && !c.is_alpha() && !c.is_alnum());
        }
        assert!(0xA0u32.is_space());
        assert!(0xB2u32.is_digit() && !0xB2u32.is_decimal() && 0xB2u32.is_numeric());
        assert!(0xDFu32.is_alpha() && 0xDFu32.is_lower());
        // Python's `str.isspace` knows the information separators, its
        // `bytes.isspace` does not.
        assert!(0x1Cu32.is_space());
        assert!(!0x1Cu8.is_space());
        assert!(0x1C5u32.is_title() && !0x1C5u32.is_upper() && !0x1C5u32.is_lower());
    }
}
