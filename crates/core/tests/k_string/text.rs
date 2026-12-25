//! Test strings laid out in memory like array elements.

use rustynumpy_core::Result;
use rustynumpy_core::strings::buffer::{Buffer, BufferMut, Encoding};
use rustynumpy_core::strings::search::Unit;

const GUARD: u8 = 0xa5;

/// The unit-size of an encoding.
pub fn unit<E: Encoding>() -> usize {
    size_of::<E::Unit>()
}

/// Encode code points; UTF-8 with the encoder of Rust's standard library.
pub fn encode<E: Encoding>(text: &str) -> Vec<u8> {
    if !E::FIXED {
        text.as_bytes().to_vec()
    } else if unit::<E>() == 1 {
        text.chars().map(|c| u8::try_from(c as u32).unwrap()).collect()
    } else {
        text.chars().flat_map(|c| (c as u32).to_ne_bytes()).collect()
    }
}

/// A string at an odd address, padded with NULs to `width` characters.
pub struct Element {
    memory: Vec<u8>,
    start: usize,
}

impl Element {
    pub fn new<E: Encoding>(text: &str, width: usize) -> Element {
        let mut bytes = encode::<E>(text);
        if E::FIXED {
            assert!(bytes.len() <= width * unit::<E>());
            bytes.resize(width * unit::<E>(), 0);
        }
        Element::from_bytes(&bytes)
    }

    pub fn from_bytes(bytes: &[u8]) -> Element {
        let mut memory = vec![GUARD; bytes.len() + 2];
        let start = 1 + memory.as_ptr() as usize % 2;
        memory.truncate(start);
        memory.extend_from_slice(bytes);
        Element { memory, start }
    }

    pub fn get<E: Encoding>(&self) -> Buffer<'_, E> {
        Buffer::new(&self.memory[self.start..])
    }
}

/// Call `write` with a destination of `size` units. Checks that nothing outside
/// is touched and that the rest of a fixed-width destination is zeroed; returns
/// the bytes of the text.
pub fn write<E: Encoding>(
    size: usize,
    write: impl FnOnce(BufferMut<'_, E>) -> Result<usize>,
) -> Result<Vec<u8>> {
    let nbytes = size * unit::<E>();
    let mut memory = vec![GUARD; nbytes + 9];
    let result = write(BufferMut::new(&mut memory[5..5 + nbytes]));
    assert!(memory[..5].iter().chain(&memory[5 + nbytes..]).all(|&b| b == GUARD));
    let len = result? * unit::<E>();
    let rest = if E::FIXED { 0 } else { GUARD };
    assert!(memory[5 + len..5 + nbytes].iter().all(|&b| b == rest), "rest is not filled");
    Ok(memory[5..5 + len].to_vec())
}

/// Check a function whose result needs `size` units with destinations that fit
/// exactly, that are larger, and that are too small.
pub fn write_all_sizes<E: Encoding>(
    size: usize,
    f: impl Fn(BufferMut<'_, E>) -> Result<usize>,
) -> Vec<u8> {
    let exact = write(size, &f).unwrap();
    assert_eq!(exact.len(), size * unit::<E>(), "size is not exact");
    assert_eq!(write(size + 3, &f).unwrap(), exact);
    if size > 0 {
        let error = write(size - 1, &f).unwrap_err();
        assert_eq!(error.message(), "output string is too small for the result");
    }
    exact
}

/// Characters of a text as units of type `U`.
pub fn units<U: Unit>(codes: &[u32]) -> Vec<U> {
    codes.iter().map(|&c| U::from_code(c)).collect()
}
