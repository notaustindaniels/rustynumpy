//! What golden data cannot show: impossible sizes, overlapping memory, invalid
//! UTF-8 and the cursor itself.

use rustynumpy_core::strings::buffer::*;

use crate::text::{Element, write};

#[test]
fn sizes_that_do_not_fit() {
    let ab = Buffer::<Ascii>::new(b"ab");
    assert_eq!(multiply_size(ab, i64::MAX), None);
    assert_eq!(multiply_size(ab, i64::MAX / 2), Some(isize::MAX as usize - 1));
    assert_eq!(multiply_size(ab, i64::MAX / 2 + 1), None);
    assert_eq!(multiply_size(Buffer::<Ascii>::new(b"\0\0"), i64::MAX), Some(0));
    let e = Buffer::<Utf8>::new("é".as_bytes());
    assert_eq!(pad_size(e, i64::MAX, 'x' as u32), None);
    assert_eq!(pad_size(e, i64::MAX - 1, 'x' as u32), Some(isize::MAX as usize));
    assert_eq!(pad_size(e, i64::MAX / 2, 0xe9), Some(isize::MAX as usize - 1));
    assert_eq!(pad_size(e, i64::MAX / 2 + 1, 0xe9), None);
    assert_eq!(pad_size(e, i64::MIN, 0xe9), Some(2));
    assert_eq!(replace_size(ab, ab, ab, i64::MAX), None);
    let empty = Buffer::<Ascii>::new(b"");
    assert_eq!(replace_size(ab, empty, ab, i64::MAX), None);
    assert_eq!(replace_size(ab, empty, ab, 3), Some(8));
    // Too small destinations are refused before anything is written.
    let huge = write::<Ascii>(5, |out| pad(ab, i64::MAX, 0x20, Justify::Left, out));
    assert!(huge.is_err());
    assert!(write::<Ascii>(5, |out| expandtabs(Buffer::new(b"\t"), i64::MAX, out)).is_err());
}

#[test]
fn partition_checks_the_position() {
    let (text, sep) = (Buffer::<Ascii>::new(b"a-b"), Buffer::<Ascii>::new(b"-"));
    assert_eq!(partition_sizes(text, sep, 1, StartPosition::Front).unwrap(), [1, 1, 1]);
    for position in [3, 4, i64::MAX] {
        assert!(partition_sizes(text, sep, position, StartPosition::Front).is_err());
    }
}

#[test]
fn strip_in_place() {
    let mut memory = *b"  a b  \0";
    let ptr = memory.as_mut_ptr();
    // SAFETY: both buffers cover `memory`, which is not accessed otherwise.
    let len = unsafe {
        let (text, out) = (Buffer::<Ascii>::from_raw(ptr, 8), BufferMut::from_raw(ptr, 8));
        lrstrip_whitespace(text, StripType::Both, out).unwrap()
    };
    assert_eq!((len, &memory), (3, b"a b\0\0\0\0\0"));
}

#[test]
fn empty_and_null_memory() {
    // SAFETY: no byte is accessed.
    let (text, out) = unsafe {
        (
            Buffer::<Utf32>::from_raw(std::ptr::null(), 0),
            BufferMut::from_raw(std::ptr::null_mut(), 0),
        )
    };
    assert_eq!((text.width(), text.first(), text.num_codepoints()), (0, None, 0));
    assert_eq!(multiply(text, 5, out).unwrap(), 0);
}

#[test]
fn cursor() {
    let mut text = Buffer::<Utf8>::new("aé😀\0".as_bytes());
    assert_eq!((text.width(), text.num_codepoints()), (8, 4));
    let mut seen = vec![];
    while let Some(c) = text.first() {
        seen.push((c, text.num_bytes_next_character()));
        text.advance(1);
    }
    assert_eq!(seen, [('a' as u32, 1), (0xe9, 2), (0x1f600, 4), (0, 1)]);
    assert_eq!(text.num_bytes_next_character(), 0);
    text.advance(3);
    assert_eq!(text.width(), 0);

    let text = Element::new::<Utf32>("a\0é", 5);
    let mut text = text.get::<Utf32>();
    assert_eq!((text.width(), text.trimmed().width(), text.num_codepoints()), (5, 3, 3));
    assert_eq!(text.to_code_points(), ['a' as u32, 0, 0xe9]);
    assert_eq!(text.chars().count(), 5);
    assert_eq!((text.find_unit(0xe9), text.find_unit('b' as u32)), (Some(2), None));
    assert_eq!(text.num_bytes_next_character(), 4);
    text.advance(2);
    assert_eq!(text.first(), Some(0xe9));
    text.advance(usize::MAX);
    assert_eq!((text.first(), text.width()), (None, 0));
}

#[test]
fn utf8_helpers() {
    let mut out = [0; 4];
    let step = if cfg!(miri) { 997 } else { 1 };
    for c in (0..0x11_0000).step_by(step).filter_map(char::from_u32) {
        let len = utf8::ucs4_code_to_utf8_char(c as u32, &mut out);
        assert_eq!(&out[..len], c.encode_utf8(&mut [0; 4]).as_bytes());
        assert_eq!(utf8::utf8_char_to_ucs4(&out[..len]), (c as u32, len));
        assert_eq!(utf8::num_utf8_bytes_for_codepoint(c as u32), Some(len));
        assert_eq!(utf8::num_bytes_for_utf8_character(out[0]), len);
    }
    for c in (0xd800..0xe000).chain([0x11_0000, u32::MAX]) {
        assert_eq!(utf8::num_utf8_bytes_for_codepoint(c), None);
    }
    let text = "aé€😀b".as_bytes();
    let starts = [0, 1, 3, 6, 10, 11];
    for (i, &start) in starts.iter().enumerate() {
        assert_eq!(utf8::utf8_character_index(text, start), i);
        for (k, &end) in starts.iter().enumerate().skip(i) {
            assert_eq!(utf8::find_start_end_locs(text, i, k), (start, end));
            assert_eq!(utf8::find_previous_utf8_character(text, end, k - i), start);
        }
    }
    assert_eq!(utf8::find_start_end_locs(text, 6, 9), (11, 11));
    assert_eq!(utf8::find_previous_utf8_character(text, 3, 9), 0);
}

/// Every function stays in bounds for every byte string and every bound.
#[test]
fn invalid_utf8_is_harmless() {
    let mut state = 1u64;
    let mut below = |n: u64| {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) % n
    };
    let pool = [0x61, 0x20, 0x09, 0x00, 0x80, 0xbf, 0xc3, 0xa9, 0xe2, 0xf0, 0x9f, 0xff, 0xf8];
    for _ in 0..if cfg!(miri) { 60 } else { 20_000 } {
        let mut text = |n: u64| -> Vec<u8> {
            (0..below(n)).map(|_| pool[below(pool.len() as u64) as usize]).collect()
        };
        let (a, b, c) = (text(12), text(4), text(4));
        let [a, b, c] = [&a, &b, &c].map(|x| Buffer::<Utf8>::new(x));
        let mut bound = || match below(8) {
            0 => i64::MIN,
            1 => i64::MAX,
            _ => below(20) as i64 - 10,
        };
        let (start, end, step) = (bound(), bound(), bound());

        let _ = (a.is_title(), a.is_lower(), a.is_upper(), a.is_space(), a.to_code_points());
        assert_eq!(a.compare(&b, true).is_eq(), a.equal(&b, true));
        for position in [find(a, b, start, end), rfind(a, b, start, end)] {
            assert!((-1..=12).contains(&position));
            for direction in [StartPosition::Front, StartPosition::Back] {
                if let Ok(sizes) = partition_sizes(a, b, position, direction) {
                    assert!(position < 0 || sizes.iter().sum::<usize>() == a.width());
                }
            }
        }
        assert!((0..=13).contains(&count(a, b, start, end)));
        let _ = (startswith(a, b, start, end), endswith(a, b, start, end));
        for kind in [StripType::Left, StripType::Right, StripType::Both] {
            write(a.width(), |out| lrstrip_whitespace(a, kind, out)).unwrap();
            write(a.width(), |out| lrstrip_chars(a, b, kind, out)).unwrap();
        }
        // Results may not fit, because sizes are defined for valid text only.
        let _ = write(60, |out| replace(a, b, c, start, out));
        let _ = write(60, |out| expandtabs(a, step.min(9), out));
        let _ = write(60, |out| pad(a, start.min(20), 0x20, Justify::Center, out));
        let _ = write(60, |out| zfill(a, start.min(20), out));
        if step != 0 {
            let size = slice_size(a, start, end, step).unwrap();
            let sliced = write(size, |out| slice(a, start, end, step, out)).unwrap();
            assert_eq!(sliced.len(), size);
        }
    }
}

/// As in `slice_strided_loop`, an invalid byte is a character of its own, and the
/// text does not end there.
#[test]
fn slice_steps_over_invalid_utf8() {
    let text = Buffer::<Utf8>::new(b"a\xff\xc3\xa9b\xe2");
    let slice = |start, stop, step| {
        let size = slice_size(text, start, stop, step).unwrap();
        write(size, |out| slice(text, start, stop, step, out)).unwrap()
    };
    assert_eq!(slice(0, i64::MAX, 1), b"a\xff\xc3\xa9b\xe2");
    assert_eq!(slice(i64::MAX, i64::MIN, -1), b"\xe2b\xc3\xa9\xffa");
    assert_eq!(slice(1, -1, 1), b"\xff\xc3\xa9b");
    assert_eq!(slice(0, i64::MAX, 2), b"a\xc3\xa9\xe2");
}

/// Single units are copied without the help of slices; Miri checks the pointers.
#[test]
fn strided_slices_of_single_units() {
    fn check<E: Encoding>() {
        let text = Element::new::<E>("abcdef", 6);
        let text = text.get::<E>();
        let slice = |start, stop, step| {
            let size = slice_size(text, start, stop, step).unwrap();
            let bytes = write(size, |out| slice(text, start, stop, step, out)).unwrap();
            assert!(
                size == 0 || write(size - 1, |out| slice(text, start, stop, step, out)).is_err()
            );
            String::from_utf8(bytes.into_iter().filter(|&b| b != 0).collect()).unwrap()
        };
        assert_eq!(slice(i64::MAX, i64::MIN, -1), "fedcba");
        assert_eq!(slice(1, i64::MAX, 2), "bdf");
        assert_eq!(slice(-1, 0, -2), "fdb");
        assert_eq!(slice(5, 6, i64::MAX), "f");
        assert_eq!(slice(0, i64::MIN, i64::MIN), "a");
        assert_eq!(slice(3, 3, 2), "");
    }
    check::<Ascii>();
    check::<Utf32>();
    check::<Utf8>();
}
