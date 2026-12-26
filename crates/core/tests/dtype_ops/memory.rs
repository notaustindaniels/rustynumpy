//! Access to memory: small unaligned and swapped strings, variable-width strings and
//! structured elements for Miri, which cannot read the recorded cases in useful time.
//! The answers only have to agree with each other here.

use std::cmp::Ordering;

use rustynumpy_core::dtype::{ByteOrder, Field};
use rustynumpy_core::dtype_ops::{
    count_nonzero_run, dtype_ops, elements_equal, is_true, sort_order,
};
use rustynumpy_core::strings::vstring;
use rustynumpy_core::{DType, NdArray};

/// Checks on `n` elements at `p`; returns the positions in ascending order.
fn consistent(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Vec<usize> {
    let at = |i: usize| p.wrapping_offset(i as isize * stride);
    let order = sort_order(dtype).unwrap();
    let compare = |i, j| unsafe { order.compare(at(i), at(j)) }.unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(compare(i, j), compare(j, i).reverse(), "{dtype} {i} {j}");
            let equal = unsafe { elements_equal(dtype, at(i), at(j)) }.unwrap();
            assert_eq!(equal, compare(i, j) == Ordering::Equal, "{dtype} {i} {j}");
        }
    }
    let truth = (0..n).filter(|&i| unsafe { is_true(dtype, at(i)) }.unwrap()).count();
    assert_eq!(unsafe { count_nonzero_run(dtype, p, stride, n) }.unwrap(), truth);
    let mut sorted: Vec<usize> = (0..n).collect();
    sorted.sort_by(|&i, &j| compare(i, j));
    let ops = dtype_ops(dtype);
    if let (Some(argmax), Some(argmin)) = (ops.argmax, ops.argmin) {
        let max = unsafe { argmax(dtype, p, stride, n) }.unwrap();
        let min = unsafe { argmin(dtype, p, stride, n) }.unwrap();
        assert_eq!(compare(max, sorted[n - 1]), Ordering::Equal);
        assert_eq!(min, sorted[0]);
    }
    sorted
}

/// The elements of `bytes`, once as they are and once in reverse, always unaligned.
fn everywhere(dtype: &DType, bytes: &[u8]) -> Vec<usize> {
    let (z, mut memory) = (dtype.itemsize(), vec![0u8]);
    memory.extend(bytes);
    let n = bytes.len() / z;
    let first = memory.as_ptr().wrapping_add(1);
    consistent(dtype, first.wrapping_add((n - 1) * z), -(z as isize), n);
    consistent(dtype, first, z as isize, n)
}

#[test]
fn fixed_strings() {
    let bytes = b"abc\0\0\0ab\0\0\0\x01\xff\0\0ab\0";
    everywhere(&DType::bytes(3), &bytes[..18]);
    let text = ["ab", "a", "", "\u{1f600}", "\u{ff}b", "a"];
    let points = text.iter().flat_map(|s| {
        let mut points: Vec<u32> = s.chars().map(u32::from).collect();
        points.resize(2, 0);
        points
    });
    let native: Vec<u8> = points.clone().flat_map(u32::to_ne_bytes).collect();
    let swapped: Vec<u8> = points.flat_map(|c| c.swap_bytes().to_ne_bytes()).collect();
    let dtype = DType::str_(2);
    let order = everywhere(&dtype, &native);
    assert_eq!(everywhere(&dtype.with_byteorder(ByteOrder::Swapped), &swapped), order);
}

#[test]
fn structured_elements() {
    let field =
        |name: &str, dtype: DType, offset| Field { name: name.into(), title: None, dtype, offset };
    let fields = vec![
        field("h", DType::F16.with_byteorder(ByteOrder::Swapped), 0),
        field("i", DType::I32.with_byteorder(ByteOrder::Swapped), 3),
        field("s", DType::subarray(DType::I16, &[2]).unwrap(), 7),
    ];
    let dtype = unsafe { DType::struct_unchecked(fields, 11, 1, false) };
    // Byte 2 is a gap.
    let mut bytes = vec![0u8; 55];
    bytes[11 + 1] = 1;
    bytes[22 + 2] = 1;
    bytes[33 + 6] = 1;
    bytes[44 + 9] = 1;
    everywhere(&dtype, &bytes);
}

#[test]
fn variable_strings() {
    let text = ["b", "", "a long text that is not stored in the array", "a long text", "b"];
    let a = NdArray::zeros(text.len(), DType::VSTRING).unwrap();
    for (i, text) in text.into_iter().enumerate() {
        unsafe { vstring::set(a.ptr_at(&[i]).unwrap(), Some(text)) };
    }
    let (p, stride) = (a.data_ptr(), a.strides()[0]);
    consistent(a.dtype(), p, stride, a.size());
    consistent(a.dtype(), a.ptr_at(&[4]).unwrap(), -stride, a.size());
    consistent(a.dtype(), p, 2 * stride, 3);
}

/// Subarrays of strings in the order in which NumPy 2.5.3 sorts them: by the bytes of an
/// element, which hold the text, NULs, and then the length or the mark of a missing one.
/// Longer strings, which NumPy orders by where they are stored, go by their text.
#[test]
fn strings_in_subarrays() {
    let fourteen = "x".repeat(14);
    let long = "y".repeat(40);
    let longer = format!("{long}z");
    let text = [
        Some(""),
        Some("\0"),
        Some("\0\0"),
        None,
        Some("a"),
        Some("a\0"),
        Some("a\0b"),
        Some("a\x01"),
        Some(fourteen.as_str()),
        Some("xxxxxxxxxxxxxxx"),
        Some(long.as_str()),
        Some(longer.as_str()),
        Some("\u{e9}"),
    ];
    let plain = DType::subarray(DType::VSTRING, &[1]).unwrap();
    // The text is behind a number and a gap, and in a field that comes first by name only.
    let field =
        |name: &str, dtype: DType, offset| Field { name: name.into(), title: None, dtype, offset };
    let fields = vec![field("t", plain.clone(), 8), field("i", DType::I8, 0)];
    let record = unsafe { DType::struct_unchecked(fields, 24, 8, false) };
    let nested = DType::subarray(record, &[1]).unwrap();
    for (dtype, offset) in [(plain, 0), (nested, 8)] {
        // Every string is there twice, so that equal ones have different addresses.
        let n = 2 * text.len();
        let z = dtype.itemsize();
        let dtype = unsafe { DType::struct_unchecked(vec![field("f", dtype, 0)], z, 8, false) };
        let a = NdArray::zeros(n, dtype.clone()).unwrap();
        for i in 0..n {
            unsafe { vstring::set(a.ptr_at(&[i]).unwrap().add(offset), text[i / 2]) };
        }
        let order = sort_order(&dtype).unwrap();
        for i in 0..n {
            for j in 0..n {
                let (p, q) = (a.ptr_at(&[i]).unwrap(), a.ptr_at(&[j]).unwrap());
                let found = unsafe { order.compare(p, q) }.unwrap();
                assert_eq!(found, (i / 2).cmp(&(j / 2)), "{i} {j}");
            }
            let truth = unsafe { is_true(&dtype, a.ptr_at(&[i]).unwrap()) }.unwrap();
            assert_eq!(truth, text[i / 2] != Some(""));
        }
        if offset > 0 {
            // Memory in front of the text decides first.
            let p = |i: usize| a.ptr_at(&[i]).unwrap();
            unsafe { *p(0) = 1 };
            assert_eq!(unsafe { order.compare(p(0), p(n - 1)) }.unwrap(), Ordering::Greater);
        }
    }
}
