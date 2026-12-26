//! Comparing `S` and `U`: the loops of the ufuncs (`string_comparison_loop` in
//! `string_ufuncs.cpp`), and whole arrays without a ufunc, for
//! `np.char.compare_chararrays` (`multiarraymodule.c`) and
//! `_umath_strings_richcompare` (`string_ufuncs.cpp`).

use crate::alloc::Allocated;
use crate::dtype::{DType, TypeNum};
use crate::error::{Error, Result};
use crate::flags::{Casting, Order};
use crate::nditer::{IterFlags, IterOperand, IterOptions, NdIter, OpFlags};
use crate::raw::RawArray;
use rnp_text::strings::CodeUnit;
use rnp_text::strings::loops::{self, CompareOp, StringLoop};

/// The loop for a comparison. Unstructured `V` is compared like `S`.
///
/// This does the same as [`loops::comparison_loop`], but looks at the first
/// characters on their own. They differ most of the time, and `memcmp` would take
/// longer to find that out.
pub(super) fn comparison_loop<T: CodeUnit>(op: CompareOp) -> StringLoop {
    match op {
        CompareOp::Lt => compare::<T, { CompareOp::Lt as i32 }>,
        CompareOp::Le => compare::<T, { CompareOp::Le as i32 }>,
        CompareOp::Eq => compare::<T, { CompareOp::Eq as i32 }>,
        CompareOp::Ne => compare::<T, { CompareOp::Ne as i32 }>,
        CompareOp::Gt => compare::<T, { CompareOp::Gt as i32 }>,
        CompareOp::Ge => compare::<T, { CompareOp::Ge as i32 }>,
    }
}

/// The loop for the operator with the number `OP`.
///
/// # Safety
/// See [`StringLoop`].
unsafe fn compare<T: CodeUnit, const OP: i32>(
    args: &[*mut u8],
    dims: &[isize],
    steps: &[isize],
    itemsizes: &[usize],
) -> rnp_text::Result<()> {
    let op = CompareOp::from_py(OP).expect("the number of an operator");
    let [mut a, mut b, mut out] = [args[0], args[1], args[2]];
    let [a_len, b_len] = [itemsizes[0], itemsizes[1]].map(|size| size / size_of::<T>());
    for _ in 0..dims[0] {
        // SAFETY: guaranteed by the caller.
        unsafe {
            let x = std::slice::from_raw_parts(a.cast::<T>(), a_len);
            let y = std::slice::from_raw_parts(b.cast::<T>(), b_len);
            let result = match (x.first(), y.first()) {
                (Some(x), Some(y)) if x != y => op.holds(x.cmp(y)),
                _ if op == CompareOp::Eq => rnp_text::strings::equal(x, y, false),
                _ if op == CompareOp::Ne => !rnp_text::strings::equal(x, y, false),
                _ => op.holds(rnp_text::strings::compare(x, y, false)),
            };
            out.cast::<bool>().write(result);
        }
        a = a.wrapping_offset(steps[0]);
        b = b.wrapping_offset(steps[1]);
        out = out.wrapping_offset(steps[2]);
    }
    Ok(())
}

/// The operator that the `cmp` argument of `compare_chararrays` names.
pub fn comparison_from_str(cmp: &str) -> Result<CompareOp> {
    Ok(match cmp {
        "==" => CompareOp::Eq,
        "!=" => CompareOp::Ne,
        "<" => CompareOp::Lt,
        ">" => CompareOp::Gt,
        "<=" => CompareOp::Le,
        ">=" => CompareOp::Ge,
        _ => {
            return Err(Error::value(
                "comparison must be '==', '!=', '<', '>', '<=', '>='",
            ));
        }
    })
}

/// `np.char.compare_chararrays`: [`compare_arrays`] for `S` and `U` only.
///
/// NumPy looks at `cmp` before it converts its arguments to arrays, so callers
/// should use [`comparison_from_str`] first.
///
/// # Safety
/// The arrays must be valid for reads.
pub unsafe fn compare_chararrays(
    a: &RawArray,
    b: &RawArray,
    op: CompareOp,
    rstrip: bool,
) -> Result<Option<Allocated>> {
    if !a.dtype.num().is_string() || !b.dtype.num().is_string() {
        return Err(Error::type_("comparison of non-string arrays"));
    }
    // SAFETY: guaranteed by the caller.
    unsafe { compare_arrays(a, b, op, rstrip) }
}

/// Compares the elements of two arrays of `S`, of `U`, or of `V` without fields. The
/// result is a new array of bools with the memory layout of the arrays.
///
/// With `rstrip`, whitespace and zeros at the end of strings do not count.
/// `Ok(None)` stands for Python's `NotImplemented`: the arrays are of different types.
///
/// # Safety
/// The arrays must be valid for reads.
pub unsafe fn compare_arrays(
    a: &RawArray,
    b: &RawArray,
    op: CompareOp,
    rstrip: bool,
) -> Result<Option<Allocated>> {
    if a.dtype.num() != b.dtype.num() {
        return Ok(None);
    }
    let input = |array: &RawArray| IterOperand {
        array: Some(array.clone()),
        flags: OpFlags::READONLY | OpFlags::ALIGNED,
        dtype: Some(array.dtype.to_native()),
    };
    let output = IterOperand {
        array: None,
        flags: OpFlags::WRITEONLY | OpFlags::ALLOCATE | OpFlags::ALIGNED,
        dtype: Some(DType::boolean()),
    };
    let flags = IterFlags::EXTERNAL_LOOP
        | IterFlags::ZEROSIZE_OK
        | IterFlags::BUFFERED
        | IterFlags::GROWINNER;
    let ops = [input(a), input(b), output];
    // SAFETY: the caller vouches for the arrays. They outlive the iterator, and so
    // does its output.
    let mut iter = unsafe {
        NdIter::new(
            &ops,
            flags,
            Order::Keep,
            Casting::Safe,
            IterOptions::default(),
        )?
    };
    if iter.iter_size() > 0 {
        let compare = match (a.dtype.num() == TypeNum::Unicode, rstrip) {
            (true, false) => comparison_loop::<u32>(op),
            (true, true) => loops::comparison_loop::<u32>(op, true),
            (false, false) => comparison_loop::<u8>(op),
            (false, true) => loops::comparison_loop::<u8>(op, true),
        };
        let itemsizes = [a.itemsize(), b.itemsize(), 1];
        loop {
            // SAFETY: the iterator points to aligned elements in native byte order.
            unsafe {
                compare(
                    iter.data_ptrs(),
                    &[iter.inner_size()],
                    iter.inner_strides(),
                    &itemsizes,
                )?
            };
            if !iter.iternext()? {
                break;
            }
        }
    }
    let result = iter.take_allocated(2);
    iter.close()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::strings::tests::fixed;
    use crate::transfer::to_new;

    fn array<const N: usize>(dtype: &str, items: [&str; N]) -> Allocated {
        fixed(dtype, &items.join("|"))
    }

    fn compare(a: &RawArray, cmp: &str, b: &RawArray, rstrip: bool) -> Vec<u8> {
        let op = comparison_from_str(cmp).unwrap();
        // SAFETY: the arrays are valid.
        let result = unsafe { compare_chararrays(a, b, op, rstrip) };
        let result = result.unwrap().unwrap();
        let raw = result.raw();
        assert_eq!(raw.dtype, DType::boolean());
        // SAFETY: the result is contiguous.
        unsafe { std::slice::from_raw_parts(raw.data, raw.size()) }.to_vec()
    }

    #[test]
    fn operators() {
        let (a, b) = (array("S2", ["a", "b", "b"]), array("S3", ["b", "b", "abc"]));
        for (cmp, expected) in [
            ("==", [0, 1, 0]),
            ("!=", [1, 0, 1]),
            ("<", [1, 0, 0]),
            ("<=", [1, 1, 0]),
            (">", [0, 0, 1]),
            (">=", [0, 1, 1]),
        ] {
            assert_eq!(compare(a.raw(), cmp, b.raw(), false), expected, "{cmp}");
        }
        for cmp in ["", "=", "===", "=<", "a", "<>"] {
            assert_eq!(
                comparison_from_str(cmp).unwrap_err().message(),
                "comparison must be '==', '!=', '<', '>', '<=', '>='"
            );
        }
    }

    #[test]
    fn order_of_strings() {
        // The result of the reference for all pairs of these, for `S` and `U` and
        // in elements of any size.
        const TEXTS: [&[u8]; 11] = [
            b"", b"\0", b"\0a", b"a", b"a\0", b"a\0b", b"ab", b"b", b"\x7f", b"\xe9", b"\xff",
        ];
        const SIGNS: &str = "==<<<<<<<<< ==<<<<<<<<< >>=<<<<<<<< >>>==<<<<<< >>>==<<<<<< \
            >>>>>=<<<<< >>>>>>=<<<< >>>>>>>=<<< >>>>>>>>=<< >>>>>>>>>=< >>>>>>>>>>=";
        let units = |width: usize| {
            TEXTS.iter().flat_map(move |text| {
                let padding = std::iter::repeat_n(&0, width - text.len());
                text.iter().chain(padding).copied()
            })
        };
        let bytes: [Vec<u8>; 2] = [3, 5].map(|width| units(width).collect());
        let chars: [Vec<u32>; 2] = [3, 5].map(|width| units(width).map(u32::from).collect());
        let s = |width: usize| (bytes[width / 5].as_ptr().cast_mut(), DType::bytes(width));
        let u = |width: usize| {
            let data = chars[width / 5].as_ptr().cast_mut();
            (data.cast::<u8>(), DType::unicode(width))
        };
        let check = |a: (*mut u8, DType), b: (*mut u8, DType), signs: &str| {
            let a = RawArray::contiguous(a.0, &[11, 1], a.1, false);
            let b = RawArray::contiguous(b.0, &[11], b.1, false);
            for op in (0..6).filter_map(CompareOp::from_py) {
                // SAFETY: the arrays are valid.
                let result = unsafe { compare_arrays(&a, &b, op, false) }
                    .unwrap()
                    .unwrap();
                let expected: Vec<bool> = signs
                    .bytes()
                    .filter(|sign| *sign != b' ')
                    .map(|sign| op.holds(sign.cmp(&b'=')))
                    .collect();
                // SAFETY: the result is contiguous.
                let result = unsafe { std::slice::from_raw_parts(result.raw().data, 121) };
                assert!(result.iter().map(|x| *x != 0).eq(expected), "{op:?}");
            }
        };
        for (a, b) in [(3, 3), (3, 5), (5, 3)] {
            check(s(a), s(b), SIGNS);
            check(u(a), u(b), SIGNS);
        }
        let empty = "==<<<<<<<<<".repeat(11);
        check(s(0), s(3), &empty);
        check(u(0), u(3), &empty);
    }

    #[test]
    fn whitespace_at_the_end() {
        // Only the characters that C's isspace() knows.
        let a = array(
            "U8",
            ["a \t\n\r\x0b\x0c", "b\u{3000}", "c\x1c", "d\u{85}", "e \0"],
        );
        let b = array("U1", ["a", "b", "c", "d", "e"]);
        assert_eq!(compare(a.raw(), "==", b.raw(), true), [1, 0, 0, 0, 1]);
        assert_eq!(compare(a.raw(), "==", b.raw(), false), [0; 5]);
        let (a, b) = (array("S8", ["a \t", "f\0 "]), array("S1", ["a", "f"]));
        assert_eq!(compare(a.raw(), "==", b.raw(), true), [1, 1]);
    }

    /// The array in another dtype and memory layout, with two rows.
    fn rows(array: &Allocated, dtype: &str, order: Order) -> Allocated {
        let raw = array.raw();
        let shape = [2, raw.shape[0] / 2];
        let raw = RawArray::contiguous(raw.data, &shape, raw.dtype.clone(), false);
        // SAFETY: the array is valid.
        unsafe { to_new(&raw, &dtype.parse().unwrap(), order) }.unwrap()
    }

    #[test]
    fn results_have_the_layout_of_the_operands() {
        let a = array("U2", ["a", "bé", "c", "d", "e", "f"]);
        let b = array("U3", ["a", "b", "c", "x", "e", "g"]);
        let (a, b) = (rows(&a, ">U2", Order::F), rows(&b, "U3", Order::C));
        // SAFETY: the arrays are valid.
        let equal = |a, b| unsafe { compare_arrays(a, b, CompareOp::Eq, false) };
        for (first, second, strides, expected) in [
            (&a, &a, [1, 2], [1; 6]),
            (&a, &b, [3, 1], [1, 0, 1, 0, 1, 0]),
        ] {
            let result = equal(first.raw(), second.raw()).unwrap().unwrap();
            let raw = result.raw();
            assert_eq!(
                (&raw.shape[..], &raw.strides[..]),
                (&[2, 3][..], &strides[..])
            );
            let [rows, columns] = strides;
            let item = |i: isize| {
                let offset = rows * (i / 3) + columns * (i % 3);
                // SAFETY: the array has six elements.
                unsafe { *raw.data.offset(offset) }
            };
            assert_eq!((0..6).map(item).collect::<Vec<_>>(), expected);
        }
        let scalar = array("U1", ["a"]);
        let scalar = RawArray::scalar(scalar.raw().data, scalar.raw().dtype.clone());
        assert_eq!(equal(&scalar, &scalar).unwrap().unwrap().raw().ndim(), 0);
        let empty = Allocated::zeros(&[0, 3], DType::bytes(2), Order::C).unwrap();
        let result = equal(empty.raw(), empty.raw()).unwrap().unwrap();
        assert_eq!(result.raw().shape[..], [0, 3]);
        let message = equal(b.raw(), array("U1", ["a", "b"]).raw()).unwrap_err();
        assert_eq!(
            message.message(),
            "operands could not be broadcast together with shapes (2,3) (2,) "
        );
    }

    #[test]
    fn dtypes() {
        let (s, u, t) = (array("S1", ["a"]), array("U1", ["a"]), array("T", ["a"]));
        // SAFETY: the arrays are valid.
        let compare = |a: &Allocated, b: &Allocated| unsafe {
            compare_chararrays(a.raw(), b.raw(), CompareOp::Eq, true)
        };
        assert!(compare(&s, &u).unwrap().is_none());
        let error = compare(&t, &u).unwrap_err();
        assert_eq!(error.message(), "comparison of non-string arrays");
        // Unstructured void is compared as it is.
        let view = |array: &Allocated| {
            let raw = array.raw();
            RawArray::contiguous(raw.data, &raw.shape, DType::void(3), false)
        };
        let (a, b) = (
            array("S3", ["ab", "ab ", "x"]),
            array("S3", ["ab", "ab", "x"]),
        );
        // SAFETY: the arrays are valid.
        let result = unsafe { compare_arrays(&view(&a), &view(&b), CompareOp::Ne, false) };
        let result = result.unwrap().unwrap();
        // SAFETY: the result has three elements.
        let items = unsafe { std::slice::from_raw_parts(result.raw().data, 3) };
        assert_eq!(items, [0, 1, 0]);
    }
}
