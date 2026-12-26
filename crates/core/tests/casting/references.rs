//! Reference counts, errors in the middle of a loop, and single elements.

use std::sync::Arc;

use rustynumpy_core::cast::{self, CastOpts};
use rustynumpy_core::dtype::{ByteOrder, Field, TypeNum};
use rustynumpy_core::object::{ObjectRef, value::Value};
use rustynumpy_core::{DType, ErrorKind, NdArray};
use rustynumpy_testkit::adapt;

use crate::common::{copy, raising};

/// Objects that tell how many references exist besides this one.
struct Objects(Vec<ObjectRef>);

impl Objects {
    fn new(n: usize) -> Objects {
        Objects((0..n).map(|i| ObjectRef::from(Value::Float(i as f64))).collect())
    }
    fn counts(&self) -> Vec<usize> {
        let count = |o: &ObjectRef| {
            // SAFETY: the default runtime keeps values in an `Arc`, which is alive.
            let arc =
                std::mem::ManuallyDrop::new(unsafe { Arc::from_raw(o.as_raw() as *const Value) });
            Arc::strong_count(&arc) - 1
        };
        self.0.iter().map(count).collect()
    }
    /// Position of the object in the element slot at `offset` of `a`, `None` for null.
    fn at(&self, a: &NdArray, offset: usize) -> Option<usize> {
        // SAFETY: the tests pass offsets of object elements.
        let o = unsafe { ObjectRef::load(a.data_ptr().add(offset)) };
        self.0.iter().position(|x| x.as_raw() == o.as_raw())
    }
    fn store(&self, i: usize, a: &NdArray, offset: usize) {
        // SAFETY: as above.
        unsafe { self.0[i].clone().store(a.data_ptr().add(offset)) };
    }
}

fn structure(fields: &[(&str, DType, usize)], itemsize: usize) -> DType {
    let field = |(name, dtype, offset): &(&str, DType, usize)| Field {
        name: (*name).into(),
        title: None,
        dtype: dtype.clone(),
        offset: *offset,
    };
    // SAFETY: the tests describe disjoint fields within `itemsize`.
    unsafe { DType::struct_unchecked(fields.iter().map(field).collect(), itemsize, 1, false) }
}

#[test]
fn structures_share_objects() {
    let objects = Objects::new(6);
    let from = structure(&[("a", DType::OBJECT, 0), ("b", DType::I32, 8)], 12);
    let to = structure(&[("x", DType::OBJECT, 5), ("y", DType::F64, 13)], 21);
    let (src, dst) = (NdArray::zeros(3, &from).unwrap(), NdArray::zeros(3, &to).unwrap());
    for i in 0..3 {
        objects.store(i, &src, 12 * i);
        objects.store(3 + i, &dst, 21 * i + 5);
    }
    assert_eq!(objects.counts(), [1; 6]);
    copy(&src, &dst, CastOpts::default()).unwrap();
    assert_eq!(objects.counts(), [2, 2, 2, 0, 0, 0]);
    assert_eq!(objects.at(&dst, 5 + 21), Some(1));
    // Equal dtypes: again one reference per element, also onto itself.
    let same = NdArray::zeros(3, &to).unwrap();
    copy(&dst, &same, CastOpts::default()).unwrap();
    assert_eq!(objects.counts(), [3, 3, 3, 0, 0, 0]);
    let kernel = cast::get_cast(&to, &to, CastOpts::default()).unwrap();
    // SAFETY: elements may be converted where they are.
    unsafe { kernel.call(same.data_ptr(), 21, same.data_ptr(), 21, 3) }.unwrap();
    assert_eq!(objects.counts(), [3, 3, 3, 0, 0, 0]);
    drop((src, dst, same));
    assert_eq!(objects.counts(), [0; 6]);
}

#[test]
fn fields_change_places_in_place() {
    let objects = Objects::new(4);
    let from = structure(&[("a", DType::OBJECT, 0), ("b", DType::OBJECT, 8)], 16);
    let to = structure(&[("a", DType::OBJECT, 8), ("b", DType::OBJECT, 0)], 16);
    let a = NdArray::zeros(2, &from).unwrap();
    for i in 0..4 {
        objects.store(i, &a, 8 * i);
    }
    let kernel = cast::get_cast(&from, &to, CastOpts::default()).unwrap();
    // SAFETY: elements of one size may be converted where they are.
    unsafe { kernel.call(a.data_ptr(), 16, a.data_ptr(), 16, 2) }.unwrap();
    assert_eq!([0, 8, 16, 24].map(|at| objects.at(&a, at)), [Some(1), Some(0), Some(3), Some(2)]);
    assert_eq!(objects.counts(), [1; 4]);
}

#[test]
fn subarrays_of_objects() {
    let sub = |shape: &[usize]| {
        let dtype = DType::subarray(DType::OBJECT, shape).unwrap();
        let size = dtype.itemsize();
        structure(&[("a", dtype, 0)], size)
    };
    // From, to, and which source object ends where.
    let cases: [(&[usize], &[usize], &[Option<usize>]); 5] = [
        (&[2], &[2], &[Some(0), Some(1)]),
        (&[1], &[3], &[Some(0), Some(0), Some(0)]),
        (&[3], &[2], &[Some(0), Some(1)]),
        (&[2], &[4], &[Some(0), Some(1), None, None]),
        (&[2, 1], &[3, 2], &[Some(0), Some(0), Some(1), Some(1), None, None]),
    ];
    for (from, to, expected) in cases {
        let objects = Objects::new(12);
        let (src, dst) =
            (NdArray::zeros(1, sub(from)).unwrap(), NdArray::zeros(1, sub(to)).unwrap());
        for i in 0..from.iter().product() {
            objects.store(i, &src, 8 * i);
        }
        for i in 0..expected.len() {
            objects.store(6 + i, &dst, 8 * i);
        }
        copy(&src, &dst, CastOpts::default()).unwrap();
        let found: Vec<_> = (0..expected.len()).map(|i| objects.at(&dst, 8 * i)).collect();
        assert_eq!(found, expected, "{from:?} to {to:?}");
        // The old objects are gone.
        assert_eq!(objects.counts()[6..], [0; 6]);
        drop((src, dst));
        assert_eq!(objects.counts(), [0; 12]);
    }
}

#[test]
fn an_error_ends_the_loop() {
    // Aligned like integers.
    let text = [*b"12", *b"34", *b"56", *b"7x"].map(u16::from_ne_bytes);
    for order in [ByteOrder::Native, ByteOrder::Swapped] {
        let to = DType::I16.with_byteorder(order);
        let mut out = [0x7777i16; 5];
        let kernel = cast::get_cast(&DType::bytes(2), &to, CastOpts::default()).unwrap();
        let (src, dst) = (text.as_ptr() as *const u8, out.as_mut_ptr() as *mut u8);
        // SAFETY: four elements of two characters.
        let e = unsafe { kernel.call(src, 2, dst, 2, 4) }.unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Value);
        // Swapped numbers go through a buffer, whose block is lost.
        let done = if order == ByteOrder::Native { [12, 34, 56] } else { [0x7777; 3] };
        assert_eq!(out[..3], done);
        assert_eq!(out[3..], [0x7777; 2]);
    }
}

#[test]
fn empty_subarrays_with_long_dimensions() {
    let long = i32::MAX as usize;
    let empty = DType::subarray(DType::F64, &[0, long, long, long]).unwrap();
    let four = DType::subarray(DType::F64, &[1, 1, 2, 2]).unwrap();
    let (none, mut out) = ([0f64; 0], [7.0; 4]);
    let call = |from, to, out: &mut [f64]| {
        let kernel = cast::get_cast(from, to, CastOpts::default()).unwrap();
        // SAFETY: one element, which has no bytes on one side.
        unsafe { kernel.call(none.as_ptr().cast(), 0, out.as_mut_ptr().cast(), 0, 1) }.unwrap();
    };
    call(&empty, &empty, &mut out);
    assert_eq!(out, [7.0; 4]);
    call(&empty, &four, &mut out);
    assert_eq!(out, [0.0; 4]);
}

#[test]
#[cfg_attr(miri, ignore)] // Miri has no floating point flags.
fn one_element() {
    let convert = |v: f64, to: &DType| {
        let mut out = [0u8; 8];
        // SAFETY: `out` has room for the elements asked for here.
        unsafe { cast::cast_raw(&DType::F64, to, &v as *const f64 as *const u8, out.as_mut_ptr()) }
            .map(|()| out)
    };
    assert_eq!(convert(-3.9, &DType::I32).unwrap()[..4], (-3i32).to_ne_bytes());
    assert_eq!(convert(2.5, &DType::bytes(5)).unwrap()[..5], *b"2.5\0\0");
    adapt::install_warnings_handler();
    adapt::begin_warnings();
    assert_eq!(convert(1e300, &DType::F32).unwrap()[..4], f32::INFINITY.to_ne_bytes());
    let warnings = adapt::end_warnings();
    assert_eq!(warnings, [("RuntimeWarning".into(), "overflow encountered in cast".into())]);
    let e = raising(|| convert(f64::NAN, &DType::I8)).unwrap_err();
    assert_eq!(e.to_string(), "invalid value encountered in cast");
}

#[test]
fn layouts_agree() {
    let mut dtypes = vec![DType::BOOL, DType::I8, DType::U16, DType::I32, DType::U32, DType::I64];
    dtypes.extend([DType::F16, DType::F32, DType::F64, DType::C64, DType::C128]);
    dtypes.extend([DType::bytes(3), DType::str_(2), DType::void(5)]);
    dtypes.push(DType::subarray(DType::I16, &[2]).unwrap());
    dtypes.push(structure(&[("a", DType::F32, 1), ("b", DType::bytes(2), 6)], 9));
    let swapped = dtypes.iter().map(|d| d.with_byteorder(ByteOrder::Swapped)).collect::<Vec<_>>();
    dtypes.extend(swapped);
    adapt::install_warnings_handler();
    adapt::begin_warnings();
    // Miri is slow.
    const N: usize = if cfg!(miri) { 5 } else { 17 };
    for from in &dtypes {
        // Text that is a number, or zeros.
        let mut text = vec![0u8; from.itemsize()];
        if matches!(from.num(), TypeNum::String | TypeNum::Unicode) {
            let at = if from.is_swapped() { 3 } else { 0 };
            text[at] = b'7';
        }
        for to in &dtypes {
            let Some(_) = cast::cast_info(from, to).unwrap() else { continue };
            let Ok(kernel) = cast::get_cast(from, to, CastOpts::default()) else { continue };
            let convert = |gap: usize, offset: usize| {
                let (f, t) = (from.itemsize() + gap, to.itemsize() + gap);
                let (mut src, mut dst) = (vec![0u8; f * N + offset], vec![0u8; t * N + offset]);
                for i in 0..N {
                    src[offset + i * f..][..text.len()].copy_from_slice(&text);
                }
                let (s, d) = (src.as_ptr(), dst.as_mut_ptr());
                // SAFETY: both vectors hold `N` elements at these strides.
                unsafe { kernel.call(s.add(offset), f as isize, d.add(offset), t as isize, N) }
                    .map_err(|e| e.to_string())?;
                Ok::<_, String>(
                    (0..N)
                        .flat_map(|i| dst[offset + i * t..][..to.itemsize()].to_vec())
                        .collect::<Vec<_>>(),
                )
            };
            let expected = convert(0, 0);
            for (gap, offset) in [(0, 1), (3, 0), (3, 1)] {
                assert_eq!(convert(gap, offset), expected, "{from:?} to {to:?}, {gap}, {offset}");
            }
        }
    }
    adapt::end_warnings();
}
