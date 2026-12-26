//! Registered dtypes, for which the class provides the operations.

use std::cmp::Ordering;

use rustynumpy_core::cast::{CastInfo, CastLoop, CastOpts};
use rustynumpy_core::dtype::{ByteOrder, DType, DTypeClass, Field, UserClass, UserDType};
use rustynumpy_core::dtype_ops::{
    DTypeOps, count_nonzero_run, dtype_ops, elements_equal, is_true, require_order, sort_order,
};
use rustynumpy_core::{Result, bail};

/// 32-bit integers that are ordered by magnitude and have no default operations.
struct Magnitude {
    ops: DTypeOps,
    /// Can byte orders be converted?
    casts: bool,
}

unsafe fn load(dtype: &DType, p: *const u8) -> u32 {
    assert!(!dtype.is_swapped(), "operations get native elements");
    unsafe { (p as *const i32).read_unaligned() }.unsigned_abs()
}
unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    unsafe { Ok(load(dtype, a).cmp(&load(dtype, b))) }
}
unsafe fn argmax(dtype: &DType, p: *const u8, stride: isize, n: usize) -> Result<usize> {
    let key = |&i: &usize| unsafe { load(dtype, p.wrapping_offset(i as isize * stride)) };
    Ok((0..n).rev().max_by_key(key).unwrap())
}
unsafe fn swap(s: *const u8, ss: isize, d: *mut u8, ds: isize, n: usize) -> Result<()> {
    for i in 0..n as isize {
        unsafe {
            let x = (s.wrapping_offset(i * ss) as *const u32).read_unaligned();
            (d.wrapping_offset(i * ds) as *mut u32).write_unaligned(x.swap_bytes());
        }
    }
    Ok(())
}

impl UserDType for Magnitude {
    fn class_name(&self) -> &str {
        "magnitude"
    }
    fn name(&self, _: &DType) -> String {
        "magnitude".into()
    }
    fn kind(&self) -> char {
        'V'
    }
    fn char(&self) -> char {
        'r'
    }
    fn itemsize(&self) -> usize {
        4
    }
    fn alignment(&self) -> usize {
        4
    }
    fn cast_info(&self, _: &DType, _: DTypeClass, _: Option<&DType>) -> Result<Option<CastInfo>> {
        Ok(None)
    }
    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        if !self.casts || from.class() != to.class() {
            bail!(Type, "no such cast");
        }
        Ok(CastLoop::direct(swap))
    }
    fn promote(&self, _: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(None)
    }
    fn ops(&self) -> &DTypeOps {
        &self.ops
    }
}

fn register_with(ops: DTypeOps, casts: bool) -> DType {
    UserClass::register(Box::leak(Box::new(Magnitude { ops, casts }))).unwrap().dtype(None)
}
fn register(ops: DTypeOps) -> DType {
    register_with(ops, true)
}

/// Truth that depends on the byte order: numbers above 99.
unsafe fn nonzero(dtype: &DType, p: *const u8) -> Result<bool> {
    Ok(unsafe { load(dtype, p) } > 99)
}

#[test]
fn truth_of_swapped_elements() {
    let numbers = [0i32, 5, 100, -100, 1 << 24].map(i32::swap_bytes);
    let p = |i: usize| numbers.as_ptr().wrapping_add(i) as *const u8;
    let truth = |dtype: &DType| [0, 1, 2, 3, 4].map(|i| unsafe { is_true(dtype, p(i)) }.unwrap());
    let own = register(DTypeOps { nonzero: Some(nonzero), ..Default::default() });
    let own = own.with_byteorder(ByteOrder::Swapped);
    assert_eq!(truth(&own), [false, false, true, true, true]);
    assert_eq!(unsafe { count_nonzero_run(&own, p(4), -4, 5) }.unwrap(), 3);
    // The default looks at the bytes and needs no conversion.
    let default = register_with(DTypeOps::default(), false).with_byteorder(ByteOrder::Swapped);
    assert_eq!(truth(&default), [false, true, true, true, true]);
}

#[test]
fn registered_dtypes() {
    let native =
        register(DTypeOps { compare: Some(compare), argmax: Some(argmax), ..Default::default() });
    let swapped = native.with_byteorder(ByteOrder::Swapped);
    for dtype in [native, swapped] {
        // One byte in front makes the elements unaligned.
        let mut bytes = vec![0u8];
        for x in [3i32, -7, 0, 7, 1] {
            let x = if dtype.is_swapped() { x.swap_bytes() } else { x };
            bytes.extend(x.to_ne_bytes());
        }
        let p = |i: usize| bytes.as_ptr().wrapping_add(1 + 4 * i);
        let ops = dtype_ops(&dtype);
        assert!(ops.argmin.is_none());
        unsafe {
            assert_eq!(ops.argmax.unwrap()(&dtype, p(0), 4, 5).unwrap(), 1);
            assert_eq!(ops.argmax.unwrap()(&dtype, p(4), -8, 3).unwrap(), 2);
            let order = require_order(&dtype).unwrap();
            assert_eq!(order.compare(p(0), p(1)).unwrap(), Ordering::Less);
            assert!(elements_equal(&dtype, p(1), p(3)).unwrap());
            assert!(!elements_equal(&dtype, p(1), p(2)).unwrap());
            let truth: Vec<bool> = (0..5).map(|i| is_true(&dtype, p(i)).unwrap()).collect();
            assert_eq!(truth, [true, true, false, true, true]);
        }
    }
}

#[test]
fn dtypes_without_order() {
    let dtype = register(DTypeOps::default());
    assert!(sort_order(&dtype).is_none());
    let error = require_order(&dtype).err().unwrap();
    assert_eq!(error.message(), "type does not have compare function");
    let field =
        |name: &str, dtype: DType, offset| Field { name: name.into(), title: None, dtype, offset };
    let fields = vec![field("a", DType::I32, 0), field("b", dtype.clone(), 4)];
    let record = unsafe { DType::struct_unchecked(fields, 8, 1, false) };
    let compare = dtype_ops(&record).compare.unwrap();
    let (x, y) = ([1i32, 2], [2i32, 2]);
    let (x, y) = (x.as_ptr() as *const u8, y.as_ptr() as *const u8);
    unsafe {
        // The field without order is only reached if the first ones are equal.
        assert_eq!(compare(&record, x, y).unwrap(), Ordering::Less);
        let error = compare(&record, x, x).unwrap_err();
        assert_eq!(error.message(), format!("dtype {dtype} does not support comparison"));
        assert_eq!(error.kind().python_name(), "TypeError");
    }
}
