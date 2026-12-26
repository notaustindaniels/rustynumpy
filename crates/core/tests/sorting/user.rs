//! Registered dtypes, whose class provides the order.

use std::cmp::Ordering;

use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts, copy_loop};
use rustynumpy_core::dtype::{ByteOrder, DType, DTypeClass, Field, UserClass, UserDType};
use rustynumpy_core::dtype_ops::DTypeOps;
use rustynumpy_core::sorting::{
    SortOpts, argpartition, argsort, argsort_with, lexsort, sort, sort_with,
};
use rustynumpy_core::{Error, NdArray, Result, bail};

/// 32-bit integers that are ordered by magnitude. 99 cannot be compared.
struct Magnitude {
    ops: DTypeOps,
}

unsafe fn compare(dtype: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    assert!(!dtype.is_swapped(), "operations get native elements");
    let load = |p: *const u8| unsafe { p.cast::<i32>().read_unaligned() }.unsigned_abs();
    let (a, b) = (load(a), load(b));
    if a == 99 || b == 99 {
        bail!(Value, "99 has no order");
    }
    Ok(a.cmp(&b))
}

unsafe fn swap(s: *const u8, ss: isize, d: *mut u8, ds: isize, n: usize) -> Result<()> {
    for i in 0..n as isize {
        unsafe {
            let x = s.wrapping_offset(i * ss).cast::<u32>().read_unaligned();
            d.wrapping_offset(i * ds).cast::<u32>().write_unaligned(x.swap_bytes());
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
    fn cast_info(
        &self,
        from: &DType,
        to: DTypeClass,
        _: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        Ok((from.class() == to).then(|| CastInfo::new(from.to_native(), CastLevel::Equiv)))
    }
    fn cast_loop(&self, from: &DType, to: &DType, _: CastOpts) -> Result<CastLoop> {
        Ok(if from.is_swapped() == to.is_swapped() { copy_loop(4) } else { CastLoop::direct(swap) })
    }
    fn promote(&self, a: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(Some(a.to_native()))
    }
    fn ops(&self) -> &DTypeOps {
        &self.ops
    }
}

fn register(ops: DTypeOps) -> DType {
    UserClass::register(Box::leak(Box::new(Magnitude { ops }))).unwrap().dtype(None)
}

/// Array of the dtype, which can be byte-swapped.
fn array(values: &[i32], dtype: &DType) -> NdArray {
    let a = NdArray::zeros(values.len(), dtype).unwrap();
    for (i, &v) in values.iter().enumerate() {
        let v = if dtype.is_swapped() { v.swap_bytes() } else { v };
        // SAFETY: an element of the array.
        unsafe { a.ptr_at(&[i]).unwrap().cast::<i32>().write(v) };
    }
    a
}

fn values(a: &NdArray) -> Vec<i32> {
    let load = |i| unsafe { a.ptr_at(&[i]).unwrap().cast::<i32>().read() };
    let native = |v: i32| if a.dtype().is_swapped() { v.swap_bytes() } else { v };
    (0..a.size()).map(|i| native(load(i))).collect()
}

fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
    let e: Error = result.unwrap_err();
    format!("{}: {}", e.kind().python_name(), e.message())
}

fn descending() -> SortOpts {
    SortOpts { descending: Some(true), ..Default::default() }
}

#[test]
fn ordered_by_the_class() {
    let native = register(DTypeOps { compare: Some(compare), ..Default::default() });
    for dtype in [native.clone(), native.with_byteorder(ByteOrder::Swapped)] {
        let a = array(&[5, -3, 0, 3, -7, 1], &dtype);
        let stable = SortOpts { stable: Some(true), ..Default::default() };
        assert_eq!(values(&sort_with(&a, -1, &stable).unwrap()), [0, 1, -3, 3, 5, -7]);
        let idx = argsort_with(&a, -1, &stable).unwrap();
        assert_eq!(idx.to_vec::<i64>().unwrap(), [2, 5, 1, 3, 0, 4]);
        let back = a.i(rustynumpy_core::s![..;-1]).unwrap();
        assert_eq!(values(&sort(&back, -1).unwrap()), [0, 1, 3, -3, 5, -7]);
        assert_eq!(argpartition(&a, 0, -1).unwrap().to_vec::<i64>().unwrap()[0], 2);
        let ordered = sort(&a, -1).unwrap();
        let places = ordered.searchsorted(&a).unwrap();
        assert_eq!(places.to_vec::<i64>().unwrap(), [4, 2, 0, 2, 5, 1]);
        a.sort(0).unwrap();
        assert_eq!(values(&a).map_abs(), [0, 1, 3, 3, 5, 7]);
        // NumPy has no function for this, and says so before it looks at the axis of `argsort`.
        let error = "TypeError: no current sort function meets the requirements";
        assert_eq!(message(sort_with(&a, -1, &descending())), error);
        let error = "TypeError: no current argsort function meets the requirements";
        assert_eq!(message(argsort_with(&a, 7, &descending())), error);
    }
    let a = array(&[5, -3, 0], &native);
    assert_eq!(lexsort(&[&a], -1).unwrap().to_vec::<i64>().unwrap(), [2, 1, 0]);
}

fn field(name: &str, dtype: DType, offset: usize) -> Field {
    Field { name: name.into(), title: None, dtype, offset }
}

trait MapAbs {
    fn map_abs(self) -> Vec<i32>;
}
impl MapAbs for Vec<i32> {
    fn map_abs(self) -> Vec<i32> {
        self.into_iter().map(i32::abs).collect()
    }
}

#[test]
fn without_order() {
    let dtype = register(DTypeOps::default());
    let a = array(&[2, 1], &dtype);
    let error = "TypeError: type does not have compare function";
    assert_eq!(message(sort(&a, -1)), error);
    assert_eq!(message(sort_with(&a, -1, &descending())), error);
    assert_eq!(message(argsort(&a, 7)), error);
    assert_eq!(message(a.partition(0, -1)), error);
    assert_eq!(
        message(a.partition(0, 7)),
        "AxisError: axis 7 is out of bounds for array of dimension 1"
    );
    assert_eq!(message(argpartition(&a, 0, 7)), error);
    assert_eq!(message(a.searchsorted(&a)), "TypeError: compare not supported for type");
    let numbers = NdArray::from_vec(vec![1i32, 2]);
    let error = "TypeError: item 1 type does not have compare function";
    assert_eq!(message(lexsort(&[&numbers, &a], -1)), error);
    // Even a single element is refused.
    assert!(sort(&a.i(0..1).unwrap(), -1).is_err());

    // A field without order matters only if the ones before are equal.
    let record = DType::structured(
        vec![field("a", DType::I32, 0), field("b", dtype.clone(), 4)],
        8,
        4,
        false,
    )
    .unwrap();
    let rows = NdArray::zeros(2, record).unwrap();
    let error = format!("TypeError: dtype {dtype} does not support comparison");
    assert_eq!(message(sort(&rows, -1)), error);
    assert_eq!(message(rows.argsort(-1)), error);
    rows.field_view("a").unwrap().assign(&numbers).unwrap();
    assert!(sort(&rows, -1).is_ok());
    let order = Some(vec!["b".to_owned()]);
    let opts = SortOpts { order, ..Default::default() };
    assert_eq!(message(sort_with(&rows, -1, &opts)), error);
}

#[test]
fn failing_order() {
    let dtype = register(DTypeOps { compare: Some(compare), ..Default::default() });
    let a = array(&[3, 2, 99, 1, 0], &dtype);
    assert_eq!(message(a.argsort(-1)), "ValueError: 99 has no order");
    assert_eq!(message(lexsort(&[&a], -1)), "ValueError: 99 has no order");
    assert_eq!(message(a.sort(-1)), "ValueError: 99 has no order");
    let mut left = values(&a);
    left.sort();
    assert_eq!(left, [0, 1, 2, 3, 99]);
}
