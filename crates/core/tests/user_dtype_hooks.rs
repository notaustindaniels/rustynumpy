//! What a registered dtype can offer besides casts and [`DTypeOps`]: `np.arange`, `byteswap`, an
//! order for sorting alone, products, and conversions that make it the same as a dtype of NumPy.

use std::cmp::Ordering;

use rustynumpy_core::cast::{CastInfo, CastLevel, CastLoop, CastOpts, copy_loop};
use rustynumpy_core::create::{ArangeOpts, arange_with};
use rustynumpy_core::dtype::{
    DType, DTypeClass, DotKernels, FillFn, TypeNum, UserClass, UserDType,
};
use rustynumpy_core::dtype_ops::{CompareFn, DTypeOps};
use rustynumpy_core::linear::products::{correlate, dot, inner, vdot};
use rustynumpy_core::sorting::{SortOpts, argpartition, argsort, lexsort, sort, sort_with};
use rustynumpy_core::ufunc::LoopCtx;
use rustynumpy_core::{Error, NdArray, Result, s};

/// `int32` under another name, with or without the extras.
struct Number {
    name: &'static str,
    swap_unit: Option<usize>,
    extras: bool,
}

/// The largest first.
unsafe fn compare(_: &DType, a: *const u8, b: *const u8) -> Result<Ordering> {
    let load = |p: *const u8| unsafe { p.cast::<i32>().read_unaligned() };
    Ok(load(b).cmp(&load(a)))
}

/// Doubles the step each time, which shows that this function was called.
unsafe fn fill(_: &DType, p: *mut u8, n: usize) -> Result<()> {
    // SAFETY: up to the caller.
    unsafe {
        let p = p.cast::<i32>();
        for i in 2..n {
            let (a, b) = (p.add(i - 2).read_unaligned(), p.add(i - 1).read_unaligned());
            p.add(i).write_unaligned(b + 2 * (b - a));
        }
    }
    Ok(())
}

/// `n` products from two addresses with steps. The sign of the sum shows that this function was
/// called.
unsafe fn negative_sum(n: usize, a: (*mut u8, isize), b: (*mut u8, isize)) -> i32 {
    let load = |(p, step): (*mut u8, isize), i: usize| {
        let p = p.wrapping_offset(i as isize * step).cast::<i32>();
        // SAFETY: up to the caller.
        unsafe { p.read_unaligned() }
    };
    -(0..n).map(|i| load(a, i) * load(b, i)).sum::<i32>()
}

/// `(n),(n)->()`
unsafe fn vectors(_: &LoopCtx, p: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    for i in 0..dims[0] {
        let at = |k: usize| p[k].wrapping_offset(i as isize * steps[k]);
        // SAFETY: up to the caller.
        unsafe {
            let sum = negative_sum(dims[1], (at(0), steps[3]), (at(1), steps[4]));
            at(2).cast::<i32>().write_unaligned(sum);
        }
    }
    Ok(())
}

/// `(m,n),(n,p)->(m,p)`
unsafe fn matrices(_: &LoopCtx, p: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    assert_eq!(dims[0], 1);
    let core = &steps[3..];
    let at = |k: usize, i: isize| p[k].wrapping_offset(i);
    for (i, j) in (0..dims[1] as isize).flat_map(|i| (0..dims[3] as isize).map(move |j| (i, j))) {
        // SAFETY: up to the caller.
        unsafe {
            let (row, column) = ((at(0, i * core[0]), core[1]), (at(1, j * core[3]), core[2]));
            let sum = negative_sum(dims[2], row, column);
            at(2, i * core[4] + j * core[5]).cast::<i32>().write_unaligned(sum);
        }
    }
    Ok(())
}

impl UserDType for Number {
    fn class_name(&self) -> &str {
        self.name
    }
    fn name(&self, _: &DType) -> String {
        self.name.into()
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
        given: Option<&DType>,
    ) -> Result<Option<CastInfo>> {
        let is_long = |class: DTypeClass| class.type_num() == Some(TypeNum::Long);
        let known = |class: DTypeClass| matches!(class.type_num(), None | Some(TypeNum::Int));
        // `arange` calculates with `int64`, of which the first four bytes are kept.
        let level = match self.extras {
            _ if is_long(from.class()) => CastLevel::Unsafe,
            true => CastLevel::No,
            false => CastLevel::Safe,
        };
        let to = given.cloned().unwrap_or_else(|| to.default_dtype());
        let exists = (known(from.class()) || is_long(from.class())) && known(to.class());
        Ok(exists.then(|| CastInfo::new(to, level)))
    }
    fn cast_loop(&self, _: &DType, _: &DType, _: CastOpts) -> Result<CastLoop> {
        Ok(copy_loop(4))
    }
    fn promote(&self, own: &DType, _: &DType) -> Result<Option<DType>> {
        Ok(Some(own.clone()))
    }
    fn ops(&self) -> &DTypeOps {
        const NONE: &DTypeOps =
            &DTypeOps { compare: None, nonzero: None, argmax: None, argmin: None };
        NONE
    }
    fn swap_unit(&self) -> Option<usize> {
        self.swap_unit
    }
    fn sort_loop(&self) -> Option<CompareFn> {
        self.extras.then_some(compare)
    }
    fn dot(&self) -> Option<DotKernels> {
        self.extras.then_some(DotKernels { dot: vectors, matrix: matrices })
    }
    fn fill(&self) -> Option<FillFn> {
        self.extras.then_some(fill)
    }
}

fn register(name: &'static str, swap_unit: Option<usize>, extras: bool) -> DType {
    let class: &'static Number = Box::leak(Box::new(Number { name, swap_unit, extras }));
    UserClass::register(class).unwrap().dtype(None)
}

fn message<T: std::fmt::Debug>(result: Result<T>) -> String {
    let error: Error = result.unwrap_err();
    format!("{}: {}", error.kind().python_name(), error.message())
}

fn arange(start: i64, stop: i64, step: i64, dtype: &DType) -> Result<NdArray> {
    let opts = ArangeOpts { dtype: Some(dtype.clone()), ..Default::default() };
    arange_with(start, stop, step, &opts)
}

fn values(a: &NdArray) -> Vec<i32> {
    a.view_dtype(DType::I32).unwrap().to_vec().unwrap()
}

#[test]
fn a_dtype_with_everything() {
    let dtype = register("rich", Some(2), true);
    let a = NdArray::from_vec(vec![3i32, 9, 1, 4]).view_dtype(&dtype).unwrap();

    // Sorting has an order, but nothing else may use it.
    assert_eq!(values(&sort(&a, -1).unwrap()), [9, 4, 3, 1]);
    assert_eq!(argsort(&a, -1).unwrap().to_vec::<i64>().unwrap(), [1, 3, 0, 2]);
    let stable = SortOpts { stable: Some(true), ..Default::default() };
    assert_eq!(values(&sort_with(&a, -1, &stable).unwrap()), [9, 4, 3, 1]);
    let descending = SortOpts { descending: Some(true), ..Default::default() };
    assert_eq!(message(sort_with(&a, -1, &descending)), "RuntimeError: unsupported sort kind");
    let error = "TypeError: type does not have compare function";
    assert_eq!(message(argpartition(&a, 1, -1)), error);
    assert_eq!(
        message(lexsort(&[&a], -1)),
        "TypeError: item 0 type does not have compare function"
    );
    assert!(a.searchsorted(&a).is_err());

    assert_eq!(values(&arange(0, 5, 1, &dtype).unwrap()), [0, 1, 3, 7, 15]);
    assert_eq!(values(&arange(4, 6, 1, &dtype).unwrap()), [4, 5]);
    assert_eq!(values(&a.byteswap(false).unwrap()), [3 << 8, 9 << 8, 1 << 8, 4 << 8]);

    // The conversion to `int32` has nothing to do, so the dtypes are equal in both directions.
    assert!(dtype.is_equivalent(&DType::I32) && DType::I32.is_equivalent(&dtype));
    assert!(!dtype.is_equivalent(&DType::U32) && !DType::F64.is_equivalent(&dtype));
    assert!(!dtype.is_equivalent(&DType::void(4)));
}

#[test]
fn products() {
    let rich = register("factors", None, true);
    let make = |values: Vec<i32>| NdArray::from_vec(values).view_dtype(&rich).unwrap();
    let (a, b) = (make(vec![1, 2, 3]), make(vec![4, 5, 6]));
    assert_eq!(values(&dot(&a, &b).unwrap()), [-32]);
    assert_eq!(values(&dot(a.i(s![..;-1]).unwrap(), &b).unwrap()), [-28]);
    assert_eq!(values(&vdot(&a, &b).unwrap()), [-32]);
    assert_eq!(values(&inner(&a, &b).unwrap()), [-32]);
    assert_eq!(values(&correlate(&a, make(vec![1, 10])).unwrap()), [-21, -32]);
    let matrix = make((0..6).collect()).reshape([2, 3]).unwrap();
    assert_eq!(values(&dot(&matrix, &a).unwrap()), [-8, -26]);
    let square = dot(&matrix, matrix.t()).unwrap();
    assert_eq!((square.shape(), values(&square)), (&[2, 2][..], vec![-5, -14, -14, -50]));

    let poor = register("no factors", None, false);
    let a = NdArray::from_vec(vec![1i32, 2]).view_dtype(&poor).unwrap();
    assert!(dot(&a, &a).is_err() && vdot(&a, &a).is_err() && correlate(&a, &a).is_err());
}

#[test]
fn a_dtype_without_extras() {
    let dtype = register("poor", None, false);
    let a = NdArray::from_vec(vec![3i32, 9]).view_dtype(&dtype).unwrap();
    assert_eq!(message(sort(&a, -1)), "TypeError: type does not have compare function");
    let error = "TypeError: arange() not supported for inputs with DType <class 'poor'>.";
    assert_eq!(message(arange(0, 5, 1, &dtype)), error);
    let error = "TypeError: dtype poor does not implement copyswap";
    assert_eq!(message(a.byteswap(false)), error);
    assert!(!dtype.is_equivalent(&DType::I32));

    let same = register("unswapped", Some(0), false);
    let a = a.view_dtype(&same).unwrap();
    assert_eq!(values(&a.byteswap(false).unwrap()), [3, 9]);
}

#[test]
fn void_has_no_conversions() {
    let dtype = register("opaque", None, true);
    let error = "ValueError: No cast function available.";
    let a = NdArray::from_vec(vec![3i32, 9]).view_dtype(&dtype).unwrap();
    assert_eq!(message(a.astype(DType::void(4))), error);
    let bytes = NdArray::zeros(2, DType::void(4)).unwrap();
    assert_eq!(message(bytes.astype(&dtype)), error);
}
