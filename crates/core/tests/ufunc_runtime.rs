//! What golden tests cannot reach through Python: loops and promoters added at run time,
//! ufuncs with own loops, loops that fail, memory of temporary operands, and the
//! treatment of floating point errors. Messages are those of NumPy 2.5.3
//! (`umath/dispatching.cpp`, `umath/ufunc_object.c`, `umath/extobj.c`).

use std::cell::RefCell;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, LazyLock, Mutex};

use rustynumpy_core::args::{Casting, Order};
use rustynumpy_core::array::stride_tricks::as_strided;
use rustynumpy_core::dtype::{ByteOrder, ClassPattern, DTypeClass, TypeNum};
use rustynumpy_core::element::c128;
use rustynumpy_core::error::{ErrorKind, Result};
use rustynumpy_core::errstate::{self, ErrCall, ErrMode, ErrState};
use rustynumpy_core::operand::Operand;
use rustynumpy_core::ufunc::{
    Classes, DTypeArg, Identity, LoopCtx, LoopData, LoopDef, LoopFlags, ResolveOpts, UFunc,
    UFuncOpts, table,
};
use rustynumpy_core::{DType, NdArray, bail, s, warnings};
use rustynumpy_math::fpe::FpFlags;

const D: DTypeClass = DTypeClass::Concrete(TypeNum::Double);
const F: DTypeClass = DTypeClass::Concrete(TypeNum::Float);
const L: DTypeClass = DTypeClass::Concrete(TypeNum::Long);
const Z: DTypeClass = DTypeClass::Concrete(TypeNum::CDouble);

/// Read element `i` of operand `k`.
unsafe fn at<T: Copy>(args: &[*mut u8], steps: &[isize], k: usize, i: usize) -> T {
    // SAFETY: the caller stays within the `dims` of the loop.
    unsafe { (args[k].offset(steps[k] * i as isize) as *const T).read_unaligned() }
}
unsafe fn put<T>(args: &[*mut u8], steps: &[isize], k: usize, i: usize, v: T) {
    // SAFETY: as in `at`.
    unsafe { (args[k].offset(steps[k] * i as isize) as *mut T).write_unaligned(v) }
}

/// `(a + b, a - b)`; fails at the first `a` that is not a number.
unsafe fn sum_and_difference(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    for i in 0..dims[0] {
        unsafe {
            let (a, b): (f64, f64) = (at(args, steps, 0, i), at(args, steps, 1, i));
            if a.is_nan() {
                bail!(Value, "not a number");
            }
            put(args, steps, 2, i, a + b);
            put(args, steps, 3, i, a - b);
        }
    }
    Ok(())
}

/// `10 a + b` for `f64`.
unsafe fn tens(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    for i in 0..dims[0] {
        unsafe {
            let (a, b): (f64, f64) = (at(args, steps, 0, i), at(args, steps, 1, i));
            put(args, steps, 2, i, 10.0 * a + b);
        }
    }
    Ok(())
}

/// Always 7.
unsafe fn seven(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    for i in 0..dims[0] {
        unsafe { put(args, steps, 2, i, 7.0f64) };
    }
    Ok(())
}

fn both() -> UFunc {
    let row = LoopDef::new([D; 4], sum_and_difference).flags(LoopFlags::NO_FPE);
    UFunc::new("both", 2, 2, Identity::None, None, vec![row]).unwrap()
}

fn of(name: &str, func: rustynumpy_core::ufunc::LoopFn) -> UFunc {
    UFunc::new(name, 2, 1, Identity::None, None, vec![LoopDef::new([D; 3], func)]).unwrap()
}

fn two(f: &UFunc, a: &NdArray, b: &NdArray) -> Result<NdArray> {
    f.call([a.into(), b.into()])
}

fn list<T: rustynumpy_core::Element>(a: &NdArray) -> Vec<T> {
    a.to_vec().unwrap()
}

#[test]
fn several_outputs() {
    let f = both();
    let a = NdArray::from_shape_vec([2, 1], vec![10.0, 20.0]).unwrap();
    let b = NdArray::from_vec(vec![1i32, 2, 3]);
    let out = f.call_with(&[(&a).into(), (&b).into()], &UFuncOpts::default()).unwrap();
    assert_eq!(out.len(), 2);
    assert_eq!(out[0].shape(), [2, 3]);
    assert_eq!(list::<f64>(&out[0]), [11.0, 12.0, 13.0, 21.0, 22.0, 23.0]);
    assert_eq!(list::<f64>(&out[1]), [9.0, 8.0, 7.0, 19.0, 18.0, 17.0]);

    // One output given, in another dtype and overlapping an input.
    let c = NdArray::from_vec(vec![1f32, 2.0, 3.0]);
    let opts = UFuncOpts { out: [None, Some(c.clone())].into_iter().collect(), ..<_>::default() };
    let out = f.call_with(&[(&c).into(), 1.0.into()], &opts).unwrap();
    assert_eq!(list::<f64>(&out[0]), [2.0, 3.0, 4.0]);
    assert_eq!(out[1].data_ptr(), c.data_ptr());
    assert_eq!(list::<f32>(&c), [0.0, 1.0, 2.0]);
}

#[test]
fn a_failing_loop_stops_the_call() {
    let f = both();
    let mut v = vec![1.0; 40];
    v[20] = f64::NAN;
    let a = NdArray::from_vec(v);
    let sum = NdArray::from_vec(vec![0f64; 40]);
    let difference = NdArray::from_vec(vec![5f32; 40]);
    let out = [Some(sum.clone()), Some(difference.clone())];
    let opts = UFuncOpts { out: out.into_iter().collect(), ..<_>::default() };
    let state = ErrState { bufsize: 16, ..<_>::default() };
    let e = errstate::with(state, || f.call_with(&[(&a).into(), 1.0.into()], &opts)).unwrap_err();
    assert_eq!((e.kind(), &*e.message()), (ErrorKind::Value, "not a number"));
    // The first buffer was complete, the second one was not written back.
    let expected: Vec<f32> = (0..40).map(|i| if i < 16 { 0.0 } else { 5.0 }).collect();
    assert_eq!(list::<f32>(&difference), expected);
    assert_eq!(list::<f64>(&sum)[..20], [2.0; 20]);
}

#[test]
fn loops_and_promoters_added_at_run_time() {
    let f = of("tens", tens);
    let a = NdArray::from_vec(vec![1.0, 2.0]);
    assert_eq!(list::<f64>(&two(&f, &a, &a).unwrap()), [11.0, 22.0]);

    // A more exact loop is seen although the call before has been remembered.
    let f32s = NdArray::from_vec(vec![1f32]);
    assert_eq!(two(&f, &f32s, &f32s).unwrap().item::<f64>().unwrap(), 11.0);
    f.add_loop(LoopDef::new([F, F, D], seven)).unwrap();
    assert_eq!(two(&f, &f32s, &f32s).unwrap().item::<f64>().unwrap(), 7.0);
    assert_eq!(list::<f64>(&two(&f, &a, &a).unwrap()), [11.0, 22.0]);

    let e = f.add_loop(LoopDef::new([F, F, D], tens)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Type);
    assert_eq!(
        e.message(),
        "A loop/promoter has already been registered with 'tens' for \
         (<class 'numpy.dtypes.Float32DType'>, <class 'numpy.dtypes.Float32DType'>, \
         <class 'numpy.dtypes.Float64DType'>)"
    );
    let e = f.add_loop(LoopDef::new([F, F], tens)).unwrap_err();
    assert_eq!(e.message(), "DType tuple length does not match ufunc number of operands");

    // Complex numbers have no loop before the promoter sends them to that of floats.
    let unsafely = UFuncOpts { casting: Casting::Unsafe, ..<_>::default() };
    let z = NdArray::from_vec(vec![c128::new(4.0, 0.0)]);
    let operands: [Operand; 2] = [(&z).into(), (&f32s).into()];
    assert!(f.call_with(&operands, &unsafely).unwrap_err().is_type_error());
    fn as_floats(
        _: &UFunc,
        _: &[Option<DTypeClass>],
        _: &[Option<DTypeClass>],
    ) -> Result<Option<Classes>> {
        Ok(Some([Some(F), Some(F), Some(D)].into_iter().collect()))
    }
    f.add_promoter([ClassPattern::Is(Z), ClassPattern::Any, ClassPattern::Any], as_floats).unwrap();
    let given = [z.dtype(), a.dtype()].map(|d| DTypeArg::Dtype(d.clone()));
    let given = [&given[..], &[DTypeArg::Missing]].concat();
    let opts = ResolveOpts { casting: Casting::Unsafe, ..<_>::default() };
    let loop_dtypes = f.resolve_dtypes(&given, &opts).unwrap();
    assert_eq!(loop_dtypes[..], [DType::F32, DType::F32, DType::F64]);
    let out = f.call_with(&operands, &unsafely).unwrap();
    assert_eq!(out[0].item::<f64>().unwrap(), 7.0);
}

#[test]
fn old_style_loops_for_user_types() {
    let f = of("tens", tens);
    let e = f.register_loop(L, LoopDef::new([L, L, D], seven)).unwrap_err();
    assert_eq!((e.kind(), &*e.message()), (ErrorKind::Type, "unknown user-defined type"));
}

#[test]
fn registering_while_others_call() {
    let f = of("tens", tens);
    let v = |x: f64| NdArray::from_vec(vec![x]);
    std::thread::scope(|s| {
        for _ in 0..4 {
            s.spawn(|| {
                let float = NdArray::from_vec(vec![1f32]);
                let mut last = 11.0;
                for _ in 0..if cfg!(miri) { 5 } else { 500 } {
                    assert_eq!(two(&f, &v(1.0), &v(2.0)).unwrap().item::<f64>().unwrap(), 12.0);
                    let now: f64 = two(&f, &float, &float).unwrap().item().unwrap();
                    assert!(now == 7.0 || now == last, "a registered loop got lost");
                    last = now;
                }
            });
        }
        s.spawn(|| {
            for class in [TypeNum::Bool, TypeNum::Byte, TypeNum::Float, TypeNum::Short] {
                let class = DTypeClass::Concrete(class);
                f.add_loop(LoopDef::new([class, class, D], seven)).unwrap();
            }
        });
    });
}

#[test]
fn memory_of_temporaries_is_reused() {
    let n = if cfg!(miri) { 40_000 } else { 100_000 };
    let make = || NdArray::from_vec(vec![1.0; n]);
    let kept = make();
    let temporary = make();
    let p = temporary.data_ptr();
    let sum = table::ADD.call([(&kept).into(), Operand::from(temporary)]).unwrap();
    assert_eq!(sum.data_ptr(), p);
    assert_eq!(list::<f64>(&sum)[n - 1], 2.0);

    // Not if somebody else sees the memory, or if the result has another dtype.
    let temporary = make();
    let view = temporary.clone();
    let sum = table::ADD.call([(&kept).into(), Operand::from(temporary)]).unwrap();
    assert_ne!(sum.data_ptr(), view.data_ptr());
    assert_eq!(list::<f64>(&view)[0], 1.0);
    let ints = NdArray::from_vec(vec![1i64; n]);
    let p = ints.data_ptr();
    let sum = table::ADD.call([(&kept).into(), Operand::from(ints)]).unwrap();
    assert_ne!(sum.data_ptr(), p);
}

thread_local! {
    static WARNINGS: RefCell<Vec<String>> = const { RefCell::new(vec![]) };
}

struct Calls(Mutex<Vec<String>>);
impl ErrCall for Calls {
    fn call(&self, error: &str, flags: FpFlags) -> Result<()> {
        self.0.lock().unwrap().push(format!("{error} {}", flags.bits()));
        Ok(())
    }
    fn write(&self, message: &str) -> Result<()> {
        self.0.lock().unwrap().push(message.into());
        Ok(())
    }
}

#[test]
#[cfg_attr(miri, ignore)] // reads status flags
fn floating_point_errors() {
    warnings::set_handler(Some(|category, message| {
        let text = format!("{}: {message}", category.python_name());
        WARNINGS.with_borrow_mut(|w| w.push(text));
        Ok(())
    }));
    let big = NdArray::from_vec(vec![f64::MAX, 1.0]);
    let inf = NdArray::from_vec(vec![f64::INFINITY]);
    let add = |state: ErrState| errstate::with(state, || two(&table::ADD, &big, &big));
    let all = |mode| ErrState::default().with_mode(errstate::ALL, mode);

    assert_eq!(list::<f64>(&add(ErrState::default()).unwrap()), [f64::INFINITY, 2.0]);
    let invalid = errstate::with(all(ErrMode::Warn), || two(&table::SUBTRACT, &inf, &inf));
    assert!(invalid.unwrap().item::<f64>().unwrap().is_nan());
    assert_eq!(
        WARNINGS.take(),
        [
            "RuntimeWarning: overflow encountered in add",
            "RuntimeWarning: invalid value encountered in subtract"
        ]
    );
    add(all(ErrMode::Ignore)).unwrap();
    assert!(WARNINGS.take().is_empty());

    let e = add(all(ErrMode::Raise)).unwrap_err();
    assert_eq!(
        (e.kind(), &*e.message()),
        (ErrorKind::FloatingPoint, "overflow encountered in add")
    );
    let e = add(all(ErrMode::Call)).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Name);
    assert_eq!(
        e.message(),
        "python callback specified for overflow (in  add) but no function found."
    );
    let calls = Arc::new(Calls(Mutex::default()));
    for mode in [ErrMode::Call, ErrMode::Log] {
        add(ErrState { call: Some(calls.clone()), ..all(mode) }).unwrap();
    }
    assert_eq!(*calls.0.lock().unwrap(), ["overflow 2", "Warning: overflow encountered in add\n"]);

    // The output has been written when the error is raised.
    let out = NdArray::from_vec(vec![0.0; 2]);
    let opts = UFuncOpts { out: [Some(out.clone())].into_iter().collect(), ..<_>::default() };
    let r = errstate::with(all(ErrMode::Raise), || {
        table::ADD.call_with(&[(&big).into(), (&big).into()], &opts)
    });
    assert!(r.is_err());
    assert_eq!(list::<f64>(&out), [f64::INFINITY, 2.0]);
    warnings::set_handler(None);
}

fn panic_text(f: impl FnOnce()) -> String {
    let payload = catch_unwind(AssertUnwindSafe(f)).expect_err("this should panic");
    payload.downcast_ref::<String>().cloned().expect("a formatted message")
}

#[test]
fn operators() {
    let a = NdArray::from_vec(vec![1i32, 2, 3]);
    assert_eq!(list::<i32>(&(&a + 1)), [2, 3, 4]);
    assert_eq!(list::<f64>(&(1.5 * &a)), [1.5, 3.0, 4.5]);
    assert_eq!(list::<i32>(&(10 - a.clone())), [9, 8, 7]);
    let mut b = a.clone();
    b += &a;
    b *= 2;
    // `b` is another handle to the same elements.
    assert_eq!(list::<i32>(&a), [4, 8, 12]);

    let floats = NdArray::zeros([2, 3], "f4").unwrap();
    table::ADD.call_into([(&a).into(), 0.25.into()], &floats).unwrap();
    assert_eq!(list::<f32>(&floats), [4.25, 8.25, 12.25, 4.25, 8.25, 12.25]);

    let text = panic_text(|| drop(&a + &NdArray::from_vec(vec![1i32, 2])));
    assert!(
        text.ends_with("operands could not be broadcast together with shapes (3,) (2,) "),
        "{text}"
    );
    let text = panic_text(|| b += 0.5);
    assert!(
        text.ends_with(
            "Cannot cast ufunc 'add' output from dtype('float64') to dtype('int32') \
             with casting rule 'same_kind'"
        ),
        "{text}"
    );
    let text = panic_text(|| drop(&NdArray::from_vec(vec![true]) - true));
    assert!(text.contains("numpy boolean subtract, the `-` operator, is not supported"), "{text}");
}

#[test]
fn a_loop_called_by_hand() {
    let types = [DTypeArg::Dtype(DType::I32), DTypeArg::Dtype(DType::I32), DTypeArg::Missing];
    let add = &*table::ADD;
    let mut found = add.resolve_loop(&types, &ResolveOpts::default()).unwrap();
    assert_eq!(found.dtypes(), [DType::I32, DType::I32, DType::I32]);
    assert!(!found.requires_pyapi());
    assert!(found.no_floatingpoint_errors() || !found.dtypes()[0].num().is_float());

    let fails = |found: &mut rustynumpy_core::ufunc::ResolvedLoop, u: &UFunc, steps: Option<&_>| {
        let e = found.get_strided_loop(u, steps).unwrap_err();
        assert_eq!(e.kind(), ErrorKind::Type);
        e.message().into_owned()
    };
    assert_eq!(
        fails(&mut found, &table::MULTIPLY, None),
        "calling get_strided_loop with incompatible context"
    );
    assert_eq!(
        fails(&mut found, add, Some(&[Some(4), None][..])),
        "_get_strided_loop(): fixed_strides must be a tuple or None"
    );
    found.get_strided_loop(add, Some(&[Some(4), None, Some(8)])).unwrap();
    assert_eq!(fails(&mut found, add, None), "ufunc call_info has already been filled/used!");

    let (a, b, mut c) = ([1i32, 2, 3], 10i32, [0i32; 6]);
    let args = [a.as_ptr() as *mut u8, &raw const b as *mut u8, c.as_mut_ptr() as *mut u8];
    // SAFETY: three elements at these steps.
    unsafe { found.call(&args, &[3], &[4, 0, 8]).unwrap() };
    assert_eq!(c, [11, 0, 12, 0, 13, 0]);
}

/// Not golden cases, because the test tools allocate what they compare.
#[test]
#[cfg_attr(miri, ignore)] // allocates too much
fn results_that_are_too_large() {
    let one = NdArray::from_elem(1.0);
    let big = |shape: &[usize]| Operand::from(one.broadcast_to(shape).unwrap());
    let many = "array is too big; `arr.size * arr.dtype.itemsize` is larger than the maximum \
                possible size.";
    let cases: [(&[usize], &[usize], Option<&NdArray>, &str); 9] = [
        (&[1 << 40, 1], &[1, 1 << 40], None, "iterator is too large"),
        (&[1 << 20, 1], &[1, 1 << 40], None, many),
        (
            &[1 << 59],
            &[],
            None,
            "Unable to allocate 4.00 EiB for an array with shape (576460752303423488,) and data \
             type float64",
        ),
        (
            &[1 << 58, 1],
            &[1, 2],
            None,
            "Unable to allocate 4.00 EiB for an array with shape (288230376151711744, 2) and data \
             type float64",
        ),
        (&[1 << 31, 1, 1], &[1, 1 << 32, 1], None, "iterator is too large"),
        (&[1 << 31, 1, 1], &[1, 1 << 32, 0], None, "iterator is too large"),
        (&[0, 1 << 40], &[1 << 40, 1, 1], None, many),
        (
            &[1 << 40, 1],
            &[1, 1 << 40],
            Some(&NdArray::from_vec(vec![0.0; 3])),
            "operands could not be broadcast together with shapes (1099511627776,1) \
             (1,1099511627776) (3,) ",
        ),
        (
            &[1 << 59],
            &[],
            Some(&NdArray::from_vec(vec![0.0; 3])),
            "operands could not be broadcast together with shapes (576460752303423488,) () (3,) ",
        ),
    ];
    for (a, b, out, message) in cases {
        let out = out.map(|o| Some(o.clone())).into_iter().collect();
        let opts = UFuncOpts { out, ..<_>::default() };
        let e = table::ADD.call_with(&[big(a), big(b)], &opts).unwrap_err();
        assert_eq!(e.message(), message, "{a:?} {b:?}");
    }
}

#[test]
fn a_wrong_number_of_operands() {
    let a = NdArray::from_vec(vec![1.0, 2.0]);
    // Both kinds of cached loops have two operands of one class.
    two(&table::ADD, &a, &a).unwrap();
    let dtypes = [DTypeArg::Missing, DTypeArg::Dtype(DType::F64), DTypeArg::Missing];
    let reduction = ResolveOpts { reduction: true, ..<_>::default() };
    table::ADD.resolve_dtypes(&dtypes, &reduction).unwrap();
    let message = |e: rustynumpy_core::Error| {
        assert!(e.is_type_error());
        e.message().to_string()
    };
    for _ in 0..2 {
        let e = table::ADD.call([(&a).into()]).unwrap_err();
        assert_eq!(message(e), "add() takes from 2 to 3 positional arguments but 1 was given");
        let e = table::ADD.call_into([(&a).into(), (&a).into(), (&a).into()], &a).unwrap_err();
        assert_eq!(message(e), "add() takes from 2 to 3 positional arguments but 3 were given");
    }
}

#[test]
fn a_ufunc_without_inputs() {
    let f = UFunc::new("three", 0, 1, Identity::None, None, Vec::new()).unwrap();
    assert!(f.call([]).unwrap_err().is_type_error());
    unsafe fn three(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
        for i in 0..dims[0] {
            unsafe { put(args, steps, 0, i, 3.0f64) };
        }
        Ok(())
    }
    let f =
        UFunc::new("three", 0, 1, Identity::None, None, vec![LoopDef::new([D], three)]).unwrap();
    assert_eq!(f.call([]).unwrap().item::<f64>().unwrap(), 3.0);
    let out = NdArray::from_vec(vec![0f32; 3]);
    f.call_into([], &out).unwrap();
    assert_eq!(list::<f32>(&out), [3.0; 3]);
}

#[test]
fn a_replaced_loop_may_use_the_ufunc_when_it_goes() {
    /// Data of a loop, which calls back when it is dropped.
    struct Old(&'static UFunc);
    impl Drop for Old {
        fn drop(&mut self) {
            self.0.add_loop(LoopDef::new([L; 3], seven)).unwrap();
        }
    }
    static TENS: LazyLock<UFunc> = LazyLock::new(|| of("tens", tens));
    let f: &'static UFunc = &TENS;
    let void = DTypeClass::Concrete(TypeNum::Void);
    let def = LoopDef::new([void, void, D], tens).data(LoopData::Dyn(Arc::new(Old(f))));
    f.register_loop(void, def).unwrap();
    f.register_loop(void, LoopDef::new([void, void, D], seven)).unwrap();
    let e = f.add_loop(LoopDef::new([L; 3], seven)).unwrap_err();
    assert!(e.message().starts_with("A loop/promoter has already been registered"));
}

/// Every way through buffers, copies and masks, small enough for Miri.
#[test]
fn views_of_one_block() {
    let views = |block: &NdArray, dtype: &DType| -> Vec<NdArray> {
        let item = dtype.itemsize() as isize;
        let mut all = vec![];
        for (first, strides) in
            [(0, [3, 1]), (11, [-3, -1]), (2, [3, -1]), (0, [1, 4]), (6, [0, 1]), (6, [0, 0])]
        {
            // Bytes 0..96, and once more without alignment.
            for shift in [0, 1] {
                let start = shift + (first * item) as usize;
                let bytes = block.i(s![start..]).unwrap();
                let one = bytes.i(s![..item]).unwrap().view_dtype(dtype).unwrap();
                all.push(as_strided(&one, [4, 3], &strides.map(|s| s * item)).unwrap());
            }
        }
        all
    };
    let state =
        ErrState { bufsize: 16, ..<_>::default() }.with_mode(errstate::ALL, ErrMode::Ignore);
    let small = NdArray::from_vec(vec![2i8, 3, 5]);
    let mask = NdArray::from_vec(vec![true, false, true]);
    errstate::with(state, || -> Result<()> {
        for dtype in [DType::F64, DType::I32, DType::F64.with_byteorder(ByteOrder::Swapped)] {
            let fresh = || NdArray::from_vec((0..120).map(|i| (i % 5) as u8).collect::<Vec<_>>());
            for i in (0..views(&fresh(), &dtype).len()).step_by(if cfg!(miri) { 7 } else { 1 }) {
                for (o, masked) in [(0, true), (1, false), (2, true), (4, false), (6, false)] {
                    let block = fresh();
                    let all = views(&block, &dtype);
                    let (a, out) = (&all[i], &all[o]);
                    let (before, old) = (a.copy()?, out.copy()?);
                    let opts = UFuncOpts {
                        out: [Some(out.clone())].into_iter().collect(),
                        mask: masked.then(|| mask.clone()),
                        casting: Casting::Unsafe,
                        ..<_>::default()
                    };
                    table::ADD.call_with(&[a.into(), (&small).into()], &opts)?;
                    let expected = table::ADD.call([(&before).into(), (&small).into()])?;
                    let expected = expected.astype(&dtype)?;
                    if masked {
                        for row in 0..4 {
                            let from = old.i(s![row, 1])?;
                            expected.i(s![row, 1..2])?.assign(&from)?;
                        }
                    }
                    let (got, expected) = (out.tobytes(Order::C)?, expected.tobytes(Order::C)?);
                    assert_eq!(got, expected, "{dtype:?} view {i} to {o}");
                }
            }
        }
        Ok(())
    })
    .unwrap();
}

/// Loops over short inner axes visit the elements in another order if nobody can tell.
#[test]
fn short_inner_axes() {
    for k in [2usize, 3, 8, 15, 16] {
        let n = if cfg!(miri) { 120 } else { 700 };
        let a = NdArray::from_shape_vec([n, k], (0..n * k).map(|i| i as f64).collect()).unwrap();
        let col =
            NdArray::from_shape_vec([n, 1], (0..n).map(|i| i as f64 * 0.5).collect()).unwrap();
        let expected: Vec<f64> = (0..n * k).map(|i| i as f64 + (i / k) as f64 * 0.5).collect();
        let out = NdArray::from_vec(vec![0.0; n * k]).reshape([n, k]).unwrap();
        table::ADD.call_into([(&a).into(), (&col).into()], &out).unwrap();
        assert_eq!(list::<f64>(&out), expected);
        // In place, and with the rows upside down.
        let same = a.copy().unwrap();
        table::ADD.call_into([(&same).into(), (&col).into()], &same).unwrap();
        assert_eq!(list::<f64>(&same), expected);
        let flipped = NdArray::from_vec(vec![0.0; n * k]).reshape([n, k]).unwrap();
        let target = flipped.i(s![..;-1]).unwrap();
        table::ADD
            .call_into(
                [(&a.i(s![..;-1]).unwrap()).into(), (&col.i(s![..;-1]).unwrap()).into()],
                &target,
            )
            .unwrap();
        assert_eq!(list::<f64>(&flipped), expected);
    }
    // Every row of the output is the same memory: the last one stays.
    let (n, k) = (300, 2);
    let a = NdArray::from_shape_vec([n, k], (0..n * k).map(|i| i as f64).collect()).unwrap();
    let col = NdArray::from_shape_vec([n, 1], vec![0.0; n]).unwrap();
    let row = NdArray::from_vec(vec![0.0; k]);
    let out = as_strided(&row, [n, k], &[0, 8]).unwrap();
    table::ADD.call_into([(&a).into(), (&col).into()], &out).unwrap();
    assert_eq!(list::<f64>(&row), [598.0, 599.0]);
}

/// `a[offset] = 100 a[offset] + b` with a loop for index arrays, to tell it from [`tens`].
unsafe fn hundreds(a: *mut u8, offsets: &[isize], b: *const u8, step: isize) {
    for (i, &offset) in offsets.iter().enumerate() {
        unsafe {
            let a = a.offset(offset).cast::<f64>();
            a.write(100.0 * a.read() + b.offset(step * i as isize).cast::<f64>().read());
        }
    }
}

/// The loop for index arrays is used for one index array and one-dimensional operands that need
/// no conversion, like `contiguous_indexed_loop`.
#[test]
fn at_uses_the_indexed_loop() {
    let f = UFunc::new("tens", 2, 1, Identity::None, None, Vec::new()).unwrap();
    f.add_loop(LoopDef::new([D, D, D], tens).indexed(hundreds)).unwrap();
    let index = || vec![3i64, 0, 3];
    let run = |a: &NdArray, b: &NdArray| {
        f.at(a, index(), b).unwrap();
        a.to_vec::<f64>().unwrap()
    };
    let b = NdArray::from_vec(vec![1.0, 2.0, 3.0]);
    let a = || NdArray::from_vec(vec![1.0, 1.0, 1.0, 2.0]);
    assert_eq!(run(&a(), &b), [102.0, 1.0, 1.0, 20103.0]);
    // Steps of both operands.
    let wide = NdArray::from_vec((0..8).map(f64::from).collect());
    let back = NdArray::from_vec(vec![3.0, 9.0, 2.0, 9.0, 1.0]);
    let (every_second, reversed) = (wide.i(s![..;2]).unwrap(), back.i(s![..;-2]).unwrap());
    assert_eq!(run(&every_second, &reversed), [2.0, 2.0, 4.0, 60103.0]);
    // One value for all positions.
    assert_eq!(run(&a(), &NdArray::from_elem(5.0)), [105.0, 1.0, 1.0, 20505.0]);
    // Another dtype or byte order, and more dimensions, need the other loop.
    let swapped = b.astype(DType::F64.with_byteorder(ByteOrder::Swapped)).unwrap();
    assert_eq!(run(&a(), &swapped), [12.0, 1.0, 1.0, 213.0]);
    let table = NdArray::from_vec(vec![1.0; 4]).reshape([4, 1]).unwrap();
    assert_eq!(run(&table, &NdArray::from_elem(2.0)), [12.0, 1.0, 1.0, 122.0]);
}
