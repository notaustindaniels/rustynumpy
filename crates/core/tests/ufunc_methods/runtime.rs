//! What golden tests cannot reach through Python: loops that fail, floating point errors that
//! raise, and ufuncs with own loops. Values and messages are those of NumPy 2.5.3.

use std::cell::Cell;
use std::sync::Arc;

use rustynumpy_core::args::Axis;
use rustynumpy_core::error::{Error, ErrorKind, Result};
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::ufunc::{
    AccumulateOpts, Identity, LoopCtx, LoopDef, ObjectFn, ReduceOpts, UFunc, UFuncOpts, frompyfunc,
    table,
};
use rustynumpy_core::{Element, NdArray, bail};
use rustynumpy_math::fpe::FpFlags;

use crate::kernels::{at, put, types};

fn list<T: Element>(a: &NdArray) -> Vec<T> {
    a.to_vec().unwrap()
}

/// `a[start:start + n]`
fn part(a: &NdArray, start: usize, n: usize) -> NdArray {
    let step = a.strides()[0];
    a.view_layout(start as isize * step, [n].into_iter().collect(), [step].into_iter().collect())
        .unwrap()
}

fn raising<T>(f: impl FnOnce() -> Result<T>) -> Error {
    let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Raise);
    let Err(e) = errstate::with(state, f) else { panic!("no error") };
    e
}

thread_local! {
    static CALLS: Cell<usize> = const { Cell::new(0) };
}

/// `10 a + b`; fails if `b` is not a number.
unsafe fn tens(_: &LoopCtx, args: &[*mut u8], dims: &[usize], steps: &[isize]) -> Result<()> {
    CALLS.set(CALLS.get() + 1);
    for i in 0..dims[0] {
        // SAFETY: the loop has `dims[0]` elements.
        unsafe {
            let (a, b): (f64, f64) = (at(args, steps, 0, i), at(args, steps, 1, i));
            if b.is_nan() {
                bail!(Value, "not a number");
            }
            put(args, steps, 2, i, 10.0 * a + b);
        }
    }
    Ok(())
}

fn tens_with(identity: Identity) -> UFunc {
    UFunc::new("tens", 2, 1, identity, None, vec![LoopDef::new(types("ddd"), tens)]).unwrap()
}

#[test]
fn identities_of_own_ufuncs() {
    let digits = NdArray::from_vec(vec![1.0, 2.0, 3.0]);
    let none = NdArray::from_vec(Vec::<f64>::new());
    let two = NdArray::from_shape_vec([2, 2], vec![1.0, 2.0, 3.0, 4.0]).unwrap();
    let all = ReduceOpts { axis: Axis::None, ..Default::default() };
    let reduce = |identity, a: &NdArray| {
        tens_with(identity).reduce(a, None).map(|r| r.item::<f64>().unwrap())
    };
    assert_eq!(reduce(Identity::None, &digits).unwrap(), 123.0);
    assert_eq!(reduce(Identity::Reorderable, &digits).unwrap(), 123.0);
    assert_eq!(reduce(Identity::One, &digits).unwrap(), 1123.0);
    assert_eq!(reduce(Identity::MinusOne, &digits).unwrap(), -877.0);
    assert_eq!(reduce(Identity::MinusInfinity, &none).unwrap(), f64::NEG_INFINITY);
    assert_eq!(reduce(Identity::MinusOne, &none).unwrap(), -1.0);
    let e = reduce(Identity::Reorderable, &none).unwrap_err();
    assert_eq!(
        (e.kind(), &*e.message()),
        (ErrorKind::Value, "zero-size array to reduction operation tens which has no identity")
    );

    let e = tens_with(Identity::None).reduce_with(&two, &all).unwrap_err();
    assert_eq!(
        (e.kind(), &*e.message()),
        (
            ErrorKind::Value,
            "reduction operation 'tens' is not reorderable, so at most one axis may be specified"
        )
    );
    let r = tens_with(Identity::Reorderable).reduce_with(&two, &all).unwrap();
    assert_eq!(r.item::<f64>().unwrap(), 1234.0);
}

#[test]
fn loops_that_fail() {
    let f = tens_with(Identity::None);
    let a = NdArray::from_shape_vec([4, 2], vec![1.0, 2.0, 3.0, 4.0, f64::NAN, 5.0, 6.0, f64::NAN])
        .unwrap();
    let last = Axis::One(-1);
    let calls = |r: Result<NdArray>| {
        let e = r.unwrap_err();
        assert_eq!((e.kind(), &*e.message()), (ErrorKind::Value, "not a number"));
        CALLS.take()
    };
    let opts = ReduceOpts { axis: last.clone(), ..Default::default() };
    // The third row starts with the NaN, which is copied. The fourth fails.
    assert_eq!(calls(f.reduce_with(&a, &opts)), 4);

    let out = NdArray::from_shape_vec([4, 2], vec![-1.0; 8]).unwrap();
    let opts = AccumulateOpts { axis: last, out: Some(out.clone()), ..Default::default() };
    assert_eq!(calls(f.accumulate_with(&a, &opts)), 4);
    let written = list::<f64>(&out);
    assert_eq!(written[..4], [1.0, 12.0, 3.0, 34.0]);
    assert_eq!(written[6..], [6.0, -1.0]);
    calls(f.reduceat_with(&a, &NdArray::from_vec(vec![0i64, 0]), &opts));
    calls(f.outer(&a, &a));
}

/// Kernels that stop early (`np.any`) can only skip what they are given at once.
#[test]
fn long_operands_are_not_split() {
    let f = tens_with(Identity::Zero);
    // More than NumPy's buffers hold.
    let rows = if cfg!(miri) { 1 } else { 100 };
    let n = 400 * rows;
    let long = NdArray::from_vec(vec![0.0; n]);
    let cube = NdArray::from_shape_vec([10, 40, rows], vec![0.0; n]).unwrap();
    let step = long.strides()[0] * 2;
    let shape = [n / 2].into_iter().collect();
    let every_second = long.view_layout(0, shape, [step].into_iter().collect()).unwrap();
    CALLS.take();
    for a in [&long, &cube, &every_second] {
        for keepdims in [false, true] {
            f.reduce_with(a, &ReduceOpts { axis: Axis::None, keepdims, ..Default::default() })
                .unwrap();
            assert_eq!(CALLS.take(), 1);
        }
    }
}

#[test]
#[cfg(not(miri))] // which does not have the status flags
fn status_instead_of_warnings() {
    let big = NdArray::from_vec(vec![f64::MAX, f64::MAX, 1.0]);
    let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Raise);
    let (sum, flags) =
        errstate::with(state, || table::ADD.reduce_status(&big, &ReduceOpts::default())).unwrap();
    assert_eq!(sum.item::<f64>().unwrap(), f64::INFINITY);
    assert_eq!(flags, FpFlags::OVERFLOW);
    let one = NdArray::from_vec(vec![1.0]);
    assert!(table::ADD.reduce_status(&one, &ReduceOpts::default()).unwrap().1.is_empty());
}

/// Where results go if floating point errors raise.
#[test]
#[cfg(not(miri))] // which does not have the status flags
fn errors_that_raise() {
    let inf = f64::INFINITY;
    let fresh = |v: [f64; 4]| NdArray::from_vec(v.to_vec());
    let check = |e: Error, message: &str| {
        assert_eq!((e.kind(), &*e.message()), (ErrorKind::FloatingPoint, message));
    };

    // `out` overlaps the operand, so that the loop writes to a copy, which is dropped.
    let a = fresh([1e308, 2.0, 1e308, 4.0]);
    let square = a.reshape([2, 2]).unwrap();
    let opts = ReduceOpts { out: Some(part(&a, 1, 2)), ..Default::default() };
    check(raising(|| table::ADD.reduce_with(&square, &opts)), "overflow encountered in reduce");
    assert_eq!(list::<f64>(&a), [1e308, 2.0, 1e308, 4.0]);

    // The other methods write it all the same.
    let a = fresh([1e308, 1e308, 3.0, 4.0]);
    let opts = AccumulateOpts { out: Some(part(&a, 1, 3)), ..Default::default() };
    let input = part(&a, 0, 3);
    let e = raising(|| table::ADD.accumulate_with(&input, &opts));
    check(e, "overflow encountered in accumulate");
    assert_eq!(list::<f64>(&a), [1e308, 1e308, inf, inf]);

    let a = fresh([1e308, 1e308, 3.0, 4.0]);
    let opts = AccumulateOpts { out: Some(part(&a, 1, 3)), ..Default::default() };
    let input = part(&a, 0, 3);
    let at = NdArray::from_vec(vec![0i64, 2, 1]);
    let e = raising(|| table::ADD.reduceat_with(&input, &at, &opts));
    check(e, "overflow encountered in reduceat");
    assert_eq!(list::<f64>(&a), [1e308, inf, 3.0, 1e308]);

    // As do conversions of the result.
    let out = NdArray::from_vec(vec![0f32; 2]);
    let opts = ReduceOpts { out: Some(out.clone()), ..Default::default() };
    let square = fresh([1e308, 2.0, 1e308, 4.0]).reshape([2, 2]).unwrap();
    check(raising(|| table::ADD.reduce_with(&square, &opts)), "overflow encountered in reduce");
    assert_eq!(list::<f32>(&out), [f32::INFINITY, 6.0]);
}

/// `x += y; z = 2 y`
unsafe fn add_and_double(
    _: &LoopCtx,
    args: &[*mut u8],
    dims: &[usize],
    steps: &[isize],
) -> Result<()> {
    for i in 0..dims[0] {
        // SAFETY: the loop has `dims[0]` elements.
        unsafe {
            let (x, y): (f64, f64) = (at(args, steps, 0, i), at(args, steps, 1, i));
            put(args, steps, 0, i, x + y);
            put(args, steps, 2, i, 2.0 * y);
        }
    }
    Ok(())
}

/// A loop that changes an input and is told to leave out elements.
#[test]
fn changed_inputs_and_masks() {
    let row = LoopDef::new(types("ddd"), add_and_double);
    let f = UFunc::new("add_and_double", 2, 1, Identity::None, None, vec![row])
        .unwrap()
        .with_in_place_input(0);
    let mut x = NdArray::from_vec(vec![0i32; 4]);
    let y = NdArray::from_shape_vec([2, 4], (1..9).map(f64::from).collect()).unwrap();
    let out = NdArray::from_shape_vec([2, 4], vec![-1.0; 8]).unwrap();
    let mask = [true, false, false, true, true, true, false, false];
    let opts = UFuncOpts {
        out: [Some(out.clone())].into_iter().collect(),
        mask: Some(NdArray::from_shape_vec([2, 4], mask.to_vec()).unwrap()),
        casting: rustynumpy_core::args::Casting::Unsafe,
        ..Default::default()
    };
    f.call_with(&[(&x).into(), (&y).into()], &opts).unwrap();
    assert_eq!(list::<i32>(&x), [1 + 5, 6, 0, 4]);
    assert_eq!(list::<f64>(&out), [2.0, -1.0, -1.0, 8.0, 10.0, 12.0, -1.0, -1.0]);

    x.set_writeable(false).unwrap();
    let error = f.call_with(&[(&x).into(), (&y).into()], &opts).unwrap_err();
    assert_eq!(error.message(), "operand array with iterator write flag set is read-only");
    assert_eq!(list::<i32>(&x), [1 + 5, 6, 0, 4]);
}

unsafe fn nothing(_: &LoopCtx, _: &[*mut u8], _: &[usize], _: &[isize]) -> Result<()> {
    Ok(())
}

/// A core dimension that is left out has length 1, which its fixed size may contradict. NumPy counts
/// the dimensions that are there.
#[test]
fn missing_dimensions_of_fixed_size() {
    let row = LoopDef::new(types("ddd"), nothing);
    let f =
        UFunc::new("f", 2, 1, Identity::None, Some("(3?),(n)->(n)"), vec![row.clone()]).unwrap();
    let numbers = NdArray::from_vec(vec![1.0, 2.0, 3.0]);
    let e = f.call([NdArray::from_elem(1.0).into(), (&numbers).into()]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    assert_eq!(
        e.message(),
        "f: Input operand 0 has a mismatch in its core dimension -1, with gufunc signature \
         (3?),(n)->(n) (size 1 is different from 3)"
    );
    assert_eq!(f.call([(&numbers).into(), (&numbers).into()]).unwrap().shape(), [3]);
}

#[test]
fn numbers_of_operands() {
    let row = LoopDef::new(types("ddd"), nothing);
    let new = |nin, nout| {
        UFunc::new("f", nin, nout, Identity::None, None, vec![row.clone()]).unwrap_err()
    };
    let function: ObjectFn = Arc::new(|_| Ok(Default::default()));
    for (nin, nout) in [(64, 1), (usize::MAX, 1), (1 << 60, 1 << 60)] {
        let message = format!(
            "Cannot construct a ufunc with more than 64 operands (requested number were: inputs = \
             {nin} and outputs = {nout})"
        );
        for e in [new(nin, nout), frompyfunc(function.clone(), nin, nout).unwrap_err()] {
            assert_eq!((e.kind(), &*e.message()), (ErrorKind::Value, &*message));
        }
    }
    let e = new(1, 1);
    assert_eq!(e.message(), "a loop of ufunc 'f' has 3 dtypes, but the ufunc has 2 operands");
}

/// Small operands that need buffers and copies, also where golden files cannot be read.
#[test]
fn converted_and_overlapping_operands() {
    let state = ErrState { bufsize: 16, ..ErrState::default() };
    errstate::with(state, || -> Result<()> {
        let numbers = |shape: &[usize], first: i32| {
            let n = shape.iter().product::<usize>() as i32;
            NdArray::from_shape_vec(shape, (first..first + n).collect())
        };
        let double = Some(rustynumpy_core::dtype::TypeArg::from(rustynumpy_core::DType::F64));
        let x = numbers(&[3, 4, 5], 1)?;
        // `x[:, ::-1]`
        let steps = x.strides();
        let steps = [steps[0], -steps[1], steps[2]].into_iter().collect();
        let backward = x.view_layout(3 * x.strides()[1], [3, 4, 5].into_iter().collect(), steps)?;
        let mask = (1..61).map(|i| i % 3 != 0).collect();
        let mask = NdArray::from_shape_vec([3, 4, 5], mask)?;
        let sum = |axes: &[isize]| {
            let opts = ReduceOpts {
                axis: Axis::Many(axes.iter().copied().collect()),
                dtype: double.clone(),
                where_: Some(mask.clone()),
                initial: 0.5.into(),
                ..Default::default()
            };
            table::ADD.reduce_with(&backward, &opts).map(|r| list::<f64>(&r))
        };
        assert_eq!(sum(&[0, 1])?, [228.5, 216.5, 264.5, 252.5, 240.5]);
        assert_eq!(sum(&[0, 2])?, [360.5, 350.5, 280.5, 210.5]);
        assert_eq!(sum(&[1])?[..6], [23.5, 31.5, 21.5, 32.5, 40.5, 57.5]);
        assert_eq!(sum(&[0, 1, 2])?, [1200.5]);
        assert_eq!(sum(&[])?[..6], [16.5, 17.5, 0.5, 19.5, 20.5, 0.5]);

        let block = |a: &NdArray, start: usize, shape: &[usize]| {
            part(a, start, shape.iter().product()).reshape(shape)
        };
        let a = numbers(&[24], 0)?;
        let opts = ReduceOpts {
            dtype: double.clone(),
            out: Some(block(&a, 3, &[6])?),
            ..Default::default()
        };
        table::ADD.reduce_with(&block(&a, 0, &[4, 6])?, &opts)?;
        assert_eq!(list::<i32>(&a)[..12], [0, 1, 2, 36, 40, 44, 48, 52, 56, 9, 10, 11]);

        let a = numbers(&[24], 0)?;
        let rows = block(&a, 0, &[4, 6])?;
        let up = [-rows.strides()[0], rows.strides()[1]].into_iter().collect();
        let up = rows.view_layout(3 * rows.strides()[0], [4, 6].into_iter().collect(), up)?;
        let opts = AccumulateOpts { dtype: double, out: Some(up), ..Default::default() };
        table::ADD.accumulate_with(&rows, &opts)?;
        assert_eq!(list::<i32>(&a)[..12], [36, 40, 44, 48, 52, 56, 18, 21, 24, 27, 30, 33]);

        let a = numbers(&[24], 0)?;
        let opts = AccumulateOpts {
            axis: Axis::One(1),
            out: Some(block(&a, 0, &[4, 3])?),
            ..Default::default()
        };
        let starts = NdArray::from_vec(vec![1i64, 3, 0]);
        table::ADD.reduceat_with(&block(&a, 0, &[4, 6])?, &starts, &opts)?;
        assert_eq!(list::<i32>(&a)[..12], [3, 3, 15, 15, 9, 51, 27, 15, 87, 39, 21, 123]);

        let a = numbers(&[24], 0)?;
        let out = [Some(block(&a, 0, &[4, 6])?)].into_iter().collect();
        let opts = UFuncOpts { out, ..Default::default() };
        table::ADD.outer_with(part(&a, 0, 4), part(&a, 4, 6), &opts)?;
        assert_eq!(list::<i32>(&a)[..12], [4, 5, 6, 7, 8, 9, 5, 6, 7, 8, 9, 10]);
        Ok(())
    })
    .unwrap();
}
