//! Products that are too large for golden files, checked against each other.

use rustynumpy_core::create::ones;
use rustynumpy_core::error::ErrorKind;
use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::linear::products::{convolve, correlate, dot, inner, kron, tensordot, vdot};
use rustynumpy_core::umath::{matmul, matvec, vecdot, vecmat};
use rustynumpy_core::{DType, NdArray, s};

/// A matrix of small integers that look random.
fn integers(rows: usize, columns: usize, seed: u32) -> NdArray {
    let mut state = seed;
    let next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        i64::from(state >> 24) - 128
    };
    let elements: Vec<i64> = std::iter::repeat_with(next).take(rows * columns).collect();
    NdArray::from_shape_vec([rows, columns], elements).unwrap()
}

fn assert_same(got: &NdArray, integers: &NdArray) {
    assert_eq!(got.shape(), integers.shape());
    let want = integers.astype(got.dtype()).unwrap().astype(DType::C128).unwrap();
    let got = got.astype(DType::C128).unwrap();
    assert!(got.to_vec::<num_complex::Complex64>().unwrap() == want.to_vec().unwrap());
}

/// Results of BLAS are exactly right as long as all sums fit, whatever the memory layout.
#[test]
fn blas_and_integers_agree() {
    let (m, n, p) = if cfg!(miri) { (5, 6, 4) } else { (97, 130, 61) };
    let (a, b) = (integers(m, n, 1), integers(n, p, 2));
    let product = matmul(&a, &b).unwrap();
    assert_same(&dot(&a, &b).unwrap(), &product);
    let square = matmul(&a, a.t()).unwrap();
    let dtypes = [DType::F32, DType::C128, DType::F64, DType::C64];
    for dtype in &dtypes[..if cfg!(miri) { 2 } else { 4 }] {
        let layouts = |x: &NdArray| {
            let x = x.astype(dtype).unwrap();
            let gaps = NdArray::zeros([2 * x.shape()[0], 3 * x.shape()[1]], dtype).unwrap();
            let gaps = gaps.i(s![..;2, ..;3]).unwrap();
            gaps.assign(&x).unwrap();
            let reversed =
                x.i(s![..;-1, ..;-1]).unwrap().copy().unwrap().i(s![..;-1, ..;-1]).unwrap();
            [x.t().copy().unwrap().t(), x, gaps, reversed]
        };
        let (a, b) = (layouts(&a), layouts(&b));
        for a in &a {
            for b in &b {
                assert_same(&matmul(a, b).unwrap(), &product);
                assert_same(&dot(a, b).unwrap(), &product);
            }
            // Symmetric also if rounding matters.
            assert_same(&matmul(a, a.t()).unwrap(), &square);
            assert_same(&dot(a, a.t()).unwrap(), &square);
            assert_same(&inner(a, a).unwrap(), &square);
            let third = dot(a, 1.0 / 3.0).unwrap();
            for symmetric in [matmul(&third, third.t()).unwrap(), dot(&third, third.t()).unwrap()] {
                let bytes = |a: &NdArray| a.to_vec::<num_complex::Complex64>().unwrap();
                let symmetric = symmetric.astype(DType::C128).unwrap();
                assert!(bytes(&symmetric) == bytes(&symmetric.t()));
            }
        }
    }
}

#[test]
fn vectors_and_stacks() {
    let n = if cfg!(miri) { 40 } else { 3000 };
    let (a, x) = (integers(5, n, 3), integers(1, n, 4).reshape(n).unwrap());
    let want = matvec(&a, &x).unwrap();
    for dtype in [DType::F64, DType::C128, DType::LONGDOUBLE] {
        let (a, x) = (a.astype(&dtype).unwrap(), x.astype(&dtype).unwrap());
        assert_same(&matvec(&a, &x).unwrap(), &want);
        assert_same(&vecmat(&x, a.t()).unwrap(), &want);
        assert_same(&vecdot(&a, &x).unwrap(), &want);
        assert_same(&dot(&a, &x).unwrap(), &want);
        assert_same(&tensordot(&a, &x, (1, 0)).unwrap(), &want);
        assert_same(&vdot(a.i(2).unwrap(), &x).unwrap(), &want.i(2).unwrap());
    }
}

/// Stacks of small and of larger matrices take different ways.
#[test]
fn stacks() {
    for n in if cfg!(miri) { vec![1, 3, 5] } else { vec![1, 2, 3, 4, 5, 9] } {
        let a = integers(6, n * n, 9).reshape([6, n as isize, n as isize]).unwrap();
        let v = integers(6, n, 10);
        let want = [matmul(&a, &a).unwrap(), matvec(&a, &v).unwrap(), vecmat(&v, &a).unwrap()];
        for i in 0..6 {
            let part = a.i(i).unwrap();
            assert_same(&dot(&part, &part).unwrap(), &want[0].i(i).unwrap());
            assert_same(&dot(&part, v.i(i).unwrap()).unwrap(), &want[1].i(i).unwrap());
            assert_same(&dot(v.i(i).unwrap(), &part).unwrap(), &want[2].i(i).unwrap());
        }
        for dtype in [DType::F32, DType::F64, DType::C64, DType::C128, DType::LONGDOUBLE] {
            let (a, v) = (a.astype(&dtype).unwrap(), v.astype(&dtype).unwrap());
            assert_same(&matmul(&a, &a).unwrap(), &want[0]);
            assert_same(&matvec(&a, &v).unwrap(), &want[1]);
            assert_same(&vecmat(&v, &a).unwrap(), &want[2]);
        }
    }
}

/// One NaN reaches the results that depend on it and no others, for all sizes.
#[test]
fn nan_spreads() {
    for n in if cfg!(miri) { vec![3, 6] } else { vec![2, 3, 5, 9, 20, 70] } {
        for dtype in [DType::F32, DType::F64, DType::C64, DType::C128] {
            let a = ones([n, n], &dtype).unwrap();
            a.i(s![1..2, 0]).unwrap().fill(f64::NAN).unwrap();
            let one = ones([n, n], &dtype).unwrap();
            let is_nan = |x: &NdArray| {
                let x = x.astype(DType::C128).unwrap();
                let x = x.to_vec::<num_complex::Complex64>().unwrap();
                x.into_iter().map(|x| x.re.is_nan()).collect::<Vec<_>>()
            };
            let rows: Vec<bool> = (0..n * n).map(|i| i / n == 1).collect();
            let columns: Vec<bool> = (0..n * n).map(|i| i % n == 0).collect();
            assert!(is_nan(&matmul(&a, &one).unwrap()) == rows);
            assert!(is_nan(&dot(&a, &one).unwrap()) == rows);
            assert!(is_nan(&matmul(&one, &a).unwrap()) == columns);
            assert!(is_nan(&dot(&one, &a).unwrap()) == columns);
            let row = one.i(0).unwrap();
            let second: Vec<bool> = (0..n).map(|i| i == 1).collect();
            assert!(is_nan(&matvec(&a, &row).unwrap()) == second);
            assert!(is_nan(&vecmat(&row, &a).unwrap()) == columns[..n]);
            // Complex numbers go another way if they are not finite.
            let stack = a.reshape([1, n as isize, n as isize]).unwrap();
            assert!(is_nan(&dot(&stack, &one).unwrap()) == rows);
            let (long, short) = (a.i(s![1.., 0]).unwrap(), ones([2], &dtype).unwrap());
            let begin: Vec<bool> = (0..n).map(|i| i < 2).collect();
            assert!(is_nan(&convolve(&long, &short).unwrap()) == begin);
        }
    }
}

/// Long kernels are not summed in the way of short ones.
#[test]
fn long_correlations() {
    let (m, n) = if cfg!(miri) { (30, 13) } else { (1500, 40) };
    let (a, v) = (integers(1, m, 5).reshape(m).unwrap(), integers(1, n, 6).reshape(n).unwrap());
    let want = (correlate(&a, &v).unwrap(), convolve(&a, &v).unwrap());
    assert_eq!((want.0.size(), want.1.size()), (m - n + 1, m + n - 1));
    let (k, by_hand) = (7, |k: usize| {
        let (a, v) = (a.to_vec::<i64>().unwrap(), v.to_vec::<i64>().unwrap());
        (0..n).map(|i| a[i + k] * v[i]).sum::<i64>()
    });
    assert_eq!(want.0.to_vec::<i64>().unwrap()[k], by_hand(k));
    for dtype in [DType::F32, DType::F64, DType::C64, DType::F16] {
        let small =
            |x: &NdArray| if dtype == DType::F16 { dot(x, 0i64).unwrap() } else { x.clone() };
        let (a, v) = (small(&a), small(&v));
        let (want_a, want_b) = (correlate(&a, &v).unwrap(), convolve(&a, &v).unwrap());
        let (a, v) = (a.astype(&dtype).unwrap(), v.astype(&dtype).unwrap());
        assert_same(&correlate(&a, &v).unwrap(), &want_a);
        assert_same(&convolve(&a, &v).unwrap(), &want_b);
    }
}

/// Lengths beyond 32 bits, of arrays that take no memory.
#[test]
fn huge_dimensions() {
    let huge = 1usize << 33;
    let yes = NdArray::from_elem(true).broadcast_to([huge]).unwrap();
    assert_eq!(dot(&yes, &yes).unwrap().to_vec::<bool>().unwrap(), [true]);
    let row = yes.reshape([1, huge as isize]).unwrap();
    assert_eq!(matmul(&row, row.t()).unwrap().shape(), [1, 1]);
    assert!(vdot(&row, &yes).unwrap().to_vec::<bool>().unwrap()[0]);

    let empty = NdArray::zeros([0, 1], DType::F64).unwrap().broadcast_to([0, huge]).unwrap();
    assert_eq!(matmul(&empty, empty.t()).unwrap().shape(), [0, 0]);
    assert_eq!(dot(&empty, empty.t()).unwrap().shape(), [0, 0]);
    assert!(matmul(empty.t(), &empty).is_err());
    assert!(dot(empty.t(), &empty).is_err());
}

/// Numbers of axes that no array has.
#[test]
fn extreme_arguments() {
    let a = ones([2, 3], DType::F64).unwrap();
    assert_eq!(tensordot(&a, &a, isize::MIN).unwrap().shape(), [2, 3, 2, 3]);
    let error = tensordot(&a, &a, isize::MAX).unwrap_err();
    assert_eq!(error.kind(), ErrorKind::Index);
    assert_eq!(error.message(), "tuple index out of range");
    let many = ones([1; 33], DType::F64).unwrap();
    assert_eq!(
        kron(&many, &a).unwrap_err().message(),
        "maximum supported dimension for an ndarray is currently 64, found 66"
    );
    assert_eq!(dot(&many, &many).unwrap().ndim(), 64);
    let more = ones([1; 34], DType::I64).unwrap();
    assert_eq!(dot(&many, &more).unwrap_err().message(), "dot: too many dimensions in result");
}

/// The larger of these symmetric products are computed as one triangle.
#[test]
fn symmetric_products() {
    for (m, n) in
        if cfg!(miri) { vec![(3, 5)] } else { vec![(2, 9), (128, 7), (129, 7), (200, 31)] }
    {
        let a = integers(m, n, 11);
        let want = matmul(&a, a.t()).unwrap();
        for dtype in [DType::F32, DType::F64, DType::C64, DType::C128] {
            let a = a.astype(&dtype).unwrap();
            let out = NdArray::zeros([m, m], &dtype).unwrap();
            assert_same(&matmul(&a, a.t()).unwrap(), &want);
            // NumPy gives the axes of the result the other way round to BLAS then.
            rustynumpy_core::ufuncs::MATMUL
                .call_into([(&a).into(), a.t().into()], &out.t())
                .unwrap();
            assert_same(&out, &want);
            let columns = a.t().copy().unwrap();
            assert_same(&dot(columns.t(), &columns).unwrap(), &want);
        }
    }
}

/// A result whose elements coincide holds the last of them. NumPy's BLAS refuses such vectors and
/// leaves the result as it was.
#[test]
fn coinciding_results() {
    let (a, x) = (integers(4, 5, 7), integers(1, 5, 8).reshape(5).unwrap());
    let want = matvec(&a, &x).unwrap().to_vec::<i64>().unwrap()[3];
    let (a, x) = (a.astype(DType::F64).unwrap(), x.astype(DType::F64).unwrap());
    let cell = NdArray::zeros([1], DType::F64).unwrap();
    let out = cell.view_layout(0, [4].into_iter().collect(), [0].into_iter().collect()).unwrap();
    rustynumpy_core::ufuncs::MATVEC.call_into([(&a).into(), (&x).into()], &out).unwrap();
    assert_eq!(cell.to_vec::<f64>().unwrap(), [want as f64]);
}

/// `errstate(all="raise")` applies to `dot`, which gives its name to the errors of `inner` as well.
#[test]
#[cfg_attr(miri, ignore = "Miri has no floating point flags")]
fn errors_that_raise() {
    let state = ErrState::default().with_mode(errstate::ALL, ErrMode::Raise);
    let big = NdArray::from_vec(vec![1e300, 1.0]);
    let results = errstate::with(state, || [dot(&big, &big), inner(&big, &big), vdot(&big, &big)]);
    for error in results[..2].iter().map(|x| x.as_ref().unwrap_err()) {
        assert_eq!(error.kind(), ErrorKind::FloatingPoint);
        assert_eq!(error.message(), "overflow encountered in dot");
    }
    assert_eq!(results[2].as_ref().unwrap().to_vec::<f64>().unwrap(), [f64::INFINITY]);
}
