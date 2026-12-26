//! What must hold for every matrix, also where the results of NumPy cannot be compared: for
//! singular ones, in which rounding errors decide.

use rustynumpy_core::errstate::{self, ErrMode, ErrState};
use rustynumpy_core::manip::{identity, stack};
use rustynumpy_core::ufunc::{UFuncOpts, table};
use rustynumpy_core::umath::{conjugate, matmul};
use rustynumpy_core::{DType, ErrorKind, NdArray, Order, c128, s};
use rustynumpy_linalg::basic::*;
use rustynumpy_linalg::gufuncs::factor;

/// Numbers in `-1..1` that look random.
struct Random(u64);

impl Random {
    fn next(&mut self) -> f64 {
        // xorshift64*
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        (self.0.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 11) as f64 / (1u64 << 52) as f64 - 1.0
    }
    fn matrix(&mut self, dtype: &DType, rows: usize, cols: usize) -> NdArray {
        let elements = (0..rows * cols).map(|_| c128::new(self.next(), self.next())).collect();
        let a = NdArray::from_shape_vec([rows, cols], elements).unwrap();
        if matches!(dtype.kind(), 'c') { a } else { a.real().unwrap() }.astype(dtype).unwrap()
    }
}

fn types() -> [DType; 4] {
    [DType::F32, DType::F64, DType::C64, DType::C128]
}

fn epsilon(a: &NdArray) -> f64 {
    if matches!(a.dtype().itemsize() / if a.dtype().kind() == 'c' { 2 } else { 1 }, 4) {
        f32::EPSILON.into()
    } else {
        f64::EPSILON
    }
}

fn adjoint(a: &NdArray) -> NdArray {
    conjugate(a.m_t().unwrap()).unwrap()
}

/// The largest absolute value.
fn size(a: &NdArray) -> f64 {
    let all = a.astype(DType::C128).unwrap().to_vec::<c128>().unwrap();
    all.iter().map(|x| x.norm()).fold(0.0, f64::max)
}

fn assert_near(a: &NdArray, b: &NdArray, tolerance: f64) {
    assert_eq!(a.shape(), b.shape());
    let difference = size(&(a - b));
    assert!(difference <= tolerance, "{difference:e} > {tolerance:e}");
}

/// `Q^H * Q = I` and `Q * R = A` within the bounds of Householder's method, whatever the rank is.
fn check_qr(a: &NdArray) {
    let (m, n) = (a.shape()[0], a.shape()[1]);
    let eps = 4.0 * m.max(n) as f64 * epsilon(a);
    for mode in [QrMode::Reduced, QrMode::Complete] {
        let opts = QrOpts { mode, ..Default::default() };
        let QrOutput::Qr(QRResult { q, r }) = qr_with(a, &opts).unwrap() else { panic!() };
        let k = if mode == QrMode::Complete { m } else { m.min(n) };
        assert_eq!((q.shape(), r.shape()), (&[m, k][..], &[k, n][..]));
        assert_eq!((q.dtype(), r.dtype()), (a.dtype(), a.dtype()));
        assert_near(&matmul(adjoint(&q), &q).unwrap(), &identity(k).unwrap(), eps);
        assert_near(&matmul(&q, &r).unwrap(), a, eps * size(a));
    }
}

#[test]
fn qr_of_any_rank() {
    let mut random = Random(1);
    for dtype in types() {
        for (m, n) in [(1, 1), (4, 3), (3, 4), (9, 9), (20, 11), (11, 20), (40, 37)] {
            if cfg!(miri) && m * n > 12 {
                continue;
            }
            check_qr(&random.matrix(&dtype, m, n));
            for rank in [0, 1, m.min(n) / 2] {
                let (left, right) =
                    (random.matrix(&dtype, m, rank), random.matrix(&dtype, rank, n));
                check_qr(&matmul(&left, &right).unwrap());
            }
        }
    }
}

/// `L * L^H = A`, and a stack gives the same bits as its matrices one by one.
#[test]
fn stacks_are_matrices_side_by_side() {
    let mut random = Random(2);
    let same = |all: &NdArray, i: i64, one: &NdArray| {
        let part = all.i(i).unwrap();
        assert_eq!((part.dtype(), part.shape()), (one.dtype(), one.shape()));
        // Miri changes the last digits of logarithms and exponentials at random.
        let part = if cfg!(miri) { one.clone() } else { part };
        assert_eq!(part.tobytes(Order::C).unwrap(), one.tobytes(Order::C).unwrap());
    };
    for dtype in types() {
        for n in [1, 2, 3, 6, 17] {
            if cfg!(miri) && (n != 3 || dtype == DType::F32 || dtype == DType::C128) {
                continue;
            }
            let matrices: Vec<NdArray> = (0..4).map(|_| random.matrix(&dtype, n, n)).collect();
            let b = random.matrix(&dtype, n, 2);
            let spd: Vec<NdArray> = (matrices.iter())
                .map(|a| {
                    matmul(a, adjoint(a)).unwrap() + identity(n).unwrap().astype(&dtype).unwrap()
                })
                .collect();
            for order in ['C', 'F'] {
                let group = |list: &[NdArray]| {
                    let all = stack(list, if order == 'C' { 0 } else { 2 }).unwrap();
                    if order == 'C' { all } else { all.transpose([2, 0, 1]).unwrap() }
                };
                let (all, all_spd) = (group(&matrices), group(&spd));
                let (x, inverse, d) = (solve(&all, &b).unwrap(), inv(&all).unwrap(), det(&all));
                let (d, sl) = (d.unwrap(), slogdet(&all).unwrap());
                let (l, f) = (cholesky(&all_spd).unwrap(), qr(&all).unwrap());
                for (i, a) in matrices.iter().enumerate() {
                    let at = i as i64;
                    same(&x, at, &solve(a, &b).unwrap());
                    same(&inverse, at, &inv(a).unwrap());
                    same(&d, at, &det(a).unwrap());
                    let one = slogdet(a).unwrap();
                    same(&sl.sign, at, &one.sign);
                    same(&sl.logabsdet, at, &one.logabsdet);
                    let one = qr(a).unwrap();
                    same(&f.q, at, &one.q);
                    same(&f.r, at, &one.r);
                    let one = cholesky(&spd[i]).unwrap();
                    same(&l, at, &one);
                    let product = matmul(&one, adjoint(&one)).unwrap();
                    let bound = 4.0 * n as f64 * epsilon(a) * size(&spd[i]);
                    assert_near(&product, &spd[i], bound);
                }
            }
        }
    }
}

/// Larger than the parts in which the copies between operands and work arrays are done, and
/// than the blocks of the factorisations.
#[test]
fn large_matrices() {
    let mut random = Random(3);
    for dtype in [DType::F64, DType::C128] {
        let n = 70;
        let shift = identity(n).unwrap() * 4.0 * (n as f64).sqrt();
        let a = random.matrix(&dtype, n, n) + shift.astype(&dtype).unwrap();
        for a in [a.copy().unwrap(), a.copy_order(Order::F).unwrap()] {
            let bound = 100.0 * n as f64 * f64::EPSILON;
            let unit = identity(n).unwrap();
            assert_near(&matmul(&a, inv(&a).unwrap()).unwrap(), &unit, bound);
            let b = random.matrix(&dtype, n, 45);
            assert_near(&matmul(&a, solve(&a, &b).unwrap()).unwrap(), &b, bound);
            let spd = matmul(&a, adjoint(&a)).unwrap();
            let upper = CholeskyOpts { upper: true, ..Default::default() };
            let (l, u) = (cholesky(&spd).unwrap(), cholesky_with(&spd, &upper).unwrap());
            assert_near(&matmul(&l, adjoint(&l)).unwrap(), &spd, bound * size(&spd));
            assert_near(&matmul(adjoint(&u), &u).unwrap(), &spd, bound * size(&spd));
            check_qr(&a);
        }
    }
}

/// The settings for floating point errors do not matter where NumPy sets its own, and the results
/// of `det` follow them.
#[test]
fn settings_for_errors() {
    let ones = NdArray::from_shape_vec([2, 2], vec![1.0; 4]).unwrap();
    let huge = NdArray::from_shape_vec([2, 2], vec![1e200, 0.0, 0.0, 1e200]).unwrap();
    for mode in [ErrMode::Raise, ErrMode::Ignore] {
        errstate::with(ErrState::default().with_mode(errstate::ALL, mode), || {
            let e = inv(&ones).unwrap_err();
            assert_eq!((e.kind(), &*e.message()), (ErrorKind::LinAlg, "Singular matrix"));
            let e = cholesky(&-&ones).unwrap_err();
            let message = "Matrix is not positive definite";
            assert_eq!((e.kind(), &*e.message()), (ErrorKind::LinAlg, message));
            inv(&huge).unwrap();
            qr(&huge).unwrap();
            match det(&huge) {
                // Miri does not track the floating point status.
                Ok(d) => {
                    assert!(mode == ErrMode::Ignore || cfg!(miri));
                    assert!(d.item::<f64>().unwrap().is_infinite());
                }
                Err(e) => {
                    assert_eq!(e.kind(), ErrorKind::FloatingPoint);
                    assert_eq!(e.message(), "overflow encountered in det");
                }
            }
        });
    }
}

/// `qr_r_raw` replaces its operand, but nothing that is read-only, unlike in NumPy.
#[test]
fn operands_that_are_replaced() {
    let new = || NdArray::from_shape_vec([2, 2], vec![3.0, 1.0, 4.0, 2.0]).unwrap();
    let raw = |a: &NdArray| factor::QR_R_RAW.call([a.into()]).unwrap().to_vec::<f64>().unwrap();
    let (a, mut read_only) = (new(), new());
    read_only.set_writeable(false).unwrap();
    assert_eq!(raw(&a), raw(&read_only));
    assert!((a.get::<f64>(&[0, 0]).unwrap() + 5.0).abs() < 1e-14);
    assert_eq!(read_only.to_vec::<f64>().unwrap(), new().to_vec::<f64>().unwrap());
    // Integers are converted, and stay.
    let integers = new().astype(DType::I64).unwrap();
    assert_eq!(raw(&integers), raw(&new()));
    assert_eq!(integers.to_vec::<i64>().unwrap(), [3, 1, 4, 2]);
}

/// NumPy reads beyond the end of `tau` here.
#[test]
fn wrong_number_of_reflectors() {
    let (a, tau) = (NdArray::zeros([3, 2], DType::F64), NdArray::zeros([1], DType::F64));
    let e = factor::QR_REDUCED.call([a.unwrap().into(), tau.unwrap().into()]).unwrap_err();
    assert_eq!(e.kind(), ErrorKind::Value);
    assert!(e.message().ends_with("Got m=3 and n=2, so k must be 2, but got k=1."), "{e}");
}

/// A repeated number may be a matrix that does not fit into any memory.
#[test]
fn matrices_without_memory() {
    let n = 1usize << 28;
    let a = NdArray::zeros([1, 1], DType::F64).unwrap().broadcast_to([n, n]).unwrap();
    for result in [det(&a), inv(&a), cholesky(&a), solve(&a, &a)] {
        assert_eq!(result.unwrap_err().kind(), ErrorKind::Memory);
    }
}

/// The results do not share memory with the operands, except where NumPy's do.
#[test]
fn powers_and_views() {
    let a = NdArray::from_shape_vec([2, 2], vec![1, 1, 0, 1]).unwrap();
    assert!(matrix_power(&a, 1).unwrap().storage().ptr_eq(a.storage()));
    assert_eq!(
        matrix_power(&a, 1_000_000_007).unwrap().get::<i32>(&[0, 1]).unwrap(),
        1_000_000_007
    );
    assert!(matrix_transpose(&a).unwrap().storage().ptr_eq(a.storage()));
    assert!(diagonal(&a).unwrap().storage().ptr_eq(a.storage()));
    assert_eq!(trace(&a).unwrap().item::<i64>().unwrap(), 2);
    let opts = UFuncOpts::default();
    let outputs = table::MATMUL.call_with(&[(&a).into(), (&a).into()], &opts).unwrap();
    assert_eq!(outputs[0].i(s![0, 1]).unwrap().item::<i32>().unwrap(), 2);
}
