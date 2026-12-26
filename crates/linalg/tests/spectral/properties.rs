//! What the golden files do not cover: larger matrices, more shapes and stacks, the conversions of
//! arguments, and the memory accesses of the loops for Miri.

use rustynumpy_core::array::NdArray;
use rustynumpy_core::ufunc::UFuncOpts;
use rustynumpy_core::umath::{conjugate, matmul};
use rustynumpy_core::{DType, ErrorKind, Order, c64, c128, s};
use rustynumpy_linalg::gufuncs::spectral as gufunc;
use rustynumpy_linalg::norms::*;
use rustynumpy_linalg::spectral::*;

use crate::check::{matrices, norm_of};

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
    fn array(&mut self, dtype: &DType, shape: &[usize]) -> NdArray {
        let count = shape.iter().product();
        let elements = (0..count).map(|_| c128::new(self.next(), self.next())).collect();
        let a = NdArray::from_shape_vec(shape, elements).unwrap();
        if dtype.kind() == 'c' { a } else { a.real().unwrap() }.astype(dtype).unwrap()
    }
}

fn types() -> [DType; 4] {
    [DType::F32, DType::F64, DType::C64, DType::C128]
}

fn epsilon(a: &NdArray) -> f64 {
    crate::check::precision(a)
}

fn adjoint(a: &NdArray) -> NdArray {
    conjugate(a.m_t().unwrap()).unwrap()
}

fn assert_near(a: &NdArray, b: &NdArray, tolerance: f64) {
    assert_eq!(a.shape(), b.shape());
    let difference = norm_of(&(a - b));
    assert!(difference <= tolerance, "{difference:e} > {tolerance:e}");
}

fn assert_orthonormal(q: &NdArray, tolerance: f64) {
    for q in matrices(q) {
        let product = q.adjoint().times(&q);
        for i in 0..q.cols {
            for j in 0..q.cols {
                let error = (product.at(i, j) - f64::from(u8::from(i == j))).norm();
                assert!(error <= tolerance, "{error:e}");
            }
        }
    }
}

/// Every matrix is the product of its parts, for all types and shapes with `n` up to 60.
#[test]
fn decompositions() {
    let mut random = Random(1);
    let shapes: &[[usize; 3]] = if cfg!(miri) {
        &[[2, 3, 3], [1, 2, 4], [1, 3, 1]]
    } else {
        &[[3, 5, 5], [2, 30, 30], [1, 60, 60], [2, 40, 17], [2, 17, 40], [1, 60, 2], [1, 1, 50]]
    };
    for dtype in types() {
        for shape in shapes {
            let [_, m, n] = *shape;
            let a = random.array(&dtype, shape);
            let eps = 50.0 * m.max(n) as f64 * epsilon(&a);
            let size = norm_of(&a);
            for full_matrices in [false, true] {
                let opts = SvdOpts { full_matrices, ..Default::default() };
                let SvdOutput::Svd(SVDResult { u, s, vh }) = svd_with(&a, &opts).unwrap() else {
                    panic!("no vectors")
                };
                assert_orthonormal(&u, eps);
                assert_orthonormal(&adjoint(&vh), eps);
                let k = m.min(n);
                let u = u.i(s![.., .., ..k]).unwrap();
                let s = s.i(s![.., rustynumpy_core::NewAxis, ..]).unwrap();
                let product = matmul(&u * &s, vh.i(s![.., ..k, ..]).unwrap()).unwrap();
                assert_near(&product, &a, eps * size);
            }
            // The four equations of Moore and Penrose; random matrices are well conditioned
            // enough for them.
            let p = pinv(&a).unwrap();
            let (ap, pa) = (matmul(&a, &p).unwrap(), matmul(&p, &a).unwrap());
            let loose = 100.0 * eps * size * norm_of(&p);
            assert_near(&matmul(&ap, &a).unwrap(), &a, loose * size);
            assert_near(&matmul(&pa, &p).unwrap(), &p, loose * norm_of(&p));
            assert_near(&adjoint(&ap), &ap, loose);
            assert_near(&adjoint(&pa), &pa, loose);
            if m != n {
                continue;
            }
            let EigResult { eigenvalues: w, eigenvectors: v } = eig(&a).unwrap();
            let w = w.i(s![.., rustynumpy_core::NewAxis, ..]).unwrap();
            assert_near(&matmul(&a, &v).unwrap(), &(&v * &w), eps * size);
            let h = &a + &adjoint(&a);
            for uplo in [Triangle::Lower, Triangle::Upper] {
                let opts = EighOpts { uplo, ..Default::default() };
                let EighResult { eigenvalues: w, eigenvectors: v } = eigh_with(&h, &opts).unwrap();
                assert_orthonormal(&v, eps);
                let w = w.i(s![.., rustynumpy_core::NewAxis, ..]).unwrap();
                assert_near(&matmul(&h, &v).unwrap(), &(&v * &w), eps * norm_of(&h));
            }
        }
    }
}

/// `A^H (b - A x) = 0`, and `x` is orthogonal to the null space.
#[test]
fn least_squares() {
    let mut random = Random(2);
    let shapes: &[(usize, usize, usize)] = if cfg!(miri) {
        &[(3, 2, 2), (2, 3, 1)]
    } else {
        &[(50, 7, 3), (7, 50, 3), (30, 30, 1), (40, 26, 2), (26, 40, 0)]
    };
    for dtype in types() {
        for &(m, n, k) in shapes {
            let (a, b) = (random.array(&dtype, &[m, n]), random.array(&dtype, &[m, k]));
            let (x, residuals, rank, s) = lstsq(&a, &b).unwrap();
            assert_eq!((x.shape(), s.shape()), (&[n, k][..], &[m.min(n)][..]));
            assert_eq!(rank.item::<i32>().unwrap() as usize, m.min(n));
            let rest = &b - &matmul(&a, &x).unwrap();
            let eps = 1e4 * epsilon(&a) * (1.0 + norm_of(&x)) * norm_of(&a) * norm_of(&a);
            assert!(norm_of(&matmul(adjoint(&a), &rest).unwrap()) <= eps);
            if m > n {
                let sums = norm_with(&rest, &NormOpts { axis: 0.into(), ..Default::default() });
                let sums = sums.unwrap();
                assert_near(&residuals, &(&sums * &sums), eps);
            } else {
                assert_eq!(residuals.shape(), [0]);
                let p = pinv(&a).unwrap();
                assert_near(&matmul(p, &b).unwrap(), &x, 100.0 * eps);
            }
        }
    }
}

/// The ufuncs with operands at any distance, forwards and backwards, and single elements.
#[test]
fn strided_operands() {
    let mut random = Random(3);
    let all = types();
    for dtype in if cfg!(miri) { &all[2..3] } else { &all[..] } {
        let base = random.array(dtype, &[4, 6, 6]);
        for a in [
            base.i(s![..;2, ..;-2, 1..4]).unwrap(),
            base.i(s![..;-1, ..3, ..3]).unwrap().m_t().unwrap(),
            base.i(s![..1, 2..3, 2..3]).unwrap(),
        ] {
            let packed = a.copy_order(Order::C).unwrap();
            for ufunc in [&gufunc::EIGH_LO, &gufunc::EIGH_UP, &gufunc::EIG, &gufunc::SVD_F] {
                let expected = ufunc.call_with(&[(&packed).into()], &UFuncOpts::default()).unwrap();
                let out: Vec<NdArray> = expected
                    .iter()
                    .map(|r| {
                        // Every other element of a larger array, from the end.
                        let shape: Vec<usize> = r.shape().iter().map(|n| 2 * n).collect();
                        let big = NdArray::zeros(&shape[..], r.dtype()).unwrap();
                        let part: Vec<_> = shape.iter().map(|_| s![..;-2][0].clone()).collect();
                        big.i(&part[..]).unwrap()
                    })
                    .collect();
                let opts = UFuncOpts {
                    out: out.iter().cloned().map(Some).collect(),
                    ..Default::default()
                };
                ufunc.call_with(&[(&a).into()], &opts).unwrap();
                for (x, y) in out.iter().zip(&expected) {
                    // Miri varies the last digits of functions like `hypot` from call to call.
                    assert_near(x, y, if cfg!(miri) { 1e-4 } else { 0.0 });
                }
            }
        }
    }
}

#[test]
fn orders_of_norms() {
    let v = NdArray::from_vec(vec![3.0, -4.0]);
    let norm_of = |ord: NormOrd| norm_with(&v, &NormOpts { ord, ..Default::default() });
    let value = |ord: NormOrd| norm_of(ord).unwrap().item::<f64>().unwrap();
    assert_eq!(value(2.into()), 5.0);
    assert_eq!(value(2i64.into()), 5.0);
    assert_eq!(value(1.0.into()), 7.0);
    assert_eq!(value(0usize.into()), 2.0);
    assert_eq!(value(f32::INFINITY.into()), 4.0);
    assert_eq!(value((-f64::INFINITY).into()), 3.0);
    assert_eq!(value(NdArray::from_elem(1i32).into()), 7.0);
    let error = norm_of("fro".into()).unwrap_err();
    assert_eq!(error.message(), "Invalid norm order 'fro' for vectors");
    assert_eq!(error.kind(), ErrorKind::Value);
    let default = MatrixNormOpts::default();
    assert!(matches!(default.ord, NormOrd::Fro) && !default.keepdims);

    // `longdouble`, whose powers NumPy calculates with more digits.
    let x = NdArray::from_vec((0..10).map(f64::from).collect::<Vec<_>>());
    let x = x.astype(DType::LONGDOUBLE).unwrap();
    let r = norm_with(&x, &NormOpts { ord: 3.into(), ..Default::default() }).unwrap();
    assert_eq!(r.dtype(), &DType::LONGDOUBLE);
    assert!((r.astype(DType::F64).unwrap().item::<f64>().unwrap() - 2025f64.cbrt()).abs() < 1e-14);
}

/// `_to_real_if_imag_zero`
#[test]
fn real_eigenvalues() {
    let real = NdArray::from_vec(vec![c128::new(1.0, 0.0), c128::new(2.0, -0.0)]);
    let complex = NdArray::from_vec(vec![c128::new(1.0, 0.0), c128::new(2.0, 1e-300)]);
    let dtype = |w: &NdArray, t: DType| to_real_if_imag_zero(w, &t).unwrap().dtype().clone();
    assert_eq!(dtype(&real, DType::F64), DType::F64);
    assert_eq!(dtype(&real, DType::F32), DType::F32);
    assert_eq!(dtype(&real, DType::C128), DType::C128);
    assert_eq!(dtype(&complex, DType::F64), DType::C128);
    assert_eq!(dtype(&complex, DType::C64), DType::C64);
    let w = to_real_if_imag_zero(&real, &DType::F64).unwrap();
    assert_eq!(w.to_vec::<f64>().unwrap(), [1.0, 2.0]);
    let w = to_real_if_imag_zero(&complex, &DType::F32).unwrap();
    assert_eq!(w.to_vec::<c64>().unwrap(), [c64::new(1.0, 0.0), c64::new(2.0, 0.0)]);
}
