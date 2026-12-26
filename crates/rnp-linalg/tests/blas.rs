//! Matrix products and friends against their definitions, for all element types,
//! instruction sets and memory layouts.

mod common;

use rnp_linalg::blas::{SimdLevel, set_simd_level};

const LEVELS: [SimdLevel; 3] = [SimdLevel::Portable, SimdLevel::Avx2, SimdLevel::Avx512];

for_all_types!(
    products,
    parts_of_products,
    outputs_need_not_be_initialised,
    nothing_to_add_up,
    not_finite,
    not_finite_inner_products,
    products_with_threads,
    symmetric_products,
    matrix_times_vector,
    vectors,
    factors_with_zeros,
    norms_do_not_overflow,
    triangles,
);

mod generic {
    use super::common::{Matrix, Rng, eps, scalar, size};
    use super::*;
    use rnp_linalg::Scalar;
    use rnp_linalg::blas::*;
    use rnp_math::Float;
    use rnp_math::fpstatus::{self, FpFlags};

    /// A matrix inside a buffer with arbitrary steps.
    struct Strided<T> {
        data: Vec<T>,
        start: usize,
        rs: isize,
        cs: isize,
    }

    impl<T: Scalar> Strided<T> {
        fn new(rng: &mut Rng, a: &Matrix<T>) -> Strided<T> {
            let (m, n) = (a.rows.max(1) as isize, a.cols.max(1) as isize);
            let (mut rs, mut cs) = match rng.below(6) {
                0 => (1, m),
                1 => (n, 1),
                2 => (1, m + 3),
                3 => (n + 2, 1),
                4 => (3, 3 * m + 1),
                _ => (2 * n, 2),
            };
            if rng.below(4) == 0 {
                rs = -rs;
            }
            if rng.below(4) == 0 {
                cs = -cs;
            }
            Strided::with_steps(a, rs, cs)
        }

        fn with_steps(a: &Matrix<T>, rs: isize, cs: isize) -> Strided<T> {
            let height = rs * (a.rows.max(1) as isize - 1);
            let width = cs * (a.cols.max(1) as isize - 1);
            let filler = scalar(f64::NAN, f64::NAN);
            let mut out = Strided {
                data: vec![filler; height.unsigned_abs() + width.unsigned_abs() + 1],
                start: (height.min(0) + width.min(0)).unsigned_abs(),
                rs,
                cs,
            };
            for j in 0..a.cols {
                for i in 0..a.rows {
                    let at = out.place(i, j);
                    out.data[at] = a.at(i, j);
                }
            }
            out
        }

        fn place(&self, i: usize, j: usize) -> usize {
            (self.start as isize + i as isize * self.rs + j as isize * self.cs) as usize
        }

        fn operand(&self, conj: bool) -> Operand<T> {
            let ptr = self.data.as_ptr().wrapping_add(self.start);
            Operand {
                conj,
                ..Operand::new(ptr, self.rs, self.cs)
            }
        }

        fn ptr(&mut self) -> *mut T {
            self.data.as_mut_ptr().wrapping_add(self.start)
        }

        /// The matrix. Checks that nothing outside it was written.
        fn matrix(&self, rows: usize, cols: usize) -> Matrix<T> {
            let mut rest = self.data.clone();
            let a = Matrix::new(rows, cols, |i, j| self.data[self.place(i, j)]);
            for j in 0..cols {
                for i in 0..rows {
                    rest[self.place(i, j)] = scalar(f64::NAN, f64::NAN);
                }
            }
            assert!(
                rest.iter().all(|x| x.has_nan()),
                "wrote outside of the matrix"
            );
            a
        }
    }

    fn conj_if<T: Scalar>(a: &Matrix<T>, conj: bool) -> Matrix<T> {
        Matrix::new(a.rows, a.cols, |i, j| a.at(i, j).conj_if(conj))
    }

    /// `alpha * A * B + beta * C`
    fn expected<T: Scalar>(
        alpha: T,
        a: &Matrix<T>,
        b: &Matrix<T>,
        beta: T,
        c: &Matrix<T>,
    ) -> Matrix<T> {
        let ab = a.mul(b);
        Matrix::new(c.rows, c.cols, |i, j| {
            alpha * ab.at(i, j) + beta * c.at(i, j)
        })
    }

    fn factors<T: Scalar>(rng: &mut Rng) -> (T, T) {
        let im = if rng.below(2) == 0 { 0.0 } else { -0.75 };
        let alpha = [1.0, -1.0, 0.5, 0.0][rng.below(4)];
        let beta = [0.0, 1.0, -2.0][rng.below(3)];
        (scalar(alpha, alpha * im), scalar(beta, beta * im))
    }

    pub fn products<T: Scalar>() {
        let mut rng = Rng(1);
        for round in 0..250 {
            set_simd_level(LEVELS[round % 3]);
            let limit = if round < 200 { 20 } else { 90 };
            let (m, n, k) = (rng.below(limit), rng.below(limit), rng.below(limit));
            let (a, b) = (rng.matrix::<T>(m, k), rng.matrix::<T>(k, n));
            let c = rng.matrix::<T>(m, n);
            let (alpha, beta) = factors::<T>(&mut rng);
            let (ca, cb) = (rng.below(2) == 1, rng.below(2) == 1);
            let (sa, sb) = (Strided::new(&mut rng, &a), Strided::new(&mut rng, &b));
            let mut sc = Strided::new(&mut rng, &c);
            let (rs, cs) = (sc.rs, sc.cs);
            // SAFETY: the operands have the given steps.
            unsafe {
                gemm(
                    m,
                    n,
                    k,
                    alpha,
                    sa.operand(ca),
                    sb.operand(cb),
                    beta,
                    sc.ptr(),
                    rs,
                    cs,
                )
            };
            let exact = expected(alpha, &conj_if(&a, ca), &conj_if(&b, cb), beta, &c);
            let error = sc.matrix(m, n).distance(&exact);
            assert!(
                error <= 4.0 * eps::<T>() * (k + 2) as f64,
                "{m} {n} {k}: {error}"
            );
        }
    }

    /// An element does not depend on how many others are calculated with it. Complex numbers
    /// are rounded differently in the smallest products.
    pub fn parts_of_products<T: Scalar>() {
        if T::COMPLEX {
            return;
        }
        let mut rng = Rng(9);
        for level in LEVELS {
            set_simd_level(level);
            for k in 1..5 {
                let (a, b) = (rng.matrix::<T>(5, k), rng.matrix::<T>(k, 5));
                let product = |m: usize, n: usize| {
                    let mut c = Matrix::zeros(m, n);
                    let a = Operand::new(a.data.as_ptr(), 1, 5);
                    let b = Operand::new(b.data.as_ptr(), 1, k as isize);
                    let to = c.data.as_mut_ptr();
                    // SAFETY: the matrices are stored column by column.
                    unsafe { gemm(m, n, k, T::one(), a, b, T::zero(), to, 1, m as isize) };
                    c
                };
                let all = product(5, 5);
                for (m, n) in [(1, 1), (2, 2), (3, 1), (1, 4)] {
                    assert_eq!(product(m, n), Matrix::new(m, n, |i, j| all.at(i, j)));
                }
            }
        }
    }

    pub fn outputs_need_not_be_initialised<T: Scalar>() {
        let mut rng = Rng(2);
        for level in LEVELS {
            set_simd_level(level);
            for n in [1, 3, 8, 30] {
                let (a, b) = (rng.matrix::<T>(n, n), rng.matrix::<T>(n, n));
                let mut c = Matrix::<T>::new(n, n, |_, _| scalar(f64::NAN, f64::INFINITY));
                let (one, zero, step) = (T::one(), T::zero(), n as isize);
                let (pa, pb) = (a.data.as_ptr(), b.data.as_ptr());
                let (pa, pb) = (Operand::new(pa, 1, step), Operand::new(pb, 1, step));
                // SAFETY: the matrices are stored column by column.
                let (_, flags) = fpstatus::capture(|| unsafe {
                    gemm(n, n, n, one, pa, pb, zero, c.data.as_mut_ptr(), 1, step)
                });
                assert!(c.distance(&a.mul(&b)) <= 4.0 * eps::<T>() * n as f64);
                assert!(!flags.contains(FpFlags::INVALID));
            }
        }
    }

    pub fn nothing_to_add_up<T: Scalar>() {
        let nan = Matrix::<T>::new(4, 4, |_, _| scalar(f64::NAN, 0.0));
        let a = Operand::new(nan.data.as_ptr(), 1, 4);
        let (zero, two) = (T::zero(), scalar::<T>(2.0, 0.0));
        let mut c = Matrix::<T>::identity(4, 4);
        // SAFETY: the matrices are stored column by column; empty ones are not read.
        unsafe {
            gemm(4, 4, 0, T::one(), a, a, two, c.data.as_mut_ptr(), 1, 4);
            assert_eq!(c, Matrix::identity(4, 4).scaled(2.0));
            // Zero means that the product is not wanted, NaN or not.
            gemm(4, 4, 4, zero, a, a, two, c.data.as_mut_ptr(), 1, 4);
            assert_eq!(c, Matrix::identity(4, 4).scaled(4.0));
            gemm(0, 4, 4, T::one(), a, a, zero, c.data.as_mut_ptr(), 1, 4);
            gemm(4, 0, 4, T::one(), a, a, zero, c.data.as_mut_ptr(), 1, 4);
            assert_eq!(c, Matrix::identity(4, 4).scaled(4.0));
            gemm(4, 4, 0, T::one(), a, a, zero, c.data.as_mut_ptr(), 1, 4);
            assert_eq!(c, Matrix::zeros(4, 4));
        }
    }

    pub fn not_finite<T: Scalar>() {
        // A value affects its row (or column) of the product and nothing else.
        for level in LEVELS {
            set_simd_level(level);
            for n in [2, 7, 33] {
                for bad in [f64::NAN, f64::INFINITY] {
                    let mut a = Matrix::<T>::new(n, n, |_, _| T::one());
                    let b = a.clone();
                    a.data[1] = scalar(bad, 0.0);
                    let mut c = Matrix::<T>::zeros(n, n);
                    let step = n as isize;
                    let pa = Operand::new(a.data.as_ptr(), 1, step);
                    let pb = Operand::new(b.data.as_ptr(), 1, step);
                    // SAFETY: the matrices are stored column by column.
                    let (_, flags) = fpstatus::capture(|| unsafe {
                        let c = c.data.as_mut_ptr();
                        gemm(n, n, n, T::one(), pa, pb, T::zero(), c, 1, step)
                    });
                    for j in 0..n {
                        for i in 0..n {
                            let x = c.at(i, j);
                            if i != 1 {
                                assert_eq!(x, scalar(n as f64, 0.0));
                            } else if bad.is_nan() || T::COMPLEX {
                                // Multiplying by a complex 1 turns infinity to NaN.
                                assert!(x.has_nan());
                            } else {
                                assert_eq!(x.re(), T::Real::INFINITY);
                            }
                        }
                    }
                    let invalid = flags.contains(FpFlags::INVALID);
                    assert_eq!(
                        invalid,
                        bad.is_infinite() && T::COMPLEX,
                        "{level:?} {n} {bad}"
                    );
                }
            }
        }
    }

    /// An infinite imaginary part makes the real part NaN.
    pub fn not_finite_inner_products<T: Scalar>() {
        for n in [1, 5, 20] {
            let mut x = Matrix::<T>::new(n, 1, |_, _| T::one());
            let y = Matrix::<T>::new(n, 1, |_, _| scalar(2.0, 3.0));
            x.data[n / 2] = scalar(f64::INFINITY, 0.0);
            for conj in [false, true] {
                // SAFETY: the vectors have `n` elements.
                let sum = unsafe { dot(n, x.data.as_ptr(), 1, y.data.as_ptr(), 1, conj) };
                assert_eq!(sum.re().is_nan(), T::COMPLEX);
                assert_eq!(sum.im().is_infinite(), T::COMPLEX);
            }
        }
    }

    pub fn products_with_threads<T: Scalar>() {
        // Long and thin so that the comparison stays cheap.
        let mut rng = Rng(3);
        for (m, n, k) in [(1500, 6, 850), (6, 1500, 850)] {
            let (a, b) = (rng.matrix::<T>(m, k), rng.matrix::<T>(k, n));
            let mut results = Vec::new();
            for threads in [1, 3] {
                set_num_threads(threads);
                assert_eq!(num_threads(), threads);
                let mut c = Matrix::<T>::zeros(m, n);
                let pa = Operand::new(a.data.as_ptr(), 1, m as isize);
                let pb = Operand::new(b.data.as_ptr(), 1, k as isize);
                let (one, zero, step) = (T::one(), T::zero(), m as isize);
                // SAFETY: the matrices are stored column by column.
                unsafe { gemm(m, n, k, one, pa, pb, zero, c.data.as_mut_ptr(), 1, step) };
                results.push(c);
            }
            set_num_threads(0);
            let error = results[0].distance(&results[1]);
            assert!(error <= 4.0 * eps::<T>() * k as f64, "{m} {n} {k}: {error}");
            assert!(results[0].distance(&a.mul(&b)) <= 4.0 * eps::<T>() * k as f64);
        }
    }

    pub fn symmetric_products<T: Scalar>() {
        let mut rng = Rng(4);
        for round in 0..60 {
            set_simd_level(LEVELS[round % 3]);
            let limit = if round < 40 { 12 } else { 120 };
            let (n, k) = (rng.below(limit), rng.below(limit / 2));
            let a = rng.matrix::<T>(n, k);
            let c = rng.hermitian::<T>(n);
            let sa = Strided::new(&mut rng, &a);
            let bound = 8.0 * eps::<T>() * (k + 2) as f64;
            for uplo in [Uplo::Lower, Uplo::Upper] {
                for hermitian in [false, true] {
                    let mut sc = Strided::new(&mut rng, &c);
                    let (rs, cs) = (sc.rs, sc.cs);
                    let (alpha, beta) = (scalar::<T>(-0.5, 0.0), scalar::<T>(2.0, 0.0));
                    let other = if hermitian {
                        a.adjoint()
                    } else {
                        Matrix::new(k, n, |i, j| a.at(j, i))
                    };
                    let exact = expected(alpha, &a, &other, beta, &c);
                    // SAFETY: the operands have the given steps.
                    unsafe {
                        let a = sa.operand(false);
                        syrk(uplo, n, k, alpha, a, hermitian, beta, sc.ptr(), rs, cs);
                    }
                    let got = sc.matrix(n, n);
                    for j in 0..n {
                        for i in 0..n {
                            let changed = if uplo == Uplo::Lower { i >= j } else { i <= j };
                            let x = if changed { exact.at(i, j) } else { c.at(i, j) };
                            assert!(size(got.at(i, j) - x) <= bound);
                        }
                    }
                }
            }
            // The full matrix, exactly symmetric.
            let mut sc = Strided::new(&mut rng, &c);
            let (rs, cs) = (sc.rs, sc.cs);
            // SAFETY: as above.
            unsafe { gram(n, k, sa.operand(false), sc.ptr(), rs, cs) };
            let got = sc.matrix(n, n);
            let transposed = Matrix::new(n, n, |i, j| got.at(j, i));
            assert_eq!(got, transposed);
            let other = Matrix::new(k, n, |i, j| a.at(j, i));
            assert!(got.distance(&a.mul(&other)) <= bound);
        }
    }

    pub fn matrix_times_vector<T: Scalar>() {
        let mut rng = Rng(5);
        for round in 0..150 {
            set_simd_level(LEVELS[round % 3]);
            let limit = if round < 100 { 12 } else { 150 };
            let (m, n) = (rng.below(limit), rng.below(limit));
            let op = [Op::N, Op::T, Op::C][rng.below(3)];
            let (from, to) = if op == Op::N { (n, m) } else { (m, n) };
            let a = rng.matrix::<T>(m, n);
            let (x, y) = (rng.matrix::<T>(from, 1), rng.matrix(to, 1));
            let (alpha, beta) = factors::<T>(&mut rng);
            let lda = (m.max(1) + rng.below(3)) as isize;
            let (sa, sx) = (Strided::with_steps(&a, 1, lda), Strided::new(&mut rng, &x));
            let mut sy = Strided::new(&mut rng, &y);
            let (pa, px) = (sa.operand(false).ptr, sx.operand(false).ptr);
            let (incx, py, incy) = (sx.rs, sy.ptr(), sy.rs);
            // SAFETY: the operands have the given steps.
            unsafe { gemv(op, m, n, alpha, pa, lda, px, incx, beta, py, incy) };
            let matrix = Matrix::new(to, from, |i, j| match op {
                Op::N => a.at(i, j),
                _ => a.at(j, i).conj_if(op == Op::C),
            });
            let error = sy
                .matrix(to, 1)
                .distance(&expected(alpha, &matrix, &x, beta, &y));
            assert!(
                error <= 4.0 * eps::<T>() * (from + 2) as f64,
                "{op:?} {m} {n}: {error}"
            );
        }
    }

    pub fn vectors<T: Scalar>() {
        let mut rng = Rng(6);
        for round in 0..150 {
            set_simd_level(LEVELS[round % 3]);
            let n = rng.below(if round < 100 { 10 } else { 200 });
            let (x, y) = (rng.matrix::<T>(n, 1), rng.matrix::<T>(n, 1));
            let (sx, mut sy) = (Strided::new(&mut rng, &x), Strided::new(&mut rng, &y));
            let (px, incx, incy) = (sx.operand(false).ptr, sx.rs, sy.rs);
            let bound = 4.0 * eps::<T>() * (n + 1) as f64;
            for conj in [false, true] {
                let exact = conj_if(&x, conj);
                let exact = Matrix::new(1, n, |_, j| exact.at(j, 0)).mul(&y);
                // SAFETY: the operands have the given steps.
                let got = unsafe { dot(n, px, incx, sy.ptr(), incy, conj) };
                assert!(size(got - exact.at(0, 0)) <= bound);
            }
            let f = rng.scalar::<T>();
            // SAFETY: as above.
            unsafe { axpy(n, f, px, incx, sy.ptr(), incy, false) };
            let exact = Matrix::new(n, 1, |i, _| y.at(i, 0) + f * x.at(i, 0));
            assert!(sy.matrix(n, 1).distance(&exact) <= bound);
            // SAFETY: as above.
            unsafe { scal(n, f, sy.ptr(), incy) };
            let exact = Matrix::new(n, 1, |i, _| f * exact.at(i, 0));
            assert!(sy.matrix(n, 1).distance(&exact) <= 2.0 * bound);
        }
    }

    /// Parts of a complex factor that are zero take no part in the products, except for groups
    /// of 128 bytes. The signs of zeros show this, and what becomes of infinities.
    pub fn factors_with_zeros<T: Scalar>() {
        const INF: f64 = f64::INFINITY;
        const NAN: f64 = f64::NAN;
        if !T::COMPLEX {
            return;
        }
        let group = 128 / size_of::<T>();
        let text = |x: T| format!("{:?}", (x.re().to_f64(), x.im().to_f64()));
        for level in LEVELS {
            set_simd_level(level);
            for (factor, x, in_group, single) in [
                ((-1.0, 0.0), (0.0, 0.0), (-0.0, 0.0), (-0.0, -0.0)),
                ((0.0, 1.0), (0.0, 0.0), (0.0, 0.0), (-0.0, 0.0)),
                ((2.0, 0.0), (INF, 1.0), (INF, NAN), (INF, 2.0)),
                ((0.0, 2.0), (INF, 1.0), (NAN, INF), (NAN, INF)),
                ((0.0, 0.0), (INF, 1.0), (NAN, NAN), (0.0, 0.0)),
            ] {
                let mut v = vec![scalar::<T>(x.0, x.1); group + 1];
                // SAFETY: the elements are contiguous.
                unsafe { scal(v.len(), scalar(factor.0, factor.1), v.as_mut_ptr(), 1) };
                assert_eq!(text(v[0]), format!("{in_group:?}"));
                assert_eq!(text(v[group - 1]), format!("{in_group:?}"));
                assert_eq!(text(v[group]), format!("{single:?}"));
            }
        }
    }

    pub fn norms_do_not_overflow<T: Scalar>() {
        let extremes = [
            1.0,
            T::Real::MAX.to_f64() / 64.0,
            T::Real::MIN_POSITIVE.to_f64(),
        ];
        for level in LEVELS {
            set_simd_level(level);
            for n in [0, 1, 2, 3, 17, 100] {
                for unit in extremes {
                    let x = Matrix::<T>::new(n, 1, |i, _| {
                        let sign = if i % 3 == 0 { -1.0 } else { 1.0 };
                        scalar(3.0 * sign * unit, 4.0 * unit)
                    });
                    let element = if T::COMPLEX { 5.0 } else { 3.0 };
                    let exact = element * (n as f64).sqrt();
                    // SAFETY: the elements are contiguous.
                    let got = unsafe { nrm2(n, x.data.as_ptr(), 1) };
                    let got = got.to_f64() / unit;
                    assert!(
                        (got - exact).abs() <= 1e-6 * exact.max(1.0),
                        "{n} {unit}: {got}"
                    );
                }
            }
            let mut x = [T::one(); 20];
            x[13] = scalar(f64::INFINITY, 0.0);
            // SAFETY: as above.
            assert_eq!(unsafe { nrm2(20, x.as_ptr(), 1) }, T::Real::INFINITY);
            x[4] = scalar(f64::NAN, 0.0);
            // SAFETY: as above.
            assert!(unsafe { nrm2(20, x.as_ptr(), 1) }.is_nan());
        }
    }

    pub fn triangles<T: Scalar>() {
        let mut rng = Rng(7);
        for round in 0..200 {
            set_simd_level(LEVELS[round % 3]);
            let limit = if round < 150 { 12 } else { 90 };
            let (m, n) = (rng.below(limit), rng.below(limit));
            let side = [Side::Left, Side::Right][rng.below(2)];
            let uplo = [Uplo::Lower, Uplo::Upper][rng.below(2)];
            let op = [Op::N, Op::T, Op::C][rng.below(3)];
            let diag = [Diag::NonUnit, Diag::Unit][rng.below(2)];
            let order = if side == Side::Left { m } else { n };
            // Strongly diagonal, with NaN where nobody should look.
            let a = Matrix::<T>::new(order, order, |i, j| {
                let inside = if uplo == Uplo::Lower { i > j } else { i < j };
                if inside {
                    rng.scalar::<T>()
                        .mul_real(T::Real::from_f64(1.0 / order as f64))
                } else if i == j && diag == Diag::NonUnit {
                    scalar::<T>(2.0, -1.0)
                } else {
                    scalar(f64::NAN, f64::NAN)
                }
            });
            let full = Matrix::<T>::new(order, order, |i, j| {
                let (i, j) = if op == Op::N { (i, j) } else { (j, i) };
                let inside = if uplo == Uplo::Lower { i > j } else { i < j };
                if inside || i == j && diag == Diag::NonUnit {
                    a.at(i, j).conj_if(op == Op::C)
                } else if i == j {
                    T::one()
                } else {
                    T::zero()
                }
            });
            let b = rng.matrix::<T>(m, n);
            let alpha = scalar::<T>([1.0, -0.5][rng.below(2)], 0.0);
            let bound = 10.0 * eps::<T>() * (order + 2) as f64;
            let times = |x: &Matrix<T>| match side {
                Side::Left => full.mul(x),
                Side::Right => x.mul(&full),
            };
            let (pa, lda) = (a.data.as_ptr(), order.max(1));
            let mut x = b.clone();
            // SAFETY: the matrices are stored column by column.
            unsafe {
                let px = x.data.as_mut_ptr();
                trsm(side, uplo, op, diag, m, n, alpha, pa, lda, px, m.max(1));
            }
            let scaled = b.scaled(alpha.re().to_f64());
            assert!(
                times(&x).distance(&scaled) <= bound,
                "{side:?} {uplo:?} {op:?} {m} {n}"
            );
            let mut x = b.clone();
            // SAFETY: as above.
            unsafe {
                let px = x.data.as_mut_ptr();
                trmm(side, uplo, op, diag, m, n, alpha, pa, lda, px, m.max(1));
            }
            let exact = times(&scaled);
            assert!(
                x.distance(&exact) <= bound,
                "{side:?} {uplo:?} {op:?} {m} {n}"
            );
        }
    }
}
