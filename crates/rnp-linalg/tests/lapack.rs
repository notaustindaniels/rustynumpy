//! Decompositions: the factors must multiply to the original matrix, have the
//! promised structure and follow LAPACK's conventions.

mod common;

for_all_types!(
    lu_decomposition,
    singular_systems,
    infinite_pivots,
    tiny_pivots,
    cholesky_decomposition,
    not_positive_definite,
    qr_decomposition,
    qr_decomposition_with_nan,
    singular_values,
    singular_values_of_extreme_matrices,
    least_squares,
    rank_decisions,
    hermitian_eigenvalues,
    hermitian_special_cases,
    general_eigenvalues,
    defective_matrices,
    garbage_terminates,
);

mod generic {
    use super::common::{Matrix, Rng, eps, scalar, size};
    use rnp_linalg::Scalar;
    use rnp_linalg::blas::{Op, Side, Uplo};
    use rnp_linalg::lapack::*;
    use rnp_math::{Complex, Float};

    /// Sizes around those at which the algorithms change.
    const SIZES: [usize; 14] = [0, 1, 2, 3, 4, 5, 8, 13, 25, 26, 31, 40, 65, 90];

    fn hilbert<T: Scalar>(m: usize, n: usize) -> Matrix<T> {
        Matrix::new(m, n, |i, j| scalar(1.0 / (i + j + 1) as f64, 0.0))
    }

    fn rank_one<T: Scalar>(m: usize, n: usize) -> Matrix<T> {
        Matrix::new(m, n, |i, j| scalar((i + 1) as f64 * (2.0 - j as f64), 0.0))
    }

    pub fn lu_decomposition<T: Scalar>() {
        let mut rng = Rng(1);
        for m in SIZES {
            for n in [m, m / 2, m + 3] {
                let a = rng.matrix::<T>(m, n);
                let k = m.min(n);
                let mut lu = a.clone();
                let mut pivots = vec![0; k];
                assert_eq!(getrf(lu.view(), &mut pivots), None);
                let l = Matrix::new(m, k, |i, j| match i.cmp(&j) {
                    core::cmp::Ordering::Less => T::zero(),
                    core::cmp::Ordering::Equal => T::one(),
                    core::cmp::Ordering::Greater => lu.at(i, j),
                });
                // Pivoting keeps the multipliers small. What it compares is |re| + |im|.
                let limit = if T::COMPLEX { 1.415 } else { 1.0 };
                assert!(l.data.iter().all(|&x| size(x) <= limit));
                let mut permuted = a.clone();
                for (i, &p) in pivots.iter().enumerate() {
                    assert!(p >= i && p < m);
                    for j in 0..n {
                        permuted.data.swap(i + j * m, p + j * m);
                    }
                }
                let u = lu.upper().block(0, 0, k, n);
                let error = l.mul(&u).distance(&permuted);
                assert!(
                    error <= eps::<T>() * (10 + 2 * k) as f64,
                    "{m} {n}: {error}"
                );
                if m != n {
                    continue;
                }

                let b = rng.matrix::<T>(n, 3);
                for (op, matrix) in [
                    (Op::N, a.clone()),
                    (Op::T, Matrix::new(n, n, |i, j| a.at(j, i))),
                    (Op::C, a.adjoint()),
                ] {
                    let mut x = b.clone();
                    getrs(op, lu.view(), &pivots, x.view());
                    let error = matrix.mul(&x).distance(&b);
                    let bound = eps::<T>() * (10 + 4 * n) as f64 * (1.0 + x.max());
                    assert!(error <= bound, "{op:?} {n}: {error}");
                }
                let mut x = b.clone();
                let mut copy = a.clone();
                assert_eq!(gesv(copy.view(), &mut pivots, x.view()), Ok(()));
                assert!(
                    a.mul(&x).distance(&b) <= eps::<T>() * (10 + 4 * n) as f64 * (1.0 + x.max())
                );
                assert_eq!(getri(lu.view(), &pivots), Ok(()));
                let bound = eps::<T>() * (10 + 4 * n) as f64 * (1.0 + lu.max());
                assert!(lu.mul(&a).distance(&Matrix::identity(n, n)) <= bound * n as f64);
            }
        }
    }

    pub fn singular_systems<T: Scalar>() {
        let a = Matrix::<T>::from_rows([[1.0, 2.0, 0.0], [2.0, 4.0, 1.0], [4.0, 8.0, 3.0]]);
        let mut pivots = [0; 3];
        let mut b = Matrix::<T>::identity(3, 3);
        assert_eq!(getrf(a.clone().view(), &mut pivots), Some(1));
        let result = gesv(a.clone().view(), &mut pivots, b.view());
        assert_eq!(result, Err(Error::Singular(1)));
        let mut lu = a;
        getrf(lu.view(), &mut pivots);
        assert_eq!(getri(lu.view(), &pivots), Err(Error::Singular(1)));
        for n in [1, 5, 60] {
            let mut pivots = vec![0; n];
            let mut zero = Matrix::<T>::zeros(n, n);
            assert_eq!(getrf(zero.view(), &mut pivots), Some(0));
        }
        assert_eq!(
            Error::Singular(1).to_string(),
            "diagonal element 1 of a factor is zero"
        );
    }

    /// A column divided by infinity is zero, also where it is infinite itself. OpenBLAS does
    /// this in the decompositions that it has not taken from LAPACK.
    pub fn infinite_pivots<T: Scalar>() {
        let inf = f64::INFINITY;
        let a = [[inf, 1.0, 2.0], [inf, 3.0, 1.0], [5.0, 1.0, 4.0]];
        let mut lu = Matrix::<T>::new(3, 3, |i, j| scalar(a[i][j], 0.0));
        assert_eq!(getrf(lu.view(), &mut [0; 3]), None);
        assert!((1..3).all(|i| lu.at(i, 0) == T::zero()));
        assert!((1..3).all(|j| lu.at(j, j).re().is_finite()));

        let mut l = Matrix::<T>::new(2, 2, |i, j| scalar([[inf, 0.0], [inf, 4.0]][i][j], 0.0));
        assert_eq!(potrf(Uplo::Lower, l.view()), Ok(()));
        assert!(l.at(1, 0) == T::zero() && l.at(1, 1) == scalar(2.0, 0.0));
    }

    /// OpenBLAS does not divide by numbers whose reciprocal might overflow. It leaves the
    /// column as it is then, with the pivot where it was.
    pub fn tiny_pivots<T: Scalar>() {
        let normal = T::Real::MIN_POSITIVE.to_f64();
        for (pivot, is_divided) in [(normal, true), (normal / 2.0, false)] {
            let a = [[pivot / 2.0, 2.0], [pivot, 3.0]];
            let mut lu = Matrix::<T>::new(2, 2, |i, j| scalar(a[i][j], 0.0));
            let mut pivots = [0; 2];
            assert_eq!(getrf(lu.view(), &mut pivots), None);
            assert_eq!(pivots, [1, 1]);
            let column = if is_divided {
                [pivot, 0.5]
            } else {
                [pivot / 2.0, pivot]
            };
            assert!((0..2).all(|i| lu.at(i, 0) == scalar(column[i], 0.0)));
        }
    }

    pub fn cholesky_decomposition<T: Scalar>() {
        let mut rng = Rng(2);
        for n in SIZES {
            let b = rng.matrix::<T>(n, n);
            let mut a = b.mul(&b.adjoint());
            for i in 0..n {
                a.data[i * (n + 1)] += T::one();
            }
            for uplo in [Uplo::Lower, Uplo::Upper] {
                // The other triangle must neither be read nor written.
                let nan = scalar(f64::NAN, 0.0);
                let other = |i: usize, j: usize| if uplo == Uplo::Lower { i < j } else { i > j };
                let mut f = Matrix::new(n, n, |i, j| if other(i, j) { nan } else { a.at(i, j) });
                assert_eq!(potrf(uplo, f.view()), Ok(()));
                for j in 0..n {
                    for i in 0..n {
                        assert_eq!(f.at(i, j).has_nan(), other(i, j));
                    }
                }
                let x = rng.matrix::<T>(n, 2);
                let mut y = a.mul(&x);
                potrs(uplo, f.view(), y.view());
                let condition = a.max() * n as f64;
                assert!(y.distance(&x) <= 20.0 * eps::<T>() * condition * (n + 1) as f64);
                let f = Matrix::new(
                    n,
                    n,
                    |i, j| if other(i, j) { T::zero() } else { f.at(i, j) },
                );
                let product = match uplo {
                    Uplo::Lower => f.mul(&f.adjoint()),
                    Uplo::Upper => f.adjoint().mul(&f),
                };
                assert!(product.distance(&a) <= eps::<T>() * (5 + n) as f64 * a.max());
                for i in 0..n {
                    assert!(f.at(i, i).re() > T::Real::ZERO && f.at(i, i).im() == T::Real::ZERO);
                }
            }
        }
    }

    pub fn not_positive_definite<T: Scalar>() {
        for uplo in [Uplo::Lower, Uplo::Upper] {
            for (n, bad) in [(1, 0), (4, 2), (50, 0), (50, 33), (50, 49)] {
                let mut a = Matrix::<T>::identity(n, n);
                a.data[bad * (n + 1)] = -T::one();
                let result = potrf(uplo, a.view());
                assert_eq!(result, Err(Error::NotPositiveDefinite(bad + 1)));
            }
            let mut a = Matrix::<T>::from_rows([[1.0, 2.0], [2.0, 1.0]]);
            let result = potrf(uplo, a.view());
            assert_eq!(result, Err(Error::NotPositiveDefinite(2)));
        }
    }

    pub fn qr_decomposition<T: Scalar>() {
        let mut rng = Rng(3);
        for m in SIZES {
            for n in [m, m / 3, m + 5] {
                let a = rng.matrix::<T>(m, n);
                let k = m.min(n);
                let mut packed = a.clone();
                let mut tau = vec![T::zero(); k];
                geqrf(packed.view(), &mut tau);
                let r = packed.upper().block(0, 0, k, n);
                for i in 0..k {
                    // The diagonal of R is real, and the first reflection maps the first
                    // column to a multiple of the unit vector with the opposite sign.
                    assert!(r.at(i, i).im() == T::Real::ZERO || i + 1 == m);
                }
                if m > 1 && k > 0 {
                    assert!((r.at(0, 0).re() < T::Real::ZERO) == (a.at(0, 0).re() > T::Real::ZERO));
                }
                let bound = eps::<T>() * (10 + 2 * m) as f64;
                for cols in [k, m] {
                    let mut q = Matrix::<T>::zeros(m, cols);
                    let v = packed.block(0, 0, m, k);
                    q.data[..m * k].copy_from_slice(&v.data);
                    orgqr(q.view(), &tau);
                    assert!(q.orthogonality() <= bound, "{m} {n} {cols}");
                    let thin = q.block(0, 0, m, k);
                    assert!(thin.mul(&r).distance(&a) <= bound, "{m} {n} {cols}");
                }
                // Q^H * A = R without forming Q.
                let mut c = a.clone();
                let mut v = packed.block(0, 0, m, k);
                ormqr(Side::Left, Op::C, v.view(), &tau, c.view());
                assert!(c.block(0, 0, k, n).distance(&r) <= bound);
                ormqr(Side::Left, Op::N, v.view(), &tau, c.view());
                assert!(c.distance(&a) <= 2.0 * bound);
                let mut c = a.adjoint();
                ormqr(Side::Right, Op::N, v.view(), &tau, c.view());
                assert!(c.block(0, 0, n, k).distance(&r.adjoint()) <= bound);
            }
        }
    }

    fn check_svd<T: Scalar>(a: &Matrix<T>) {
        let (m, n) = (a.rows, a.cols);
        let k = m.min(n);
        let bound = eps::<T>() * (20 + 3 * (m + n)) as f64;
        let mut values = vec![T::Real::ZERO; k];
        let mut empty = Matrix::<T>::zeros(0, 0);
        let none = empty.view();
        assert_eq!(
            gesdd(SvdVectors::None, a.clone().view(), &mut values, none, none),
            Ok(())
        );
        let first = values.first().map_or(0.0, |x| x.to_f64());
        for (kind, cols, rows) in [(SvdVectors::Thin, k, k), (SvdVectors::Full, m, n)] {
            let mut s = vec![T::Real::ZERO; k];
            let (mut u, mut vt) = (Matrix::<T>::zeros(m, cols), Matrix::<T>::zeros(rows, n));
            let result = gesdd(kind, a.clone().view(), &mut s, u.view(), vt.view());
            assert_eq!(result, Ok(()));
            if k == 0 {
                continue;
            }
            assert!(s.is_sorted_by(|x, y| x >= y) && s[k - 1] >= T::Real::ZERO);
            for (x, y) in s.iter().zip(&values) {
                assert!((x.to_f64() - y.to_f64()).abs() <= bound * first);
            }
            assert!(u.orthogonality() <= bound, "{kind:?} {m} {n}");
            assert!(vt.adjoint().orthogonality() <= bound, "{kind:?} {m} {n}");
            let (u, vt) = (u.block(0, 0, m, k), vt.block(0, 0, k, n));
            let product = u.mul(&Matrix::diagonal(&s)).mul(&vt);
            assert!(product.distance(a) <= bound * first, "{kind:?} {m} {n}");
        }
    }

    /// NaN in one column does not spread to what does not depend on it.
    pub fn qr_decomposition_with_nan<T: Scalar>() {
        let mut rng = Rng(5);
        for n in [3, 9, 20] {
            let a = rng.matrix::<T>(n, n);
            let with_nan = |i, j| {
                if j == 1 {
                    scalar(f64::NAN, 0.0)
                } else {
                    a.at(i, j)
                }
            };
            let mut q = Matrix::new(n, n, with_nan);
            let mut tau = vec![T::zero(); n];
            geqrf(q.view(), &mut tau);
            for j in (0..n).filter(|&j| j != 1) {
                assert!((0..=j).all(|i| q.at(i, j).has_nan() == (i > 0)));
            }
            orgqr(q.view(), &tau);
            assert!((0..n).all(|i| !q.at(i, 0).has_nan() && q.at(i, 1).has_nan()));
        }
    }

    pub fn singular_values<T: Scalar>() {
        let mut rng = Rng(4);
        for m in SIZES {
            for n in [m, m / 2, 2 * m + 1] {
                check_svd(&rng.matrix::<T>(m, n));
            }
            check_svd(&hilbert::<T>(m, m));
            check_svd(&rank_one::<T>(m, m + 1));
        }
        check_svd(&rng.matrix::<T>(300, 7));
        check_svd(&rng.matrix::<T>(7, 300));
    }

    pub fn singular_values_of_extreme_matrices<T: Scalar>() {
        let mut rng = Rng(5);
        let (huge, tiny) = (
            T::Real::MAX.to_f64() / 1e4,
            T::Real::MIN_POSITIVE.to_f64() * 1e4,
        );
        for n in [2, 9, 40] {
            let a = rng.matrix::<T>(n, n);
            let mut exact = vec![T::Real::ZERO; n];
            let mut empty = Matrix::<T>::zeros(0, 0);
            let none = empty.view();
            gesdd(SvdVectors::None, a.clone().view(), &mut exact, none, none).unwrap();
            for unit in [huge, tiny] {
                let mut s = vec![T::Real::ZERO; n];
                let (mut u, mut vt) = (Matrix::<T>::zeros(n, n), Matrix::<T>::zeros(n, n));
                let mut scaled = a.scaled(unit);
                gesdd(SvdVectors::Full, scaled.view(), &mut s, u.view(), vt.view()).unwrap();
                assert!(u.orthogonality().max(vt.orthogonality()) <= eps::<T>() * 200.0);
                for (x, y) in s.iter().zip(&exact) {
                    let error = (x.to_f64() / unit - y.to_f64()).abs();
                    assert!(error <= 1e3 * eps::<T>() * exact[0].to_f64());
                }
            }
        }
        let mut s = [T::Real::ONE; 3];
        let (mut u, mut vt) = (Matrix::<T>::zeros(3, 3), Matrix::<T>::zeros(3, 3));
        let mut zero = Matrix::<T>::zeros(3, 3);
        gesdd(SvdVectors::Full, zero.view(), &mut s, u.view(), vt.view()).unwrap();
        assert_eq!(s, [T::Real::ZERO; 3]);
        assert!(u.orthogonality() == 0.0 && vt.orthogonality() == 0.0);
    }

    pub fn least_squares<T: Scalar>() {
        let mut rng = Rng(6);
        for m in [1, 2, 3, 7, 26, 60] {
            for n in [m, m / 2 + 1, m + 4, 3 * m] {
                let a = rng.matrix::<T>(m, n);
                let b = rng.matrix::<T>(m, 2);
                let (k, ldb) = (m.min(n), m.max(n));
                let mut x = Matrix::zeros(ldb, 2);
                for j in 0..2 {
                    for i in 0..m {
                        x.data[i + j * ldb] = b.at(i, j);
                    }
                }
                let mut s = vec![T::Real::ZERO; k];
                let cut = T::Real::from_f64(-1.0);
                assert_eq!(gelsd(a.clone().view(), x.view(), &mut s, cut), Ok(k));
                let condition = s[0].to_f64() / s[k - 1].to_f64();
                let solution = x.block(0, 0, n, 2);
                let bound = eps::<T>() * condition * condition * (20 + 4 * (m + n)) as f64;
                let residual = {
                    let ax = a.mul(&solution);
                    Matrix::new(m, 2, |i, j| b.at(i, j) - ax.at(i, j))
                };
                // The residual is orthogonal to the columns of A, and zero if A has full
                // row rank; the solution is a combination of the rows.
                let normal = a.adjoint().mul(&residual);
                assert!(normal.max() <= bound * (1.0 + solution.max()), "{m} {n}");
                if m <= n {
                    assert!(residual.max() <= bound * (1.0 + solution.max()), "{m} {n}");
                    let mut y = b.clone();
                    let aah = a.mul(&a.adjoint());
                    let mut pivots = vec![0; m];
                    gesv(aah.clone().view(), &mut pivots, y.view()).unwrap();
                    let minimal = a.adjoint().mul(&y);
                    let bound = bound * condition * (1.0 + solution.max());
                    assert!(minimal.distance(&solution) <= bound, "{m} {n}");
                } else {
                    // The rest of the output has the norm of the residual.
                    let sum = |a: &Matrix<T>, j: usize| -> f64 {
                        (0..a.rows).map(|i| size(a.at(i, j)).powi(2)).sum()
                    };
                    let rest = x.block(n, 0, m - n, 2);
                    for j in 0..2 {
                        let error = (sum(&rest, j) - sum(&residual, j)).abs();
                        assert!(error <= bound * m as f64, "{m} {n}");
                    }
                }
            }
        }
    }

    pub fn rank_decisions<T: Scalar>() {
        let negative = T::Real::from_f64(-1.0);
        for n in [3, 40] {
            let value = |i: usize| 0.75f64.powi(i as i32);
            let d: Vec<T::Real> = (0..n).map(|i| T::Real::from_f64(value(i))).collect();
            for cut in [2, n / 2, n] {
                let mut b = Matrix::<T>::new(n, 1, |_, _| T::one());
                let mut s = vec![T::Real::ZERO; n];
                let threshold = T::Real::from_f64(0.9 * value(cut - 1));
                let mut a = Matrix::diagonal(&d);
                assert_eq!(gelsd(a.view(), b.view(), &mut s, threshold), Ok(cut));
                for (i, &x) in b.data.iter().enumerate() {
                    let exact = if i < cut { 1.0 / value(i) } else { 0.0 };
                    // Small singular values have the absolute error of the largest one.
                    let bound = 20.0 * eps::<T>() / value(cut - 1).powi(2);
                    assert!(size(x - scalar(exact, 0.0)) <= bound, "{n} {cut} {i}");
                }
            }
            let mut b = Matrix::<T>::new(n, 1, |i, _| scalar((i + 1) as f64, 0.0));
            let mut s = vec![T::Real::ZERO; n];
            let result = gelsd(
                rank_one::<T>(n, n).view(),
                b.view(),
                &mut s,
                eps_times::<T>(n),
            );
            assert_eq!(result, Ok(1));
            let mut b = Matrix::<T>::new(n, 1, |_, _| T::one());
            let result = gelsd(Matrix::<T>::zeros(n, n).view(), b.view(), &mut s, negative);
            assert_eq!((result, b.max()), (Ok(0), 0.0));
        }
        // Without columns the right-hand side is the residual.
        let mut b = Matrix::<T>::new(3, 1, |_, _| T::one());
        let result = gelsd(Matrix::<T>::zeros(3, 0).view(), b.view(), &mut [], negative);
        assert_eq!((result, b), (Ok(0), Matrix::new(3, 1, |_, _| T::one())));
        // Without rows the solution is zero.
        let mut b = Matrix::<T>::new(3, 1, |_, _| T::one());
        let result = gelsd(Matrix::<T>::zeros(0, 3).view(), b.view(), &mut [], negative);
        assert_eq!((result, b.max()), (Ok(0), 0.0));
    }

    fn eps_times<T: Scalar>(n: usize) -> T::Real {
        T::Real::EPSILON * T::Real::from_usize(n)
    }

    pub fn hermitian_eigenvalues<T: Scalar>() {
        let mut rng = Rng(7);
        for n in SIZES {
            let a = rng.hermitian::<T>(n);
            let bound = eps::<T>() * (20 + 4 * n) as f64;
            let scale = a.max() * n as f64;
            for uplo in [Uplo::Lower, Uplo::Upper] {
                let nan = scalar(f64::NAN, 0.0);
                let other = |i: usize, j: usize| if uplo == Uplo::Lower { i < j } else { i > j };
                let half = Matrix::new(n, n, |i, j| if other(i, j) { nan } else { a.at(i, j) });
                let mut v = half.clone();
                let (mut w, mut values) = (vec![T::Real::ZERO; n], vec![T::Real::ZERO; n]);
                assert_eq!(heevd(true, uplo, v.view(), &mut w), Ok(()));
                assert_eq!(heevd(false, uplo, half.clone().view(), &mut values), Ok(()));
                assert!(w.is_sorted());
                for (x, y) in w.iter().zip(&values) {
                    assert!((x.to_f64() - y.to_f64()).abs() <= bound * scale);
                }
                assert!(v.orthogonality() <= bound, "{uplo:?} {n}");
                let error = a.mul(&v).distance(&v.mul(&Matrix::diagonal(&w)));
                assert!(error <= bound * scale, "{uplo:?} {n}: {error}");
            }
        }
    }

    pub fn hermitian_special_cases<T: Scalar>() {
        for uplo in [Uplo::Lower, Uplo::Upper] {
            for n in [1, 6, 50] {
                let d: Vec<T::Real> = (0..n).map(|i| T::Real::from_usize(n - i)).collect();
                let cases = [
                    (Matrix::<T>::zeros(n, n), vec![T::Real::ZERO; n]),
                    (Matrix::identity(n, n), vec![T::Real::ONE; n]),
                    (Matrix::diagonal(&d), d.iter().rev().copied().collect()),
                ];
                for (a, exact) in cases {
                    let mut v = a.clone();
                    let mut w = vec![T::Real::NAN; n];
                    assert_eq!(heevd(true, uplo, v.view(), &mut w), Ok(()));
                    assert_eq!(w, exact);
                    assert_eq!(v.orthogonality(), 0.0);
                    assert_eq!(a.mul(&v), v.mul(&Matrix::diagonal(&w)));
                }
            }
            // The example of numpy.linalg.eigh, or its real part.
            let i = scalar::<T>(0.0, 2.0);
            let (one, five) = (T::one(), scalar::<T>(5.0, 0.0));
            let mut a = Matrix {
                data: vec![one, i, -i, five],
                rows: 2,
                cols: 2,
            };
            let mut w = [T::Real::ZERO; 2];
            heevd(false, uplo, a.view(), &mut w).unwrap();
            let exact = if T::COMPLEX {
                [0.17157288, 5.82842712]
            } else {
                [1.0, 5.0]
            };
            for (x, y) in w.iter().zip(exact) {
                assert!((x.to_f64() - y).abs() < 1e-6);
            }
        }
    }

    /// Eigenvalues and eigenvectors.
    fn eigen<T, R>(a: &Matrix<T>) -> (Vec<Complex<R>>, Matrix<Complex<R>>)
    where
        T: Scalar<Real = R>,
        R: rnp_linalg::Real,
        Complex<R>: Scalar<Real = R>,
    {
        let n = a.rows;
        let zero = Complex::<R>::zero();
        let (mut w, mut values) = (vec![zero; n], vec![zero; n]);
        let mut v = Matrix::<Complex<R>>::zeros(n, n);
        assert_eq!(geev(a.clone().view(), &mut w, Some(v.view())), Ok(()));
        assert_eq!(geev(a.clone().view(), &mut values, None), Ok(()));
        let sum = |w: &[Complex<R>]| w.iter().map(|x| x.re().to_f64()).sum::<f64>();
        let bound = (30 + 10 * n) as f64 * a.max() * eps::<T>() * n as f64;
        assert!((sum(&w) - sum(&values)).abs() <= bound);
        (w, v)
    }

    pub fn general_eigenvalues<T: Scalar>()
    where
        Complex<T::Real>: Scalar<Real = T::Real>,
    {
        let mut rng = Rng(8);
        for n in SIZES {
            for kind in 0..3 {
                let mut a = rng.matrix::<T>(n, n);
                if kind == 1 {
                    a = a.upper();
                } else if kind == 2 {
                    // Badly scaled rows and columns, which balancing repairs.
                    let f = |i: usize| ((i % 7) as f64 * 3.0).exp2();
                    a = Matrix::new(n, n, |i, j| {
                        a.at(i, j).mul_real(T::Real::from_f64(f(i) / f(j)))
                    });
                }
                let (w, v) = eigen(&a);
                let wide = Matrix::<Complex<T::Real>>::new(n, n, |i, j| {
                    Complex::new(a.at(i, j).re(), a.at(i, j).im())
                });
                let av = wide.mul(&v);
                let bound = eps::<T>() * (30 + 10 * n) as f64 * a.max() * n as f64;
                for (j, &w) in w.iter().enumerate() {
                    let mut norm = 0.0;
                    for i in 0..n {
                        assert!(size(av.at(i, j) - v.at(i, j) * w) <= bound, "{kind} {n}");
                        norm += size(v.at(i, j)).powi(2);
                    }
                    assert!((norm - 1.0).abs() <= eps::<T>() * (10 + n) as f64);
                    // The largest component is real.
                    let largest = (0..n)
                        .map(|i| v.at(i, j))
                        .max_by(|x, y| size(*x).partial_cmp(&size(*y)).unwrap());
                    assert!(size(largest.unwrap()) > 0.0);
                }
                if kind == 1 {
                    // The eigenvalues of a triangular matrix are on the diagonal.
                    for (i, x) in w.iter().enumerate() {
                        assert_eq!((x.re(), x.im()), (a.at(i, i).re(), a.at(i, i).im()));
                    }
                }
                if !T::COMPLEX {
                    // Conjugate pairs, the one with positive imaginary part first.
                    let mut j = 0;
                    while j < n {
                        if w[j].im() == T::Real::ZERO {
                            assert!((0..n).all(|i| v.at(i, j).im() == T::Real::ZERO));
                            j += 1;
                            continue;
                        }
                        assert!(w[j].im() > T::Real::ZERO && w[j + 1] == w[j].conj());
                        assert!((0..n).all(|i| v.at(i, j + 1) == v.at(i, j).conj()));
                        j += 2;
                    }
                }
            }
        }
    }

    pub fn defective_matrices<T: Scalar>()
    where
        Complex<T::Real>: Scalar<Real = T::Real>,
    {
        for n in [2, 5, 30] {
            // A Jordan block has a single eigenvector.
            let a = Matrix::<T>::new(n, n, |i, j| {
                scalar(
                    if i == j {
                        2.0
                    } else {
                        (i + 1 == j) as u8 as f64
                    },
                    0.0,
                )
            });
            let (w, v) = eigen(&a);
            for (j, x) in w.iter().enumerate() {
                assert_eq!((x.re().to_f64(), x.im().to_f64()), (2.0, 0.0));
                assert!((size(v.at(0, j)) - 1.0).abs() <= 4.0 * eps::<T>());
                assert!((1..n).all(|i| size(v.at(i, j)) <= 4.0 * eps::<T>()));
            }
            // The eigenvalues of a cyclic shift are roots of unity, those of a nilpotent
            // matrix zero.
            let shift = Matrix::<T>::new(n, n, |i, j| {
                if i == (j + 1) % n {
                    T::one()
                } else {
                    T::zero()
                }
            });
            for x in eigen(&shift).0 {
                assert!((size(x) - 1.0).abs() <= eps::<T>() * (20 * n) as f64);
            }
            let mut nilpotent = shift;
            nilpotent.data[n * (n - 1)] = T::zero();
            assert!(eigen(&nilpotent).0.iter().all(|&x| size(x) == 0.0));
        }
    }

    pub fn garbage_terminates<T: Scalar>()
    where
        Complex<T::Real>: Scalar<Real = T::Real>,
    {
        let mut rng = Rng(9);
        for n in [1, 2, 5, 30, 80] {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut a = rng.matrix::<T>(n, n);
                let at = rng.below(n * n);
                a.data[at] = scalar(bad, 0.0);
                let mut w = vec![T::Real::ZERO; n];
                let (mut u, mut v) = (Matrix::<T>::zeros(n, n), Matrix::<T>::zeros(n, n));
                // Whether this fails is up to the algorithm. LAPACK's even finds finite
                // eigenvalues for [NaN, x; x, y].
                for uplo in [Uplo::Lower, Uplo::Upper] {
                    let _ = heevd(true, uplo, a.clone().view(), &mut w);
                }
                let kind = SvdVectors::Full;
                let ok = gesdd(kind, a.clone().view(), &mut w, u.view(), v.view()).is_ok();
                assert!(!ok || w.iter().any(|x| x.is_nan()), "{n} {bad}");
                let mut b = Matrix::<T>::identity(n, n);
                let result = gelsd(a.clone().view(), b.view(), &mut w, T::Real::EPSILON);
                assert_eq!(result, Err(Error::BadInput));
                let mut z = vec![Complex::<T::Real>::zero(); n];
                assert_eq!(geev(a.clone().view(), &mut z, None), Err(Error::BadInput));
                let mut pivots = vec![0; n];
                let _ = gesv(a.clone().view(), &mut pivots, b.view());
                let _ = potrf(Uplo::Lower, a.clone().view());
                let mut tau = vec![T::zero(); n];
                geqrf(a.view(), &mut tau);
                orgqr(a.view(), &tau);
            }
        }
    }
}

/// Safe functions must not be tricked into writing to a matrix they read elsewhere.
#[test]
#[should_panic(expected = "the matrices overlap")]
fn overlapping_matrices_are_refused() {
    use rnp_linalg::{Mat, lapack::gesv};
    let mut data = [1.0f64; 16];
    let all = Mat::packed(&mut data, 4, 4);
    let _ = gesv(all.sub(0, 0, 2, 2), &mut [0; 2], all.sub(1, 1, 2, 2));
}

#[test]
fn blocks_of_one_matrix_may_be_combined() {
    use rnp_linalg::{Mat, lapack::gesv};
    let mut data = [2.0f64, 0.0, 0.0, 4.0, 2.0, 4.0];
    let all = Mat::packed(&mut data, 2, 3);
    gesv(all.sub(0, 0, 2, 2), &mut [0; 2], all.sub(0, 2, 2, 1)).unwrap();
    assert_eq!(data[4..], [1.0, 1.0]);
}
