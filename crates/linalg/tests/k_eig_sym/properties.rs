//! Definitions: `A * V = V * W` and `V^H * V = I`, for all kinds of matrices, sizes and views.

use rustynumpy_linalg::lapack::eig_symmetric::*;
use rustynumpy_math::blas::{BlasScalar, Mat, RealScalar, Side, Trans, Uplo};
use rustynumpy_math::parallel;

use crate::matrices::{matrix, seeded, triangle};
use crate::support::*;

const KINDS: [&str; 11] = [
    "random",
    "diagonal",
    "zero",
    "identity",
    "rank one",
    "wilkinson",
    "glued",
    "laplace",
    "hilbert",
    "clustered",
    "graded",
];

/// `V^H * V - I` and `A * V - V * W`, the latter relative to the largest element of `A`.
fn residuals<T: BlasScalar>(a: &Dense<T>, v: &Dense<T>, w: &[T::Real]) -> (f64, f64) {
    let orthogonality = v.h().times(v).distance(&Dense::eye(v.cols, v.cols));
    // Numbers near the ends of the range would leave it in the product.
    let largest = a.max();
    let scale = |x: T::Real| if largest == 0.0 { 0.0 } else { x.to_f64() / largest };
    let a = a.map(|_, _, x| {
        T::from_parts(
            T::Real::from_f64_real(scale(x.real())),
            T::Real::from_f64_real(scale(x.imag())),
        )
    });
    let vw = v.map(|_, j, x| x.scale(T::Real::from_f64_real(scale(w[j]))));
    (orthogonality, a.times(v).distance(&vw))
}

/// Check [`syevd`] for both triangles, with and without vectors.
#[track_caller]
fn check<T: BlasScalar>(kind: &str, n: usize, scale: f64) {
    let a = matrix::<T>(kind, n, scale);
    // Elements of the matrix are at most 1, but its norm can be `n`.
    let limit = units::<T>(4 * n.max(2));
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut x = triangle(&a, uplo);
        let w = syevd(n, &mut x, uplo, true).unwrap();
        assert!(w.is_sorted(), "{kind} {n}: {w:?}");
        let (orthogonality, residual) = residuals(&a, &Dense::from_columns(n, n, &x), &w);
        assert!(orthogonality <= limit, "{kind} {n} {scale:e} {uplo:?}: V^H V {orthogonality:e}");
        // Numbers without full precision have an error of their own.
        let subnormal = if a.max() < T::Real::MIN_POSITIVE.to_f64() { 1e-2 } else { 0.0 };
        assert!(
            residual <= (limit * (n.max(1) as f64).sqrt()).max(subnormal),
            "{kind} {n} {scale:e} {uplo:?}: A V {residual:e}"
        );
        let mut x = triangle(&a, uplo);
        let only = syevd(n, &mut x, uplo, false).unwrap();
        assert!(only.is_sorted());
        let largest = a.max().max(f64::MIN_POSITIVE);
        for (x, y) in only.iter().zip(&w) {
            let error = (x.to_f64() / largest - y.to_f64() / largest).abs();
            assert!(error <= limit.max(subnormal), "{kind} {n} {scale:e} {uplo:?}: {x} {y}");
        }
    }
}

fn all_sizes<T: BlasScalar>() {
    let sizes: Vec<usize> = if cfg!(miri) { vec![0, 1, 2, 3, 6] } else { (0..=70).collect() };
    for n in sizes {
        check::<T>("random", n, 1.0);
    }
}

fn special<T: BlasScalar>() {
    let sizes: &[usize] = if cfg!(miri) { &[5] } else { &[2, 3, 10, 21, 25, 26, 42, 63, 105] };
    for kind in KINDS {
        for &n in sizes {
            check::<T>(kind, n, 1.0);
        }
    }
}

fn scales<T: BlasScalar>() {
    let scales = if T::Real::DIGITS == 24 {
        [1e-30, 1e-38, 1e-43, 1e18, 1e36]
    } else {
        [1e-150, 1e-300, 1e-320, 1e155, 1e300]
    };
    let sizes: &[usize] = if cfg!(miri) { &[2] } else { &[1, 2, 3, 20, 40, 70] };
    for scale in scales {
        for &n in sizes {
            check::<T>("random", n, scale);
            check::<T>("wilkinson", n, scale);
        }
    }
}

fn large<T: BlasScalar>() {
    // The largest takes too long without optimisation.
    let sizes: &[usize] = if cfg!(debug_assertions) { &[100, 200] } else { &[100, 200, 400] };
    for &n in sizes {
        check::<T>("random", n, 1.0);
    }
    for kind in ["identity", "rank one", "glued", "clustered", "laplace"] {
        check::<T>(kind, 200, 1.0);
    }
}

macro_rules! for_types {
    ($($test:ident: $f:ident;)*) => {$(
        #[test]
        fn $test() {
            $f::<f64>();
            $f::<rustynumpy_math::c64>();
            // Miri is slow, and the code is the same.
            if !cfg!(miri) {
                $f::<f32>();
                $f::<rustynumpy_math::c128>();
            }
        }
    )*};
}

for_types! {
    sizes_up_to_70: all_sizes;
    special_matrices: special;
    tiny_and_huge_numbers: scales;
    views: any_view;
    transformations: products;
    given_matrix_times_eigenvectors: given_matrix;
}

#[test]
#[cfg_attr(miri, ignore = "too slow")]
fn large_real_matrices() {
    large::<f32>();
    large::<f64>();
}

#[test]
#[cfg_attr(miri, ignore = "too slow")]
fn large_complex_matrices() {
    large::<rustynumpy_math::c64>();
    large::<rustynumpy_math::c128>();
}

/// A view with its elements in the order of rows.
fn by_rows<T: BlasScalar>(a: &mut Dense<T>, rows: usize, cols: usize) -> Mat<T> {
    assert!(a.rows == cols && a.cols == rows);
    a.mat().t()
}

/// The drivers and the reduction give the same for views with any strides.
fn any_view<T: BlasScalar>() {
    let sizes: &[usize] = if cfg!(miri) { &[4] } else { &[1, 4, 26, 40, 70] };
    for &n in sizes {
        let limit = units::<T>(16 * n);
        let a = matrix::<T>("random", n, 1.0);
        for uplo in [Uplo::Lower, Uplo::Upper] {
            for vectors in [true, false] {
                let input = Dense::from_columns(n, n, &triangle(&a, uplo));
                let mut x = input.clone();
                let mut y = input.t();
                let (mut w, mut w2) = (vec![T::Real::ZERO; n], vec![T::Real::ZERO; n]);
                // SAFETY: the views belong to matrices of these functions.
                let infos = unsafe {
                    (
                        syevd_view(x.mat(), uplo, vectors, &mut w),
                        syevd_view(by_rows(&mut y, n, n), uplo, vectors, &mut w2),
                    )
                };
                assert_eq!(infos, (0, 0));
                x.check_padding();
                y.check_padding();
                for (x, y) in w.iter().zip(&w2) {
                    assert!((*x - *y).abs().to_f64() <= limit * a.max());
                }
                if vectors {
                    let (orthogonality, residual) = residuals(&a, &y.t(), &w2);
                    assert!(orthogonality <= limit && residual <= limit, "{n} {residual:e}");
                } else {
                    // The other triangle is not written.
                    let other =
                        |i: usize, j: usize| if uplo == Uplo::Lower { i < j } else { i > j };
                    for j in 0..n {
                        for i in (0..n).filter(|&i| other(i, j)) {
                            assert!(x.at(i, j).is_nan() && y.at(j, i).is_nan());
                        }
                    }
                }
            }
        }
    }
}

/// `Q^H * A * Q = T` with the `Q` of `sytrd` applied from both sides, and `sytd2`.
fn products<T: BlasScalar>() {
    let sizes: &[usize] = if cfg!(miri) { &[1, 5] } else { &[0, 1, 2, 5, 33, 64, 65, 97] };
    let c = if T::IS_COMPLEX { Trans::ConjTrans } else { Trans::Trans };
    for &n in sizes {
        let a = matrix::<T>("random", n, 1.0);
        for (uplo, blocked) in
            [(Uplo::Lower, false), (Uplo::Lower, true), (Uplo::Upper, false), (Uplo::Upper, true)]
        {
            let mut x = Dense::from_columns(n, n, &triangle(&a, uplo));
            let (mut d, mut e) = (vec![T::Real::ZERO; n], vec![T::Real::ZERO; n.max(1) - 1]);
            let mut tau = vec![T::ZERO; n.max(1) - 1];
            let mut y = a.clone();
            let mut q = Dense::<T>::eye(n, n);
            // SAFETY: the views belong to different matrices.
            unsafe {
                let reduce = if blocked { sytrd::<T> } else { sytd2::<T> };
                reduce(uplo, x.mat(), &mut d, &mut e, &mut tau);
                ormtr(Side::Left, uplo, c, x.view(), &tau, y.mat());
                ormtr(Side::Right, uplo, Trans::No, x.view(), &tau, y.mat());
                // Q^H * Q = I
                ormtr(Side::Left, uplo, Trans::No, x.view(), &tau, q.mat());
                ormtr(Side::Right, uplo, c, x.view(), &tau, q.mat());
            }
            let t = Dense::new(n, n, |i, j| match i.abs_diff(j) {
                0 => T::from_real(d[i]),
                1 => T::from_real(e[i.min(j)]),
                _ => T::ZERO,
            });
            let limit = units::<T>(16 * n);
            assert!(y.distance(&t) <= limit, "{n} {uplo:?} {:e}", y.distance(&t));
            assert!(q.distance(&Dense::eye(n, n)) <= limit);
        }
    }
}

/// `steqr` and `stedc` that multiply a matrix with another number of rows, stored by rows or by
/// columns; and `lacrm`.
fn given_matrix<T: BlasScalar>() {
    let sizes: &[usize] = if cfg!(miri) { &[3] } else { &[1, 2, 3, 25, 26, 51, 80, 150] };
    let zero = T::Real::ZERO;
    for (&n, split) in sizes.iter().flat_map(|n| [(n, true), (n, false)]) {
        let limit = units::<T>(16 * n);
        let mut rng = Rng(n as u64);
        let d: Vec<T::Real> = (0..n).map(|_| rng.scalar()).collect();
        let mut e: Vec<T::Real> = (1..n).map(|_| rng.scalar()).collect();
        if split && n > 3 {
            // A small part, and a large one if there are enough rows.
            e[n / 5] = zero;
            e[1] = zero;
        }
        let t = Dense::<T>::new(n, n, |i, j| match i.abs_diff(j) {
            0 => T::from_real(d[i]),
            1 => T::from_real(e[i.min(j)]),
            _ => T::ZERO,
        });
        for (name, f) in
            [("steqr", steqr::<T> as unsafe fn(_, &mut [_], &mut [_], _) -> _), ("stedc", stedc)]
        {
            let run = |compz: Compz, z: Mat<T>| {
                let (mut w, mut e) = (d.clone(), e.clone());
                // SAFETY: the view belongs to a matrix of this function.
                assert_eq!(unsafe { f(compz, &mut w, &mut e, z) }, 0);
                assert!(w.is_sorted());
                w
            };
            let mut v = Dense::<T>::eye(n, n);
            let w = run(Compz::Vectors, v.mat());
            let mut v2 = Dense::<T>::random(n, n, &mut rng);
            let w2 = run(Compz::Identity, v2.mat());
            let mut v3 = Dense::<T>::random(n, n, &mut rng);
            run(Compz::Identity, by_rows(&mut v3, n, n));
            for (v, w) in [(&v, &w), (&v2, &w2), (&v3.t(), &w2)] {
                let (orthogonality, residual) = residuals(&t, v, w);
                assert!(orthogonality <= limit && residual <= limit, "{name} {n} {residual:e}");
            }
            let none = run(Compz::None, Dense::zeros(0, 0).mat());
            assert!(none.iter().zip(&w).all(|(x, y)| (*x - *y).abs().to_f64() <= limit));
            let rows: &[usize] = if cfg!(miri) { &[2] } else { &[1, 7, n + 3] };
            for &rows in rows {
                let z = seeded::<T>(3, rows, n, 1.0);
                let want = z.times(&v);
                let mut x = z.clone();
                assert_eq!(run(Compz::Vectors, x.mat()), w);
                x.check_padding();
                let mut y = z.t();
                assert_eq!(run(Compz::Vectors, by_rows(&mut y, rows, n)), w);
                y.check_padding();
                for got in [x, y.t()] {
                    let error = got.distance(&want);
                    assert!(error <= limit, "{name} {n} {rows} {error:e}");
                }
            }
        }
    }
    let mut rng = Rng(5);
    for (m, n) in [(0, 3), (1, 1), (4, 3), (9, 9)] {
        let a = Dense::<T>::random(m, n, &mut rng);
        let b = Dense::<T::Real>::random(n, 5, &mut rng);
        let want = a.times(&Dense::new(n, 5, |i, j| T::from_real(b.at(i, j))));
        let (mut x, mut y) = (Dense::<T>::zeros(m, 5), Dense::<T>::zeros(5, m));
        // SAFETY: the views belong to different matrices.
        unsafe {
            lacrm(a.view(), b.view(), x.mat());
            lacrm(a.view(), b.view(), by_rows(&mut y, m, 5));
        }
        x.check_padding();
        assert!(x.distance(&want) <= units::<T>(16) && y.t().distance(&want) <= units::<T>(16));
    }
}

// Each algorithm for larger matrices once. Miri takes minutes for each of these.

fn trace(d: &[f64]) -> f64 {
    d.iter().sum()
}

#[test]
fn one_merge() {
    let n = 26;
    let a = matrix::<rustynumpy_math::c64>("random", n, 1.0);
    let want: f64 = (0..n).map(|i| a.at(i, i).re as f64).sum();
    let w = syevd(n, &mut triangle(&a, Uplo::Lower), Uplo::Lower, true).unwrap();
    assert!((w.iter().map(|&w| w as f64).sum::<f64>() - want).abs() < 1e-4);
}

/// Two levels of merges that update a given row.
#[test]
fn merges_of_a_given_row() {
    let n = 51;
    let mut rng = Rng(1);
    let mut d: Vec<f64> = (0..n).map(|_| rng.uniform()).collect();
    let mut e: Vec<f64> = (1..n).map(|_| rng.uniform()).collect();
    let mut z = Dense::<rustynumpy_math::c128>::random(1, n, &mut rng);
    let (want, norm) = (trace(&d), z.times(&z.h()).at(0, 0).re);
    // SAFETY: the view belongs to `z`.
    assert_eq!(unsafe { stedc(Compz::Vectors, &mut d, &mut e, z.mat()) }, 0);
    assert!((trace(&d) - want).abs() < 1e-12);
    assert!((z.times(&z.h()).at(0, 0).re - norm).abs() < 1e-12);
}

#[test]
fn one_block_of_the_reduction() {
    let n = 34;
    let a = matrix::<f64>("random", n, 1.0);
    let want: f64 = (0..n).map(|i| a.at(i, i)).sum();
    for uplo in [Uplo::Lower, Uplo::Upper] {
        let mut x = Dense::from_columns(n, n, &triangle(&a, uplo));
        let (mut e, mut tau) = (vec![0.0; n - 1], vec![0.0; n - 1]);
        let mut d = vec![0.0; n];
        // SAFETY: the view belongs to `x`.
        unsafe { sytrd(uplo, x.mat(), &mut d, &mut e, &mut tau) };
        assert!((trace(&d) - want).abs() < 1e-12);
    }
}

/// The result does not depend on the number of threads.
#[test]
#[cfg_attr(miri, ignore = "too slow")]
fn threads() {
    let a = triangle(&matrix::<f64>("random", 300, 1.0), Uplo::Lower);
    let run = || {
        let mut x = a.clone();
        let w = syevd(300, &mut x, Uplo::Lower, true).unwrap();
        (w, x)
    };
    let many = run();
    parallel::set_max_threads(1);
    let one = run();
    parallel::set_max_threads(0);
    assert!(many == one);
}

/// The errors of LAPACK for a tridiagonal matrix with a NaN in the middle.
#[test]
fn not_converged() {
    let n = 10;
    let mut a = triangle(&matrix::<f64>("laplace", n, 1.0), Uplo::Lower);
    a[5 * n + 5] = f64::NAN;
    assert!(syevd(n, &mut a.clone(), Uplo::Lower, true).is_err());
    assert!(syevd(n, &mut a, Uplo::Lower, false).is_err());
}

#[test]
#[should_panic(expected = "size of the matrix")]
fn wrong_size() {
    let _ = syevd(3, &mut [0.0; 8], Uplo::Lower, false);
}
